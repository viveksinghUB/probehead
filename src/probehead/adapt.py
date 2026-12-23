"""LoRA adaptation of the backbone.

Contract (enforced by the rest of the library):
- ``adapt`` returns an ``AdapterRef`` whose hash is computed from the adapter
  files, so ``bb.with_adapter(ref)`` is a new backbone with a new key.
- Feature caches, head banks and bundles are keyed by that backbone, so heads
  fit on the frozen base refuse to run on adapted features.
- Users decide with ``probehead.compare(base_view, adapted_view, ...)`` whether
  the adapter actually helped on validation.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import tempfile
import threading
import warnings
from dataclasses import dataclass, field
from pathlib import Path

from .backbone import AdapterRef, Backbone
from .data import Dataset, _is_missing
from .features import check_layer
from .metrics import check_count

TARGETS = ("decision", "decision+reason")


@dataclass(frozen=True)
class LoRA:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    targets: tuple[str, ...] = ("attn", "mlp")
    layers: tuple[int, ...] | None = None        # None = all decoder layers


@dataclass
class TrainConfig:
    epochs: int = 1
    lr: float = 1e-4
    batch_size: int = 4
    grad_accum: int = 4
    gradient_checkpointing: bool = True
    warm_start: str | None = None   # path of an existing adapter to continue from
    output_dir: str = "adapters/"
    extra: dict = field(default_factory=dict)


def hash_adapter_dir(path: str) -> str:
    if not os.path.isdir(path):
        raise FileNotFoundError(f"Adapter directory {path!r} does not exist (or is not a directory).")
    h, n = hashlib.sha256(), 0
    for root, _, files in sorted(os.walk(path)):     # unchanged digest: existing adapter keys stay valid
        for f in sorted(files):
            with open(os.path.join(root, f), "rb") as fp:
                h.update(f.encode())
                h.update(fp.read())
            n += 1
    if not n:
        raise FileNotFoundError(f"Adapter directory {path!r} contains no files; is it the right path?")
    return h.hexdigest()[:12]


def load_adapter(path: str) -> AdapterRef:
    """Reference an adapter trained elsewhere (e.g. with PEFT directly)."""
    return AdapterRef(path=path, hash=hash_adapter_dir(path))


def _target_text(label_text: str, target: str, reason: str | None = None) -> str:
    """The training target written after the answer opener ``{"label": "``: it closes the JSON object."""
    answer = json.dumps(str(label_text), ensure_ascii=False)[1:-1]
    if target == "decision+reason":
        return answer + '", "reason": ' + json.dumps(str(reason), ensure_ascii=False) + "}"
    return answer + '"}'


def _accum_weights(token_counts: list[int], grad_accum: int) -> list[float]:
    """Per-micro-batch loss scale so an accumulation group's gradient equals the token-averaged loss.

    Each micro-batch loss is a mean over its supervised tokens; scaling it by
    tokens / group tokens weights every token equally, as the validation loss does.
    """
    out = []
    for start in range(0, len(token_counts), grad_accum):
        group = token_counts[start:start + grad_accum]
        total = max(sum(group), 1)
        out.extend(c / total for c in group)
    return out


_MISSING = object()


def _is_tuner_layer(m) -> bool:
    from peft.tuners.tuners_utils import BaseTunerLayer
    return isinstance(m, BaseTunerLayer)


def _snapshot_model(model) -> dict:
    """Everything adapt() may change on a model, so it can be put back exactly."""
    cfg = model.config
    return {
        "training": model.training,
        "modes": {id(m): m.training for m in model.modules()},
        "peft_attrs": {a: vars(model).get(a, _MISSING) for a in ("peft_config", "_hf_peft_config_loaded")},
        "use_cache": vars(cfg).get("use_cache", _MISSING),
        "requires_grad": {id(p): p.requires_grad for p in model.parameters()},
        "checkpointing": bool(getattr(model, "is_gradient_checkpointing", False)),
        "ckpt_flags": {id(m): m.gradient_checkpointing for m in model.modules()
                       if hasattr(m, "gradient_checkpointing")},
        "fwd_hooks": {id(m): set(m._forward_hooks) for m in model.modules()},
        "rg_hook_attrs": {a: vars(model).get(a, _MISSING)
                          for a in ("_require_grads_hooks", "_require_grads_hook")},
    }


def _unwrap_lora_layers(model) -> None:
    """Put the original layer back wherever a PEFT wrapper replaced it (works on a half-built wrapper)."""
    from peft.tuners.tuners_utils import BaseTunerLayer
    for _ in range(8):                         # nested wrappers unwrap one level per pass
        found = False
        for parent in list(model.modules()):
            for name, child in list(parent.named_children()):
                if isinstance(child, BaseTunerLayer):
                    setattr(parent, name, child.get_base_layer())
                    found = True
        if not found:
            break
    for attr in ("peft_config", "_hf_peft_config_loaded"):   # restored from the snapshot afterwards
        vars(model).pop(attr, None)


def _restore_model(model, snap: dict, *, unwrap: bool) -> list[str]:
    """Undo every change recorded in ``snap``; keeps going past individual failures.

    Returns descriptions of the steps that failed (empty when everything was restored)."""
    errors: list[str] = []

    def step(label, fn):
        try:
            fn()
        except Exception as e:                 # noqa: BLE001  restore must continue
            errors.append(f"{label}: {e!r}")

    if unwrap:
        step("remove LoRA modules", lambda: _unwrap_lora_layers(model))

    def hooks():
        for m in model.modules():
            keep = snap["fwd_hooks"].get(id(m))
            if keep is None:
                continue
            for key in [k for k in m._forward_hooks if k not in keep]:
                del m._forward_hooks[key]
                m._forward_hooks_with_kwargs.pop(key, None)
                m._forward_hooks_always_called.pop(key, None)
        for attr, old in snap["rg_hook_attrs"].items():
            if old is _MISSING:
                vars(model).pop(attr, None)
            else:
                vars(model)[attr] = old
    step("input-require-grads hooks", hooks)

    def checkpointing():
        if getattr(model, "is_gradient_checkpointing", False) and not snap["checkpointing"]:
            off = (getattr(model, "activation_checkpointing_disable", None)
                   or model.gradient_checkpointing_disable)
            off()
        for m in model.modules():
            if id(m) in snap["ckpt_flags"] and m.gradient_checkpointing != snap["ckpt_flags"][id(m)]:
                m.gradient_checkpointing = snap["ckpt_flags"][id(m)]
    step("gradient checkpointing", checkpointing)

    def grads():
        for p in model.parameters():
            if id(p) in snap["requires_grad"]:
                p.requires_grad_(snap["requires_grad"][id(p)])
            else:
                p.requires_grad_(False)
    step("requires_grad flags", grads)

    def cache():
        cfg = model.config
        if snap["use_cache"] is _MISSING:
            vars(cfg).pop("use_cache", None)
        else:
            cfg.use_cache = snap["use_cache"]
    step("config.use_cache", cache)

    def peft_attrs():
        for attr, old in snap["peft_attrs"].items():
            if old is _MISSING:
                vars(model).pop(attr, None)
            else:
                vars(model)[attr] = old
    step("peft attributes", peft_attrs)

    def modes():
        model.train(snap["training"])
        for m in model.modules():              # modules may have been in mixed train/eval states
            if id(m) in snap["modes"]:
                m.training = snap["modes"][id(m)]
    step("train/eval mode", modes)
    return errors


def _check_config(train: TrainConfig, lora: LoRA) -> None:
    for name in ("epochs", "batch_size", "grad_accum"):
        check_count(getattr(train, name), name)
    check_count(lora.r, "LoRA r")
    if lora.layers is not None:
        for k in lora.layers:
            check_layer(k)
    if (isinstance(train.lr, bool) or not isinstance(train.lr, (int, float))
            or not math.isfinite(train.lr) or train.lr <= 0):
        raise ValueError(f"lr must be a finite positive number, got {train.lr!r}.")
    if isinstance(lora.alpha, bool) or not lora.alpha >= 1 or not 0 <= lora.dropout < 1:
        raise ValueError("LoRA alpha must be at least 1 and dropout must be in [0, 1).")


_RNG_LOCK = threading.Lock()      # torch's default generators are process-wide: one adapt() at a time


def _check_warm_start(saved, path: str) -> None:
    """Only plain LoRA weights may train: anything else would change the shared base model for good."""
    bias = getattr(saved, "bias", "none") or "none"
    extra = [a for a in ("modules_to_save", "trainable_token_indices") if getattr(saved, a, None)]
    if bias != "none" or extra:
        what = ", ".join(([f"bias={bias!r}"] if bias != "none" else []) + extra)
        raise ValueError(f"The adapter at {path!r} also trains base-model weights ({what}); adapt() can "
                         f"continue only adapters that train LoRA weights alone.")


def _publish(model, output_dir: Path, settings: dict) -> AdapterRef:
    """Save into a private directory, then move the files into ``output_dir`` under a lock, so two
    runs with the same ``output_dir`` can't leave a mix of their files."""
    from .bank import _dir_lock
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}-", dir=output_dir.resolve().parent))
    try:
        model.save_pretrained(tmp, safe_serialization=True)
        (tmp / "probehead_adapt.json").write_text(json.dumps(settings, indent=2, sort_keys=True, default=str))
        with _dir_lock(str(output_dir)):
            for src in sorted(p for p in tmp.rglob("*") if p.is_file()):
                dst = output_dir / src.relative_to(tmp)
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.replace(src, dst)
            return load_adapter(str(output_dir))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def adapt(backbone: Backbone, data: Dataset, *, target: str = "decision",
          reason_col: str | None = None, task: str = "label", lora: LoRA | None = None,
          train: TrainConfig | None = None) -> AdapterRef:
    """Fine-tune a LoRA adapter so the decision token's representation fits your task.

    target="decision"         : learn to write the label after the answer opener.
    target="decision+reason"  : also write a short reason (needs ``reason_col``).

    Only the ``train`` and ``val`` labels are read. Training is seeded from
    ``train.extra["seed"]`` (default 42) but runs on a private copy of the random state, so the
    caller's torch RNG is left exactly as it was. With ``train.warm_start`` the saved adapter's
    own configuration is used (rank, alpha, dropout and target modules); passing a ``lora`` that
    differs from ``LoRA()`` in any field raises, so omit it when warm-starting. The effective settings are
    written next to the adapter as ``probehead_adapt.json``. A non-finite training loss raises and leaves no
    adapter behind; the backbone is restored either way. ``output_dir`` must not be the adapter being
    continued. Calls run one at a time in a process, because they seed torch's global generators; other
    threads should not draw from those generators meanwhile.
    """
    try:
        import torch
    except ImportError:
        torch = None
    # Hold the backbone's lifecycle lock from the first weight change to the restore, so extract()
    # and truncate() on this backbone wait and never see (or cache) the half-adapted model.
    with backbone._lifecycle:
        if torch is None:
            return _adapt(backbone, data, target, reason_col, task, lora, train)
        devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        mps = getattr(torch, "mps", None) if torch.backends.mps.is_available() else None
        with _RNG_LOCK, torch.random.fork_rng(devices=devices):
            mps_state = mps.get_rng_state() if mps else None
            try:
                return _adapt(backbone, data, target, reason_col, task, lora, train)
            finally:
                if mps:
                    mps.set_rng_state(mps_state)


def _adapt(backbone, data, target, reason_col, task, lora_arg, train):
    lora_explicit = lora_arg is not None
    lora = lora_arg or LoRA()
    train = train or TrainConfig()
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}")
    if target == "decision+reason" and not reason_col:
        raise ValueError("target='decision+reason' needs reason_col= (a column with short reasons).")
    if backbone.adapter is not None and train.warm_start is None:
        raise ValueError("This backbone already has an adapter; pass train.warm_start to continue it.")
    _check_config(train, lora)
    for source in {train.warm_start, backbone.adapter.path if backbone.adapter else None} - {None}:
        if os.path.realpath(train.output_dir) == os.path.realpath(source):
            raise ValueError(f"output_dir {train.output_dir!r} is the adapter being continued; saving there "
                             f"would overwrite it. Pass a different TrainConfig(output_dir=...).")
    data.validate()

    # Import the optional dependencies only when adaptation is requested.
    try:
        import torch
        from peft import LoraConfig, TaskType, get_peft_model
    except ImportError as e:
        raise ImportError(
            "LoRA adaptation requires the optional dependencies; install probehead[lora,hf]."
        ) from e

    from .adapters.hf_common import decoder_of
    from .adapters.hf_text import HFTextAdapter

    impl = backbone._ensure_loaded()
    if not isinstance(impl, HFTextAdapter):
        raise NotImplementedError("adapt() currently supports Hugging Face causal text models only.")
    if backbone.truncated_at is not None and backbone.truncated_at < (backbone.full_layers or 0):
        raise ValueError("Cannot adapt a truncated backbone; create an untruncated Backbone first.")

    extra = train.extra or {}
    seed = int(extra.get("seed", 42))
    rng = random.Random(seed)
    torch.manual_seed(seed)                   # LoRA init and dropout are reproducible from the same seed
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    needed = data.split_ids("train") + data.split_ids("val")      # calib/test labels are never read
    labels = data.labels(task, needed)
    usable = {rid: int(y) for rid, y in zip(needed, labels) if y in (0, 1)}
    train_ids = [i for i in data.split_ids("train") if i in usable]
    val_ids = [i for i in data.split_ids("val") if i in usable]
    if not train_ids:
        raise ValueError("adapt() needs labelled examples in the 'train' split.")
    if len({usable[i] for i in train_ids}) != 2:
        raise ValueError("The 'train' split must contain both binary labels.")

    label_texts = extra.get("label_texts")
    if label_texts is None:
        # Preserve familiar textual labels when available; numeric labels have a stable default.
        label_texts = {}
        for y, fallback in ((0, "0"), (1, "1")):
            seen = {}
            for rid in train_ids:
                if usable[rid] != y:
                    continue
                raw = data.record(rid).get(task)
                if not _is_missing(raw):
                    value = str(raw).strip()
                    seen[value] = seen.get(value, 0) + 1
            label_texts[str(y)] = max(seen, key=seen.get) if seen else fallback
    if not isinstance(label_texts, dict) or not {"0", "1"}.issubset(label_texts):
        raise ValueError("train.extra['label_texts'] must map both '0' and '1' to output strings.")
    label_texts = {0: str(label_texts["0"]), 1: str(label_texts["1"])}
    if not all(label_texts.values()) or label_texts[0] == label_texts[1]:
        raise ValueError("The output strings for labels 0 and 1 must be non-empty and distinct.")

    def make_example(rid):
        record = data.record(rid)
        reason = None
        if target == "decision+reason":
            reason = record.get(reason_col)
            if _is_missing(reason):
                raise ValueError(f"Record {rid!r} has no value in reason_col={reason_col!r}.")
        answer = _target_text(label_texts[usable[rid]], target, reason)
        prefix = impl.encode(backbone.prompt, record.get(data.input_col))
        opener_ids = impl.tokenizer.encode(backbone.prompt.answer_opener, add_special_tokens=False)
        full_answer_ids = impl.tokenizer.encode(backbone.prompt.answer_opener + answer,
                                                add_special_tokens=False)
        if full_answer_ids[:len(opener_ids)] != opener_ids:
            raise ValueError("The answer opener and label cross a tokenizer boundary; change the opener "
                             "so it ends at a stable token boundary (for example, add a delimiter).")
        target_ids = full_answer_ids[len(opener_ids):]
        if not target_ids:
            raise ValueError(f"The target for record {rid!r} encoded to no tokens.")
        return prefix, target_ids

    examples = {rid: make_example(rid) for rid in train_ids + val_ids}
    if not examples:
        raise ValueError("No usable labelled examples were found.")

    # Resolve the public target groups to actual linear modules. Full module names let PEFT
    # restrict insertion to the requested decoder layers without architecture-specific regexes.
    def discover() -> list[str]:
        target_names = {
            "attn": ("q_proj", "k_proj", "v_proj", "o_proj", "query", "key", "value", "dense"),
            "mlp": ("gate_proj", "up_proj", "down_proj", "fc1", "fc2"),
        }
        unknown = set(lora.targets) - set(target_names)
        if unknown:
            raise ValueError(f"Unsupported LoRA target groups {sorted(unknown)}; use 'attn' and/or 'mlp'.")
        decoder = decoder_of(impl.model)
        layers = list(decoder.layers)
        if lora.layers is not None and any(k < 1 or k > len(layers) for k in lora.layers):
            raise ValueError(f"LoRA layer numbers must be in 1..{len(layers)}.")
        layer_ids = set(range(1, len(layers) + 1)) if lora.layers is None else set(lora.layers)
        module_layer = {}
        for name, module in impl.model.named_modules():
            for index, layer in enumerate(layers, 1):
                if module is layer:
                    module_layer[name] = index
                    break
        allowed = set().union(*(set(target_names[t]) for t in lora.targets)) if lora.targets else set()
        found = []
        for name, module in impl.model.named_modules():
            if not name or not isinstance(module, torch.nn.Linear) or name.rsplit(".", 1)[-1] not in allowed:
                continue
            layer_index = next((idx for prefix, idx in module_layer.items()
                                if name.startswith(prefix + ".")), None)
            if layer_index in layer_ids:
                found.append(name)
        if not found:
            raise ValueError("No matching linear modules found for the requested LoRA targets/layers.")
        return found

    chosen: list[str] = []
    effective = {"r": lora.r, "alpha": lora.alpha, "dropout": lora.dropout,
                 "targets": list(lora.targets), "layers": list(lora.layers) if lora.layers else None}
    if train.warm_start:
        # Continue an existing adapter: its saved configuration decides what is trained.
        from peft import PeftConfig
        saved = PeftConfig.from_pretrained(train.warm_start)
        _check_warm_start(saved, train.warm_start)
        if lora_explicit and lora != LoRA():
            raise ValueError(
                f"lora= differs from the defaults, but train.warm_start={train.warm_start!r} continues the "
                f"adapter with its saved configuration (r={saved.r}, alpha={saved.lora_alpha}, "
                f"dropout={saved.lora_dropout}, target_modules={saved.target_modules!r}). "
                f"Omit lora= (or pass LoRA() unchanged) to continue the adapter as saved.")
        effective = {"r": saved.r, "alpha": saved.lora_alpha, "dropout": saved.lora_dropout,
                     "target_modules": (saved.target_modules if isinstance(saved.target_modules, str)
                                        else sorted(saved.target_modules or ()))}
    else:
        chosen = discover()
        effective["target_modules"] = chosen

    # Keep a base model available on the original Backbone after training. Only LoRA weights
    # are optimized; the frozen weights are restored to their original requires_grad state.
    base_model = impl.model
    snap = _snapshot_model(base_model)
    was_gradient_checkpointing = snap["checkpointing"]
    if backbone.adapter is not None and (
            os.path.realpath(train.warm_start) != os.path.realpath(backbone.adapter.path)):
        raise ValueError("For a backbone with an adapter, warm_start must reference that adapter path.")
    pad_id = impl.pad_id
    model = device = None
    original_adapter_state = None

    def batches(ids):
        for start in range(0, len(ids), train.batch_size):
            part = ids[start:start + train.batch_size]
            seqs = [examples[i][0] + examples[i][1] for i in part]
            prompt_lens = [len(examples[i][0]) for i in part]
            width = max(map(len, seqs))
            input_ids = torch.full((len(part), width), pad_id, dtype=torch.long)
            attention = torch.zeros((len(part), width), dtype=torch.long)
            targets = torch.full((len(part), width), -100, dtype=torch.long)
            for row, (seq, prompt_len) in enumerate(zip(seqs, prompt_lens)):
                input_ids[row, :len(seq)] = torch.tensor(seq, dtype=torch.long)
                attention[row, :len(seq)] = 1
                targets[row, prompt_len:len(seq)] = torch.tensor(seq[prompt_len:], dtype=torch.long)
            yield input_ids.to(device), attention.to(device), targets.to(device)

    def n_supervised(ids):
        """Supervised tokens per micro-batch, counted as the shifted causal-LM loss counts them."""
        return [sum(len(examples[i][0]) + len(examples[i][1]) - max(len(examples[i][0]), 1)
                    for i in ids[start:start + train.batch_size])
                for start in range(0, len(ids), train.batch_size)]

    def evaluate(ids):
        if not ids:
            return None
        model.eval()
        total_loss, total_tokens = 0.0, 0
        with torch.inference_mode():
            for input_ids, attention, targets in batches(ids):
                out = model(input_ids=input_ids, attention_mask=attention, labels=targets,
                            use_cache=False)
                count = int((targets[:, 1:] != -100).sum().item())
                if not torch.isfinite(out.loss):
                    raise FloatingPointError("Validation loss is not finite; no adapter was saved. "
                                             "Check the data, learning rate and dtype (fp16 can overflow).")
                total_loss += float(out.loss) * count
                total_tokens += count
        return total_loss / max(total_tokens, 1)

    best_loss, best_state = float("inf"), None
    try:   # every mutation of the backbone happens in here, so a failure anywhere restores it
        if backbone.adapter is not None:
            model = base_model
            for name, param in model.named_parameters():
                if "lora_" in name:
                    param.requires_grad_(True)
        else:
            if train.warm_start:
                from peft import PeftModel
                model = PeftModel.from_pretrained(base_model, train.warm_start, is_trainable=True)
            else:
                config = LoraConfig(task_type=TaskType.CAUSAL_LM, r=lora.r, lora_alpha=lora.alpha,
                                    lora_dropout=lora.dropout, target_modules=chosen, bias="none")
                model = get_peft_model(base_model, config)
        impl.model = model
        model.config.use_cache = False
        if train.gradient_checkpointing:
            on = (getattr(model, "activation_checkpointing_enable", None)
                  or model.gradient_checkpointing_enable)
            if not was_gradient_checkpointing:
                on()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
        trainable = [p for p in model.parameters() if p.requires_grad]
        if not trainable:
            raise ValueError("No trainable LoRA weights were found.")
        if backbone.adapter is not None:
            original_adapter_state = {
                name: param.detach().cpu().clone()
                for name, param in model.named_parameters() if param.requires_grad
            }
        optimizer = torch.optim.AdamW(trainable, lr=train.lr)
        device = next(model.parameters()).device

        for _epoch in range(train.epochs):
            model.train()
            order = train_ids.copy()
            rng.shuffle(order)
            weights = _accum_weights(n_supervised(order), train.grad_accum)
            optimizer.zero_grad(set_to_none=True)
            step_in_group = 0
            for batch_index, (input_ids, attention, targets) in enumerate(batches(order), 1):
                out = model(input_ids=input_ids, attention_mask=attention, labels=targets,
                            use_cache=False)
                if not torch.isfinite(out.loss):
                    raise FloatingPointError(
                        f"Training loss is not finite (epoch {_epoch + 1}, batch {batch_index}); no adapter "
                        f"was saved. Lower the learning rate or check the data and dtype "
                        f"(fp16 can overflow).")
                (out.loss * weights[batch_index - 1]).backward()
                step_in_group += 1
                if step_in_group == train.grad_accum or batch_index == len(weights):
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    if not all(bool(torch.isfinite(p).all()) for p in trainable):
                        raise FloatingPointError(
                            f"LoRA weights are not finite after an optimizer step (epoch {_epoch + 1}, "
                            f"batch {batch_index}); no adapter was saved. Lower the learning rate or "
                            f"check the data and dtype.")
                    optimizer.zero_grad(set_to_none=True)
                    step_in_group = 0
            score = evaluate(val_ids) if val_ids else None
            if score is None:
                best_state = {n: p.detach().cpu().clone() for n, p in model.named_parameters()
                              if p.requires_grad}
            elif score < best_loss:
                best_loss = score
                best_state = {n: p.detach().cpu().clone() for n, p in model.named_parameters()
                              if p.requires_grad}
        if best_state is None:
            raise RuntimeError("LoRA training produced no checkpoint.")
        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.requires_grad:
                    param.copy_(best_state[name].to(device=param.device, dtype=param.dtype))
        ref = _publish(model, Path(train.output_dir),
                       {**effective, "seed": seed, "epochs": train.epochs, "lr": train.lr,
                        "warm_start": train.warm_start})
    finally:
        failures: list[str] = []
        if model is not None and backbone.adapter is not None and original_adapter_state:
            # Continue-training an already adapted Backbone must not mutate its loaded adapter.
            try:
                with torch.no_grad():
                    for name, param in model.named_parameters():
                        if name in original_adapter_state:
                            param.copy_(original_adapter_state[name].to(device=param.device,
                                                                        dtype=param.dtype))
            except Exception as e:             # noqa: BLE001
                failures.append(f"adapter weights: {e!r}")
        # A fresh adapter replaces target Linear modules in place (also when construction fails
        # half-way): put the original layers back so the caller gets the frozen base model.
        failures += _restore_model(base_model, snap, unwrap=backbone.adapter is None)
        if backbone.adapter is None and any(
                True for m in base_model.modules() if _is_tuner_layer(m)):
            failures.append("LoRA modules could not be removed")
        impl.model = base_model
        if failures:
            backbone._invalid = ("adapt() could not restore the base model (" + "; ".join(failures)
                                 + "); reload the backbone")
            warnings.warn(f"adapt(): {backbone._invalid}", RuntimeWarning, stacklevel=2)
    return ref
