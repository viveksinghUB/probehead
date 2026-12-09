"""LoRA adaptation of the backbone. Interface fixed now, implementation in v0.2.

Contract (already enforced by the rest of the library):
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
import os
import random
from dataclasses import dataclass, field
from pathlib import Path

from .backbone import AdapterRef, Backbone
from .data import Dataset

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
    h = hashlib.sha256()
    for root, _, files in sorted(os.walk(path)):
        for f in sorted(files):
            with open(os.path.join(root, f), "rb") as fp:
                h.update(f.encode())
                h.update(fp.read())
    return h.hexdigest()[:12]


def load_adapter(path: str) -> AdapterRef:
    """Reference an adapter trained elsewhere (e.g. with PEFT directly)."""
    return AdapterRef(path=path, hash=hash_adapter_dir(path))


def adapt(backbone: Backbone, data: Dataset, *, target: str = "decision",
          reason_col: str | None = None, task: str = "label", lora: LoRA | None = None,
          train: TrainConfig | None = None) -> AdapterRef:
    """Fine-tune a LoRA adapter so the decision token's representation fits your task.

    target="decision"         : learn to write the label after the answer opener.
    target="decision+reason"  : also write a short reason (needs ``reason_col``).
    """
    lora = lora or LoRA()
    train = train or TrainConfig()
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}")
    if target == "decision+reason" and not reason_col:
        raise ValueError("target='decision+reason' needs reason_col= (a column with short reasons).")
    if backbone.adapter is not None and train.warm_start is None:
        raise ValueError("This backbone already has an adapter; pass train.warm_start to continue it.")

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
    if backbone.truncated_at is not None:
        raise ValueError("Cannot adapt a truncated backbone; create an untruncated Backbone first.")
    if train.epochs < 1 or train.batch_size < 1 or train.grad_accum < 1:
        raise ValueError("epochs, batch_size and grad_accum must all be positive.")
    if train.lr <= 0:
        raise ValueError("lr must be positive.")
    if lora.r < 1 or lora.alpha < 1 or not 0 <= lora.dropout < 1:
        raise ValueError("LoRA r and alpha must be positive and dropout must be in [0, 1).")

    extra = train.extra or {}
    seed = int(extra.get("seed", 42))
    rng = random.Random(seed)
    labels = data.labels(task, data.ids)
    usable = {rid: int(y) for rid, y in zip(data.ids, labels) if y in (0, 1)}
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
                if raw is not None:
                    value = str(raw).strip()
                    seen[value] = seen.get(value, 0) + 1
            label_texts[str(y)] = max(seen, key=seen.get) if seen else fallback
    if not isinstance(label_texts, dict) or set(label_texts) < {"0", "1"}:
        raise ValueError("train.extra['label_texts'] must map both '0' and '1' to output strings.")
    label_texts = {0: str(label_texts["0"]), 1: str(label_texts["1"])}
    if not all(label_texts.values()) or label_texts[0] == label_texts[1]:
        raise ValueError("The output strings for labels 0 and 1 must be non-empty and distinct.")

    def make_example(rid):
        record = data.record(rid)
        answer = json.dumps(label_texts[usable[rid]], ensure_ascii=False)[1:-1]
        if target == "decision+reason":
            reason = record.get(reason_col)
            if reason is None or not str(reason).strip():
                raise ValueError(f"Record {rid!r} has no value in reason_col={reason_col!r}.")
            answer += '", "reason": ' + json.dumps(str(reason), ensure_ascii=False)
        else:
            answer += '"}'
        prefix = impl.encode(backbone.prompt, str(record.get(data.input_col, "")))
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
    chosen = []
    for name, module in impl.model.named_modules():
        if not name or not isinstance(module, torch.nn.Linear) or name.rsplit(".", 1)[-1] not in allowed:
            continue
        layer_index = next((idx for prefix, idx in module_layer.items()
                            if name.startswith(prefix + ".")), None)
        if layer_index in layer_ids:
            chosen.append(name)
    if not chosen:
        raise ValueError("No matching linear modules found for the requested LoRA targets/layers.")

    # Keep a base model available on the original Backbone after training. Only LoRA weights
    # are optimized; the frozen weights are restored to their original requires_grad state.
    base_model = impl.model
    base_requires_grad = {id(p): p.requires_grad for p in base_model.parameters()}
    was_training = base_model.training
    was_use_cache = getattr(base_model.config, "use_cache", None)
    was_gradient_checkpointing = getattr(base_model, "is_gradient_checkpointing", False)
    if backbone.adapter is not None:
        if os.path.realpath(train.warm_start) != os.path.realpath(backbone.adapter.path):
            raise ValueError("For a backbone with an adapter, warm_start must reference that adapter path.")
        model = base_model
        for name, param in model.named_parameters():
            if "lora_" in name:
                param.requires_grad_(True)
    else:
        config = LoraConfig(task_type=TaskType.CAUSAL_LM, r=lora.r, lora_alpha=lora.alpha,
                            lora_dropout=lora.dropout, target_modules=chosen, bias="none")
        if train.warm_start:
            from peft import PeftModel
            model = PeftModel.from_pretrained(base_model, train.warm_start, is_trainable=True)
        else:
            model = get_peft_model(base_model, config)
    impl.model = model
    model.config.use_cache = False
    if train.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        impl.model = base_model
        raise ValueError("No trainable LoRA weights were found.")
    original_adapter_state = None
    if backbone.adapter is not None:
        original_adapter_state = {
            name: param.detach().cpu().clone()
            for name, param in model.named_parameters() if param.requires_grad
        }
    optimizer = torch.optim.AdamW(trainable, lr=train.lr)
    device = next(model.parameters()).device
    pad_id = impl.pad_id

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
                total_loss += float(out.loss) * count
                total_tokens += count
        return total_loss / max(total_tokens, 1)

    best_loss, best_state = float("inf"), None
    try:
        for _epoch in range(train.epochs):
            model.train()
            order = train_ids.copy()
            rng.shuffle(order)
            optimizer.zero_grad(set_to_none=True)
            step_in_group = 0
            total_batches = (len(order) + train.batch_size - 1) // train.batch_size
            for batch_index, (input_ids, attention, targets) in enumerate(batches(order), 1):
                out = model(input_ids=input_ids, attention_mask=attention, labels=targets,
                            use_cache=False)
                group_start = ((batch_index - 1) // train.grad_accum) * train.grad_accum
                group_size = min(train.grad_accum, total_batches - group_start)
                (out.loss / group_size).backward()
                step_in_group += 1
                is_last_batch = batch_index == total_batches
                if step_in_group == train.grad_accum or is_last_batch:
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    optimizer.step()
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
        output_dir = Path(train.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(output_dir, safe_serialization=True)
    finally:
        if train.gradient_checkpointing and not was_gradient_checkpointing:
            model.gradient_checkpointing_disable()
        if backbone.adapter is None:
            # PEFT replaces target Linear modules in-place; unload them before returning the
            # original frozen backbone to the caller.
            restored_model = model.unload()
        else:
            # Continue-training an already adapted Backbone must not mutate its loaded adapter.
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in original_adapter_state:
                        param.copy_(original_adapter_state[name].to(device=param.device, dtype=param.dtype))
            restored_model = base_model
        impl.model = restored_model
        restored_model.train(was_training)
        if was_use_cache is not None:
            restored_model.config.use_cache = was_use_cache
        for param in restored_model.parameters():
            if id(param) in base_requires_grad:
                param.requires_grad_(base_requires_grad[id(param)])
    return load_adapter(str(output_dir))
