"""Shared helpers for Hugging Face models (transformers 4.5x and 5.x)."""
from __future__ import annotations

import threading
import weakref

import numpy as np

DTYPES = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}


def load_kwargs(dtype: str, device: str | None) -> dict:
    """``dtype=`` on transformers >= 4.56 (and 5.x), ``torch_dtype=`` before."""
    import torch
    import transformers
    from packaging.version import Version

    if dtype not in DTYPES:
        raise ValueError(f"dtype must be one of {sorted(DTYPES)}")
    key = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    kw = {key: getattr(torch, DTYPES[dtype])}
    if device == "cpu":
        kw["device_map"] = None
    else:
        kw["device_map"] = device or "auto"
    return kw


def decoder_of(model):
    """The language decoder (the module holding ``.layers`` and the final norm)."""
    m = model.get_base_model() if hasattr(model, "get_base_model") else model  # PEFT
    for path in ("model.language_model", "language_model.model", "language_model", "model"):
        obj = m
        try:
            for p in path.split("."):
                obj = getattr(obj, p)
        except AttributeError:
            continue
        if hasattr(obj, "layers"):
            return obj
    if hasattr(m, "get_decoder"):
        d = m.get_decoder()
        if hasattr(d, "layers"):
            return d
    raise AttributeError(f"Can't find decoder layers in {type(m).__name__}: the built-in adapters need a "
                         f"decoder with a .layers list. Pass your own model_adapter= for this architecture.")


def forward_module(model):
    """The module to call for hidden states without computing vocabulary logits."""
    m = model.get_base_model() if hasattr(model, "get_base_model") else model
    return getattr(m, "model", m)


def final_norm(decoder):
    """The decoder's final norm, or None (e.g. Qwen4 ends with a hyper-connection mixer)."""
    for name in ("norm", "final_layernorm", "ln_f", "final_norm"):
        if hasattr(decoder, name):
            return getattr(decoder, name)
    return None


def text_config(model):
    cfg = model.config
    return getattr(cfg, "text_config", cfg)


class _StopForward(Exception):
    pass


POOLINGS = ("last", "mean", "last+mean")


def pool(t, mask, pooling: str):
    """t: (B, T, D) layer output; mask: (B, T) attention mask (1 = real token) or None."""
    import torch

    last = t[:, -1, :].float()
    if pooling == "last":
        return last
    m = (torch.ones(t.shape[:2], device=t.device) if mask is None else mask.to(t.device)).float()
    mean = (t.float() * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True).clamp(min=1.0)  # fp32: no overflow
    return mean if pooling == "mean" else torch.cat([last, mean], dim=-1)


_LOCK_GUARD = threading.Lock()
_MODEL_LOCKS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _model_lock(model) -> threading.Lock:
    """The lock that serialises hook registration and forward passes on ``model``.

    Kept in a module-level registry (not on the model), so the model stays picklable and
    deep-copyable."""
    with _LOCK_GUARD:
        lock = _MODEL_LOCKS.get(model)
        if lock is None:
            lock = _MODEL_LOCKS[model] = threading.Lock()
    return lock


def hooked_readout(model, run, layers: list[int], mask=None, pooling: str = "last") -> dict[int, np.ndarray]:
    """Run ``run()`` and capture the output of decoder layers ``layers``, pooled.

    pooling: "last" (the decision token), "mean" (masked mean over all tokens) or
    "last+mean" (both, concatenated).

    Reading layer outputs directly (instead of ``output_hidden_states``) gives one
    definition of "layer k features" for every architecture: the raw residual
    stream after layer k (for Qwen4 that is all hyper-connection streams). The
    forward pass stops right after the deepest requested layer (early exit).
    Inputs must be left-padded so the last position is the readout token.

    Forward hooks live on the shared model, so one lock per model serialises the whole
    register / run / remove sequence: threads sharing a model take turns, never see each
    other's hooks, and get the same result as a serial run.
    """
    from ..features import check_layer
    dec = decoder_of(model)
    layers = [check_layer(k) for k in layers]
    bad = [k for k in layers if not 1 <= k <= len(dec.layers)]
    if not layers or bad:
        raise ValueError(f"layers must be a non-empty list in 1..{len(dec.layers)}, got {layers}")
    got: dict[int, np.ndarray] = {}
    top = max(layers)

    def make(k):
        def hook(_mod, _inp, out):
            t = out[0] if isinstance(out, (tuple, list)) else out
            got[k] = pool(t, mask, pooling).cpu().numpy()
            if k == top:
                raise _StopForward
        return hook

    with _model_lock(model):
        handles = []
        try:                                   # a failure while registering still removes earlier hooks
            for k in layers:
                handles.append(dec.layers[k - 1].register_forward_hook(make(k)))
            run()
        except _StopForward:
            pass
        finally:
            for h in handles:
                h.remove()
    missing = [k for k in layers if k not in got]
    if missing:
        raise RuntimeError(f"Layers {missing} did not run; is the model truncated below them?")
    return got


def generation_forward(model, enc):
    """A full forward pass for the generation checks, under the same per-model lock as
    ``hooked_readout``, so another Backbone sharing the model can't have hooks on it meanwhile."""
    import torch
    with _model_lock(model), torch.inference_mode():
        return model(**enc, output_hidden_states=True, use_cache=False)


def truncate(model, k: int, num_layers: int) -> None:
    """Keep only the first ``k`` decoder layers, in place (weights for the rest are freed).

    Features are read from layer outputs by hooks, so a truncated model returns
    exactly the layer-k features that ``extract`` cached from the full model.
    """
    import torch

    if not 1 <= k <= num_layers:
        raise ValueError(f"k must be in 1..{num_layers}")
    if k == num_layers:
        return
    dec = decoder_of(model)
    dec.layers = torch.nn.ModuleList(list(dec.layers)[:k])
    for cfg in {id(model.config): model.config, id(text_config(model)): text_config(model)}.values():
        if getattr(cfg, "num_hidden_layers", None):
            cfg.num_hidden_layers = k
        lt = getattr(cfg, "layer_types", None)
        if lt is not None and len(lt) > k:
            cfg.layer_types = list(lt)[:k]


def single_token_id(tokenizer, text: str) -> int:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"Answer '{text}' is {len(ids)} tokens {ids}; pick a single-token answer.")
    return ids[0]


def answer_scores_from(out_logits, last_hidden, model, yes_id, no_id):
    """p_gen from real logits and the two linear-head readings of the last hidden state."""
    import torch

    logits = out_logits[:, -1, :].float()
    w = model.get_output_embeddings().weight
    d = (w[yes_id] - w[no_id]).float()
    scale = getattr(text_config(model), "logits_scaling", None)   # Granite divides logits by this
    if scale:
        d = d / float(scale)
    norm = final_norm(decoder_of(model))
    with torch.inference_mode():
        # layers, final norm and output head may sit on different GPUs (device_map="auto")
        z_raw = last_hidden.float().to(d.device) @ d
        z_norm = z_raw
        if norm is not None:
            at = next((p.device for p in norm.parameters() if p.device.type != "meta"), d.device)
            z_norm = norm(last_hidden.to(at)).float().to(d.device) @ d
    return {"p_gen": torch.softmax(logits[:, [yes_id, no_id]], -1)[:, 0].cpu().numpy(),
            "z_gen": (logits[:, yes_id] - logits[:, no_id]).cpu().numpy(),   # exact log-odds
            "z_head_raw": z_raw.cpu().numpy(), "z_head_norm": z_norm.cpu().numpy()}


def template_kwargs(template, kwargs: dict) -> dict:
    """Keep only options the chat template actually references (e.g. ``enable_thinking``
    for Qwen3/Qwen4); passing unknown ones makes some processors warn or fail."""
    if isinstance(template, dict):
        template = " ".join(str(v) for v in template.values())
    if not template:
        return {}
    return {k: v for k, v in kwargs.items() if k in template}
