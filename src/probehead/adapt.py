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
import os
from dataclasses import dataclass, field

from .backbone import AdapterRef, Backbone
from .data import Dataset

TARGETS = ("decision", "decision+reason")


@dataclass(frozen=True)
class LoRA:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    targets: tuple[str, ...] = ("attn", "mlp")   # "attn", "mlp", "vision"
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
                                In probehead this was worth ~+0.01 AUROC.
    """
    lora = lora or LoRA()
    train = train or TrainConfig()
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}")
    if target == "decision+reason" and not reason_col:
        raise ValueError("target='decision+reason' needs reason_col= (a column with short reasons).")
    if backbone.adapter is not None and train.warm_start is None:
        raise ValueError("This backbone already has an adapter; pass train.warm_start to continue it.")
    raise NotImplementedError(
        "LoRA training lands in v0.2 (PEFT-based, decision target, single GPU). "
        "Until then, train an adapter with PEFT and use probehead.load_adapter(path)."
    )
