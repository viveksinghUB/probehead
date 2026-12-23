"""Identity of a backbone and of everything derived from it.

Every cached feature file, head and exported bundle is stamped with a
``BackboneID`` key. Loading a head against features from a different backbone
(another base model, another LoRA adapter, another prompt, frame count or
dtype) raises ``BackboneMismatch`` instead of silently giving wrong answers.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, replace

# Bump when the meaning of cached features changes, so old caches are never reused.
FEATURE_VERSION = "1"


class BackboneMismatch(ValueError):
    """Raised when artifacts built for one backbone are used with another."""


def short_hash(obj) -> str:
    blob = json.dumps(obj, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12]


def is_commit(revision) -> bool:
    """Whether a revision is a full commit hash, i.e. can't move like a branch or tag."""
    return isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{40}", revision) is not None


@dataclass(frozen=True)
class BackboneID:
    model: str                       # e.g. "Qwen/Qwen2.5-VL-7B-Instruct"
    prompt_hash: str                 # hash of the Prompt (question + answer opener)
    frames: int                      # frames sampled per video (VLMs)
    dtype: str                       # "bf16", "fp32", ...
    revision: str | None = None      # model revision / commit, if pinned
    adapter_hash: str | None = None  # LoRA adapter hash, None for the frozen base
    modality: str = "auto"          # "text", "vision" or "auto"
    pooling: str = "last"           # "last", "mean" or "last+mean"
    options_hash: str = ""          # adapter options (max tokens, resolution, chat template kwargs, ...)
    feature_version: str = FEATURE_VERSION

    @property
    def key(self) -> str:
        return short_hash(asdict(self))

    def with_adapter(self, adapter_hash: str) -> BackboneID:
        return replace(self, adapter_hash=adapter_hash)

    def describe(self) -> str:
        a = f" + adapter {self.adapter_hash}" if self.adapter_hash else " (frozen)"
        p = "" if self.pooling == "last" else f" · pooling {self.pooling}"
        return f"{self.model}{a} · {self.frames} frames · {self.dtype}{p} · key {self.key}"


def check_same(expected: str, got: str, what: str) -> None:
    if expected != got:
        raise BackboneMismatch(
            f"{what} was built for backbone {expected}, but these features come from "
            f"backbone {got}. Re-extract features or refit the heads for this backbone."
        )
