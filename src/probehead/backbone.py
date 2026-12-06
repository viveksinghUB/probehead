"""Backbone: a model you choose + a prompt, read at the decision token.

The library ships no weights. ``Backbone("Qwen/Qwen3-4B", prompt)`` loads your
model through a *model adapter*, which turns a record into model inputs and
returns hidden states at the last prompt token. A new model family needs one
adapter; the rest of the library doesn't change.
"""
from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .data import Dataset
from .features import FeatureCache, Features
from .ids import BackboneID, short_hash
from .prompt import Prompt


# ---------------------------------------------------------------- adapters
class ModelAdapter(ABC):
    """How to run one model family. See ``probehead.adapters`` for implementations."""

    num_layers: int   # decoder layers in the (possibly truncated) model
    hidden_size: int

    @abstractmethod
    def load(self, model_id: str, *, dtype: str, device: str | None,
             revision: str | None, adapter_path: str | None) -> None:
        """Load weights (and a LoRA adapter, if given)."""

    @abstractmethod
    def readout(self, records: list[dict], prompt: Prompt, *, frames: int, layers: list[int],
                input_col: str, text_col: str | None, pooling: str = "last") -> dict[int, np.ndarray]:
        """For a batch of records return {layer: (batch, features) float32}.

        ``layer`` = number of decoder layers applied (1..num_layers). pooling "last" is
        the hidden state of the last prompt token (the end of the answer opener);
        "mean" averages all real tokens; "last+mean" concatenates both.
        """

    # Optional: token_id / answer_scores (readout check, zero-shot baseline) and truncate.


_REGISTRY: list[tuple[Callable[[str, str | None], bool], Callable[..., ModelAdapter]]] = []


def register_adapter(matches: Callable[[str, str | None], bool],
                     factory: Callable[..., ModelAdapter]) -> None:
    """Register an adapter for ``matches(model_id, modality)``. Later registrations win."""
    _REGISTRY.insert(0, (matches, factory))


def resolve_adapter(model_id: str, modality: str | None = None, **options) -> ModelAdapter:
    for matches, factory in _REGISTRY:
        if matches(model_id, modality):
            return factory(**options)
    raise ValueError(f"No model adapter for '{model_id}' (modality={modality!r}). "
                     f"Pass model_adapter=... or register one with probehead.register_adapter().")


@dataclass(frozen=True)
class AdapterRef:
    """A trained LoRA adapter on disk, identified by a content hash."""
    path: str
    hash: str


_SIMPLE = (str, int, float, bool, type(None), tuple, list, dict)


def _ctor_settings(adapter) -> dict:
    """An adapter's constructor settings, read back from same-named attributes.

    Runtime state (the loaded model, tokenizer, modules) is never included, so a loaded and
    an unloaded adapter with the same settings give the same backbone key.
    """
    import inspect
    params = [p for n, p in inspect.signature(type(adapter).__init__).parameters.items()
              if n != "self" and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
    return {p.name: getattr(adapter, p.name) for p in params
            if hasattr(adapter, p.name) and isinstance(getattr(adapter, p.name), _SIMPLE)}


def _options_fingerprint(model_adapter, options: dict) -> str:
    """Everything that changes features but isn't the model id or prompt."""
    if model_adapter is not None:   # a ready-made adapter: its class + constructor settings
        opts = {"adapter": f"{type(model_adapter).__module__}.{type(model_adapter).__qualname__}",
                **_ctor_settings(model_adapter)}
    else:
        opts = options
    return short_hash(opts) if opts else ""


def auto_layers(num_layers: int) -> list[int]:
    """Candidate cut depths: from half depth to full depth."""
    fr = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
    return sorted({max(1, round(num_layers * f)) for f in fr})


class Backbone:
    """A frozen model + prompt.

    modality: "text", "vision" or None (auto: names containing "VL", "vision" or
    "omni" use the vision adapter, others the text adapter). Multimodal families
    such as Qwen4 serve both: pass modality="vision" for images and video.
    """

    def __init__(self, model: str, prompt: Prompt, *, modality: str | None = None, frames: int = 6,
                 pooling: str = "last",
                 dtype: str = "bf16", device: str | None = None, revision: str | None = None,
                 adapter: AdapterRef | None = None, model_adapter: ModelAdapter | None = None,
                 adapter_options: dict | None = None):
        if modality not in (None, "text", "vision"):
            raise ValueError("modality must be 'text', 'vision' or None")
        if pooling not in ("last", "mean", "last+mean"):
            raise ValueError("pooling must be 'last', 'mean' or 'last+mean'")
        self.pooling = pooling
        self.model, self.prompt, self.modality = model, prompt, modality
        self.frames, self.dtype, self.device = frames, dtype, device
        self.revision, self.adapter = revision, adapter
        self._impl = model_adapter
        self._custom_adapter = model_adapter is not None
        self.adapter_options = dict(adapter_options or {})
        self.id = BackboneID(model=model, prompt_hash=prompt.hash, frames=frames, dtype=dtype,
                             revision=revision, adapter_hash=adapter.hash if adapter else None,
                             modality=modality or "auto", pooling=pooling,
                             options_hash=_options_fingerprint(model_adapter, self.adapter_options))
        self._loaded = False
        self.full_layers: int | None = None
        self.truncated_at: int | None = None

    @property
    def key(self) -> str:
        return self.id.key

    def __repr__(self) -> str:
        cut = f" · serving layers 1–{self.truncated_at}" if self.truncated_at else ""
        return f"Backbone({self.id.describe()}{cut})"

    def _ensure_loaded(self) -> ModelAdapter:
        if self._impl is None:
            self._impl = resolve_adapter(self.model, self.modality, **self.adapter_options)
        if not self._loaded:
            self._impl.load(self.model, dtype=self.dtype, device=self.device, revision=self.revision,
                            adapter_path=self.adapter.path if self.adapter else None)
            self._loaded = True
            self.full_layers = self._impl.num_layers
        return self._impl

    @property
    def num_layers(self) -> int:
        return self._ensure_loaded().num_layers

    def with_adapter(self, adapter: AdapterRef) -> Backbone:
        """Same base model and prompt plus a LoRA adapter: a *new* backbone key, so
        features, heads and bundles from the frozen base won't load against it."""
        return Backbone(self.model, self.prompt, modality=self.modality, frames=self.frames,
                        pooling=self.pooling,
                        dtype=self.dtype, device=self.device, revision=self.revision, adapter=adapter,
                        adapter_options=self.adapter_options,
                        model_adapter=self._fresh_adapter() if self._custom_adapter else None)

    def _fresh_adapter(self):
        """A new, unloaded instance of the custom adapter with the same constructor settings."""
        import inspect
        impl = self._impl
        settings = _ctor_settings(impl)
        required = [n for n, p in inspect.signature(type(impl).__init__).parameters.items()
                    if n != "self" and p.default is p.empty
                    and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
        if any(n not in settings for n in required):
            raise ValueError(f"Can't rebuild {type(impl).__name__} for the adapter backbone (constructor "
                             f"settings {required} aren't stored as attributes). Build it yourself: "
                             f"Backbone(..., adapter=ref, model_adapter={type(impl).__name__}(...)).")
        return type(impl)(**copy.deepcopy(settings))

    def truncate(self, layer: int) -> Backbone:
        """Drop every decoder layer after ``layer`` (in place) for serving.

        The backbone key is unchanged: a truncated model produces the same layer-k
        features as the full model, so heads fit on cached layer-k features apply.
        Generation-based checks are unavailable afterwards.
        """
        impl = self._ensure_loaded()
        if not hasattr(impl, "truncate"):
            raise NotImplementedError(f"{type(impl).__name__} can't truncate.")
        if self.truncated_at is not None and layer > self.truncated_at:
            raise ValueError(f"Already truncated at {self.truncated_at}; reload to go deeper.")
        impl.truncate(layer)
        self.truncated_at = layer
        return self

    # ------------------------------------------------------------ checks
    def _answer_scores(self, data, ids, yes, no, batch_size):
        impl = self._ensure_loaded()
        if not hasattr(impl, "answer_scores"):
            raise NotImplementedError(f"{type(impl).__name__} has no answer_scores().")
        if self.truncated_at is not None and self.truncated_at < (self.full_layers or 0):
            raise RuntimeError("This backbone is truncated; generation checks need the full model.")
        yes_id, no_id = impl.token_id(yes), impl.token_id(no)
        parts = []
        for b in range(0, len(ids), batch_size):
            recs = [data.record(i) for i in ids[b:b + batch_size]]
            parts.append(impl.answer_scores(recs, self.prompt, frames=self.frames, input_col=data.input_col,
                                            text_col=data.text_col, yes_id=yes_id, no_id=no_id))
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

    def verify_readout(self, data: Dataset, yes: str, no: str, *, n: int = 8,
                       ids: list[str] | None = None, batch_size: int = 4, tol: float = 0.02) -> dict:
        """Prove the readout is the decision point.

        Generation's P(yes) over {yes, no} equals sigmoid((w_yes - w_no) · h_final)
        at the last prompt token: a fixed linear head. If they agree, the library
        reads the right position, and later differences come from your heads.
        """
        ids = (ids or data.ids)[:n]
        s = self._answer_scores(data, ids, yes, no, batch_size)
        sig = lambda z: 1 / (1 + np.exp(-z))  # noqa: E731
        err_norm = float(np.max(np.abs(sig(s["z_head_norm"]) - s["p_gen"])))
        err_raw = float(np.max(np.abs(sig(s["z_head_raw"]) - s["p_gen"])))
        return {"n": len(ids), "max_abs_diff_with_final_norm": err_norm,
                "max_abs_diff_without_norm": err_raw, "passed": min(err_norm, err_raw) <= tol,
                "hidden_state_is": "pre-norm" if err_norm <= err_raw else "post-norm",
                "p_gen": s["p_gen"].round(4).tolist()}

    def zero_shot(self, data: Dataset, yes: str, no: str, *, ids: list[str] | None = None,
                  batch_size: int = 4, logit: bool = False) -> np.ndarray:
        """Generation's P(yes) over {yes, no} for each record: the baseline the heads must beat.

        ``logit=True`` returns the exact log-odds (logit_yes - logit_no) instead, which
        doesn't saturate the way probabilities do: use it for calibration and ranking.
        """
        s = self._answer_scores(data, ids or data.ids, yes, no, batch_size)
        return s["z_gen"] if logit else s["p_gen"]

    # ------------------------------------------------------------ extraction
    def extract(self, data: Dataset, layers: list[int] | str = "auto", *, cache: str | None = None,
                batch_size: int = 4, ids: list[str] | None = None, progress: bool = True,
                checkpoint_every: int = 200) -> Features:
        """One forward pass per batch; hidden states at every requested layer.

        With ``cache``, features are stored under the backbone key and only
        missing records are computed on the next call. The cache is also saved every
        ``checkpoint_every`` batches, so an interrupted run resumes where it stopped.
        """
        impl = self._ensure_loaded()
        total = self.full_layers or impl.num_layers
        if layers == "auto" and self.truncated_at is not None:
            layers = [self.truncated_at]          # a truncated model serves one layer
        want_layers = auto_layers(total) if layers == "auto" else sorted(set(layers))
        bad = [k for k in want_layers if not 1 <= k <= impl.num_layers]
        if bad:
            raise ValueError(f"Layers {bad} out of range 1..{impl.num_layers}"
                             + (f" (truncated at {self.truncated_at})" if self.truncated_at else ""))
        want_ids = [str(i) for i in (ids if ids is not None else data.ids)]
        if not want_ids:
            raise ValueError("No records to extract.")
        if len(set(want_ids)) != len(want_ids):
            raise ValueError("ids contains duplicates")

        store = FeatureCache(cache, self.key, total, self.pooling) if cache else None
        # cache rows are keyed by content, not just id: edited records or a different text_col recompute
        ck = ({i: data.content_key(i, self.prompt.include_text) for i in want_ids} if store else {})
        missing_keys = set(store.missing([ck[i] for i in want_ids], want_layers)) if store else set()
        todo = [i for i in want_ids if ck[i] in missing_keys] if store else want_ids
        fresh: dict[int, list] = {k: [] for k in want_layers}
        done_ids: list[str] = []
        n_done = 0

        def flush():
            if store and done_ids:
                for k in want_layers:
                    store.write(k, [ck[i] for i in done_ids], np.concatenate(fresh[k]))

        for b in range(0, len(todo), batch_size):
            batch = [data.record(i) for i in todo[b:b + batch_size]]
            res = impl.readout(batch, self.prompt, frames=self.frames, layers=want_layers,
                               input_col=data.input_col, text_col=data.text_col, pooling=self.pooling)
            arrs = {k: np.asarray(res[k], dtype=np.float32) for k in want_layers}
            for k, arr in arrs.items():           # validate the whole batch before keeping any of it
                if not np.isfinite(arr).all():
                    bad_ids = [batch[j][data.id_col] for j in np.where(~np.isfinite(arr).all(1))[0]]
                    flush()                       # keep the good batches already done
                    raise FloatingPointError(
                        f"Non-finite features at layer {k} for {bad_ids[:5]} (dtype={self.dtype}). "
                        f"This is usually fp16 overflow: use dtype='bf16' (Ampere+ GPUs) or 'fp32'.")
            for k, arr in arrs.items():
                fresh[k].append(arr)
            done_ids.extend(str(r[data.id_col]) for r in batch)
            n_done += len(batch)
            if progress:
                print(f"\rextract {n_done}/{len(todo)}", end="", flush=True)
            if store and checkpoint_every and (b // batch_size + 1) % checkpoint_every == 0:
                flush()
                fresh, done_ids = {k: [] for k in want_layers}, []
        if progress and todo:
            print()
        if store:
            flush()
            for k in want_layers:
                store.compact(k, min_shards=store.COMPACT_AT + 1)
            got = store.get([ck[i] for i in want_ids], want_layers)
            return Features(want_ids, got.layers, self.key, total, pooling=self.pooling)
        return Features(want_ids, {k: np.concatenate(v) for k, v in fresh.items()}, self.key, total,
                        pooling=self.pooling)
