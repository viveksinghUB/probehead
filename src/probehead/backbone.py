"""Backbone: a model you choose + a prompt, read at the decision token.

The library ships no weights. ``Backbone("Qwen/Qwen3-4B", prompt)`` loads your
model through a *model adapter*, which turns a record into model inputs and
returns hidden states at the last prompt token. A new model family needs one
adapter; the rest of the library doesn't change.
"""
from __future__ import annotations

import copy
import functools
import operator
import os
import threading
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .data import Dataset
from .features import FeatureCache, Features, check_layer
from .ids import BackboneID, short_hash
from .metrics import check_count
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
_FACTORY_NAMES: dict[int, tuple[Callable, str]] = {}       # id(factory) -> (factory, explicit name)


def register_adapter(matches: Callable[[str, str | None], bool],
                     factory: Callable[..., ModelAdapter], *, name: str | None = None) -> None:
    """Register an adapter for ``matches(model_id, modality)``. Later registrations win.

    Register before building the ``Backbone``: the factory is looked up then, and ``name`` is part of
    the backbone key (default: the factory's module and qualified name). Give two lambdas different
    names, and change the name when you change what the adapter computes, so old caches and heads are
    not reused."""
    if name is not None:
        if not isinstance(name, str) or not name:
            raise ValueError(f"name must be a non-empty string; got {name!r}.")
        _FACTORY_NAMES[id(factory)] = (factory, name)
    _REGISTRY.insert(0, (matches, factory))


def _find_factory(model_id: str, modality: str | None):
    return next((factory for matches, factory in _REGISTRY if matches(model_id, modality)), None)


def _factory_name(factory) -> str:
    """How a registered factory enters the backbone key; "" for the built-in ones."""
    known = _FACTORY_NAMES.get(id(factory))
    if known is not None and known[0] is factory:
        return known[1]
    f = factory.func if isinstance(factory, functools.partial) else factory
    module = getattr(f, "__module__", "") or ""
    if module.startswith("probehead."):
        return ""
    return f"{module}.{getattr(f, '__qualname__', type(f).__qualname__)}"


def resolve_adapter(model_id: str, modality: str | None = None, **options) -> ModelAdapter:
    factory = _find_factory(model_id, modality)
    if factory is not None:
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


def _unreadable_settings(adapter) -> list[str]:
    """Constructor settings ``_ctor_settings`` can't see, so they can't be part of the key."""
    import inspect
    seen = _ctor_settings(adapter)
    return [n for n, p in inspect.signature(type(adapter).__init__).parameters.items()
            if n != "self" and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD) and n not in seen]


def _options_fingerprint(model_adapter, options: dict, factory: str = "") -> str:
    """Everything that changes features but isn't the model id or prompt."""
    if model_adapter is not None:   # a ready-made adapter: its class + constructor settings
        opts = {"adapter": f"{type(model_adapter).__module__}.{type(model_adapter).__qualname__}",
                **_ctor_settings(model_adapter)}
    else:
        opts = {"registered_adapter": factory, "options": options} if factory else options
    return short_hash(opts) if opts else ""


_IDENTITY = frozenset({"id", "model", "prompt", "modality", "frames", "pooling", "dtype", "revision",
                       "adapter", "adapter_options"})


def _check_ids(ids) -> list:
    ids = list(ids)
    if not ids:
        raise ValueError("No records: ids is empty (pass ids=None for all records).")
    return ids


def _check_batch_size(batch_size) -> int:
    if isinstance(batch_size, (bool, np.bool_)):
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}.")
    try:
        n = operator.index(batch_size)
    except TypeError:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}.") from None
    if n < 1:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}.")
    return n


def _layer_list(layers) -> list[int]:
    """Requested layers as sorted unique positive ints (rejects bools, floats like 1.5 and an empty list)."""
    if isinstance(layers, (str, bytes)) or not hasattr(layers, "__iter__"):
        raise TypeError(f"layers must be 'auto' or a list of layer numbers, got {layers!r}.")
    out = [check_layer(k) for k in layers]
    if not out:
        raise ValueError("layers is empty; pass 'auto' or at least one layer number.")
    return sorted(set(out))


def auto_layers(num_layers: int) -> list[int]:
    """Candidate cut depths: from half depth to full depth."""
    fr = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
    return sorted({max(1, round(num_layers * f)) for f in fr})


def _exclusive(fn):
    """Run a method holding the backbone's lifecycle lock.

    Extraction and generation checks read the model through hooks, so ``truncate`` (and ``adapt``,
    which swaps weights) must wait until they finish. The lock is re-entrant. Consequence: calls on
    one backbone from several threads run one at a time (they were already serialised per model by
    the hook lock), so threads gain no throughput on a shared Backbone.
    """
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        with self._lifecycle:
            return fn(self, *args, **kwargs)
    return wrapper


class Backbone:
    """A frozen model + prompt.

    modality: "text", "vision" or None (auto: names containing "-vl", "_vl", "vl-", "vision" or
    "omni", in any case, use the vision adapter, others the text adapter). Multimodal families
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
        model = os.fspath(model)
        frames = check_count(frames, "frames")
        # identity-bearing settings are read-only: the backbone key is computed from them once
        self._pooling = pooling
        self._model, self._prompt, self._modality = model, prompt, modality
        self._frames, self._dtype, self.device = frames, dtype, device
        self._revision, self._adapter = revision, adapter
        self._impl = model_adapter
        self._custom_adapter = model_adapter is not None
        self._adapter_options = copy.deepcopy(dict(adapter_options or {}))
        self._factory = None if self._custom_adapter else _find_factory(model, modality)
        if self._custom_adapter:
            hidden = _unreadable_settings(model_adapter)
            if hidden:
                warnings.warn(f"{type(model_adapter).__name__}: constructor settings {hidden} are not "
                              f"readable as same-named simple attributes, so the backbone key ignores "
                              f"them. Two adapters differing only in those would share caches and heads.",
                              stacklevel=2)
        self._id = BackboneID(model=model, prompt_hash=prompt.hash, frames=frames, dtype=dtype,
                             revision=revision, adapter_hash=adapter.hash if adapter else None,
                             modality=modality or "auto", pooling=pooling,
                             options_hash=_options_fingerprint(
                                 model_adapter, self.adapter_options,
                                 _factory_name(self._factory) if self._factory is not None else ""))
        self._settings = _options_fingerprint(model_adapter, {}) if self._custom_adapter else None
        self._lock_ = None            # lifecycle lock, created on first use (kept out of pickles)
        self._loaded = False
        self._invalid: str | None = None
        self.full_layers: int | None = None
        self.truncated_at: int | None = None

    id = property(lambda self: self._id)

    @property
    def key(self) -> str:
        return self._id.key

    model = property(lambda self: self._model)
    prompt = property(lambda self: self._prompt)
    modality = property(lambda self: self._modality)
    frames = property(lambda self: self._frames)
    pooling = property(lambda self: self._pooling)
    dtype = property(lambda self: self._dtype)
    revision = property(lambda self: self._revision)
    adapter = property(lambda self: self._adapter)
    # a copy, so mutating the returned dict can't change settings behind the (already computed) key
    adapter_options = property(lambda self: copy.deepcopy(self._adapter_options))

    def __setattr__(self, name, value):
        if name in _IDENTITY:
            raise AttributeError(f"Backbone.{name} is part of the backbone key and can't be changed; "
                                 f"construct a new Backbone(...) instead.")
        super().__setattr__(name, value)

    _LOCK_GUARD = threading.Lock()

    @property
    def _lifecycle(self):
        """Re-entrant lock serialising load and truncate; created lazily so copies and pickles skip it."""
        lock = self.__dict__.get("_lock_")
        if lock is None:
            with Backbone._LOCK_GUARD:
                lock = self.__dict__.get("_lock_")
                if lock is None:
                    lock = threading.RLock()
                    self.__dict__["_lock_"] = lock
        return lock

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_lock_"] = None
        if not self._loaded:                     # registered factories may be lambdas: look it up again
            state["_factory"] = None
            state["_refind"] = True
        return state

    def __setstate__(self, state):
        refind = state.pop("_refind", False)
        self.__dict__.update(state)
        if refind and not self._custom_adapter:
            self._factory = _find_factory(self._model, self._modality)

    def __repr__(self) -> str:
        cut = f" · serving layers 1–{self.truncated_at}" if self.truncated_at else ""
        return f"Backbone({self.id.describe()}{cut})"

    def _ensure_loaded(self) -> ModelAdapter:
        self._check_settings()
        if self._loaded and not self._invalid and self._impl is not None:
            return self._impl
        with self._lifecycle:
            return self._ensure_loaded_locked()

    def _check_settings(self) -> None:
        """A custom adapter's settings are part of the key, so they must not change afterwards."""
        if self._custom_adapter and _options_fingerprint(self._impl, {}) != self._settings:
            raise RuntimeError(f"The settings of this {type(self._impl).__name__} changed after the Backbone "
                               f"was built, so its key no longer describes it; construct a new Backbone.")

    def _ensure_loaded_locked(self) -> ModelAdapter:
        if self._invalid:
            raise RuntimeError(self._invalid)
        if self._impl is None:
            if self._factory is None:
                if _find_factory(self.model, self.modality) is not None:
                    raise RuntimeError("The adapter for this model was registered after the Backbone was "
                                       "built; construct the Backbone again so its key includes the adapter.")
                resolve_adapter(self.model, self.modality)       # raises: no adapter for this model
            self._impl = self._factory(**self.adapter_options)
        if not self._loaded:
            if self.adapter is not None:
                from .adapt import hash_adapter_dir
                now = hash_adapter_dir(self.adapter.path)
                if now != self.adapter.hash:
                    raise ValueError(f"The adapter at {self.adapter.path!r} changed since it was "
                                     f"referenced (hash {self.adapter.hash} -> {now}); reload it with "
                                     f"load_adapter() so features are keyed by what is actually loaded.")
            self._impl.load(self.model, dtype=self.dtype, device=self.device, revision=self.revision,
                            adapter_path=self.adapter.path if self.adapter else None)
            if self._custom_adapter:             # load() may fill in settings (e.g. the real depth)
                self._settings = _options_fingerprint(self._impl, {})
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
        Generation-based checks are unavailable afterwards if any layer was removed.
        """
        layer = check_layer(layer)
        with self._lifecycle:
            impl = self._ensure_loaded()
            if not hasattr(impl, "truncate"):
                raise NotImplementedError(f"{type(impl).__name__} can't truncate.")
            if self.truncated_at is not None and layer > self.truncated_at:
                raise ValueError(f"Already truncated at {self.truncated_at}; reload to go deeper.")
            impl.truncate(layer)
            self.truncated_at = layer
            if self._custom_adapter:
                self._settings = _options_fingerprint(impl, {})
            return self

    # ------------------------------------------------------------ checks
    @_exclusive
    def _answer_scores(self, data, ids, yes, no, batch_size):
        batch_size = _check_batch_size(batch_size)
        impl = self._ensure_loaded()
        if not hasattr(impl, "answer_scores"):
            raise NotImplementedError(f"{type(impl).__name__} has no answer_scores().")
        if self.truncated_at is not None and self.truncated_at < (self.full_layers or 0):
            raise RuntimeError("This backbone is truncated; generation checks need the full model.")
        yes_id, no_id = impl.token_id(yes), impl.token_id(no)
        if yes_id == no_id:
            raise ValueError(f"yes={yes!r} and no={no!r} are the same token; pick two different answers.")
        parts = []
        for b in range(0, len(ids), batch_size):
            recs = [data.record(i) for i in ids[b:b + batch_size]]
            parts.append(impl.answer_scores(recs, self.prompt, frames=self.frames, input_col=data.input_col,
                                            text_col=data.text_col, yes_id=yes_id, no_id=no_id))
        return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

    def verify_readout(self, data: Dataset, yes: str, no: str, *, n: int = 8,
                       ids: list[str] | None = None, batch_size: int = 4, tol: float = 0.02) -> dict:
        """A generation-path consistency diagnostic.

        Generation's P(yes | yes or no) is a fixed linear head on the final hidden state at the
        last prompt token: sigma((w_yes - w_no) . norm(h_L) / s), with h_L the last layer's raw
        residual, norm the final norm and s the model's logit scaling (1 for most models).
        This checks that the model's own generation scores match that identity on ``n`` records,
        on the generation path, at the position where the answer opener ends. It does not establish
        that this position is semantically the decision point, and it does not exercise
        ``extract`` or the layer hooks (probes read the raw residual after layer k, before the
        final norm, pooled as configured), so it says nothing about the features themselves.
        """
        from .calibrate import sigmoid as sig
        if isinstance(n, bool) or operator.index(n) < 1:
            raise ValueError(f"n must be a positive integer, got {n!r}.")
        ids = _check_ids(data.ids if ids is None else ids)[:n]
        s = self._answer_scores(data, ids, yes, no, batch_size)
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
        s = self._answer_scores(data, _check_ids(data.ids if ids is None else ids), yes, no, batch_size)
        return s["z_gen"] if logit else s["p_gen"]

    # ------------------------------------------------------------ extraction
    @_exclusive
    def extract(self, data: Dataset, layers: list[int] | str = "auto", *, cache: str | None = None,
                batch_size: int = 4, ids: list[str] | None = None, progress: bool = True,
                checkpoint_every: int = 200) -> Features:
        """One forward pass per batch; hidden states at every requested layer.

        With ``cache``, features are stored under the backbone key and only
        missing records are computed on the next call. The cache is also saved every
        ``checkpoint_every`` batches, so an interrupted run resumes where it stopped.
        """
        batch_size = _check_batch_size(batch_size)
        impl = self._ensure_loaded()
        total = self.full_layers or impl.num_layers
        if layers == "auto" and self.truncated_at is not None:
            layers = [self.truncated_at]          # a truncated model serves one layer
        want_layers = auto_layers(total) if layers == "auto" else _layer_list(layers)
        bad = [k for k in want_layers if not 1 <= k <= impl.num_layers]
        if bad:
            raise ValueError(f"Layers {bad} out of range 1..{impl.num_layers}"
                             + (f" (truncated at {self.truncated_at})" if self.truncated_at else ""))
        hidden_size = getattr(impl, "hidden_size", None)
        hidden_size = hidden_size if isinstance(hidden_size, int) and hidden_size > 0 else None
        step = (2 if self.pooling == "last+mean" else 1) * (hidden_size or 1)
        want_ids = [str(i) for i in (ids if ids is not None else data.ids)]
        if not want_ids:
            raise ValueError("No records to extract.")
        if len(set(want_ids)) != len(want_ids):
            raise ValueError("ids contains duplicates")

        data.validate()
        store = (FeatureCache(cache, self.key, total, self.pooling, getattr(impl, "resolved_revision", None))
                 if cache else None)
        if store:                                 # cache hits must be what this backbone would compute
            hidden = getattr(impl, "hidden_size", None)
            store.check(want_layers, hidden if isinstance(hidden, int) and hidden > 0 else None)
        # cache rows are keyed by content, not just id: edited records or a different text_col recompute
        ck = ({i: data.content_key(i, self.prompt.include_text) for i in want_ids} if store else {})
        missing_keys = set(store.missing([ck[i] for i in want_ids], want_layers)) if store else set()
        todo = [i for i in want_ids if ck[i] in missing_keys] if store else want_ids
        fresh: dict[int, list] = {k: [] for k in want_layers}
        done_ids: list[str] = []
        widths: dict[int, int] = {}               # feature width per layer, kept across checkpoints
        n_done = 0

        def flush():
            if store and done_ids:
                for k in want_layers:
                    store.write(k, [ck[i] for i in done_ids], np.concatenate(fresh[k]))

        for b in range(0, len(todo), batch_size):
            batch = [data.record(i) for i in todo[b:b + batch_size]]
            res = impl.readout(batch, self.prompt, frames=self.frames, layers=want_layers,
                               input_col=data.input_col, text_col=data.text_col, pooling=self.pooling)
            # copied: an adapter may reuse its output buffer for the next batch
            arrs = {k: np.array(res[k], dtype=np.float32) for k in want_layers}
            for k, arr in arrs.items():           # validate the whole batch before keeping any of it
                width = widths.get(k)
                if (arr.ndim != 2 or arr.shape[0] != len(batch) or arr.shape[1] == 0
                        or width not in (None, arr.shape[1])):
                    flush()                       # keep the good batches already done
                    raise ValueError(f"{type(impl).__name__}.readout returned shape {arr.shape} at layer {k} "
                                     f"for a batch of {len(batch)}; expected ({len(batch)}, "
                                     f"{width or 'n_features > 0'}): 2-D, one row per record, the same "
                                     f"width in every batch.")
                if arr.shape[1] % step:
                    flush()
                    raise ValueError(
                        f"{type(impl).__name__}.readout returned width {arr.shape[1]} at layer {k}, "
                        f"which does not fit pooling='{self.pooling}'"
                        + (f" with hidden size {hidden_size}" if hidden_size else "")
                        + (": 'last+mean' vectors must be two equal halves." if not hidden_size
                           and self.pooling == "last+mean" else "."))
                if not np.isfinite(arr).all():
                    bad_ids = [batch[j][data.id_col] for j in np.where(~np.isfinite(arr).all(1))[0]]
                    flush()                       # keep the good batches already done
                    raise FloatingPointError(
                        f"Non-finite features at layer {k} for {bad_ids[:5]} (dtype={self.dtype}). "
                        f"This is usually fp16 overflow: use dtype='bf16' (Ampere+ GPUs) or 'fp32'.")
            for k, arr in arrs.items():
                fresh[k].append(arr)
                widths[k] = arr.shape[1]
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
