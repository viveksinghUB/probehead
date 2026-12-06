"""Cached hidden states, keyed by backbone.

``Features`` holds, for each requested layer, one vector per record: the hidden
state of the last prompt token after that many decoder layers. Because the
decoder is causal, layer k's vector is exactly what a k-layer model would
produce, so one pass gives every candidate cut depth.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np

from .ids import check_same


@dataclass
class FeatureView:
    """Features at one layer: the input to heads."""
    X: np.ndarray            # (n, d), float32
    ids: list[str]
    layer: int
    backbone_key: str

    def rows(self, ids: list[str]) -> np.ndarray:
        pos = {i: n for n, i in enumerate(self.ids)}
        missing = [i for i in ids if i not in pos]
        if missing:
            raise KeyError(f"{len(missing)} ids have no features, e.g. {missing[:3]}")
        return self.X[[pos[i] for i in ids]]


@dataclass
class Features:
    ids: list[str]
    layers: dict[int, np.ndarray]   # layer -> (n, d)
    backbone_key: str
    num_layers: int                 # total decoder layers in the full model

    def at(self, layer: int) -> FeatureView:
        if layer not in self.layers:
            raise KeyError(f"Layer {layer} not extracted; have {sorted(self.layers)}")
        return FeatureView(self.layers[layer], self.ids, layer, self.backbone_key)

    @property
    def available_layers(self) -> list[int]:
        return sorted(self.layers)

    # ---------- cache ----------
    @staticmethod
    def cache_path(cache_dir: str, backbone_key: str) -> str:
        return os.path.join(cache_dir, backbone_key)

    def save(self, cache_dir: str) -> str:
        d = self.cache_path(cache_dir, self.backbone_key)
        os.makedirs(d, exist_ok=True)
        np.savez(os.path.join(d, "features.npz"), **{f"L{k}": v for k, v in self.layers.items()})
        with open(os.path.join(d, "meta.json"), "w") as f:
            json.dump({"ids": self.ids, "backbone_key": self.backbone_key,
                       "num_layers": self.num_layers}, f)
        return d

    @classmethod
    def load(cls, cache_dir: str, backbone_key: str) -> Features | None:
        d = cls.cache_path(cache_dir, backbone_key)
        meta_p = os.path.join(d, "meta.json")
        if not os.path.exists(meta_p):
            return None
        with open(meta_p) as f:
            meta = json.load(f)
        check_same(backbone_key, meta["backbone_key"], "Feature cache")
        z = np.load(os.path.join(d, "features.npz"))
        layers = {int(k[1:]): z[k] for k in z.files}
        return cls(meta["ids"], layers, meta["backbone_key"], meta["num_layers"])

    def merge(self, other: Features) -> Features:
        """Add rows (new ids) and/or layers from ``other`` (same backbone)."""
        check_same(self.backbone_key, other.backbone_key, "Feature cache")
        ids = list(self.ids)
        new_ids = [i for i in other.ids if i not in set(ids)]
        layers = {}
        for k in set(self.layers) & set(other.layers):
            opos = {i: n for n, i in enumerate(other.ids)}
            extra = other.layers[k][[opos[i] for i in new_ids]] if new_ids else other.layers[k][:0]
            layers[k] = np.concatenate([self.layers[k], extra])
        return Features(ids + new_ids, layers, self.backbone_key, self.num_layers)

    def subset(self, ids: list[str], layers: list[int]) -> Features:
        pos = {i: n for n, i in enumerate(self.ids)}
        idx = [pos[i] for i in ids]
        return Features(list(ids), {k: self.layers[k][idx] for k in layers},
                        self.backbone_key, self.num_layers)
