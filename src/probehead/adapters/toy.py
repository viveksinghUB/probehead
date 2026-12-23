"""A tiny causal transformer for tests and demos. CPU only, no download.

Inputs are numpy arrays of shape (frames, d_in). The prompt is mapped to a few
deterministic token embeddings appended after the frames, so the last token is
the end of the answer opener, just like a real VLM prompt.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ..backbone import ModelAdapter
from ..ids import short_hash
from ..prompt import Prompt


class _TinyCausal(nn.Module):
    def __init__(self, d_in: int, d: int, n_layers: int, n_prompt_tokens: int):
        super().__init__()
        self.inp = nn.Linear(d_in, d)
        self.prompt_emb = nn.Embedding(4096, d)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=2 * d, dropout=0.0,
                                       batch_first=True, norm_first=True)
            for _ in range(n_layers))
        self.n_prompt_tokens = n_prompt_tokens
        self.norm = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, 64, bias=False)   # a tiny "vocabulary"


class ToyAdapter(ModelAdapter):
    def __init__(self, d_in: int = 16, hidden_size: int = 32, num_layers: int = 8, seed: int = 0):
        self.d_in, self.hidden_size, self.num_layers, self.seed = d_in, hidden_size, num_layers, seed
        self.model = None

    def load(self, model_id, *, dtype, device, revision, adapter_path):
        with torch.random.fork_rng(devices=[]):          # leave the caller's random state alone
            torch.default_generator.manual_seed(int(self.seed))
            self.model = _TinyCausal(self.d_in, self.hidden_size, self.num_layers, 4).eval()
        if adapter_path:
            raise NotImplementedError("The toy model has no LoRA support.")

    def _prompt_ids(self, prompt: Prompt) -> torch.Tensor:
        h = int(short_hash((prompt.system or "") + prompt.question + prompt.answer_opener), 16)
        return torch.tensor([(h >> (12 * i)) % 4096 for i in range(4)])

    def _last_states(self, records, prompt, frames, input_col, upto, keep_all=False):
        m = self.model
        vids = [np.asarray(r[input_col], dtype=np.float32)[:frames] for r in records]
        x = m.inp(torch.from_numpy(np.stack(vids)))                       # (B, F, d)
        p = m.prompt_emb(self._prompt_ids(prompt)).expand(x.shape[0], -1, -1)
        h = torch.cat([x, p], dim=1)                                       # prompt tokens last
        T = h.shape[1]
        mask = torch.triu(torch.full((T, T), float("-inf")), diagonal=1)   # causal
        out = {}
        for k, layer in enumerate(m.layers, start=1):
            h = layer(h, src_mask=mask)
            out[k] = h if keep_all else h[:, -1, :]
            if k >= upto:
                break
        return out

    @torch.no_grad()
    def readout(self, records, prompt, *, frames, layers, input_col, text_col, pooling="last"):
        st = self._last_states(records, prompt, frames, input_col, max(layers), keep_all=pooling != "last")
        if pooling == "last":
            return {k: st[k].numpy().copy() for k in layers}
        from .hf_common import pool
        return {k: pool(st[k], None, pooling).numpy() for k in layers}

    def truncate(self, k: int) -> None:
        if not 1 <= k <= self.num_layers:
            raise ValueError(f"k must be in 1..{self.num_layers}")
        self.model.layers = self.model.layers[:k]
        self.num_layers = k

    def token_id(self, text: str) -> int:
        return int(short_hash(text), 16) % 64

    @torch.no_grad()
    def answer_scores(self, records, prompt, *, frames, input_col, text_col, yes_id, no_id):
        m = self.model
        h = self._last_states(records, prompt, frames, input_col, self.num_layers)[self.num_layers]
        logits = m.lm_head(m.norm(h))                     # what "generation" would see
        w = m.lm_head.weight
        gap = lambda v: (v @ (w[yes_id] - w[no_id])).numpy()
        return {"p_gen": torch.softmax(logits[:, [yes_id, no_id]], -1)[:, 0].numpy(),
                "z_gen": (logits[:, yes_id] - logits[:, no_id]).numpy(),
                "z_head_raw": gap(h), "z_head_norm": gap(m.norm(h))}


def make_toy_dataset(n: int = 900, *, frames: int = 6, d_in: int = 16, seed: int = 0,
                     group_col: str | None = "asset"):
    """Synthetic labelled videos with two tasks ('eligible', 'promo') and a time split."""
    from ..data import Dataset

    rng = np.random.default_rng(seed)
    u_elig, u_promo = rng.normal(size=d_in), rng.normal(size=d_in)
    recs = []
    for i in range(n):
        y1, y2 = int(rng.random() < 0.35), int(rng.random() < 0.2)
        v = rng.normal(size=(frames, d_in)) + 0.3 * y1 * u_elig + 0.35 * y2 * u_promo
        f = i / n
        split = "train" if f < 0.6 else "val" if f < 0.73 else "calib" if f < 0.86 else "test"
        recs.append({"id": f"v{i}", "input": v, "split": split, "asset": f"a{i}",
                     "eligible": y1, "promo": y2})
    return Dataset.from_records(recs, text_col=None, group_col=group_col)
