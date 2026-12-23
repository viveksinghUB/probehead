"""Text adapter: Hugging Face causal LMs with a chat template, a decoder with a ``.layers`` list and
rotary positions (Qwen3, Qwen4, Llama, Granite, ...). Models with absolute positions taken from the padded
sequence would read a record differently depending on its batch.

Records give the text in ``input_col``. The prompt question is asked about it,
the chat turn is closed, and the answer opener is appended, so the last token is
where the model is about to answer.

Options (``Backbone(..., adapter_options={...})``):
- ``max_input_tokens``: clip each record's text to this many tokens (default 512); the
  question, system message and chat formatting come on top
- ``trust_remote_code``: run the model repo's own model and tokenizer code (default False)
- ``tokenizer_subfolder``: e.g. "tokenizer-compat" (Qwen4). If loading the
  tokenizer fails and the repo has ``tokenizer-compat/``, it is used automatically.
- ``chat_template_kwargs``: extra template arguments (default: thinking off)
"""
from __future__ import annotations

import warnings

from ..backbone import ModelAdapter
from ..data import _is_missing
from ..metrics import check_count
from ..prompt import Prompt
from . import hf_common as hc


def load_tokenizer(model_id, revision, trust_remote_code=False, subfolder=None):
    from transformers import AutoTokenizer

    kw = {"revision": revision, "trust_remote_code": trust_remote_code}
    if subfolder:
        return AutoTokenizer.from_pretrained(model_id, subfolder=subfolder, **kw)
    try:
        return AutoTokenizer.from_pretrained(model_id, **kw)
    except Exception as first:
        try:  # Qwen4 keeps a conventional tokenizer here
            return AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer-compat", **kw)
        except Exception:
            raise first from None


def chat_ids(apply_chat_template, msgs, kwargs) -> list[int]:
    """Token ids of the chat with the generation prompt, across template styles."""
    attempts = (dict(kwargs, return_dict=True), dict(kwargs), {})
    last = None
    for kw in attempts:
        try:
            out = apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, **kw)
        except (TypeError, ValueError) as e:  # unsupported kwarg -> try simpler
            last = e
            continue
        if kwargs and not kw:
            warnings.warn(f"The chat template rejected {sorted(kwargs)}; they were dropped. Features "
                          f"won't reflect those options.", stacklevel=3)
        ids = out["input_ids"] if isinstance(out, dict) or hasattr(out, "keys") else out
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return list(ids)
    raise RuntimeError(f"apply_chat_template failed: {last}")


def left_pad(seqs: list[list[int]], pad_id: int):
    import torch

    n = max(map(len, seqs))
    ids = torch.full((len(seqs), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, n - len(s):] = torch.tensor(s)
        mask[i, n - len(s):] = 1
    return {"input_ids": ids, "attention_mask": mask}


class HFTextAdapter(ModelAdapter):
    def __init__(self, max_input_tokens: int = 512, trust_remote_code: bool = False,
                 tokenizer_subfolder: str | None = None, chat_template_kwargs: dict | None = None):
        self.max_input_tokens = check_count(max_input_tokens, "max_input_tokens")
        self.trust_remote_code = trust_remote_code
        self.tokenizer_subfolder = tokenizer_subfolder
        self.chat_template_kwargs = {"enable_thinking": False, **(chat_template_kwargs or {})}
        self.model = self.tokenizer = None

    def load(self, model_id, *, dtype, device, revision, adapter_path):
        import torch
        from transformers import AutoModelForCausalLM

        self.torch = torch
        model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision,
                                                     trust_remote_code=self.trust_remote_code,
                                                     **hc.load_kwargs(dtype, device))
        hc.decoder_of(model)                      # fail now, not at the first extraction
        self.resolved_revision = getattr(model.config, "_commit_hash", None)   # exact Hub commit used
        # the tokenizer from the same commit, even if the branch moves between the two downloads
        self.tokenizer = load_tokenizer(model_id, self.resolved_revision or revision, self.trust_remote_code,
                                        self.tokenizer_subfolder)
        if adapter_path:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter_path)
        self.model = model.eval()
        cfg = hc.text_config(model)
        self.num_layers = cfg.num_hidden_layers
        self.hidden_size = cfg.hidden_size * (getattr(cfg, "hc_count", None) or 1)  # Qwen4: all streams
        t = self.tokenizer
        self.pad_id = next(x for x in (t.pad_token_id, t.eos_token_id, 0) if x is not None)

    # ------------------------------------------------------------------ inputs
    def _clip(self, text) -> str:
        if _is_missing(text):                                 # None / NaN / NA -> empty
            return ""
        ids = self.tokenizer.encode(str(text), add_special_tokens=False)
        if len(ids) <= self.max_input_tokens:
            return str(text)
        text, clipped = str(text), self.tokenizer.decode(ids[: self.max_input_tokens])
        if clipped.endswith("\ufffd") and not text.startswith(clipped):
            clipped = clipped.rstrip("\ufffd")     # the cut fell inside a multi-token character
        return clipped

    def encode(self, prompt: Prompt, text) -> list[int]:
        msgs = []
        if prompt.system:
            msgs.append({"role": "system", "content": prompt.system})
        msgs.append({"role": "user", "content": prompt.render(self._clip(text))})
        kw = hc.template_kwargs(getattr(self.tokenizer, "chat_template", None), self.chat_template_kwargs)
        ids = chat_ids(self.tokenizer.apply_chat_template, msgs, kw)
        return ids + self.tokenizer.encode(prompt.answer_opener, add_special_tokens=False)

    def _inputs(self, records, prompt, input_col):
        enc = left_pad([self.encode(prompt, r[input_col]) for r in records], self.pad_id)
        return {k: v.to(self.model.device) for k, v in enc.items()}

    # ------------------------------------------------------------------ API
    def readout(self, records, prompt, *, frames, layers, input_col, text_col, pooling="last"):
        enc = self._inputs(records, prompt, input_col)
        fwd = hc.forward_module(self.model)

        def run():
            with self.torch.inference_mode():
                fwd(**enc, use_cache=False)
        return hc.hooked_readout(self.model, run, layers, enc.get("attention_mask"), pooling)

    def token_id(self, text: str) -> int:
        return hc.single_token_id(self.tokenizer, text)

    def answer_scores(self, records, prompt, *, frames, input_col, text_col, yes_id, no_id):
        enc = self._inputs(records, prompt, input_col)
        out = hc.generation_forward(self.model, enc)
        return hc.answer_scores_from(out.logits, out.hidden_states[-1][:, -1, :], self.model, yes_id, no_id)

    def truncate(self, k: int) -> None:
        hc.truncate(self.model, k, self.num_layers)
        self.num_layers = k
