"""Vision-language adapter: images, documents and video, for any Hugging Face
image-text-to-text model with a Qwen-style processor (Qwen2.5-VL, Qwen3-VL, Qwen4, ...).

A record's ``input_col`` holds one of:
- an image: a PIL image, an HxWx3 uint8 array, or a path to .jpg/.png/.webp/...
- a video: a list of frames, a TxHxWx3 array, or a path to .mp4/.mov/.avi/.webm/.mkv
  (frames are sampled evenly with PyAV)
If ``text_col`` is set, that text (transcript, caption, post text) goes in the prompt.
"""
from __future__ import annotations

import os
import warnings

import numpy as np

from ..backbone import ModelAdapter
from ..prompt import Prompt
from . import hf_common as hc

VIDEO_EXT = {".mp4", ".mov", ".avi", ".webm", ".mkv", ".m4v"}


def sample_frames(path: str, n: int) -> np.ndarray:
    """n evenly spaced RGB frames, converting only those frames (memory ~ n frames, not the video)."""
    try:
        import av
    except ImportError as e:  # pragma: no cover
        raise ImportError("pip install av  (needed to read video files)") from e
    with av.open(path) as c:
        total = c.streams.video[0].frames
        packets = sum(1 for p in c.demux(video=0) if p.size)     # cheap: nothing is decoded
    if not total or total != packets:     # no stored count, or one that looks wrong: count the frames
        with av.open(path) as c:
            total = sum(1 for _ in c.decode(video=0))
    if not total:
        raise ValueError(f"No frames decoded from {path}")
    want = np.linspace(0, total - 1, n).round().astype(int)
    need = {int(i): (want == i).sum() for i in np.unique(want)}
    out = []
    with av.open(path) as c:
        for i, f in enumerate(c.decode(video=0)):
            if i in need:
                arr = f.to_ndarray(format="rgb24")
                out.extend([arr] * need[i])
                if len(out) >= n:
                    break
    if not out:
        raise ValueError(f"No frames decoded from {path}")
    while len(out) < n:                   # stored count was optimistic
        out.append(out[-1])
    return np.stack(out)


def _even(n: int) -> int:
    return n + (n % 2)   # Qwen video patches pair frames; keep the count even


def as_media(x, frames: int):
    """-> ("image", PIL.Image) or ("video", TxHxWx3 uint8 array)."""
    from PIL import Image

    if isinstance(x, (str, os.PathLike)):
        x = os.fspath(x)
        if os.path.splitext(x)[1].lower() in VIDEO_EXT:
            return "video", sample_frames(x, _even(frames))
        return "image", Image.open(x).convert("RGB")
    if isinstance(x, Image.Image):
        return "image", x.convert("RGB")
    arr = x if isinstance(x, np.ndarray) else None
    if arr is None:  # list of frames
        seq = [np.asarray(f.convert("RGB")) if isinstance(f, Image.Image) else np.asarray(f) for f in x]
        if not seq:
            raise ValueError("The list of frames is empty.")
        arr = np.stack(seq)
    if not arr.size:
        raise ValueError(f"The image or video array is empty (shape {arr.shape}).")
    if arr.dtype.kind == "f" and arr.size and arr.max() <= 1:
        raise ValueError("Float image or video arrays must use the 0-255 range; these values are at most 1. "
                         "Pass uint8, e.g. (x * 255).astype('uint8').")
    if arr.ndim == 3:
        return "image", Image.fromarray(arr.astype(np.uint8))
    if arr.ndim == 4:
        idx = np.linspace(0, len(arr) - 1, _even(frames)).round().astype(int)
        return "video", arr[idx].astype(np.uint8)
    raise ValueError(f"Can't interpret input with shape {arr.shape}")


class HFVisionAdapter(ModelAdapter):
    def __init__(self, max_pixels: int | None = 448 * 448, min_pixels: int | None = None,
                 trust_remote_code: bool = False, chat_template_kwargs: dict | None = None):
        self.max_pixels, self.min_pixels = max_pixels, min_pixels
        self.trust_remote_code = trust_remote_code  # Qwen4 VL needs its repo's processor code
        self.chat_template_kwargs = {"enable_thinking": False, **(chat_template_kwargs or {})}
        self.model = self.processor = None

    def load(self, model_id, *, dtype, device, revision, adapter_path):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        model = AutoModelForImageTextToText.from_pretrained(model_id, revision=revision,
                                                            trust_remote_code=self.trust_remote_code,
                                                            **hc.load_kwargs(dtype, device))
        hc.decoder_of(model)                      # fail now, not at the first extraction
        self.resolved_revision = getattr(model.config, "_commit_hash", None)   # exact Hub commit used
        # the processor from the same commit, even if the branch moves between the two downloads
        self.processor = AutoProcessor.from_pretrained(model_id, revision=self.resolved_revision or revision,
                                                       trust_remote_code=self.trust_remote_code)
        self._set_resolution()
        self.processor.tokenizer.padding_side = "left"
        if adapter_path:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter_path)
        self.model = model.eval()
        cfg = hc.text_config(model)
        self.num_layers = cfg.num_hidden_layers
        self.hidden_size = cfg.hidden_size * (getattr(cfg, "hc_count", None) or 1)  # Qwen4: all streams

    def _set_resolution(self) -> None:
        """Cap pixels per image/frame (transformers 5 style ``size``; legacy attrs too)."""
        for sub in ("image_processor", "video_processor"):
            p = getattr(self.processor, sub, None)
            if p is None:
                continue
            size = getattr(p, "size", None)
            if isinstance(size, dict) and "longest_edge" in size:
                size = dict(size)
                if self.max_pixels:
                    size["longest_edge"] = self.max_pixels
                if self.min_pixels:
                    size["shortest_edge"] = self.min_pixels
                p.size = size
            for attr, val in (("max_pixels", self.max_pixels), ("min_pixels", self.min_pixels)):
                if val and hasattr(p, attr):
                    setattr(p, attr, val)

    def _text(self, prompt: Prompt, kind: str, record_text: str | None) -> str:
        msgs = []
        if prompt.system:
            msgs.append({"role": "system", "content": [{"type": "text", "text": prompt.system}]})
        msgs.append({"role": "user", "content": [
            {"type": kind}, {"type": "text", "text": prompt.render(record_text)}]})
        tpl = self.processor.apply_chat_template
        kw = hc.template_kwargs(getattr(self.processor, "chat_template", None)
                                or getattr(self.processor.tokenizer, "chat_template", None),
                                self.chat_template_kwargs)
        try:
            chat = tpl(msgs, tokenize=False, add_generation_prompt=True, **kw)
        except (TypeError, ValueError):
            chat = tpl(msgs, tokenize=False, add_generation_prompt=True)
            if kw:
                warnings.warn(f"The chat template rejected {sorted(kw)}; they were dropped. Features won't "
                              f"reflect those options.", stacklevel=2)
        return chat + prompt.answer_opener

    def _inputs(self, records, prompt, frames, input_col, text_col):
        texts, images, videos = [], [], []
        for r in records:
            kind, media = as_media(r[input_col], frames)
            (images if kind == "image" else videos).append(media)
            texts.append(self._text(prompt, kind, r.get(text_col) if text_col else None))
        kw = {"text": texts, "padding": True, "return_tensors": "pt",
              "add_special_tokens": False}    # the chat template already wrote them
        if images:
            kw["images"] = images
        if videos:
            kw["videos"] = videos
            kw["do_sample_frames"] = False  # frames are already sampled
        try:
            enc = self.processor(**kw)
        except TypeError:
            kw.pop("do_sample_frames", None)
            enc = self.processor(**kw)
        return enc.to(self.model.device)

    def readout(self, records, prompt, *, frames, layers, input_col, text_col, pooling="last"):
        enc = self._inputs(records, prompt, frames, input_col, text_col)

        def run():       # the outer model embeds the images on every architecture; hooks stop it early
            with self.torch.inference_mode():
                self.model(**enc, use_cache=False)
        return hc.hooked_readout(self.model, run, layers, enc.get("attention_mask"), pooling)

    def token_id(self, text: str) -> int:
        return hc.single_token_id(self.processor.tokenizer, text)

    def answer_scores(self, records, prompt, *, frames, input_col, text_col, yes_id, no_id):
        enc = self._inputs(records, prompt, frames, input_col, text_col)
        out = hc.generation_forward(self.model, enc)
        return hc.answer_scores_from(out.logits, out.hidden_states[-1][:, -1, :], self.model, yes_id, no_id)

    def truncate(self, k: int) -> None:
        hc.truncate(self.model, k, self.num_layers)
        self.num_layers = k
