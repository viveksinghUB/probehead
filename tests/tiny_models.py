"""Build tiny, randomly initialised versions of real architectures for tests.

Only config and tokenizer/processor files are downloaded from the Hub (a few MB);
weights are random. This exercises the real transformers code paths (chat
templates, left padding, hidden states, hybrid layer types, truncation) on CPU.
"""
from __future__ import annotations

import os

import torch
import transformers

# keyed by transformers version: configs saved by one version can load differently in another
CACHE = os.path.expanduser(f"~/.cache/probehead-tiny/tf-{transformers.__version__}")


def _save(model, tok_or_proc, name):
    path = os.path.join(CACHE, name)
    if os.path.exists(os.path.join(path, "config.json")):
        return path
    os.makedirs(path, exist_ok=True)
    model.save_pretrained(path)
    tok_or_proc.save_pretrained(path)
    return path


def qwen3_text():
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    cfg = Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=6,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, tie_word_embeddings=False)
    torch.manual_seed(0)
    return _save(Qwen3ForCausalLM(cfg), tok, "qwen3-text")


def qwen4_text():
    """Qwen4 MoE text model (hybrid Gated DeltaNet + sparse attention) shrunk to 4 layers."""
    from transformers import AutoConfig, AutoTokenizer, Qwen4MoeForCausalLM

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen4-35B-A3B", subfolder="tokenizer-compat")
    full = AutoConfig.from_pretrained("Qwen/Qwen4-35B-A3B").text_config
    d = full.to_dict()
    d.update(
        hidden_size=64, num_hidden_layers=4, layer_types=list(full.layer_types[:4]),
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
        num_experts=4, num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32,
        hc_lowrank=8, indexer_head_dim=16, indexer_n_heads=2, indexer_budget=64,
        ple_embed_dim=16, ngram_vocab_size_base=1024, make_ngram_vocab_size_divisible_by=64,
        split_ngram_parts=4, heads_per_ngram=2, mtp_num_hidden_layers=0, vocab_size=len(tok),
    )
    d.pop("mtp", None)
    cfg = type(full)(**{k: v for k, v in d.items() if k not in ("model_type", "transformers_version")})
    torch.manual_seed(0)
    return _save(Qwen4MoeForCausalLM(cfg), tok, "qwen4-text")


def qwen25_vl():
    from transformers import AutoConfig, AutoProcessor, Qwen2_5_VLForConditionalGeneration

    proc = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct")
    cfg = AutoConfig.from_pretrained("Qwen/Qwen2.5-VL-3B-Instruct")
    t = cfg.text_config
    t.hidden_size, t.intermediate_size, t.num_hidden_layers = 64, 128, 4
    t.num_attention_heads, t.num_key_value_heads = 4, 2
    if hasattr(t, "layer_types"):
        t.layer_types = list(t.layer_types[:4])
    t.max_window_layers = 4
    v = cfg.vision_config
    v.depth, v.hidden_size, v.intermediate_size, v.num_heads = 2, 32, 64, 2
    v.out_hidden_size, v.fullatt_block_indexes = 64, [1]
    if hasattr(cfg, "hidden_size"):
        cfg.hidden_size = 64
    for holder in (t, cfg):  # mrope sections must sum to head_dim / 2 = 8
        for attr in ("rope_scaling", "rope_parameters"):
            rp = getattr(holder, attr, None)
            if isinstance(rp, dict) and "mrope_section" in rp:
                rp["mrope_section"] = [2, 3, 3]
    torch.manual_seed(0)
    return _save(Qwen2_5_VLForConditionalGeneration(cfg), proc, "qwen25-vl")
