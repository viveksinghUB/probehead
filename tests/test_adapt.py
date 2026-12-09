import pytest

import probehead as ph
from probehead.adapters.hf_text import HFTextAdapter


class _Tokenizer:
    pad_token_id = 0
    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        opener = '{"label": "'
        if text == opener:
            return [5]
        if text.startswith(opener):
            return [5, 6 if "NO" in text else 7, 8]
        return [9]


class _TinyHFTextAdapter(HFTextAdapter):
    def load(self, model_id, *, dtype, device, revision, adapter_path):
        import transformers

        config = transformers.LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
        self.model = transformers.LlamaForCausalLM(config)
        self.tokenizer = _Tokenizer()
        self.num_layers = 1
        self.hidden_size = 16
        self.pad_id = 0

    def encode(self, prompt, text):
        return [1, 2, 5]


def test_adapt_trains_and_saves_text_lora(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    pytest.importorskip("transformers")
    data = ph.Dataset.from_records([
        {"id": "a", "input": "nice", "split": "train", "label": 1},
        {"id": "b", "input": "bad", "split": "train", "label": 0},
        {"id": "c", "input": "good", "split": "val", "label": 1},
        {"id": "d", "input": "awful", "split": "val", "label": 0},
    ], text_col=None)
    bb = ph.Backbone(
        "tiny/llama",
        ph.Prompt("Is it positive?", answer_opener='{"label": "'),
        dtype="fp32",
        device="cpu",
        model_adapter=_TinyHFTextAdapter(),
    )

    ref = ph.adapt(
        bb,
        data,
        task="label",
        lora=ph.LoRA(r=2, alpha=4, dropout=0.0, targets=("attn",), layers=(1,)),
        train=ph.TrainConfig(
            epochs=1,
            batch_size=2,
            grad_accum=1,
            gradient_checkpointing=False,
            output_dir=str(tmp_path / "adapter"),
            extra={"label_texts": {"0": "NO", "1": "YES"}},
        ),
    )

    assert (tmp_path / "adapter" / "adapter_model.safetensors").is_file()
    assert len(ref.hash) == 12
    assert bb.with_adapter(ref).key != bb.key
    assert not any("lora_" in name for name, _ in bb._impl.model.named_parameters())
