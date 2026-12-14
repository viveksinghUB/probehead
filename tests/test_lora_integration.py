"""End-to-end LoRA adaptation on a tiny causal LM built from a config (no network)."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

import probehead as ph  # noqa: E402
from probehead.adapters.hf_text import HFTextAdapter  # noqa: E402

OPENER = '{"label": "'


class _CharTokenizer:
    """Printable ASCII -> ids 2..96, so any target string round-trips exactly."""
    pad_token_id = 0
    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [ord(c) - 30 for c in text]

    def decode(self, ids):
        return "".join(chr(i + 30) for i in ids)


class _TinyAdapter(HFTextAdapter):
    def load(self, model_id, *, dtype, device, revision, adapter_path):
        cfg = transformers.LlamaConfig(vocab_size=100, hidden_size=16, intermediate_size=32,
                                       num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2)
        torch.manual_seed(0)
        self.model = transformers.LlamaForCausalLM(cfg).eval()
        self.tokenizer = _CharTokenizer()
        self.num_layers, self.hidden_size, self.pad_id = 2, 16, 0
        self.torch = torch

    def encode(self, prompt, text):
        return [1] + self.tokenizer.encode(str(text))


RECORDS = [
    {"id": "a", "input": "nice", "split": "train", "label": 1, "why": "warm"},
    {"id": "b", "input": "bad", "split": "train", "label": 0, "why": "cold and long"},
    {"id": "c", "input": "good", "split": "train", "label": 1, "why": "ok"},
    {"id": "d", "input": "awful", "split": "train", "label": 0, "why": "x"},
    {"id": "e", "input": "fine", "split": "val", "label": 1, "why": "yes"},
    {"id": "f", "input": "poor", "split": "val", "label": 0, "why": "no"},
]
TEXTS = {"label_texts": {"0": "NO", "1": "YES"}}


def make():
    data = ph.Dataset.from_records(RECORDS, text_col=None)
    bb = ph.Backbone("tiny/llama", ph.Prompt("Is it positive?", answer_opener=OPENER), dtype="fp32",
                     device="cpu", model_adapter=_TinyAdapter())
    return bb, data


def lora(**kw):
    return ph.LoRA(r=2, alpha=4, dropout=0.0, targets=("attn",), **kw)


def tcfg(tmp_path, name, **kw):
    kw = {"epochs": 1, "batch_size": 2, "grad_accum": 1, "gradient_checkpointing": False,
          "output_dir": str(tmp_path / name), "extra": dict(TEXTS), **kw}
    return ph.TrainConfig(**kw)


def weights(ref):
    from safetensors.torch import load_file
    return load_file(f"{ref.path}/adapter_model.safetensors")


def test_decision_and_reason_target_is_what_trains(tmp_path):
    bb, data = make()
    seen = []

    def spy(_mod, args, kwargs):
        seen.append(kwargs["labels"].clone())
    h = bb._ensure_loaded().model.register_forward_pre_hook(spy, with_kwargs=True)
    try:
        ph.adapt(bb, data, target="decision+reason", reason_col="why", lora=lora(),
                 train=tcfg(tmp_path, "r", batch_size=1))
    finally:
        h.remove()
    tok = _CharTokenizer()
    texts = {tok.decode([int(t) for t in row[row != -100]]) for lab in seen for row in lab}
    # the target after the opener: label, closing quote, the reason as a JSON string, closing brace
    assert 'YES", "reason": "warm"}' in texts
    assert 'NO", "reason": "cold and long"}' in texts
    assert all(t.endswith("}") for t in texts)
    # prompt tokens are never supervised: the opener is not in the target
    assert not any(t.startswith("{") for t in texts)


def test_same_seed_gives_identical_adapter_weights(tmp_path):
    out = []
    for n in ("one", "two"):
        bb, data = make()
        out.append(weights(ph.adapt(bb, data, lora=lora(), train=tcfg(tmp_path, n))))
    assert out[0].keys() == out[1].keys()
    assert all(torch.equal(out[0][k], out[1][k]) for k in out[0])
    assert any(float(v.abs().max()) > 0 for k, v in out[0].items() if "lora_B" in k)   # it trained


def test_token_weighted_accumulation_matches_larger_batch(tmp_path):
    ws = []
    for name, bs, ga in (("micro", 1, 2), ("big", 2, 1)):
        bb, data = make()
        ref = ph.adapt(bb, data, target="decision+reason", reason_col="why",
                       lora=lora(), train=tcfg(tmp_path, name, batch_size=bs, grad_accum=ga, lr=1e-2,
                                               epochs=2))
        ws.append(weights(ref))
    for k in ws[0]:
        assert torch.allclose(ws[0][k], ws[1][k], atol=1e-5, rtol=1e-4), k


# ------------------------------------------------------------ rollback
def _state(model):
    cfg = model.config
    hooks = sum(len(m._forward_hooks) + len(m._forward_pre_hooks) + len(m._backward_hooks)
                for m in model.modules())
    ids = torch.tensor([[1, 5, 9, 12, 7]])
    with torch.no_grad():
        logits = model.eval()(input_ids=ids, use_cache=False).logits.clone()
    return {"logits": logits, "types": [(n, type(m)) for n, m in model.named_modules()],
            "rg": {n: p.requires_grad for n, p in model.named_parameters()},
            "use_cache": vars(cfg).get("use_cache", "ABSENT"), "hooks": hooks,
            "ckpt": bool(model.is_gradient_checkpointing),
            "rg_attrs": (len(getattr(model, "_require_grads_hooks", [])),),
            "training": False}


def _assert_same(a, b):
    assert torch.equal(a["logits"], b["logits"])
    for key in ("types", "rg", "use_cache", "hooks", "ckpt", "rg_attrs"):
        assert a[key] == b[key], key


def _boom(*a, **k):
    raise RuntimeError("injected")


def _inject(name, monkeypatch):
    pm = transformers.PreTrainedModel
    if name == "checkpointing":
        enable = "activation_checkpointing_enable" if hasattr(pm, "activation_checkpointing_enable") \
            else "gradient_checkpointing_enable"
        orig = getattr(pm, enable)

        def after(self, *a, **k):
            orig(self, *a, **k)
            raise RuntimeError("injected")
        monkeypatch.setattr(pm, enable, after)
    elif name == "input_grads":
        orig = pm.enable_input_require_grads

        def after(self, *a, **k):
            orig(self, *a, **k)
            raise RuntimeError("injected")
        monkeypatch.setattr(pm, "enable_input_require_grads", after)
    elif name == "optimizer":
        monkeypatch.setattr(torch.optim, "AdamW", _boom)
    elif name == "first_step":
        monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", _boom)
    elif name == "peft_construction":
        import peft
        real = peft.get_peft_model

        def half_built(model, *a, **k):
            real(model, *a, **k)           # modules are injected ...
            raise RuntimeError("injected")  # ... and the wrapper is lost
        monkeypatch.setattr(peft, "get_peft_model", half_built)


@pytest.mark.parametrize("where", ["checkpointing", "input_grads", "optimizer", "first_step",
                                   "peft_construction"])
@pytest.mark.parametrize("use_cache", [True, False, "absent"])
def test_failed_adapt_restores_the_backbone(tmp_path, monkeypatch, where, use_cache):
    bb, data = make()
    model = bb._ensure_loaded().model
    if use_cache == "absent":
        vars(model.config).pop("use_cache", None)
    else:
        model.config.use_cache = use_cache
    for p in list(model.parameters())[:2]:
        p.requires_grad_(False)
    before = _state(model)
    _inject(where, monkeypatch)
    with pytest.raises(RuntimeError, match="injected"):
        ph.adapt(bb, data, lora=lora(), train=tcfg(tmp_path, "f", gradient_checkpointing=True))
    monkeypatch.undo()
    assert bb._impl.model is model
    _assert_same(before, _state(model))
    assert bb._invalid is None
    ph.adapt(bb, data, lora=lora(), train=tcfg(tmp_path, "ok"))      # still usable afterwards
    _assert_same(before, _state(model))


def test_successful_adapt_restores_hooks_and_flags(tmp_path):
    bb, data = make()
    model = bb._ensure_loaded().model
    before = _state(model)
    ph.adapt(bb, data, lora=lora(), train=tcfg(tmp_path, "s", gradient_checkpointing=True))
    _assert_same(before, _state(model))
    assert np.isfinite(bb.extract(data, layers=[1, 2], progress=False).at(2).X).all()


# ------------------------------------------------------------ review fixes
def test_mixed_training_flags_are_restored(tmp_path):
    bb, data = make()
    model = bb._ensure_loaded().model
    mods = list(model.modules())
    mods[3].train(False)
    mods[5].train(True)
    model.train(True)
    mods[3].train(False)
    before = [m.training for m in mods]
    ph.adapt(bb, data, lora=lora(), train=tcfg(tmp_path, "m"))
    assert [m.training for m in model.modules()] == before


def test_caller_rng_state_is_unchanged_and_seed_controls_weights(tmp_path):
    bb, data = make()
    torch.manual_seed(123)
    state = torch.get_rng_state().clone()
    ph.adapt(bb, data, lora=lora(), train=tcfg(tmp_path, "r"))
    assert torch.equal(torch.get_rng_state(), state)

    def run(name, seed, perturb):
        b, d = make()
        b._ensure_loaded()                         # load first: model init reseeds
        torch.manual_seed(perturb)                 # global RNG differs between runs
        return weights(ph.adapt(b, d, lora=lora(), train=tcfg(tmp_path, name, extra={**TEXTS, "seed": seed})))
    a, b_, c = run("s1", 7, 1), run("s2", 7, 99), run("s3", 8, 1)
    assert all(torch.equal(a[k], b_[k]) for k in a)
    assert any(not torch.equal(a[k], c[k]) for k in a if "lora_A" in k)


def test_non_finite_loss_raises_without_saving_and_restores(tmp_path):
    recs = [r for r in RECORDS if r["split"] == "train"]
    data = ph.Dataset.from_records(recs, text_col=None)
    bb, _ = make()
    model = bb._ensure_loaded().model
    before = _state(model)

    def poison(_m, _a, out):
        out.loss = out.loss * float("nan")
    h = model.register_forward_hook(poison)
    try:
        with pytest.raises(FloatingPointError, match="not finite"):
            ph.adapt(bb, data, lora=lora(), train=tcfg(tmp_path, "nan"))
    finally:
        h.remove()
    assert not (tmp_path / "nan").exists()
    assert bb._impl.model is model and bb._invalid is None
    _assert_same(before, _state(model))


def test_warm_start_uses_saved_config_and_rejects_differing_lora(tmp_path):
    from safetensors.torch import load_file
    bb, data = make()
    first = ph.adapt(bb, data, lora=lora(), train=tcfg(tmp_path, "one"))
    cfg = json.loads((tmp_path / "one" / "probehead_adapt.json").read_text())
    assert cfg["r"] == 2 and cfg["target_modules"]
    before = _state(bb._ensure_loaded().model)
    for name, bad in [("r", ph.LoRA(r=4)), ("alpha", ph.LoRA(alpha=33)), ("dropout", ph.LoRA(dropout=0.2)),
                      ("targets", ph.LoRA(targets=("mlp",))), ("layers", ph.LoRA(layers=(1,)))]:
        with pytest.raises(ValueError, match="saved configuration"):
            ph.adapt(bb, data, lora=bad, train=tcfg(tmp_path, f"bad_{name}", warm_start=first.path))
        assert not (tmp_path / f"bad_{name}").exists()
    # continuation starts from the saved weights: with lr ~ 0 nothing moves
    second = ph.adapt(bb, data, train=tcfg(tmp_path, "same", warm_start=first.path, lr=1e-12))
    w1, w2 = weights(first), weights(second)
    assert w1.keys() == w2.keys()
    assert all(torch.allclose(w1[k], w2[k], atol=1e-6) for k in w1)
    third = ph.adapt(bb, data, train=tcfg(tmp_path, "two", warm_start=first.path, lr=1e-2))
    w3 = weights(third)
    assert any(not torch.equal(w1[k], w3[k]) for k in w1)
    cfg2 = json.loads((tmp_path / "two" / "probehead_adapt.json").read_text())
    assert cfg2["alpha"] == 4 and cfg2["dropout"] == 0.0 and cfg2["warm_start"] == first.path
    assert load_file(str(tmp_path / "one" / "adapter_model.safetensors")).keys() == w1.keys()
    _assert_same(before, _state(bb._ensure_loaded().model))
    ph.adapt(bb, data, lora=ph.LoRA(), train=tcfg(tmp_path, "default", warm_start=first.path))


def test_warm_start_with_string_target_modules(tmp_path):
    import peft
    bb, data = make()
    first = ph.adapt(bb, data, lora=lora(), train=tcfg(tmp_path, "one"))
    cfgp = peft.PeftConfig.from_pretrained(first.path)
    cfgp.target_modules = r".*\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    cfgp.save_pretrained(first.path)
    second = ph.adapt(bb, data, train=tcfg(tmp_path, "two", warm_start=first.path))
    cfg = json.loads((tmp_path / "two" / "probehead_adapt.json").read_text())
    assert isinstance(cfg["target_modules"], str) and second.path
    with pytest.raises(ValueError, match="saved configuration"):
        ph.adapt(bb, data, lora=ph.LoRA(alpha=1), train=tcfg(tmp_path, "bad", warm_start=first.path))


def test_non_finite_weights_after_step_raise_without_saving(tmp_path, monkeypatch):
    bb, data = make()
    model = bb._ensure_loaded().model
    before = _state(model)
    orig = torch.optim.AdamW.step

    def bad_step(self, *a, **k):
        out = orig(self, *a, **k)
        with torch.no_grad():
            self.param_groups[0]["params"][0].fill_(float("nan"))
        return out
    monkeypatch.setattr(torch.optim.AdamW, "step", bad_step)
    with pytest.raises(FloatingPointError, match="not finite"):
        ph.adapt(bb, data, lora=lora(), train=tcfg(tmp_path, "nanw"))
    assert not (tmp_path / "nanw").exists()
    assert bb._invalid is None
    _assert_same(before, _state(model))


def test_adapt_reads_only_train_and_val_labels(tmp_path):
    recs = RECORDS + [{"id": "g", "input": "x", "split": "test", "label": 1, "why": "t"},
                      {"id": "h", "input": "y", "split": "calib", "label": 0, "why": "c"}]
    data = ph.Dataset.from_records(recs, text_col=None)
    asked = []
    orig = data.labels

    def spy(task, ids):
        asked.extend(ids)
        return orig(task, ids)
    data.labels = spy
    bb, _ = make()
    ph.adapt(bb, data, lora=lora(), train=tcfg(tmp_path, "l"))
    assert asked and not {"g", "h"} & set(asked)


def test_threads_sharing_a_model_extract_like_a_serial_run():
    import threading
    bb, data = make()
    serial = {k: bb.extract(data, layers=[k], progress=False).at(k).X for k in (1, 2)}
    out, errs = {}, []

    def work(k):
        try:
            for _ in range(10):
                out[k] = bb.extract(data, layers=[k], progress=False, batch_size=2).at(k).X
        except Exception as e:                   # noqa: BLE001
            errs.append(e)
    ts = [threading.Thread(target=work, args=(k,)) for k in (1, 2)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errs
    for k in (1, 2):
        np.testing.assert_allclose(out[k], serial[k], atol=1e-6)


class _TinyLoRAAdapter(_TinyAdapter):
    """Like _TinyAdapter, but loads a LoRA adapter from adapter_path, as the HF adapters do."""
    def load(self, model_id, *, dtype, device, revision, adapter_path):
        super().load(model_id, dtype=dtype, device=device, revision=revision, adapter_path=None)
        if adapter_path:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter_path).eval()


def test_lora_bundle_serves_from_backbone_kwargs(tmp_path, monkeypatch):
    """adapt -> fit on the adapted backbone -> export -> rebuild from the bundle -> same predictions."""
    from probehead import backbone as bmod
    monkeypatch.setattr(bmod, "_REGISTRY", list(bmod._REGISTRY))
    ph.register_adapter(lambda m, _mod: m == "tiny/lora-llama", lambda **_: _TinyLoRAAdapter())
    rng = np.random.default_rng(0)
    words = ["nice", "good", "fine", "great", "bad", "poor", "awful", "sad"]
    recs = [{"id": str(i), "input": f"{words[i % 8]} {rng.integers(100)}",
             "split": ["train", "train", "val", "calib", "test"][i % 5], "label": int(i % 8 < 4),
             "why": "w"} for i in range(80)]
    data = ph.Dataset.from_records(recs, text_col=None)
    prompt = ph.Prompt("Is it positive?", answer_opener=OPENER)
    base = ph.Backbone("tiny/lora-llama", prompt, dtype="fp32", device="cpu")
    ref = ph.adapt(base, data, lora=lora(), train=tcfg(tmp_path, "a"))

    bb = ph.Backbone("tiny/lora-llama", prompt, dtype="fp32", device="cpu", adapter=ref)
    feats = bb.extract(data, layers=[2], progress=False)
    bank = ph.HeadBank(feats, data, layer=2).add("label").fit()
    want = bank.predict(feats)["label"]["p"]
    bank.export(str(tmp_path / "bundle"), backbone=bb)

    bundle = ph.Bundle.load(str(tmp_path / "bundle"))
    with pytest.raises(ValueError, match="LoRA"):
        bundle.backbone_kwargs()
    bb2 = ph.Backbone(**bundle.backbone_kwargs(adapter=ph.load_adapter(ref.path)))
    bundle.check_backbone(bb2)
    got = bundle.predict(bb2.extract(data, layers=[2], progress=False))["label"]["p"]
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)
