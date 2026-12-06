# Contributing

Thanks for helping. Bug reports, model adapters and benchmark results are all welcome.

## Dev setup

```bash
git clone https://github.com/viveksinghUB/probehead && cd probehead
pip install -e ".[dev]"
pytest -q          # ~30 s on CPU; builds tiny random Qwen3/Qwen4/Qwen2.5-VL models
ruff check .
```

The `hf` tests download only configs and tokenizers (a few MB) from the Hugging Face Hub;
the weights are random. They check what matters for correctness:

- batching gives the same features as one-at-a-time (left padding + attention mask),
- the readout equals generation's own P(YES) (`verify_readout`),
- a truncated model reproduces the cached layer-k features exactly.

## Adding a model family

Most Hugging Face chat models already work through `HFTextAdapter` (text) or
`HFVisionAdapter` (images and video). For something else, subclass `probehead.ModelAdapter`:

```python
class MyAdapter(probehead.ModelAdapter):
    def load(self, model_id, *, dtype, device, revision, adapter_path): ...
    def readout(self, records, prompt, *, frames, layers, input_col, text_col) -> dict[int, np.ndarray]: ...
    # optional: token_id, answer_scores (readout check + zero-shot), truncate

probehead.register_adapter(lambda model_id, modality: model_id.startswith("my-org/"), MyAdapter)
```

Then add a tiny-model case to `tests/tiny_models.py` and `tests/test_hf_models.py`.

## Benchmarks

`benchmarks/` holds the scripts behind the README numbers. Results are JSON in
`benchmarks/results/`; the README tables are generated from them with
`python benchmarks/make_tables.py`. Please include the JSON with any new numbers.

## Pull requests

- Keep PRs focused, with a test for every bug fix.
- `ruff check .` and `pytest -q` must pass (CI runs both on transformers 4.57 and 5.x).
- Update `CHANGELOG.md` under "Unreleased".
