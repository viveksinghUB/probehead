"""Run a script with Qwen4 placed by hand: the n-gram table stays in system RAM, everything else goes on the GPU.

    python benchmarks/paper/qwen4_place.py benchmarks/paper/e0_extract.py text --model Qwen/Qwen4-35B-A3B \\
        --dtype bf16 --device cuda --batch-size 16 --out OUT      # then irony, goemotions

Automatic placement moved about 23 GB of the decoder off a 96 GB GPU. The n-gram table (41 GB) is a lookup, so it can
stay on the CPU; the other 70 GB fit. The paper's run used transformers 5.27.1 and candidate layers 20-40 of 40.
"""
import runpy
import sys
import time

import torch
import transformers

_orig = transformers.AutoModelForCausalLM.from_pretrained


def from_pretrained(*a, **kw):
    kw.pop("device_map", None)
    t = time.time()
    m = _orig(*a, **kw)
    n = [k for k, _ in m.named_modules() if k.endswith("ngram_embedding")]
    assert len(n) == 1, n
    parent = m.get_submodule(n[0].rsplit(".", 1)[0])
    table = parent.ngram_embedding
    parent.ngram_embedding = None                 # leave the table behind while the rest moves
    m.to("cuda")
    parent.ngram_embedding = table
    print(f"placed in {time.time() - t:.0f}s, GPU GB {torch.cuda.memory_allocated() / 1e9:.1f}, "
          f"table on {table.weight.device}", flush=True)
    return m


transformers.AutoModelForCausalLM.from_pretrained = from_pretrained
sys.argv = sys.argv[1:]
sys.path.insert(0, sys.argv[0].rsplit("/", 1)[0] if "/" in sys.argv[0] else ".")
runpy.run_path(sys.argv[0], run_name="__main__")
