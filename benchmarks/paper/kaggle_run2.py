"""Kaggle script (2 x T4), paper run 2: E3 datasets, encoder baselines on disjoint folds, ICL, clean timings.

Two lanes in parallel (one per GPU); clean timings last with both GPUs idle.
"""
import os
import subprocess
import sys
import time

COMMIT = os.environ.get("PH_COMMIT", "main")
OUT = "/kaggle/working/paper_out"
os.makedirs(OUT, exist_ok=True)


def sh(c):
    print("+", c, flush=True)
    subprocess.run(c, shell=True, check=True)


sh(f"git clone -q https://github.com/viveksinghUB/probehead /tmp/ph && cd /tmp/ph && git checkout -q {COMMIT}")
sh(f"{sys.executable} -m pip install -q -e '/tmp/ph[hf]' datasets scikit-learn datasketch 'transformers>=4.57'")
sh("nvidia-smi --query-gpu=name,memory.total --format=csv")

ENV = dict(os.environ, PYTHONPATH="/tmp/ph/src:/tmp/ph/benchmarks",
           PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", TOKENIZERS_PARALLELISM="false")
PY = sys.executable
Q4 = "Qwen/Qwen3-4B-Instruct-2507"
E0 = f"{PY} paper/e0_extract.py"
E1 = f"{PY} paper/e1_encoder.py"

LANES = {
    "A": ["0", [f"{E0} irony --model {Q4} --out {OUT}",
                f"{E0} goemotions --model {Q4} --out {OUT}",
                f"{E0} ecthr --model {Q4} --batch-size 2 --no-zero-shot --out {OUT}",
                f"{PY} paper/embed.py text --out {OUT}",
                f"{PY} paper/embed.py irony --out {OUT}",
                f"{PY} paper/embed.py goemotions --out {OUT}",
                f"{PY} paper/embed.py ecthr --out {OUT}",
                f"{E1} --data ecthr --mode multitask --bs 4 --out {OUT}"]],
    "B": ["1", [f"{E1} --data text --mode perlabel --out {OUT}",
                f"{E1} --data text --mode multitask --out {OUT}",
                f"{E1} --data text --mode curve --out {OUT}",
                f"{E1} --data irony --mode perlabel --out {OUT}",
                f"{E1} --data goemotions --mode multitask --out {OUT}",
                f"{PY} paper/icl.py --model {Q4} --out {OUT}"]],
}


def lane(name, gpu, cmds):
    script = " ; ".join(f"echo '=== {c}' ; ( {c} ) || echo '!!! FAILED: {c}'" for c in cmds)
    log = open(f"{OUT}/lane{name}.log", "w")
    return subprocess.Popen(script, shell=True, cwd="/tmp/ph/benchmarks", stdout=log, stderr=subprocess.STDOUT,
                            env=dict(ENV, CUDA_VISIBLE_DEVICES=gpu))


t0 = time.time()
procs = {n: lane(n, g, c) for n, (g, c) in LANES.items()}
while any(p.poll() is None for p in procs.values()):
    time.sleep(300)
    print(f"[{(time.time() - t0) / 60:.0f} min] running: {[n for n, p in procs.items() if p.poll() is None]}; "
          f"outputs: {sorted(os.listdir(OUT))}", flush=True)
    for n in procs:
        sh(f"grep -a '^===\\|FAILED\\|^fold\\|^curve\\|^ICL\\|bundle\\|saved' {OUT}/lane{n}.log | tail -2 || true")

final = lane("C", "0", [f"{PY} paper/speed.py --out {OUT}"])
final.wait()
print(f"done in {(time.time() - t0) / 60:.0f} min", sorted(os.listdir(OUT)), flush=True)
for n in "ABC":
    sh(f"grep -a '^===\\|FAILED\\|Error\\|bundle\\|saved' {OUT}/lane{n}.log | tail -30")
