"""Kaggle script (2 x T4): every GPU step of the paper experiments, in two parallel lanes.

Each model up to 4B fits on one T4, so the two GPUs run independent lanes at the same
time; Granite 8B needs both and runs last. Each step is its own process (frees GPU memory
and avoids import problems after pip install). Outputs go to /kaggle/working/paper_out.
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
sh(f"{sys.executable} -m pip install -q -e '/tmp/ph[hf]' datasets scikit-learn 'transformers>=4.57'")
sh("nvidia-smi --query-gpu=name,memory.total --format=csv")

ENV = dict(os.environ, PYTHONPATH="/tmp/ph/src:/tmp/ph/benchmarks",
           PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", TOKENIZERS_PARALLELISM="false")
E0 = f"{sys.executable} paper/e0_extract.py"
E1 = f"{sys.executable} paper/e1_encoder.py"

LANES = {
    "A": ["0", [f"{E0} text --model Qwen/Qwen3-4B-Instruct-2507 --speed --out {OUT}",
                f"{E0} image --model Qwen/Qwen3-VL-2B-Instruct --speed --out {OUT}",
                f"{E0} text --model ibm-granite/granite-3.3-2b-instruct --speed --out {OUT}"]],
    "B": ["1", [f"{E1} --resplits 0 1 2 3 4 --out {OUT}",
                f"{E1} --curve --out {OUT}",
                f"{E0} video --model Qwen/Qwen3-VL-2B-Instruct --speed --out {OUT} --ucf-root /kaggle/tmp/ucf"]],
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

final = lane("C", "0,1", [f"{E0} text --model ibm-granite/granite-3.3-8b-instruct --device auto "
                          f"--batch-size 8 --speed --out {OUT}"])
final.wait()
print(f"done in {(time.time() - t0) / 60:.0f} min", sorted(os.listdir(OUT)), flush=True)
for n in "ABC":
    print(f"--- lane {n} (tail)")
    sh(f"grep -a -v 'extract [0-9]*/' {OUT}/lane{n}.log | tail -25")
