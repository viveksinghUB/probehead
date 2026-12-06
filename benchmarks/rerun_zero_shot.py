"""Re-run only the zero-shot baseline (calibrated like every other method) and the
readout check, updating existing results JSON in place. Datasets are rebuilt
deterministically, so rows and splits match the original runs exactly."""
from __future__ import annotations

import json
import time

import text_multihead as tm
import vision_multihead as vm
from common import env_info, save, zero_shot_eval

import probehead as ph


def rerun(path: str, kind: str, device="cuda", batch_size=16, ucf_root="/content/ucf"):
    r = json.load(open(path))
    t = time.time()
    if kind == "text":
        data, qs, modality, frames = tm.build_dataset(1500), tm.ZS, None, 6
        bb = ph.Backbone(r["model"], ph.Prompt("x"), dtype=r["dtype"], device=device,
                         adapter_options={"max_input_tokens": 256})
    else:
        if kind == "image":
            data, names = vm.cifar_dataset(300), vm.CIFAR
            zq, frames = "Is this a photo of a {}?", 8
        else:
            data, names = vm.ucf_dataset(8, root=ucf_root)
            zq, frames = "Is the person in this video doing this action: {}?", 8
        qs = {f"is_{n}": zq.format(vm.readable(n)) for n in names}
        if kind == "image":
            qs["animal"] = "Is there an animal in this photo?"
        modality = "vision"
        bb = ph.Backbone(r["model"], ph.Prompt("x"), modality="vision", dtype=r["dtype"], device=device,
                         frames=frames)
    assert data.counts() == r["splits"], (data.counts(), r["splits"])   # same rows as the original run
    zs = zero_shot_eval(r["model"], bb._ensure_loaded(), bb.num_layers, data, qs, modality=modality,
                        dtype=r["dtype"], device=device, frames=frames, batch_size=batch_size)
    r["heads"]["zero_shot"], r["heads"]["zero_shot_raw"] = zs["calibrated"], zs["raw"]
    r["readout_check"] = zs["readout_check"]
    if kind != "text":
        r["top1_accuracy"]["zero_shot"] = vm.top1(data, zs["probs"], names)
        print("zero-shot top-1", r["top1_accuracy"]["zero_shot"])
    r["zero_shot_rerun"] = {"env": env_info(), "seconds": round(time.time() - t, 1),
                            "note": "calibrated on calib (Platt + F1 threshold); raw P(YES) at 0.5 in zero_shot_raw"}
    save(r, path)
    del bb
    import gc

    import torch
    gc.collect()
    torch.cuda.empty_cache()
