"""Validate and collect both independent evaluations from the native trainer."""
import json
import math
from pathlib import Path

import numpy as np
import torch
import yaml
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

out = Path(__file__).resolve().parent
history = out.parents[2] / "dgmmwave/logs/hmpear_mmfi_cvpr/20251027_215452"
original = yaml.safe_load((history / "hparams.yaml").read_text())
results = {}
for trial in ("first", "second"):
    folder = out / "src/logs/hmpear_mmfi_cvpr" / trial
    recorded = yaml.safe_load((folder / "hparams.yaml").read_text())
    assert recorded == {**original, "version": trial}
    events = EventAccumulator(str(folder), size_guidance={"scalars": 0}).Reload()
    vals = events.Scalars("val_mpjpe")
    assert len(vals) == 100 and vals[-1].step + 1 == 24000
    assert all(math.isfinite(v.value) for v in vals + events.Scalars("train_loss"))
    best = min(vals, key=lambda v: v.value)
    file, = folder.glob("P4Transformer-*.ckpt")
    saved = torch.load(file, map_location="cpu", mmap=True, weights_only=False)
    assert saved["global_step"] == best.step + 1
    student = {k:v for k,v in saved["state_dict"].items() if k.startswith("model.")}
    assert len(student) == 65
    torch.save({"state_dict": student}, out / trial / "student.ckpt")
    test = {}
    for tag in ("test_mpjpe", "test_pampjpe"):
        measurement, = events.Scalars(tag)
        assert measurement.step == 24000
        test[tag] = measurement.value * 100
    results[trial] = {"native_mmbody_cm": test, "best_epoch": saved["epoch"]+1,
                      "hmpear_cm": best.value*100, "checkpoint": str(file)}
loss = ["train_loss_sup","train_loss_pseudo","train_loss_unsup_dynamic","train_loss_unsup_static"]
for name,p in [("reference",history)]+[(t,out/"src/logs/hmpear_mmfi_cvpr"/t) for t in results]:
    e = EventAccumulator(str(p),size_guidance={"scalars":0}).Reload()
    arrays = np.array([[v.value for v in e.Scalars(t)] for t in loss + ["train_loss"]])
    assert arrays.shape == (5,480)
    discrepancy = abs(arrays[4] - np.array([1,.1,.01,.01])@arrays[:4]).max()
    results.setdefault(name,{})["maximum_loss_reconstruction_error"] = float(discrepancy)
(out/"results.json").write_text(json.dumps(results,indent=2)+"\n")
print(json.dumps(results,indent=2))
