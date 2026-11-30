"""Verify the complete reproduction and report errors from the original evaluator."""
import csv
import json
from pathlib import Path
import sys

import torch

root = Path(__file__).resolve().parent
source, seed, *suffix = sys.argv[1:]
name = f"{source}_seed{seed}" + (suffix[0] if suffix else "")
training = root / name

def metrics(folder):
    with (folder / "metrics.csv").open() as handle:
        return list(csv.DictReader(handle))

val = [r for r in metrics(training) if r.get("val_mpjpe")]
assert len(val) == 100 and int(val[-1]["step"]) + 1 == 24000
best = min(val, key=lambda row: float(row["val_mpjpe"]))
checkpoint, = training.glob("P4Transformer-epoch=*.ckpt")
state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
assert int(best["epoch"]) == state["epoch"] and int(best["step"]) + 1 == state["global_step"]
student = {key: tensor for key, tensor in state["state_dict"].items() if key.startswith("model.")}
assert len(student) == 65
torch.save({"state_dict": student}, training / "student.ckpt")
comparison = {"mmfi": {"mmfi": [10.06, 7.01], "mmbody": [14.89, 11.11]},
              "mmbody": {"mmfi": [24.01, 14.33], "mmbody": [11.11, 6.89]}}
output = {
    "source": source, "seed": int(seed), "epochs": len(val), "updates": 24000,
    "checkpoint": str(checkpoint.relative_to(root)), "student": f"{name}/student.ckpt",
    "selected_epoch": 1 + state["epoch"],
    "selected_hmpear_mpjpe_cm": 100 * float(best["val_mpjpe"]),
    "tests": {},
}
for target in ("mmfi", "mmbody"):
    folder = root / f"{name}_test_{target}"
    row, = (r for r in metrics(folder) if r.get("test_mpjpe"))
    measured = [100 * float(row[key]) for key in ("test_mpjpe", "test_pampjpe")]
    target_paper = comparison[source][target]
    output["tests"][target] = {
        "mpjpe_pampjpe_cm": measured, "paper_cm": target_paper,
        "delta_cm": [m - p for m, p in zip(measured, target_paper)],
        "metrics_csv": f"{folder.name}/metrics.csv",
    }
(root / f"{name}_results.json").write_text(json.dumps(output, indent=2) + "\n")
print(json.dumps(output, indent=2))
