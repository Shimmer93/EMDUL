"""Summarize controlled differences in the archived training audit."""
import json

import torch

from probe import AUDIT, compare_batches


def read(name):
    return json.loads((AUDIT / f"{name}.json").read_text())


def load(name):
    return torch.load(AUDIT / f"{name}.pt", map_location="cpu", weights_only=True)


def compare(reference, other):
    name_a, name_b = f"train_{reference}", f"train_{other}"
    settings_a, settings_b = read(name_a), read(name_b)
    tensors_a, tensors_b = load(name_a), load(name_b)
    assert tensors_a.keys() == tensors_b.keys()
    assert settings_a["precision"] == settings_b["precision"]
    assert settings_a["batch_size"] == settings_b["batch_size"]
    metrics = {}
    for field, a in tensors_a.items():
        b = tensors_b[field]
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        delta = (b - a).double()
        metrics[field] = {
            "relative_l2_delta": delta.norm().item() / a.double().norm().item(),
            "max_abs_delta": delta.abs().max().item(),
            "mean_abs_delta": delta.abs().mean().item(),
        }
    return {
        "initial_state_identical": settings_a["initial_digests"] == settings_b["initial_digests"],
        "batch_fields_changed": [name for name, sha in settings_a["batch_digests"].items()
                                 if settings_b["batch_digests"][name] != sha],
        "runtime": [[settings[k] for k in ("torch", "cuda", "cudnn")]
                    for settings in (settings_a, settings_b)],
        "first_loss": [settings["steps"][0]["losses"]["loss"] for settings in (settings_a, settings_b)],
        "last_loss": [settings["steps"][-1]["losses"]["loss"] for settings in (settings_a, settings_b)],
        "values": metrics,
    }


if __name__ == "__main__":
    comparisons = {
        "current_runtime_repeat": ("current_fixed", "current_repeat"),
        "archive_runtime_repeat": ("archive_fixed", "archive_repeat"),
        "runtime_same_gpu": ("current_fixed", "archive_repeat"),
        "different_entropy": ("current_fixed", "current_entropy"),
        "different_initialization": ("current_fixed", "current_init"),
    }
    train = {name: compare(*runs) for name, runs in comparisons.items()}
    for name, result in train.items():
        assert result["initial_state_identical"] == (name != "different_initialization")
        assert bool(result["batch_fields_changed"]) == (name == "different_entropy")
        print(name, "initial_state_identical", result["initial_state_identical"],
              "batch_fields_changed", result["batch_fields_changed"])
        print({key: round(100 * value["relative_l2_delta"], 7)
               for key, value in result["values"].items()})
    data_runtime = compare_batches(load("batches_current")["a"], load("batches_cu121")["a"])
    data = {name: read(f"data_{name}") for name in ("current", "cu121", "mmbody")}
    output = {"train": train, "data": data, "data_runtime_same_entropy": data_runtime}
    (AUDIT / "summary.json").write_text(json.dumps(output, indent=2) + "\n")
