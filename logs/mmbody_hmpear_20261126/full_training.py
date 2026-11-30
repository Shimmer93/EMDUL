"""Delegate to main.py with equivalent copies of the six-frame training windows."""
import runpy
import sys
from pathlib import Path
import yaml

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from dataset.base_dataset import BaseDataset
from dataset.transforms.sampling import UniformSample

build_sequence = BaseDataset._build_sample
sample_sequence = UniformSample.__call__


def window_copy(dataset, sequence, data_path, seq_idx, frame_idx, global_idx):
    first = max(0, frame_idx - 5)
    window = sequence.copy()
    for name in ("point_clouds", "keypoints"):
        window[name] = sequence[name][first:frame_idx + 1]
    result = build_sequence(dataset, window, data_path, seq_idx, frame_idx - first, global_idx)
    result["_original_index"] = frame_idx
    return result


def sample_window(transform, sample):
    result = sample_sequence(transform, sample)
    result["index"] = result.pop("_original_index")
    return result


def validate_config(cfg):
    for name, steps in cfg.items():
        if name.endswith("_pipeline"):
            sampler = steps[0]
            assert sampler["name"] == "UniformSample"
            assert sampler["params"]["pad_type"] == "start" and sampler["params"]["clip_len"] <= 6
            assert sampler["params"].get("offset", 0) == 0


if __name__ == "__main__":
    cfg = yaml.safe_load(Path(sys.argv[sys.argv.index("-c") + 1]).read_text())
    validate_config(cfg)
    BaseDataset._build_sample = window_copy
    UniformSample.__call__ = sample_window
    runpy.run_path(str(root / "main.py"), run_name="__main__")
