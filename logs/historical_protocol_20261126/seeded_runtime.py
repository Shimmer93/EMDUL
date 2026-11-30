"""Archived CUDA extensions and worker-seeded augmentation for the MM-Fi replay."""
from copy import deepcopy
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytorch_lightning as pl
import torch


def install_augmentation():
    from dataset.transforms import MultipleKeyAggregate

    def apply(self, sample):
        worker_rng = np.random.get_state()
        try:
            # Keep the archived random draws inside a grouped transform.
            np.random.seed(42)
            for transform in self.transforms:
                for key in self.more_keys:
                    paired = deepcopy(sample)
                    paired[self.ori_key] = paired[key]
                    sample[key] = transform(paired)[self.ori_key]
                sample = transform(sample)
            return sample
        finally:
            np.random.set_state(worker_rng)

    MultipleKeyAggregate.__call__ = apply


def load_extension(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[name] = module
    return module


def install_runtime(dgmmwave):
    from torch.utils import cpp_extension

    assert torch.__version__ == "2.1.0+cu121" and torch.version.cuda == "12.1"
    pointnet_dir = dgmmwave / "model/P4Transformer/build/lib.linux-x86_64-3.9/pointnet2"
    pointnet, = pointnet_dir.glob("_ext*.so")
    chamfer = Path.home() / ".cache/torch_extensions/py39_cu121/cd/cd.so"
    load_extension("pointnet2._ext", pointnet)

    def load(name, sources):
        assert name == "cd" and Path(sources[0]).name == "chamfer_distance.cpp"
        return load_extension(name, chamfer)

    with patch.object(cpp_extension, "load", load):
        from model import model_api
    assert model_api.LitModel is not None
    return {
        "pytorch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "lightning": pl.__version__,
        "numpy": np.__version__,
        "extensions": {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in (pointnet, chamfer)},
    }


class BatchFingerprint(pl.Callback):
    def __init__(self, output_path, expected_batches):
        self.output_path = output_path
        self.expected_batches = expected_batches
        self.batches = []

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        signatures = {}
        for branch, fields in batch.items():
            for field, tensor in fields.items():
                array = tensor.detach().cpu().contiguous().numpy()
                signatures[f"{branch}.{field}"] = {
                    "shape": list(array.shape),
                    "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
                }
        self.batches.append(signatures)

    def on_train_end(self, trainer, pl_module):
        assert len(self.batches) == self.expected_batches
        path = self.output_path / f"batches_rank{trainer.global_rank}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.batches, indent=2) + "\n")
