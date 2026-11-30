import argparse
import json
from pathlib import Path
import random
import sys
from unittest.mock import patch

import numpy as np
import torch
import yaml

out = Path(__file__).resolve().parent
repo = out.parents[1].parent / "dgmmwave"
sys.path.insert(0, str(out.parent / "historical_protocol_20261126/source_mmfi"))
from dataset.data_ours_api import OurDataModule, PipelineTransform

configs = [yaml.safe_load((repo / "logs/hmpear_mmfi_cvpr" / run / "hparams.yaml").read_text())
           for run in ("20251027_132156", "20251027_215452")]
diff = [key for key in configs[0].keys() | configs[1].keys() if configs[0].get(key) != configs[1].get(key)]
transforms = [PipelineTransform(cfg["train_pipeline"]) for cfg in configs]
cfg = configs[1]
for field in ("train_dataset", "unsup_dataset", "val_dataset"):
    for key in ("data_path", "ref_data_path"):
        if key in cfg[field]["params"]:
            cfg[field]["params"][key] = str(repo / cfg[field]["params"][key])
dm = OurDataModule(argparse.Namespace(**cfg))
dm.setup("fit")
ds = dm.train_dataset
idx = np.random.RandomState(2026).choice(len(ds), 256, replace=False)
counts = {}
seed_numpy = np.random.seed
for index in idx:
    pair = []
    for transform in transforms:
        ds.transform = transform
        random.seed(int(index))
        seed_numpy(int(index))
        stream = np.random.RandomState(int(index))
        def seed(value=None):
            seed_numpy(int(stream.randint(2**32, dtype=np.uint32)) if value is None else value)
        with patch.object(np.random, "seed", seed):
            pair.append(ds.collate_fn([ds[int(index)]]))
    for key, value in pair[0].items():
        counts[key] = counts.get(key, 0) + int(not torch.equal(value, pair[1][key]))
result = dict(n=len(idx), differing_fields=sorted(diff), changed_windows=counts)
(out / "input_comparison.json").write_text(json.dumps(result, indent=2))
print(result)
