"""One-variable replay with independent permutations of train windows across ranks."""
from pathlib import Path
import sys

import torch
from torch.utils.data import RandomSampler
from lightning_fabric.utilities.distributed import DistributedSamplerWrapper

out = Path(__file__).resolve().parent
root = out.parent / "historical_protocol_20261126"
sys.path.insert(0, str(root))
original_iter = DistributedSamplerWrapper.__iter__

def independent_iter(self):
    iterator = original_iter(self)
    inner = self.dataset._sampler
    if self.rank == 1 and isinstance(inner, RandomSampler):
        generator = torch.Generator().manual_seed(3407 + self.epoch * 1000000 + len(inner))
        self.dataset._sampler_list = torch.randperm(len(inner), generator=generator).tolist()
    if self.epoch == 0 and isinstance(inner, RandomSampler):
        import numpy as np
        pos = list(torch.utils.data.DistributedSampler.__iter__(self))
        indices = np.asarray(self.dataset._sampler_list)[pos[:240 * 64]]
        np.save(out / f"fit_{len(inner)}_rank{self.rank}.npy", indices)
    return iterator

DistributedSamplerWrapper.__iter__ = independent_iter
path = root / "replay.py"
source = path.read_text()
assert source.count('version += "_seeded_cu121"') == 1
source = source.replace('version += "_seeded_cu121"', 'version += "_seeded_cu121_rank_shuffle"\n        hp["rank1_independent_sampler"] = True')
exec(compile(source, str(path), "exec"), {"__name__": "__main__", "__file__": str(path)})
