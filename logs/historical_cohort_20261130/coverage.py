"""Record the sampler permutations produced by the actual Lightning DDP loader."""
from pathlib import Path
import os
import sys
import numpy as np
from torch.utils.data import DistributedSampler

out = Path(__file__).resolve().parent
replay = out.parent / "historical_protocol_20261126"
sys.path.insert(0, str(replay))
import seeded_runtime

def capture(self, trainer, pl_module, batch, batch_idx):
    if batch_idx:
        return
    arrays = {}
    for branch, loader in trainer.train_dataloader.loaders.items():
        sampler = loader.sampler
        permutation = np.asarray(sampler.dataset._sampler_list)
        assert permutation.shape == (len(loader.dataset),)
        pos = np.asarray(list(DistributedSampler.__iter__(sampler)))
        arrays[branch] = permutation[pos[:240 * 64]]
    np.savez(out / f"coverage_{os.environ['AUDIT_MODE']}_rank{trainer.global_rank}.npz", **arrays)

seeded_runtime.BatchFingerprint.on_train_batch_start = capture
seeded_runtime.BatchFingerprint.on_train_end = lambda *args: None
path = replay / "replay.py"
source = path.read_text().replace('version = f"{opts.source}_seed{opts.seed}"',
                                 'version = "coverage_" + __import__("os").environ["AUDIT_MODE"]')
if os.environ["AUDIT_MODE"] == "original":
    source = source.replace('pl.seed_everything(hp.get("evaluation_seed", opts.seed), workers=True)', 'pass')
    source = source.replace('            install_augmentation()', '            pass')
sys.argv[1:] = ["mmfi", "--seeded-runtime", "--verify-batches", "a"]
exec(compile(source, str(path), "exec"), {"__name__": "__main__", "__file__": str(path)})
