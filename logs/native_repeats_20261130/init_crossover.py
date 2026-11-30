"""Reproduce the first native model initialization on the seeded training stream."""
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch

out = Path(__file__).resolve().parent
root = out.parent / "historical_protocol_20261126"
sys.path.insert(0, str(root))

def apply_initialization(model, args):
    # Swap rank-zero weights while preserving the baseline RNG streams.
    init = torch.load(out/"first/before_model_rank0.pt", map_location="cpu")
    py_state, np_state = random.getstate(), np.random.get_state()
    baseline_rng = torch.get_rng_state()
    def digest(m):
        h = hashlib.sha256()
        for key,v in m.state_dict().items():
            h.update(key.encode())
            h.update(v.detach().cpu().numpy().tobytes())
        return h.hexdigest()
    old = digest(model)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(init["torch"])
            random.setstate(init["python"])
            np.random.set_state(init["numpy"])
            replacement = type(model)(args)
            model.load_state_dict(replacement.state_dict(), strict=True)
    finally:
        np.random.set_state(np_state)
        random.setstate(py_state)
    assert torch.equal(torch.get_rng_state(), baseline_rng)
    new = digest(model)
    assert old != new
    rank = os.environ.get("LOCAL_RANK","0")
    (out/f"{args.version}_init_rank{rank}.json").write_text(json.dumps(
        {"baseline":old,"native_first":new,"post_constructor_rng_preserved":True},indent=2))

path = root / "replay.py"
source = path.read_text().replace('version += "_seeded_cu121"', 'version += "_seeded_cu121_init_first"\n        hp["initialization_from"] = "native_repeat_first_rank0"')
assert source.count("    model = LitModel(args)") == 1
source = source.replace("    model = LitModel(args)", "    model = LitModel(args)\n    if not opts.test:\n        apply_initialization(model, args)")
exec(compile(source, str(path), "exec"), {"__name__": "__main__", "__file__": str(path),
                                         "apply_initialization": apply_initialization})
