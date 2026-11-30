"""Load the archived native binaries and record each rank's initial RNG states."""
import hashlib
import os
from pathlib import Path
import random
import sys
from importlib.util import spec_from_file_location, module_from_spec

import numpy as np
import torch
from torch.utils import cpp_extension

root = Path(os.environ["NATIVE_REPLAY_ROOT"])
dg = root.parents[2] / "dgmmwave"
out = root / os.environ["NATIVE_TRIAL"]
rank = os.environ.get("LOCAL_RANK", "0")
assert torch.__version__ == "2.1.0+cu121"

def binary(name, path, expected):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[name] = module
    return module

ext_dir = dg / "model/P4Transformer/build/lib.linux-x86_64-3.9/pointnet2"
binary("pointnet2._ext", next(ext_dir.glob("_ext*.so")),
       "b7b3552c9dc2f385f9217bf466fdd7fb9e7f718e35069af0de203cd4ff802461")
load_default = cpp_extension.load
def load(name, sources, *args, **kwargs):
    if name == "cd" and Path(sources[0]).name == "chamfer_distance.cpp":
        return binary(name, Path.home()/".cache/torch_extensions/py39_cu121/cd/cd.so",
                      "2b2abe5d8511bab9a682966ffd4de77d573ea1ec854cdb2ce6e06f979b179929")
    return load_default(name, sources, *args, **kwargs)
cpp_extension.load = load

def record(frame, event, arg):
    if event == "call" and frame.f_code.co_name == "__init__" and frame.f_code.co_filename.endswith("/model/model_api.py") and type(frame.f_locals.get("self")).__name__ == "LitModel":
        sys.setprofile(None)
        torch.save({"torch": torch.get_rng_state(), "python": random.getstate(),
                    "numpy": np.random.get_state(), "torch_initial_seed": torch.initial_seed()},
                   out / f"before_model_rank{rank}.pt")

sys.setprofile(record)
