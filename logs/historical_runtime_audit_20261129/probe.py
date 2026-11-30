"""Compare the archived training pipeline under controlled randomness and runtimes."""
import argparse
from contextlib import nullcontext
from datetime import datetime
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import random
import sys
from unittest.mock import patch

import numpy as np
import torch
import yaml


AUDIT = Path(__file__).resolve().parent
REPLAY = AUDIT.parent / "historical_protocol_20261126"
PROJECT = AUDIT.parents[1]
DGMMWAVE = PROJECT.parent / "dgmmwave"
HOME = PROJECT.parents[1]
SEED = 3407


def config(source="mmfi"):
    hp = yaml.safe_load((REPLAY / f"{source}_archived_hparams.yaml").read_text())
    for dataset in ("train_dataset", "unsup_dataset", "val_dataset"):
        params = hp[dataset]["params"]
        for key in ("data_path", "ref_data_path"):
            if key in params:
                params[key] = str(DGMMWAVE / params[key])
    return argparse.Namespace(**hp)


def reset_rngs():
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)


def digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def compare_batches(a, b):
    results = {}
    for branch in a:
        for name in a[branch]:
            left, right = a[branch][name], b[branch][name]
            delta = (left - right).float().abs()
            changed = (delta > 0).reshape(len(left), -1).any(dim=1)
            results[f"{branch}.{name}"] = {
                "changed_windows": changed.sum().item(),
                "total_windows": len(left),
                "mean_abs_delta": delta.mean().item(),
                "max_abs_delta": delta.max().item(),
            }
    return results


def data_probe(tag, source):
    from dataset.data_ours_api import OurDataModule

    hp = config(source)
    if source == "mmbody":
        sys.path.append(str(REPLAY))
        from windowed_mmbody import install
        install(vars(hp))
    dm = OurDataModule(hp)
    dm.setup("fit")
    indices = np.random.RandomState(20251129)
    sup_indices = indices.choice(len(dm.train_dataset), 16, replace=False)
    unsup_indices = indices.choice(len(dm.unsup_dataset), 16, replace=False)
    val_indices = indices.choice(len(dm.val_dataset), 16, replace=False)
    original_seed = np.random.seed

    def make_batch(entropy):
        reset_rngs()
        entropy_stream = np.random.RandomState(entropy) if entropy is not None else None
        calls = 0

        def seed(value=None):
            nonlocal calls
            if value is None:
                calls += 1
                if entropy_stream is not None:
                    value = int(entropy_stream.randint(2**32, dtype=np.uint32))
            original_seed(value)

        with patch.object(np.random, "seed", seed):
            sup = dm.train_collate_fn([dm.train_dataset[int(i)] for i in sup_indices])
        reset_rngs()
        unsup = dm.unsup_collate_fn([dm.unsup_dataset[int(i)] for i in unsup_indices])
        reset_rngs()
        val = dm.val_collate_fn([dm.val_dataset[int(i)] for i in val_indices])
        return {"sup": sup, "unsup": unsup, "val": val}, calls

    native_a, calls = make_batch(None)
    native_b, _ = make_batch(None)
    controlled_a, _ = make_batch(123456)
    controlled_repeat, _ = make_batch(123456)
    controlled_b, _ = make_batch(654321)
    repeat = compare_batches(controlled_a, controlled_repeat)
    assert all(item["changed_windows"] == 0 for item in repeat.values())
    output = {
        "torch": torch.__version__,
        "numpy": np.__version__,
        "source": source,
        "seed": SEED,
        "sup_indices": sup_indices.tolist(),
        "unsup_indices": unsup_indices.tolist(),
        "val_indices": val_indices.tolist(),
        "entropy_reseeds": calls,
        "normal_repeats": compare_batches(native_a, native_b),
        "same_entropy": repeat,
        "different_entropy": compare_batches(controlled_a, controlled_b),
    }
    (AUDIT / f"data_{tag}.json").write_text(json.dumps(output, indent=2) + "\n")
    torch.save({"a": controlled_a, "b": controlled_b}, AUDIT / f"batches_{tag}.pt")
    for comparison in ("normal_repeats", "same_entropy", "different_entropy"):
        print(comparison, {k: v["changed_windows"] for k, v in output[comparison].items()})


def load_extension(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[name] = module
    return module


def original_model(runtime):
    from torch.utils import cpp_extension

    if runtime == "cu121":
        directory = DGMMWAVE / "model/P4Transformer/build/lib.linux-x86_64-3.9/pointnet2"
        pointnet = next(directory.glob("_ext*.so"))
        cd = HOME / ".cache/torch_extensions/py39_cu121/cd/cd.so"
        load_extension("pointnet2._ext", pointnet)
    else:
        cd = REPLAY / "extensions/cd/cd.so"

    def load(name, sources):
        assert name == "cd" and Path(sources[0]).name == "chamfer_distance.cpp"
        return load_extension(name, cd)

    with patch.object(cpp_extension, "load", load):
        from model.model_api import LitModel
    return LitModel


def sampled_parameters(named, gradient=False):
    sampled = []
    for name, parameter in named:
        tensor = parameter.grad if gradient else parameter
        assert tensor is not None, name
        flat = tensor.detach().flatten()
        sampled.append(flat[::max(1, flat.numel() // 1024)][:1024])
    return torch.cat(sampled).float().cpu()


def train_probe(tag, runtime, batch_key, initialization_seed, precision, steps,
                batch_size, initial=None):
    model_class = original_model(runtime)
    hp = config()
    reset_rngs()
    torch.manual_seed(initialization_seed)
    model = model_class(hp)
    initial_digests = {name: digest(tensor) for name, tensor in model.state_dict().items()}
    if initial:
        reference = torch.load(initial, map_location="cpu", weights_only=True)
        model.load_state_dict(reference)
    torch.backends.cudnn.benchmark = hp.benchmark
    model.cuda().train()
    optimizer = model.configure_optimizers()[0][0]
    amp = precision == "amp"
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    raw = torch.load(AUDIT / "batches_current.pt", map_location="cpu", weights_only=True)
    batch = {branch: {name: value[:batch_size].cuda() for name, value in raw[batch_key][branch].items()}
             for branch in ("sup", "unsup")}
    data_digests = {f"{branch}.{name}": digest(value) for branch, part in batch.items()
                    for name, value in part.items()}
    reset_rngs()
    first_predictions = {"student": [], "teacher": []}
    hooks = []
    for side, network in (("student", model.model), ("teacher", model.model_teacher)):
        def capture(module, inputs, output, *, destination=first_predictions[side]):
            destination.append(output.detach().float().cpu())
        hooks.append(network.register_forward_hook(capture))
    initial_params = sampled_parameters(model.named_parameters())
    history = []
    values = {}
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=amp, dtype=torch.float16) if amp else nullcontext():
            losses, _, _, _ = model._calculate_loss(batch)
        scaler.scale(losses["loss"]).backward()
        scaler.unscale_(optimizer)
        grad = sampled_parameters(model.named_parameters(), gradient=True)
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        history.append({
            "step": step + 1, "losses": {k: v.item() for k, v in losses.items()},
            "amp_scale": scale, "next_amp_scale": scaler.get_scale(),
            "sampled_gradient_l2": grad.norm().item(),
        })
        if step == 0:
            for hook in hooks:
                hook.remove()
            for side, predictions in first_predictions.items():
                assert len(predictions) == 4, (side, len(predictions))
                values[f"first_{side}_unlabeled_predictions"] = torch.stack(predictions[-2:])
            values["first_gradient"] = grad
            values["first_update"] = sampled_parameters(model.named_parameters()) - initial_params
    values["last_update"] = sampled_parameters(model.named_parameters()) - initial_params
    from pointnet2 import _ext
    output = {
        "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "numpy": np.__version__, "pointnet_extension": _ext.__file__, "chamfer_extension": sys.modules["cd"].__file__,
        "batch": batch_key, "batch_size": batch_size, "batch_digests": data_digests,
        "initialization_seed": initialization_seed, "initial_digests": initial_digests,
        "precision": precision, "steps": history, "created": datetime.now().isoformat(),
    }
    (AUDIT / f"train_{tag}.json").write_text(json.dumps(output, indent=2) + "\n")
    torch.save(values, AUDIT / f"train_{tag}.pt")
    print("first", history[0], "last", history[-1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("data", "train"))
    parser.add_argument("tag")
    parser.add_argument("--source", choices=("mmfi", "mmbody"), default="mmfi")
    parser.add_argument("--runtime", choices=("cu121", "cu128"), default="cu128")
    parser.add_argument("--batch", default="a")
    parser.add_argument("--initialization-seed", type=int, default=SEED)
    parser.add_argument("--precision", choices=("amp", "fp32"), default="amp")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--initial")
    args = parser.parse_args()
    sys.path.insert(0, str(REPLAY / f"source_{args.source}"))
    if args.phase == "data":
        data_probe(args.tag, args.source)
    else:
        assert args.source == "mmfi"
        train_probe(args.tag, args.runtime, args.batch, args.initialization_seed,
                    args.precision, args.steps, args.batch_size, args.initial)
