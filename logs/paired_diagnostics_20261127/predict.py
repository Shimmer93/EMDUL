"""Evaluate historical and reproduced weights on shared radar windows."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
sys.path.insert(0, str(root / "logs/mmbody_hmpear_20261126"))

from dataset.base_dataset import BaseDataset
from dataset.data_api import create_dataset
from dataset.transforms.sampling import UniformSample
from full_training import window_copy, sample_window
from misc.skeleton import ITOPSkeleton
from misc.utils import load_cfg
from model.metrics import calculate_error
from model.model_api import create_model

class RecordDensity:
    def __call__(self, sample):
        sample["density"] = torch.tensor([len(pc) for pc in sample["point_clouds"]], dtype=torch.int32)
        return sample


def collate(samples):
    batch = BaseDataset.collate_fn(samples)
    batch["density"] = torch.stack([sample["density"] for sample in samples])
    return batch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("target", choices=("mmfi", "mmbody"))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--audit-sides", action="store_true")
    p.add_argument("--checkpoint", action="append", metavar="NAME=FILE")
    p.add_argument("--output-dir", type=Path)
    options = p.parse_args()
    run = root / "logs/historical_protocol_20261126"
    if options.target == "mmbody":
        split, expected = "test", 28109
        files = {
            "reference": root / "logs/reproduction_20261124/cvpr_reference_student.ckpt",
            "3407": run / "mmfi_seed3407/student.ckpt",
            "3408": run / "mmfi_seed3408/student.ckpt",
        }
    else:
        split, expected = "test_rdn_p3", 24895
        files = {
            "reference": root / "logs/mmbody_hmpear_20261126/reference_student.ckpt",
            "3407": run / "mmbody_seed3407_windowed/student.ckpt",
        }
        newer = run / "mmbody_seed3408_windowed/student.ckpt"
        if newer.is_file():
            files["3408"] = newer
    if options.checkpoint:
        if options.output_dir is None:
            p.error("--checkpoint requires a separate --output-dir")
        files = {}
        for entry in options.checkpoint:
            name, path = entry.split("=", 1)
            files[name] = Path(path).resolve()
    out_dir = options.output_dir or Path(__file__).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_cfg(str(run / "mmfi_archived_hparams.yaml"))
    cfg.model_params["feature_axis"] = 2
    sampler = cfg.test_pipeline[0]
    assert sampler["name"] == "UniformSample"
    assert sampler["params"] == {"pad_type": "start", "clip_len": 5}
    BaseDataset._build_sample = window_copy
    UniformSample.__call__ = sample_window
    dataset, _ = create_dataset("BaseDataset", {"data_path": f"data/{options.target}.pkl", "split": split}, cfg.test_pipeline)
    pad = [entry["name"] for entry in cfg.test_pipeline].index("Pad")
    dataset.transform.transforms.insert(pad, RecordDensity())
    assert len(dataset) == expected
    loader = DataLoader(dataset, batch_size=16, num_workers=2, collate_fn=collate,
                        generator=torch.Generator().manual_seed(3407))
    torch.cuda.set_per_process_memory_fraction(0.16)
    models = {}
    for name, file in files.items():
        state = torch.load(file, map_location="cpu", weights_only=True, mmap=True)["state_dict"]
        student = {key.removeprefix("model."): value for key, value in state.items() if key.startswith("model.")}
        model = create_model(cfg.model_name, cfg.model_params)
        model.load_state_dict(student, strict=True)
        models[name] = model.eval().cuda()
    ntarget = 16 if options.smoke else expected
    if options.audit_sides:
        poses = np.empty((len(files), ntarget, len(ITOPSkeleton.joint_names), 3), dtype=np.float32)
        ground_truth = np.empty(poses.shape[1:], dtype=np.float32)
    count = 0
    density = np.empty((ntarget, 5), dtype=np.int32)
    seq_ids = np.empty(ntarget, dtype=np.int32)
    frame_ids = np.empty(ntarget, dtype=np.int32)
    shape = (len(files), ntarget, len(ITOPSkeleton.joint_names))
    mp = np.empty(shape, dtype=np.float32)
    pa = np.empty(shape, dtype=np.float32)
    translation = np.empty((len(files), ntarget), dtype=np.float32)
    for batch in loader:
        n = len(batch["point_clouds"])
        output = slice(count, count + n)
        indices = batch["global_index"].numpy().ravel()
        assert np.array_equal(indices, np.arange(count, count + n))
        seq_ids[output] = np.asarray(dataset.split)[batch["sequence_index"].numpy().ravel()]
        frame_ids[output] = batch["index"].numpy().ravel()
        density[output] = batch["density"].numpy()
        points = batch["point_clouds"].cuda(non_blocking=True)
        radius = batch["radius"].numpy().reshape(-1, 1, 1, 1)
        joints = batch["keypoints"].numpy() * radius
        if options.audit_sides:
            ground_truth[output] = joints[:, 0]
        for i, model in enumerate(models.values()):
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                predicted = model(points).float().cpu().numpy() * radius
            if options.audit_sides:
                poses[i, output] = predicted[:, 0]
            a,b = calculate_error(predicted, joints, reduce=False)
            mp[i,output] = 100*a[:, 0, :]
            pa[i,output] = 100*b
            translation[i,output] = 100*np.linalg.norm((predicted-joints).mean(axis=-2).squeeze(1), axis=-1)
        count += n
        if options.smoke:
            break
    assert count == ntarget and np.isfinite(mp).all() and np.isfinite(pa).all()
    if options.audit_sides:
        filename = out_dir / f"{options.target}_side_audit.npz"
        np.savez_compressed(filename, models=list(files), sequence=seq_ids, frame=frame_ids,
                            gt=ground_truth, pred=poses)
    if not options.smoke and (not options.audit_sides or options.output_dir):
        raw_id,count_by_seq = np.unique(seq_ids, return_counts=True)
        assert raw_id.tolist() == [int(i) for i in sorted(dataset.split)]
        assert dict(zip(raw_id,count_by_seq)) == dict(zip(dataset.split, dataset.seq_lens))
        path = out_dir / f"{options.target}_frame_metrics.npz"
        np.savez_compressed(path, models=list(files), sources=[str(p.relative_to(root)) for p in files.values()],
                            joints=ITOPSkeleton.joint_names, sequence=seq_ids, frame=frame_ids, density=density,
                            mpjpe=mp, pa_mpjpe=pa, center_error=translation)
    print(options.target, count, {name: [float(mp[i].mean()), float(pa[i].mean())]
                                    for i,name in enumerate(files)}, flush=True)


if __name__ == "__main__":
    main()
