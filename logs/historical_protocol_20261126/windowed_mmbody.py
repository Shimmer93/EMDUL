"""Copy only the mmBody frames used by the archived first transform."""
from copy import deepcopy
import inspect
from pathlib import Path
from textwrap import dedent

import numpy as np


def copy_sample(sequence, frame, data_path, transform):
    if Path(data_path).name != "mmbody.pkl":
        return deepcopy(sequence)
    clip_len = transform.transforms[0].clip_len
    start = max(0, frame - clip_len + 1)
    window = sequence.copy()
    for field in ("point_clouds", "keypoints"):
        window[field] = sequence[field][start:frame + 1]
    copied = deepcopy(window)
    copied["_window_start"] = start
    return copied


def install(hp):
    from dataset import reference_dataset, temporal_dataset
    from dataset.transforms import GetCentroid, UniformSample

    for name in ("ref_pipeline", "unsup_pipeline", "test_pipeline"):
        first = hp[name][0]
        assert first["name"] == "UniformSample" and first["params"]["pad_type"] == "start"
        assert "ori_key" not in first and "prob" not in first
    paired, unsup = (hp[key]["params"] for key in ("train_dataset", "unsup_dataset"))
    assert not paired.get("ref_both") and not paired.get("ref_trans")
    assert not unsup.get("trans") and not unsup.get("both")

    original_uniform = UniformSample.__call__
    original_centroid = GetCentroid.__call__

    def centroid_from_keypoints(self, sample):
        if self.centroid_type != "kps":
            return original_centroid(self, sample)
        joints = np.concatenate(sample["keypoints"], axis=0)
        sample["centroid"] = np.array([np.median(joints[:, 0]), np.min(joints[:, 1]), np.median(joints[:, 2])])
        return sample

    def uniform_on_window(self, sample):
        start = sample.pop("_window_start", None)
        if start is None:
            return original_uniform(self, sample)
        index = sample["index"]
        sample["index"] = index - start
        original_uniform(self, sample)
        sample["index"] = index
        return sample

    # Preserve the original indexing, reference RNG, metadata and transform chain.
    def replace_copy(module, cls, original, replacement):
        source = dedent(inspect.getsource(cls.__getitem__))
        assert source.count(original) == 1
        module.__dict__["copy_sample"] = copy_sample
        local = {}
        exec(compile(source.replace(original, replacement), inspect.getfile(cls), "exec"), module.__dict__, local)
        cls.__getitem__ = local["__getitem__"]

    cls = temporal_dataset.TemporalDataset
    replace_copy(
        temporal_dataset, cls,
        "deepcopy(self.data[seq_idx])",
        "copy_sample(self.data[seq_idx], idx, self.data_path, self.transform)",
    )
    cls = reference_dataset.ReferenceDataset
    # Compiling outside the class removes the implicit class binding used by super().
    module_name = reference_dataset
    source = dedent(inspect.getsource(cls.__getitem__))
    assert source.count("deepcopy(self.ref_data[ref_seq_idx])") == 1
    assert source.count("super().__getitem__(idx)") == 1
    source = source.replace("super().__getitem__(idx)", "TemporalDataset.__getitem__(self, idx)")
    source = source.replace(
        "deepcopy(self.ref_data[ref_seq_idx])",
        "copy_sample(self.ref_data[ref_seq_idx], ref_idx, self.ref_data_path, self.ref_transform)",
    )
    module_name.__dict__["copy_sample"] = copy_sample
    local = {}
    exec(compile(source, inspect.getfile(cls), "exec"), module_name.__dict__, local)
    cls.__getitem__ = local["__getitem__"]
    UniformSample.__call__ = uniform_on_window
    GetCentroid.__call__ = centroid_from_keypoints
