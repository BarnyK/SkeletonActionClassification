"""Reproducible performance benchmark suite for SkeletonActionClassification."""
from __future__ import annotations

import copy
import glob
import json
import sys
import time
import types
from pathlib import Path

import numpy as np


def _install_alphapose_stubs() -> None:
    """Stub optional AlphaPose modules if not installed in this environment."""
    class _StubMod(types.ModuleType):
        def __getattr__(self, name: str):
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            return lambda *a, **kw: None

    for mod_name in [
        "alphapose",
        "alphapose.utils",
        "alphapose.utils.presets",
        "alphapose.utils.transforms",
        "alphapose.models",
        "alphapose.utils.config",
        "detector",
        "detector.apis",
        "detector.yolo_api",
    ]:
        if mod_name not in sys.modules:
            sys.modules[mod_name] = _StubMod(mod_name)


def _bench(fn, runs: int = 10) -> float:
    fn()  # warmup
    t0 = time.perf_counter()
    for _ in range(runs):
        fn()
    return (time.perf_counter() - t0) / runs * 1000.0


def run_benchmarks(save_json: str | None = None) -> dict[str, float]:
    _install_alphapose_stubs()
    import torch

    from datasets.pose_dataset import create_tpgcn_branches
    from datasets.sampler import Sampler
    from datasets.transform_wrappers import TransformsList
    from preprocessing import (
        keypoint_fill as kf,
        nms,
        normalizations as norm,
        skeleton_filters as sf,
        tracking,
    )
    from shared.structs import SkeletonData

    files = sorted(glob.glob("sample_files/*.pkl"))
    if not files:
        raise RuntimeError("No sample_files/*.pkl found; run from repo root.")

    results: dict[str, float] = {}

    # 1. Preprocessing stages
    def load_all():
        return [SkeletonData.load(f) for f in files]

    raw_loaded = load_all()
    results["prep.load_pkl_4files_ms"] = _bench(load_all, runs=5)

    def stage_bench(key: str, fn, data_list, runs: int = 5):
        t_total = 0.0
        outs = None
        for r in range(runs + 1):
            clones = [copy.deepcopy(d) for d in data_list]
            t0 = time.perf_counter()
            outs = [fn(d) for d in clones]
            dt = (time.perf_counter() - t0) * 1000.0
            if r > 0:
                t_total += dt
        results[key] = t_total / runs
        return outs

    s1 = stage_bench("prep.box_filter_ms", lambda d: (sf.remove_bodies_by_box_confidence(d, 0.25), d)[1], raw_loaded)
    s2 = stage_bench("prep.nms_ms", lambda d: (nms.nms(d), d)[1], s1)
    s3 = stage_bench(
        "prep.pose_conf_filter_ms",
        lambda d: (sf.remove_by_max_possible_pose_confidence(d, 0.25), d)[1],
        s2,
    )
    s4 = stage_bench("prep.pose_track_ms", lambda d: (tracking.pose_track(d.frames), d)[1], s3)
    s5 = stage_bench("prep.select_tracks_ms", lambda d: (tracking.select_tracks_by_motion(d, 2), d)[1], s4)

    def do_fmf(d):
        for tid in d.get_all_tids():
            kf.fill_missing_frames(d, tid)
        return d

    s6 = stage_bench("prep.fill_missing_frames_ms", do_fmf, s5)
    s7 = stage_bench(
        "prep.keypoint_fill_interp_ms",
        lambda d: (kf.keypoint_fill(d, "interpolation", 0.2), d)[1],
        s6,
    )
    stage_bench(
        "prep.to_matrix_ms",
        lambda d: (d.to_matrix(), d.to_matrix_confidences()),
        s7,
    )
    results["prep.total_pkl_4files_ms"] = sum(
        results[k]
        for k in [
            "prep.load_pkl_4files_ms",
            "prep.box_filter_ms",
            "prep.nms_ms",
            "prep.pose_conf_filter_ms",
            "prep.pose_track_ms",
            "prep.select_tracks_ms",
            "prep.fill_missing_frames_ms",
            "prep.keypoint_fill_interp_ms",
            "prep.to_matrix_ms",
        ]
    )

    # 2. Dataset __getitem__ / Feature extraction
    sample_mat = s7[1].to_matrix().astype(np.float32)
    sampler_tr = Sampler(window_length=64, samples_per_window=64, test_mode=False)
    clip = sampler_tr(sample_mat)
    snorm = norm.create_norm_func("spine_align")
    snorm.load_from_state_dict({"scale": 100.0, "skeleton_type": "coco17", "align": True, "use_mean": False})

    transforms = [cls("coco17") for cls in TransformsList]
    branch_spec = [
        ["joints", "joints_relative"],
        ["joint_motion", "joint_accel"],
        ["bones", "bone_motion"],
        ["bones", "bone_accel"],
    ]

    results["dataset.sampler_ms"] = _bench(lambda: sampler_tr(sample_mat), runs=200)
    results["dataset.norm_ms"] = _bench(lambda: snorm(clip), runs=200)

    def run_fe():
        feats = {"joints": clip}
        for tr in transforms:
            feats = tr(feats)
        return feats

    feats_out = run_fe()
    results["dataset.all_transforms_ms"] = _bench(run_fe, runs=200)
    results["dataset.tpgcn_branches_ms"] = _bench(
        lambda: create_tpgcn_branches(feats_out, branch_spec, clip, symmetry=False, copy_pad=True),
        runs=200,
    )
    results["dataset.total_getitem_ms"] = (
        results["dataset.sampler_ms"]
        + results["dataset.norm_ms"]
        + results["dataset.all_transforms_ms"]
        + results["dataset.tpgcn_branches_ms"]
    )

    print(json.dumps(results, indent=2))
    if save_json:
        Path(save_json).write_text(json.dumps(results, indent=2) + "\n")
    return results


if __name__ == "__main__":
    out_path = sys.argv[1] if len(sys.argv) > 1 else None
    run_benchmarks(out_path)
