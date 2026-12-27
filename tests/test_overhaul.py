"""Comprehensive regression & equivalence tests for Phases 0-3."""
from __future__ import annotations

import glob
import os
import pickle
import tempfile

import numpy as np
import pytest
import torch

from datasets.augments import RandomScale
from datasets.gpu_features import BatchFeatureExtractor
from datasets.pose_dataset import (
    PoseDataset,
    solve_feature_transform_requirements,
    transform_to_stgcn_input,
    transform_to_tpgcn_input,
)
from datasets.sampler import Sampler
from datasets.transform_wrappers import ToBoneAccel, ToBones, TransformsDict, calculate_channels
from preprocessing import (
    fast_ops,
    feature_extraction as fe,
    keypoint_fill as kf,
    nms,
    normalizations as norm,
    skeleton_filters as sf,
    tracking,
)
from procedures.config import GeneralConfig
from runner import build_parser
from shared.dataset_info import DatasetInfo, name_to_ntu_data, name_to_ut_data
from shared.dataset_statics import ntu_splits, ut_splits, zero_adjust_map
from shared.packed import PackedSkeleton
from shared.skeletons import SKELETON_REGISTRY, angles_map, ntu_coco
from shared.structs import Body, FrameData, SkeletonData


# ---------------------------------------------------------------------------
# 1. Skeleton definitions & DatasetInfo
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", sorted(SKELETON_REGISTRY.keys()))
def test_skeleton_parts_partition_all_nodes(name: str):
    spec = SKELETON_REGISTRY[name]
    all_nodes = [int(x) for part in spec.parts for x in part]
    assert len(all_nodes) == spec.num_nodes, f"{name} parts duplicate/omit nodes"
    assert set(all_nodes) == set(range(spec.num_nodes))


def test_angles_map_uses_layout_specific_angles_to_zero():
    assert angles_map["coco17"][1] == (5, 6)
    assert angles_map["ntu"][1] == (0, 20)
    assert angles_map["ntu_coco"][1] == (1, 8)


def test_dataset_info_ut_and_ntu_regexes():
    ut_info = name_to_ut_data("/tmp/1_2_3.coco17.apskel.pkl")
    assert ut_info == DatasetInfo("ut", {"subject": 1, "camera": 2, "action": 3})
    assert ut_info.to_filename() == "1_2_3"

    ntu_info = name_to_ntu_data("S001C002P003R001A010.coco17.apskel.npz")
    assert ntu_info is not None
    assert ntu_info.to_filename() == "S001C002P003R001A010"


def test_splits_handle_empty_data():
    tr, te = ntu_splits.ntu_xsub_split([])
    assert tr["action"] == [] and te["action"] == []
    tr_ut, te_ut = ut_splits.ut_whole_train([])
    assert tr_ut["action"] == [] and te_ut["action"] == []
    assert zero_adjust_map({10: "a", 2: "b", 5: "c"}) == {0: "b", 1: "c", 2: "a"}


# ---------------------------------------------------------------------------
# 2. Feature extraction & normalizations
# ---------------------------------------------------------------------------
def test_to_motion_and_to_accel_zero_initial_frames():
    # Linear ramp x(t) = t -> velocity = 1 for t>=1, accel = 0 everywhere
    t = np.arange(5, dtype=np.float32)[:, None, None]
    mat = np.broadcast_to(t, (1, 5, 17, 2)).copy()
    mot = fe.to_motion(mat)
    acc = fe.to_accel(mat)
    np.testing.assert_allclose(mot[:, 0], 0.0)
    np.testing.assert_allclose(mot[:, 1:], 1.0)
    np.testing.assert_allclose(acc, 0.0, atol=1e-6)


def test_bone_angles_handles_negative_and_unit_vectors():
    bones = np.array([[[[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]]], dtype=np.float32)
    ang = fe.bone_angles(bones)
    np.testing.assert_allclose(ang[0, 0, 0], [0.0, np.pi / 2], atol=1e-5)
    np.testing.assert_allclose(ang[0, 0, 1], [np.pi, np.pi / 2], atol=1e-5)
    np.testing.assert_allclose(ang[0, 0, 2], [np.pi / 2, 0.0], atol=1e-5)
    np.testing.assert_allclose(ang[0, 0, 3], [np.pi / 2, np.pi / 2], atol=1e-5)


def test_calculate_angles_straight_180_does_not_flip_to_zero():
    pts = np.array([[[-1.0, 0.0], [0.0, 0.0], [1.0, 0.0]]], dtype=np.float32)
    ang = fe._calculate_angles(pts, [(0, 1, 2)])
    np.testing.assert_allclose(ang, np.pi, atol=1e-5)


def test_relative_and_screen_and_spine_normalization():
    pts = np.array([[[[1000.0, 200.0], [1100.0, 400.0]]]], dtype=np.float32)
    rel = norm.relative_normalization(pts)
    np.testing.assert_allclose(rel[..., 0], [[[-0.5, 0.5]]], atol=1e-5)
    np.testing.assert_allclose(rel[..., 1], [[[-0.5, 0.5]]], atol=1e-5)

    pts3d = np.array([[[[960.0, 540.0, 3.5]]]], dtype=np.float32)
    scr = norm.screen_normalization(pts3d, (1920, 1080))
    np.testing.assert_allclose(scr[0, 0, 0], [0.0, 0.0, 3.5], atol=1e-5)

    # 5D batch broadcast for SpineNormalization
    sn = norm.create_norm_func("spine_align")
    sn.load_from_state_dict({"scale": 100.0, "skeleton_type": "coco17", "align": True, "use_mean": False})
    batch5d = np.random.randn(4, 2, 16, 17, 2).astype(np.float32) * 100.0
    out5d = sn(batch5d)
    assert out5d.shape == batch5d.shape
    assert out5d.dtype == np.float32


# ---------------------------------------------------------------------------
# 3. Filters, tracking, keypoint fill, NMS
# ---------------------------------------------------------------------------
def _make_body(x_offset: float, size: float = 10.0, conf: float = 0.9, tid: int | None = None) -> Body:
    xy = np.zeros((17, 2), dtype=np.float32)
    xy[:, 0] = np.linspace(x_offset, x_offset + size, 17)
    xy[:, 1] = np.linspace(0.0, size * 2.0, 17)
    return Body(
        poseXY=xy,
        poseConf=np.full((17, 1), conf, dtype=np.float32),
        box=np.array([x_offset, 0.0, x_offset + size, size * 2.0], dtype=np.float32),
        boxConf=np.array([conf], dtype=np.float32),
        tid=tid,
    )


def test_filters_handle_empty_frames():
    frames = [FrameData(0, 0, []), FrameData(1, 1, [_make_body(0.0, conf=0.8)])]
    sk = SkeletonData("test", "coco17", None, "", 2, frames, 2)
    sf.remove_by_max_pose_confidence(sk, 0.5)
    assert len(sk.frames[1].bodies) == 1
    assert sf.remove_bodies_by_box_confidence(sk, 0.5, max_total=1.0, max_frames=0.5) is True


def test_select_by_size_and_confidence_keep_best():
    small_low = _make_body(0.0, size=5.0, conf=0.2)
    big_high = _make_body(100.0, size=50.0, conf=0.95)
    f1 = FrameData(0, 2, [small_low, big_high])
    tracking.select_by_size_frame(f1, max_bodies=1)
    assert len(f1.bodies) == 1 and f1.bodies[0] is big_high

    f2 = FrameData(0, 2, [small_low, big_high])
    tracking.select_by_confidence_frame(f2, max_bodies=1)
    assert len(f2.bodies) == 1 and f2.bodies[0] is big_high


def test_knn_and_interpolation_fill_edge_cases():
    frames = []
    for t in range(10):
        b = _make_body(float(t), conf=0.9, tid=0)
        b.poseConf[0, 0] = 0.0  # all-zero confidence joint!
        frames.append(FrameData(t, 1, [b]))
    sk = SkeletonData("test", "coco17", None, "", 10, frames, 10)
    kf.keypoint_fill(sk, "interpolation", threshold=0.3)
    kf.keypoint_fill(sk, "knn", threshold=0.3)
    mat = sk.to_matrix()
    assert mat is not None
    assert np.isfinite(mat).all()
    assert np.min(mat) > -1000.0  # no -10e4 sentinel leak!


def test_packed_skeleton_and_cpp_kernels_equivalence():
    files = sorted(glob.glob("sample_files/*.pkl"))
    assert files, "sample_files/*.pkl must exist"
    f = files[1]

    sk = SkeletonData.load(f)
    sf.remove_bodies_by_box_confidence(sk, 0.25)
    nms.nms(sk)

    packed = PackedSkeleton.load_pkl(f)
    with tempfile.TemporaryDirectory() as tmp:
        npz_path = os.path.join(tmp, "sample.npz")
        packed.save_npz(npz_path)
        reloaded = PackedSkeleton.load_npz(npz_path)
    assert reloaded.num_frames == packed.num_frames
    assert reloaded.num_bodies == packed.num_bodies

    reloaded = fast_ops.filter_box_confidence_packed(reloaded, 0.25)
    reloaded = fast_ops.nms_packed(reloaded)
    sk_fast = reloaded.to_skeleton_data()
    for f_py, f_c in zip(sk.frames, sk_fast.frames):
        assert len(f_py.bodies) == len(f_c.bodies)
        for b_py, b_c in zip(f_py.bodies, f_c.bodies):
            np.testing.assert_allclose(b_py.poseXY, b_c.poseXY, rtol=1e-4, atol=1e-3)


# ---------------------------------------------------------------------------
# 4. Datasets, fused C++ & BatchFeatureExtractor
# ---------------------------------------------------------------------------
def test_random_scale_scalar_and_tuple_float32():
    arr = np.ones((2, 16, 17, 2), dtype=np.float32)
    out1 = RandomScale(0.2)(arr)
    out2 = RandomScale((0.1, 0.3))(arr)
    assert out1.dtype == np.float32 and out2.dtype == np.float32
    assert out1.shape == arr.shape and out2.shape == arr.shape


def test_transform_dependencies_and_stgcn_4d_single_person():
    assert ToBoneAccel.requires == [ToBones]
    order = solve_feature_transform_requirements(["bone_accel"])
    assert order == ["joints", "bones", "bone_accel"]
    with pytest.raises(ValueError):
        solve_feature_transform_requirements(["nonexistent_feature"])

    single = np.ones((1, 16, 17, 2), dtype=np.float32)
    padded = transform_to_stgcn_input({"joints": single}, ["joints"])
    assert padded.shape == (2, 16, 17, 2)
    np.testing.assert_array_equal(padded[0], single[0])
    np.testing.assert_array_equal(padded[1], 0.0)


def test_fused_cpp_and_batch_feature_extractor_match_reference():
    branch_spec = [
        ["joints", "joints_relative"],
        ["joint_motion", "joint_accel"],
        ["bones", "bone_motion"],
        ["bones", "bone_accel"],
    ]
    assert calculate_channels(branch_spec, 2) == 4
    clip = np.random.randn(2, 32, 17, 2).astype(np.float32)
    feats = {"joints": clip}
    for name in solve_feature_transform_requirements(branch_spec):
        TransformsDict[name]("coco17")(feats)
    ref = transform_to_tpgcn_input(feats, branch_spec, symmetry=True, copy_pad=True)
    cpp = fast_ops.fused_tpgcn_4branch(clip, "coco17", symmetry=True, copy_pad=True)
    assert cpp is not None
    np.testing.assert_allclose(cpp, ref, rtol=1e-5, atol=1e-5)

    bfe = BatchFeatureExtractor("coco17", branch_spec, symmetry=True, copy_pad=True).eval()
    with torch.inference_mode():
        b_out = bfe(torch.from_numpy(clip).unsqueeze(0))
    np.testing.assert_allclose(b_out[0].numpy(), ref, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 5. Configs & CLI
# ---------------------------------------------------------------------------
def test_all_yaml_configs_validate_and_cli_parses():
    for path in sorted(glob.glob("configs/general/**/*.yaml", recursive=True)):
        cfg = GeneralConfig.from_yaml_file(path)
        assert cfg.window_length % cfg.samples_per_window == 0

    # PoseEstimationConfig fields are properly serialized
    cfg = GeneralConfig()
    dumped = cfg.to_yaml()
    reloaded = GeneralConfig.from_yaml(dumped)
    assert reloaded.pose_config.dataset_name == "ntu"
    assert reloaded.pose_config.estimation_cfg.endswith(".yaml")

    # CLI aliases work
    parser = build_parser()
    args_eval = parser.parse_args(["evaluate", "cfg.yaml"])
    assert args_eval.func.__name__ == "_run_eval"
    args_est = parser.parse_args(["estimate", "cfg.yaml", "vid.mp4"])
    assert args_est.func.__name__ == "_run_estimate"
