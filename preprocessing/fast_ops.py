"""High-performance packed-array preprocessing and fused feature extraction with C++17 kernels."""
from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np

from preprocessing import nms as py_nms
from shared.packed import PackedSkeleton
from shared.skeletons import bones_map, coco, ntu, ntu_coco

_KERNEL_DIR = Path(__file__).resolve().parent
_CPP_SRC = _KERNEL_DIR / "_fast_kernels.cpp"
_SO_PATH = _KERNEL_DIR / "_fast_kernels.so"
_LIB: Optional[ctypes.CDLL] = None
_TRIED_LOAD = False

_CENTER_JOINT_PAIR_MAP = {
    "coco17": (5, 6),
    "ntu": (ntu.center, ntu.center),
    "ntu_coco": (ntu_coco.center, ntu_coco.center),
}


def _load_kernels() -> Optional[ctypes.CDLL]:
    global _LIB, _TRIED_LOAD
    if _TRIED_LOAD:
        return _LIB
    _TRIED_LOAD = True

    if not _SO_PATH.exists() and _CPP_SRC.exists():
        try:
            subprocess.run(
                [
                    "g++",
                    "-O3",
                    "-march=native",
                    "-std=c++17",
                    "-shared",
                    "-fPIC",
                    str(_CPP_SRC),
                    "-o",
                    str(_SO_PATH),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except (OSError, subprocess.CalledProcessError):
            return None

    if not _SO_PATH.exists():
        return None

    lib = ctypes.CDLL(str(_SO_PATH))
    f32_p = ctypes.POINTER(ctypes.c_float)
    i32_p = ctypes.POINTER(ctypes.c_int32)

    lib.nms_packed_c.argtypes = [
        ctypes.c_int32, i32_p, ctypes.c_int32,
        f32_p, f32_p, f32_p, f32_p, i32_p,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_int32, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        i32_p, f32_p, f32_p, f32_p, f32_p, i32_p,
    ]
    lib.nms_packed_c.restype = ctypes.c_int32

    lib.pose_track_packed_c.argtypes = [
        ctypes.c_int32, i32_p, ctypes.c_int32, ctypes.c_int32,
        f32_p, ctypes.c_int32, ctypes.c_float, ctypes.c_float, i32_p,
    ]
    lib.pose_track_packed_c.restype = ctypes.c_int32

    lib.interp_fill_matrix_c.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        f32_p, f32_p, ctypes.c_float,
    ]
    lib.interp_fill_matrix_c.restype = None

    lib.fused_tpgcn_4branch_c.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        f32_p, ctypes.c_int32, ctypes.c_int32, i32_p, i32_p,
        ctypes.c_int32, ctypes.c_int32, f32_p,
    ]
    lib.fused_tpgcn_4branch_c.restype = None

    _LIB = lib
    return _LIB


def _f32_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _i32_ptr(arr: np.ndarray):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def filter_box_confidence_packed(
    packed: PackedSkeleton,
    threshold: float = 0.5,
    max_total: float = 1.0,
    max_frames: float = 1.0,
) -> PackedSkeleton:
    if packed.num_bodies == 0 or packed.box_conf is None:
        return packed
    keep = packed.box_conf >= threshold
    removed_total = int(packed.num_bodies - keep.sum())
    if removed_total == 0:
        return packed
    if removed_total > max_total * packed.num_bodies:
        return packed

    # Count non-empty frames and frames that become completely empty
    frame_counts = np.diff(packed.frame_offsets)
    non_empty = frame_counts > 0
    frames_with_bodies = int(non_empty.sum())
    prefix = np.concatenate(([0], np.cumsum(keep, dtype=np.int32)))
    kept_per_frame = prefix[packed.frame_offsets[1:]] - prefix[packed.frame_offsets[:-1]]
    emptied_frames = int((non_empty & (kept_per_frame == 0)).sum())
    if emptied_frames > max_frames * frames_with_bodies:
        return packed

    return packed.filter_mask(keep)


def filter_pose_confidence_packed(packed: PackedSkeleton, threshold: float = 0.3) -> PackedSkeleton:
    if packed.num_bodies == 0:
        return packed
    min_conf = packed.num_joints * threshold
    keep = packed.pose_conf.sum(axis=1) >= min_conf
    return packed.filter_mask(keep)


def nms_packed(packed: PackedSkeleton, area_thres: float = 0.0) -> PackedSkeleton:
    if packed.num_bodies == 0 or packed.boxes is None or packed.box_conf is None:
        return packed

    lib = _load_kernels()
    if lib is not None and packed.num_coords == 2:
        n = packed.num_bodies
        t = packed.num_frames
        v = packed.num_joints

        offsets = np.ascontiguousarray(packed.frame_offsets, dtype=np.int32)
        pose_xy = np.ascontiguousarray(packed.pose_xy, dtype=np.float32)
        pose_conf = np.ascontiguousarray(packed.pose_conf, dtype=np.float32)
        boxes = np.ascontiguousarray(packed.boxes, dtype=np.float32)
        box_conf = np.ascontiguousarray(packed.box_conf, dtype=np.float32)
        tids = np.ascontiguousarray(packed.tids, dtype=np.int32)

        out_offsets = np.empty(t + 1, dtype=np.int32)
        out_xy = np.empty_like(pose_xy)
        out_conf = np.empty_like(pose_conf)
        out_boxes = np.empty_like(boxes)
        out_bconf = np.empty_like(box_conf)
        out_tids = np.empty_like(tids)

        out_n = lib.nms_packed_c(
            t, _i32_ptr(offsets), v,
            _f32_ptr(pose_xy), _f32_ptr(pose_conf), _f32_ptr(boxes), _f32_ptr(box_conf), _i32_ptr(tids),
            py_nms.mu, py_nms.delta1, py_nms.delta2, py_nms.gamma,
            py_nms.matchThreds, py_nms.scoreThreds, py_nms.alpha, area_thres,
            _i32_ptr(out_offsets), _f32_ptr(out_xy), _f32_ptr(out_conf),
            _f32_ptr(out_boxes), _f32_ptr(out_bconf), _i32_ptr(out_tids),
        )
        return PackedSkeleton(
            frame_offsets=out_offsets,
            frame_seq_ids=packed.frame_seq_ids,
            pose_xy=out_xy[:out_n],
            pose_conf=out_conf[:out_n],
            boxes=out_boxes[:out_n],
            box_conf=out_bconf[:out_n],
            tids=out_tids[:out_n],
            source=packed.source,
            skeleton_type=packed.skeleton_type,
            dataset_info=packed.dataset_info,
            video_file=packed.video_file,
            original_image_shape=packed.original_image_shape,
            frame_interval=packed.frame_interval,
        )

    # Pure-Python fallback
    sk = packed.to_skeleton_data()
    py_nms.nms(sk)
    return PackedSkeleton.from_skeleton_data(sk)


def pose_track_packed(
    packed: PackedSkeleton,
    threshold: int = 60,
    width_ratio: float = 100.0,
    height_ratio: float = 50.0,
) -> PackedSkeleton:
    if packed.num_bodies == 0:
        return packed

    lib = _load_kernels()
    if lib is not None:
        offsets = np.ascontiguousarray(packed.frame_offsets, dtype=np.int32)
        pose_xy = np.ascontiguousarray(packed.pose_xy, dtype=np.float32)
        out_tids = np.full(packed.num_bodies, -1, dtype=np.int32)
        lib.pose_track_packed_c(
            packed.num_frames,
            _i32_ptr(offsets),
            packed.num_joints,
            packed.num_coords,
            _f32_ptr(pose_xy),
            int(threshold),
            float(width_ratio),
            float(height_ratio),
            _i32_ptr(out_tids),
        )
        packed.tids = out_tids
        return packed

    from preprocessing.tracking import pose_track
    sk = packed.to_skeleton_data()
    pose_track(sk.frames, threshold=threshold, width_ratio=width_ratio, height_ratio=height_ratio)
    return PackedSkeleton.from_skeleton_data(sk)


def select_tracks_by_motion_packed(packed: PackedSkeleton, max_bodies: int = 2) -> PackedSkeleton:
    if packed.num_bodies == 0:
        return packed

    tids = packed.tids
    unique_tids = np.unique(tids[tids >= 0])
    if unique_tids.size == 0:
        return packed

    # Vectorized valid-body aspect ratio check across all N bodies at once
    xs = packed.pose_xy[:, :, 0]
    ys = packed.pose_xy[:, :, 1]
    dx = xs.max(axis=1) - xs.min(axis=1)
    dy = ys.max(axis=1) - ys.min(axis=1)
    valid_body = (dy > 0) & (dx <= 0.8 * dy)

    motions: dict[int, float] = {}
    backup_motions: dict[int, float] = {}
    for tid in unique_tids.tolist():
        mask = tids == tid
        pts_all = packed.pose_xy[mask].reshape(-1, packed.num_coords)
        var_all = float(np.var(pts_all, axis=0).sum())
        good_mask = mask & valid_body
        n_good = int(good_mask.sum())
        if n_good > 0:
            pts_good = packed.pose_xy[good_mask].reshape(-1, packed.num_coords)
            var_good = float(np.var(pts_good, axis=0).sum())
            score = min(var_all, var_good)
        else:
            score = var_all
        backup_motions[tid] = score
        if n_good > 5 and n_good / int(mask.sum()) >= 0.3:
            motions[tid] = score

    if not motions:
        motions = backup_motions

    selected = sorted(motions.keys(), key=lambda t: -motions[t])[:max_bodies]
    keep = np.isin(tids, selected)
    filtered = packed.filter_mask(keep)

    remap = {old_tid: new_idx for new_idx, old_tid in enumerate(selected)}
    new_tids = np.empty_like(filtered.tids)
    for old_tid, new_idx in remap.items():
        new_tids[filtered.tids == old_tid] = new_idx
    filtered.tids = new_tids
    return filtered


def packed_to_dense_and_fill(
    packed: PackedSkeleton,
    fill_type: str = "interpolation",
    threshold: float = 0.3,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Convert PackedSkeleton directly into dense (M, T, V, C) & (M, T, V, 1), filling missing frames & keypoints."""
    if packed.num_bodies == 0:
        return None, None

    tids = packed.tids
    valid_tids = np.unique(tids[tids >= 0])
    if valid_tids.size == 0:
        return None, None

    m = int(valid_tids.size)
    t = packed.num_frames
    v = packed.num_joints
    c = packed.num_coords

    tid_to_slot = {int(tid): slot for slot, tid in enumerate(valid_tids)}
    mat = np.zeros((m, t, v, c), dtype=np.float32)
    conf = np.zeros((m, t, v), dtype=np.float32)
    present = np.zeros((m, t), dtype=bool)

    offsets = packed.frame_offsets
    for fi in range(t):
        s, e = int(offsets[fi]), int(offsets[fi + 1])
        for bi in range(s, e):
            slot = tid_to_slot.get(int(tids[bi]))
            if slot is not None and not present[slot, fi]:
                mat[slot, fi] = packed.pose_xy[bi]
                conf[slot, fi] = packed.pose_conf[bi]
                present[slot, fi] = True

    # Nearest-neighbor fill for missing frames per track
    for slot in range(m):
        good_frames = np.nonzero(present[slot])[0]
        if good_frames.size == 0 or good_frames.size == t:
            continue
        missing_frames = np.nonzero(~present[slot])[0]
        pos = np.searchsorted(good_frames, missing_frames)
        left_idx = good_frames[np.clip(pos - 1, 0, good_frames.size - 1)]
        right_idx = good_frames[np.clip(pos, 0, good_frames.size - 1)]
        nearest = np.where((missing_frames - left_idx) > (right_idx - missing_frames), right_idx, left_idx)
        mat[slot, missing_frames] = mat[slot, nearest]
        conf[slot, missing_frames] = conf[slot, nearest]

    if fill_type == "interpolation":
        lib = _load_kernels()
        if lib is not None:
            lib.interp_fill_matrix_c(m, t, v, c, _f32_ptr(mat), _f32_ptr(conf), float(threshold))
        else:
            for slot in range(m):
                for ki in range(v):
                    to_fill = conf[slot, :, ki] < threshold
                    if to_fill.all():
                        to_fill = conf[slot, :, ki] == 0
                    if to_fill.all() or not to_fill.any():
                        continue
                    xp = np.nonzero(~to_fill)[0]
                    x = np.nonzero(to_fill)[0]
                    for dim in range(c):
                        mat[slot, x, ki, dim] = np.interp(x, xp, mat[slot, xp, ki, dim])
    elif fill_type == "zero":
        mat[conf < threshold] = 0.0
    elif fill_type != "none":
        # Delegate mice/knn to existing sklearn implementations via SkeletonData
        from preprocessing.keypoint_fill import keypoint_fill
        sk = packed.to_skeleton_data()
        keypoint_fill(sk, fill_type=fill_type, threshold=threshold)
        return sk.to_matrix(), sk.to_matrix_confidences()

    return mat, conf[..., np.newaxis]


def preprocess_packed_ap(
    packed: PackedSkeleton,
    box_conf_threshold: float = 0.25,
    box_conf_max_total: float = 1.0,
    box_conf_max_frames: float = 1.0,
    max_pose_conf_threshold: float = 0.25,
    use_box_conf: bool = True,
    use_max_pose_conf: bool = True,
    use_nms: bool = True,
    use_tracking: bool = True,
    use_motion_selection: bool = True,
    max_body_count: int = 2,
    pose_tracking_threshold: int = 60,
    pose_tracking_width_ratio: float = 100.0,
    pose_tracking_height_ratio: float = 50.0,
    keypoint_fill_type: str = "interpolation",
    keypoint_fill_threshold: float = 0.3,
    transform_to_combined: bool = False,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Run the full AlphaPose preprocessing pipeline on PackedSkeleton with zero Python object churn."""
    if transform_to_combined and packed.num_bodies > 0:
        func = ntu_coco.transform_map[packed.skeleton_type]
        packed.pose_xy = np.ascontiguousarray(func(packed.pose_xy), dtype=np.float32)
        packed.pose_conf = np.ascontiguousarray(func(packed.pose_conf[..., np.newaxis])[..., 0], dtype=np.float32)
        packed.skeleton_type = "ntu_coco"

    if use_box_conf:
        packed = filter_box_confidence_packed(packed, box_conf_threshold, box_conf_max_total, box_conf_max_frames)
    if use_nms:
        packed = nms_packed(packed)
    if use_max_pose_conf:
        packed = filter_pose_confidence_packed(packed, max_pose_conf_threshold)

    if use_tracking:
        packed = pose_track_packed(
            packed,
            threshold=pose_tracking_threshold,
            width_ratio=pose_tracking_width_ratio,
            height_ratio=pose_tracking_height_ratio,
        )
        if use_motion_selection:
            packed = select_tracks_by_motion_packed(packed, max_body_count)
    else:
        # Assign sequential tids per frame
        new_tids = np.empty(packed.num_bodies, dtype=np.int32)
        for fi in range(packed.num_frames):
            s, e = int(packed.frame_offsets[fi]), int(packed.frame_offsets[fi + 1])
            new_tids[s:e] = np.arange(e - s, dtype=np.int32)
        packed.tids = new_tids

    return packed_to_dense_and_fill(packed, fill_type=keypoint_fill_type, threshold=keypoint_fill_threshold)


_BONE_I32_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def fused_tpgcn_4branch(
    joints: np.ndarray,
    skeleton_type: str,
    symmetry: bool = False,
    copy_pad: bool = False,
) -> Optional[np.ndarray]:
    """Fused C++17 feature extraction + branch layout for standard 4-branch 2P-GCN.

    Computes [[joints, joints_relative], [joint_motion, joint_accel], [bones, bone_motion], [bones, bone_accel]]
    in a single contiguous float32 pass.
    """
    lib = _load_kernels()
    center_pair = _CENTER_JOINT_PAIR_MAP.get(skeleton_type)
    if lib is None or joints.ndim != 4 or center_pair is None:
        return None

    cached = _BONE_I32_CACHE.get(skeleton_type)
    if cached is None:
        pairs = np.asarray(bones_map[skeleton_type], dtype=np.int32)
        cached = (np.ascontiguousarray(pairs[:, 0]), np.ascontiguousarray(pairs[:, 1]))
        _BONE_I32_CACHE[skeleton_type] = cached
    b1, b2 = cached

    j = np.ascontiguousarray(joints, dtype=np.float32)
    m, t, v, c = j.shape
    m_out = 2 if symmetry else 1
    out = np.empty((4, 2 * c, t, 2 * v, m_out), dtype=np.float32)
    lib.fused_tpgcn_4branch_c(
        m, t, v, c,
        _f32_ptr(j),
        int(center_pair[0]),
        int(center_pair[1]),
        _i32_ptr(b1),
        _i32_ptr(b2),
        1 if symmetry else 0,
        1 if copy_pad else 0,
        _f32_ptr(out),
    )
    return out
