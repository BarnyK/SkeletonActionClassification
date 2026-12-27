from __future__ import annotations

import bisect
import warnings
from typing import List, Optional

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import IterativeImputer, KNNImputer

from shared.structs import Body, SkeletonData

_VALID_FILL_TYPES = ("interpolation", "mice", "knn", "none", "zero")


def interp_coords(coords: np.ndarray, dim: int, to_fill: np.ndarray) -> None:
    xp = np.nonzero(~to_fill)[0]
    if xp.size == 0:
        return
    fp = coords[xp, dim]
    x = np.nonzero(to_fill)[0]
    coords[x, dim] = np.interp(x, xp, fp)


def keypoint_interpolation_fill(bodies: List[Body], keypoint_index: int, threshold: float = 0.4) -> None:
    if not bodies:
        return
    ki = keypoint_index
    coords = np.stack([body.poseXY[ki, :] for body in bodies], axis=0)
    confs = np.stack([body.poseConf[ki, 0] for body in bodies], axis=0)
    to_fill = confs < threshold

    if to_fill.all():
        to_fill = confs == 0
    if to_fill.all() or not to_fill.any():
        return

    for dim in range(coords.shape[1]):
        interp_coords(coords, dim, to_fill)
    for b, body in enumerate(bodies):
        body.poseXY[ki, :] = coords[b, :]


def interpolation_fill(data: SkeletonData, tid: int, threshold: float = 0.3) -> None:
    bodies = data.get_all_bodies_for_tid(tid)
    if not bodies:
        return

    full_matrix = np.stack([body.poseXY for body in bodies], axis=0)  # (T, V, C)
    confs = np.stack([body.poseConf.reshape(-1) for body in bodies], axis=0)  # (T, V)
    t_len, v_count, c_dim = full_matrix.shape

    for ki in range(v_count):
        to_fill = confs[:, ki] < threshold
        if to_fill.all():
            to_fill = confs[:, ki] == 0
        if to_fill.all() or not to_fill.any():
            continue
        xp = np.nonzero(~to_fill)[0]
        x = np.nonzero(to_fill)[0]
        for dim in range(c_dim):
            full_matrix[x, ki, dim] = np.interp(x, xp, full_matrix[xp, ki, dim])

    for i, body in enumerate(bodies):
        body.poseXY = full_matrix[i]


def mice_fill(data: SkeletonData, tid: int, threshold: float = 0.3, max_iter: int = 15) -> None:
    bodies = data.get_all_bodies_for_tid(tid)
    if not bodies:
        return

    full_matrix = np.stack([body.poseXY for body in bodies], axis=0).astype(np.float32, copy=True)
    missing = np.stack([body.poseConf.reshape(-1) for body in bodies], axis=0) < threshold
    valid_cols = ~missing.all(axis=0)
    if not valid_cols.any():
        return

    og = full_matrix.copy()
    full_matrix[missing] = np.nan

    imputer = IterativeImputer(
        missing_values=np.nan,
        max_iter=max_iter,
        random_state=0,
        n_nearest_features=5,
        tol=1e-1,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for dim in range(full_matrix.shape[2]):
            full_matrix[:, valid_cols, dim] = imputer.fit_transform(full_matrix[:, valid_cols, dim])

    invalid_mask = ~np.isfinite(full_matrix)
    full_matrix[invalid_mask] = og[invalid_mask]
    for i, body in enumerate(bodies):
        body.poseXY = full_matrix[i]


def knn_fill(data: SkeletonData, tid: int, threshold: float = 0.3, neighbours: int = 8) -> None:
    bodies = data.get_all_bodies_for_tid(tid)
    if not bodies:
        return

    full_matrix = np.stack([body.poseXY for body in bodies], axis=0).astype(np.float32, copy=True)
    missing = np.stack([body.poseConf.reshape(-1) for body in bodies], axis=0) < threshold
    valid_cols = ~missing.all(axis=0)
    if not valid_cols.any():
        return

    og = full_matrix.copy()
    full_matrix[missing] = np.nan

    imputer = KNNImputer(missing_values=np.nan, n_neighbors=neighbours)
    for dim in range(full_matrix.shape[2]):
        full_matrix[:, valid_cols, dim] = imputer.fit_transform(full_matrix[:, valid_cols, dim])

    invalid_mask = ~np.isfinite(full_matrix)
    full_matrix[invalid_mask] = og[invalid_mask]
    for i, body in enumerate(bodies):
        body.poseXY = full_matrix[i]


def fill_missing_frames(skeleton_data: SkeletonData, tid: int) -> int:
    ref_body: Optional[Body] = next(
        (frame.bodies[0] for frame in skeleton_data.frames if frame.bodies),
        None,
    )
    if ref_body is None:
        raise ValueError("No body in skeleton frames")

    added_count = 0
    fill_entries: list[tuple[int, Body]] = []
    good_indices: list[int] = []
    good_bodies: list[Body] = []

    for fi, frame in enumerate(skeleton_data.frames):
        found = next((b for b in frame.bodies if b.tid == tid), None)
        if found is None:
            new_body = Body(
                poseXY=np.zeros_like(ref_body.poseXY),
                poseConf=np.zeros_like(ref_body.poseConf),
                box=None,
                boxConf=None,
                poseXYZ=np.zeros_like(ref_body.poseXYZ) if ref_body.poseXYZ is not None else None,
                tid=tid,
            )
            frame.bodies.append(new_body)
            added_count += 1
            fill_entries.append((fi, new_body))
        else:
            good_indices.append(fi)
            good_bodies.append(found)

    if not good_indices:
        return added_count

    n_good = len(good_indices)
    for fi, dst in fill_entries:
        pos = bisect.bisect_left(good_indices, fi)
        left_pos = max(0, pos - 1)
        right_pos = min(pos, n_good - 1)
        left_idx = good_indices[left_pos]
        right_idx = good_indices[right_pos]
        src = good_bodies[right_pos] if (fi - left_idx) > (right_idx - fi) else good_bodies[left_pos]

        dst.poseXY = src.poseXY.copy()
        dst.poseConf = src.poseConf.copy()
        if src.poseXYZ is not None:
            dst.poseXYZ = src.poseXYZ.copy()

    return added_count


def zero_fill(data: SkeletonData, tid: int, threshold: float = 0.3) -> None:
    bodies = data.get_all_bodies_for_tid(tid)
    if not bodies:
        return
    full_matrix = np.stack([body.poseXY for body in bodies], axis=0)
    missing = np.stack([body.poseConf.reshape(-1) for body in bodies], axis=0) < threshold
    full_matrix[missing] = 0
    for i, body in enumerate(bodies):
        body.poseXY = full_matrix[i]


def keypoint_fill(
    skeleton_data: SkeletonData,
    fill_type: str = "interpolation",
    threshold: float = 0.3,
    max_iters: int = 15,
    neighbours: int = 8,
) -> None:
    if fill_type not in _VALID_FILL_TYPES:
        raise ValueError(f"Unsupported fill_type: {fill_type!r}. Expected one of {_VALID_FILL_TYPES}")

    for tid in sorted(skeleton_data.get_all_tids()):
        fill_missing_frames(skeleton_data, tid)
        if fill_type == "interpolation":
            interpolation_fill(skeleton_data, tid, threshold)
        elif fill_type == "mice":
            mice_fill(skeleton_data, tid, threshold, max_iters)
        elif fill_type == "knn":
            knn_fill(skeleton_data, tid, threshold, neighbours)
        elif fill_type == "zero":
            zero_fill(skeleton_data, tid, threshold)

