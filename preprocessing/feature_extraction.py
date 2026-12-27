from __future__ import annotations

from typing import Iterable

import numpy as np

from shared.skeletons import angles_map, bones_map, center_pos_map

_BONE_INDEX_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}
_ANGLE_INDEX_CACHE: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}


def _get_bone_indices(skeleton_type: str) -> tuple[np.ndarray, np.ndarray]:
    cached = _BONE_INDEX_CACHE.get(skeleton_type)
    if cached is None:
        bone_pairs = bones_map.get(skeleton_type)
        if bone_pairs is None:
            raise ValueError(f"Unknown skeleton_type for bones: {skeleton_type!r}")
        arr = np.asarray(bone_pairs, dtype=np.intp)
        cached = (arr[:, 0], arr[:, 1])
        _BONE_INDEX_CACHE[skeleton_type] = cached
    return cached


def _get_angle_indices(skeleton_type: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cached = _ANGLE_INDEX_CACHE.get(skeleton_type)
    if cached is None:
        entry = angles_map.get(skeleton_type)
        if entry is None:
            raise ValueError(f"Unknown skeleton_type for angles: {skeleton_type!r}")
        angle_defs, to_zero = entry
        arr = np.asarray(angle_defs, dtype=np.intp)
        cached = (arr[:, 0], arr[:, 1], arr[:, 2], np.asarray(to_zero, dtype=np.intp))
        _ANGLE_INDEX_CACHE[skeleton_type] = cached
    return cached


def joints_to_bones(mat: np.ndarray, skeleton_type: str) -> np.ndarray:
    """Calculate bone vectors from joint coordinates (..., T, V, C)."""
    idx1, idx2 = _get_bone_indices(skeleton_type)
    return mat[..., idx1, :] - mat[..., idx2, :]


def to_motion(mat: np.ndarray) -> np.ndarray:
    """First-order temporal difference along axis -3 (T), with frame 0 zeroed."""
    result = np.zeros_like(mat)
    if mat.shape[-3] > 1:
        result[..., 1:, :, :] = mat[..., 1:, :, :] - mat[..., :-1, :, :]
    return result


def to_accel(mat: np.ndarray) -> np.ndarray:
    """Second-order temporal difference along axis -3 (T), with frames 0 and 1 zeroed."""
    result = np.zeros_like(mat)
    if mat.shape[-3] > 2:
        result[..., 2:, :, :] = mat[..., 2:, :, :] - 2 * mat[..., 1:-1, :, :] + mat[..., :-2, :, :]
    return result


def bone_angles(mat: np.ndarray) -> np.ndarray:
    """Calculate direction angles (arccos of unit bone components) in [0, pi]."""
    dtype = mat.dtype if np.issubdtype(mat.dtype, np.floating) else np.float32
    mat_f = mat.astype(dtype, copy=False)
    magnitudes = np.linalg.norm(mat_f, axis=-1, keepdims=True)
    cosines = np.zeros_like(mat_f)
    np.divide(mat_f, magnitudes, out=cosines, where=magnitudes > 1e-8)
    np.clip(cosines, -1.0, 1.0, out=cosines)
    return np.arccos(cosines)


def to_angles(mat: np.ndarray, skeleton_type: str) -> np.ndarray:
    """Calculate normalized joint angles in [0, 0.5] (radians / (2*pi)), shape (..., V, 1)."""
    p1_idx, p2_idx, p3_idx, to_zero = _get_angle_indices(skeleton_type)
    angle_array = _calculate_angles_indexed(mat, p1_idx, p2_idx, p3_idx)
    angle_array[..., to_zero] = 0
    angle_array *= np.asarray(1.0 / (2.0 * np.pi), dtype=angle_array.dtype)
    return angle_array[..., np.newaxis]


def _calculate_angles_indexed(
    points: np.ndarray,
    p1_indices: np.ndarray,
    p2_indices: np.ndarray,
    p3_indices: np.ndarray,
) -> np.ndarray:
    dtype = points.dtype if np.issubdtype(points.dtype, np.floating) else np.float32
    pts = points.astype(dtype, copy=False)
    p2 = pts[..., p2_indices, :]
    vector1 = pts[..., p1_indices, :] - p2
    vector2 = pts[..., p3_indices, :] - p2

    dot_products = np.sum(vector1 * vector2, axis=-1)
    denom = np.linalg.norm(vector1, axis=-1) * np.linalg.norm(vector2, axis=-1)
    cosines = np.zeros_like(dot_products)
    valid = denom > 1e-8
    np.divide(dot_products, denom, out=cosines, where=valid)
    np.clip(cosines, -1.0, 1.0, out=cosines)
    angles_in_radians = np.arccos(cosines)
    angles_in_radians = np.where(valid, angles_in_radians, np.asarray(0.0, dtype=dtype))
    return angles_in_radians


def _calculate_angles(points: np.ndarray, angle_definitions: Iterable[tuple[int, int, int]]) -> np.ndarray:
    arr = np.asarray(list(angle_definitions), dtype=np.intp)
    return _calculate_angles_indexed(points, arr[:, 0], arr[:, 1], arr[:, 2])


def relative_joints(mat: np.ndarray, skeleton_type: str) -> np.ndarray:
    center_func = center_pos_map.get(skeleton_type)
    if center_func is None:
        raise ValueError(f"Unknown skeleton_type for relative_joints: {skeleton_type!r}")
    centers = center_func(mat)
    return mat - centers[..., np.newaxis, :]

