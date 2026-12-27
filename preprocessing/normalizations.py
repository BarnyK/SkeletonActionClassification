from __future__ import annotations

import pickle

import numpy as np

from shared.skeletons import align_func_map, spine_size_func_map


def screen_normalization(mat: np.ndarray, screen_size: tuple[int, int], **kwargs) -> np.ndarray:
    """Normalize XY coordinates to [-1, 1] using screen (width, height), preserving any Z channel."""
    w, h = screen_size
    if w <= 0 or h <= 0:
        raise ValueError(f"screen_size must have positive dimensions, got {screen_size}")
    dtype = mat.dtype if np.issubdtype(mat.dtype, np.floating) else np.float32
    result = mat.astype(dtype, copy=True)
    half_w = dtype(w / 2.0) if isinstance(dtype, type) else np.asarray(w / 2.0, dtype=dtype)
    half_h = dtype(h / 2.0) if isinstance(dtype, type) else np.asarray(h / 2.0, dtype=dtype)
    result[..., 0] = (result[..., 0] - half_w) / half_w
    result[..., 1] = (result[..., 1] - half_h) / half_h
    return result


def relative_normalization(mat: np.ndarray, **kwargs) -> np.ndarray:
    """Center and scale XY coordinates into [-0.5, 0.5] using their min/max bounding box."""
    dtype = mat.dtype if np.issubdtype(mat.dtype, np.floating) else np.float32
    result = mat.astype(dtype, copy=True)
    x_max = np.max(result[..., 0])
    x_min = np.min(result[..., 0])
    y_max = np.max(result[..., 1])
    y_min = np.min(result[..., 1])

    w = x_max - x_min
    h = y_max - y_min

    if w > 1e-8:
        result[..., 0] = (result[..., 0] - (x_min + x_max) * 0.5) / w
    else:
        result[..., 0] = 0.0

    if h > 1e-8:
        result[..., 1] = (result[..., 1] - (y_min + y_max) * 0.5) / h
    else:
        result[..., 1] = 0.0
    return result


def spine_normalization(mat: np.ndarray, skeleton_type: str, **kwargs) -> np.ndarray:
    """Normalize skeletons per frame by the spine length of the first person."""
    spine_func = spine_size_func_map[skeleton_type]
    ref = mat[0, ...] if mat.ndim >= 4 else mat
    spine_sizes = spine_func(ref)
    safe_sizes = np.where(spine_sizes > 1e-8, spine_sizes, 1.0)
    return mat / safe_sizes[..., np.newaxis, np.newaxis]


def mean_spine_normalization(mat: np.ndarray, skeleton_type: str, **kwargs) -> np.ndarray:
    """Normalize skeletons by the mean spine length of the first person across frames."""
    spine_func = spine_size_func_map[skeleton_type]
    ref = mat[0, ...] if mat.ndim >= 4 else mat
    spine_sizes = spine_func(ref)
    valid = spine_sizes[np.isfinite(spine_sizes) & (spine_sizes > 1e-8)]
    spine_size = float(np.mean(valid)) if valid.size > 0 else 1.0
    return mat / spine_size


class ScreenNormalization:
    def __init__(self):
        self.image_shape = (1920, 1080)

    def __call__(self, mat: np.ndarray, **kwargs) -> np.ndarray:
        return screen_normalization(mat, self.image_shape)

    def load_from_train_file(self, train_file: str) -> None:
        with open(train_file, "rb") as f:
            data = pickle.load(f)
        self.image_shape = data.get("im_shape", (1920, 1080))

    def load_from_state_dict(self, state_dict: dict) -> None:
        self.image_shape = state_dict["im_shape"]

    def state_dict(self) -> dict:
        return {"im_shape": self.image_shape}


class SpineNormalization:
    def __init__(self, use_mean: bool = False, align: bool = False):
        self.use_mean = use_mean
        self.align = align
        self.skeleton_type: str | None = None
        self.align_func = None
        self.scale: float | None = None

    def load_from_train_file(self, train_file: str) -> None:
        with open(train_file, "rb") as f:
            data = pickle.load(f)
        points_list = data["poseXY"]
        self.skeleton_type = data.get("skeleton_type", "coco17")
        self.align_func = align_func_map.get(self.skeleton_type)
        spine_func = spine_size_func_map[self.skeleton_type]
        all_spines = []
        for points in points_list:
            spines = spine_func(points)
            all_spines.append(spines[0] if spines.ndim >= 2 else spines)
        if not all_spines:
            raise ValueError("Cannot compute SpineNormalization scale from empty dataset")
        concat_spines = np.concatenate(all_spines)
        valid = concat_spines[np.isfinite(concat_spines) & (concat_spines > 0)]
        if valid.size == 0:
            raise ValueError("No positive finite spine lengths found in training data")
        self.scale = float(np.mean(valid) if self.use_mean else np.max(valid))

    def load_from_state_dict(self, state_dict: dict) -> None:
        self.align = state_dict["align"]
        self.skeleton_type = state_dict["skeleton_type"]
        self.scale = float(state_dict["scale"])
        self.align_func = align_func_map.get(self.skeleton_type)
        self.use_mean = state_dict["use_mean"]

    def __call__(self, mat: np.ndarray) -> np.ndarray:
        if self.scale is None or self.scale <= 0:
            raise ValueError(f"SpineNormalization scale must be positive, got {self.scale}")
        dtype = mat.dtype if np.issubdtype(mat.dtype, np.floating) else np.float32
        result = mat.astype(dtype, copy=False) / np.asarray(self.scale, dtype=dtype)
        if self.align:
            if self.align_func is None:
                raise ValueError(f"Alignment function not initialized for skeleton_type={self.skeleton_type!r}")
            align_value = self.align_func(result[..., 0, 0, :, :])
            # Broadcast (..., C) cleanly across (..., M, T, V, C)
            result = result - align_value[..., np.newaxis, np.newaxis, np.newaxis, :]
        return result

    def state_dict(self) -> dict:
        return {
            "align": self.align,
            "skeleton_type": self.skeleton_type,
            "scale": self.scale,
            "use_mean": self.use_mean,
        }


def no_norm(mat: np.ndarray) -> np.ndarray:
    return mat


def create_norm_func(norm_name: str):
    if norm_name == "screen":
        return ScreenNormalization()
    if norm_name == "relative":
        return relative_normalization
    if norm_name == "spine":
        return SpineNormalization(use_mean=False, align=False)
    if norm_name == "mean_spine":
        return SpineNormalization(use_mean=True, align=False)
    if norm_name == "spine_align":
        return SpineNormalization(use_mean=False, align=True)
    if norm_name == "mean_spine_align":
        return SpineNormalization(use_mean=True, align=True)
    if norm_name == "none":
        return no_norm
    raise ValueError(f"Unknown normalization type: {norm_name!r}")


def setup_norm_func(norm_func, state_dict: dict | None = None, train_file: str | None = None) -> None:
    if isinstance(norm_func, (SpineNormalization, ScreenNormalization)):
        if state_dict is not None:
            norm_func.load_from_state_dict(state_dict)
        elif train_file is not None:
            norm_func.load_from_train_file(train_file)


norm_types = ["screen", "relative", "spine", "mean_spine", "spine_align", "mean_spine_align", "none"]

