from __future__ import annotations

from typing import Sequence, Union

import numpy as np


class RandomScale:
    def __init__(self, scale: Union[int, float, Sequence[float]] = 0.2):
        if not isinstance(scale, (int, float, tuple, list)):
            raise TypeError(f"scale must be int, float, or sequence of floats, got {type(scale).__name__}")
        self.scale = scale

    def __call__(self, skeleton: np.ndarray) -> np.ndarray:
        channels = skeleton.shape[-1]
        if isinstance(self.scale, (int, float)):
            scale_vec = np.full(channels, float(self.scale), dtype=np.float32)
        else:
            if len(self.scale) != channels:
                raise ValueError(f"scale length ({len(self.scale)}) must match channels ({channels})")
            scale_vec = np.asarray(self.scale, dtype=np.float32)

        dtype = skeleton.dtype if np.issubdtype(skeleton.dtype, np.floating) else np.float32
        factors = (1.0 + np.random.uniform(-1.0, 1.0, size=channels).astype(np.float32) * scale_vec).astype(dtype)
        return skeleton * factors

