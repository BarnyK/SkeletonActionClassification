from __future__ import annotations

import numpy as np


def _edge_pad_temporal(data: np.ndarray, min_size: int) -> np.ndarray:
    """Pad sequence symmetrically along temporal axis -3 using edge frame replication."""
    t = data.shape[-3]
    if t >= min_size:
        return data
    left = (min_size - t) // 2
    right = min_size - t - left
    pad_width = [(0, 0)] * data.ndim
    pad_width[-3] = (left, right)
    return np.pad(data, pad_width, mode="edge")


class Sampler:
    def __init__(
        self,
        window_length: int,
        samples_per_window: int,
        test_mode: bool = False,
        clips: int = 1,
        seed: int = 255,
    ):
        if window_length <= 0 or samples_per_window <= 0:
            raise ValueError(
                f"window_length and samples_per_window must be positive, got {window_length}, {samples_per_window}"
            )
        if window_length % samples_per_window != 0:
            raise ValueError(
                f"window_length ({window_length}) must be divisible by samples_per_window ({samples_per_window})"
            )
        if clips <= 0:
            raise ValueError(f"clips must be positive, got {clips}")

        self.window_length = window_length
        self.samples_per_window = samples_per_window
        self.clips = clips
        self.seed = seed
        self.test = test_mode
        self.jump = window_length // samples_per_window
        self.min_size_train = int(window_length * 1.5)
        self.min_size_test = max(clips + window_length - 1, self.min_size_train)

    def __call__(self, data: np.ndarray):
        if self.test:
            return self.test_sample(data)
        return self.sample(data)

    def test_sample(self, data: np.ndarray) -> list[np.ndarray]:
        """Extract deterministic equally spaced clips without mutating global RNG state."""
        data = _edge_pad_temporal(data, self.min_size_test)
        t = data.shape[-3]
        avail_position_count = t - self.window_length + self.jump
        positions = equally_spaced_positions(avail_position_count, self.clips)

        return [
            data[..., start_index : start_index + self.window_length : self.jump, :, :]
            for start_index in positions
        ]

    def sample(self, data: np.ndarray) -> np.ndarray:
        """Extract a single random temporal clip."""
        data = _edge_pad_temporal(data, self.min_size_train)
        t = data.shape[-3]
        start_index = int(np.random.randint(0, t - self.window_length + self.jump))
        return data[..., start_index : start_index + self.window_length : self.jump, :, :]


def equally_spaced_positions(n: int, v: int) -> np.ndarray:
    if n <= 0 or v <= 0:
        raise ValueError(f"n and v must be positive, got n={n}, v={v}")
    if v == 1:
        return np.array([0], dtype=int)
    step_size = (n - 1) / (v - 1)
    return np.round(np.arange(v) * step_size).astype(int)

