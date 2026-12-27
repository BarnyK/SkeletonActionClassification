from __future__ import annotations

import numpy as np
import pytest

from datasets.sampler import Sampler, equally_spaced_positions


def test_train_sampler_shapes_and_padding():
    rng = np.random.default_rng(0)
    short_seq = rng.random((2, 10, 17, 2), dtype=np.float32)
    sampler = Sampler(window_length=64, samples_per_window=32, test_mode=False)
    out = sampler(short_seq)
    assert out.shape == (2, 32, 17, 2)
    assert out.dtype == np.float32


def test_test_sampler_determinism_and_no_global_rng_mutation():
    rng = np.random.default_rng(42)
    seq = rng.random((2, 100, 17, 2), dtype=np.float32)
    sampler = Sampler(window_length=64, samples_per_window=32, test_mode=True, clips=5)

    np.random.seed(12345)
    expected_next = np.random.rand()

    np.random.seed(12345)
    clips1 = sampler(seq)
    actual_next = np.random.rand()

    assert actual_next == expected_next, "test_sample must not mutate global NumPy RNG state"
    assert len(clips1) == 5
    for clip in clips1:
        assert clip.shape == (2, 32, 17, 2)

    clips2 = sampler(seq)
    for c1, c2 in zip(clips1, clips2):
        np.testing.assert_array_equal(c1, c2)


def test_sampler_validation():
    with pytest.raises(ValueError):
        Sampler(window_length=65, samples_per_window=32)
    with pytest.raises(ValueError):
        Sampler(window_length=0, samples_per_window=32)
    with pytest.raises(ValueError):
        equally_spaced_positions(10, 0)
