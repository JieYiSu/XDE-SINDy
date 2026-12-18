"""Tests for memory-bounded distance utilities used by surrogate baselines."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np


class SamplingMemoryTests(unittest.TestCase):
    def test_blockwise_minimum_distance_matches_full_matrix(self) -> None:
        from algorithms.common.sampling import min_rms_distance, rms_distance

        rng = np.random.default_rng(4)
        query = rng.random((13, 17))
        reference = rng.random((29, 17))
        expected = np.min(rms_distance(query, reference), axis=1)
        actual = min_rms_distance(query, reference, max_block_elements=23)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def test_default_minimum_distance_blocks_are_bounded_for_parallel_runs(self) -> None:
        from algorithms.common import sampling

        rng = np.random.default_rng(12)
        query = rng.random((256, 8))
        reference = rng.random((1054, 8))
        original = sampling.rms_distance
        block_sizes: list[int] = []

        def record_block(left: np.ndarray, right: np.ndarray) -> np.ndarray:
            block_sizes.append(int(right.shape[0]))
            return original(left, right)

        with patch.object(sampling, "rms_distance", side_effect=record_block):
            sampling.min_rms_distance(query, reference)

        self.assertTrue(block_sizes)
        self.assertLessEqual(max(block_sizes), 512)


if __name__ == "__main__":
    unittest.main()
