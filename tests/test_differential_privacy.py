"""Tests for the DP extension (src/utils/differential_privacy.py)."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config.config import FEATURE_COLUMNS  # noqa: E402
from src.utils.differential_privacy import (  # noqa: E402
    epsilon_for,
    noise_multiplier_for,
    privatize_update,
    validation_limit,
)

N = len(FEATURE_COLUMNS)  # model input features
GLOBAL = [np.zeros((1, N)), np.zeros(1)]


class AccountantTests(unittest.TestCase):
    def test_noise_multiplier_meets_its_target(self):
        for target in (1, 10, 100, 1000):
            z = noise_multiplier_for(target, rounds=20, delta=1e-5)
            self.assertLessEqual(epsilon_for(z, 20, 1e-5), target * 1.0001)
            self.assertGreater(epsilon_for(z * 0.99, 20, 1e-5), target)

    def test_more_rounds_cost_more_privacy(self):
        self.assertGreater(epsilon_for(2.0, 40, 1e-5), epsilon_for(2.0, 20, 1e-5))

    def test_smaller_epsilon_needs_more_noise(self):
        zs = [noise_multiplier_for(e, 20, 1e-5) for e in (1, 10, 100)]
        self.assertEqual(zs, sorted(zs, reverse=True))


class MechanismTests(unittest.TestCase):
    def test_clipping_bounds_the_update(self):
        big = [np.full((1, N), 5.0), np.full(1, 5.0)]
        clipped, raw_norm = privatize_update(big, GLOBAL, clip_norm=1.0, noise_multiplier=0.0,
                                             rng=np.random.default_rng(0))
        self.assertGreater(raw_norm, 1.0)
        norm = np.sqrt(sum((c ** 2).sum() for c in clipped))
        self.assertAlmostEqual(norm, 1.0, places=6)

    def test_small_update_is_not_clipped(self):
        small = [np.full((1, N), 0.01), np.full(1, 0.01)]
        out, _ = privatize_update(small, GLOBAL, 1.0, 0.0, np.random.default_rng(0))
        np.testing.assert_allclose(out[0], small[0])

    def test_noise_scale_matches_calibration(self):
        z, clip = 1.5, 1.0
        draws = np.concatenate([
            privatize_update(GLOBAL, GLOBAL, clip, z, np.random.default_rng(i))[0][0].ravel() for i in range(400)
        ])
        self.assertAlmostEqual(float(draws.std()), z * 2 * clip, delta=0.05 * z * 2 * clip)

    def test_validation_limit_covers_typical_noise(self):
        z, clip, dim = 2.5, 1.0, N + 1
        norms = [np.sqrt(sum((p ** 2).sum() for p in privatize_update(GLOBAL, GLOBAL, clip, z, np.random.default_rng(i))[0]))
                 for i in range(300)]
        self.assertLess(max(norms), validation_limit(clip, z, dim))


if __name__ == "__main__":
    unittest.main()
