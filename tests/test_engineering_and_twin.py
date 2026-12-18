"""Unit tests for constrained engineering benchmarks and underwater welding digital twin."""

from __future__ import annotations

import unittest

import numpy as np

from experiments.engineering_benchmarks import PROBLEMS, solve_with_xde_sindy
from experiments.underwater_welding_simulation import (
    DEFAULT_CONFIG_PATH,
    UnderwaterWeldingDigitalTwin,
    load_config,
    optimize_xde_sindy,
)


class EngineeringAndDigitalTwinTests(unittest.TestCase):
    def test_engineering_problems_evaluate_and_optimize_smoke(self) -> None:
        for problem in PROBLEMS:
            mid = np.asarray([(lo + hi) / 2.0 for lo, hi in problem.bounds], dtype=float)
            metrics = problem.evaluate_raw(mid)
            self.assertTrue(np.isfinite(metrics["objective"]))
            self.assertGreaterEqual(metrics["violation"], 0.0)

        best_x, audit = solve_with_xde_sindy(PROBLEMS[0], evaluations=60, seed=8001)
        self.assertEqual(best_x.shape, (len(PROBLEMS[0].bounds),))
        self.assertIsInstance(audit.get("mean_coefficients"), dict)

    def test_underwater_welding_digital_twin_and_xde_sindy_smoke(self) -> None:
        cfg = load_config(DEFAULT_CONFIG_PATH)
        twin = UnderwaterWeldingDigitalTwin(cfg)
        value, best_x, evals, audit = optimize_xde_sindy(
            twin, np.random.default_rng(7001), evaluations=60
        )
        self.assertTrue(np.isfinite(value))
        self.assertEqual(best_x.shape, (14,))
        self.assertLessEqual(evals, 60)
        metrics = twin.evaluate(best_x)
        self.assertGreaterEqual(metrics["melt_width_mm"], 0.0)
        self.assertGreaterEqual(metrics["melt_depth_mm"], 0.0)
        self.assertIsInstance(audit.get("mean_coefficients"), dict)


if __name__ == "__main__":
    unittest.main()
