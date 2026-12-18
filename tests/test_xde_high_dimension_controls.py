"""Regression tests for high-dimensional XDE-SINDy controls."""

from __future__ import annotations

import unittest

from algorithms.xde_sindy.core import XDESindy


class HighDimensionControlTests(unittest.TestCase):
    def _engine(self, dimension: int = 2000) -> XDESindy:
        return XDESindy(
            objective=lambda point: float(sum(value * value for value in point)),
            bounds=[(-1.0, 1.0)] * dimension,
            population_size=4,
            max_evaluations=1000,
            max_surrogate_samples=128,
            compute_backend="cpu",
            random_state=3,
        )

    def test_tiny_relative_progress_does_not_reset_stagnation(self) -> None:
        engine = self._engine(30)

        self.assertFalse(engine._is_meaningful_improvement(999.8, 1000.0))
        self.assertTrue(engine._is_meaningful_improvement(998.0, 1000.0))

    def test_auto_stagnation_threshold_uses_observations_and_model_error(self) -> None:
        engine = self._engine(30)
        engine.archive_y[:] = []
        engine.archive_y.extend([1000.0, 995.0, 990.0, 985.0, 980.0])
        engine.surrogate.fitted = True
        engine.surrogate.cv_rmse = 3.0
        engine.surrogate.quality_score = 1.0

        tolerance = engine._stagnation_tolerance(900.0, 1000.0)

        self.assertGreaterEqual(tolerance, 3.0)
        self.assertFalse(engine._is_meaningful_improvement(998.0, 1000.0))
        self.assertTrue(engine._is_meaningful_improvement(995.0, 1000.0))
        self.assertEqual(engine.last_stagnation_diagnostics["mode"], "auto")

    def test_surrogate_sample_limit_scales_with_dimension_and_budget(self) -> None:
        self.assertEqual(self._engine(200).max_surrogate_samples, 400)
        self.assertEqual(self._engine(2000).max_surrogate_samples, 1000)

    def test_high_dimension_strategy_update_keeps_exploration(self) -> None:
        engine = self._engine(2000)
        for generation in range(1, 21):
            engine._update_de_strategy_probabilities(
                selected_counts=[1.0, 1.0, 1.0, 100.0],
                successful_gains=[0.0, 0.0, 0.0, 1000.0],
                generation=generation,
            )

        self.assertTrue((engine.de_strategy_probabilities[:3] >= 0.10).all())
        self.assertLessEqual(engine.de_strategy_probabilities[3], 0.55)


if __name__ == "__main__":
    unittest.main()
