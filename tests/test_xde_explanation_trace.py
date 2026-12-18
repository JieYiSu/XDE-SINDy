"""Flowchart-aligned execution explanations for XDE-SINDy."""

from __future__ import annotations

import unittest

import numpy as np


class XDESindyExplanationTraceTests(unittest.TestCase):
    def _run_optimizer(self):
        from algorithms.xde_sindy.core import XDESindy

        optimizer = XDESindy(
            objective=lambda point: float(np.sum(np.asarray(point, dtype=float) ** 2)),
            bounds=[(-2.0, 2.0)] * 4,
            population_size=4,
            max_evaluations=16,
            surrogate_start=4,
            real_batch_size=2,
            n_ensemble_models=2,
            max_surrogate_samples=16,
            compute_backend="cpu",
            include_aggregate_terms=False,
            random_state=19,
        )
        optimizer.minimize()
        return optimizer

    def test_explanation_has_one_evidence_record_for_each_flowchart_stage(self) -> None:
        optimizer = self._run_optimizer()

        trace = optimizer.explain()["flow_explanation"]

        self.assertEqual(
            list(trace["stages"]),
            [str(i) for i in range(1, 12)],
        )
        for stage in trace["stages"].values():
            self.assertIn("status", stage)
            self.assertIn("rule", stage)
            self.assertIn("evidence", stage)
            self.assertIn("limitations", stage)

    def test_explanation_connects_formula_terms_to_selection_and_candidate_evidence(self) -> None:
        optimizer = self._run_optimizer()

        trace = optimizer.explain()["flow_explanation"]
        fit = trace["stages"]["4"]
        selection = trace["stages"]["6"]

        self.assertTrue(fit["evidence"]["formula_text"])
        self.assertTrue(fit["evidence"]["term_evidence"])
        self.assertTrue(
            all(
                {"term", "coefficient", "selection_frequency", "interpretation"}
                <= set(item)
                for item in fit["evidence"]["term_evidence"]
            )
        )
        self.assertIn("selected_candidates", selection["evidence"])
        self.assertTrue(selection["evidence"]["selected_candidates"])
        self.assertTrue(
            all(
                {"candidate_index", "selection_reason", "trustworthy"}
                <= set(item)
                for item in selection["evidence"]["selected_candidates"]
            )
        )

    def test_explanation_distinguishes_execution_evidence_from_causal_claims(self) -> None:
        optimizer = self._run_optimizer()

        trace = optimizer.explain()["flow_explanation"]

        self.assertFalse(trace["scope"]["causal_claims"])
        self.assertIn("observed association", trace["scope"]["interpretation_boundary"])
        self.assertIn("10", trace["stages"])
        self.assertIn("true_value", trace["stages"]["10"]["evidence"])
        self.assertIn("11", trace["stages"])
        self.assertEqual(trace["stages"]["11"]["status"], "completed")


if __name__ == "__main__":
    unittest.main()
