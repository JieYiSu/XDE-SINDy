"""Integration checks for the optional EvoX XDE-SINDy adapter."""

from __future__ import annotations

import unittest
from importlib.util import find_spec

import torch

from algorithms.xde_sindy.core import XDESindy
from algorithms.xde_sindy.evox_adapter import (
    EvoXObjectiveBridge,
    EvoXProblemAdapter,
    EvoXXDESindy,
)


@unittest.skipUnless(find_spec("evox") is not None, "EvoX is not installed")
class EvoXAdapterTests(unittest.TestCase):
    def test_evox_workflow_owns_true_evaluation_batches(self) -> None:
        from evox.core import Algorithm
        from evox.workflows import StdWorkflow

        dimension = 4

        def sphere(population: torch.Tensor) -> torch.Tensor:
            return torch.sum(population * population, dim=1)

        problem = EvoXProblemAdapter(sphere, dimension=dimension)
        engine = XDESindy(
            objective=lambda _point: float("inf"),
            bounds=[(-5.0, 5.0)] * dimension,
            population_size=6,
            max_evaluations=10,
            surrogate_start=6,
            real_batch_size=2,
            compute_backend="cpu",
            gpu_objective=True,
            n_ensemble_models=2,
            random_state=17,
        )
        algorithm = EvoXXDESindy(
            engine=engine,
            objective_bridge=EvoXObjectiveBridge(device="cpu"),
        )
        workflow = StdWorkflow(
            algorithm,
            problem,
            device="cpu",
        )

        self.assertIsInstance(algorithm, Algorithm)
        workflow.init_step()

        executed_algorithm = workflow.algorithm
        self.assertIsNotNone(executed_algorithm.result)
        self.assertEqual(problem.evaluations, 10)
        self.assertEqual(executed_algorithm.result.evaluations, 10)
        self.assertTrue(torch.isfinite(executed_algorithm.fit).all())


if __name__ == "__main__":
    unittest.main()
