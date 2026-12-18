"""Tests for the auditable NumPy/CUDA execution backend."""

from __future__ import annotations

import unittest
from importlib.util import find_spec
import os
from unittest.mock import patch

import numpy as np

from algorithms.xde_sindy.backend import ComputeBackend
from algorithms.xde_sindy.core import XDESindy
from algorithms.xde_sindy.dictionary import PolynomialLibrary
from algorithms.xde_sindy.sparse import (
    _fit_hierarchical_additive_coefficients,
    _fit_sparse_coefficients,
)
from algorithms.xde_sindy.surrogate import EnsembleSparseRegressor
from experiments.evox_benchmarks import get_evox_benchmark


class ComputeBackendTests(unittest.TestCase):
    def test_dictionary_plan_is_compiled_once_for_repeated_specifications(self) -> None:
        backend = ComputeBackend("cpu")
        values = np.arange(24.0).reshape(6, 4)
        specs = [
            ("const",),
            ("linear", 0),
            ("square", 1),
            ("interaction", 2, 3),
            ("sine", 1, 0),
        ]
        first = backend.dictionary_transform(values, specs, bounds=None)
        second = backend.dictionary_transform(values + 1.0, specs, bounds=None)

        np.testing.assert_allclose(first[:, 0], 1.0)
        np.testing.assert_allclose(second[:, 1], values[:, 0] + 1.0)
        self.assertEqual(backend.audit()["dictionary_plan_builds"], 1)
        self.assertEqual(backend.audit()["dictionary_plan_cache_hits"], 1)

    def test_dictionary_transform_preserves_spec_order_without_column_stack(self) -> None:
        backend = ComputeBackend("cpu")
        values = np.asarray(
            [
                [-1.0, -0.5, 0.25, 0.75],
                [0.5, 1.0, -0.75, -0.25],
                [1.5, -1.25, 0.0, 0.5],
            ],
            dtype=float,
        )
        bounds = np.tile([-2.0, 2.0], (4, 1))
        specs = [
            ("const",),
            ("linear", 2),
            ("square", 1),
            ("interaction", 0, 3),
            ("sine", 1, 0),
            ("sine", 2, 2),
            ("cosine", 1, 1),
            ("rms_x",),
            ("radial_exp",),
            ("mean_cosine", 1),
            ("mean_cosine", 2),
            ("chain_residual",),
        ]
        normalized = (values - 0.0) / 2.0
        expected = np.column_stack(
            [
                np.ones(len(values)),
                normalized[:, 2],
                normalized[:, 1] ** 2,
                normalized[:, 0] * normalized[:, 3],
                np.sin(np.pi * normalized[:, 0]),
                np.sin(2.0 * np.pi * normalized[:, 2]),
                np.cos(np.pi * normalized[:, 1]),
                np.sqrt(np.mean(values * values, axis=1)),
                np.exp(-0.2 * np.sqrt(np.mean(values * values, axis=1))),
                np.mean(np.cos(2.0 * np.pi * values), axis=1),
                np.mean(np.cos(4.0 * np.pi * values), axis=1),
                np.mean(
                    (values[:, :-1] * values[:, :-1] - values[:, 1:]) ** 2,
                    axis=1,
                ),
            ]
        )

        with patch(
            "numpy.column_stack",
            side_effect=AssertionError("dictionary construction must be preallocated"),
        ):
            actual = backend.dictionary_transform(values, specs, bounds)

        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12)

    def test_hierarchical_sparse_selection_uses_the_shared_backend(self) -> None:
        class TrackingBackend(ComputeBackend):
            def __init__(self) -> None:
                super().__init__("cpu")
                self.array_operations: list[str] = []

            def arrays_for(self, operation, *values):
                self.array_operations.append(str(operation))
                return super().arrays_for(operation, *values)

        rng = np.random.default_rng(37)
        values = rng.uniform(-1.0, 1.0, size=(48, 8))
        target = 0.5 + values[:, 1] - 0.75 * values[:, 5] ** 2
        backend = TrackingBackend()
        library = PolynomialLibrary(
            bounds=np.tile([-1.0, 1.0], (8, 1)),
            include_interactions=False,
            compute_backend=backend,
        )
        dictionary = library.transform_device(values)

        coefficients, selected, _ = _fit_hierarchical_additive_coefficients(
            dictionary,
            target,
            alpha=1e-3,
            threshold=0.01,
            max_groups=6,
            term_names=library.names,
            retain_all_main_effect_groups=True,
            compute_backend=backend,
        )

        self.assertIn("sparse_selection", backend.array_operations)
        self.assertTrue(np.all(np.isfinite(coefficients)))
        self.assertGreater(len(selected), 0)

    def test_ensemble_fit_keeps_the_training_dictionary_on_the_backend(self) -> None:
        class DeviceOnlyLibrary(PolynomialLibrary):
            def transform(self, x):
                raise AssertionError("fit must not copy the training dictionary to CPU")

        rng = np.random.default_rng(41)
        values = rng.uniform(-1.0, 1.0, size=(32, 6))
        target = np.sum(values * values, axis=1)
        backend = ComputeBackend("cpu")
        library = DeviceOnlyLibrary(
            bounds=np.tile([-1.0, 1.0], (6, 1)),
            include_interactions=False,
            compute_backend=backend,
        )
        model = EnsembleSparseRegressor(
            library=library,
            n_models=2,
            max_terms=6,
            local_correction=False,
            compute_backend=backend,
            random_state=43,
        )

        model.fit(values, target)

        self.assertTrue(model.fitted)

    def test_evox_device_batch_matches_cpu_batch(self) -> None:
        points = np.asarray(
            [
                [-1.25, 0.50, 2.75, -3.00],
                [4.00, -2.50, 1.25, 0.00],
                [0.25, 1.50, -1.75, 2.25],
            ]
        )
        cpu_problem = get_evox_benchmark(
            "ackley", dimension=4, noise_seed=17, noise_factor=0.0
        )
        device_problem = get_evox_benchmark(
            "ackley", dimension=4, noise_seed=17, noise_factor=0.0
        )
        backend = ComputeBackend("cpu")

        expected = cpu_problem.evaluate_batch(points)
        actual_device = device_problem.evaluate_batch_device(points, backend=backend)
        actual = backend.to_numpy(actual_device)

        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12)
        self.assertEqual(device_problem.evaluations, len(points))

    def test_xde_evaluates_a_batch_objective_without_pointwise_calls(self) -> None:
        class BatchOnlyObjective:
            bounds = np.asarray([[-1.0, 1.0], [-1.0, 1.0]])

            def __init__(self) -> None:
                self.batch_sizes: list[int] = []

            def __call__(self, point: np.ndarray) -> float:
                raise AssertionError("the batch objective should be used")

            def evaluate_batch(self, points: np.ndarray) -> np.ndarray:
                self.batch_sizes.append(len(points))
                return np.sum(np.asarray(points, dtype=float) ** 2, axis=1)

        objective = BatchOnlyObjective()
        optimizer = XDESindy(
            objective=objective,
            bounds=objective.bounds,
            population_size=4,
            max_evaluations=4,
            real_batch_size=2,
            compute_backend="cpu",
            random_state=5,
        )

        values = optimizer._evaluate_batch(
            np.asarray([[0.0, 0.0], [0.5, -0.5]])
        )

        self.assertEqual(objective.batch_sizes, [2])
        self.assertEqual(len(values), 2)
        np.testing.assert_allclose([item[0] for item in values], [0.0, 0.5])

    def test_xde_minimize_keeps_batch_evaluation_path_for_selected_trials(self) -> None:
        class BatchOnlyObjective:
            bounds = np.asarray([[-1.0, 1.0], [-1.0, 1.0]])

            def __init__(self) -> None:
                self.batch_sizes: list[int] = []

            def __call__(self, point: np.ndarray) -> float:
                raise AssertionError("minimize should not evaluate points one by one")

            def evaluate_batch(self, points: np.ndarray) -> np.ndarray:
                self.batch_sizes.append(len(points))
                return np.sum(np.asarray(points, dtype=float) ** 2, axis=1)

        objective = BatchOnlyObjective()
        optimizer = XDESindy(
            objective=objective,
            bounds=objective.bounds,
            population_size=4,
            max_evaluations=8,
            surrogate_start=4,
            real_batch_size=2,
            n_ensemble_models=1,
            reserve_final_evaluation=False,
            compute_backend="cpu",
            random_state=5,
        )

        result = optimizer.minimize()

        self.assertEqual(result.evaluations, 8)
        self.assertEqual(sum(objective.batch_sizes), 8)
        self.assertTrue(all(size > 0 for size in objective.batch_sizes))

    @unittest.skipUnless(
        find_spec("cupy") is not None and os.environ.get("XDE_RUN_CUDA_TESTS") == "1",
        "set XDE_RUN_CUDA_TESTS=1 on a CUDA host",
    )
    def test_cuda_backend_runs_a_real_device_kernel(self) -> None:
        backend = ComputeBackend("cuda", min_elements=1)
        left = np.arange(12.0).reshape(3, 4)
        right = np.arange(8.0).reshape(4, 2)

        result = backend.matmul(left, right)
        scaled = backend.scale_unit_points(
            np.full((2, 3), 0.5),
            np.asarray([-2.0, 0.0, 4.0]),
            np.asarray([2.0, 2.0, 8.0]),
        )

        np.testing.assert_allclose(result, left @ right, atol=1e-10)
        np.testing.assert_allclose(scaled, [[0.0, 1.0, 6.0]] * 2, atol=1e-10)
        audit = backend.audit()
        self.assertEqual(audit["resolved"], "cuda")
        self.assertGreaterEqual(audit["gpu_kernel_calls"]["matmul"], 1)

        self.assertGreater(audit["host_to_device_bytes"], 0)
        self.assertGreater(audit["device_to_host_bytes"], 0)

    @unittest.skipUnless(
        find_spec("cupy") is not None and os.environ.get("XDE_RUN_CUDA_TESTS") == "1",
        "set XDE_RUN_CUDA_TESTS=1 on a CUDA host",
    )
    def test_dictionary_transform_keeps_device_resident_input_below_threshold(self) -> None:
        backend = ComputeBackend("cuda", min_elements=10_000_000)
        values = backend.to_device(np.arange(24.0).reshape(6, 4))
        result = backend.dictionary_transform(
            values,
            [("const",), ("linear", 0), ("square", 1)],
            bounds=None,
            return_device=True,
        )

        self.assertTrue(backend.is_device_array(result))
        np.testing.assert_allclose(
            backend.to_numpy(result),
            np.column_stack((np.ones(6), np.arange(0.0, 24.0, 4.0), np.arange(1.0, 24.0, 4.0) ** 2)),
        )
        audit = backend.audit()
        self.assertEqual(audit["host_to_device_transfers"], 1)

    @unittest.skipUnless(
        find_spec("cupy") is not None and os.environ.get("XDE_RUN_CUDA_TESTS") == "1",
        "set XDE_RUN_CUDA_TESTS=1 on a CUDA host",
    )
    def test_dictionary_normalization_cache_handles_cpu_then_cuda(self) -> None:
        backend = ComputeBackend("cuda", min_elements=10_000_000)
        bounds = np.tile(np.asarray([-2.0, 2.0]), (4, 1))
        specs = [("const",), ("linear", 0), ("square", 1)]
        host_values = np.arange(24.0).reshape(6, 4)

        # This small NumPy call deliberately creates a CPU normalization-cache
        # entry before the same library/bounds are used by a device-resident
        # XDE-SINDy fit.
        backend.dictionary_transform(host_values, specs, bounds)
        device_values = backend.to_device(host_values)
        actual = backend.dictionary_transform(
            device_values, specs, bounds, return_device=True
        )

        self.assertTrue(backend.is_device_array(actual))
        normalized = host_values / 2.0
        expected = np.column_stack(
            (np.ones(len(host_values)), normalized[:, 0], normalized[:, 1] ** 2)
        )
        np.testing.assert_allclose(backend.to_numpy(actual), expected)

    @unittest.skipUnless(
        find_spec("cupy") is not None and os.environ.get("XDE_RUN_CUDA_TESTS") == "1",
        "set XDE_RUN_CUDA_TESTS=1 on a CUDA host",
    )
    def test_matmul_preserves_a_device_resident_dictionary_below_its_threshold(self) -> None:
        backend = ComputeBackend("cuda", min_elements=10_000)
        values = np.arange(1_000.0).reshape(10, 100)
        specs = [("linear", index) for index in range(20)]

        dictionary = backend.dictionary_transform(
            values,
            specs,
            bounds=None,
            return_device=True,
        )
        try:
            result = backend.matmul(
                dictionary,
                np.ones((20, 2)),
                operation="ensemble_prediction",
            )
        except TypeError as error:
            self.fail(f"device-resident inputs must not fall back to NumPy: {error}")

        np.testing.assert_allclose(result, values[:, :20] @ np.ones((20, 2)))
        audit = backend.audit()
        self.assertGreaterEqual(audit["gpu_kernel_calls"]["symbolic_dictionary"], 1)
        self.assertGreaterEqual(audit["gpu_kernel_calls"]["ensemble_prediction"], 1)

    @unittest.skipUnless(
        find_spec("cupy") is not None and os.environ.get("XDE_RUN_CUDA_TESTS") == "1",
        "set XDE_RUN_CUDA_TESTS=1 on a CUDA host",
    )
    def test_sparse_selection_keeps_a_device_dictionary_on_cuda(self) -> None:
        rng = np.random.default_rng(31)
        values = rng.uniform(-1.0, 1.0, size=(64, 16))
        target = (
            1.25
            + 2.0 * values[:, 2]
            - 0.75 * values[:, 7] ** 2
            + 0.5 * values[:, 3] * values[:, 9]
        )

        cpu_backend = ComputeBackend("cpu")
        cpu_library = PolynomialLibrary(
            bounds=np.tile([-1.0, 1.0], (16, 1)),
            compute_backend=cpu_backend,
        )
        cpu_dictionary = cpu_library.transform(values)
        expected, expected_selected = _fit_sparse_coefficients(
            cpu_dictionary,
            target,
            alpha=1e-3,
            threshold=0.01,
            max_terms=12,
            term_names=cpu_library.names,
            compute_backend=cpu_backend,
        )

        cuda_backend = ComputeBackend("cuda", min_elements=1)
        cuda_library = PolynomialLibrary(
            bounds=np.tile([-1.0, 1.0], (16, 1)),
            compute_backend=cuda_backend,
        )
        device_dictionary = cuda_library.transform_device(values)
        actual, actual_selected = _fit_sparse_coefficients(
            device_dictionary,
            target,
            alpha=1e-3,
            threshold=0.01,
            max_terms=12,
            term_names=cuda_library.names,
            compute_backend=cuda_backend,
        )

        np.testing.assert_array_equal(actual_selected, expected_selected)
        np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)
        audit = cuda_backend.audit()
        self.assertGreater(audit["gpu_kernel_calls"].get("sparse_selection", 0), 0)
        self.assertGreater(audit["gpu_kernel_calls"].get("sparse_ridge", 0), 0)

    @unittest.skipUnless(
        find_spec("cupy") is not None and os.environ.get("XDE_RUN_CUDA_TESTS") == "1",
        "set XDE_RUN_CUDA_TESTS=1 on a CUDA host",
    )
    def test_ridge_keeps_device_inputs_on_cuda_below_the_size_threshold(self) -> None:
        rng = np.random.default_rng(47)
        design = rng.normal(size=(32, 6))
        target = rng.normal(size=32)
        backend = ComputeBackend("cuda", min_elements=1_000_000)
        device_design = backend.to_device(design)

        beta = backend.ridge_fit(
            device_design,
            target,
            alpha=1e-3,
            return_device=True,
        )

        self.assertTrue(backend.is_device_array(beta))
        np.testing.assert_allclose(
            backend.to_numpy(beta),
            np.linalg.solve(
                design.T @ design + 1e-3 * np.eye(design.shape[1]),
                design.T @ target,
            ),
            rtol=1e-9,
            atol=1e-9,
        )
        audit = backend.audit()
        self.assertGreater(audit["gpu_kernel_calls"].get("sparse_ridge", 0), 0)
        self.assertEqual(audit["cpu_fallback_calls"].get("sparse_ridge", 0), 0)

    @unittest.skipUnless(
        find_spec("cupy") is not None and os.environ.get("XDE_RUN_CUDA_TESTS") == "1",
        "set XDE_RUN_CUDA_TESTS=1 on a CUDA host",
    )
    def test_xde_runs_the_complete_surrogate_pipeline_on_cuda(self) -> None:
        problem = get_evox_benchmark("ackley", dimension=6)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=6,
            max_evaluations=11,
            surrogate_start=6,
            real_batch_size=2,
            n_ensemble_models=2,
            compute_backend="cuda",
            gpu_min_elements=1,
            random_state=23,
        )

        result = optimizer.minimize()
        audit = optimizer.explain()["compute_backend"]

        self.assertTrue(np.isfinite(result.fun))
        self.assertEqual(audit["resolved"], "cuda")
        for operation in (
            "initial_design_scaling",
            "de_candidate_generation",
            "candidate_feature_construction",
            "symbolic_dictionary",
            "sparse_ridge",
            "ensemble_prediction",
            "rms_distance",
            "distance_uncertainty",
            "candidate_ranking",
        ):
            self.assertGreater(audit["gpu_kernel_calls"].get(operation, 0), 0)

    def test_cpu_backend_executes_dense_white_box_kernels(self) -> None:
        backend = ComputeBackend("cpu")
        query = np.asarray([[0.0, 1.0], [1.0, 1.0]])
        reference = np.asarray([[0.0, 0.0], [2.0, 1.0]])

        distances = backend.rms_distance_matrix(query, reference)
        product = backend.matmul(query, reference.T)

        expected = np.sqrt(
            np.mean((query[:, None, :] - reference[None, :, :]) ** 2, axis=2)
        )
        np.testing.assert_allclose(distances, expected, atol=1e-12)
        np.testing.assert_allclose(product, query @ reference.T, atol=1e-12)
        audit = backend.audit()
        self.assertEqual(audit["requested"], "cpu")
        self.assertEqual(audit["resolved"], "cpu")
        self.assertGreaterEqual(audit["kernel_calls"]["rms_distance"], 1)
        self.assertGreaterEqual(audit["kernel_calls"]["matmul"], 1)

    def test_fused_distance_uncertainty_matches_the_cpu_reference(self) -> None:
        backend = ComputeBackend("cpu")
        query = np.asarray(
            [[0.0, 1.0], [1.0, 1.0], [2.0, 0.0]],
            dtype=float,
        )
        reference = np.asarray(
            [[0.0, 0.0], [1.5, 1.0], [2.5, -0.5], [0.25, 0.75]],
            dtype=float,
        )
        residuals = np.asarray([0.2, -0.4, 0.8, 0.1], dtype=float)

        distances, correction, spread, weight = backend.distance_uncertainty(
            query,
            reference,
            residuals,
            local_k=3,
            bandwidth=0.6,
            target_scale=1.2,
        )

        squared = (
            np.sum(query * query, axis=1, keepdims=True)
            + np.sum(reference * reference, axis=1, keepdims=True).T
            - 2.0 * query @ reference.T
        ) / query.shape[1]
        pairwise = np.sqrt(np.maximum(squared, 0.0))
        expected_distances = np.min(pairwise, axis=1)
        neighbor_indices = np.argpartition(pairwise, 2, axis=1)[:, :3]
        neighbor_distances = np.take_along_axis(
            pairwise,
            neighbor_indices,
            axis=1,
        )
        expected_weights = np.exp(-neighbor_distances / 0.6)
        expected_weights /= np.maximum(
            np.sum(expected_weights, axis=1, keepdims=True),
            1e-12,
        )
        neighbor_residuals = residuals[neighbor_indices]
        expected_correction = np.sum(
            expected_weights * neighbor_residuals,
            axis=1,
        )
        residual_scale = max(
            1e-8,
            float(np.median(np.abs(residuals))),
            0.05 * 1.2,
        )
        expected_correction = np.clip(
            expected_correction,
            -2.0 * residual_scale,
            2.0 * residual_scale,
        )
        expected_spread = np.sqrt(
            np.maximum(
                np.sum(
                    expected_weights
                    * (neighbor_residuals - expected_correction[:, None]) ** 2,
                    axis=1,
                ),
                0.0,
            )
        )
        dimension_penalty = np.sqrt(query.shape[1] / 8.0)
        expected_weight = 0.75 * np.exp(
            -expected_distances * dimension_penalty / 0.6
        )
        expected_weight = np.where(
            expected_distances <= min(0.35, max(0.08, 0.6)),
            expected_weight,
            0.05 * expected_weight,
        )

        np.testing.assert_allclose(distances, expected_distances, atol=1e-12)
        np.testing.assert_allclose(correction, expected_correction, atol=1e-12)
        np.testing.assert_allclose(spread, expected_spread, atol=1e-12)
        np.testing.assert_allclose(weight, expected_weight, atol=1e-12)
        self.assertEqual(backend.audit()["kernel_calls"]["distance_uncertainty"], 1)

    @unittest.skipUnless(
        find_spec("cupy") is not None and os.environ.get("XDE_RUN_CUDA_TESTS") == "1",
        "set XDE_RUN_CUDA_TESTS=1 on a CUDA host",
    )
    def test_cuda_fused_distance_uncertainty_returns_host_statistics_once(self) -> None:
        query = np.asarray([[0.0, 1.0], [1.0, 1.0], [2.0, 0.0]])
        reference = np.asarray(
            [[0.0, 0.0], [1.5, 1.0], [2.5, -0.5], [0.25, 0.75]]
        )
        residuals = np.asarray([0.2, -0.4, 0.8, 0.1])
        cpu = ComputeBackend("cpu")
        cuda = ComputeBackend("cuda", min_elements=1)

        expected = cpu.distance_uncertainty(
            query,
            reference,
            residuals,
            local_k=3,
            bandwidth=0.6,
            target_scale=1.2,
        )
        actual = cuda.distance_uncertainty(
            query,
            reference,
            residuals,
            local_k=3,
            bandwidth=0.6,
            target_scale=1.2,
        )

        for actual_value, expected_value in zip(actual, expected):
            np.testing.assert_allclose(actual_value, expected_value, atol=1e-10)
        audit = cuda.audit()
        self.assertEqual(audit["resolved"], "cuda")
        self.assertGreater(audit["gpu_kernel_calls"]["distance_uncertainty"], 0)
        self.assertEqual(audit["cpu_fallback_calls"].get("distance_uncertainty", 0), 0)
        self.assertEqual(audit["device_to_host_transfers"], 1)
        self.assertEqual(
            audit["device_to_host_bytes"],
            4 * len(query) * np.dtype(float).itemsize,
        )

    def test_xde_exposes_one_shared_backend_for_every_white_box_model(self) -> None:
        problem = get_evox_benchmark("ackley", dimension=2)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=4,
            max_evaluations=8,
            surrogate_start=4,
            real_batch_size=1,
            n_ensemble_models=1,
            compute_backend="cpu",
            random_state=9,
        )

        optimizer.minimize()
        audit = optimizer.explain()["compute_backend"]

        self.assertEqual(audit["resolved"], "cpu")
        self.assertIs(optimizer.surrogate.compute_backend, optimizer.compute_backend)
        self.assertIs(optimizer.improvement_model.compute_backend, optimizer.compute_backend)
        self.assertIs(optimizer.policy_model.compute_backend, optimizer.compute_backend)
        self.assertIs(optimizer.constraint_model.compute_backend, optimizer.compute_backend)
        self.assertIn("symbolic_dictionary", audit["accelerated_components"])
        self.assertIn("ensemble_prediction", audit["accelerated_components"])
        self.assertIn("de_candidate_generation", audit["accelerated_components"])


if __name__ == "__main__":
    unittest.main()



