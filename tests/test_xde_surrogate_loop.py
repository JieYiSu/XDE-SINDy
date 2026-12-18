import unittest
import warnings
from unittest.mock import patch
import numpy as np
from experiments.evox_benchmarks import get_evox_benchmark
from algorithms.xde_sindy.core import XDESindy
from algorithms.xde_sindy.dictionary import PolynomialLibrary

class TestSurrogateAssistedLoop(unittest.TestCase):
    def test_high_dimension_interaction_screening_uses_bounded_batches(self):
        import algorithms.xde_sindy.core as core

        dimension = 64
        optimizer = XDESindy(
            objective=lambda point: float(np.sum(np.asarray(point) ** 2)),
            bounds=[(-1.0, 1.0)] * dimension,
            population_size=8,
            max_evaluations=24,
            max_active_variables=dimension,
            max_interaction_terms=4,
            compute_backend="cpu",
            random_state=311,
        )
        x = optimizer.rng.uniform(-1.0, 1.0, size=(8, dimension))
        y = np.sum(x * x, axis=1)

        with patch.object(
            core.np,
            "column_stack",
            side_effect=AssertionError("unbounded interaction matrix"),
        ):
            optimizer._screen_interactions(x, y)

        self.assertLessEqual(len(optimizer.library.interaction_pairs), 4 + dimension - 1)

    def test_candidate_index_sampling_is_vectorized_but_preserves_de_exclusions(self):
        problem = get_evox_benchmark("ackley", dimension=6)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=10,
            max_evaluations=20,
            random_state=271,
        )

        class ChoiceSpy:
            def __init__(self):
                self.base = np.random.default_rng(271)
                self.choice_calls = []

            def shuffle(self, values):
                self.base.shuffle(values)

            def random(self, *args, **kwargs):
                return self.base.random(*args, **kwargs)

            def choice(self, values, *args, **kwargs):
                self.choice_calls.append((np.asarray(values).shape, kwargs.get("size", args[0] if args else None)))
                return self.base.choice(values, *args, **kwargs)

        rng = ChoiceSpy()
        optimizer.rng = rng
        parents, r1, r2, r3, strategies = optimizer._draw_candidate_indices(200)
        donors = np.column_stack((r1, r2, r3))

        self.assertEqual(parents.shape, (200,))
        self.assertEqual(donors.shape, (200, 3))
        self.assertEqual(strategies.shape, (200,))
        self.assertTrue(np.all(donors != parents[:, None]))
        self.assertTrue(np.all(np.sort(donors, axis=1)[:, 1:] != np.sort(donors, axis=1)[:, :-1]))
        self.assertLessEqual(len(rng.choice_calls), 1)

    def test_block_mask_has_vectorized_global_and_local_support(self):
        problem = get_evox_benchmark("ackley", dimension=30)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=12,
            max_evaluations=36,
            candidate_pool_multiplier=3,
            block_mutation_size=5,
            de_global_candidate_fraction=0.35,
            random_state=277,
        )
        population = optimizer._sample_population()
        values = np.sum(population * population, axis=1)

        pool = optimizer._generate_candidate_pool(
            population, values, 0.65, 0.80, np.zeros(4), record=False
        )
        global_mask = np.asarray(pool["global_candidate"], dtype=bool)
        local_mask = ~global_mask
        block_ids = np.asarray(pool["block_id"], dtype=int)
        mutated = np.asarray(pool["mutated_dimension_count"], dtype=int)
        block_counts = np.asarray(pool["block_dimension_count"], dtype=int)

        self.assertTrue(np.all(mutated[global_mask] == problem.dimension))
        self.assertTrue(np.all(mutated[local_mask] >= 1))
        self.assertTrue(np.all(mutated[local_mask] <= block_counts[local_mask]))
        self.assertTrue(np.all(block_ids[local_mask] >= 0))

    def test_surrogate_fit_honors_the_configured_sample_cap(self):
        problem = get_evox_benchmark("ackley", dimension=12)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=8,
            max_evaluations=40,
            surrogate_start=8,
            real_batch_size=2,
            max_surrogate_samples=12,
            dimension_aware_surrogate_sampling_enabled=False,
            n_ensemble_models=1,
            candidate_pool_multiplier=2,
            random_state=19,
        )
        optimizer.minimize()

        self.assertGreater(len(optimizer.archive_y), 12)
        self.assertEqual(len(optimizer.surrogate.training_y), 12)
        self.assertEqual(optimizer.surrogate.training_x.shape, (12, 12))

    def test_archive_distance_returns_the_exact_nearest_point(self):
        problem = get_evox_benchmark("ackley", dimension=5)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=6,
            max_evaluations=8,
            random_state=23,
        )
        rng = np.random.default_rng(23)
        archive = [rng.normal(size=5) for _ in range(37)]
        query = rng.normal(size=5)
        optimizer.archive_x = [point.copy() for point in archive]

        expected = min(float(np.linalg.norm(point - query)) for point in archive)

        self.assertAlmostEqual(
            optimizer._nearest_archive_distance(query, max_block_size=7),
            expected,
            places=12,
        )

    def test_all_candidates_are_recorded_and_final_best_is_true_evaluated(self):
        problem = get_evox_benchmark("ackley", dimension=4)
        optimizer = XDESindy(objective=problem, bounds=problem.bounds, population_size=6, max_evaluations=25, surrogate_start=6, real_batch_size=3, n_ensemble_models=3, candidate_pool_multiplier=4, random_state=3)
        result = optimizer.minimize()
        self.assertGreaterEqual(len(optimizer.candidate_archive), len(optimizer.history) * optimizer.population_size)
        self.assertTrue(optimizer.final_confirmation)
        self.assertTrue(np.isfinite(result.fun))
        self.assertEqual(result.evaluations, problem.evaluations)

    def test_normalized_sparse_model_does_not_select_full_quadratic_dictionary(self):
        problem = get_evox_benchmark("ackley", dimension=10)
        optimizer = XDESindy(objective=problem, bounds=problem.bounds, population_size=10, max_evaluations=40, surrogate_start=10, real_batch_size=4, n_ensemble_models=4, candidate_pool_multiplier=2, random_state=5)
        optimizer.minimize()
        self.assertLess(len(optimizer.surrogate.selected_terms()), 40)
        self.assertTrue(optimizer.surrogate.normalized)

    def test_final_confirmation_is_refit_and_marked_in_candidate_ledger(self):
        problem = get_evox_benchmark("ackley", dimension=4)
        optimizer = XDESindy(objective=problem, bounds=problem.bounds, population_size=6, max_evaluations=28, surrogate_start=6, real_batch_size=3, n_ensemble_models=3, candidate_pool_multiplier=3, random_state=11)
        result = optimizer.minimize()
        self.assertTrue(optimizer.surrogate.fitted)
        self.assertEqual(len(optimizer.surrogate.training_y), len(optimizer.archive_y))
        self.assertTrue(np.allclose(optimizer.surrogate.training_y, optimizer.archive_y))
        confirmed = [row for row in optimizer.candidate_archive if row.get("true_evaluated")]
        self.assertGreaterEqual(len(confirmed), 1)
        self.assertTrue(any(row.get("final_confirmation") for row in confirmed))
        proxy_rows = [row for row in optimizer.candidate_archive if row.get("surrogate_ready")]
        self.assertTrue(proxy_rows)
        self.assertTrue(all(row.get("proxy_evaluated") for row in proxy_rows))
        true_rows = [row for row in optimizer.candidate_archive if row.get("true_evaluated")]
        self.assertEqual(len(true_rows), len(optimizer.archive_y) - optimizer.population_size)
        self.assertTrue(np.isfinite(result.fun))

    def test_screening_reduces_the_target_library_for_high_dimension(self):
        problem = get_evox_benchmark("ackley", dimension=12)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=8,
            max_evaluations=24,
            surrogate_start=8,
            real_batch_size=2,
            n_ensemble_models=2,
            candidate_pool_multiplier=2,
            max_active_variables=4,
            random_state=17,
        )
        optimizer.minimize()
        self.assertIsNotNone(optimizer.library.active_features)
        self.assertLessEqual(len(optimizer.library.active_features), 4)

    def test_real_batch_contains_exploitation_gain_and_uncertainty_choices(self):
        problem = get_evox_benchmark("ackley", dimension=4)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=4,
            max_evaluations=8,
            real_batch_size=3,
            candidate_pool_multiplier=2,
            random_state=19,
        )
        pool = {
            "x": np.zeros((5, 4), dtype=float),
            "acquisition": np.array([0.0, 1.0, 2.0, 3.0, 4.0]),
            "predicted_gain": np.array([0.0, 0.0, 0.0, 10.0, 0.0]),
            "uncertainty": np.array([0.0, 0.0, 10.0, 0.0, 0.0]),
            "distance": np.zeros(5),
        }
        selected, _ = optimizer._select_real_indices(pool, remaining=3)
        self.assertEqual(set(selected.tolist()), {0, 2, 3})

    def test_screening_keeps_all_main_effects_but_limits_nonlinear_terms(self):
        library = PolynomialLibrary(
            degree=2,
            include_sine=True,
            include_cosine=True,
            feature_names=["z0", "z1", "z2", "z3"],
            active_features=[0, 1],
            interaction_pairs=[(0, 1)],
            include_all_main_effects=True,
        )
        library.transform(np.zeros((3, 4)))
        self.assertIn("z3", library.names)
        self.assertIn("z3^2", library.names)
        self.assertIn("z0*z1", library.names)
        self.assertNotIn("z0*z2", library.names)
        self.assertNotIn("sin(1*pi*z3)", library.names)

    def test_initial_design_reaches_surrogate_start_before_candidate_generation(self):
        problem = get_evox_benchmark("ackley", dimension=4)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=4,
            max_evaluations=14,
            surrogate_start=8,
            real_batch_size=2,
            n_ensemble_models=2,
            candidate_pool_multiplier=2,
            random_state=23,
        )
        optimizer.minimize()
        self.assertGreaterEqual(optimizer.initial_design_size, 8)
        proxy_rows = [row for row in optimizer.candidate_archive if row.get("surrogate_ready")]
        self.assertTrue(proxy_rows)
        self.assertTrue(all(row.get("proxy_evaluated") for row in proxy_rows))

    def test_constraint_state_is_consumed_by_the_improvement_surrogate(self):
        problem = get_evox_benchmark("ackley", dimension=4)

        def constraint(point):
            return np.asarray([point[0] - 20.0])

        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            constraint=constraint,
            population_size=6,
            max_evaluations=24,
            surrogate_start=6,
            real_batch_size=2,
            n_ensemble_models=2,
            candidate_pool_multiplier=2,
            random_state=29,
        )
        result = optimizer.minimize()
        self.assertTrue(np.isfinite(result.fun))
        self.assertIn("feasible_ratio", optimizer.state_names)
        self.assertIn("feasible_ratio", optimizer.improvement_library.feature_names)

    def test_robust_affine_target_transform_preserves_a_quadratic_formula(self):
        rng = np.random.default_rng(31)
        x = rng.uniform(-1.0, 1.0, size=(80, 4))
        y = np.sum(x ** 2, axis=1)
        library = PolynomialLibrary(
            degree=2,
            feature_names=["z0", "z1", "z2", "z3"],
            bounds=[(-1.0, 1.0)] * 4,
            include_interactions=False,
            include_sine=False,
            include_cosine=False,
            include_all_main_effects=True,
        )
        from algorithms.xde_sindy.surrogate import EnsembleSparseRegressor
        model = EnsembleSparseRegressor(
            library=library,
            n_models=8,
            threshold=0.01,
            max_terms=8,
            target_transform="robust_affine",
            random_state=37,
        )
        model.fit(x, y)
        query = rng.uniform(-1.0, 1.0, size=(100, 4))
        prediction, _ = model.predict_with_uncertainty(query)
        self.assertEqual(model.target_transform_name, "robust_affine")
        self.assertLess(float(np.sqrt(np.mean((prediction - np.sum(query ** 2, axis=1)) ** 2))), 0.15)

    def test_hierarchical_additive_backbone_recovers_a_dense_30d_quadratic(self):
        rng = np.random.default_rng(39)
        dimension = 30
        shift = np.linspace(-0.25, 0.25, dimension)
        x = rng.uniform(-1.0, 1.0, size=(180, dimension))
        y = np.sum((x - shift) ** 2, axis=1)
        library = PolynomialLibrary(
            degree=2,
            feature_names=[f"z{i}" for i in range(dimension)],
            bounds=[(-1.0, 1.0)] * dimension,
            include_interactions=False,
            include_all_main_effects=True,
        )
        from algorithms.xde_sindy.surrogate import EnsembleSparseRegressor
        model = EnsembleSparseRegressor(
            library=library,
            n_models=4,
            threshold=0.01,
            max_terms=32,
            hierarchical_additive_backbone=True,
            local_correction=False,
            random_state=40,
        )

        model.fit(x, y)
        query = rng.uniform(-1.0, 1.0, size=(120, dimension))
        prediction, _ = model.predict_with_uncertainty(query)
        rmse = float(np.sqrt(np.mean(
            (prediction - np.sum((query - shift) ** 2, axis=1)) ** 2
        )))
        audit = model.selection_audit()

        self.assertLess(rmse, 0.30)
        self.assertGreaterEqual(len(model.selected_terms()), 55)
        self.assertTrue(audit["hierarchical_additive_backbone"])
        self.assertIn(
            "main-effect groups",
            audit["selection_rule"]["algorithm"],
        )

    def test_adaptive_white_box_structure_selection_audits_both_candidates(self):
        rng = np.random.default_rng(42)
        dimension = 12
        x = rng.uniform(-1.0, 1.0, size=(100, dimension))
        y = np.sum(x * x, axis=1) + 0.4 * x[:, 0] * x[:, 1]
        library = PolynomialLibrary(
            degree=2,
            feature_names=[f"z{i}" for i in range(dimension)],
            bounds=[(-1.0, 1.0)] * dimension,
            include_interactions=True,
            include_all_main_effects=True,
        )
        from algorithms.xde_sindy.surrogate import EnsembleSparseRegressor
        model = EnsembleSparseRegressor(
            library=library,
            n_models=4,
            threshold=0.01,
            max_terms=16,
            hierarchical_additive_backbone=True,
            adaptive_structure_selection=True,
            local_correction=False,
            random_state=44,
        )

        model.fit(x, y)
        audit = model.selection_audit()

        self.assertTrue(audit["adaptive_structure_selection"])
        self.assertTrue(all(
            set(record["structure_candidates"]) == {
                "hierarchical_additive_backbone",
                "standard_sparse_dictionary",
            }
            for record in audit["ensemble_models"]
        ))
        self.assertTrue(all(
            record["selected_structure"] in record["structure_candidates"]
            for record in audit["ensemble_models"]
        ))

    def test_adaptive_structure_selection_waits_for_four_samples_per_variable(self):
        rng = np.random.default_rng(45)
        dimension = 30
        x = rng.uniform(-1.0, 1.0, size=(80, dimension))
        y = np.sum(x * x, axis=1)
        library = PolynomialLibrary(
            degree=2,
            feature_names=[f"z{i}" for i in range(dimension)],
            bounds=[(-1.0, 1.0)] * dimension,
            include_interactions=False,
            include_all_main_effects=True,
        )
        from algorithms.xde_sindy.surrogate import EnsembleSparseRegressor
        model = EnsembleSparseRegressor(
            library=library,
            n_models=3,
            max_terms=32,
            hierarchical_additive_backbone=True,
            adaptive_structure_selection=True,
            local_correction=False,
            random_state=46,
        )

        model.fit(x, y)
        audit = model.selection_audit()

        self.assertFalse(audit["adaptive_structure_selection_active"])
        self.assertEqual(audit["structure_selection_minimum_samples"], 120)
        self.assertIn(
            "warm-up",
            audit["selection_rule"]["algorithm"],
        )
        self.assertTrue(all(
            record["selected_structure"] == "hierarchical_additive_backbone"
            for record in audit["ensemble_models"]
        ))
        self.assertTrue(all(
            len(record["selected_main_effect_groups"]) == dimension
            for record in audit["ensemble_models"]
        ))
        self.assertTrue(all(
            record["main_effect_group_scoring"] == "marginal_standardized_correlation"
            for record in audit["ensemble_models"]
        ))

    def test_high_dimensional_warmup_backbone_keeps_every_main_effect_group(self):
        rng = np.random.default_rng(47)
        dimension = 100
        x = rng.uniform(-1.0, 1.0, size=(180, dimension))
        y = np.sum(x * x, axis=1)
        library = PolynomialLibrary(
            degree=2,
            feature_names=[f"z{i}" for i in range(dimension)],
            bounds=[(-1.0, 1.0)] * dimension,
            include_interactions=False,
            include_all_main_effects=True,
        )
        from algorithms.xde_sindy.surrogate import EnsembleSparseRegressor
        model = EnsembleSparseRegressor(
            library=library,
            n_models=2,
            max_terms=116,
            hierarchical_additive_backbone=True,
            adaptive_structure_selection=True,
            local_correction=False,
            random_state=48,
        )

        model.fit(x, y)
        audit = model.selection_audit()

        self.assertFalse(audit["adaptive_structure_selection_active"])
        self.assertTrue(all(
            len(record["selected_main_effect_groups"]) == dimension
            for record in audit["ensemble_models"]
        ))

    def test_local_residual_correction_is_reported_separately_from_formula(self):
        rng = np.random.default_rng(41)
        x = rng.uniform(-1.0, 1.0, size=(30, 2))
        y = x[:, 0] ** 2 + 0.3 * x[:, 1]
        library = PolynomialLibrary(
            degree=1,
            feature_names=["z0", "z1"],
            bounds=[(-1.0, 1.0)] * 2,
            include_interactions=False,
        )
        from algorithms.xde_sindy.surrogate import EnsembleSparseRegressor
        model = EnsembleSparseRegressor(
            library=library,
            n_models=4,
            max_terms=2,
            local_correction=True,
            random_state=43,
        )
        model.fit(x, y)
        query = x[:2]
        formula = np.mean(model.predict_formula_samples(query), axis=1)
        corrected, _ = model.predict_with_uncertainty(query)
        self.assertTrue(model.local_correction_enabled)
        self.assertTrue(np.any(np.abs(corrected - formula) > 1e-10))
        self.assertIn("local_correction", model.diagnostics())

    def test_rms_distance_matrix_matches_the_direct_white_box_definition(self):
        from algorithms.xde_sindy import _rms_distance_matrix

        rng = np.random.default_rng(47)
        query = rng.normal(size=(11, 30))
        reference = rng.normal(size=(17, 30))
        direct = np.sqrt(np.mean(
            (query[:, None, :] - reference[None, :, :]) ** 2,
            axis=2,
        ))

        optimized = _rms_distance_matrix(query, reference)

        self.assertTrue(np.allclose(optimized, direct, atol=1e-12, rtol=1e-12))

    def test_ridge_fit_uses_an_equivalent_sample_space_solution_for_wide_models(self):
        from algorithms.xde_sindy import _ridge_fit
        from unittest.mock import patch

        rng = np.random.default_rng(48)
        design = rng.normal(size=(15, 80))
        target = rng.normal(size=15)
        alpha = 1e-3
        expected = np.linalg.solve(
            design.T @ design + alpha * np.eye(design.shape[1]),
            design.T @ target,
        )
        original_solve = np.linalg.solve
        solved_shapes = []

        def recording_solve(matrix, right_hand_side):
            solved_shapes.append(matrix.shape)
            return original_solve(matrix, right_hand_side)

        with patch("numpy.linalg.solve", side_effect=recording_solve):
            actual = _ridge_fit(design, target, alpha)

        self.assertTrue(np.allclose(actual, expected, atol=1e-8, rtol=1e-8))
        self.assertEqual(solved_shapes, [(15, 15)])

    def test_in_sample_error_measures_the_sparse_formula_without_self_correction(self):
        rng = np.random.default_rng(49)
        x = rng.uniform(-1.0, 1.0, size=(40, 3))
        y = x[:, 0] ** 2 + 0.5 * x[:, 1] + 0.1 * np.sin(5.0 * x[:, 2])
        library = PolynomialLibrary(
            degree=1,
            feature_names=["z0", "z1", "z2"],
            bounds=[(-1.0, 1.0)] * 3,
            include_interactions=False,
        )
        from algorithms.xde_sindy.surrogate import EnsembleSparseRegressor
        model = EnsembleSparseRegressor(
            library=library,
            n_models=4,
            max_terms=3,
            local_correction=True,
            random_state=51,
        )

        model.fit(x, y)
        formula = np.mean(model.predict_formula_samples(x), axis=1)
        formula_rmse = float(np.sqrt(np.mean((formula - y) ** 2)))

        self.assertAlmostEqual(model.in_sample_error, formula_rmse, places=12)

    def test_explanation_translates_terms_into_semantic_and_physical_labels(self):
        problem = get_evox_benchmark("ackley", dimension=2)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            variable_labels=["temperature", "pressure"],
            variable_units=["K", "MPa"],
            variable_descriptions=["reaction temperature", "inlet pressure"],
            population_size=4,
            max_evaluations=14,
            surrogate_start=4,
            real_batch_size=2,
            n_ensemble_models=2,
            candidate_pool_multiplier=2,
            random_state=53,
        )
        optimizer.minimize()
        explanation = optimizer.explain()

        self.assertIn("formula_text", explanation)
        self.assertIn("variable_semantics", explanation)
        self.assertIn("term_interpretations", explanation["global"]["objective_model"])
        self.assertIn("search_semantics", explanation)
        self.assertIn("temperature", explanation["variable_semantics"][0]["label"])
        self.assertEqual(explanation["variable_semantics"][0]["unit"], "K")
        self.assertIn("bound-normalized", explanation["interpretation_scope"])
        term_types = {
            item["type"] for item in explanation["global"]["objective_model"]["term_interpretations"]
        }
        self.assertIn("square", term_types)
        square_terms = [
            item for item in explanation["global"]["objective_model"]["term_interpretations"]
            if item["type"] == "square"
        ]
        self.assertTrue(any("curvature" in item["interpretation"].lower() for item in square_terms))
        self.assertIn("Differential scaling factor", explanation["search_semantics"]["F"]["meaning"])

    def test_surrogate_exposes_a_white_box_selection_audit(self):
        rng = np.random.default_rng(61)
        x = rng.uniform(-1.0, 1.0, size=(24, 3))
        y = 1.5 + 2.0 * x[:, 0] ** 2 - 0.7 * x[:, 1]
        library = PolynomialLibrary(
            degree=2,
            feature_names=["z0", "z1", "z2"],
            bounds=[(-1.0, 1.0)] * 3,
            include_interactions=False,
            include_sine=False,
            include_cosine=False,
            include_all_main_effects=True,
        )
        from algorithms.xde_sindy.surrogate import EnsembleSparseRegressor
        model = EnsembleSparseRegressor(
            library=library,
            n_models=4,
            threshold=0.01,
            max_terms=4,
            random_state=67,
        )
        model.fit(x, y)
        audit = model.selection_audit()

        self.assertIn("dictionary_terms", audit)
        self.assertIn("dictionary_definition", audit)
        self.assertIn("selection_rule", audit)
        self.assertIn("ensemble_models", audit)
        self.assertIn("final_stable_terms", audit)
        self.assertIn("uncertainty_rule", audit)
        self.assertIn("local_correction_rule", audit["uncertainty_rule"])
        self.assertEqual(len(audit["ensemble_models"]), 4)
        self.assertTrue(all("selection_path" in item for item in audit["ensemble_models"]))
        self.assertTrue(all("stop_reason" in item for item in audit["ensemble_models"]))
        self.assertTrue(any(item["selected"] for item in audit["final_stable_terms"]))

    def test_explanation_contains_the_full_white_box_surrogate_decision_chain(self):
        problem = get_evox_benchmark("ackley", dimension=3)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=4,
            max_evaluations=14,
            surrogate_start=4,
            real_batch_size=2,
            n_ensemble_models=3,
            candidate_pool_multiplier=2,
            random_state=71,
        )
        optimizer.minimize()
        explanation = optimizer.explain()
        objective_model = explanation["global"]["objective_model"]

        self.assertEqual(optimizer.variable_units, ["", "", ""])
        self.assertIn("selection_audit", objective_model)
        audit = objective_model["selection_audit"]
        self.assertIn("dictionary_definition", audit)
        self.assertIn("selection_rule", audit)
        self.assertIn("ensemble_models", audit)
        self.assertIn("stability_rule", audit)
        self.assertIn("uncertainty_rule", audit)
        self.assertIn("surrogate_decision_audit", explanation)
        decision_audit = explanation["surrogate_decision_audit"]
        self.assertIn("candidate_prediction", decision_audit)
        self.assertIn("real_evaluation_selection", decision_audit)
        self.assertIn("final_confirmation", decision_audit)
        self.assertIn("acquisition_formula", decision_audit["candidate_prediction"])
        self.assertIn("explicit_quota", decision_audit["real_evaluation_selection"])
        self.assertTrue(decision_audit["real_evaluation_selection"]["selection_records"])
        self.assertIn("screening_audit", explanation["screening"])
        self.assertIn("selection_audit", explanation["global"]["improvement_model"])
        self.assertIn("F_selection_audit", explanation["policy"])
        self.assertIn("CR_selection_audit", explanation["policy"])
        strategy_rule = explanation["policy"]["de_strategy_selection_rule"]
        self.assertIn("realized true-evaluation gains", strategy_rule)
        self.assertNotIn("every DE strategy", strategy_rule)
        self.assertTrue(
            objective_model["selection_audit"]["hierarchical_additive_backbone"]
        )

    def test_xde_de_generation_uses_external_archive_and_adapts_strategy_probabilities(self):
        problem = get_evox_benchmark("ackley", dimension=4)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=6,
            max_evaluations=20,
            surrogate_start=6,
            real_batch_size=2,
            n_ensemble_models=2,
            candidate_pool_multiplier=2,
            random_state=97,
        )
        population = optimizer._sample_population()
        population_values = np.asarray([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        state = np.zeros(4)
        optimizer.de_archive_x = [np.full(4, 0.25), np.full(4, -0.25)]
        pool = optimizer._generate_candidate_pool(
            population, population_values, 0.65, 0.8, state
        )
        self.assertIn("archive_used", pool)
        self.assertTrue(any(pool["archive_used"]))
        self.assertIn("strategy_probabilities", pool)
        self.assertEqual(len(pool["strategy_probabilities"]), len(pool["x"]))
        old_probabilities = optimizer.de_strategy_probabilities.copy()
        optimizer.minimize()
        self.assertTrue(np.isclose(np.sum(optimizer.de_strategy_probabilities), 1.0))
        self.assertTrue(np.all(optimizer.de_strategy_probabilities >= 0.05))
        self.assertTrue(optimizer.de_strategy_update_log)
        self.assertEqual(old_probabilities.shape, optimizer.de_strategy_probabilities.shape)

    def test_improvement_policy_probes_only_the_empirical_strategy_arm(self):
        problem = get_evox_benchmark("ackley", dimension=4)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=6,
            max_evaluations=34,
            surrogate_start=6,
            real_batch_size=2,
            n_ensemble_models=2,
            candidate_pool_multiplier=2,
            surrogate_refit_interval=1,
            random_state=101,
        )
        optimizer.minimize()
        policy = optimizer.explain()["policy"]

        self.assertEqual(
            set(policy["de_strategy_names"]),
            {
                "current-to-pbest/1",
                "rand/1",
                "best/1",
                "gaussian-local",
            },
        )
        audits = policy["de_strategy_evaluation"]
        self.assertTrue(audits)
        self.assertTrue(
            all(
                len(record["strategy_scores"]) == 1
                and str(record["selected_strategy"]) in record["strategy_scores"]
                for record in audits
                if record["model_ready"] and not record.get("probe_reused", False)
            )
        )
        self.assertTrue(all(record["selected_strategy"] in {1, 2, 3, 4} for record in audits))

    def test_reliable_improvement_policy_executes_only_the_empirical_strategy_arm(self):
        problem = get_evox_benchmark("ackley", dimension=4)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=6,
            max_evaluations=24,
            real_batch_size=2,
            n_ensemble_models=3,
            candidate_pool_multiplier=2,
            min_improvement_validation_samples=12,
            random_state=102,
        )
        rng = np.random.default_rng(103)
        feature_count = len(optimizer.improvement_library.feature_names)
        features = rng.normal(size=(80, feature_count))
        gains = 1.2 * features[:, 0] - 0.4 * features[:, 3]
        optimizer.improvement_model.fit(features, gains)
        optimizer.improvement_model.quality_score = 0.95
        optimizer.improvement_validation_records = [
            {"predicted_gain": float(value), "actual_gain": float(0.95 * value)}
            for value in np.linspace(-6.0, 6.0, 16)
            if abs(value) > 0.5
        ]
        optimizer.de_strategy_probabilities = np.array([0.10, 0.70, 0.10, 0.10])
        population = optimizer._sample_population()
        values = np.sum(population * population, axis=1)

        optimizer._select_policy_by_improvement(
            population,
            values,
            np.zeros(len(optimizer.state_names)),
            fallback_f=0.65,
            fallback_cr=0.80,
        )

        audit = optimizer.de_strategy_policy_evaluation[-1]
        self.assertTrue(audit["model_ready"])
        self.assertEqual(audit["selected_strategy"], 2)
        self.assertEqual(set(audit["strategy_scores"]), {"2"})

    def test_policy_selected_strategy_is_forced_into_next_candidate_pool(self):
        problem = get_evox_benchmark("ackley", dimension=4)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=6,
            max_evaluations=20,
            surrogate_start=6,
            real_batch_size=2,
            n_ensemble_models=2,
            candidate_pool_multiplier=2,
            random_state=103,
        )
        population = optimizer._sample_population()
        values = np.arange(1.0, 7.0)
        pool = optimizer._generate_candidate_pool(
            population,
            values,
            0.65,
            0.8,
            np.zeros(4),
            strategy_override=3,
        )

        self.assertIn("policy_strategy", pool)
        self.assertEqual(pool["policy_strategy"], 3)
        self.assertTrue(np.any(pool["policy_strategy_forced"]))
        forced = np.asarray(pool["policy_strategy_forced"], dtype=bool)
        self.assertTrue(np.all(pool["strategy"][forced] == 3))

    def test_explanation_uses_runtime_strategy_probabilities_and_policy_audit(self):
        problem = get_evox_benchmark("ackley", dimension=3)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=5,
            max_evaluations=30,
            surrogate_start=5,
            real_batch_size=2,
            n_ensemble_models=2,
            candidate_pool_multiplier=2,
            surrogate_refit_interval=1,
            random_state=107,
        )
        optimizer.minimize()
        explanation = optimizer.explain()
        generation = explanation["surrogate_decision_audit"]["candidate_generation"]
        probabilities = explanation["policy"]["de_strategy_probabilities"]

        self.assertEqual(generation["strategy_probabilities"], probabilities)
        self.assertIn("policy_strategy_rule", generation)
        self.assertIn("de_strategy_selected", explanation["policy"]["last_observation"])
        self.assertIn("de_strategy_successful", explanation["policy"])

    def test_explanation_does_not_take_the_mean_of_empty_trust_records(self):
        problem = get_evox_benchmark("ackley", dimension=2)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=4,
            max_evaluations=5,
            surrogate_start=5,
            real_batch_size=1,
            n_ensemble_models=2,
            random_state=109,
        )
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            optimizer.minimize()
            optimizer.explain()
        runtime_warnings = [
            item for item in captured
            if issubclass(item.category, RuntimeWarning)
            and "Mean of empty slice" in str(item.message)
        ]
        self.assertFalse(runtime_warnings)

    def test_improvement_predictions_are_calibrated_before_decision(self):
        problem = get_evox_benchmark("ackley", dimension=3)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=5,
            max_evaluations=20,
            random_state=113,
        )
        optimizer.improvement_archive_y = [-10.0, -2.0, 0.0, 3.0, 12.0]

        calibrated, audit = optimizer._calibrate_improvement_predictions(
            np.asarray([-1.0e9, 1.0e9])
        )

        self.assertTrue(np.all(np.isfinite(calibrated)))
        self.assertLess(calibrated[0], calibrated[1])
        self.assertTrue(audit["clipped"])
        self.assertLessEqual(calibrated[0], audit["upper"])
        self.assertGreaterEqual(calibrated[1], audit["lower"])

    def test_strategy_audit_separates_model_and_empirical_evidence(self):
        problem = get_evox_benchmark("ackley", dimension=4)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=6,
            max_evaluations=34,
            surrogate_start=6,
            real_batch_size=2,
            n_ensemble_models=2,
            candidate_pool_multiplier=2,
            surrogate_refit_interval=1,
            random_state=127,
        )
        optimizer.minimize()
        evaluations = optimizer.explain()["policy"]["de_strategy_evaluation"]

        self.assertTrue(evaluations)
        self.assertTrue(
            all(
                "strategy_model_scores" in record
                and "strategy_empirical_scores" in record
                and "strategy_blended_scores" in record
                for record in evaluations
                if record["model_ready"]
            )
        )

    def test_policy_training_archive_contains_only_successful_true_offspring(self):
        problem = get_evox_benchmark("ackley", dimension=4)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=6,
            max_evaluations=34,
            surrogate_start=6,
            real_batch_size=2,
            n_ensemble_models=2,
            candidate_pool_multiplier=2,
            surrogate_refit_interval=1,
            random_state=131,
        )
        optimizer.minimize()

        self.assertEqual(
            len(optimizer.policy_feedback_archive),
            len(optimizer.policy_f_archive),
        )
        self.assertTrue(optimizer.policy_feedback_archive)
        self.assertTrue(
            all(
                item["true_evaluated"]
                and item["actual_improvement"] > 0.0
                for item in optimizer.policy_feedback_archive
            )
        )

    def test_policy_probe_count_limits_virtual_strategy_evaluation_work(self):
        problem = get_evox_benchmark("ackley", dimension=5)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=12,
            max_evaluations=42,
            surrogate_start=12,
            real_batch_size=2,
            n_ensemble_models=2,
            candidate_pool_multiplier=2,
            surrogate_refit_interval=1,
            de_policy_probe_count=4,
            min_improvement_validation_samples=4,
            random_state=137,
        )
        rng = np.random.default_rng(139)
        feature_count = len(optimizer.improvement_library.feature_names)
        features = rng.normal(size=(80, feature_count))
        gains = features[:, 0] - 0.2 * features[:, 4]
        optimizer.improvement_model.fit(features, gains)
        optimizer.improvement_model.quality_score = 0.95
        optimizer.improvement_validation_records = [
            {"predicted_gain": float(value), "actual_gain": float(0.95 * value)}
            for value in np.linspace(-5.0, 5.0, 12)
            if abs(value) > 0.5
        ]
        population = optimizer._sample_population()
        values = np.sum(population * population, axis=1)

        optimizer._select_policy_by_improvement(
            population,
            values,
            np.zeros(len(optimizer.state_names)),
            fallback_f=0.65,
            fallback_cr=0.80,
        )
        record = optimizer.de_strategy_policy_evaluation[-1]

        self.assertTrue(record["model_ready"])
        self.assertLessEqual(record["probe_count"], 4)


    def test_gaussian_local_step_uses_population_scale_not_full_bounds(self):
        problem = get_evox_benchmark("ackley", dimension=4)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=8,
            max_evaluations=16,
            real_batch_size=2,
            candidate_pool_multiplier=3,
            random_state=149,
        )
        population = np.zeros((8, 4), dtype=float)
        population += optimizer.rng.normal(0.0, 0.4, size=population.shape)
        values = np.sum(population * population, axis=1)
        optimizer.elite_x = population[int(np.argmin(values))].copy()
        optimizer.elite_value = float(np.min(values))
        optimizer.elite_violation = 0.0
        state = np.asarray([0.05, 0.0, 0.2, 0.1], dtype=float)
        pool = optimizer._generate_candidate_pool(
            population, values, 0.5, 0.9, state, record=False
        )
        local_mask = pool["strategy"] == 4
        self.assertTrue(np.any(local_mask))
        span = problem.bounds[:, 1] - problem.bounds[:, 0]
        deviations = np.max(np.abs(pool["x"][local_mask] - optimizer.elite_x) / span, axis=1)
        self.assertTrue(np.all(deviations < 0.08))

    def test_local_correction_is_gated_for_distant_high_dimension_queries(self):
        rng = np.random.default_rng(151)
        x = rng.uniform(-0.2, 0.2, size=(40, 12))
        y = np.sum(x * x, axis=1)
        library = PolynomialLibrary(
            degree=2,
            feature_names=[f"z{index}" for index in range(12)],
            bounds=[(-1.0, 1.0)] * 12,
            include_interactions=False,
            include_all_main_effects=True,
        )
        from algorithms.xde_sindy.surrogate import EnsembleSparseRegressor
        model = EnsembleSparseRegressor(
            library=library,
            n_models=3,
            max_terms=8,
            local_correction=True,
            random_state=153,
        )
        model.fit(x, y)
        far = np.ones((2, 12), dtype=float)
        formula = np.mean(model.predict_formula_samples(far), axis=1)
        corrected, _ = model.predict_with_uncertainty(far)
        self.assertTrue(np.max(np.abs(corrected - formula)) < 0.25 * np.max(np.abs(formula) + 1e-8))

    def test_true_trial_can_replace_the_worst_population_member(self):
        problem = get_evox_benchmark("ackley", dimension=3)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=4,
            max_evaluations=12,
            real_batch_size=2,
            random_state=157,
        )
        population = np.asarray(
            [[0.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0], [8.0, 8.0, 8.0]],
            dtype=float,
        )
        values = np.sum(population * population, axis=1)
        violations = np.zeros(4, dtype=float)
        trial = np.asarray([1.0, 1.0, 1.0], dtype=float)
        trial_value = float(np.sum(trial * trial))
        parent_index = 0
        parent_accepted = optimizer._is_better(
            trial_value, 0.0, values[parent_index], violations[parent_index]
        )
        worst_index = optimizer._worst_population_index(values, violations)
        self.assertFalse(parent_accepted)
        self.assertEqual(worst_index, 3)
        self.assertTrue(optimizer._is_better(trial_value, 0.0, values[worst_index], violations[worst_index]))

    def test_sparse_selection_does_not_mask_linear_terms(self):
        rng = np.random.default_rng(221)
        x = rng.uniform(-1.0, 1.0, size=(80, 3))
        y = (x[:, 0] - 0.45) ** 2 + (x[:, 1] + 0.30) ** 2 + 0.25 * x[:, 2]
        library = PolynomialLibrary(
            degree=2,
            feature_names=["z0", "z1", "z2"],
            bounds=[(-1.0, 1.0)] * 3,
            include_interactions=False,
            include_all_main_effects=True,
        )
        from algorithms.xde_sindy.surrogate import EnsembleSparseRegressor
        model = EnsembleSparseRegressor(
            library=library,
            n_models=6,
            max_terms=8,
            threshold=0.01,
            local_correction=False,
            random_state=223,
        )
        model.fit(x, y)
        terms = set(model.selected_terms(min_frequency=0.3))
        self.assertTrue({"z0", "z1"} & terms)
        audit = model.selection_audit()
        self.assertTrue(all(item.get("linear_terms_admitted", False) for item in audit["ensemble_models"]))
        self.assertTrue(all(item.get("square_first") is False for item in audit["ensemble_models"]))
        self.assertIn("hierarchy", audit["selection_rule"])

    def test_trust_region_candidate_stays_inside_population_ellipsoid(self):
        rng = np.random.default_rng(227)
        center = np.array([0.55, 0.50, 0.60])
        x = np.clip(center + rng.normal(0.0, 0.04, size=(48, 3)), -1.0, 1.0)
        y = np.sum(x * x, axis=1)
        library = PolynomialLibrary(
            degree=2,
            feature_names=["z0", "z1", "z2"],
            bounds=[(-1.0, 1.0)] * 3,
            include_interactions=False,
            include_all_main_effects=True,
        )
        from algorithms.xde_sindy.surrogate import EnsembleSparseRegressor
        model = EnsembleSparseRegressor(
            library=library,
            n_models=5,
            max_terms=8,
            threshold=0.01,
            local_correction=False,
            random_state=229,
        )
        model.fit(x, y)
        elite = x[int(np.argmin(y))].copy()
        report = model.trust_region_acquisition(elite, x, uncertainty=0.01)
        self.assertIn(report["step_type"], {
            "interior_newton",
            "boundary_truncated_newton",
            "cauchy_point",
            "stationary_at_center",
        })
        z = np.asarray(report["z"], dtype=float)
        z_center = np.asarray(report["center_z"], dtype=float)
        radii = np.asarray(report["radii"], dtype=float)
        mahalanobis = float(np.sqrt(np.sum(((z - z_center) / radii) ** 2)))
        self.assertLessEqual(mahalanobis, 1.0 + 1e-6)
        self.assertGreater(float(np.linalg.norm(np.asarray(report["x"], dtype=float))), 0.25)
        self.assertTrue(report["unconstrained_rejected"] or report.get("unconstrained_inside_ellipsoid") is False)

    def test_candidate_pool_does_not_inject_origin_shortcut(self):
        problem = get_evox_benchmark("ackley", dimension=3)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=6,
            max_evaluations=18,
            real_batch_size=3,
            n_ensemble_models=3,
            candidate_pool_multiplier=2,
            random_state=231,
        )
        rng = np.random.default_rng(233)
        center = np.array([42.0, 38.0, 45.0])
        x = center + rng.normal(0.0, 1.5, size=(24, 3))
        y = np.sum(x * x, axis=1)
        optimizer.archive_x = [row.copy() for row in x]
        optimizer.archive_y = [float(value) for value in y]
        optimizer.surrogate.fit(x, y)
        optimizer.elite_x = x[int(np.argmin(y))].copy()
        optimizer.elite_value = float(np.min(y))
        population = x[:6].copy()
        values = y[:6].copy()
        pool = optimizer._generate_candidate_pool(
            population, values, 0.5, 0.9, np.zeros(4), record=False
        )
        norms = np.linalg.norm(np.asarray(pool["x"], dtype=float), axis=1)
        self.assertGreater(float(np.min(norms)), 8.0)
        if np.any(pool["trust_region_candidate"]):
            tr_point = pool["x"][np.asarray(pool["trust_region_candidate"], dtype=bool)][0]
            self.assertGreater(float(np.linalg.norm(tr_point)), 8.0)
            self.assertLess(
                float(np.linalg.norm(tr_point - optimizer.elite_x)),
                0.50 * float(np.linalg.norm(optimizer.elite_x)),
            )
        report = optimizer.last_trust_region_report
        if report:
            self.assertTrue(report.get("unconstrained_rejected", True))

    def test_low_dimensional_sphere_does_not_collapse_in_few_evaluations(self):
        problem = get_evox_benchmark("ackley", dimension=5)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=8,
            max_evaluations=24,
            surrogate_start=8,
            real_batch_size=3,
            n_ensemble_models=3,
            candidate_pool_multiplier=3,
            random_state=237,
        )
        result = optimizer.minimize()
        self.assertGreater(result.fun, 1e-8)
        self.assertGreater(float(np.linalg.norm(result.x)), 1e-3)
        report = optimizer.last_trust_region_report or {}
        if report.get("unconstrained_z") is not None:
            unconstrained = np.asarray(report["unconstrained_z"], dtype=float)
            if float(np.linalg.norm(unconstrained)) < 0.05:
                self.assertTrue(report.get("unconstrained_rejected", False))

    def test_policy_probe_is_reused_inside_the_refresh_interval(self):
        problem = get_evox_benchmark("ackley", dimension=4)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=6,
            max_evaluations=42,
            surrogate_start=6,
            real_batch_size=2,
            surrogate_refit_interval=1,
            n_ensemble_models=2,
            candidate_pool_multiplier=2,
            de_policy_update_interval=4,
            min_improvement_validation_samples=4,
            random_state=241,
        )
        rng = np.random.default_rng(243)
        feature_count = len(optimizer.improvement_library.feature_names)
        features = rng.normal(size=(80, feature_count))
        gains = features[:, 0] - 0.3 * features[:, 3]
        optimizer.improvement_model.fit(features, gains)
        optimizer.improvement_model.quality_score = 0.95
        optimizer.improvement_validation_records = [
            {"predicted_gain": float(value), "actual_gain": float(0.95 * value)}
            for value in np.linspace(-5.0, 5.0, 12)
            if abs(value) > 0.5
        ]
        population = optimizer._sample_population()
        values = np.sum(population * population, axis=1)
        state = np.zeros(len(optimizer.state_names))

        _, _, refreshed = optimizer._select_policy_by_improvement(
            population, values, state, fallback_f=0.65, fallback_cr=0.80
        )
        optimizer.history.append({"generation": 0.0})
        _, _, reused = optimizer._select_policy_by_improvement(
            population, values, state, fallback_f=0.65, fallback_cr=0.80
        )

        self.assertEqual(refreshed["policy_probe_refreshed"], 1.0)
        self.assertEqual(refreshed["policy_probe_reused"], 0.0)
        self.assertEqual(reused["policy_probe_refreshed"], 0.0)
        self.assertEqual(reused["policy_probe_reused"], 1.0)

    def test_high_dimensional_pool_keeps_global_de_candidates(self):
        problem = get_evox_benchmark("ackley", dimension=30)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=12,
            max_evaluations=36,
            real_batch_size=3,
            candidate_pool_multiplier=3,
            block_mutation_size=12,
            de_global_candidate_fraction=0.35,
            random_state=251,
        )
        population = optimizer._sample_population()
        values = np.sum(population * population, axis=1)

        pool = optimizer._generate_candidate_pool(
            population, values, 0.65, 0.80, np.zeros(4), record=False
        )

        global_mask = np.asarray(pool["global_candidate"], dtype=bool)
        self.assertGreaterEqual(int(np.sum(global_mask)), 1)
        self.assertTrue(np.all(np.asarray(pool["block_id"])[global_mask] == -1))
        self.assertTrue(
            np.all(np.asarray(pool["block_dimension_count"])[global_mask] == problem.dimension)
        )
        self.assertTrue(
            np.all(np.asarray(pool["mutated_dimension_count"])[global_mask] == problem.dimension)
        )
        self.assertTrue(np.any(~global_mask))

    def test_real_batch_reserves_a_slot_for_the_global_de_champion(self):
        problem = get_evox_benchmark("ackley", dimension=4)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=4,
            max_evaluations=8,
            real_batch_size=3,
            random_state=257,
        )
        pool = {
            "x": np.zeros((5, 4), dtype=float),
            "acquisition": np.array([0.0, 1.0, 2.0, 3.0, 4.0]),
            "predicted": np.array([0.0, 1.0, 2.0, 3.0, 4.0]),
            "formula_predicted": np.array([0.0, 1.0, 2.0, 3.0, 4.0]),
            "predicted_gain": np.array([0.0, 0.0, 0.0, 12.0, 0.0]),
            "parent_predicted_gain": np.array([0.0, 0.0, 0.0, 2.0, 20.0]),
            "global_candidate": np.array([False, False, False, False, True]),
            "uncertainty": np.array([0.0, 0.0, 10.0, 0.0, 0.0]),
            "distance": np.zeros(5),
        }

        selected, audit = optimizer._select_real_indices(pool, remaining=3)

        self.assertEqual(set(selected.tolist()), {0, 2, 4})
        self.assertEqual(audit["forced_global_champion"], 1.0)

    def test_trust_region_scale_uses_real_agreement_feedback(self):
        problem = get_evox_benchmark("ackley", dimension=5)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=6,
            max_evaluations=18,
            random_state=263,
        )
        initial = optimizer.trust_region_scale

        success = optimizer._update_trust_region_scale(
            predicted_gain=10.0,
            actual_gain=8.0,
        )
        expanded = optimizer.trust_region_scale
        failure = optimizer._update_trust_region_scale(
            predicted_gain=10.0,
            actual_gain=-1.0,
        )

        self.assertGreater(expanded, initial)
        self.assertLess(optimizer.trust_region_scale, expanded)
        self.assertEqual(success["action"], "expand")
        self.assertEqual(failure["action"], "contract")
        self.assertAlmostEqual(success["agreement_ratio"], 0.8)

    def test_candidate_ledger_stores_vectors_only_after_true_evaluation(self):
        problem = get_evox_benchmark("ackley", dimension=8)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=6,
            max_evaluations=18,
            candidate_pool_multiplier=2,
            random_state=269,
        )
        population = optimizer._sample_population()
        values = np.sum(population * population, axis=1)
        pool = optimizer._generate_candidate_pool(
            population, values, 0.60, 0.80, np.zeros(4), record=True
        )

        self.assertTrue(all("x" not in row for row in optimizer.candidate_archive))
        optimizer._mark_candidate_evaluated(
            pool,
            candidate_index=0,
            value=float(values[0]),
            violation=0.0,
            improvement=0.0,
        )
        evaluated = optimizer.candidate_archive[int(pool["ledger_indices"][0])]
        self.assertEqual(len(evaluated["x"]), problem.dimension)

    def test_candidate_audit_retention_is_bounded_and_keeps_total_count(self):
        problem = get_evox_benchmark("ackley", dimension=4)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=4,
            max_evaluations=20,
            candidate_pool_multiplier=3,
            max_candidate_audit_records=12,
            random_state=271,
        )
        population = optimizer._sample_population()
        values = np.sum(population * population, axis=1)

        for _ in range(3):
            pool = optimizer._generate_candidate_pool(
                population, values, 0.60, 0.80, np.zeros(4), record=True
            )

        self.assertEqual(optimizer.candidate_archive_total_count, 36)
        self.assertEqual(len(optimizer.candidate_archive), 12)
        self.assertEqual(optimizer.candidate_archive_dropped_count, 24)

        optimizer._mark_candidate_evaluated(
            pool,
            candidate_index=0,
            value=float(values[0]),
            violation=0.0,
            improvement=0.0,
        )
        retained = optimizer.candidate_archive[int(pool["ledger_indices"][0])]
        self.assertTrue(retained["true_evaluated"])
        self.assertEqual(len(retained["x"]), problem.dimension)

    def test_policy_probe_skips_the_objective_surrogate_pipeline(self):
        problem = get_evox_benchmark("ackley", dimension=5)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=6,
            max_evaluations=18,
            random_state=271,
        )
        rng = np.random.default_rng(273)
        training_x = rng.uniform(-10.0, 10.0, size=(20, 5))
        training_y = np.sum(training_x * training_x, axis=1)
        optimizer.surrogate.fit(training_x, training_y)

        def forbidden(*args, **kwargs):
            raise AssertionError("objective surrogate must not run during a policy probe")

        optimizer.surrogate.trust_region_acquisition = forbidden
        optimizer.surrogate.predict_formula_samples = forbidden
        optimizer.surrogate.predict_with_details = forbidden
        population = training_x[:6].copy()
        values = training_y[:6].copy()

        pool = optimizer._generate_candidate_pool(
            population,
            values,
            0.65,
            0.80,
            np.zeros(4),
            strategy_override=1,
            count=4,
            record=False,
            probe_mode=True,
        )

        self.assertFalse(pool["objective_proxy_used"])
        self.assertEqual(len(pool["predicted_gain"]), 4)

    def test_white_box_screening_history_is_bounded(self):
        problem = get_evox_benchmark("ackley", dimension=4)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=6,
            max_evaluations=54,
            surrogate_start=6,
            real_batch_size=2,
            surrogate_refit_interval=1,
            n_ensemble_models=2,
            candidate_pool_multiplier=2,
            max_screening_audit_records=4,
            random_state=277,
        )

        optimizer.minimize()
        screening = optimizer.explain()["screening"]

        self.assertGreater(screening["screening_fit_count"], 4)
        self.assertLessEqual(len(screening["screening_audit"]), 4)
        self.assertEqual(screening["screening_audit_retention"], "latest 4 fits")

    def test_high_dimension_uses_dimension_aware_refit_interval(self):
        problem = get_evox_benchmark("ackley", dimension=30)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=10,
            max_evaluations=40,
            surrogate_refit_interval=5,
            random_state=281,
        )

        self.assertEqual(optimizer.surrogate_refit_interval, 5)
        self.assertGreaterEqual(optimizer.effective_surrogate_refit_interval, 10)

    def test_very_high_dimension_uses_a_slower_warmup_refit_schedule(self):
        problem = get_evox_benchmark("ackley", dimension=100)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=10,
            max_evaluations=40,
            surrogate_refit_interval=5,
            random_state=284,
        )

        self.assertGreaterEqual(optimizer.effective_surrogate_refit_interval, 20)
        optimizer.archive_y = [1.0] * 300
        self.assertGreaterEqual(optimizer._current_surrogate_refit_interval(), 20)

    def test_hierarchical_objective_surrogate_reserves_all_main_effect_groups(self):
        problem = get_evox_benchmark("ackley", dimension=100)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=20,
            max_evaluations=60,
            max_surrogate_terms=32,
            max_interaction_terms=12,
            hierarchical_additive_backbone=True,
            random_state=285,
        )

        self.assertGreaterEqual(optimizer.surrogate.max_terms, 112)
        rng = np.random.default_rng(287)
        optimizer.archive_x = [
            point for point in rng.uniform(-100.0, 100.0, size=(60, 100))
        ]
        optimizer.archive_y = [
            float(np.sum(point * point)) for point in optimizer.archive_x
        ]
        optimizer.archive_violation = [0.0] * len(optimizer.archive_y)

        optimizer._fit_models(force=True)

        self.assertGreaterEqual(optimizer.surrogate.max_terms, 112)

    def test_refit_schedule_keeps_fast_updates_during_the_warmup_phase(self):
        problem = get_evox_benchmark("ackley", dimension=30)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=10,
            max_evaluations=700,
            surrogate_refit_interval=5,
            random_state=282,
        )
        optimizer.archive_y = [1.0] * 300
        warmup_interval = optimizer._current_surrogate_refit_interval()
        optimizer.archive_y = [1.0] * 600
        mature_interval = optimizer._current_surrogate_refit_interval()

        self.assertEqual(warmup_interval, 5)
        self.assertGreaterEqual(mature_interval, 10)

    def test_interaction_structure_is_refreshed_less_often_than_coefficients(self):
        problem = get_evox_benchmark("ackley", dimension=6)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=6,
            max_evaluations=42,
            surrogate_start=6,
            real_batch_size=2,
            surrogate_refit_interval=1,
            interaction_screening_interval=3,
            n_ensemble_models=2,
            random_state=283,
        )

        optimizer.minimize()

        self.assertGreater(optimizer.surrogate_fit_count, optimizer.screening_fit_count)
        self.assertEqual(len(optimizer.surrogate.training_y), len(optimizer.archive_y))

    def test_very_high_dimension_does_not_rescreen_interactions_on_every_refit(self):
        problem = get_evox_benchmark("ackley", dimension=100)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=8,
            max_evaluations=24,
            surrogate_start=8,
            real_batch_size=2,
            surrogate_refit_interval=1,
            interaction_screening_interval=3,
            n_ensemble_models=1,
            max_active_variables=6,
            max_interaction_terms=2,
            random_state=289,
        )
        rng = np.random.default_rng(291)
        optimizer.archive_x = [
            point for point in rng.uniform(-100.0, 100.0, size=(16, 100))
        ]
        optimizer.archive_y = [
            float(np.sum(point * point)) for point in optimizer.archive_x
        ]
        optimizer.archive_violation = [0.0] * len(optimizer.archive_y)

        for _ in range(4):
            optimizer._fit_models(force=True)

        self.assertEqual(optimizer.surrogate_fit_count, 4)
        self.assertEqual(optimizer.screening_fit_count, 2)

    def test_trust_region_reports_its_own_predicted_reduction(self):
        rng = np.random.default_rng(293)
        center = np.array([0.45, 0.50, 0.55])
        x = np.clip(center + rng.normal(0.0, 0.08, size=(60, 3)), -1.0, 1.0)
        y = np.sum(x * x, axis=1)
        library = PolynomialLibrary(
            degree=2,
            feature_names=["z0", "z1", "z2"],
            bounds=[(-1.0, 1.0)] * 3,
            include_interactions=False,
            include_all_main_effects=True,
        )
        from algorithms.xde_sindy.surrogate import EnsembleSparseRegressor
        model = EnsembleSparseRegressor(
            library=library,
            n_models=4,
            max_terms=8,
            threshold=0.01,
            local_correction=False,
            random_state=295,
        )
        model.fit(x, y)
        elite = x[int(np.argmin(y))]

        report = model.trust_region_acquisition(elite, x, uncertainty=0.01)

        self.assertIn("center_predicted_formula", report)
        self.assertIn("predicted_reduction", report)
        self.assertAlmostEqual(
            report["predicted_reduction"],
            report["center_predicted_formula"] - report["predicted_formula"],
        )

    def test_trust_region_batches_candidate_and_center_formula_predictions(self):
        from unittest.mock import patch

        rng = np.random.default_rng(297)
        center = np.array([0.45, 0.50, 0.55])
        x = np.clip(center + rng.normal(0.0, 0.08, size=(60, 3)), -1.0, 1.0)
        y = np.sum(x * x, axis=1)
        library = PolynomialLibrary(
            degree=2,
            feature_names=["z0", "z1", "z2"],
            bounds=[(-1.0, 1.0)] * 3,
            include_interactions=False,
            include_all_main_effects=True,
        )
        from algorithms.xde_sindy.surrogate import EnsembleSparseRegressor

        model = EnsembleSparseRegressor(
            library=library,
            n_models=4,
            max_terms=8,
            threshold=0.01,
            local_correction=False,
            random_state=299,
        )
        model.fit(x, y)
        elite = x[int(np.argmin(y))]

        with patch.object(
            model,
            "predict_formula_samples",
            wraps=model.predict_formula_samples,
        ) as predict_formula_samples:
            report = model.trust_region_acquisition(elite, x, uncertainty=0.01)

        self.assertTrue(report["usable"])
        self.assertEqual(predict_formula_samples.call_count, 1)
        query = predict_formula_samples.call_args.args[0]
        self.assertEqual(query.shape, (2, 3))
        np.testing.assert_allclose(query[0], report["x"])
        np.testing.assert_allclose(query[1], elite)

    def test_trust_region_reuses_cached_quadratic_terms_between_acquisitions(self):
        from unittest.mock import patch

        rng = np.random.default_rng(301)
        center = np.array([0.45, 0.50, 0.55])
        x = np.clip(center + rng.normal(0.0, 0.08, size=(60, 3)), -1.0, 1.0)
        y = np.sum(x * x, axis=1)
        library = PolynomialLibrary(
            degree=2,
            feature_names=["z0", "z1", "z2"],
            bounds=[(-1.0, 1.0)] * 3,
            include_interactions=False,
            include_all_main_effects=True,
        )
        from algorithms.xde_sindy.surrogate import EnsembleSparseRegressor

        model = EnsembleSparseRegressor(
            library=library,
            n_models=4,
            max_terms=8,
            threshold=0.01,
            local_correction=False,
            random_state=303,
        )
        model.fit(x, y)
        elite = x[int(np.argmin(y))]

        with patch("numpy.linalg.eigvalsh", wraps=np.linalg.eigvalsh) as eigvalsh:
            with patch("numpy.linalg.solve", wraps=np.linalg.solve) as solve:
                first = model.trust_region_acquisition(elite, x, uncertainty=0.01)
                second = model.trust_region_acquisition(
                    elite, x[::-1], uncertainty=0.01
                )

        self.assertTrue(first["usable"])
        self.assertTrue(second["usable"])
        self.assertEqual(eigvalsh.call_count, 1)
        self.assertEqual(solve.call_count, 1)

    def test_uncertainty_exploration_is_conditioned_on_competitive_value(self):
        problem = get_evox_benchmark("ackley", dimension=4)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=4,
            max_evaluations=8,
            real_batch_size=2,
            uncertainty_candidate_fraction=0.50,
            random_state=299,
        )
        pool = {
            "x": np.zeros((5, 4), dtype=float),
            "acquisition": np.array([0.0, 1.0, 2.0, 100.0, 200.0]),
            "predicted": np.array([0.0, 1.0, 2.0, 100.0, 200.0]),
            "formula_predicted": np.array([0.0, 1.0, 2.0, 100.0, 200.0]),
            "predicted_gain": np.zeros(5),
            "uncertainty": np.array([0.0, 1.0, 8.0, 9.0, 100.0]),
            "distance": np.zeros(5),
        }

        selected, _ = optimizer._select_real_indices(pool, remaining=2)

        self.assertEqual(set(selected.tolist()), {0, 2})

    def test_formula_and_corrected_predictions_share_one_public_detail_api(self):
        rng = np.random.default_rng(307)
        x = rng.uniform(-1.0, 1.0, size=(40, 3))
        y = x[:, 0] ** 2 + 0.4 * x[:, 1] - 0.2 * x[:, 2]
        library = PolynomialLibrary(
            degree=2,
            feature_names=["z0", "z1", "z2"],
            bounds=[(-1.0, 1.0)] * 3,
            include_interactions=False,
        )
        from algorithms.xde_sindy.surrogate import EnsembleSparseRegressor
        model = EnsembleSparseRegressor(
            library=library,
            n_models=3,
            max_terms=8,
            threshold=0.01,
            random_state=311,
        )
        model.fit(x, y)
        query = rng.uniform(-1.0, 1.0, size=(6, 3))

        formula, corrected, uncertainty, distance = model.predict_with_formula_details(query)
        expected_formula = np.mean(model.predict_formula_samples(query), axis=1)
        expected_corrected, expected_uncertainty, expected_distance = model.predict_with_details(query)

        self.assertTrue(np.allclose(formula, expected_formula))
        self.assertTrue(np.allclose(corrected, expected_corrected))
        self.assertTrue(np.allclose(uncertainty, expected_uncertainty))
        self.assertTrue(np.allclose(distance, expected_distance))

    def test_uncertainty_audit_uses_a_calibration_triggered_cadence(self):
        problem = get_evox_benchmark("ackley", dimension=4)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=4,
            max_evaluations=8,
            real_batch_size=3,
            uncertainty_evaluation_interval=3,
            random_state=313,
        )
        optimizer.history.append({"generation": 0.0})
        optimizer.surrogate.fitted = True
        optimizer.surrogate.quality_score = 0.9
        optimizer.surrogate.uncertainty_calibration = 1.0
        pool = {
            "x": np.zeros((5, 4), dtype=float),
            "acquisition": np.array([0.0, 1.0, 2.0, 3.0, 4.0]),
            "predicted": np.array([0.0, 1.0, 2.0, 3.0, 4.0]),
            "formula_predicted": np.array([0.0, 1.0, 2.0, 3.0, 4.0]),
            "predicted_gain": np.zeros(5),
            "parent_predicted_gain": np.array([0.0, 0.0, 0.0, 9.0, 10.0]),
            "global_candidate": np.array([False, False, False, True, True]),
            "uncertainty": np.array([0.0, 0.0, 100.0, 0.0, 0.0]),
            "distance": np.zeros(5),
        }

        selected, audit = optimizer._select_real_indices(pool, remaining=3)
        self.assertEqual(set(selected.tolist()), {0, 3, 4})
        self.assertEqual(audit["uncertainty_audit_due"], 0.0)

        optimizer.surrogate.uncertainty_calibration = 2.0
        selected, audit = optimizer._select_real_indices(pool, remaining=3)
        self.assertIn(2, selected.tolist())
        self.assertEqual(audit["uncertainty_audit_due"], 1.0)

    def test_policy_probe_uses_ensemble_only_improvement_uncertainty(self):
        problem = get_evox_benchmark("ackley", dimension=5)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=6,
            max_evaluations=18,
            n_ensemble_models=3,
            random_state=317,
        )
        rng = np.random.default_rng(319)
        feature_count = len(optimizer.improvement_library.feature_names)
        features = rng.normal(size=(30, feature_count))
        gains = rng.normal(size=30)
        optimizer.improvement_model.fit(features, gains)

        def forbidden(*args, **kwargs):
            raise AssertionError("local residual correction must not run in a policy probe")

        optimizer.improvement_model.predict_with_uncertainty = forbidden
        population = optimizer._sample_population()
        values = np.sum(population * population, axis=1)
        pool = optimizer._generate_candidate_pool(
            population,
            values,
            0.65,
            0.80,
            np.zeros(4),
            strategy_override=1,
            count=4,
            record=False,
            probe_mode=True,
        )

        self.assertEqual(pool["improvement_uncertainty_mode"], "ensemble_only")

    def test_regular_candidate_ranking_uses_white_box_ensemble_gain(self):
        problem = get_evox_benchmark("ackley", dimension=5)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=6,
            max_evaluations=18,
            n_ensemble_models=3,
            random_state=321,
        )
        rng = np.random.default_rng(322)
        feature_count = len(optimizer.improvement_library.feature_names)
        features = rng.normal(size=(30, feature_count))
        gains = rng.normal(size=30)
        optimizer.improvement_model.fit(features, gains)

        def forbidden(*args, **kwargs):
            raise AssertionError("gain ranking must use the sparse ensemble formula only")

        optimizer.improvement_model.predict_with_uncertainty = forbidden
        population = optimizer._sample_population()
        values = np.sum(population * population, axis=1)
        pool = optimizer._generate_candidate_pool(
            population,
            values,
            0.65,
            0.80,
            np.zeros(4),
            count=12,
            record=False,
        )

        self.assertEqual(pool["improvement_uncertainty_mode"], "ensemble_only")

    def test_improvement_policy_requires_empirical_reliability(self):
        problem = get_evox_benchmark("ackley", dimension=4)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=6,
            max_evaluations=18,
            min_improvement_validation_samples=12,
            random_state=323,
        )
        optimizer.improvement_model.fitted = True
        optimizer.improvement_model.quality_score = 0.9

        cold = optimizer._improvement_model_reliability()
        self.assertFalse(cold["reliable"])
        self.assertEqual(cold["reason"], "insufficient_true_validation")

        optimizer.improvement_validation_records = [
            {"predicted_gain": float(value), "actual_gain": float(0.9 * value)}
            for value in np.linspace(-6.0, 6.0, 16)
            if abs(value) > 0.5
        ]
        reliable = optimizer._improvement_model_reliability()
        self.assertTrue(reliable["reliable"])
        self.assertGreaterEqual(reliable["sign_accuracy"], 0.9)

        optimizer.improvement_validation_records = [
            {"predicted_gain": float(1.9 * value), "actual_gain": float(value)}
            for value in np.linspace(-6.0, 6.0, 16)
            if abs(value) > 0.5
        ]
        magnitude_unreliable = optimizer._improvement_model_reliability()
        self.assertFalse(magnitude_unreliable["reliable"])
        self.assertEqual(
            magnitude_unreliable["reason"], "empirical_validation_failed"
        )

        optimizer.improvement_validation_records = [
            {"predicted_gain": 5.0, "actual_gain": -5.0}
            for _ in range(16)
        ]
        unreliable = optimizer._improvement_model_reliability()
        self.assertFalse(unreliable["reliable"])
        self.assertEqual(unreliable["reason"], "empirical_validation_failed")

    def test_true_trials_update_improvement_validation_archive(self):
        problem = get_evox_benchmark("ackley", dimension=4)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=6,
            max_evaluations=36,
            surrogate_start=6,
            real_batch_size=3,
            surrogate_refit_interval=1,
            n_ensemble_models=2,
            random_state=331,
        )

        optimizer.minimize()

        self.assertTrue(optimizer.improvement_validation_records)
        self.assertTrue(all(
            np.isfinite(row["predicted_gain"])
            and np.isfinite(row["actual_gain"])
            for row in optimizer.improvement_validation_records
        ))

    def test_improvement_policy_is_blended_with_the_shade_anchor(self):
        problem = get_evox_benchmark("ackley", dimension=4)
        optimizer = XDESindy(
            objective=problem,
            bounds=problem.bounds,
            population_size=6,
            max_evaluations=18,
            improvement_policy_weight=0.25,
            random_state=337,
        )

        f_value, cr_value = optimizer._blend_improvement_policy(
            fallback_f=0.60,
            fallback_cr=0.80,
            proposed_f=0.90,
            proposed_cr=0.40,
        )

        self.assertAlmostEqual(f_value, 0.675)
        self.assertAlmostEqual(cr_value, 0.70)


if __name__ == '__main__':
    unittest.main()


