"""White-box interpretability audit and per-refit evolution trace for XDE-SINDy on CEC2022.

Runs independent XDE-SINDy trials on selected CEC2022 benchmarks to aggregate
cross-run sparse term weights, local incumbent contributions, sparse gain-model
feature recurrence, and closed-form (F, CR) policy equations, and records a
per-refit coefficient/operator evolution trace.

Usage:
    python experiments/interpretability_audit.py
    python experiments/interpretability_audit.py --functions F4 F6 --dimension 10 --repeats 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from algorithms.xde_sindy import XDESindy  # noqa: E402
from experiments.evox_benchmarks import get_evox_benchmark  # noqa: E402
from experiments.run_cec2022 import build_optimizer  # noqa: E402

CONFIG_PATH = REPO_ROOT / "configs" / "cec2022_protocol.yml"
OUTPUT_DIR = REPO_ROOT / "outputs" / "interpretability_audit"


def summarize_explanations(
    func_id: str,
    dimension: int,
    explanations: list[dict[str, Any]],
) -> dict[str, Any]:
    resp_coeffs: dict[str, list[float]] = {}
    resp_contribs: dict[str, list[float]] = {}
    imp_freq: dict[str, int] = {}
    f_policy_coeffs: dict[str, list[float]] = {}
    cr_policy_coeffs: dict[str, list[float]] = {}
    qualities: list[float] = []
    cv_rmses: list[float] = []
    trust_fracs: list[float] = []
    run01_snapshot: dict[str, Any] = {}

    for idx, d in enumerate(explanations):
        tw = d.get("trustworthiness", {})
        if tw.get("surrogate_quality") is not None:
            qualities.append(float(tw["surrogate_quality"]))
        if tw.get("surrogate_cv_rmse") is not None:
            cv_rmses.append(float(tw["surrogate_cv_rmse"]))
        if tw.get("mean_trust_fraction") is not None:
            trust_fracs.append(float(tw["mean_trust_fraction"]))

        mc = d.get("mean_coefficients", {})
        lc = d.get("local_contributions", {})
        for term, val in mc.items():
            if term == "1":
                continue
            val_f = float(val)
            resp_coeffs.setdefault(term, []).append(val_f)
            resp_contribs.setdefault(term, []).append(float(lc.get(term, 0.0)))

        imp_terms = d.get("global", {}).get("improvement_terms", [])
        if isinstance(imp_terms, list):
            for t in imp_terms:
                if t != "1":
                    imp_freq[str(t)] = imp_freq.get(str(t), 0) + 1

        pol = d.get("policy", {})
        for key, bucket in [("F_terms", f_policy_coeffs), ("CR_terms", cr_policy_coeffs)]:
            terms = pol.get(key, [])
            if isinstance(terms, list):
                for item in terms:
                    if isinstance(item, dict) and item.get("term") not in (None, "1"):
                        tname = str(item["term"])
                        bucket.setdefault(tname, []).append(float(item.get("coefficient", 0.0)))

        if idx == 0:
            run01_snapshot = {
                "formula_text": d.get("formula_text", ""),
                "F_formula_text": pol.get("F_formula_text", ""),
                "CR_formula_text": pol.get("CR_formula_text", ""),
                "mean_coefficients": {k: float(v) for k, v in mc.items() if abs(float(v)) > 1e-10},
                "local_contributions": {k: float(v) for k, v in lc.items() if abs(float(v)) > 1e-10},
                "surrogate_quality": tw.get("surrogate_quality"),
                "surrogate_cv_rmse": tw.get("surrogate_cv_rmse"),
                "predicted_objective": d.get("prediction"),
                "uncertainty": d.get("uncertainty"),
                "improvement_terms": imp_terms if isinstance(imp_terms, list) else [],
            }

    n_runs = len(explanations)
    response_summary = []
    for term, vals in resp_coeffs.items():
        arr = np.asarray(vals, dtype=float)
        c_arr = np.asarray(resp_contribs[term], dtype=float)
        nz_rate = float(np.mean(np.abs(arr) > 1e-10))
        if nz_rate == 0.0:
            continue
        response_summary.append(
            {
                "term": term,
                "run_recurrence": nz_rate,
                "mean_abs_coeff": float(np.mean(np.abs(arr))),
                "median_abs_coeff": float(np.median(np.abs(arr))),
                "mean_signed_coeff": float(np.mean(arr)),
                "std_coeff": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
                "mean_abs_local_contrib": float(np.mean(np.abs(c_arr))),
                "median_abs_local_contrib": float(np.median(np.abs(c_arr))),
                "mean_signed_local_contrib": float(np.mean(c_arr)),
            }
        )
    response_summary.sort(key=lambda r: (-r["mean_abs_local_contrib"], -r["mean_abs_coeff"]))

    imp_summary = [
        {"term": k, "run_count": int(v), "run_rate": float(v / n_runs)}
        for k, v in sorted(imp_freq.items(), key=lambda kv: (-kv[1], kv[0]))
    ]

    policy_summary = {}
    for pname, bucket in [("F", f_policy_coeffs), ("CR", cr_policy_coeffs)]:
        rows = []
        for tname, vals in bucket.items():
            arr = np.asarray(vals, dtype=float)
            rows.append(
                {
                    "term": tname,
                    "run_count": int(len(arr)),
                    "run_rate": float(len(arr) / n_runs),
                    "mean_coeff": float(np.mean(arr)),
                    "median_coeff": float(np.median(arr)),
                    "std_coeff": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
                }
            )
        rows.sort(key=lambda r: (-r["run_count"], -abs(r["mean_coeff"])))
        policy_summary[pname] = rows

    return {
        "function_id": func_id.upper(),
        "dimension": dimension,
        "n_runs": n_runs,
        "mean_quality": float(np.mean(qualities)) if qualities else None,
        "median_quality": float(np.median(qualities)) if qualities else None,
        "median_cv_rmse": float(np.median(cv_rmses)) if cv_rmses else None,
        "mean_trust_fraction": float(np.mean(trust_fracs)) if trust_fracs else None,
        "response_terms": response_summary,
        "improvement_terms": imp_summary,
        "policy_terms": policy_summary,
        "run01_snapshot": run01_snapshot,
    }


def run_multi_run_audit(
    func_id: str,
    dimension: int,
    repeats: int = 25,
    base_seed: int = 7,
    config_path: Path = CONFIG_PATH,
) -> dict[str, Any]:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    bench = get_evox_benchmark(func_id, dimension=dimension, suite="cec2022")
    explanations: list[dict[str, Any]] = []
    for rep in range(repeats):
        opt = build_optimizer(bench, bench.bounds, cfg, seed=base_seed + rep, variant="FULL")
        res = opt.minimize()
        explanations.append(opt.explain(res.x))
    return summarize_explanations(func_id, dimension, explanations)


def run_evolution_trace(
    func_id: str,
    dimension: int,
    seed: int = 7,
    config_path: Path = CONFIG_PATH,
) -> dict[str, Any]:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    bench = get_evox_benchmark(func_id, dimension=dimension, suite="cec2022")
    trace_records: list[dict[str, Any]] = []

    class InstrumentedXDESindy(XDESindy):
        def _fit_models(self, force: bool = False) -> None:
            prev_fits = int(getattr(self.surrogate, "fit_count", 0))
            super()._fit_models(force=force)
            curr_fits = int(getattr(self.surrogate, "fit_count", 0))
            if curr_fits > prev_fits and getattr(self.surrogate, "fitted", False):
                names = list(self.surrogate.library.names)
                coeffs = np.asarray(self.surrogate.coefficients, dtype=float)
                mean_c = np.mean(coeffs, axis=0)
                sel_freq = np.mean(np.abs(coeffs) > 1e-10, axis=0)
                best_idx = int(np.argmin(self.archive_y))
                best_x = np.asarray(self.archive_x[best_idx], dtype=float).reshape(1, -1)
                phi = np.asarray(self.surrogate.library.transform(best_x), dtype=float).reshape(-1)
                local_c = mean_c * phi

                coeff_dict = {
                    n: float(c) for n, c in zip(names, mean_c) if n != "1" and abs(c) > 1e-10
                }
                freq_dict = {
                    n: float(f) for n, f in zip(names, sel_freq) if n != "1" and f > 0.0
                }
                local_dict = {
                    n: float(lc)
                    for n, lc, c in zip(names, local_c, mean_c)
                    if n != "1" and abs(c) > 1e-10
                }
                probs = np.asarray(getattr(self, "de_strategy_probabilities", [0.25] * 4), dtype=float)
                trace_records.append(
                    {
                        "evaluations": int(len(self.archive_y)),
                        "fit_index": curr_fits,
                        "best_f": float(np.min(self.archive_y)),
                        "surrogate_quality": float(self.surrogate.quality_score),
                        "surrogate_cv_rmse": float(self.surrogate.cv_rmse),
                        "trust_region_scale": float(getattr(self, "trust_region_scale", 1.0)),
                        "n_active_terms": int(len(coeff_dict)),
                        "n_dict_terms": int(len(names) - 1),
                        "strategy_probs": [float(p) for p in probs.tolist()],
                        "mean_coefficients": coeff_dict,
                        "selection_frequency": freq_dict,
                        "local_contributions_transformed": local_dict,
                    }
                )

    opt = InstrumentedXDESindy(
        objective=bench,
        bounds=bench.bounds,
        population_size=int(cfg["population_size"]),
        max_evaluations=int(cfg["iterations"]),
        surrogate_start=int(cfg["surrogate_start"]),
        real_batch_size=int(cfg["real_batch_size"]),
        include_aggregate_terms=bool(cfg["include_aggregate_terms"]),
        aggregate_harmonics=tuple(cfg["aggregate_harmonics"]),
        surrogate_refit_interval=int(cfg["surrogate_refit_interval"]),
        max_surrogate_samples=int(cfg["max_surrogate_samples"]),
        surrogate_samples_per_dimension=float(cfg["surrogate_samples_per_dimension"]),
        dimension_aware_surrogate_sampling_enabled=bool(cfg["dimension_aware_surrogate_sampling_enabled"]),
        improvement_degree=int(cfg["improvement_degree"]),
        active_variable_screening_enabled=bool(cfg["active_variable_screening_enabled"]),
        max_active_variables=int(cfg["max_active_variables"]),
        de_p_best_rate=float(cfg["de_p_best_rate"]),
        de_archive_multiplier=int(cfg["de_archive_multiplier"]),
        de_memory_size=int(cfg["de_memory_size"]),
        de_strategy_learning_rate=float(cfg["de_strategy_learning_rate"]),
        de_strategy_guard_enabled=bool(cfg["de_strategy_guard_enabled"]),
        de_high_dimension_threshold=int(cfg["de_high_dimension_threshold"]),
        de_strategy_probability_floor=float(cfg["de_strategy_probability_floor"]),
        de_local_strategy_max_probability=float(cfg["de_local_strategy_max_probability"]),
        relative_improvement_mode=str(cfg["relative_improvement_mode"]),
        relative_improvement_tolerance=float(cfg["relative_improvement_tolerance"]),
        de_policy_probe_count=int(cfg["de_policy_probe_count"]),
        de_policy_update_interval=int(cfg["de_policy_update_interval"]),
        de_global_candidate_fraction=float(cfg["de_global_candidate_fraction"]),
        interaction_screening_interval=int(cfg["interaction_screening_interval"]),
        uncertainty_candidate_fraction=float(cfg["uncertainty_candidate_fraction"]),
        uncertainty_evaluation_interval=int(cfg["uncertainty_evaluation_interval"]),
        min_improvement_validation_samples=int(cfg["min_improvement_validation_samples"]),
        improvement_policy_weight=float(cfg["improvement_policy_weight"]),
        n_ensemble_models=int(cfg["n_ensemble_models"]),
        uncertainty_weight=float(cfg["uncertainty_weight"]),
        trust_threshold=float(cfg["trust_threshold"]),
        target_transform=str(cfg["target_transform"]),
        target_clip=float(cfg["target_clip"]),
        local_correction=bool(cfg["local_correction"]),
        hierarchical_additive_backbone=bool(cfg["hierarchical_additive_backbone"]),
        adaptive_structure_selection=bool(cfg["adaptive_structure_selection"]),
        local_k=int(cfg["local_k"]),
        max_distance_reference=int(cfg["max_distance_reference"]),
        compute_backend="cpu",
        random_state=seed,
    )
    res = opt.minimize()
    return {
        "function_id": func_id.upper(),
        "dimension": dimension,
        "seed": seed,
        "best_f": float(res.fun),
        "evaluations": int(res.evaluations),
        "refits": trace_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run white-box interpretability audits for XDE-SINDy.")
    parser.add_argument("--functions", nargs="+", default=["F4", "F6", "F8"])
    parser.add_argument("--dimension", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for func_id in args.functions:
        summary = run_multi_run_audit(func_id, args.dimension, repeats=args.repeats, base_seed=args.seed)
        (args.output_dir / f"{func_id.lower()}_d{args.dimension}_whitebox_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        trace = run_evolution_trace(func_id, args.dimension, seed=args.seed)
        (args.output_dir / f"{func_id.lower()}_d{args.dimension}_evolution_trace.json").write_text(
            json.dumps(trace, indent=2), encoding="utf-8"
        )
        print(
            f"[{func_id}-D{args.dimension}] summary (n_runs={summary['n_runs']}, "
            f"med_q={summary['median_quality']:.3f}) & trace "
            f"(refits={len(trace['refits'])}, best_f={trace['best_f']:.3e})"
        )


if __name__ == "__main__":
    main()
