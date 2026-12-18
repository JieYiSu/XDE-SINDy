"""Standalone CEC2022 benchmark and ablation runner for XDE-SINDy.

Supports the full XDE-SINDy protocol (FULL) as well as the three grouped
component ablations reported in the manuscript:
  - FULL : Complete XDE-SINDy framework
  - A1   : No adaptive surrogate representation
  - A2   : No risk-aware DE control
  - A3   : No uncertainty-guided trust search

Usage:
    python experiments/run_cec2022.py
    python experiments/run_cec2022.py --functions F4 F6 --dimensions 10 --repeats 5 --variant FULL
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from algorithms.xde_sindy import XDESindy  # noqa: E402
from experiments.evox_benchmarks import get_evox_benchmark  # noqa: E402

DEFAULT_CONFIG = REPO_ROOT / "configs" / "cec2022_protocol.yml"

ABLATION_OVERRIDES: dict[str, dict[str, Any]] = {
    "FULL": {},
    "A1": {
        "dimension_aware_surrogate_sampling_enabled": False,
        "hierarchical_additive_backbone": False,
        "adaptive_structure_selection": False,
    },
    "A2": {
        "relative_improvement_mode": "fixed",
        "de_strategy_guard_enabled": False,
        "improvement_policy_weight": 0.0,
    },
    "A3": {
        "uncertainty_weight": 0.0,
        "local_correction": False,
        "trust_threshold": 0.0,
    },
}


def build_optimizer(
    objective: Any,
    bounds: list[tuple[float, float]],
    cfg: dict[str, Any],
    seed: int,
    variant: str = "FULL",
) -> XDESindy:
    if variant not in ABLATION_OVERRIDES:
        raise ValueError(f"Unknown variant '{variant}'. Choose from {list(ABLATION_OVERRIDES)}")
    merged = dict(cfg)
    merged.update(ABLATION_OVERRIDES[variant])
    return XDESindy(
        objective=objective,
        bounds=bounds,
        population_size=int(merged["population_size"]),
        max_evaluations=int(merged["iterations"]),
        surrogate_start=int(merged["surrogate_start"]),
        real_batch_size=int(merged["real_batch_size"]),
        include_aggregate_terms=bool(merged["include_aggregate_terms"]),
        aggregate_harmonics=tuple(merged["aggregate_harmonics"]),
        surrogate_refit_interval=int(merged["surrogate_refit_interval"]),
        max_surrogate_samples=int(merged["max_surrogate_samples"]),
        surrogate_samples_per_dimension=float(merged["surrogate_samples_per_dimension"]),
        dimension_aware_surrogate_sampling_enabled=bool(
            merged["dimension_aware_surrogate_sampling_enabled"]
        ),
        improvement_degree=int(merged["improvement_degree"]),
        active_variable_screening_enabled=bool(merged["active_variable_screening_enabled"]),
        max_active_variables=int(merged["max_active_variables"]),
        block_mutation_size=merged.get("block_mutation_size"),
        de_p_best_rate=float(merged["de_p_best_rate"]),
        de_archive_multiplier=int(merged["de_archive_multiplier"]),
        de_memory_size=int(merged["de_memory_size"]),
        de_strategy_learning_rate=float(merged["de_strategy_learning_rate"]),
        de_strategy_guard_enabled=bool(merged["de_strategy_guard_enabled"]),
        de_high_dimension_threshold=int(merged["de_high_dimension_threshold"]),
        de_strategy_probability_floor=float(merged["de_strategy_probability_floor"]),
        de_local_strategy_max_probability=float(merged["de_local_strategy_max_probability"]),
        relative_improvement_mode=str(merged["relative_improvement_mode"]),
        relative_improvement_tolerance=float(merged["relative_improvement_tolerance"]),
        de_policy_probe_count=int(merged["de_policy_probe_count"]),
        de_policy_update_interval=int(merged["de_policy_update_interval"]),
        de_global_candidate_fraction=float(merged["de_global_candidate_fraction"]),
        max_screening_audit_records=int(merged["max_screening_audit_records"]),
        max_candidate_audit_records=int(merged["max_candidate_audit_records"]),
        interaction_screening_interval=int(merged["interaction_screening_interval"]),
        uncertainty_candidate_fraction=float(merged["uncertainty_candidate_fraction"]),
        uncertainty_evaluation_interval=int(merged["uncertainty_evaluation_interval"]),
        min_improvement_validation_samples=int(merged["min_improvement_validation_samples"]),
        improvement_policy_weight=float(merged["improvement_policy_weight"]),
        n_ensemble_models=int(merged["n_ensemble_models"]),
        uncertainty_weight=float(merged["uncertainty_weight"]),
        trust_threshold=float(merged["trust_threshold"]),
        target_transform=str(merged["target_transform"]),
        target_clip=float(merged["target_clip"]),
        local_correction=bool(merged["local_correction"]),
        hierarchical_additive_backbone=bool(merged["hierarchical_additive_backbone"]),
        adaptive_structure_selection=bool(merged["adaptive_structure_selection"]),
        local_k=int(merged["local_k"]),
        max_distance_reference=int(merged["max_distance_reference"]),
        compute_backend=str(merged.get("compute_backend", "cpu")),
        random_state=seed,
    )


def run_protocol(
    config_path: Path,
    functions: list[str] | None = None,
    dimensions: list[int] | None = None,
    repeats: int | None = None,
    variant: str = "FULL",
    output_dir: Path | None = None,
    save_whitebox: bool = True,
) -> Path:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    func_ids = functions or list(cfg["function_ids"])
    dims = dimensions or [int(d) for d in cfg["dimensions"]]
    n_repeats = int(repeats if repeats is not None else cfg["repeats"])
    base_seed = int(cfg.get("random_seed", 7))
    out_root = output_dir or (REPO_ROOT / str(cfg.get("output_dir", "outputs/cec2022_xde_sindy")) / variant.lower())
    out_root.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for dim in dims:
        for fid in func_ids:
            bench = get_evox_benchmark(fid, dimension=dim, suite=str(cfg.get("benchmark_suite", "cec2022")))
            wb_dir = out_root / "whitebox" / f"{fid.lower()}-D{dim}"
            if save_whitebox:
                wb_dir.mkdir(parents=True, exist_ok=True)
            vals: list[float] = []
            for rep in range(1, n_repeats + 1):
                seed = base_seed + rep - 1
                t0 = time.perf_counter()
                opt = build_optimizer(bench, bench.bounds, cfg, seed=seed, variant=variant)
                res = opt.minimize()
                elapsed = time.perf_counter() - t0
                vals.append(float(res.fun))
                rows.append(
                    {
                        "variant": variant,
                        "function_id": fid,
                        "dimension": dim,
                        "repeat": rep,
                        "seed": seed,
                        "best_f": float(res.fun),
                        "evaluations": int(res.evaluations),
                        "seconds": round(elapsed, 4),
                    }
                )
                if save_whitebox:
                    exp = opt.explain(res.x)
                    (wb_dir / f"run{rep:02d}.whitebox.json").write_text(
                        json.dumps(exp, indent=2, default=str),
                        encoding="utf-8",
                    )
            q1, med, q3 = np.percentile(vals, [25, 50, 75])
            print(
                f"[{variant}] {fid} D={dim}: median={med:.4e} [IQR={q3 - q1:.4e}] over {n_repeats} runs",
                flush=True,
            )

    csv_path = out_root / "runs.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run XDE-SINDy on EvoX CEC2022 benchmarks.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--functions", nargs="+", default=None, help="Subset of CEC2022 functions (e.g. F1 F4 F6)")
    parser.add_argument("--dimensions", nargs="+", type=int, default=None, help="Dimensions (10 and/or 20)")
    parser.add_argument("--repeats", type=int, default=None, help="Independent repeats per scenario")
    parser.add_argument("--variant", choices=list(ABLATION_OVERRIDES), default="FULL")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--no-whitebox", action="store_true", help="Skip writing per-run white-box JSON traces")
    args = parser.parse_args()

    out = run_protocol(
        config_path=args.config,
        functions=args.functions,
        dimensions=args.dimensions,
        repeats=args.repeats,
        variant=args.variant,
        output_dir=args.output_dir,
        save_whitebox=not args.no_whitebox,
    )
    print(f"Saved CEC2022 results to {out}")


if __name__ == "__main__":
    main()
