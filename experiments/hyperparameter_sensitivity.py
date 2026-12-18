"""Controlled one-at-a-time hyperparameter sensitivity analysis for XDE-SINDy on CEC2022.

Sweeps four core XDE-SINDy design hyperparameters around their default protocol
settings across representative CEC2022 landscapes (F1, F4, F6, F11 at D=10):
  - n_ensemble_models        in {2, 4*, 6, 8}
  - uncertainty_weight       in {0.0, 0.1, 0.2*, 0.4}
  - trust_threshold          in {0.05, 0.15*, 0.30, 0.50}
  - surrogate_refit_interval in {1, 3, 5*, 10}

Usage:
    python experiments/hyperparameter_sensitivity.py
    python experiments/hyperparameter_sensitivity.py --repeats 5 --workers 2
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.evox_benchmarks import get_evox_benchmark  # noqa: E402
from experiments.run_cec2022 import build_optimizer  # noqa: E402

CONFIG_PATH = REPO_ROOT / "configs" / "cec2022_protocol.yml"
OUTPUT_DIR = REPO_ROOT / "outputs" / "sensitivity_study"

FUNCTIONS = ["F1", "F4", "F6", "F11"]
DIMENSION = 10
DEFAULT_REPEATS = 15

SWEEPS: dict[str, list[Any]] = {
    "n_ensemble_models": [2, 4, 6, 8],
    "uncertainty_weight": [0.0, 0.1, 0.2, 0.4],
    "trust_threshold": [0.05, 0.15, 0.30, 0.50],
    "surrogate_refit_interval": [1, 3, 5, 10],
}

DEFAULTS = {
    "n_ensemble_models": 4,
    "uncertainty_weight": 0.2,
    "trust_threshold": 0.15,
    "surrogate_refit_interval": 5,
}


def _run_one(task: tuple[str, Any, str, int, int, dict[str, Any]]) -> dict[str, Any]:
    param_name, param_value, func_id, repeat, seed, base_cfg = task
    bench = get_evox_benchmark(func_id, dimension=DIMENSION, suite="cec2022")
    cfg = dict(base_cfg)
    if param_name != "default":
        cfg[param_name] = param_value

    t0 = time.perf_counter()
    opt = build_optimizer(bench, bench.bounds, cfg, seed=seed, variant="FULL")
    res = opt.minimize()
    elapsed = time.perf_counter() - t0
    return {
        "parameter": param_name,
        "value": param_value,
        "function_id": func_id,
        "dimension": DIMENSION,
        "repeat": repeat,
        "seed": seed,
        "best_f": float(res.fun),
        "evaluations": int(res.evaluations),
        "seconds": float(elapsed),
    }


def run_sensitivity(repeats: int = DEFAULT_REPEATS, workers: int = 4, output_dir: Path = OUTPUT_DIR) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    base_cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))

    unique_configs: list[tuple[str, Any]] = [("default", "default")]
    for pname, values in SWEEPS.items():
        for val in values:
            if val != DEFAULTS[pname]:
                unique_configs.append((pname, val))

    tasks = []
    for pname, pval in unique_configs:
        for fid in FUNCTIONS:
            for rep in range(1, repeats + 1):
                tasks.append((pname, pval, fid, rep, 1000 + rep, base_cfg))

    print(f"Running {len(tasks)} XDE-SINDy sensitivity trials...", flush=True)
    t0 = time.perf_counter()
    raw_rows: list[dict[str, Any]] = []
    if workers <= 1:
        for idx, t in enumerate(tasks, 1):
            raw_rows.append(_run_one(t))
            if idx % 20 == 0 or idx == len(tasks):
                print(f"  completed {idx}/{len(tasks)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_run_one, t): t for t in tasks}
            for idx, fut in enumerate(as_completed(futs), 1):
                raw_rows.append(fut.result())
                if idx % 60 == 0 or idx == len(tasks):
                    print(f"  completed {idx}/{len(tasks)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    expanded_rows: list[dict[str, Any]] = []
    default_rows = [r for r in raw_rows if r["parameter"] == "default"]
    other_rows = [r for r in raw_rows if r["parameter"] != "default"]
    expanded_rows.extend(other_rows)
    for pname, def_val in DEFAULTS.items():
        for r in default_rows:
            copy_r = dict(r)
            copy_r["parameter"] = pname
            copy_r["value"] = def_val
            expanded_rows.append(copy_r)

    expanded_rows.sort(key=lambda r: (r["parameter"], float(r["value"]), r["function_id"], r["repeat"]))
    csv_path = output_dir / "sensitivity_runs.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(expanded_rows[0].keys()))
        writer.writeheader()
        writer.writerows(expanded_rows)

    summary: dict[str, Any] = {}
    for pname, values in SWEEPS.items():
        summary[pname] = {}
        for val in values:
            summary[pname][str(val)] = {}
            for fid in FUNCTIONS:
                sub = [
                    r["best_f"]
                    for r in expanded_rows
                    if r["parameter"] == pname and float(r["value"]) == float(val) and r["function_id"] == fid
                ]
                q1, med, q3 = np.percentile(sub, [25, 50, 75])
                summary[pname][str(val)][fid] = {
                    "median": float(med),
                    "iqr": float(q3 - q1),
                    "mean": float(np.mean(sub)),
                    "n": len(sub),
                }

    (output_dir / "sensitivity_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OAT hyperparameter sensitivity sweep for XDE-SINDy.")
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    out = run_sensitivity(repeats=args.repeats, workers=args.workers, output_dir=args.output_dir)
    print(f"Saved sensitivity results to {out}")


if __name__ == "__main__":
    main()
