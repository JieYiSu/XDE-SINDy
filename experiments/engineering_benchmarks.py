"""Standard constrained engineering design benchmarks (WBD, PVD, SRD) for XDE-SINDy.

Evaluates XDE-SINDy under a low-evaluation budget (300 true FEs) and exports
white-box physical term attributions on three classical non-convex constrained
mechanical design benchmarks from CEC2020 RW-COP:
  1. Welded Beam Design (WBD, d=4, 7 constraints)
  2. Pressure Vessel Design (PVD, d=4, 4 constraints)
  3. Speed Reducer Design (SRD, d=7, 11 constraints)

Usage:
    python experiments/engineering_benchmarks.py
    python experiments/engineering_benchmarks.py --repeats 5 --evaluations 300
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from algorithms.xde_sindy import XDESindy  # noqa: E402

OUTPUT_DIR = REPO_ROOT / "outputs" / "engineering_benchmarks"
DEFAULT_EVALUATIONS = 300
DEFAULT_REPEATS = 25


@dataclass(frozen=True)
class EngineeringProblem:
    problem_id: str
    name: str
    labels: list[str]
    bounds: list[tuple[float, float]]
    eval_fn: Callable[[np.ndarray], tuple[float, np.ndarray]]
    penalty_scale: float
    reference_optimum: float

    def evaluate_raw(self, x: np.ndarray) -> dict[str, float]:
        x = np.asarray(x, dtype=float)
        f_val, g_norm = self.eval_fn(x)
        viol_vec = np.maximum(g_norm, 0.0)
        total_viol = float(np.sum(viol_vec))
        sq_viol = float(np.sum(viol_vec**2))
        penalized = float(f_val + self.penalty_scale * (total_viol + 10.0 * sq_viol))
        return {
            "f": float(f_val),
            "violation": total_viol,
            "max_violation": float(np.max(viol_vec)) if len(viol_vec) else 0.0,
            "feasible": float(total_viol <= 1e-6),
            "objective": penalized,
        }

    def objective(self, x: np.ndarray) -> float:
        return self.evaluate_raw(x)["objective"]


def _eval_wbd(x: np.ndarray) -> tuple[float, np.ndarray]:
    h, l, t, b = float(x[0]), float(x[1]), float(x[2]), float(x[3])
    f = 1.10471 * h**2 * l + 0.04811 * t * b * (14.0 + l)
    P, L, E, G = 6000.0, 14.0, 30e6, 12e6
    tau_max, sigma_max, delta_max = 13600.0, 30000.0, 0.25
    tau_p = P / (np.sqrt(2.0) * h * l)
    M = P * (L + l / 2.0)
    R = np.sqrt(l**2 / 4.0 + ((h + t) / 2.0) ** 2)
    J = 2.0 * (np.sqrt(2.0) * h * l * (l**2 / 12.0 + ((h + t) / 2.0) ** 2))
    tau_pp = M * R / J
    tau = np.sqrt(tau_p**2 + 2.0 * tau_p * tau_pp * (l / (2.0 * R)) + tau_pp**2)
    sigma = 6.0 * P * L / (b * t**2)
    delta = 4.0 * P * L**3 / (E * t**3 * b)
    Pc = (4.013 * E * np.sqrt(t**2 * b**6 / 36.0) / L**2) * (
        1.0 - (t / (2.0 * L)) * np.sqrt(E / (4.0 * G))
    )
    g = np.array(
        [
            (tau - tau_max) / tau_max,
            (sigma - sigma_max) / sigma_max,
            (h - b) / 2.0,
            (0.10471 * h**2 + 0.04811 * t * b * (14.0 + l) - 5.0) / 5.0,
            (0.125 - h) / 0.125,
            (delta - delta_max) / delta_max,
            (P - Pc) / P,
        ],
        dtype=float,
    )
    return f, g


def _eval_pvd(x: np.ndarray) -> tuple[float, np.ndarray]:
    Ts, Th, R, L = float(x[0]), float(x[1]), float(x[2]), float(x[3])
    f = (
        0.6224 * Ts * R * L
        + 1.7781 * Th * R**2
        + 3.1661 * Ts**2 * L
        + 19.84 * Ts**2 * R
    )
    g = np.array(
        [
            (-Ts + 0.0193 * R) / 1.0,
            (-Th + 0.00954 * R) / 1.0,
            (-np.pi * R**2 * L - (4.0 / 3.0) * np.pi * R**3 + 1296000.0) / 1296000.0,
            (L - 240.0) / 240.0,
        ],
        dtype=float,
    )
    return f, g


def _eval_srd(x: np.ndarray) -> tuple[float, np.ndarray]:
    x1, x2, x3, x4, x5, x6, x7 = map(float, x)
    f = (
        0.7854 * x1 * x2**2 * (3.3333 * x3**2 + 14.9334 * x3 - 43.0934)
        - 1.508 * x1 * (x6**2 + x7**2)
        + 7.4777 * (x6**3 + x7**3)
        + 0.7854 * (x4 * x6**2 + x5 * x7**2)
    )
    g = np.array(
        [
            27.0 / (x1 * x2**2 * x3) - 1.0,
            397.5 / (x1 * x2**2 * x3**2) - 1.0,
            1.93 * x4**3 / (x2 * x3 * x6**4) - 1.0,
            1.93 * x5**3 / (x2 * x3 * x7**4) - 1.0,
            np.sqrt((745.0 * x4 / (x2 * x3)) ** 2 + 16.9e6) / (110.0 * x6**3) - 1.0,
            np.sqrt((745.0 * x5 / (x2 * x3)) ** 2 + 157.5e6) / (85.0 * x7**3) - 1.0,
            x2 * x3 / 40.0 - 1.0,
            5.0 * x2 / x1 - 1.0,
            x1 / (12.0 * x2) - 1.0,
            (1.5 * x6 + 1.9) / x4 - 1.0,
            (1.1 * x7 + 1.9) / x5 - 1.0,
        ],
        dtype=float,
    )
    return f, g


PROBLEMS: list[EngineeringProblem] = [
    EngineeringProblem(
        problem_id="WBD",
        name="Welded Beam Design",
        labels=["h", "l", "t", "b"],
        bounds=[(0.1, 2.0), (0.1, 10.0), (0.1, 10.0), (0.1, 2.0)],
        eval_fn=_eval_wbd,
        penalty_scale=50.0,
        reference_optimum=1.724852,
    ),
    EngineeringProblem(
        problem_id="PVD",
        name="Pressure Vessel Design",
        labels=["Ts", "Th", "R", "L"],
        bounds=[(0.0625, 6.1875), (0.0625, 6.1875), (10.0, 200.0), (10.0, 200.0)],
        eval_fn=_eval_pvd,
        penalty_scale=20000.0,
        reference_optimum=5885.3328,
    ),
    EngineeringProblem(
        problem_id="SRD",
        name="Speed Reducer Design",
        labels=["b", "m", "z", "l1", "l2", "d1", "d2"],
        bounds=[
            (2.6, 3.6),
            (0.7, 0.8),
            (17.0, 28.0),
            (7.3, 8.3),
            (7.8, 8.3),
            (2.9, 3.9),
            (5.0, 5.5),
        ],
        eval_fn=_eval_srd,
        penalty_scale=15000.0,
        reference_optimum=2996.3482,
    ),
]


def solve_with_xde_sindy(
    problem: EngineeringProblem,
    evaluations: int = DEFAULT_EVALUATIONS,
    seed: int = 8001,
) -> tuple[np.ndarray, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    dim = len(problem.bounds)
    opt = XDESindy(
        objective=problem.objective,
        bounds=problem.bounds,
        variable_labels=problem.labels,
        population_size=min(28, max(16, 4 * dim)),
        max_evaluations=evaluations,
        surrogate_start=min(48, max(20, 6 * dim)),
        real_batch_size=4,
        max_surrogate_samples=min(256, evaluations),
        surrogate_samples_per_dimension=2.0,
        include_aggregate_terms=False,
        hierarchical_additive_backbone=True,
        adaptive_structure_selection=True,
        compute_backend="cpu",
        random_state=int(rng.integers(0, 2**31 - 1)),
        relative_improvement_mode="auto",
    )
    res = opt.minimize()
    exp = opt.explain(res.x)
    audit = {
        "formula_text": exp.get("formula_text", ""),
        "mean_coefficients": {
            k: float(v)
            for k, v in exp.get("mean_coefficients", {}).items()
            if abs(float(v)) > 1e-10
        },
        "local_contributions": {
            k: float(v)
            for k, v in exp.get("local_contributions", {}).items()
            if abs(float(v)) > 1e-10
        },
        "surrogate_quality": exp.get("trustworthiness", {}).get("surrogate_quality"),
    }
    return np.asarray(res.x, dtype=float), audit


def run_benchmarks(
    repeats: int = DEFAULT_REPEATS,
    evaluations: int = DEFAULT_EVALUATIONS,
    output_dir: Path = OUTPUT_DIR,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    audits: dict[str, Any] = {}
    summary: dict[str, Any] = {"problems": {}, "audits": audits}

    for prob in PROBLEMS:
        objs, fvals, viols, feas = [], [], [], []
        for rep in range(1, repeats + 1):
            t0 = time.perf_counter()
            best_x, audit = solve_with_xde_sindy(prob, evaluations=evaluations, seed=8000 + rep)
            elapsed = time.perf_counter() - t0
            m = prob.evaluate_raw(best_x)
            objs.append(m["objective"])
            fvals.append(m["f"])
            viols.append(m["violation"])
            feas.append(m["feasible"])
            if rep == 1:
                audits[prob.problem_id] = audit
            rows.append(
                {
                    "problem": prob.problem_id,
                    "repeat": rep,
                    "objective": m["objective"],
                    "f": m["f"],
                    "violation": m["violation"],
                    "feasible": int(m["feasible"]),
                    "seconds": round(elapsed, 4),
                    "best_x": json.dumps(best_x.tolist()),
                }
            )
        objs_arr = np.asarray(objs, dtype=float)
        fvals_arr = np.asarray(fvals, dtype=float)
        feas_arr = np.asarray(feas, dtype=float)
        feas_f = fvals_arr[feas_arr > 0.5]
        q1, med, q3 = np.percentile(objs_arr, [25, 50, 75])
        summary["problems"][prob.problem_id] = {
            "name": prob.name,
            "reference_optimum": prob.reference_optimum,
            "obj_median": float(med),
            "obj_iqr": float(q3 - q1),
            "feas_rate_pct": float(100.0 * np.mean(feas_arr)),
            "feas_f_best": float(np.min(feas_f)) if len(feas_f) else None,
            "feas_f_median": float(np.median(feas_f)) if len(feas_f) else None,
            "viol_median": float(np.median(viols)),
        }
        print(
            f"[{prob.problem_id}] J_med={med:.3f} [IQR={q3 - q1:.3f}], "
            f"feasible={100.0 * np.mean(feas_arr):.1f}%, "
            f"best_feas_f={summary['problems'][prob.problem_id]['feas_f_best']}",
            flush=True,
        )

    csv_path = output_dir / "xde_sindy_engineering_runs.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (output_dir / "xde_sindy_engineering_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run XDE-SINDy on WBD, PVD, and SRD engineering benchmarks.")
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--evaluations", type=int, default=DEFAULT_EVALUATIONS)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    out = run_benchmarks(repeats=args.repeats, evaluations=args.evaluations, output_dir=args.output_dir)
    print(f"Saved engineering benchmark results to {out}")


if __name__ == "__main__":
    main()
