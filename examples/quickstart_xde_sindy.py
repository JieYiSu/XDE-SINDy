"""Minimal CPU quickstart demonstrating XDE-SINDy optimization and white-box audit."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from algorithms.xde_sindy import XDESindy


def sphere(x: np.ndarray) -> float:
    """Simple test objective standing in for an expensive black-box simulator."""
    arr = np.asarray(x, dtype=float)
    return float(np.sum((arr - 1.25) ** 2))


def main() -> None:
    optimizer = XDESindy(
        objective=sphere,
        bounds=[(-5.0, 5.0)] * 5,
        variable_labels=[f"x{i + 1}" for i in range(5)],
        population_size=24,
        max_evaluations=160,
        surrogate_start=40,
        real_batch_size=6,
        uncertainty_weight=0.20,
        compute_backend="cpu",
        random_state=42,
    )
    result = optimizer.minimize()
    explanation = optimizer.explain(result.x)

    print("Best decision vector:", np.round(result.x, 4))
    print("Best objective value:", f"{result.fun:.6e}")
    print("True evaluations used:", result.evaluations)
    print("Surrogate quality q_t:", explanation.get("trustworthiness", {}).get("surrogate_quality"))
    print("Top selected sparse terms:", explanation.get("selected_terms", [])[:8])
    print("White-box formula:", explanation.get("formula_text", ""))


if __name__ == "__main__":
    main()
