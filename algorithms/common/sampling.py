"""Sampling, scaling, and evaluation utilities shared by the baselines."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np


def latin_hypercube(
    n_samples: int,
    dimension: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate a randomized Latin-hypercube design in the unit box."""
    design = np.empty((int(n_samples), int(dimension)), dtype=float)
    for coordinate in range(int(dimension)):
        design[:, coordinate] = (
            rng.permutation(n_samples) + rng.random(n_samples)
        ) / n_samples
    return design


def normalized_coordinates(points: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    """Map bounded coordinates to [0, 1]^D."""
    values = np.asarray(points, dtype=float)
    limits = np.asarray(bounds, dtype=float)
    span = np.maximum(limits[:, 1] - limits[:, 0], np.finfo(float).eps)
    return (values - limits[:, 0]) / span


def from_normalized(points: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    """Map unit-box coordinates to the original search space."""
    values = np.asarray(points, dtype=float)
    limits = np.asarray(bounds, dtype=float)
    return limits[:, 0] + values * (limits[:, 1] - limits[:, 0])


def coerce_variables(
    points: np.ndarray,
    bounds: np.ndarray,
    variable_types: Sequence[str] | np.ndarray | None,
) -> np.ndarray:
    """Clip points to their bounds and round declared integer coordinates."""
    values = np.clip(
        np.asarray(points, dtype=float),
        np.asarray(bounds, dtype=float)[:, 0],
        np.asarray(bounds, dtype=float)[:, 1],
    )
    if variable_types is None:
        return values
    kinds = np.asarray(variable_types, dtype=str)
    integer_mask = np.char.lower(kinds.astype(str)) == "int"
    if np.any(integer_mask):
        values = values.copy()
        values[..., integer_mask] = np.rint(values[..., integer_mask])
    return values


class EvaluationBudget:
    """Count true objective calls independently of benchmark-side counters."""

    def __init__(
        self,
        objective: Callable[[np.ndarray], float],
        bounds: np.ndarray,
        max_evaluations: int,
        variable_types: Sequence[str] | np.ndarray | None = None,
    ) -> None:
        self.objective = objective
        self.bounds = np.asarray(bounds, dtype=float)
        self.max_evaluations = int(max_evaluations)
        self.variable_types = variable_types
        self.evaluations = 0

    def evaluate(self, point: np.ndarray) -> tuple[np.ndarray, float]:
        """Evaluate one feasible point and increment the true-call counter."""
        if self.evaluations >= self.max_evaluations:
            raise RuntimeError("true-evaluation budget exhausted")
        feasible = coerce_variables(point, self.bounds, self.variable_types)
        value = float(self.objective(np.asarray(feasible, dtype=float)))
        self.evaluations += 1
        return np.asarray(feasible, dtype=float), value


def rms_distance(query: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Return pairwise root-mean-square distances without a 3D tensor."""
    left = np.atleast_2d(np.asarray(query, dtype=float))
    right = np.atleast_2d(np.asarray(reference, dtype=float))
    dimension = max(left.shape[1], 1)
    squared = (
        np.sum(left * left, axis=1, keepdims=True)
        + np.sum(right * right, axis=1)[None, :]
        - 2.0 * left @ right.T
    ) / dimension
    return np.sqrt(np.maximum(squared, 0.0))


def min_rms_distance(
    query: np.ndarray,
    reference: np.ndarray,
    max_block_elements: int = 131_072,
) -> np.ndarray:
    """Return each query point's nearest-reference RMS distance in blocks.

    Surrogate-assisted optimizers only need the row-wise minimum in many
    novelty rules.  Materialising the complete ``n_query x n_reference``
    distance matrix becomes unnecessarily expensive once a long archive is
    accumulated.  This routine preserves the exact result while bounding the
    temporary matrix size.
    """
    left = np.atleast_2d(np.asarray(query, dtype=float))
    right = np.atleast_2d(np.asarray(reference, dtype=float))
    if left.shape[1] != right.shape[1]:
        raise ValueError("query and reference must have the same dimension")
    if len(right) == 0:
        raise ValueError("reference must contain at least one point")
    block_limit = max(1, int(max_block_elements))
    block_size = max(1, block_limit // max(len(left), 1))
    nearest = np.full(len(left), np.inf, dtype=float)
    for start in range(0, len(right), block_size):
        block = rms_distance(left, right[start : start + block_size])
        nearest = np.minimum(nearest, np.min(block, axis=1))
    return nearest


def active_training_set(
    points: np.ndarray,
    values: np.ndarray,
    max_samples: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep a transparent mixture of objective elites and recent evidence."""
    x = np.asarray(points, dtype=float)
    y = np.asarray(values, dtype=float)
    limit = min(int(max_samples), len(y))
    if limit == len(y):
        indices = np.arange(len(y), dtype=int)
    else:
        elite_count = max(1, limit // 2)
        elite = np.argsort(y, kind="stable")[:elite_count]
        recent = np.arange(max(0, len(y) - (limit - elite_count)), len(y))
        indices = np.unique(np.concatenate([elite, recent]))
        if len(indices) < limit:
            remaining = np.setdiff1d(np.arange(len(y)), indices, assume_unique=False)
            indices = np.concatenate([indices, remaining[: limit - len(indices)]])
    return x[indices], y[indices], indices


__all__ = [
    "EvaluationBudget",
    "active_training_set",
    "coerce_variables",
    "from_normalized",
    "latin_hypercube",
    "min_rms_distance",
    "normalized_coordinates",
    "rms_distance",
]
