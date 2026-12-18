"""Benchmark factories used by the controlled experiment protocols.

The original recipe used only EvoX's seven unshifted numerical functions. The
adapters below keep one batch-evaluation boundary for EvoX's basic functions,
the optional Opfunu CEC suites, and the built-in CEC2022 problem class. CEC2022
is loaded from the installed EvoX package and supports dimensions 2, 10, and
20. Its F6-F8 problems are defined at dimensions 10 and 20 only.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Callable

import numpy as np


@dataclass
class EvoXBenchmark:
    problem_id: str
    dimension: int
    problem: Any
    bounds: np.ndarray
    name: str
    optimal_value: float = 0.0
    reference_kind: str = "EvoX numerical benchmark"
    instance_seed: int = 0
    benchmark_version: str = "EvoX 1.4.0"
    variable_types: np.ndarray | None = None
    benchmark_suite: str = "evox"
    evaluations: int = 0

    @property
    def evaluate_torch(self) -> Callable[[Any], Any]:
        return self.problem.evaluate

    def reset(self) -> None:
        self.evaluations = 0

    def evaluate_batch(self, points: np.ndarray) -> np.ndarray:
        import torch

        values = torch.as_tensor(np.asarray(points, dtype=float), dtype=torch.float64)
        result = self.problem.evaluate(values).detach().cpu().numpy().reshape(-1)
        self.evaluations += int(len(values))
        return result

    def evaluate_batch_device(self, points: np.ndarray, *, backend: Any) -> Any:
        import torch

        if not backend.cuda_enabled or not bool(
            getattr(self.problem, "supports_device_evaluation", True)
        ):
            return self.evaluate_batch(points)
        tensor = torch.as_tensor(
            np.asarray(points, dtype=float),
            dtype=torch.float64,
            device=f"cuda:{backend.device_index}",
        )
        result = self.problem.evaluate(tensor)
        self.evaluations += int(tensor.shape[0])
        import cupy as cp

        return cp.from_dlpack(result.detach())

    def __call__(self, point: np.ndarray) -> float:
        return float(self.evaluate_batch(np.asarray(point).reshape(1, -1))[0])


_BENCHMARKS: dict[str, tuple[Any, float, float]] = {}


def _load_benchmarks() -> dict[str, tuple[Any, float, float]]:
    if _BENCHMARKS:
        return _BENCHMARKS
    from evox.problems.numerical import (
        Ackley,
        Griewank,
        Rastrigin,
        Rosenbrock,
        Sphere,
        Ellipsoid,
        Schwefel,
    )

    _BENCHMARKS.update(
        {
            "sphere": (Sphere, -5.12, 5.12),
            "ackley": (Ackley, -32.768, 32.768),
            "rastrigin": (Rastrigin, -5.12, 5.12),
            "rosenbrock": (Rosenbrock, -5.0, 10.0),
            "griewank": (Griewank, -600.0, 600.0),
            "ellipsoid": (Ellipsoid, -5.12, 5.12),
            "schwefel": (Schwefel, -500.0, 500.0),
        }
    )
    return _BENCHMARKS


class _OpfunuProblemAdapter:
    """Expose a pointwise Opfunu function through the Torch batch API."""

    supports_device_evaluation = False

    def __init__(self, function: Any) -> None:
        self.function = function

    def __getattr__(self, name: str) -> Any:
        return getattr(self.function, name)

    def evaluate(self, values: Any) -> Any:
        import torch

        is_torch = isinstance(values, torch.Tensor)
        array = values.detach().cpu().numpy() if is_torch else np.asarray(values)
        points = np.asarray(array, dtype=float).reshape(-1, array.shape[-1])
        result = np.asarray(
            [self.function.evaluate(point) for point in points], dtype=float
        )
        if not is_torch:
            return result
        return torch.as_tensor(result, dtype=values.dtype, device=values.device)


def _cec_function_number(problem_id: str, suite: str) -> int:
    match = re.fullmatch(r"f?0*(\d+)", str(problem_id).strip().lower())
    if match is None:
        raise ValueError(
            f"{suite} function ids must use F1, F2, ... notation, got {problem_id!r}"
        )
    number = int(match.group(1))
    maximum = {"cec2010": 20, "cec2013": 28, "cec2022": 12}[suite]
    if not 1 <= number <= maximum:
        raise ValueError(
            f"{suite} supports function ids F1 through F{maximum}, got F{number}"
        )
    return number


class _CEC2022ProblemAdapter:
    """Keep EvoX CEC2022 tensors on CPU for the controlled protocol."""

    supports_device_evaluation = False

    def __init__(self, problem: Any) -> None:
        self.problem = problem

    def evaluate(self, values: Any) -> Any:
        import torch

        if isinstance(values, torch.Tensor):
            target_device = values.device
            cpu_values = values.detach().cpu().to(dtype=torch.float32)
        else:
            target_device = torch.device("cpu")
            cpu_values = torch.as_tensor(values, dtype=torch.float32)
        result = self.problem.evaluate(cpu_values)
        return result.to(target_device) if target_device.type != "cpu" else result


def _get_cec2022_benchmark(problem_id: str, dimension: int) -> EvoXBenchmark:
    from evox.problems.numerical import CEC2022

    number = _cec_function_number(problem_id, "cec2022")
    if int(dimension) not in {2, 10, 20}:
        raise ValueError(
            f"CEC2022 dimensions must be 2, 10, or 20, got {dimension}"
        )
    if number in {6, 7, 8} and int(dimension) == 2:
        raise ValueError("CEC2022 F6-F8 are defined only at dimensions 10 and 20")
    problem = _CEC2022ProblemAdapter(
        CEC2022(problem_number=number, dimension=int(dimension))
    )
    optimal_values = {
        1: 300.0,
        2: 400.0,
        3: 600.0,
        4: 800.0,
        5: 900.0,
        6: 1800.0,
        7: 2000.0,
        8: 2200.0,
        9: 2300.0,
        10: 2400.0,
        11: 2600.0,
        12: 2700.0,
    }
    bounds = np.tile(np.asarray([[-100.0, 100.0]], dtype=float), (int(dimension), 1))
    return EvoXBenchmark(
        problem_id=f"F{number}",
        dimension=int(dimension),
        problem=problem,
        bounds=bounds,
        name=f"EvoX CEC2022 F{number}",
        optimal_value=optimal_values[number],
        reference_kind="EvoX built-in CEC2022",
        benchmark_version="EvoX 1.4.0",
        variable_types=np.full(int(dimension), "real", dtype="<U4"),
        benchmark_suite="cec2022",
    )


def _get_cec_benchmark(problem_id: str, dimension: int, suite: str) -> EvoXBenchmark:
    try:
        import importlib

        module = importlib.import_module(f"opfunu.cec_based.{suite}")
    except ImportError as error:
        raise ImportError(
            f"{suite} experiments require opfunu==1.0.1. "
            "Install the benchmark requirements before running this suite."
        ) from error

    number = _cec_function_number(problem_id, suite)
    year = suite.removeprefix("cec")
    class_name = f"F{number}{year}"
    try:
        problem_type = getattr(module, class_name)
    except AttributeError as error:
        raise ValueError(f"{suite} does not expose {class_name}") from error

    try:
        function = problem_type(ndim=int(dimension))
    except Exception as error:
        raise ValueError(
            f"cannot construct {class_name} at dimension {dimension}: {error}"
        ) from error

    problem = _OpfunuProblemAdapter(function)
    bounds = np.asarray(function.bounds, dtype=float)
    return EvoXBenchmark(
        problem_id=f"F{number}",
        dimension=int(dimension),
        problem=problem,
        bounds=bounds,
        name=f"CEC {suite.removeprefix('cec')} {function.name}",
        optimal_value=float(function.f_global),
        reference_kind=f"CEC {suite.removeprefix('cec')} via opfunu",
        benchmark_version="opfunu 1.0.1",
        variable_types=np.full(int(dimension), "real", dtype="<U4"),
        benchmark_suite=suite,
    )


def get_evox_benchmark(
    problem_id: str,
    dimension: int,
    *,
    suite: str = "evox",
    **_: Any,
) -> EvoXBenchmark:
    """Create one benchmark problem from EvoX or a CEC suite."""
    suite = str(suite).strip().lower()
    if suite == "cec2022":
        return _get_cec2022_benchmark(problem_id, dimension)
    if suite in {"cec2010", "cec2013"}:
        return _get_cec_benchmark(problem_id, dimension, suite)
    if suite != "evox":
        raise ValueError(f"unsupported benchmark suite {suite!r}")

    key = str(problem_id).strip().lower()
    try:
        problem_type, lower, upper = _load_benchmarks()[key]
    except KeyError as error:
        raise ValueError(
            f"unsupported EvoX benchmark {problem_id!r}; "
            f"choose {sorted(_load_benchmarks())}"
        ) from error
    problem = problem_type()
    dimension = int(dimension)
    return EvoXBenchmark(
        problem_id=key,
        dimension=dimension,
        problem=problem,
        bounds=np.tile(np.asarray([[lower, upper]], dtype=float), (dimension, 1)),
        name=f"EvoX {key.title()}",
        variable_types=np.full(dimension, "real", dtype="<U4"),
        benchmark_suite="evox",
    )


__all__ = ["EvoXBenchmark", "get_evox_benchmark"]
