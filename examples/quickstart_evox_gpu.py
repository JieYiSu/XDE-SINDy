"""Minimal EvoX Algorithm/Problem/Workflow integration example for XDE-SINDy.

Requires EvoX >= 1.4.0, PyTorch, and (for CUDA execution) a compatible CuPy build.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from algorithms.xde_sindy import XDESindy
from algorithms.xde_sindy.evox_adapter import (
    EvoXObjectiveBridge,
    EvoXProblemAdapter,
    EvoXXDESindy,
)


def ackley_torch(population: torch.Tensor) -> torch.Tensor:
    mean_square = torch.mean(population**2, dim=1)
    mean_cosine = torch.mean(torch.cos(2.0 * torch.pi * population), dim=1)
    return (
        -20.0 * torch.exp(-0.2 * torch.sqrt(mean_square))
        - torch.exp(mean_cosine)
        + 20.0
        + 2.718281828459045
    )


def main() -> None:
    import evox
    from evox.workflows import EvalMonitor, StdWorkflow

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backend = "cuda" if device.type == "cuda" else "cpu"
    dimension = 10
    bounds = [(-32.768, 32.768)] * dimension

    problem = EvoXProblemAdapter(ackley_torch, dimension=dimension)
    bridge = EvoXObjectiveBridge(device=device)
    engine = XDESindy(
        objective=bridge,
        bounds=bounds,
        population_size=40,
        max_evaluations=200,
        surrogate_start=40,
        real_batch_size=8,
        compute_backend=backend,
        gpu_objective=(device.type == "cuda"),
        random_state=7,
    )
    algorithm = EvoXXDESindy(engine=engine, objective_bridge=bridge)
    monitor = EvalMonitor(topk=1)
    workflow = StdWorkflow(algorithm, problem, monitor=monitor, device=device)
    workflow.init_step()

    print(
        {
            "evox_version": getattr(evox, "__version__", "unknown"),
            "device": str(device),
            "evaluations": int(workflow.algorithm.result.evaluations),
            "best_f": float(workflow.algorithm.result.fun),
        }
    )


if __name__ == "__main__":
    main()
