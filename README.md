# XDE-SINDy

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)

Official reference implementation of **XDE-SINDy**:

> **Interpretable Surrogate-Assisted Differential Evolution for Expensive Optimization**
> Chen Zhong, Jie-Yi Su, Kai-Dong Luo, Yun-Feng Peng, Min Liu, Han Xiao, and Jeng-Shyang Pan

XDE-SINDy is a white-box surrogate-assisted differential evolution (SADE) framework for computationally expensive single-objective black-box optimization. It couples:

1. **Generic hierarchical sparse response ensemble** over normalized basis functions (constant, linear, quadratic, streamed pairwise interactions, and conditional coordinate-wise harmonics) with $k$-nearest-neighbor local residual correction;
2. **Analytical quadratic trust-region proposals** derived directly in closed form from the sparse response gradient and Hessian, gated by calibrated epistemic risk;
3. **Dispersion- and cross-validation-coupled progress sensing** for stagnation detection and controlled restarts;
4. **Risk-aware sparse DE control** combining a separate sparse parent–trial gain model, closed-form $(F, CR)$ policy equations, and a guarded SHADE success-history fallback;
5. **Auditable white-box execution trace** recording active sparse terms, ensemble selection frequencies, local incumbent contributions, candidate provenance, and adaptive control policies.

---

## Repository Architecture

```text
XDE-SINDy/
├── algorithms/
│   ├── common/
│   │   ├── result.py                      # OptimizationResult data contract
│   │   └── sampling.py                    # Latin hypercube & archive sampling utilities
│   └── xde_sindy/
│       ├── core.py                        # Main XDE-SINDy loop, trust-region search & FE accounting
│       ├── dictionary.py                  # Generic normalized hierarchical basis library
│       ├── sparse.py                      # Forward residual selection, ridge refit & screening
│       ├── surrogate.py                   # Bagged sparse ensemble & k-NN residual correction
│       ├── policy.py                      # Sparse gain & closed-form (F, CR) policy models
│       ├── explanation.py                 # 11-stage white-box audit & attribution serializer
│       ├── backend.py                     # Unified NumPy (CPU) / CuPy (CUDA) array backend
│       └── evox_adapter.py                # EvoX Algorithm / Problem / StdWorkflow bridge
├── configs/
│   ├── cec2022_protocol.yml               # XDE-SINDy CEC2022 hyperparameters (F1–F12, D=10/20)
│   └── underwater_welding_digital_twin.json  # Calibrated 14-D underwater welding twin parameters
├── examples/
│   ├── quickstart_xde_sindy.py            # Minimal CPU optimization & white-box explanation example
│   └── quickstart_evox_gpu.py             # EvoX StdWorkflow integration example
├── experiments/
│   ├── evox_benchmarks.py                 # EvoX built-in CEC2022 benchmark interface
│   ├── run_cec2022.py                     # Standalone CEC2022 & ablation (FULL/A1/A2/A3) runner
│   ├── interpretability_audit.py          # Cross-run sparse attribution & per-refit evolution trace
│   ├── hyperparameter_sensitivity.py      # Controlled one-at-a-time hyperparameter sensitivity sweep
│   ├── engineering_benchmarks.py          # Constrained mechanical design benchmarks (WBD, PVD, SRD)
│   └── underwater_welding_simulation.py   # Calibrated 14-D underwater welding robot digital twin
├── tests/                                 # Unit and integration tests for XDE-SINDy & engineering models
├── CITATION.cff                           # Machine-readable citation metadata
├── LICENSE                                # Apache License 2.0
├── pyproject.toml                         # PEP 621 package configuration
├── requirements.txt                       # Core CPU dependencies
├── requirements-evox.txt                  # Optional EvoX benchmark/workflow dependency
└── requirements-gpu.txt                   # Optional CUDA/CuPy dependency
```

> **Release Scope:** To keep the repository clean, lightweight, and focused on the proposed method, generated experimental datasets (`outputs/`, `data/`, `.csv`, `.whitebox.json`) and third-party comparison baseline implementations are intentionally excluded. All XDE-SINDy experiments and engineering studies can be reproduced from scratch using the scripts in `experiments/`.

---

## Installation

### Core CPU environment (Python 3.10+)

```bash
pip install -r requirements.txt
# Or install in editable mode:
pip install -e .
```

### Optional EvoX & GPU support

To run the CEC2022 benchmark scripts (`run_cec2022.py`, `interpretability_audit.py`, `hyperparameter_sensitivity.py`) or the EvoX workflow adapter:

```bash
pip install -r requirements-evox.txt
# Optional CUDA backend (match CUDA version with your PyTorch build):
pip install -r requirements-gpu.txt
```

---

## Quickstart

```python
import numpy as np
from algorithms.xde_sindy import XDESindy

def objective(x: np.ndarray) -> float:
    return float(np.sum((np.asarray(x, dtype=float) - 1.25) ** 2))

optimizer = XDESindy(
    objective=objective,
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
audit = optimizer.explain(result.x)

print("Best objective:", result.fun)
print("Evaluations used:", result.evaluations)
print("White-box formula:", audit["formula_text"])
print("Top local contributions:", audit["local_contributions"])
```

Run the bundled examples directly:

```bash
python examples/quickstart_xde_sindy.py
python examples/quickstart_evox_gpu.py
```

---

## Reproducing XDE-SINDy Studies

All experiment scripts write generated tables and white-box JSON traces to `outputs/` (excluded via `.gitignore`).

### 1. CEC2022 benchmark & component ablations (`FULL`, `A1`, `A2`, `A3`)

```bash
# Full protocol (F1–F12, D=10 & D=20, 25 repeats, 500 FEs)
python experiments/run_cec2022.py --variant FULL

# Quick targeted subset or ablation variant (A1, A2, A3)
python experiments/run_cec2022.py --functions F4 F6 --dimensions 10 --repeats 5 --variant A1
```

### 2. White-box interpretability audit & per-refit evolution trace

```bash
python experiments/interpretability_audit.py --functions F4 F6 F8 --dimension 10 --repeats 25
```

### 3. Hyperparameter sensitivity sweep

```bash
python experiments/hyperparameter_sensitivity.py --repeats 15 --workers 4
```

### 4. Standard constrained engineering benchmarks (WBD, PVD, SRD)

```bash
python experiments/engineering_benchmarks.py --repeats 25 --evaluations 300
```

### 5. Reduced-order underwater welding robot digital twin (14-D)

```bash
python experiments/underwater_welding_simulation.py --repeats 20 --evaluations 300
```

> **Epistemic & calibration note:** Reported sparse coefficients and local contributions represent statistically learned surrogate associations within the adaptively sampled archive and exact search-control mechanics—not causal physical proofs. Transferring optimized underwater-welding parameters to physical hardware requires experimental coupon calibration.

---

## Testing

```bash
python -m unittest discover -s tests -v
# Or with pytest:
pytest -q
```

---

## Citation

If you find this repository helpful in your research, please cite the accompanying manuscript (see also [CITATION.cff](CITATION.cff)):

```bibtex
@article{zhong2026xdesindy,
  title   = {Interpretable Surrogate-Assisted Differential Evolution for Expensive Optimization},
  author  = {Zhong, Chen and Su, Jie-Yi and Luo, Kai-Dong and Peng, Yun-Feng and Liu, Min and Xiao, Han and Pan, Jeng-Shyang},
  year    = {2026},
  note    = {Preprint. Code available at https://github.com/JieYiSu/XDE-SINDy}
}
```

---

## License

This project is licensed under the **Apache License 2.0** — see [LICENSE](LICENSE) for details.
