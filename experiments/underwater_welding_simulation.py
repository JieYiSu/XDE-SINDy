"""Reduced-order underwater welding robot digital-twin optimization with XDE-SINDy.

Implements a 14-variable coupled kinematic-thermal simulation chain:
  * six-axis serial manipulator with standard Denavit-Hartenberg forward kinematics;
  * joint-corridor, workspace-radius, floor-clearance, collision, and seam-tracking constraints;
  * moving Rosenthal heat-source field with water-side convective cooling;
  * continuous linear-interpolated melt-pool width/depth, arc stability, and porosity models;
  * nondimensional constrained single-objective quality/energy/trajectory score.

Because this is a reduced-order multiphysics model, physical deployment on actual
underwater wet-welding hardware still requires experimental coupon calibration of
heat-transfer efficiency, hydrodynamic cooling, and bead metallurgy.

Usage:
    python experiments/underwater_welding_simulation.py
    python experiments/underwater_welding_simulation.py --repeats 5 --evaluations 300
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from algorithms.xde_sindy import XDESindy  # noqa: E402


@dataclass(frozen=True)
class DigitalTwinConfig:
    """Calibratable reduced-order physics and robot parameters."""

    ambient_temperature_c: float = 4.0
    liquidus_temperature_c: float = 1450.0
    thermal_conductivity_w_mk: float = 25.0
    density_kg_m3: float = 7800.0
    heat_capacity_j_kgk: float = 600.0
    water_convection_w_m2k: float = 1500.0
    arc_efficiency: float = 0.72
    rosenthal_scale: float = 0.32
    weld_length_m: float = 0.16
    path_points: int = 24
    workpiece_x_m: float = 0.55
    workpiece_y_m: float = -0.28
    workpiece_z_m: float = 0.16
    desired_tool_axis_y: float = -1.0
    target_width_mm: float = 4.5
    target_depth_mm: float = 2.4
    max_trajectory_error_mm: float = 2.0
    collision_radius_m: float = 0.045
    workspace_radius_m: float = 0.82


# Six robot joints bounded within an operational fine-tuning corridor (+/- 0.45 rad)
# around the nominal taught seam pose, clipped to hardware joint limits, followed by
# eight arc-welding process and torch-controller parameters.
_Q_NOMINAL = (-6.8e-06, -0.17265251, 0.37871562, -0.13190805, -0.00864597, -1.58686111)
_JOINT_HW_BOUNDS = [
    (-np.pi, np.pi),
    (-1.45, 1.45),
    (-1.60, 1.60),
    (-np.pi, np.pi),
    (-1.45, 1.45),
    (-np.pi, np.pi),
]
_JOINT_CORRIDOR = 0.45

VARIABLES = [
    (
        f"q{idx + 1}_rad",
        float(max(lo, _Q_NOMINAL[idx] - _JOINT_CORRIDOR)),
        float(min(hi, _Q_NOMINAL[idx] + _JOINT_CORRIDOR)),
    )
    for idx, (lo, hi) in enumerate(_JOINT_HW_BOUNDS)
] + [
    ("current_A", 80.0, 220.0),
    ("voltage_V", 16.0, 32.0),
    ("travel_speed_mm_s", 1.0, 12.0),
    ("wire_feed_mm_s", 20.0, 160.0),
    ("torch_angle_deg", -20.0, 20.0),
    ("shielding_flow_L_min", 8.0, 30.0),
    ("stand_off_mm", 8.0, 20.0),
    ("weave_amplitude_mm", 0.0, 8.0),
]

LABELS = [name for name, _low, _high in VARIABLES]
BOUNDS = [(float(low), float(high)) for _name, low, high in VARIABLES]
JOINT_LOWER = np.asarray([b[0] for b in BOUNDS[:6]], dtype=float)
JOINT_UPPER = np.asarray([b[1] for b in BOUNDS[:6]], dtype=float)

DEFAULT_REPEATS = 20
DEFAULT_EVALUATIONS = 300
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "underwater_welding_digital_twin.json"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "outputs" / "underwater_welding" / "xde_sindy_runs.csv"


def _dh(a: float, alpha: float, d: float, theta: float) -> np.ndarray:
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array(
        [
            [ct, -st * ca, st * sa, a * ct],
            [st, ct * ca, -ct * sa, a * st],
            [0.0, sa, ca, d],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def _melt_dimensions(
    lateral: np.ndarray,
    depth: np.ndarray,
    temperature: np.ndarray,
    threshold: float,
) -> tuple[float, float]:
    """Estimate continuous melt-pool width and depth via linear liquidus-crossing interpolation."""
    lateral = np.asarray(lateral, dtype=float)
    depth = np.asarray(depth, dtype=float)
    temperature = np.asarray(temperature, dtype=float)
    if temperature.shape != (len(depth), len(lateral)):
        raise ValueError("temperature must have shape (len(depth), len(lateral))")
    if float(np.max(temperature)) < threshold:
        return 0.0, 0.0

    def crossing(left_value: float, right_value: float, left_axis: float, right_axis: float) -> float:
        denominator = right_value - left_value
        if abs(denominator) <= 1e-12:
            return float((left_axis + right_axis) / 2.0)
        fraction = np.clip((threshold - left_value) / denominator, 0.0, 1.0)
        return float(left_axis + fraction * (right_axis - left_axis))

    width_m = 0.0
    for row in temperature:
        molten = np.flatnonzero(row >= threshold)
        if molten.size == 0:
            continue
        first, last = int(molten[0]), int(molten[-1])
        left = float(lateral[first])
        right = float(lateral[last])
        if first > 0:
            left = crossing(row[first - 1], row[first], lateral[first - 1], lateral[first])
        if last < len(lateral) - 1:
            right = crossing(row[last], row[last + 1], lateral[last], lateral[last + 1])
        width_m = max(width_m, right - left)

    depth_m = 0.0
    for column in temperature.T:
        molten = np.flatnonzero(column >= threshold)
        if molten.size == 0:
            continue
        last = int(molten[-1])
        bottom = float(depth[last])
        if last < len(depth) - 1:
            bottom = crossing(column[last], column[last + 1], depth[last], depth[last + 1])
        depth_m = max(depth_m, bottom)

    return float(width_m * 1000.0), float(depth_m * 1000.0)


class UnderwaterWeldingDigitalTwin:
    """Six-axis robot and moving Rosenthal thermal underwater welding digital twin."""

    _a = np.asarray([0.0, 0.30, 0.25, 0.0, 0.0, 0.0], dtype=float)
    _alpha = np.asarray([np.pi / 2, 0.0, 0.0, np.pi / 2, -np.pi / 2, 0.0], dtype=float)
    _d = np.asarray([0.28, 0.0, 0.0, 0.18, 0.12, 0.10], dtype=float)

    def __init__(self, config: DigitalTwinConfig | None = None):
        self.config = config or DigitalTwinConfig()
        self._lateral = np.linspace(-0.014, 0.014, 29)
        self._depth = np.linspace(0.0, 0.012, 25)

    def forward_kinematics(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        transform = np.eye(4)
        points = [transform[:3, 3].copy()]
        for a, alpha, d, theta in zip(self._a, self._alpha, self._d, q):
            transform = transform @ _dh(a, alpha, d, theta)
            points.append(transform[:3, 3].copy())
        return transform, np.asarray(points)

    def _robot_constraints(self, q: np.ndarray, tip: np.ndarray, link_points: np.ndarray) -> dict[str, float]:
        cfg = self.config
        joint_violation = float(
            np.sum(np.maximum(JOINT_LOWER - q, 0.0) ** 2 + np.maximum(q - JOINT_UPPER, 0.0) ** 2)
        )
        workspace_violation = float(max(0.0, np.linalg.norm(tip) - cfg.workspace_radius_m) ** 2)
        arm_points = link_points[1:]
        floor_violation = float(np.sum(np.maximum(0.025 - arm_points[:, 2], 0.0) ** 2))
        workpiece_axis = np.asarray([cfg.workpiece_x_m, cfg.workpiece_y_m, cfg.workpiece_z_m])
        collision_points = link_points[:-1]
        radial = np.linalg.norm(collision_points[:, :2] - workpiece_axis[:2], axis=1)
        collision_violation = float(np.sum(np.maximum(cfg.collision_radius_m - radial, 0.0) ** 2))
        return {
            "joint_violation": joint_violation,
            "workspace_violation": workspace_violation,
            "floor_violation": floor_violation,
            "collision_violation": collision_violation,
        }

    def _target_path(self, weave_amplitude_mm: float) -> np.ndarray:
        cfg = self.config
        s = np.linspace(0.0, 1.0, cfg.path_points)
        return np.column_stack(
            [
                cfg.workpiece_x_m + cfg.weld_length_m * (s - 0.5),
                cfg.workpiece_y_m + weave_amplitude_mm * 1e-3 * np.sin(2.0 * np.pi * 2.0 * s),
                np.full_like(s, cfg.workpiece_z_m),
            ]
        )

    def _trajectory_metrics(self, x: np.ndarray, transform: np.ndarray) -> dict[str, float]:
        cfg = self.config
        path = self._target_path(float(x[13]))
        tip = transform[:3, 3]
        s = np.linspace(0.0, 1.0, cfg.path_points)
        commanded = tip[None, :] + np.column_stack(
            [
                cfg.weld_length_m * (s - 0.5),
                float(x[13]) * 1e-3 * np.sin(2.0 * np.pi * 2.0 * s),
                np.zeros_like(s),
            ]
        )
        position_error = np.linalg.norm(path - commanded, axis=1)
        tool_axis = transform[:3, 2]
        desired_axis = np.asarray([0.0, cfg.desired_tool_axis_y, 0.0])
        orientation_error = float(1.0 - np.clip(np.dot(tool_axis, desired_axis), -1.0, 1.0))
        return {
            "trajectory_error_mm": float(np.mean(position_error) * 1000.0),
            "trajectory_max_error_mm": float(np.max(position_error) * 1000.0),
            "orientation_error": orientation_error,
        }

    def _thermal_metrics(self, x: np.ndarray) -> dict[str, float]:
        cfg = self.config
        current, voltage, speed_mm_s = float(x[6]), float(x[7]), float(x[8])
        wire, torch_angle, flow, stand_off = map(float, (x[9], x[10], x[11], x[12]))
        speed_m_s = max(speed_mm_s * 1e-3, 1e-5)
        power_w = cfg.arc_efficiency * current * voltage
        conductivity = max(cfg.thermal_conductivity_w_mk, 1e-6)
        diffusivity = conductivity / (cfg.density_kg_m3 * cfg.heat_capacity_j_kgk)
        lateral, depth = np.meshgrid(self._lateral, self._depth)
        distance = np.sqrt(lateral**2 + depth**2 + (0.45e-3 + stand_off * 1e-4) ** 2)
        delta_t = cfg.rosenthal_scale * power_w / (2.0 * np.pi * conductivity * distance)
        delta_t *= np.exp(-speed_m_s * np.maximum(lateral, 0.0) / (2.0 * diffusivity + 1e-12))
        water_cooling = 1.0 / (1.0 + cfg.water_convection_w_m2k * distance / (conductivity * 1000.0))
        temperature = cfg.ambient_temperature_c + delta_t * water_cooling
        width_mm, depth_mm = _melt_dimensions(
            self._lateral, self._depth, temperature, cfg.liquidus_temperature_c
        )
        heat_input_j_mm = power_w / max(speed_mm_s, 1e-6)
        wire_match = abs(wire - 0.62 * current) / max(0.62 * current, 1.0)
        voltage_match = abs(voltage - (18.0 + 0.35 * speed_mm_s)) / 12.0
        arc_instability = float(
            np.clip(0.55 * wire_match + 0.45 * voltage_match + 0.001 * abs(torch_angle), 0.0, 2.0)
        )
        heat_ratio = heat_input_j_mm / 1000.0
        porosity = float(
            np.clip(
                0.015
                + 0.65 * np.exp(-flow / 16.0)
                + 0.18 * max(0.0, heat_ratio - 1.4)
                + 0.22 * max(0.0, 0.65 - heat_ratio),
                0.0,
                1.0,
            )
        )
        return {
            "power_w": float(power_w),
            "heat_input_j_mm": float(heat_input_j_mm),
            "melt_width_mm": width_mm,
            "melt_depth_mm": depth_mm,
            "arc_instability": arc_instability,
            "porosity_index": porosity,
            "water_cooling_factor": float(np.mean(water_cooling)),
        }

    def evaluate(self, x: np.ndarray) -> dict[str, float]:
        x = np.asarray(x, dtype=float)
        transform, link_points = self.forward_kinematics(x[:6])
        robot = self._robot_constraints(x[:6], transform[:3, 3], link_points)
        trajectory = self._trajectory_metrics(x, transform)
        thermal = self._thermal_metrics(x)
        cfg = self.config
        quality_error = ((thermal["melt_width_mm"] - cfg.target_width_mm) / cfg.target_width_mm) ** 2
        depth_error = ((thermal["melt_depth_mm"] - cfg.target_depth_mm) / cfg.target_depth_mm) ** 2
        path_error = (trajectory["trajectory_error_mm"] / 5.0) ** 2
        energy = (thermal["heat_input_j_mm"] * cfg.weld_length_m) / 400.0
        stand_off_error = max(0.0, abs(x[12] - 13.0) - 5.0) ** 2 / 25.0
        constraint_violation = float(
            sum(robot.values())
            + max(0.0, trajectory["trajectory_max_error_mm"] - cfg.max_trajectory_error_mm) ** 2 / 100.0
        )
        score = float(
            15.0 * quality_error
            + 15.0 * depth_error
            + 2.0 * thermal["porosity_index"] ** 2
            + 1.5 * thermal["arc_instability"] ** 2
            + 2.0 * path_error
            + 0.5 * energy
            + 0.4 * stand_off_error
            + 25.0 * constraint_violation
        )
        result = {"objective": score, "constraint_violation": constraint_violation}
        result.update(robot)
        result.update(trajectory)
        result.update(thermal)
        return result

    def objective(self, x: np.ndarray) -> float:
        return float(self.evaluate(x)["objective"])


def optimize_xde_sindy(
    twin: UnderwaterWeldingDigitalTwin,
    rng: np.random.Generator,
    evaluations: int = DEFAULT_EVALUATIONS,
) -> tuple[float, np.ndarray, int, dict[str, object]]:
    optimizer = XDESindy(
        objective=twin.objective,
        bounds=BOUNDS,
        variable_labels=LABELS,
        population_size=min(28, max(12, evaluations // 8)),
        max_evaluations=evaluations,
        surrogate_start=min(48, max(16, evaluations // 4)),
        real_batch_size=4,
        max_surrogate_samples=min(256, evaluations),
        surrogate_samples_per_dimension=2.0,
        compute_backend="cpu",
        random_state=int(rng.integers(0, 2**31 - 1)),
        relative_improvement_mode="auto",
    )
    result = optimizer.minimize()
    exp = optimizer.explain(result.x)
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
        "improvement_terms": exp.get("global", {}).get("improvement_terms", []),
    }
    return float(result.fun), np.asarray(result.x, dtype=float), int(result.evaluations), audit


def load_config(path: Path | str | None) -> DigitalTwinConfig:
    if not path:
        return DigitalTwinConfig()
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    valid = set(DigitalTwinConfig.__dataclass_fields__)
    unknown = sorted(set(payload) - valid)
    if unknown:
        raise ValueError(f"Unknown digital-twin parameters: {unknown}")
    return DigitalTwinConfig(**payload)


def run(
    repeats: int = DEFAULT_REPEATS,
    evaluations: int = DEFAULT_EVALUATIONS,
    output: Path = DEFAULT_OUTPUT_PATH,
    config: DigitalTwinConfig | None = None,
) -> Path:
    cfg = config or DigitalTwinConfig()
    output.parent.mkdir(parents=True, exist_ok=True)
    twin = UnderwaterWeldingDigitalTwin(cfg)
    rows = []
    audits = []
    for repeat in range(1, repeats + 1):
        started = time.perf_counter()
        value, best_x, used_evals, audit = optimize_xde_sindy(
            twin, np.random.default_rng(7000 + repeat), evaluations
        )
        audits.append({"repeat": repeat, **audit})
        metrics = twin.evaluate(best_x)
        rows.append(
            {
                "repeat": repeat,
                "best_f": value,
                "evaluations": used_evals,
                "seconds": round(time.perf_counter() - started, 4),
                "constraint_violation": metrics["constraint_violation"],
                "melt_width_mm": metrics["melt_width_mm"],
                "melt_depth_mm": metrics["melt_depth_mm"],
                "porosity_index": metrics["porosity_index"],
                "trajectory_error_mm": metrics["trajectory_error_mm"],
                "best_x": json.dumps(best_x.tolist()),
            }
        )

    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    output.with_name(output.stem + "_audit.json").write_text(
        json.dumps(audits, indent=2), encoding="utf-8"
    )
    output.with_name(output.stem + "_model.json").write_text(
        json.dumps(
            {
                "model": "reduced_order_underwater_welding_digital_twin",
                "calibration_required": True,
                "config": asdict(cfg),
                "variables": [{"name": n, "lower": lo, "upper": hi} for n, lo, hi in VARIABLES],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    objs = [r["best_f"] for r in rows]
    widths = [r["melt_width_mm"] for r in rows]
    depths = [r["melt_depth_mm"] for r in rows]
    errs = [r["trajectory_error_mm"] for r in rows]
    print(
        f"[Underwater Welding] median J={np.median(objs):.2f}, "
        f"width={np.median(widths):.2f} mm, depth={np.median(depths):.2f} mm, "
        f"path_err={np.median(errs):.2f} mm over {repeats} runs."
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Run XDE-SINDy on the underwater welding digital twin.")
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--evaluations", type=int, default=DEFAULT_EVALUATIONS)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()

    out = run(
        repeats=args.repeats,
        evaluations=args.evaluations,
        output=args.output,
        config=load_config(args.config),
    )
    print(f"Wrote underwater welding results to {out}")


if __name__ == "__main__":
    main()
