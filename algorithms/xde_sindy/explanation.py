"""Flowchart-aligned execution explanations for XDE-SINDy.

The builder reports evidence already produced by the optimizer. It does not
introduce a new search rule, infer physical causality from coefficients, or
reconstruct unobserved objective values.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping, Sequence

import numpy as np


FLOW_STAGE_NUMBERS = tuple(str(index) for index in range(1, 12))


def _finite(value: Any) -> Any:
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (int, np.integer, bool, str)) or value is None:
        return value.item() if isinstance(value, np.generic) else value
    if isinstance(value, np.ndarray):
        return [_finite(item) for item in value.tolist()]
    if isinstance(value, Mapping):
        return {str(key): _finite(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [_finite(item) for item in value]
    return value


def _stage(status: str, rule: str, evidence: Mapping[str, Any], limitations: str) -> dict[str, Any]:
    return {
        "status": status,
        "rule": rule,
        "evidence": _finite(dict(evidence)),
        "limitations": limitations,
    }


def _candidate_reason(selection: Mapping[str, Any], candidate_index: int) -> str:
    if candidate_index == selection.get("predicted_best_index"):
        return "mandatory_predicted_best_confirmation"
    if (
        selection.get("forced_high_uncertainty")
        and candidate_index == selection.get("high_uncertainty_index")
    ):
        return "mandatory_high_uncertainty_audit"
    if (
        selection.get("forced_global_champion")
        and candidate_index == selection.get("global_champion_index")
    ):
        return "mandatory_full_dimensional_exploration"
    if candidate_index in selection.get("proxy_exploitation_indices", []):
        return "trusted_proxy_exploitation"
    if candidate_index in selection.get("in_trust_indices", []):
        return "trusted_candidate_ranked_by_acquisition"
    return "risk_or_diversity_fill"


def _ledger_value(optimizer: Any, generation: int, candidate_index: int) -> dict[str, Any]:
    for record in reversed(getattr(optimizer, "candidate_archive", [])):
        if (
            int(record.get("generation", -1)) == int(generation)
            and int(record.get("candidate_index", -2)) == int(candidate_index)
        ):
            return {
                "true_evaluated": bool(record.get("true_evaluated", False)),
                "true_value": record.get("true_value"),
                "actual_improvement": record.get("actual_improvement"),
                "final_confirmation": bool(record.get("final_confirmation", False)),
            }
    return {
        "true_evaluated": False,
        "true_value": None,
        "actual_improvement": None,
        "final_confirmation": False,
    }


def _selected_candidates(optimizer: Any) -> list[dict[str, Any]]:
    selections = getattr(optimizer, "real_selection_audit_records", [])
    if not selections:
        return []
    selection = selections[-1]
    generation = int(selection.get("generation", -1))
    selected = []
    for item in selection.get("selected_candidates", []):
        candidate_index = int(item.get("candidate_index", -1))
        ledger = _ledger_value(optimizer, generation, candidate_index)
        selected.append(
            {
                **dict(item),
                **ledger,
                "selection_reason": _candidate_reason(selection, candidate_index),
            }
        )
    return selected


def _term_evidence(objective_report: Mapping[str, Any]) -> list[dict[str, Any]]:
    terms = objective_report.get("term_interpretations", [])
    selected = [item for item in terms if item.get("selected")]
    if not selected:
        selected = [
            item
            for item in terms
            if abs(float(item.get("coefficient", 0.0) or 0.0)) > 1e-10
        ]
    return [
        {
            "term": item.get("term"),
            "coefficient": item.get("coefficient"),
            "selection_frequency": item.get("selection_frequency"),
            "interpretation": item.get("interpretation"),
            "variables": item.get("variables", []),
            "feature_value": item.get("feature_value"),
            "transformed_contribution": item.get("transformed_contribution"),
            "evidence_type": "ensemble_selection_and_local_formula_contribution",
        }
        for item in selected
    ]


def build_flow_explanation(
    optimizer: Any,
    objective_report: Mapping[str, Any],
    point: np.ndarray,
) -> dict[str, Any]:
    """Build the execution explanation corresponding to flowchart stages 1–11."""
    history = list(getattr(optimizer, "history", []))
    last_history = history[-1] if history else {}
    diagnostics = getattr(optimizer, "last_stagnation_diagnostics", {}) or {}
    selected_candidates = _selected_candidates(optimizer)
    final_confirmation = deepcopy(getattr(optimizer, "final_confirmation_record", {}))
    backend = getattr(optimizer, "compute_backend", None)
    backend_audit = {} if backend is None else backend.audit()
    selection_audit = getattr(optimizer.surrogate, "selection_audit", lambda: {})()

    stages = {
        "1": _stage(
            "completed",
            "Configure bounds, objective interface, FE budget, backend, and search controls.",
            {
                "dimension": int(optimizer.dimension),
                "bounds": np.asarray(optimizer.bounds, dtype=float),
                "max_evaluations": int(optimizer.max_evaluations),
                "population_size": int(optimizer.population_size),
                "reserve_final_evaluation": bool(optimizer.reserve_final_evaluation),
                "compute_backend": backend_audit,
            },
            "Configuration evidence records the implemented problem boundary and does not establish objective semantics.",
        ),
        "2": _stage(
            "completed" if getattr(optimizer, "initial_design_size", 0) else "not_started",
            "Query the true objective on the initial design before surrogate ranking is enabled.",
            {
                "initial_design_size": int(getattr(optimizer, "initial_design_size", 0)),
                "initial_sampling": "Latin hypercube population followed by configured extra design points",
                "true_evaluation_rule": "initial points enter archive_y only after objective evaluation",
            },
            "The initial design provides labelled observations but cannot identify an unrestricted high-dimensional response.",
        ),
        "3": _stage(
            "completed" if getattr(optimizer, "archive_y", []) else "not_started",
            "Build the labelled archive from true objective values and keep virtual trials outside supervised fitting.",
            {
                "archive_size": int(len(getattr(optimizer, "archive_y", []))),
                "archive_rule": "only true objective evaluations enter archive_x and archive_y",
                "best_true_value": (
                    float(np.min(optimizer.archive_y)) if optimizer.archive_y else None
                ),
            },
            "The archive is observational data collected by the adaptive search and is not an independent validation set.",
        ),
        "4": _stage(
            "completed" if bool(getattr(optimizer.surrogate, "fitted", False)) else "skipped",
            "Fit the sparse normalized dictionary ensemble and expose term stability, coefficients, and local contributions.",
            {
                "formula_text": objective_report.get("formula_text", ""),
                "diagnostics": objective_report.get("diagnostics", {}),
                "term_evidence": _term_evidence(objective_report),
                "selection_audit": selection_audit,
                "dictionary_configuration": {
                    "include_aggregate_terms": bool(
                        getattr(optimizer, "include_aggregate_terms", False)
                    ),
                    "terms": list(getattr(optimizer.surrogate.library, "names", [])),
                },
            },
            "Stable terms describe repeated associations in the sampled archive. They are not physical causal laws.",
        ),
        "5": _stage(
            "completed" if history else "not_started",
            "Generate DE and trust-region candidates using the current policy, archive, and fitted surrogate.",
            {
                "last_candidate_pool_size": last_history.get("candidate_pool_size"),
                "candidate_records_total": int(
                    getattr(optimizer, "candidate_archive_total_count", 0)
                ),
                "candidate_provenance": "DE strategy, F/CR values, parent index, trust-region flag, and full-dimensional flag are recorded per candidate",
                "trust_region": deepcopy(getattr(optimizer, "last_trust_region_report", {})),
            },
            "Candidate generation is a search operation. A candidate's presence does not imply that it was evaluated by the true objective.",
        ),
        "6": _stage(
            "completed" if selected_candidates else "skipped",
            "Rank candidates by predicted value, predicted gain, uncertainty, archive distance, trust gate, and coverage quotas.",
            {
                "selected_candidates": selected_candidates,
                "selection_rule": (
                    "predicted best is mandatory; high uncertainty and full-dimensional exploration are audited when their triggers fire; "
                    "proxy exploitation requires the trust gate; remaining slots use gain, risk, and diversity rules"
                ),
                "last_selection_audit": deepcopy(
                    getattr(optimizer, "real_selection_audit_records", [])[-1]
                    if getattr(optimizer, "real_selection_audit_records", [])
                    else {}
                ),
            },
            "Selection evidence explains implemented ranking and quota rules. It does not prove that the surrogate ranking is accurate outside the archive.",
        ),
        "7": _stage(
            "completed" if getattr(optimizer, "archive_y", []) else "not_started",
            "Spend true FE on the selected batch and write the observed values back to candidate records.",
            {
                "total_true_evaluations": int(len(getattr(optimizer, "archive_y", []))),
                "last_batch_size": last_history.get("real_evaluations"),
                "true_label_feedback": "prediction error, actual improvement, replacement, and constraint violation are recorded after each selected FE",
            },
            "True evaluation feedback is available only for selected candidates and does not retroactively validate unselected virtual trials.",
        ),
        "8": _stage(
            "completed" if history else "not_started",
            "Update DE strategy memory, archive state, trust-region scale, and policy supervision from true outcomes.",
            {
                "last_online_state": {
                    key: last_history.get(key)
                    for key in (
                        "F", "CR", "improved_trials", "improvement_rate", "trust_region_scale",
                        "shade_memory_F", "shade_memory_CR", "de_archive_size",
                        "strategy_1_probability", "strategy_2_probability",
                        "strategy_3_probability", "strategy_4_probability",
                    )
                    if key in last_history
                },
                "policy_feedback_count": int(
                    len(getattr(optimizer, "policy_feedback_archive", []))
                ),
                "update_rule": "F/CR policy supervision and DE success memory use true-evaluated parent-beating offspring",
            },
            "Online updates are empirical feedback rules. They do not identify an invariant causal parameter effect.",
        ),
        "9": _stage(
            "completed" if diagnostics else "skipped",
            "Sense stagnation from observed objective dispersion, surrogate error, and model quality before changing search tolerance or restart state.",
            {
                "diagnostics": deepcopy(diagnostics),
                "history_metrics": {
                    key: last_history.get(key)
                    for key in (
                        "stagnation", "stagnation_tolerance", "stagnation_observed_iqr",
                        "stagnation_surrogate_error", "surrogate_quality", "surrogate_cv_rmse",
                        "stagnation_restarts", "stagnation_restart_evaluations",
                    )
                    if key in last_history
                },
            },
            "Stagnation sensing is a control diagnostic derived from the current archive and model residuals.",
        ),
        "10": _stage(
            "completed" if final_confirmation else "skipped",
            "Use the reserved final true FE to confirm the surrogate-selected candidate before returning the result.",
            {
                "true_value": final_confirmation.get("true_value"),
                "predicted": final_confirmation.get("predicted"),
                "uncertainty": final_confirmation.get("uncertainty"),
                "prediction_error": final_confirmation.get("prediction_error"),
                "confirmation_record": final_confirmation,
            },
            "A single confirmation point measures one local prediction error and cannot establish global ranking fidelity.",
        ),
        "11": _stage(
            "completed",
            "Return the best true-evaluated point together with the formula, candidate provenance, feedback state, and limitations.",
            {
                "best_x": np.asarray(point, dtype=float),
                "best_true_value": (
                    float(np.min(optimizer.archive_y)) if optimizer.archive_y else None
                ),
                "evaluations": int(len(getattr(optimizer, "archive_y", []))),
                "audit_sections": [
                    "configuration", "archive", "formula", "candidate_selection",
                    "online_state", "stagnation", "final_confirmation",
                ],
            },
            "The returned explanation is an execution trace with statistical associations. It is not a physical intervention explanation.",
        ),
    }
    return {
        "flowchart": {
            "name": "XDE-SINDy 11-stage execution trace",
            "stage_numbers": list(FLOW_STAGE_NUMBERS),
            "source": "experiments.xde_sindy_flowchart.FLOW_STAGES",
        },
        "scope": {
            "causal_claims": False,
            "interpretation_boundary": (
                "The trace explains observed association, candidate ranking, true-evaluation feedback, "
                "and online control decisions inside the implemented flowchart."
            ),
            "true_evaluation_boundary": "Only archive_y, candidate true_value, and final confirmation are true objective observations.",
        },
        "stages": stages,
    }


__all__ = ["FLOW_STAGE_NUMBERS", "build_flow_explanation"]
