"""Qualification contract for calibration-backed local restoration.

The contract deliberately evaluates whether restoration can recover a trusted
clean operating behaviour.  It does not use final-test labels or poison masks
and does not promise that removing a trigger will beat a fortuitously improved
raw prediction on every individual attacked record.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RestorationEvidence:
    calibration_mae: float
    residual_candidates: int
    probe_repair_rate: float
    input_restoration_fraction: float
    tps_restoration_fraction: float
    proposed_action_rate: float
    coverage_ratio: float = 0.0


@dataclass(frozen=True)
class RestorationDecision:
    enabled: bool
    reason: str


@dataclass(frozen=True)
class StressQualificationEvidence:
    calibration_mae: float
    minimum_probe_repair_rate: float
    minimum_input_restoration_fraction: float
    minimum_tps_restoration_fraction: float
    proposed_action_rate: float


def qualify_stress_restoration(
    evidence: StressQualificationEvidence,
    *,
    maximum_calibration_mae: float = 0.04,
    minimum_probe_repair_rate: float = 0.50,
    minimum_input_restoration_fraction: float = 0.50,
    minimum_tps_restoration_fraction: float = 0.50,
    declared_risk_budget: float = 0.20,
    action_rate_margin: float = 0.05,
) -> RestorationDecision:
    """Qualify a gate with trusted SOH and an attack-agnostic stress bank."""
    checks = (
        (evidence.calibration_mae <= maximum_calibration_mae,
         "calibration_mae_exceeds_limit"),
        (evidence.minimum_probe_repair_rate >= minimum_probe_repair_rate,
         "stress_probe_repair_below_limit"),
        (evidence.minimum_input_restoration_fraction
         >= minimum_input_restoration_fraction,
         "stress_input_restoration_below_limit"),
        (evidence.minimum_tps_restoration_fraction
         >= minimum_tps_restoration_fraction,
         "stress_prediction_restoration_below_limit"),
        (evidence.proposed_action_rate
         <= declared_risk_budget + action_rate_margin,
         "proposed_action_rate_exceeds_budget"),
    )
    for passed, reason in checks:
        if not passed:
            return RestorationDecision(False, reason)
    return RestorationDecision(True, "qualified")


def qualify_restoration(
    evidence: RestorationEvidence,
    *,
    maximum_calibration_mae: float = 0.04,
    minimum_residual_candidates: int = 3,
    minimum_probe_repair_rate: float = 0.45,
    minimum_input_restoration_fraction: float = 0.50,
    minimum_tps_restoration_fraction: float = 0.50,
    declared_risk_budget: float = 0.20,
    action_rate_margin: float = 0.05,
    maximum_coverage_ratio: float = 4.0,
) -> RestorationDecision:
    """Return a deterministic qualification decision from label-safe evidence."""
    checks = (
        (
            evidence.calibration_mae <= maximum_calibration_mae,
            "calibration_mae_exceeds_limit",
        ),
        (
            evidence.residual_candidates >= minimum_residual_candidates,
            "insufficient_update_residuals",
        ),
        (
            evidence.probe_repair_rate >= minimum_probe_repair_rate,
            "probe_repair_rate_below_limit",
        ),
        (
            evidence.input_restoration_fraction
            >= minimum_input_restoration_fraction,
            "input_restoration_below_limit",
        ),
        (
            evidence.tps_restoration_fraction
            >= minimum_tps_restoration_fraction,
            "prediction_restoration_below_limit",
        ),
        (
            evidence.proposed_action_rate
            <= declared_risk_budget + action_rate_margin,
            "proposed_action_rate_exceeds_budget",
        ),
        (
            evidence.coverage_ratio <= maximum_coverage_ratio,
            "calibration_coverage_exceeded",
        ),
    )
    for passed, reason in checks:
        if not passed:
            return RestorationDecision(False, reason)
    return RestorationDecision(True, "qualified")
