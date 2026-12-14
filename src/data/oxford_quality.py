"""Oxford-specific, label-independent sensor quality checks."""

from __future__ import annotations

from typing import Any

import numpy as np


def sanitize_temperature(
    temperature: np.ndarray | None,
    quality_config: dict[str, Any] | None,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Sanitize physically invalid Oxford temperature samples.

    The rule is fixed by the preprocessing configuration and does not inspect
    SOH labels, attack masks, predictions, or dataset split membership.
    """

    config = quality_config or {}
    if temperature is None or not bool(config.get("enabled", False)):
        return temperature, {
            "status": "not_applied" if temperature is not None else "missing",
            "valid_fraction": 0.0 if temperature is None else 1.0,
            "repaired_points": 0,
        }

    values = np.asarray(temperature, dtype=float).copy()
    if values.ndim != 1:
        values = values.reshape(-1)

    valid_range = config.get("valid_range", [10.0, 55.0])
    lower, upper = float(valid_range[0]), float(valid_range[1])
    valid = np.isfinite(values) & (values >= lower) & (values <= upper)
    valid_fraction = float(valid.mean()) if values.size else 0.0
    invalid_count = int(values.size - valid.sum())

    if invalid_count == 0:
        return values, {
            "status": "valid",
            "valid_fraction": valid_fraction,
            "repaired_points": 0,
        }

    min_valid_fraction = float(config.get("min_valid_fraction", 0.25))
    min_valid_points = int(config.get("min_valid_points", 2))
    if valid_fraction < min_valid_fraction or int(valid.sum()) < min_valid_points:
        values[:] = np.nan
        status = "invalid_segment_to_missing"
    else:
        positions = np.arange(values.size, dtype=float)
        values[~valid] = np.interp(positions[~valid], positions[valid], values[valid])
        status = "invalid_points_interpolated"

    return values, {
        "status": status,
        "valid_fraction": valid_fraction,
        "repaired_points": invalid_count,
    }


def apply_causal_profile_fallback(
    sequence: np.ndarray,
    quality_status: str,
    previous_valid_profile: np.ndarray | None,
    strategy: str,
) -> tuple[np.ndarray, bool]:
    """Apply a prior-cycle temperature profile to an invalid full segment."""

    result = np.asarray(sequence).copy()
    should_apply = (
        strategy == "previous_valid_cycle_profile"
        and quality_status == "invalid_segment_to_missing"
        and previous_valid_profile is not None
    )
    if not should_apply:
        return result, False

    profile = np.asarray(previous_valid_profile, dtype=result.dtype).reshape(-1)
    if result.ndim != 2 or result.shape[1] < 3 or len(profile) != len(result):
        raise ValueError("Previous temperature profile is incompatible with the sequence shape")
    result[:, 2] = profile
    return result, True
