"""Predefined robustness perturbations for PH-SAIL protocol diagnostics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def select_calibration_fraction(
    calibration_df: pd.DataFrame,
    fraction: float,
) -> pd.DataFrame:
    """Select a deterministic, temporally distributed calibration subset."""

    if calibration_df is None or len(calibration_df) == 0:
        raise ValueError("Calibration subset selection requires non-empty data.")
    if not 0.0 < float(fraction) <= 1.0:
        raise ValueError(f"calibration_fraction must be in (0, 1], got {fraction}.")
    if float(fraction) >= 1.0:
        return calibration_df.copy().reset_index(drop=True)

    group_column = "battery_id" if "battery_id" in calibration_df.columns else None
    groups = (
        calibration_df.groupby(group_column, sort=True, dropna=False)
        if group_column is not None
        else [("all", calibration_df)]
    )
    selected: list[pd.DataFrame] = []
    for _, group in groups:
        ordered = group.sort_values("cycle_index") if "cycle_index" in group.columns else group
        count = max(2, int(np.ceil(len(ordered) * float(fraction))))
        count = min(count, len(ordered))
        positions = np.linspace(0, len(ordered) - 1, num=count, dtype=int)
        selected.append(ordered.iloc[np.unique(positions)].copy())

    return pd.concat(selected, ignore_index=True)


def apply_task2_ic_robustness(
    data_module,
    config: dict,
    seed: int,
    reference_ic_features: np.ndarray,
) -> dict[str, float | int | str]:
    """Apply a declared IC perturbation only to the Task 2 update stream."""

    robustness_cfg = config.get("ic_robustness", {})
    mode = str(robustness_cfg.get("mode", "normal")).strip().lower()
    aliases = {
        "none": "normal",
        "noise": "gaussian_noise",
        "missing": "random_missing",
        "repr_only": "representation_only",
    }
    mode = aliases.get(mode, mode)
    valid_modes = {"normal", "gaussian_noise", "random_missing", "representation_only"}
    if mode not in valid_modes:
        raise ValueError(f"Unsupported ic_robustness.mode={mode!r}; expected {sorted(valid_modes)}.")

    summary: dict[str, float | int | str] = {
        "mode": mode,
        "affected": 0,
        "available_before": 0,
        "available_after": 0,
    }
    train_df = data_module.train_data.copy()
    ic_df = (
        data_module.ic_features_train.copy()
        if data_module.ic_features_train is not None
        else pd.DataFrame()
    )
    required = {"battery_id", "cycle_index", "vp1", "hp1"}
    if ic_df.empty or not required.issubset(ic_df.columns):
        raise ValueError("IC robustness experiments require keyed Task 2 train IC features.")

    initial_finite = np.isfinite(ic_df[["vp1", "hp1"]].to_numpy(dtype=float)).all(axis=1)
    if "ic_valid" in ic_df.columns:
        initial_finite &= ic_df["ic_valid"].fillna(False).to_numpy(dtype=bool)
    summary["available_before"] = int(initial_finite.sum())
    summary["available_after"] = int(initial_finite.sum())
    if mode == "normal":
        return summary

    ic_df["battery_id"] = ic_df["battery_id"].astype(str)
    train_df["battery_id"] = train_df["battery_id"].astype(str)
    ic_df["_key"] = list(zip(ic_df["battery_id"], ic_df["cycle_index"].astype(int)))
    train_df["_key"] = list(zip(train_df["battery_id"], train_df["cycle_index"].astype(int)))

    finite_mask = np.isfinite(ic_df[["vp1", "hp1"]].to_numpy(dtype=float)).all(axis=1)
    if "ic_valid" in ic_df.columns:
        finite_mask &= ic_df["ic_valid"].fillna(False).to_numpy(dtype=bool)
    valid_keys = sorted(ic_df.loc[finite_mask, "_key"].tolist())
    summary["available_before"] = len(valid_keys)
    rng = np.random.default_rng(int(seed) + 1701)

    updates: dict[tuple[str, int], tuple[float, float, bool]] = {}
    if mode == "gaussian_noise":
        sigma = float(robustness_cfg.get("noise_sigma", 0.1))
        if sigma < 0.0:
            raise ValueError("ic_robustness.noise_sigma must be non-negative.")
        reference_scale = np.nanstd(np.asarray(reference_ic_features, dtype=float), axis=0)
        reference_scale = np.where(reference_scale > 1e-12, reference_scale, 1.0)
        values_by_key = {
            key: (float(vp1), float(hp1))
            for key, vp1, hp1 in ic_df.loc[finite_mask, ["_key", "vp1", "hp1"]].itertuples(
                index=False, name=None
            )
        }
        noise = rng.normal(0.0, sigma, size=(len(valid_keys), 2)) * reference_scale
        for key, delta in zip(valid_keys, noise):
            original = values_by_key[key]
            updates[key] = (float(original[0] + delta[0]), float(original[1] + delta[1]), True)
        affected_keys = set(valid_keys)
    else:
        missing_fraction = (
            1.0
            if mode == "representation_only"
            else float(robustness_cfg.get("missing_fraction", 0.25))
        )
        if not 0.0 <= missing_fraction <= 1.0:
            raise ValueError("ic_robustness.missing_fraction must be in [0, 1].")
        missing_count = int(round(len(valid_keys) * missing_fraction))
        selected_indices = (
            rng.choice(len(valid_keys), size=missing_count, replace=False)
            if missing_count > 0
            else np.asarray([], dtype=int)
        )
        affected_keys = {valid_keys[int(index)] for index in selected_indices}
        for key in affected_keys:
            updates[key] = (np.nan, np.nan, False)

    for frame in (train_df, ic_df):
        if "ic_valid" not in frame.columns:
            frame["ic_valid"] = np.isfinite(
                frame[["vp1", "hp1"]].to_numpy(dtype=float)
            ).all(axis=1)
        for key, (vp1, hp1, is_valid) in updates.items():
            mask = frame["_key"] == key
            frame.loc[mask, "vp1"] = vp1
            frame.loc[mask, "hp1"] = hp1
            frame.loc[mask, "ic_valid"] = is_valid
        frame.drop(columns=["_key"], inplace=True)

    data_module.train_data = train_df
    data_module.ic_features_train = ic_df
    summary["affected"] = len(affected_keys)
    summary["available_after"] = int(
        ic_df["ic_valid"].fillna(False).to_numpy(dtype=bool).sum()
    )
    return summary
