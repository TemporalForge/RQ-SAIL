#!/usr/bin/env python3
"""Prepare the specified MATR cross-batch single-update protocol."""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).parent.parent))

from src.data.matr_severson_loader import MATRSeversonLoader
from src.utils.utils import ensure_dir, load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def _role_cells(protocol: dict[str, Any]) -> dict[str, list[str]]:
    return {
        "task1_train": list(protocol["task1_split"]["train_batteries"]),
        "task1_val": list(protocol["task1_split"]["val_batteries"]),
        "task1_old": list(protocol["task1_split"]["old_test_batteries"]),
        "task2_train": list(protocol["task2_split"]["incremental_batteries"]),
        "task2_val": list(protocol["task2_split"]["val_batteries"]),
        "task2_holdout": list(protocol["task2_split"]["holdout_batteries"]),
        "final_test": list(protocol["final_test_batteries"]),
    }


def _fit_bounds(frame: pd.DataFrame) -> dict[str, list[float]]:
    values = np.concatenate(frame["raw_sequence"].to_list(), axis=0)
    lower = values.min(axis=0)
    upper = values.max(axis=0)
    if np.any(upper <= lower):
        raise ValueError(f"Degenerate Task 1 normalization: {lower}, {upper}")
    return {
        "voltage_range": [float(lower[0]), float(upper[0])],
        "current_range": [float(lower[1]), float(upper[1])],
        "temperature_range": [float(lower[2]), float(upper[2])],
    }


def _normalize(
    frame: pd.DataFrame, bounds: dict[str, list[float]]
) -> tuple[pd.DataFrame, dict[str, float]]:
    out = frame.copy()
    low = np.array(
        [bounds["voltage_range"][0], bounds["current_range"][0], bounds["temperature_range"][0]]
    )
    high = np.array(
        [bounds["voltage_range"][1], bounds["current_range"][1], bounds["temperature_range"][1]]
    )
    below = above = total = 0
    normalised: list[np.ndarray] = []
    for sequence in out["raw_sequence"]:
        values = np.asarray(sequence, dtype=np.float64)
        below += int((values < low).sum())
        above += int((values > high).sum())
        total += int(values.size)
        normalised.append(
            np.clip((values - low) / (high - low), 0.0, 1.0).astype(np.float32)
        )
    out["sequence"] = normalised
    out = out.drop(columns=["raw_sequence"])
    return out, {
        "below_task1_min_fraction": below / total if total else 0.0,
        "above_task1_max_fraction": above / total if total else 0.0,
    }


def _common(config: dict[str, Any], bounds: dict[str, list[float]], clipping: dict[str, Any]) -> dict[str, Any]:
    return {
        "feature_columns": ["sequence"],
        "norm_params": {
            "sequence_length": 100,
            "input_channels": 3,
            "channel_names": ["voltage", "current", "temperature"],
            **bounds,
            "fit_scope": "Task 1 training cells only",
            "capacity_label_source": "summary.QDischarge / first-five-cycle median",
        },
        "normalization_clipping_audit": clipping,
        "config": config,
        "dataset_source": "TRI MATR / Severson--MIT--Stanford",
        "dataset_family": "124-cell fast-charging LFP/graphite",
        "protocol_version": config["protocol"]["version"],
        "protocol_description": config["protocol"]["description"],
        "raw_timeseries": True,
        "input_channels": ["voltage", "current", "temperature"],
        "capacity_label_source": "per-cycle summary.QDischarge",
    }


def _validate(metadata: dict[str, dict[str, Any]], expected_cells: dict[str, list[str]]) -> None:
    roles = {
        "task1_train": metadata["task1"]["train"],
        "task1_val": metadata["task1"]["val"],
        "task1_old": metadata["task1"]["test_old"],
        "task2_train": metadata["task2"]["train"],
        "task2_val": metadata["task2"]["val"],
        "task2_holdout": metadata["task2"]["holdout"],
        "final_test": metadata["final_test"]["test_clean"],
    }
    all_keys: set[tuple[str, int]] = set()
    role_batteries: dict[str, set[str]] = {}
    for role, frame in roles.items():
        if frame.empty:
            raise ValueError(f"Empty MATR role: {role}")
        actual = set(frame["battery_id"])
        if actual != set(expected_cells[role]):
            raise ValueError(f"{role} cells changed: {actual} != {set(expected_cells[role])}")
        role_batteries[role] = actual
        shapes = {tuple(value.shape) for value in frame["sequence"]}
        if shapes != {(100, 3)}:
            raise ValueError(f"{role} sequence shapes: {shapes}")
        if not frame["soh"].between(0.60, 1.15).all():
            raise ValueError(f"{role} has implausible SOH labels")
        keys = set(zip(frame["battery_id"], frame["cycle_index"].astype(int)))
        if all_keys & keys:
            raise ValueError(f"Sample leakage detected at role {role}")
        all_keys |= keys
    role_names = list(role_batteries)
    for i, left in enumerate(role_names):
        for right in role_names[i + 1 :]:
            if role_batteries[left] & role_batteries[right]:
                raise ValueError(f"Cell leakage: {left} vs {right}")


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    loader = MATRSeversonLoader(config)
    expected_cells = _role_cells(config["protocol"])
    unique_cells = list(dict.fromkeys(cell for cells in expected_cells.values() for cell in cells))

    cells: dict[str, pd.DataFrame] = {}
    audit_rows: list[dict[str, Any]] = []
    for cell in unique_cells:
        result = loader.build_raw_samples(cell)
        frame = pd.DataFrame(result["samples"])
        if len(frame) < 50 or len(frame) / result["num_raw_cycles"] < 0.80:
            raise ValueError(
                f"{cell} failed frozen structural validity: "
                f"{len(frame)}/{result['num_raw_cycles']} valid cycles"
            )
        cells[cell] = frame
        audit_rows.append(
            {
                "battery_id": cell,
                "batch": result["batch"],
                "policy": result["policy"],
                "raw_cycles": result["num_raw_cycles"],
                "valid_samples": len(frame),
                "initial_capacity": result["initial_capacity"],
                **{f"rejected_{key}": value for key, value in result["rejected"].items()},
            }
        )
        print(
            f"{cell}: valid={len(frame)}/{result['num_raw_cycles']}, "
            f"policy={result['policy']}"
        )

    raw_roles = {
        role: pd.concat([cells[cell] for cell in selected], ignore_index=True)
        for role, selected in expected_cells.items()
    }
    bounds = _fit_bounds(raw_roles["task1_train"])
    roles: dict[str, pd.DataFrame] = {}
    clipping: dict[str, dict[str, float]] = {}
    for role, frame in raw_roles.items():
        roles[role], clipping[role] = _normalize(frame, bounds)
        print(
            f"{role}: n={len(frame)}, cells={frame.battery_id.nunique()}, "
            f"SOH=[{frame.soh.min():.4f}, {frame.soh.max():.4f}], "
            f"clip_low={clipping[role]['below_task1_min_fraction']:.3%}, "
            f"clip_high={clipping[role]['above_task1_max_fraction']:.3%}"
        )

    common = _common(config, bounds, clipping)
    empty = pd.DataFrame()
    metadata = {
        "task1": {
            "train": roles["task1_train"],
            "val": roles["task1_val"],
            "test_old": roles["task1_old"],
            "test": empty,
            "ic_features": {"train": empty, "val": empty, "test_old": empty, "test": empty},
            **common,
        },
        "task2": {
            "train": roles["task2_train"],
            "val": roles["task2_val"],
            "holdout": roles["task2_holdout"],
            "ic_features": {"train": empty, "val": empty, "holdout": empty},
            **common,
        },
        "final_test": {
            "test_clean": roles["final_test"],
            "ic_features": {"test_clean": empty},
            **common,
        },
    }
    _validate(metadata, expected_cells)

    output = Path(config["data"]["processed_data_dir"])
    ensure_dir(str(output))
    names = config["output"]["metadata_files"]
    for key, filename in [
        ("task1", names["task1"]),
        ("task2", names["task2_clean"]),
        ("final_test", names["final_test"]),
    ]:
        path = output / filename
        with path.open("wb") as handle:
            pickle.dump(metadata[key], handle, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[OK] {key}: {path}")
    pd.DataFrame(audit_rows).to_csv(
        output / "preprocessing_audit.csv", index=False, encoding="utf-8-sig"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
