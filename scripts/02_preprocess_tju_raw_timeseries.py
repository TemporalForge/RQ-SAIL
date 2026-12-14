#!/usr/bin/env python3
"""Prepare the specified TJU temperature or chemistry-shift protocol."""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.append(str(Path(__file__).parent.parent))

from src.data.external_protocol import get_protocol_lists, split_external_protocol
from src.data.tju_raw_timeseries_loader import TJURawTimeseriesLoader
from src.features.ic_extractor import ICFeatureExtractor
from src.utils.utils import ensure_dir, load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Raw TJU preprocessing YAML.")
    return parser.parse_args()


def process_battery(
    battery_id: str,
    loader: TJURawTimeseriesLoader,
    ic_extractor: ICFeatureExtractor,
    initial_capacity_cycles: int,
) -> dict[str, Any]:
    samples, raw_records, initial_capacity = loader.build_charge_samples(
        battery_id,
        initial_capacity_cycles=initial_capacity_cycles,
    )
    raw_by_cycle = {item["cycle_index"]: item for item in raw_records}
    ic_rows: list[dict[str, Any]] = []
    valid_count = 0

    for sample in samples:
        raw = raw_by_cycle[sample["cycle_index"]]
        features = ic_extractor.extract_ic_features(
            raw["voltage"], raw["current"], raw["time"]
        )
        valid = bool(features is not None and not features.get("extraction_failed", False))
        sample["ic_valid"] = valid
        sample["vp1"] = float(features["vp1"]) if valid else 0.0
        sample["hp1"] = float(features["hp1"]) if valid else 0.0
        if valid:
            valid_count += 1
            ic_rows.append(
                {
                    "battery_id": sample["battery_id"],
                    "cycle_index": sample["cycle_index"],
                    "vp1": sample["vp1"],
                    "hp1": sample["hp1"],
                    "soh": sample["soh"],
                    "ic_valid": True,
                    "dataset_source": sample["dataset_source"],
                    "chemistry": sample["chemistry"],
                    "operating_condition": sample["operating_condition"],
                    "domain_group": sample["domain_group"],
                }
            )

    soh_values = [sample["soh"] for sample in samples]
    print(
        f"{battery_id}: samples={len(samples)}, IC={valid_count}/{len(samples)}, "
        f"C0={initial_capacity:.4f} Ah, "
        f"SOH=[{min(soh_values):.4f}, {max(soh_values):.4f}]"
    )
    return {
        "battery_id": battery_id,
        "samples": samples,
        "ic_features": ic_rows,
        "initial_capacity": initial_capacity,
        "num_samples": len(samples),
    }


def build_metadata(
    processed: list[dict[str, Any]], config: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    split = split_external_protocol(processed, config["protocol"])
    preprocess_cfg = config["preprocessing"]
    norm_cfg = preprocess_cfg["normalization"]
    common = {
        "feature_columns": ["sequence"],
        "norm_params": {
            "sequence_length": int(preprocess_cfg["sequence_length"]),
            "input_channels": 2,
            "channel_names": ["voltage", "current"],
            "voltage_range": list(norm_cfg["voltage_range"]),
            "current_range": list(norm_cfg["current_range"]),
            "temperature_available": False,
        },
        "config": config,
        "dataset_source": "TJU",
        "dataset_family": "TJU raw timeseries",
        "protocol_version": config["protocol"]["version"],
        "raw_timeseries": True,
        "input_channels": ["voltage", "current"],
    }
    return {
        "task1": {
            "train": split["task1"]["train"],
            "val": split["task1"]["val"],
            "test_old": split["task1"]["test_old"],
            "test": pd.DataFrame(),
            "ic_features": {
                "train": split["task1"]["ic_features"]["train"],
                "val": split["task1"]["ic_features"]["val"],
                "test_old": split["task1"]["ic_features"]["test_old"],
                "test": pd.DataFrame(),
            },
            **common,
        },
        "task2": {
            "train": split["task2"]["train"],
            "val": split["task2"]["val"],
            "holdout": split["task2"]["holdout"],
            "ic_features": split["task2"]["ic_features"],
            **common,
        },
        "final_test": {
            "test_clean": split["final_test"]["test_clean"],
            "ic_features": split["final_test"]["ic_features"],
            **common,
        },
    }


def assert_protocol(metadata: dict[str, dict[str, Any]]) -> None:
    roles = {
        "task1_train": metadata["task1"]["train"],
        "task1_val": metadata["task1"]["val"],
        "task1_old": metadata["task1"]["test_old"],
        "task2_train": metadata["task2"]["train"],
        "task2_val": metadata["task2"]["val"],
        "task2_holdout": metadata["task2"]["holdout"],
        "final_test": metadata["final_test"]["test_clean"],
    }
    for name, frame in roles.items():
        if len(frame) == 0:
            raise ValueError(f"Protocol split {name} is empty.")
        shapes = {tuple(value.shape) for value in frame["sequence"]}
        if shapes != {(100, 2)}:
            raise ValueError(f"{name} has unexpected sequence shapes: {shapes}.")

    source_cells = set(metadata["task1"]["train"]["battery_id"])
    source_cells |= set(metadata["task1"]["val"]["battery_id"])
    source_cells |= set(metadata["task1"]["test_old"]["battery_id"])
    target_cells = set(metadata["task2"]["train"]["battery_id"])
    target_cells |= set(metadata["task2"]["val"]["battery_id"])
    target_cells |= set(metadata["task2"]["holdout"]["battery_id"])
    final_cells = set(metadata["final_test"]["test_clean"]["battery_id"])
    if source_cells & target_cells or source_cells & final_cells or target_cells & final_cells:
        raise ValueError("Battery leakage detected across source/incremental/final roles.")


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    loader = TJURawTimeseriesLoader(config)
    ic_extractor = ICFeatureExtractor(config)
    lists = get_protocol_lists(config["protocol"])
    battery_ids = list(
        dict.fromkeys(
            [
                *lists["task1_train_batteries"],
                *lists["task1_old_test_batteries"],
                *lists["task1_val_batteries"],
                *lists["task2_incremental_batteries"],
                *lists["final_test_batteries"],
            ]
        )
    )
    initial_cycles = int(config["preprocessing"]["initial_capacity"]["num_cycles"])
    processed = [
        process_battery(battery_id, loader, ic_extractor, initial_cycles)
        for battery_id in battery_ids
    ]
    metadata = build_metadata(processed, config)
    assert_protocol(metadata)

    output_dir = Path(config["data"]["processed_data_dir"])
    ensure_dir(str(output_dir))
    filenames = config["output"]["metadata_files"]
    for key, filename in [
        ("task1", filenames["task1"]),
        ("task2", filenames["task2_clean"]),
        ("final_test", filenames["final_test"]),
    ]:
        path = output_dir / filename
        with path.open("wb") as handle:
            pickle.dump(metadata[key], handle, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[OK] {key}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
