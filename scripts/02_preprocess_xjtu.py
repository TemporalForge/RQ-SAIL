#!/usr/bin/env python3
"""Prepare the specified XJTU operating-condition protocol."""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.append(str(Path(__file__).parent.parent))

from src.data.external_protocol import get_protocol_lists, split_external_protocol
from src.data.xjtu_loader import XJTUBatteryLoader
from src.features.ic_extractor import ICFeatureExtractor, SequencePreprocessor
from src.utils.utils import ensure_dir, load_config, resolve_config_templates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/data/xjtu_preprocess_v1.yaml"),
        help="Path to the XJTU preprocess config file.",
    )
    return parser.parse_args()


def build_sample_metadata(config: dict[str, Any], battery_id: str) -> dict[str, Any]:
    dataset_info = config.get("dataset_info", {})
    battery_meta = dataset_info.get("battery_metadata", {}).get(battery_id, {})
    if not battery_meta:
        if battery_id.startswith("2C_battery-"):
            battery_meta = {
                "chemistry": "NCM",
                "operating_condition": "fixed_charge2c_discharge1c",
                "domain_group": "XJTU_FIXED_2C",
            }
        elif battery_id.startswith("3C_battery-"):
            battery_meta = {
                "chemistry": "NCM",
                "operating_condition": "fixed_charge3c_discharge1c",
                "domain_group": "XJTU_FIXED_3C",
            }
        elif battery_id.startswith("R2.5_battery-"):
            battery_meta = {
                "chemistry": "NCM",
                "operating_condition": "variable_discharge_r2p5",
                "domain_group": "XJTU_VARIABLE_R2P5",
            }
        elif battery_id.startswith("R3_battery-"):
            battery_meta = {
                "chemistry": "NCM",
                "operating_condition": "variable_discharge_r3",
                "domain_group": "XJTU_VARIABLE_R3",
            }
        elif battery_id.startswith("RW_battery-"):
            battery_meta = {
                "chemistry": "NCM",
                "operating_condition": "random_walk_profile",
                "domain_group": "XJTU_RANDOM_WALK",
            }
        elif battery_id.startswith("Sim_satellite_battery-"):
            battery_meta = {
                "chemistry": "NCM",
                "operating_condition": "geo_satellite_profile",
                "domain_group": "XJTU_GEO",
            }
    return {
        "dataset_source": dataset_info.get("dataset_source", "XJTU"),
        "dataset_family": dataset_info.get("dataset_family", "XJTU"),
        "chemistry": battery_meta.get("chemistry", dataset_info.get("default_chemistry", "unknown")),
        "operating_condition": battery_meta.get(
            "operating_condition",
            dataset_info.get("default_operating_condition", "unknown"),
        ),
        "domain_group": battery_meta.get("domain_group", battery_id),
    }


def process_single_battery(
    battery_id: str,
    loader: XJTUBatteryLoader,
    ic_extractor: ICFeatureExtractor,
    seq_preprocessor: SequencePreprocessor,
    config: dict[str, Any],
) -> dict[str, Any] | None:
    print(f"\n[XJTU] Processing {battery_id}")
    try:
        battery_data = loader.load_battery(battery_id)
    except Exception as exc:
        print(f"  [WARN] Skip {battery_id}: {exc}")
        return None

    initial_capacity = loader.calculate_initial_capacity(
        battery_data,
        num_cycles=config["preprocessing"]["initial_capacity"]["num_cycles"],
    )
    print(f"  Initial capacity: {initial_capacity:.4f} Ah")
    print(
        f"  Logical cycles: {battery_data['num_logical_cycles']} | "
        f"Cycle segments: {battery_data['num_cycles']}"
    )

    pairs = loader.build_charge_discharge_pairs(battery_data, initial_capacity)
    if not pairs:
        print(f"  [WARN] {battery_id} produced no valid charge/discharge pairs")
        return None

    all_samples: list[dict[str, Any]] = []
    all_ic_features: list[dict[str, Any]] = []
    failed_samples = 0
    sample_metadata = build_sample_metadata(config, battery_id)

    for pair in pairs:
        sequence = seq_preprocessor.preprocess_sequence(
            pair["voltage"],
            pair["current"],
            pair.get("temperature"),
        )
        if sequence is None:
            failed_samples += 1
            continue

        ic_features = ic_extractor.extract_ic_features(
            pair["voltage"],
            pair["current"],
            pair["time"],
        )
        if ic_features is None:
            failed_samples += 1
            continue

        sample = {
            "battery_id": pair["battery_id"],
            "cycle_index": pair["charge_cycle_index"],
            "discharge_cycle_index": pair["discharge_cycle_index"],
            "sequence": sequence,
            "soh": pair["soh"],
            "discharge_capacity": pair["discharge_capacity"],
            "initial_capacity": initial_capacity,
            "ic_valid": not ic_features.get("extraction_failed", False),
            **sample_metadata,
        }

        if sample["ic_valid"]:
            sample["vp1"] = float(ic_features["vp1"])
            sample["hp1"] = float(ic_features["hp1"])
            all_ic_features.append(
                {
                    "battery_id": pair["battery_id"],
                    "cycle_index": pair["charge_cycle_index"],
                    "vp1": float(ic_features["vp1"]),
                    "hp1": float(ic_features["hp1"]),
                    "soh": pair["soh"],
                    "ic_valid": True,
                    **sample_metadata,
                }
            )
        else:
            sample["vp1"] = 0.0
            sample["hp1"] = 0.0

        all_samples.append(sample)

    ic_valid_count = sum(1 for sample in all_samples if sample.get("ic_valid", False))
    print(
        f"  Pairs: {len(pairs)} | kept: {len(all_samples)} | failed: {failed_samples} | "
        f"IC valid: {ic_valid_count}/{max(len(all_samples), 1)}"
    )

    return {
        "battery_id": battery_id,
        "samples": all_samples,
        "ic_features": all_ic_features,
        "initial_capacity": initial_capacity,
        "num_samples": len(all_samples),
    }


def split_datasets_protocol(all_batteries_data: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    protocol = config.get("protocol", {})
    dataset_info = config.get("dataset_info", {})
    split_lists = get_protocol_lists(protocol)

    print("\n" + "=" * 60)
    print("XJTU protocol")
    print("=" * 60)
    print(f"  Task1 train batteries: {split_lists['task1_train_batteries']}")
    if split_lists["task1_old_test_batteries"]:
        print(f"  Task1 old-test batteries: {split_lists['task1_old_test_batteries']}")
    else:
        train_ratio = float(protocol.get("task1_split", {}).get("train_ratio", 0.8))
        print(f"  Task1 old-test rule: chronological tail of train batteries ({1.0 - train_ratio:.0%})")
    print(f"  Task1 val batteries: {split_lists['task1_val_batteries']}")
    print(f"  Task2 incremental batteries: {split_lists['task2_incremental_batteries']}")
    print(f"  Final test batteries: {split_lists['final_test_batteries']}")

    split_result = split_external_protocol(all_batteries_data, protocol)
    print("\nSplit sizes")
    print(f"  Task1 train: {len(split_result['task1']['train'])}")
    print(f"  Task1 old-test: {len(split_result['task1']['test_old'])}")
    print(f"  Task1 val: {len(split_result['task1']['val'])}")
    print(f"  Task2 train: {len(split_result['task2']['train'])}")
    print(f"  Task2 val: {len(split_result['task2']['val'])}")
    print(f"  Task2 holdout: {len(split_result['task2']['holdout'])}")
    print(f"  Final test: {len(split_result['final_test']['test_clean'])}")

    preprocess_cfg = config.get("preprocessing", {})
    norm_cfg = preprocess_cfg.get("normalization", {})
    norm_params = {
        "sequence_length": preprocess_cfg.get("sequence_length", 100),
        "voltage_window": preprocess_cfg.get("voltage_window", {"min": 3.6, "max": 4.1}),
        "voltage_range": norm_cfg.get("voltage_range", [2.0, 4.3]),
        "current_range": norm_cfg.get("current_range", [-7.0, 2.5]),
        "temperature_fill_value": norm_cfg.get("temperature_fill_value", 0.5),
    }
    common_meta = {
        "feature_columns": ["sequence"],
        "norm_params": norm_params,
        "config": config,
        "dataset_source": dataset_info.get("dataset_source", "XJTU"),
        "dataset_family": dataset_info.get("dataset_family", "XJTU"),
        "protocol_version": protocol.get("version", "xjtu-v1"),
        "battery_metadata": dataset_info.get("battery_metadata", {}),
    }

    task1_metadata = {
        "train": split_result["task1"]["train"],
        "val": split_result["task1"]["val"],
        "test_old": split_result["task1"]["test_old"],
        "test": pd.DataFrame(),
        "ic_features": {
            "train": split_result["task1"]["ic_features"]["train"],
            "val": split_result["task1"]["ic_features"]["val"],
            "test_old": split_result["task1"]["ic_features"]["test_old"],
            "test": pd.DataFrame(),
        },
        **common_meta,
    }
    task2_metadata = {
        "train": split_result["task2"]["train"],
        "val": split_result["task2"]["val"],
        "holdout": split_result["task2"]["holdout"],
        "ic_features": {
            "train": split_result["task2"]["ic_features"]["train"],
            "val": split_result["task2"]["ic_features"]["val"],
            "holdout": split_result["task2"]["ic_features"]["holdout"],
        },
        **common_meta,
    }
    final_test_metadata = {
        "test_clean": split_result["final_test"]["test_clean"],
        "ic_features": {
            "test_clean": split_result["final_test"]["ic_features"]["test_clean"],
        },
        **common_meta,
    }
    return {
        "task1": task1_metadata,
        "task2": task2_metadata,
        "final_test": final_test_metadata,
    }


def main() -> int:
    print("=" * 60)
    print("XJTU preprocessing")
    print("=" * 60)

    args = parse_args()
    config = load_config(str(args.config))
    config = resolve_config_templates(config, {})

    processed_dir = Path(config["data"]["processed_data_dir"])
    ensure_dir(str(processed_dir))

    loader = XJTUBatteryLoader(config)
    ic_extractor = ICFeatureExtractor(config)
    seq_preprocessor = SequencePreprocessor(config)

    all_batteries_data: list[dict[str, Any]] = []
    for battery_id in config["data"]["battery_ids"]:
        result = process_single_battery(
            battery_id=battery_id,
            loader=loader,
            ic_extractor=ic_extractor,
            seq_preprocessor=seq_preprocessor,
            config=config,
        )
        if result is not None:
            all_batteries_data.append(result)

    if not all_batteries_data:
        print("[ERROR] No XJTU samples were processed successfully.")
        return 1

    datasets = split_datasets_protocol(all_batteries_data, config)
    output_cfg = config["output"]["metadata_files"]
    task1_path = processed_dir / output_cfg["task1"]
    task2_path = processed_dir / output_cfg["task2_clean"]
    final_test_path = processed_dir / output_cfg["final_test"]

    with task1_path.open("wb") as handle:
        pickle.dump(datasets["task1"], handle)
    with task2_path.open("wb") as handle:
        pickle.dump(datasets["task2"], handle)
    with final_test_path.open("wb") as handle:
        pickle.dump(datasets["final_test"], handle)

    print(f"\n[OK] Saved Task1 metadata: {task1_path}")
    print(f"[OK] Saved Task2 metadata: {task2_path}")
    print(f"[OK] Saved Final-Test metadata: {final_test_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
