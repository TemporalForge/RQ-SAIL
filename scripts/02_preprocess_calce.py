#!/usr/bin/env python3
"""Prepare the CALCE battery records using the specified protocol."""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).parent.parent))

from src.data.calce_loader import CALCEBatteryLoader
from src.data.external_protocol import get_protocol_lists, split_external_protocol
from src.features.ic_extractor import ICFeatureExtractor, SequencePreprocessor
from src.utils.utils import ensure_dir, load_config, resolve_config_templates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/data/calce_preprocess_v2.yaml"),
        help="Path to the CALCE preprocess config file.",
    )
    return parser.parse_args()


def build_sample_metadata(config: dict[str, Any], battery_id: str) -> dict[str, Any]:
    dataset_info = config.get("dataset_info", {})
    battery_meta = dataset_info.get("battery_metadata", {}).get(battery_id, {})
    return {
        "dataset_source": dataset_info.get("dataset_source", "CALCE"),
        "dataset_family": dataset_info.get("dataset_family", "CALCE"),
        "chemistry": battery_meta.get("chemistry", dataset_info.get("default_chemistry", "unknown")),
        "operating_condition": battery_meta.get(
            "operating_condition",
            dataset_info.get("default_operating_condition", "unknown"),
        ),
        "domain_group": battery_meta.get("domain_group", battery_id),
    }


def process_single_battery(
    battery_id: str,
    loader: CALCEBatteryLoader,
    ic_extractor: ICFeatureExtractor,
    seq_preprocessor: SequencePreprocessor,
    config: dict[str, Any],
) -> dict[str, Any] | None:
    print(f"\n[CALCE] Processing {battery_id}")
    try:
        battery_data = loader.load_battery(battery_id)
    except Exception as exc:
        print(f"  [WARN] Skip {battery_id}: {exc}")
        return None

    discharge_caps = loader.extract_discharge_capacities(battery_data)
    filter_info = loader.build_full_cycle_filter(discharge_caps)
    initial_records, initial_strategy = loader.select_initial_capacity_records(
        filter_info,
        config["preprocessing"]["initial_capacity"]["num_cycles"],
    )
    initial_capacity = loader.calculate_initial_capacity(
        battery_data,
        num_cycles=config["preprocessing"]["initial_capacity"]["num_cycles"],
    )
    print(f"  Initial capacity: {initial_capacity:.4f} Ah")
    if initial_records:
        print(
            "  Initial-capacity block: "
            f"strategy={initial_strategy} | cycles="
            f"{[int(item['cycle_index']) for item in initial_records]}"
        )
    print(f"  Cycle segments: {battery_data['num_cycles']}")
    print(
        "  Full-cycle filter: "
        f"reference={float(filter_info['reference_capacity']):.4f} Ah | "
        f"bounds=[{float(filter_info['lower_bound']):.4f}, {float(filter_info['upper_bound']):.4f}] | "
        f"valid={len(filter_info['valid_records'])}/{len(discharge_caps)}"
    )

    pairs = loader.build_charge_discharge_pairs(
        battery_data,
        initial_capacity,
        filter_info=filter_info,
    )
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
    print("CALCE protocol")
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

    top_level_meta = {
        "dataset_source": dataset_info.get("dataset_source", "CALCE"),
        "dataset_family": dataset_info.get("dataset_family", "CALCE"),
        "protocol_version": protocol.get("version", "calce-v1"),
    }
    split_result["task1"].update(top_level_meta)
    split_result["task2"].update(top_level_meta)
    split_result["final_test"].update(top_level_meta)
    return split_result


def main() -> int:
    print("=" * 60)
    print("CALCE preprocessing")
    print("=" * 60)

    args = parse_args()
    config = load_config(str(args.config))
    config = resolve_config_templates(config, {})

    processed_dir = Path(config["data"]["processed_data_dir"])
    ensure_dir(str(processed_dir))

    loader = CALCEBatteryLoader(config)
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
        print("[ERROR] No CALCE samples were processed successfully.")
        return 1

    datasets = split_datasets_protocol(all_batteries_data, config)
    norm_params = {
        "voltage_range": config["preprocessing"]["normalization"]["voltage_range"],
        "current_range": config["preprocessing"]["normalization"]["current_range"],
        "temperature_range": config["preprocessing"]["normalization"]["temperature_range"],
        "temperature_fill_value": config["preprocessing"]["normalization"]["temperature_fill_value"],
    }

    task1_metadata = {
        "train": datasets["task1"]["train"],
        "val": datasets["task1"]["val"],
        "test_old": datasets["task1"]["test_old"],
        "test": datasets["task1"].get("test", None),
        "ic_features": {
            "train": datasets["task1"]["ic_features"]["train"],
            "val": datasets["task1"]["ic_features"]["val"],
            "test_old": datasets["task1"]["ic_features"]["test_old"],
            "test": datasets["task1"]["ic_features"].get("test", None),
        },
        "feature_columns": ["sequence"],
        "norm_params": norm_params,
        "config": config,
        "dataset_source": config.get("dataset_info", {}).get("dataset_source", "CALCE"),
        "dataset_family": config.get("dataset_info", {}).get("dataset_family", "CALCE"),
        "battery_metadata": config.get("dataset_info", {}).get("battery_metadata", {}),
        "_protocol_version": datasets["task1"].get("protocol_version", "calce-v1"),
        "_domain": "task1_base",
    }
    with (processed_dir / "metadata_task1.pkl").open("wb") as handle:
        pickle.dump(task1_metadata, handle)

    task2_metadata = {
        "train": datasets["task2"]["train"],
        "val": datasets["task2"]["val"],
        "holdout": datasets["task2"]["holdout"],
        "test": datasets["task2"].get("test", None),
        "ic_features": {
            "train": datasets["task2"]["ic_features"]["train"],
            "val": datasets["task2"]["ic_features"]["val"],
            "holdout": datasets["task2"]["ic_features"]["holdout"],
            "test": datasets["task2"]["ic_features"].get("test", None),
        },
        "feature_columns": ["sequence"],
        "norm_params": norm_params,
        "config": config,
        "dataset_source": config.get("dataset_info", {}).get("dataset_source", "CALCE"),
        "dataset_family": config.get("dataset_info", {}).get("dataset_family", "CALCE"),
        "battery_metadata": config.get("dataset_info", {}).get("battery_metadata", {}),
        "_protocol_version": datasets["task2"].get("protocol_version", "calce-v1"),
        "_domain": "task2_incremental",
    }
    with (processed_dir / "metadata_task2_clean.pkl").open("wb") as handle:
        pickle.dump(task2_metadata, handle)

    final_test_metadata = {
        "test_clean": datasets["final_test"]["test_clean"],
        "train": datasets["final_test"].get("train", None),
        "val": datasets["final_test"].get("val", None),
        "test": datasets["final_test"].get("test", None),
        "ic_features": {
            "test_clean": datasets["final_test"]["ic_features"]["test_clean"],
            "train": datasets["final_test"]["ic_features"].get("train", None),
            "val": datasets["final_test"]["ic_features"].get("val", None),
            "test": datasets["final_test"]["ic_features"].get("test", None),
        },
        "feature_columns": ["sequence"],
        "norm_params": norm_params,
        "config": config,
        "dataset_source": config.get("dataset_info", {}).get("dataset_source", "CALCE"),
        "dataset_family": config.get("dataset_info", {}).get("dataset_family", "CALCE"),
        "battery_metadata": config.get("dataset_info", {}).get("battery_metadata", {}),
        "_protocol_version": datasets["final_test"].get("protocol_version", "calce-v1"),
        "_domain": "final_test_independent",
    }
    with (processed_dir / "metadata_final_test.pkl").open("wb") as handle:
        pickle.dump(final_test_metadata, handle)

    print("\n" + "=" * 60)
    print("CALCE preprocessing complete")
    print("=" * 60)
    print(f"  Task1: {processed_dir / 'metadata_task1.pkl'}")
    print(f"  Task2 Clean: {processed_dir / 'metadata_task2_clean.pkl'}")
    print(f"  Final Test: {processed_dir / 'metadata_final_test.pkl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
