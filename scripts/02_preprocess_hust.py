#!/usr/bin/env python3
"""Prepare the HUST battery records using the specified protocol."""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).parent.parent))

from src.data.external_protocol import get_protocol_lists, split_external_protocol
from src.data.hust_loader import HUSTBatteryLoader
from src.features.ic_extractor import ICFeatureExtractor, SequencePreprocessor
from src.utils.utils import ensure_dir, load_config, resolve_config_templates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/data/hust_preprocess.yaml"),
        help="Path to the HUST preprocess config file.",
    )
    return parser.parse_args()


def build_sample_metadata(config: dict[str, Any], battery_id: str) -> dict[str, Any]:
    dataset_info = config.get("dataset_info", {})
    battery_meta = dataset_info.get("battery_metadata", {}).get(battery_id, {})
    return {
        "dataset_source": dataset_info.get("dataset_source", "HUST"),
        "dataset_family": dataset_info.get("dataset_family", "HUST"),
        "chemistry": battery_meta.get("chemistry", dataset_info.get("default_chemistry", "unknown")),
        "operating_condition": battery_meta.get(
            "operating_condition",
            dataset_info.get("default_operating_condition", "unknown"),
        ),
        "domain_group": battery_meta.get("domain_group", battery_id),
    }


def process_single_battery(
    battery_id: str,
    loader: HUSTBatteryLoader,
    ic_extractor: ICFeatureExtractor,
    seq_preprocessor: SequencePreprocessor,
    config: dict[str, Any],
) -> dict[str, Any] | None:
    print(f"\n[HUST] Processing {battery_id}")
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
    print(f"  Cycle segments: {battery_data['num_cycles']}")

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
    print("HUST protocol")
    print("=" * 60)
    print(f"  Task1 train batteries: {split_lists['task1_train_batteries']}")
    if split_lists["task1_old_test_batteries"]:
        print(f"  Task1 old-test batteries: {split_lists['task1_old_test_batteries']}")
    else:
        train_ratio = float(protocol.get('task1_split', {}).get('train_ratio', 0.8))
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
        "dataset_source": dataset_info.get("dataset_source", "HUST"),
        "dataset_family": dataset_info.get("dataset_family", "HUST"),
        "protocol_version": protocol.get("version", "hust-v1"),
    }
    split_result["task1"].update(top_level_meta)
    split_result["task2"].update(top_level_meta)
    split_result["final_test"].update(top_level_meta)
    return split_result


def main() -> int:
    print("=" * 60)
    print("HUST preprocessing")
    print("=" * 60)

    args = parse_args()
    config = load_config(str(args.config))
    config = resolve_config_templates(config, {})

    processed_dir = Path(config["data"]["processed_data_dir"])
    ensure_dir(str(processed_dir))

    loader = HUSTBatteryLoader(config)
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
        print("[ERROR] No HUST samples were processed successfully.")
        return 1

    split_result = split_datasets_protocol(all_batteries_data, config)
    output_cfg = config["output"]["metadata_files"]
    task1_path = processed_dir / output_cfg["task1"]
    task2_path = processed_dir / output_cfg["task2_clean"]
    final_test_path = processed_dir / output_cfg["final_test"]

    with task1_path.open("wb") as handle:
        pickle.dump(split_result["task1"], handle)
    with task2_path.open("wb") as handle:
        pickle.dump(split_result["task2"], handle)
    with final_test_path.open("wb") as handle:
        pickle.dump(split_result["final_test"], handle)

    print(f"\n[OK] Saved Task1 metadata: {task1_path}")
    print(f"[OK] Saved Task2 metadata: {task2_path}")
    print(f"[OK] Saved Final-Test metadata: {final_test_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
