#!/usr/bin/env python3
"""Prepare the Oxford cell-partition protocol."""

from __future__ import annotations

import argparse
import copy
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).parent.parent))

from src.data.external_protocol import get_protocol_lists, split_external_protocol
from src.data.oxford_loader import OxfordBatteryLoader
from src.data.oxford_quality import apply_causal_profile_fallback, sanitize_temperature
from src.features.ic_extractor import ICFeatureExtractor, SequencePreprocessor
from src.utils.utils import ensure_dir, load_config, resolve_config_templates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/data/oxford_preprocess.yaml"),
        help="Path to the Oxford preprocess config file.",
    )
    parser.add_argument(
        "--protocol-seed",
        type=int,
        default=None,
        help="Override the random partition seed for Oxford v2.",
    )
    return parser.parse_args()


def build_sample_metadata(config: dict[str, Any], battery_id: str) -> dict[str, Any]:
    dataset_info = config.get("dataset_info", {})
    battery_meta = dataset_info.get("battery_metadata", {}).get(battery_id, {})
    return {
        "dataset_source": dataset_info.get("dataset_source", "OXFORD"),
        "dataset_family": dataset_info.get("dataset_family", "OXFORD"),
        "chemistry": battery_meta.get("chemistry", dataset_info.get("default_chemistry", "unknown")),
        "operating_condition": battery_meta.get(
            "operating_condition",
            dataset_info.get("default_operating_condition", "unknown"),
        ),
        "domain_group": battery_meta.get("domain_group", battery_id),
    }


def process_single_battery(
    battery_id: str,
    loader: OxfordBatteryLoader,
    ic_extractor: ICFeatureExtractor,
    seq_preprocessor: SequencePreprocessor,
    config: dict[str, Any],
) -> dict[str, Any] | None:
    print(f"\n[Oxford] Processing {battery_id}")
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
    temperature_quality_cfg = config.get("preprocessing", {}).get("temperature_quality", {})
    temperature_quality_counts: dict[str, int] = {}
    fallback_strategy = str(temperature_quality_cfg.get("segment_fallback", "fixed_missing_value"))
    previous_valid_temperature_profile: np.ndarray | None = None
    previous_valid_temperature_cycle: int | None = None

    for pair in pairs:
        clean_temperature, temperature_quality = sanitize_temperature(
            pair.get("temperature"),
            temperature_quality_cfg,
        )
        quality_status = str(temperature_quality["status"])
        temperature_quality_counts[quality_status] = temperature_quality_counts.get(quality_status, 0) + 1
        sequence = seq_preprocessor.preprocess_sequence(
            pair["voltage"],
            pair["current"],
            clean_temperature,
        )
        if sequence is None:
            failed_samples += 1
            continue

        sequence, used_profile_fallback = apply_causal_profile_fallback(
            sequence=sequence,
            quality_status=quality_status,
            previous_valid_profile=previous_valid_temperature_profile,
            strategy=fallback_strategy,
        )
        fallback_source_cycle = previous_valid_temperature_cycle if used_profile_fallback else None
        if used_profile_fallback:
            quality_status = "invalid_segment_previous_cycle_profile"
            temperature_quality_counts["invalid_segment_to_missing"] -= 1
            temperature_quality_counts[quality_status] = temperature_quality_counts.get(quality_status, 0) + 1
        if quality_status in {"valid", "invalid_points_interpolated"}:
            previous_valid_temperature_profile = sequence[:, 2].copy()
            previous_valid_temperature_cycle = int(pair["charge_cycle_index"])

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
            "temperature_quality_status": quality_status,
            "temperature_valid_fraction": float(temperature_quality["valid_fraction"]),
            "temperature_repaired_points": int(temperature_quality["repaired_points"]),
            "temperature_fallback_source_cycle": fallback_source_cycle,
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
    print(f"  Temperature quality: {temperature_quality_counts}")

    return {
        "battery_id": battery_id,
        "samples": all_samples,
        "ic_features": all_ic_features,
        "initial_capacity": initial_capacity,
        "num_samples": len(all_samples),
    }


def apply_random_partition(protocol: dict[str, Any], battery_ids: list[str], seed: int) -> tuple[dict[str, Any], dict[str, list[str]]]:
    """Generate one random 2-2-2-2 protocol assignment for Oxford v2."""

    random_cfg = protocol.get("random_partition", {})
    if not random_cfg.get("enabled", False):
        return protocol, {}

    train_count = int(random_cfg.get("task1_train_count", 2))
    val_count = int(random_cfg.get("task1_val_count", 2))
    incremental_count = int(random_cfg.get("task2_incremental_count", 2))
    final_test_count = int(random_cfg.get("final_test_count", 2))
    total_needed = train_count + val_count + incremental_count + final_test_count
    if total_needed != len(battery_ids):
        raise ValueError(
            f"Oxford random partition expects {total_needed} cells, "
            f"but config provides {len(battery_ids)} battery_ids."
        )

    rng = np.random.default_rng(seed)
    permuted = list(rng.permutation(battery_ids))
    train_cells = permuted[:train_count]
    val_cells = permuted[train_count : train_count + val_count]
    inc_start = train_count + val_count
    incremental_cells = permuted[inc_start : inc_start + incremental_count]
    final_test_cells = permuted[inc_start + incremental_count :]

    updated = copy.deepcopy(protocol)
    updated.setdefault("task1_split", {})
    updated.setdefault("task2_split", {})
    updated["task1_split"]["train_batteries"] = train_cells
    updated["task1_split"]["val_batteries"] = val_cells
    updated["task1_split"].pop("old_test_batteries", None)
    updated["task2_split"]["incremental_batteries"] = incremental_cells
    updated["final_test_batteries"] = final_test_cells
    updated["version"] = f"{protocol.get('version', 'oxford-v2')}-seed{seed}"

    assignment = {
        "task1_train_batteries": train_cells,
        "task1_val_batteries": val_cells,
        "task2_incremental_batteries": incremental_cells,
        "final_test_batteries": final_test_cells,
    }
    return updated, assignment


def split_datasets_protocol(
    all_batteries_data: list[dict[str, Any]],
    config: dict[str, Any],
    protocol_seed: int,
) -> dict[str, Any]:
    dataset_info = config.get("dataset_info", {})
    protocol = copy.deepcopy(config.get("protocol", {}))
    protocol, random_assignment = apply_random_partition(
        protocol=protocol,
        battery_ids=list(config["data"]["battery_ids"]),
        seed=protocol_seed,
    )
    split_lists = get_protocol_lists(protocol)

    print("\n" + "=" * 60)
    print("Oxford protocol")
    print("=" * 60)
    if random_assignment:
        print(f"  Random protocol seed: {protocol_seed}")
    print(f"  Task1 train batteries: {split_lists['task1_train_batteries']}")
    print(f"  Task1 val batteries: {split_lists['task1_val_batteries']}")
    print(f"  Task2 incremental batteries: {split_lists['task2_incremental_batteries']}")
    print(f"  Final test batteries: {split_lists['final_test_batteries']}")
    train_ratio = float(protocol.get("task1_split", {}).get("train_ratio", 0.8))
    print(f"  Task1 old-test rule: chronological tail of train batteries ({1.0 - train_ratio:.0%})")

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
        "voltage_range": norm_cfg.get("voltage_range", [2.5, 4.2]),
        "current_range": norm_cfg.get("current_range", [-2.0, 2.0]),
        "temperature_fill_value": norm_cfg.get("temperature_fill_value", 0.5),
    }
    common_meta = {
        "feature_columns": ["sequence"],
        "norm_params": norm_params,
        "config": config,
        "dataset_source": dataset_info.get("dataset_source", "OXFORD"),
        "dataset_family": dataset_info.get("dataset_family", "OXFORD"),
        "battery_metadata": dataset_info.get("battery_metadata", {}),
        "protocol_version": protocol.get("version", "oxford-v1"),
        "protocol_seed": protocol_seed,
        "protocol_assignment": random_assignment,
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
        "_domain": "task1_base",
        **common_meta,
    }
    task2_metadata = {
        "train": split_result["task2"]["train"],
        "val": split_result["task2"]["val"],
        "holdout": split_result["task2"]["holdout"],
        "test": pd.DataFrame(),
        "ic_features": {
            "train": split_result["task2"]["ic_features"]["train"],
            "val": split_result["task2"]["ic_features"]["val"],
            "holdout": split_result["task2"]["ic_features"]["holdout"],
            "test": pd.DataFrame(),
        },
        "_domain": "task2_incremental",
        **common_meta,
    }
    final_test_metadata = {
        "test_clean": split_result["final_test"]["test_clean"],
        "train": pd.DataFrame(),
        "val": pd.DataFrame(),
        "test": pd.DataFrame(),
        "ic_features": {
            "test_clean": split_result["final_test"]["ic_features"]["test_clean"],
            "train": pd.DataFrame(),
            "val": pd.DataFrame(),
            "test": pd.DataFrame(),
        },
        "_domain": "final_test_independent",
        **common_meta,
    }
    return {
        "task1": task1_metadata,
        "task2": task2_metadata,
        "final_test": final_test_metadata,
    }


def main() -> int:
    print("=" * 60)
    print("Oxford preprocessing")
    print("=" * 60)

    args = parse_args()
    config = load_config(str(args.config))
    random_cfg = config.get("protocol", {}).get("random_partition", {})
    protocol_seed = int(
        args.protocol_seed
        if args.protocol_seed is not None
        else random_cfg.get("seed", config.get("experiment", {}).get("seed", 42))
    )
    config = resolve_config_templates(config, {"seed": protocol_seed, "protocol_seed": protocol_seed})

    processed_dir = Path(config["data"]["processed_data_dir"])
    ensure_dir(str(processed_dir))

    loader = OxfordBatteryLoader(config)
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
        print("[ERROR] No Oxford samples were processed successfully.")
        return 1

    datasets = split_datasets_protocol(all_batteries_data, config, protocol_seed)
    task1_path = processed_dir / "metadata_task1.pkl"
    task2_path = processed_dir / "metadata_task2_clean.pkl"
    final_test_path = processed_dir / "metadata_final_test.pkl"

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
