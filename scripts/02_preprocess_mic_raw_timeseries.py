#!/usr/bin/env python3
"""Prepare the MIC charge trajectories and diagnostic-capacity labels."""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.append(str(Path(__file__).parent.parent))

from src.data.mic_raw_timeseries_loader import MICRawTimeseriesLoader
from src.features.ic_extractor import ICFeatureExtractor
from src.utils.utils import ensure_dir, load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def _split(df: pd.DataFrame, ratios: tuple[float, ...]) -> list[pd.DataFrame]:
    ordered = df.sort_values("cycle_index").reset_index(drop=True)
    cuts, cursor = [], 0
    for ratio in ratios[:-1]:
        cursor += int(len(ordered) * ratio)
        cuts.append(cursor)
    parts, start = [], 0
    for end in [*cuts, len(ordered)]:
        parts.append(ordered.iloc[start:end].copy().reset_index(drop=True))
        start = end
    return parts


def _concat(items: list[pd.DataFrame]) -> pd.DataFrame:
    valid = [item for item in items if item is not None and len(item)]
    return pd.concat(valid, ignore_index=True) if valid else pd.DataFrame()


def _filter_ic(frame: pd.DataFrame, ic: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or ic.empty:
        return pd.DataFrame()
    keys = set(zip(frame["battery_id"], frame["cycle_index"]))
    mask = [(row.battery_id, row.cycle_index) in keys for row in ic.itertuples()]
    return ic.loc[mask].copy().reset_index(drop=True)


def collect_cells(protocol: dict[str, Any]) -> list[str]:
    cells: list[str] = []
    for section in ("task1_split", "task2_split"):
        for key in ("batteries", "final_only_batteries"):
            for item in protocol.get(section, {}).get(key, []):
                cell = f"{int(item):02d}"
                if cell not in cells:
                    cells.append(cell)
    return cells


def process_cell(
    cell: str,
    loader: MICRawTimeseriesLoader,
    ic_extractor: ICFeatureExtractor,
) -> dict[str, Any]:
    result = loader.load_battery(cell)
    raw = {item["cycle_index"]: item for item in result["raw_records"]}
    ic_rows = []
    for sample in result["samples"]:
        record = raw[sample["cycle_index"]]
        features = ic_extractor.extract_ic_features(
            record["voltage"], record["current"], record["time"]
        )
        valid = bool(features is not None and not features.get("extraction_failed", False))
        sample["ic_valid"] = valid
        sample["vp1"] = float(features["vp1"]) if valid else 0.0
        sample["hp1"] = float(features["hp1"]) if valid else 0.0
        if valid:
            ic_rows.append(
                {
                    "battery_id": cell,
                    "cycle_index": sample["cycle_index"],
                    "vp1": sample["vp1"],
                    "hp1": sample["hp1"],
                    "soh": sample["soh"],
                    "ic_valid": True,
                    "dataset_source": "MIC",
                    "chemistry": sample["chemistry"],
                    "operating_condition": sample["operating_condition"],
                    "domain_group": sample["domain_group"],
                }
            )
    print(
        f"MIC {cell}: n={len(result['samples'])}, "
        f"anchors={len(result['capacity_anchors'])}, "
        f"C0={result['initial_capacity']:.4f} Ah, "
        f"SOH=[{min(x['soh'] for x in result['samples']):.4f}, "
        f"{max(x['soh'] for x in result['samples']):.4f}]"
    )
    return {
        "battery_id": cell,
        "samples": pd.DataFrame(result["samples"]),
        "ic": pd.DataFrame(ic_rows),
    }


def split_protocol(
    cells: list[dict[str, Any]], protocol: dict[str, Any]
) -> dict[str, Any]:
    samples = {item["battery_id"]: item["samples"] for item in cells}
    ic = {item["battery_id"]: item["ic"] for item in cells}
    t1 = protocol["task1_split"]
    t2 = protocol["task2_split"]

    t1_frames = {"train": [], "val": [], "test_old": []}
    t1_ic = {"train": [], "val": [], "test_old": []}
    t1_ratios = (
        float(t1.get("train_ratio", 0.6)),
        float(t1.get("val_ratio", 0.2)),
        float(t1.get("old_test_ratio", 0.2)),
    )
    for item in t1["batteries"]:
        cell = f"{int(item):02d}"
        parts = _split(samples[cell], t1_ratios)
        for key, part in zip(t1_frames, parts):
            t1_frames[key].append(part)
            t1_ic[key].append(_filter_ic(part, ic[cell]))

    t2_frames = {"train": [], "val": [], "holdout": [], "final": []}
    t2_ic = {"train": [], "val": [], "holdout": [], "final": []}
    t2_ratios = (
        float(t2.get("train_ratio", 0.5)),
        float(t2.get("val_ratio", 0.2)),
        float(t2.get("holdout_ratio", 0.1)),
        float(t2.get("final_ratio", 0.2)),
    )
    for item in t2["batteries"]:
        cell = f"{int(item):02d}"
        parts = _split(samples[cell], t2_ratios)
        for key, part in zip(t2_frames, parts):
            t2_frames[key].append(part)
            t2_ic[key].append(_filter_ic(part, ic[cell]))
    for item in t2.get("final_only_batteries", []):
        cell = f"{int(item):02d}"
        frame = samples[cell].sort_values("cycle_index").reset_index(drop=True)
        t2_frames["final"].append(frame)
        t2_ic["final"].append(_filter_ic(frame, ic[cell]))

    return {
        "task1": {
            **{key: _concat(value) for key, value in t1_frames.items()},
            "ic_features": {key: _concat(value) for key, value in t1_ic.items()},
        },
        "task2": {
            **{key: _concat(t2_frames[key]) for key in ("train", "val", "holdout")},
            "ic_features": {
                key: _concat(t2_ic[key]) for key in ("train", "val", "holdout")
            },
        },
        "final": {
            "test_clean": _concat(t2_frames["final"]),
            "ic_features": {"test_clean": _concat(t2_ic["final"])},
        },
    }


def build_metadata(split: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    prep = config["preprocessing"]
    norm = prep["normalization"]
    common = {
        "feature_columns": ["sequence"],
        "norm_params": {
            "sequence_length": int(prep["sequence_length"]),
            "input_channels": 3,
            "channel_names": ["voltage", "current", "temperature"],
            "voltage_range": list(norm["voltage_range"]),
            "current_range": list(norm["current_range"]),
            "temperature_range": list(norm["temperature_range"]),
            "capacity_label_source": "Crate diagnostic capacity interpolation",
        },
        "config": config,
        "dataset_source": "MIC",
        "dataset_family": "UofM pouch-cell raw timeseries",
        "protocol_version": config["protocol"]["version"],
        "protocol_description": config["protocol"]["description"],
        "raw_timeseries": True,
        "input_channels": ["voltage", "current", "temperature"],
        "capacity_label_source": "Crate diagnostic capacity interpolation",
    }
    return {
        "task1": {
            "train": split["task1"]["train"],
            "val": split["task1"]["val"],
            "test_old": split["task1"]["test_old"],
            "test": pd.DataFrame(),
            "ic_features": {**split["task1"]["ic_features"], "test": pd.DataFrame()},
            **common,
        },
        "task2": {
            "train": split["task2"]["train"],
            "val": split["task2"]["val"],
            "holdout": split["task2"]["holdout"],
            "ic_features": split["task2"]["ic_features"],
            **common,
        },
        "final": {
            "test_clean": split["final"]["test_clean"],
            "ic_features": split["final"]["ic_features"],
            **common,
        },
    }


def validate(metadata: dict[str, Any]) -> None:
    roles = {
        "task1_train": metadata["task1"]["train"],
        "task1_val": metadata["task1"]["val"],
        "task1_old": metadata["task1"]["test_old"],
        "task2_train": metadata["task2"]["train"],
        "task2_val": metadata["task2"]["val"],
        "task2_holdout": metadata["task2"]["holdout"],
        "final": metadata["final"]["test_clean"],
    }
    for name, frame in roles.items():
        if frame.empty:
            raise ValueError(f"Empty MIC raw split: {name}")
        shapes = {tuple(value.shape) for value in frame["sequence"]}
        if shapes != {(100, 3)}:
            raise ValueError(f"{name} has invalid shapes {shapes}")
        if not frame["soh"].between(0.4, 1.1).all():
            raise ValueError(f"{name} contains implausible diagnostic SOH labels")

    update = pd.concat(
        [
            metadata["task2"]["train"],
            metadata["task2"]["val"],
            metadata["task2"]["holdout"],
        ]
    )
    final = metadata["final"]["test_clean"]
    overlap = update.merge(
        final[["battery_id", "cycle_index"]].drop_duplicates(),
        on=["battery_id", "cycle_index"],
    )
    if not overlap.empty:
        raise ValueError("MIC update/final overlap detected")


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    loader = MICRawTimeseriesLoader(config)
    extractor = ICFeatureExtractor(config)
    processed = [process_cell(cell, loader, extractor) for cell in collect_cells(config["protocol"])]
    split = split_protocol(processed, config["protocol"])
    metadata = build_metadata(split, config)
    validate(metadata)

    output = Path(config["data"]["processed_data_dir"])
    ensure_dir(str(output))
    names = config["output"]["metadata_files"]
    for key, filename in [
        ("task1", names["task1"]),
        ("task2", names["task2_clean"]),
        ("final", names["final_test"]),
    ]:
        with (output / filename).open("wb") as handle:
            pickle.dump(metadata[key], handle, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"[OK] {output / filename}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
