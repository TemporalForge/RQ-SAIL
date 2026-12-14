#!/usr/bin/env python3
"""Create audited channel-only metadata views without changing labels or splits."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--channels", default="0,1")
    parser.add_argument("--names", default="voltage,current")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source = Path(args.source)
    output = Path(args.output)
    channels = [int(item) for item in args.channels.split(",")]
    names = [item.strip() for item in args.names.split(",")]
    if len(channels) != len(names):
        raise ValueError("Channel indices and names must have equal lengths.")
    output.mkdir(parents=True, exist_ok=True)

    files = [
        "metadata_task1.pkl",
        "metadata_task2_clean.pkl",
        "metadata_final_test.pkl",
    ]
    summary = {}
    for filename in files:
        with (source / filename).open("rb") as handle:
            metadata = pickle.load(handle)
        frame_counts = {}
        for key, value in metadata.items():
            if not isinstance(value, pd.DataFrame) or "sequence" not in value.columns:
                continue
            converted = value.copy()
            converted["sequence"] = converted["sequence"].map(
                lambda sequence: np.asarray(sequence, dtype=np.float32)[:, channels]
            )
            shapes = {tuple(item.shape) for item in converted["sequence"]}
            if shapes and shapes != {(100, len(channels))}:
                raise ValueError(f"{filename}:{key} unexpected shapes {shapes}")
            metadata[key] = converted
            frame_counts[key] = len(converted)

        norm = dict(metadata.get("norm_params", {}))
        norm.update(
            {
                "input_channels": len(channels),
                "channel_names": names,
                "audited_channel_indices": channels,
                "channel_view_source": str(source),
            }
        )
        metadata["norm_params"] = norm
        metadata["input_channels"] = names
        metadata["valid_channel_view"] = True
        metadata["channel_view_source"] = str(source)
        with (output / filename).open("wb") as handle:
            pickle.dump(metadata, handle, protocol=pickle.HIGHEST_PROTOCOL)
        summary[filename] = frame_counts

    manifest = {
        "source": str(source),
        "output": str(output),
        "channels": channels,
        "channel_names": names,
        "labels_changed": False,
        "split_membership_changed": False,
        "files": summary,
    }
    (output / "valid_channel_view_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
