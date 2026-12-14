"""Raw time-series loader for the MIC/UofM pouch-cell aging dataset.

Unlike :mod:`src.data.mic_loader`, this loader does not turn heterogeneous
cycle statistics into a pseudo-sequence.  Each model sample is a real charging
trajectory resampled to a common length.  SOH labels come from the independent
``Crate_wExpansion.csv`` diagnostic capacity tests and are linearly
interpolated to the intervening aging cycles.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.mic_loader import MICBatteryMetadata, MIC_CELL_METADATA


class MICRawTimeseriesLoader:
    """Build diagnostic-capacity-labelled V-I-T charging trajectories."""

    def __init__(self, config: dict[str, Any]):
        data_cfg = config["data"]
        prep = config["preprocessing"]
        norm = prep["normalization"]
        self.raw_data_dir = Path(data_cfg["raw_data_dir"])
        self.sequence_length = int(prep.get("sequence_length", 100))
        self.min_charge_points = int(prep.get("min_charge_points", 20))
        self.charge_current_min_a = float(prep.get("charge_current_min_a", 0.05))
        self.voltage_range = tuple(float(x) for x in norm["voltage_range"])
        self.current_range = tuple(float(x) for x in norm["current_range"])
        self.temperature_range = tuple(float(x) for x in norm["temperature_range"])

    @staticmethod
    def metadata_for(battery_id: str) -> MICBatteryMetadata:
        key = f"{int(battery_id):02d}"
        if key not in MIC_CELL_METADATA:
            raise KeyError(f"Unknown MIC cell id: {battery_id}")
        item = MIC_CELL_METADATA[key]
        return MICBatteryMetadata(
            battery_id=key,
            temperature_c=int(item["temperature_c"]),
            dod_pct=int(item["dod_pct"]),
            charge_rate=str(item["charge_rate"]),
            discharge_profile=str(item["discharge_profile"]),
            group=str(item["group"]),
        )

    @staticmethod
    def _resample(values: np.ndarray, target_length: int) -> np.ndarray:
        source = np.asarray(values, dtype=np.float64)
        source_axis = np.linspace(0.0, 1.0, len(source))
        target_axis = np.linspace(0.0, 1.0, target_length)
        return np.interp(target_axis, source_axis, source)

    @staticmethod
    def _normalize(values: np.ndarray, bounds: tuple[float, float]) -> np.ndarray:
        lower, upper = bounds
        if upper <= lower:
            raise ValueError(f"Invalid normalization bounds: {bounds}")
        return np.clip((values - lower) / (upper - lower), 0.0, 1.0)

    def _diagnostic_capacity(self, metadata: MICBatteryMetadata) -> pd.Series:
        """Return C-rate diagnostic capacity anchors indexed by aging cycle."""

        path = self.raw_data_dir / metadata.battery_id / "Crate_wExpansion.csv"
        frame = pd.read_csv(
            path,
            usecols=["Cycle number", "Capacity [Ah]"],
        )
        frame["Cycle number"] = pd.to_numeric(frame["Cycle number"], errors="coerce")
        frame["Capacity [Ah]"] = pd.to_numeric(frame["Capacity [Ah]"], errors="coerce")
        frame = frame.dropna()
        frame = frame[(frame["Cycle number"] >= 0) & (frame["Capacity [Ah]"] > 0)]
        anchors = frame.groupby("Cycle number", sort=True)["Capacity [Ah]"].max()
        anchors.index = anchors.index.astype(int)
        anchors = anchors[~anchors.index.duplicated(keep="last")].sort_index()
        if len(anchors) < 2:
            raise ValueError(
                f"{metadata.battery_id} has only {len(anchors)} diagnostic capacity anchors."
            )
        return anchors.astype(float)

    def load_battery(self, battery_id: str) -> dict[str, Any]:
        metadata = self.metadata_for(battery_id)
        cycling_path = (
            self.raw_data_dir / metadata.battery_id / "cycling_wExpansion.csv"
        )
        usecols = [
            "Time [s]",
            "Current [mA]",
            "Voltage [V]",
            "Temperature [C]",
            "Cycle number",
        ]
        frame = pd.read_csv(cycling_path, usecols=usecols)
        frame = frame.rename(
            columns={
                "Time [s]": "time_s",
                "Current [mA]": "current_ma",
                "Voltage [V]": "voltage_v",
                "Temperature [C]": "temperature_c",
                "Cycle number": "cycle_index",
            }
        )
        for column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame = frame.dropna(subset=["time_s", "current_ma", "voltage_v", "cycle_index"])
        frame["cycle_index"] = frame["cycle_index"].astype(int)
        frame = frame[frame["cycle_index"] > 0]

        anchors = self._diagnostic_capacity(metadata)
        anchor_cycles = anchors.index.to_numpy(dtype=float)
        anchor_capacity = anchors.to_numpy(dtype=float)
        initial_capacity = float(anchor_capacity[0])
        if not np.isfinite(initial_capacity) or initial_capacity <= 0:
            raise ValueError(f"Invalid initial diagnostic capacity for {battery_id}.")

        samples: list[dict[str, Any]] = []
        raw_records: list[dict[str, Any]] = []
        for cycle_index, group in frame.groupby("cycle_index", sort=True):
            current_a = group["current_ma"].to_numpy(dtype=float) / 1000.0
            mask = current_a > self.charge_current_min_a
            if int(mask.sum()) < self.min_charge_points:
                continue

            time = group.loc[mask, "time_s"].to_numpy(dtype=float)
            voltage = group.loc[mask, "voltage_v"].to_numpy(dtype=float)
            current = current_a[mask]
            temperature = group.loc[mask, "temperature_c"].to_numpy(dtype=float)
            finite = (
                np.isfinite(time)
                & np.isfinite(voltage)
                & np.isfinite(current)
                & np.isfinite(temperature)
                & (np.abs(temperature) <= 80.0)
            )
            time, voltage, current, temperature = (
                time[finite],
                voltage[finite],
                current[finite],
                temperature[finite],
            )
            if len(time) < self.min_charge_points:
                continue
            order = np.argsort(time, kind="stable")
            time, voltage, current, temperature = (
                time[order],
                voltage[order],
                current[order],
                temperature[order],
            )
            keep = np.r_[True, np.diff(time) > 0.0]
            time, voltage, current, temperature = (
                time[keep],
                voltage[keep],
                current[keep],
                temperature[keep],
            )
            if len(time) < self.min_charge_points:
                continue

            vr = self._resample(voltage, self.sequence_length)
            ir = self._resample(current, self.sequence_length)
            tr = self._resample(temperature, self.sequence_length)
            sequence = np.stack(
                [
                    self._normalize(vr, self.voltage_range),
                    self._normalize(ir, self.current_range),
                    self._normalize(tr, self.temperature_range),
                ],
                axis=1,
            ).astype(np.float32)

            capacity = float(
                np.interp(
                    float(cycle_index),
                    anchor_cycles,
                    anchor_capacity,
                    left=anchor_capacity[0],
                    right=anchor_capacity[-1],
                )
            )
            soh = capacity / initial_capacity
            sample = {
                "battery_id": metadata.battery_id,
                "cycle_index": int(cycle_index),
                "discharge_cycle_index": int(cycle_index),
                "sequence": sequence,
                "soh": float(soh),
                "discharge_capacity": capacity,
                "diagnostic_capacity": capacity,
                "initial_capacity": initial_capacity,
                "capacity_label_source": "Crate diagnostic capacity interpolation",
                "dataset_source": "MIC",
                "dataset_family": "UofM pouch-cell raw timeseries",
                "chemistry": metadata.chemistry,
                "temperature_c": metadata.temperature_c,
                "dod_pct": metadata.dod_pct,
                "charge_rate": metadata.charge_rate,
                "discharge_profile": metadata.discharge_profile,
                "operating_condition": metadata.operating_condition,
                "domain_group": metadata.domain_group,
            }
            samples.append(sample)
            raw_records.append(
                {
                    "battery_id": metadata.battery_id,
                    "cycle_index": int(cycle_index),
                    "voltage": voltage,
                    "current": current,
                    "temperature": temperature,
                    "time": time,
                }
            )

        if not samples:
            raise ValueError(f"{battery_id} produced no raw MIC charge samples.")
        return {
            "battery_id": metadata.battery_id,
            "metadata": metadata,
            "samples": samples,
            "raw_records": raw_records,
            "capacity_anchors": anchors,
            "initial_capacity": initial_capacity,
            "num_samples": len(samples),
        }
