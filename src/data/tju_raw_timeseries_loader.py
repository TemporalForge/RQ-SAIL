"""Loader for the official TJU per-timestamp battery CSV archives.

The older ``tju_loader.py`` consumes the derived PINN4SOH cycle-summary
tables.  This loader is deliberately separate: it reads the original Zenodo
archives and constructs real within-cycle charge sequences.
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


RAW_COLUMNS = [
    "time/s",
    "Ecell/V",
    "<I>/mA",
    "Q discharge/mA.h",
    "Q charge/mA.h",
    "cycle number",
]


class TJURawTimeseriesLoader:
    """Read official TJU raw CSV members directly from their ZIP archives."""

    def __init__(self, config: dict[str, Any]):
        data_cfg = config["data"]
        self.archives = {
            str(key): Path(value) for key, value in data_cfg["raw_archives"].items()
        }
        self.sequence_length = int(config["preprocessing"].get("sequence_length", 100))
        self.min_charge_points = int(
            config["preprocessing"].get("min_charge_points", 20)
        )
        self.charge_current_min_a = float(
            config["preprocessing"].get("charge_current_min_a", 0.01)
        )
        self.min_discharge_charge_ratio = float(
            config["preprocessing"].get("min_discharge_charge_ratio", 0.50)
        )
        self.max_discharge_charge_ratio = float(
            config["preprocessing"].get("max_discharge_charge_ratio", 1.20)
        )
        norm_cfg = config["preprocessing"]["normalization"]
        self.voltage_range = tuple(float(x) for x in norm_cfg["voltage_range"])
        self.current_range = tuple(float(x) for x in norm_cfg["current_range"])

    @staticmethod
    def split_battery_id(battery_id: str) -> tuple[str, str]:
        parts = str(battery_id).split("::", maxsplit=1)
        if len(parts) != 2:
            raise ValueError(
                f"Expected battery id '<chemistry>::<cell>', got {battery_id!r}."
            )
        return parts[0].lower(), parts[1]

    def _find_member(self, archive: zipfile.ZipFile, cell_name: str) -> str:
        pattern = re.compile(rf"(?:^|/){re.escape(cell_name)}\.csv$")
        matches = [name for name in archive.namelist() if pattern.search(name)]
        if len(matches) != 1:
            raise FileNotFoundError(
                f"Expected one raw member for {cell_name!r}, found {matches}."
            )
        return matches[0]

    def load_battery(self, battery_id: str) -> pd.DataFrame:
        chemistry, cell_name = self.split_battery_id(battery_id)
        archive_path = self.archives.get(chemistry)
        if archive_path is None:
            raise KeyError(f"No raw archive configured for chemistry {chemistry!r}.")
        if not archive_path.exists():
            raise FileNotFoundError(archive_path)

        with zipfile.ZipFile(archive_path) as archive:
            member = self._find_member(archive, cell_name)
            with archive.open(member) as handle:
                frame = pd.read_csv(handle, usecols=RAW_COLUMNS)

        for column in RAW_COLUMNS:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame = frame.dropna(subset=["cycle number", "time/s", "Ecell/V", "<I>/mA"])
        frame["cycle number"] = frame["cycle number"].astype(int)
        return frame

    @staticmethod
    def _resample(values: np.ndarray, target_length: int) -> np.ndarray:
        source = np.asarray(values, dtype=np.float64)
        if len(source) == target_length:
            return source.copy()
        source_axis = np.linspace(0.0, 1.0, len(source))
        target_axis = np.linspace(0.0, 1.0, target_length)
        return np.interp(target_axis, source_axis, source)

    @staticmethod
    def _normalize(values: np.ndarray, bounds: tuple[float, float]) -> np.ndarray:
        lower, upper = bounds
        if upper <= lower:
            raise ValueError(f"Invalid normalization bounds: {bounds}.")
        return np.clip((values - lower) / (upper - lower), 0.0, 1.0)

    def build_charge_samples(
        self,
        battery_id: str,
        *,
        initial_capacity_cycles: int = 5,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
        """Build SOH-labelled V-I charge sequences for one battery."""

        chemistry, cell_name = self.split_battery_id(battery_id)
        condition_match = re.match(r"CY(?P<temperature>\d+)-(?P<rate>\d+)", cell_name)
        if condition_match:
            temperature = int(condition_match.group("temperature"))
            rate_token = condition_match.group("rate")
            charge_rate = (
                f"0.{rate_token.lstrip('0')}"
                if rate_token.startswith("0")
                else rate_token
            )
            operating_condition = f"{temperature}C_{charge_rate}C_charge_1C_discharge"
        else:
            operating_condition = "condition_encoded_in_cell_id"
        frame = self.load_battery(battery_id)

        cycle_capacities = frame.groupby("cycle number", sort=True).agg(
            discharge_mAh=("Q discharge/mA.h", "max"),
            charge_mAh=("Q charge/mA.h", "max"),
        )
        cycle_capacities = cycle_capacities.dropna().astype(float)
        # Some TJU cells contain periodic short diagnostic discharges.  Their
        # Q_discharge is only tens of mAh although the preceding charge is
        # roughly 3 Ah; those records are not full capacity measurements and
        # must not be interpreted as near-zero SOH.
        completeness = (
            cycle_capacities["discharge_mAh"]
            / cycle_capacities["charge_mAh"].clip(lower=1.0)
        )
        complete = (
            (completeness >= self.min_discharge_charge_ratio)
            & (completeness <= self.max_discharge_charge_ratio)
        )
        capacity_by_cycle = cycle_capacities.loc[complete, "discharge_mAh"] / 1000.0
        capacity_by_cycle = capacity_by_cycle[capacity_by_cycle > 0.0]
        if len(capacity_by_cycle) < initial_capacity_cycles:
            raise ValueError(
                f"{battery_id} has only {len(capacity_by_cycle)} valid capacities."
            )
        initial_capacity = float(
            capacity_by_cycle.iloc[:initial_capacity_cycles].mean()
        )

        samples: list[dict[str, Any]] = []
        raw_charge_records: list[dict[str, Any]] = []
        for cycle_index, cycle_frame in frame.groupby("cycle number", sort=True):
            if cycle_index not in capacity_by_cycle.index:
                continue
            current_a = cycle_frame["<I>/mA"].to_numpy(dtype=np.float64) / 1000.0
            charge_mask = current_a > self.charge_current_min_a
            if int(charge_mask.sum()) < self.min_charge_points:
                continue

            voltage = cycle_frame.loc[charge_mask, "Ecell/V"].to_numpy(dtype=np.float64)
            current = current_a[charge_mask]
            time = cycle_frame.loc[charge_mask, "time/s"].to_numpy(dtype=np.float64)
            finite = np.isfinite(voltage) & np.isfinite(current) & np.isfinite(time)
            voltage, current, time = voltage[finite], current[finite], time[finite]
            if len(voltage) < self.min_charge_points:
                continue

            # Repeated timestamps are not useful for IC integration.
            keep = np.r_[True, np.diff(time) > 0.0]
            voltage, current, time = voltage[keep], current[keep], time[keep]
            if len(voltage) < self.min_charge_points:
                continue

            voltage_resampled = self._resample(voltage, self.sequence_length)
            current_resampled = self._resample(current, self.sequence_length)
            sequence = np.stack(
                [
                    self._normalize(voltage_resampled, self.voltage_range),
                    self._normalize(current_resampled, self.current_range),
                ],
                axis=1,
            ).astype(np.float32)

            discharge_capacity = float(capacity_by_cycle.loc[cycle_index])
            sample = {
                "battery_id": battery_id,
                "cycle_index": int(cycle_index),
                "discharge_cycle_index": int(cycle_index),
                "sequence": sequence,
                "soh": discharge_capacity / initial_capacity,
                "discharge_capacity": discharge_capacity,
                "initial_capacity": initial_capacity,
                "dataset_source": "TJU",
                "dataset_family": "TJU raw timeseries",
                "chemistry": chemistry.upper(),
                "operating_condition": operating_condition,
                "domain_group": chemistry.upper(),
            }
            samples.append(sample)
            raw_charge_records.append(
                {
                    "battery_id": battery_id,
                    "cycle_index": int(cycle_index),
                    "voltage": voltage,
                    "current": current,
                    "time": time,
                }
            )

        return samples, raw_charge_records, initial_capacity
