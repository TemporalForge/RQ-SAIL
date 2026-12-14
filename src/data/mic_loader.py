"""MIC/UofM pouch-cell aging dataset loader.

The local MIC copy stores one folder per cell with raw cycling traces and
auxiliary OCV/C-rate/resistance files.  For the current SOH incremental
experiments we use only ``cycling_wExpansion.csv`` and build one summary sample
per aging cycle.  The mapping below is verified from the raw cycling
temperature/current profiles and matches the public MIC protocol description:
temperature is varied across 25/-5/45 C, DOD across 100/50%, and protocol
across C/5, 1.5C, 2C, and drive-cycle discharge groups.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd


MIC_CELL_METADATA: dict[str, dict[str, object]] = {
    "01": {"temperature_c": 25, "dod_pct": 100, "charge_rate": "C/5", "discharge_profile": "C/5", "group": "baseline_full"},
    "02": {"temperature_c": -5, "dod_pct": 100, "charge_rate": "C/5", "discharge_profile": "C/5", "group": "baseline_full"},
    "03": {"temperature_c": 45, "dod_pct": 100, "charge_rate": "C/5", "discharge_profile": "C/5", "group": "baseline_full"},
    "04": {"temperature_c": 25, "dod_pct": 100, "charge_rate": "1.5C", "discharge_profile": "1.5C", "group": "fast15_full"},
    "05": {"temperature_c": -5, "dod_pct": 100, "charge_rate": "1.5C", "discharge_profile": "1.5C", "group": "fast15_full"},
    "06": {"temperature_c": 45, "dod_pct": 100, "charge_rate": "1.5C", "discharge_profile": "1.5C", "group": "fast15_full"},
    "07": {"temperature_c": 25, "dod_pct": 100, "charge_rate": "2C", "discharge_profile": "2C", "group": "fast20_full"},
    "08": {"temperature_c": -5, "dod_pct": 100, "charge_rate": "2C", "discharge_profile": "2C", "group": "fast20_full"},
    "09": {"temperature_c": 45, "dod_pct": 100, "charge_rate": "2C", "discharge_profile": "2C", "group": "fast20_full"},
    "10": {"temperature_c": 25, "dod_pct": 100, "charge_rate": "C/5", "discharge_profile": "1.5C", "group": "mixed_full"},
    "11": {"temperature_c": -5, "dod_pct": 100, "charge_rate": "C/5", "discharge_profile": "1.5C", "group": "mixed_full"},
    "12": {"temperature_c": 45, "dod_pct": 100, "charge_rate": "C/5", "discharge_profile": "1.5C", "group": "mixed_full"},
    "13": {"temperature_c": 25, "dod_pct": 50, "charge_rate": "C/5", "discharge_profile": "C/5", "group": "baseline_half"},
    "14": {"temperature_c": -5, "dod_pct": 50, "charge_rate": "C/5", "discharge_profile": "C/5", "group": "baseline_half"},
    "15": {"temperature_c": 45, "dod_pct": 50, "charge_rate": "C/5", "discharge_profile": "C/5", "group": "baseline_half"},
    "16": {"temperature_c": 25, "dod_pct": 50, "charge_rate": "C/5", "discharge_profile": "1.5C", "group": "mixed_half"},
    "17": {"temperature_c": -5, "dod_pct": 50, "charge_rate": "C/5", "discharge_profile": "1.5C", "group": "mixed_half"},
    "18": {"temperature_c": 45, "dod_pct": 50, "charge_rate": "C/5", "discharge_profile": "1.5C", "group": "mixed_half"},
    "19": {"temperature_c": 25, "dod_pct": 50, "charge_rate": "1.5C", "discharge_profile": "drive_cycle", "group": "drive_half"},
    "20": {"temperature_c": -5, "dod_pct": 50, "charge_rate": "1.5C", "discharge_profile": "drive_cycle", "group": "drive_half"},
    "21": {"temperature_c": 45, "dod_pct": 50, "charge_rate": "1.5C", "discharge_profile": "drive_cycle", "group": "drive_half"},
}


MIC_SUMMARY_FEATURES = [
    "voltage_mean",
    "voltage_std",
    "voltage_min",
    "voltage_max",
    "voltage_slope",
    "current_mean",
    "current_std",
    "current_abs_mean",
    "charge_current_mean",
    "discharge_current_abs_mean",
    "temperature_mean",
    "temperature_std",
    "temperature_delta",
    "expansion_mean",
    "expansion_delta",
    "duration_s",
]


@dataclass(frozen=True)
class MICBatteryMetadata:
    battery_id: str
    temperature_c: int
    dod_pct: int
    charge_rate: str
    discharge_profile: str
    group: str
    chemistry: str = "NMC111/graphite"

    @property
    def operating_condition(self) -> str:
        return f"{self.group}_{self.temperature_c}C_{self.dod_pct}DOD"

    @property
    def domain_group(self) -> str:
        return f"MIC_{self.group}_{self.temperature_c}C"


class MICBatteryLoader:
    """Load MIC cycling traces and convert them into cycle-summary rows."""

    def __init__(self, config: dict):
        data_cfg = config.get("data", {})
        preprocessing_cfg = config.get("preprocessing", {})
        self.raw_data_dir = Path(data_cfg["raw_data_dir"])
        self.min_cycle_points = int(preprocessing_cfg.get("min_cycle_points", 20))
        self.initial_capacity_cycles = int(
            preprocessing_cfg.get("initial_capacity", {}).get("num_cycles", 5)
        )

    def metadata_for(self, battery_id: str) -> MICBatteryMetadata:
        key = f"{int(battery_id):02d}"
        if key not in MIC_CELL_METADATA:
            raise KeyError(f"Unknown MIC cell id: {battery_id}")
        meta = MIC_CELL_METADATA[key]
        return MICBatteryMetadata(
            battery_id=key,
            temperature_c=int(meta["temperature_c"]),
            dod_pct=int(meta["dod_pct"]),
            charge_rate=str(meta["charge_rate"]),
            discharge_profile=str(meta["discharge_profile"]),
            group=str(meta["group"]),
        )

    def load_battery(self, battery_id: str) -> dict:
        metadata = self.metadata_for(battery_id)
        path = self.raw_data_dir / metadata.battery_id / "cycling_wExpansion.csv"
        if not path.exists():
            raise FileNotFoundError(f"MIC cycling file not found: {path}")

        usecols = [
            "Time [s]",
            "Current [mA]",
            "Voltage [V]",
            "Expansion [mu m]",
            "Temperature [C]",
            "Capacity [Ah]",
            "Cycle number",
        ]
        df = pd.read_csv(path, usecols=usecols)
        df = df.rename(
            columns={
                "Time [s]": "time_s",
                "Current [mA]": "current_ma",
                "Voltage [V]": "voltage_v",
                "Expansion [mu m]": "expansion_um",
                "Temperature [C]": "temperature_c_measured",
                "Capacity [Ah]": "capacity_ah",
                "Cycle number": "cycle_index",
            }
        )
        df = df[df["cycle_index"] > 0].copy()
        if df.empty:
            raise ValueError(f"{metadata.battery_id} has no valid aging cycles.")

        rows = []
        for cycle_index, group in df.groupby("cycle_index", sort=True):
            if len(group) < self.min_cycle_points:
                continue
            row = self._summarize_cycle(metadata, int(cycle_index), group)
            if row is not None:
                rows.append(row)

        if not rows:
            raise ValueError(f"{metadata.battery_id} produced no valid MIC cycles.")
        initial_capacity = self._initial_capacity(rows)
        for row in rows:
            row["initial_capacity"] = initial_capacity
            row["soh"] = float(np.clip(row["discharge_capacity"] / initial_capacity, 0.0, 1.0))
        return {
            "battery_id": metadata.battery_id,
            "metadata": metadata,
            "samples": rows,
            "num_cycles": len(rows),
            "initial_capacity": initial_capacity,
        }

    def _initial_capacity(self, rows: list[dict]) -> float:
        capacities = np.array([row["discharge_capacity"] for row in rows], dtype=np.float64)
        valid = capacities[np.isfinite(capacities) & (capacities > 0)]
        if len(valid) < self.initial_capacity_cycles:
            raise ValueError("Not enough valid MIC capacity values to estimate initial capacity.")
        return float(np.mean(valid[: self.initial_capacity_cycles]))

    def _summarize_cycle(
        self,
        metadata: MICBatteryMetadata,
        cycle_index: int,
        group: pd.DataFrame,
    ) -> dict | None:
        voltage = group["voltage_v"].astype(float).to_numpy()
        current_a = group["current_ma"].astype(float).to_numpy() / 1000.0
        temperature = group["temperature_c_measured"].astype(float).to_numpy()
        expansion = group["expansion_um"].astype(float).to_numpy()
        time_s = group["time_s"].astype(float).to_numpy()
        capacity = group["capacity_ah"].astype(float).to_numpy()

        temperature = np.where(np.abs(temperature) > 80.0, np.nan, temperature)
        expansion = np.where(np.abs(expansion) > 1e5, np.nan, expansion)

        valid_capacity = capacity[np.isfinite(capacity) & (capacity > 0)]
        if len(valid_capacity) == 0:
            return None
        discharge_capacity = float(np.nanmax(valid_capacity))
        if not np.isfinite(discharge_capacity) or discharge_capacity <= 0:
            return None

        duration_s = float(np.nanmax(time_s) - np.nanmin(time_s)) if len(time_s) else 0.0
        if not np.isfinite(duration_s) or duration_s <= 0:
            duration_s = float(len(group))

        feature_values = {
            "voltage_mean": self._nanmean(voltage),
            "voltage_std": self._nanstd(voltage),
            "voltage_min": self._nanmin(voltage),
            "voltage_max": self._nanmax(voltage),
            "voltage_slope": self._slope(time_s, voltage),
            "current_mean": self._nanmean(current_a),
            "current_std": self._nanstd(current_a),
            "current_abs_mean": self._nanmean(np.abs(current_a)),
            "charge_current_mean": self._signed_mean(current_a, sign=1),
            "discharge_current_abs_mean": abs(self._signed_mean(current_a, sign=-1)),
            "temperature_mean": self._nanmean(temperature),
            "temperature_std": self._nanstd(temperature),
            "temperature_delta": self._delta(temperature),
            "expansion_mean": self._nanmean(expansion),
            "expansion_delta": self._delta(expansion),
            "duration_s": duration_s,
        }
        vector = np.array([feature_values[name] for name in MIC_SUMMARY_FEATURES], dtype=np.float32)
        if np.any(~np.isfinite(vector)):
            return None

        return {
            "battery_id": metadata.battery_id,
            "cycle_index": cycle_index,
            "summary_vector": vector,
            "proxy_vector": np.array(
                [feature_values["temperature_mean"], feature_values["duration_s"]],
                dtype=np.float32,
            ),
            "discharge_capacity": discharge_capacity,
            "temperature_c": metadata.temperature_c,
            "temperature_c_measured": feature_values["temperature_mean"],
            "dod_pct": metadata.dod_pct,
            "charge_rate": metadata.charge_rate,
            "discharge_profile": metadata.discharge_profile,
            "chemistry": metadata.chemistry,
            "operating_condition": metadata.operating_condition,
            "domain_group": metadata.domain_group,
        }

    @staticmethod
    def _nanmean(values: np.ndarray) -> float:
        return float(np.nanmean(values)) if np.isfinite(values).any() else 0.0

    @staticmethod
    def _nanstd(values: np.ndarray) -> float:
        return float(np.nanstd(values)) if np.isfinite(values).any() else 0.0

    @staticmethod
    def _nanmin(values: np.ndarray) -> float:
        return float(np.nanmin(values)) if np.isfinite(values).any() else 0.0

    @staticmethod
    def _nanmax(values: np.ndarray) -> float:
        return float(np.nanmax(values)) if np.isfinite(values).any() else 0.0

    @staticmethod
    def _delta(values: np.ndarray) -> float:
        finite = values[np.isfinite(values)]
        if len(finite) < 2:
            return 0.0
        return float(finite[-1] - finite[0])

    @staticmethod
    def _signed_mean(current_a: np.ndarray, sign: int) -> float:
        if sign > 0:
            selected = current_a[current_a > 0.05]
        else:
            selected = current_a[current_a < -0.05]
        if len(selected) == 0:
            return 0.0
        return float(np.nanmean(selected))

    @staticmethod
    def _slope(time_s: np.ndarray, values: np.ndarray) -> float:
        mask = np.isfinite(time_s) & np.isfinite(values)
        if int(mask.sum()) < 3:
            return 0.0
        x = time_s[mask].astype(np.float64)
        y = values[mask].astype(np.float64)
        x = x - x[0]
        denom = float(np.dot(x, x))
        if denom <= 1e-12:
            return 0.0
        return float(np.dot(x, y - y[0]) / denom)


def collect_mic_condition_table(cell_ids: Iterable[str]) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for cell_id in cell_ids:
        meta = MIC_CELL_METADATA[f"{int(cell_id):02d}"]
        rows.append({"battery_id": f"{int(cell_id):02d}", **meta})
    return pd.DataFrame(rows)
