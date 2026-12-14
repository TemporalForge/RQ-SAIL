"""
XJTU battery aging dataset loader.

This loader parses the real XJTU `.mat` files and converts each recorded
charge/discharge cycle into the same structure used by the existing external
datasets. Each `.mat` file contains:

- `data`: per-cycle full time-series traces
- `summary`: per-cycle summary statistics including discharge capacity

The loader uses the per-cycle summary capacity as the SOH label source and the
charge segment of the raw trace as the sequence feature source.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from scipy.io import loadmat


class XJTUBatteryLoader:
    """Load one XJTU cell file and expose project-compatible cycle structures."""

    def __init__(self, config: dict):
        self.config = config
        data_cfg = config.get("data", {})
        parsing_cfg = config.get("parsing", {})
        dataset_info = config.get("dataset_info", {})

        self.raw_data_dir = Path(data_cfg["raw_data_dir"])
        self.battery_ids = list(data_cfg.get("battery_ids", []))
        self.battery_metadata = dataset_info.get("battery_metadata", {})
        self.min_segment_points = int(parsing_cfg.get("min_segment_points", 30))
        self.charge_current_threshold = float(parsing_cfg.get("charge_current_threshold", 0.1))
        self.discharge_current_threshold = float(parsing_cfg.get("discharge_current_threshold", -0.1))

    def load_battery(self, battery_id: str) -> Dict:
        """Load one XJTU battery file and parse all valid logical cycles."""
        file_path = self._resolve_battery_file(battery_id)
        if not file_path.exists():
            raise FileNotFoundError(f"XJTU battery file not found: {file_path}")

        mat = loadmat(str(file_path), squeeze_me=True, struct_as_record=False)
        if "data" not in mat or "summary" not in mat:
            raise KeyError(f"{file_path.name} must contain both `data` and `summary` fields.")

        raw_cycles = np.atleast_1d(mat["data"])
        summary = mat["summary"]
        discharge_capacities = np.atleast_1d(summary.discharge_capacity_Ah).astype(np.float64)

        num_cycles = min(len(raw_cycles), len(discharge_capacities))
        cycles: List[Dict] = []
        for idx in range(num_cycles):
            raw_cycle = raw_cycles[idx]
            discharge_capacity = float(discharge_capacities[idx])
            if not np.isfinite(discharge_capacity) or discharge_capacity <= 0:
                continue

            charge_cycle = self._segment_to_cycle(
                battery_id=battery_id,
                cycle_index=idx + 1,
                raw_cycle=raw_cycle,
                cycle_type="charge",
                discharge_capacity=discharge_capacity,
            )
            if charge_cycle is not None:
                cycles.append(charge_cycle)

            discharge_cycle = self._segment_to_cycle(
                battery_id=battery_id,
                cycle_index=idx + 1,
                raw_cycle=raw_cycle,
                cycle_type="discharge",
                discharge_capacity=discharge_capacity,
            )
            if discharge_cycle is not None:
                cycles.append(discharge_cycle)

        if not cycles:
            raise ValueError(f"{battery_id} contains no valid XJTU charge/discharge cycles.")

        cycles.sort(
            key=lambda item: (
                int(item["cycle_index"]),
                0 if item["type"] == "charge" else 1,
                int(item["segment_index"]),
            )
        )
        return {
            "battery_id": battery_id,
            "cycles": cycles,
            "num_cycles": len(cycles),
            "num_logical_cycles": num_cycles,
        }

    def extract_discharge_capacities(self, battery_data: Dict) -> List[Dict]:
        capacities: List[Dict] = []
        for cycle in battery_data["cycles"]:
            if cycle.get("type") == "discharge" and "discharge_capacity" in cycle:
                capacities.append(
                    {
                        "cycle_index": int(cycle["cycle_index"]),
                        "capacity": float(cycle["discharge_capacity"]),
                    }
                )
        return capacities

    def calculate_initial_capacity(self, battery_data: Dict, num_cycles: int = 5) -> float:
        capacities = self.extract_discharge_capacities(battery_data)
        if len(capacities) < num_cycles:
            raise ValueError(
                f"{battery_data['battery_id']} only has {len(capacities)} valid discharge cycles; "
                f"cannot compute initial capacity from the first {num_cycles} cycles."
            )
        return float(np.mean([item["capacity"] for item in capacities[:num_cycles]]))

    @staticmethod
    def calculate_soh(capacity: float, initial_capacity: float) -> float:
        if initial_capacity <= 0:
            return 0.0
        return float(np.clip(capacity / initial_capacity, 0.0, 1.0))

    def build_charge_discharge_pairs(self, battery_data: Dict, initial_capacity: float) -> List[Dict]:
        grouped: Dict[int, Dict[str, Dict]] = {}
        for cycle in battery_data["cycles"]:
            cidx = int(cycle["cycle_index"])
            grouped.setdefault(cidx, {})
            grouped[cidx][cycle["type"]] = cycle

        pairs: List[Dict] = []
        for cycle_index in sorted(grouped.keys()):
            pair = grouped[cycle_index]
            charge_cycle = pair.get("charge")
            discharge_cycle = pair.get("discharge")
            if charge_cycle is None or discharge_cycle is None:
                continue

            discharge_capacity = float(discharge_cycle.get("discharge_capacity", np.nan))
            if not np.isfinite(discharge_capacity) or discharge_capacity <= 0:
                continue

            pairs.append(
                {
                    "battery_id": battery_data["battery_id"],
                    "charge_cycle_index": cycle_index,
                    "discharge_cycle_index": cycle_index,
                    "voltage": charge_cycle["voltage"].copy(),
                    "current": charge_cycle["current"].copy(),
                    "time": charge_cycle["time"].copy(),
                    "temperature": None
                    if charge_cycle.get("temperature") is None
                    else charge_cycle["temperature"].copy(),
                    "discharge_capacity": discharge_capacity,
                    "initial_capacity": initial_capacity,
                    "soh": self.calculate_soh(discharge_capacity, initial_capacity),
                }
            )
        return pairs

    @staticmethod
    def get_charge_data_for_ic(cycle_data: Dict) -> Optional[Dict]:
        if cycle_data.get("type") != "charge":
            return None
        required = ["voltage", "current", "time"]
        if not all(key in cycle_data for key in required):
            return None
        return {key: cycle_data[key] for key in required}

    def _resolve_battery_file(self, battery_id: str) -> Path:
        battery_meta = self.battery_metadata.get(battery_id, self._default_battery_meta(battery_id))
        batch_subdir = str(battery_meta.get("batch_subdir", ""))
        file_name = str(battery_meta.get("file_name", f"{battery_id}.mat"))
        return self.raw_data_dir / batch_subdir / file_name

    @staticmethod
    def _default_battery_meta(battery_id: str) -> Dict:
        defaults = [
            ("2C_battery-", "Batch-1"),
            ("3C_battery-", "Batch-2"),
            ("R2.5_battery-", "Batch-3"),
            ("R3_battery-", "Batch-4"),
            ("RW_battery-", "Batch-5"),
            ("Sim_satellite_battery-", "Batch-6"),
        ]
        for prefix, batch_subdir in defaults:
            if battery_id.startswith(prefix):
                return {"batch_subdir": batch_subdir, "file_name": f"{battery_id}.mat"}
        return {"file_name": f"{battery_id}.mat"}

    def _segment_to_cycle(
        self,
        battery_id: str,
        cycle_index: int,
        raw_cycle,
        cycle_type: str,
        discharge_capacity: float,
    ) -> Optional[Dict]:
        current = np.atleast_1d(raw_cycle.current_A).astype(np.float64)
        voltage = np.atleast_1d(raw_cycle.voltage_V).astype(np.float64)
        time_minutes = np.atleast_1d(raw_cycle.relative_time_min).astype(np.float64)
        temperature = np.atleast_1d(raw_cycle.temperature_C).astype(np.float64)

        if not (len(current) == len(voltage) == len(time_minutes) == len(temperature)):
            return None
        if cycle_type == "charge":
            mask = current > self.charge_current_threshold
        else:
            mask = current < self.discharge_current_threshold
        if int(mask.sum()) < self.min_segment_points:
            return None

        seg_voltage = voltage[mask]
        seg_current = current[mask]
        seg_time = time_minutes[mask] * 60.0
        seg_time = seg_time - seg_time[0]
        seg_temperature = temperature[mask]
        if len(seg_time) < 2 or np.any(np.diff(seg_time) < 0):
            seg_time = np.arange(len(seg_time), dtype=np.float64)

        cycle = {
            "battery_id": battery_id,
            "cycle_index": int(cycle_index),
            "segment_index": 0 if cycle_type == "charge" else 1,
            "type": cycle_type,
            "raw_description": str(getattr(raw_cycle, "description", "")),
            "voltage": seg_voltage,
            "current": seg_current,
            "time": seg_time,
            "temperature": seg_temperature if np.isfinite(seg_temperature).sum() >= max(10, len(seg_temperature) // 4) else None,
        }
        if cycle_type == "discharge":
            cycle["discharge_capacity"] = float(discharge_capacity)
        return cycle
