"""
HUST 77-cell dataset loader.

作用：
1. 基于真实 `.pkl` 结构解析 HUST 77-cell 数据，不臆造字段。
2. 输出与当前 NASA / CALCE / Oxford 主线兼容的 charge / discharge cycle 结构。
3. 优先使用原始 `dq` 作为每个 cycle 的放电容量；充电段由真实状态列拼接。
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


class HUSTBatteryLoader:
    """HUST 数据加载器。"""

    def __init__(self, config: dict):
        self.config = config
        data_cfg = config.get("data", {})
        parsing_cfg = config.get("parsing", {})

        self.raw_data_dir = Path(data_cfg["raw_data_dir"])
        self.battery_ids = list(data_cfg.get("battery_ids", []))
        self.min_segment_points = int(parsing_cfg.get("min_segment_points", 20))

        self.status_col = parsing_cfg.get("status_column", "Status")
        self.cycle_col = parsing_cfg.get("cycle_column", "Cycle number")
        self.current_col = parsing_cfg.get("current_column", "Current (mA)")
        self.voltage_col = parsing_cfg.get("voltage_column", "Voltage (V)")
        self.capacity_col = parsing_cfg.get("capacity_column", "Capacity (mAh)")
        self.time_col = parsing_cfg.get("time_column", "Time (s)")

        self.charge_statuses = set(
            parsing_cfg.get(
                "charge_statuses",
                [
                    "Constant current charge",
                    "Constant current-constant voltage charge",
                ],
            )
        )
        self.discharge_status_prefix = parsing_cfg.get(
            "discharge_status_prefix",
            "Constant current discharge",
        )

    def load_battery(self, battery_id: str) -> Dict:
        """加载单个 HUST 电池。"""
        file_path = self.raw_data_dir / f"{battery_id}.pkl"
        if not file_path.exists():
            raise FileNotFoundError(f"未找到 HUST 电池文件: {file_path}")

        with file_path.open("rb") as handle:
            raw_obj = pickle.load(handle)

        if battery_id not in raw_obj:
            keys = sorted(raw_obj.keys())
            raise KeyError(f"HUST 文件 {file_path.name} 不包含键 {battery_id}，实际键: {keys}")

        entry = raw_obj[battery_id]
        data_map = entry.get("data", {})
        dq_map = entry.get("dq", {})

        if not isinstance(data_map, dict) or not data_map:
            raise ValueError(f"{battery_id} 的 data 字段为空或格式错误")

        all_cycles: List[Dict] = []
        for cycle_index in sorted(data_map.keys()):
            cycle_df = data_map[cycle_index]
            if not isinstance(cycle_df, pd.DataFrame) or cycle_df.empty:
                continue

            charge_cycle = self._build_charge_cycle(
                battery_id=battery_id,
                cycle_index=int(cycle_index),
                cycle_df=cycle_df,
            )
            if charge_cycle is not None:
                all_cycles.append(charge_cycle)

            discharge_cycle = self._build_discharge_cycle(
                battery_id=battery_id,
                cycle_index=int(cycle_index),
                cycle_df=cycle_df,
                dq_map=dq_map,
            )
            if discharge_cycle is not None:
                all_cycles.append(discharge_cycle)

        if not all_cycles:
            raise ValueError(f"{battery_id} 未解析出任何有效 charge/discharge cycle")

        all_cycles.sort(
            key=lambda item: (
                int(item["cycle_index"]),
                0 if item["type"] == "charge" else 1,
                int(item["segment_index"]),
            )
        )
        return {
            "battery_id": battery_id,
            "cycles": all_cycles,
            "num_cycles": len(all_cycles),
        }

    def extract_discharge_capacities(self, battery_data: Dict) -> List[Dict]:
        capacities = []
        for cycle in battery_data["cycles"]:
            if cycle.get("type") == "discharge" and "discharge_capacity" in cycle:
                capacities.append(
                    {
                        "cycle_index": int(cycle["cycle_index"]),
                        "capacity": float(cycle["discharge_capacity"]),
                    }
                )
        return capacities

    def calculate_initial_capacity(self, battery_data: Dict, num_cycles: int = 3) -> float:
        capacities = self.extract_discharge_capacities(battery_data)
        if len(capacities) < num_cycles:
            raise ValueError(
                f"{battery_data['battery_id']} 只有 {len(capacities)} 个有效放电 cycle，"
                f"不足以计算前 {num_cycles} 个周期的初始容量。"
            )
        return float(np.mean([item["capacity"] for item in capacities[:num_cycles]]))

    @staticmethod
    def calculate_soh(capacity: float, initial_capacity: float) -> float:
        if initial_capacity <= 0:
            return 0.0
        return float(capacity / initial_capacity)

    def build_charge_discharge_pairs(self, battery_data: Dict, initial_capacity: float) -> List[Dict]:
        grouped: Dict[int, Dict[str, Dict]] = {}
        for cycle in battery_data["cycles"]:
            cidx = int(cycle["cycle_index"])
            grouped.setdefault(cidx, {})
            grouped[cidx][cycle["type"]] = cycle

        pairs: List[Dict] = []
        for cycle_index in sorted(grouped.keys()):
            cycle_pair = grouped[cycle_index]
            charge_cycle = cycle_pair.get("charge")
            discharge_cycle = cycle_pair.get("discharge")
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
                    "temperature": charge_cycle["temperature"].copy(),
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

    def _build_charge_cycle(
        self,
        battery_id: str,
        cycle_index: int,
        cycle_df: pd.DataFrame,
    ) -> Optional[Dict]:
        charge_df = cycle_df[cycle_df[self.status_col].isin(self.charge_statuses)].copy()
        return self._frame_to_cycle(
            battery_id=battery_id,
            cycle_index=cycle_index,
            segment_index=0,
            cycle_type="charge",
            frame=charge_df,
            discharge_capacity_ah=None,
        )

    def _build_discharge_cycle(
        self,
        battery_id: str,
        cycle_index: int,
        cycle_df: pd.DataFrame,
        dq_map: dict,
    ) -> Optional[Dict]:
        status_series = cycle_df[self.status_col].astype(str)
        discharge_df = cycle_df[status_series.str.startswith(self.discharge_status_prefix)].copy()

        dq_value = dq_map.get(cycle_index)
        discharge_capacity_ah = None
        if dq_value is not None and np.isfinite(float(dq_value)):
            discharge_capacity_ah = float(dq_value) / 1000.0

        return self._frame_to_cycle(
            battery_id=battery_id,
            cycle_index=cycle_index,
            segment_index=1,
            cycle_type="discharge",
            frame=discharge_df,
            discharge_capacity_ah=discharge_capacity_ah,
        )

    def _frame_to_cycle(
        self,
        battery_id: str,
        cycle_index: int,
        segment_index: int,
        cycle_type: str,
        frame: pd.DataFrame,
        discharge_capacity_ah: Optional[float],
    ) -> Optional[Dict]:
        if frame.empty or len(frame) < self.min_segment_points:
            return None

        frame = frame.sort_values(self.time_col).reset_index(drop=True)

        time_seconds = pd.to_numeric(frame[self.time_col], errors="coerce").to_numpy(dtype=np.float64)
        voltage = pd.to_numeric(frame[self.voltage_col], errors="coerce").to_numpy(dtype=np.float64)
        current_ma = pd.to_numeric(frame[self.current_col], errors="coerce").to_numpy(dtype=np.float64)
        capacity_mah = pd.to_numeric(frame[self.capacity_col], errors="coerce").to_numpy(dtype=np.float64)

        valid_mask = (
            np.isfinite(time_seconds)
            & np.isfinite(voltage)
            & np.isfinite(current_ma)
            & np.isfinite(capacity_mah)
        )
        if valid_mask.sum() < self.min_segment_points:
            return None

        time_seconds = time_seconds[valid_mask]
        voltage = voltage[valid_mask]
        current = current_ma[valid_mask] / 1000.0

        if not np.all(np.diff(time_seconds) >= 0):
            order = np.argsort(time_seconds, kind="mergesort")
            time_seconds = time_seconds[order]
            voltage = voltage[order]
            current = current[order]

        time_seconds = time_seconds - time_seconds[0]
        temperature = np.full_like(time_seconds, np.nan, dtype=np.float64)

        cycle = {
            "battery_id": battery_id,
            "cycle_index": int(cycle_index),
            "segment_index": int(segment_index),
            "type": cycle_type,
            "voltage": voltage,
            "current": current,
            "time": time_seconds,
            "temperature": temperature,
        }

        if cycle_type == "discharge":
            if discharge_capacity_ah is None or discharge_capacity_ah <= 0:
                return None
            cycle["discharge_capacity"] = float(discharge_capacity_ah)

        return cycle
