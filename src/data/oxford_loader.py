"""
Oxford Battery Degradation Dataset 1 loader.

作用：
1. 只基于真实 `.mat` 结构解析 Oxford Cell1..Cell8。
2. 输出与现有 NASA/CALCE 主线兼容的 charge/discharge cycle 结构。
3. 不臆造字段；电流由 q(t) 数值导数得到，容量由 q 端点差计算。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from scipy.io import loadmat


class OxfordBatteryLoader:
    """Oxford 数据加载器。"""

    def __init__(self, config: dict):
        self.config = config
        data_cfg = config.get("data", {})
        parsing_cfg = config.get("parsing", {})

        self.raw_data_dir = Path(data_cfg["raw_data_dir"])
        self.battery_ids = list(data_cfg.get("battery_ids", []))
        self.mat_filename = parsing_cfg.get(
            "mat_filename",
            "Oxford_Battery_Degradation_Dataset_1.mat",
        )
        self.min_segment_points = int(parsing_cfg.get("min_segment_points", 30))
        self.charge_segment_name = parsing_cfg.get("charge_segment_name", "C1ch")
        self.discharge_segment_name = parsing_cfg.get("discharge_segment_name", "C1dc")

        self._mat_cache: Optional[dict] = None

    def load_battery(self, battery_id: str) -> Dict:
        """加载单个 Oxford cell 的全部 cycle 片段。"""
        mat = self._load_mat()
        if battery_id not in mat:
            available = sorted(key for key in mat.keys() if key.startswith("Cell"))
            raise KeyError(f"Oxford 原始文件中不存在 {battery_id}；可用 cell: {available}")

        cell_obj = mat[battery_id]
        cycle_names = list(getattr(cell_obj, "_fieldnames", []))
        if not cycle_names:
            raise ValueError(f"{battery_id} 没有可解析的 cycle 字段。")

        cycles: List[Dict] = []
        for cycle_name in cycle_names:
            cycle_obj = getattr(cell_obj, cycle_name)
            logical_cycle_index = self._parse_cycle_index(cycle_name)

            charge_cycle = self._segment_to_cycle(
                battery_id=battery_id,
                cycle_index=logical_cycle_index,
                cycle_name=cycle_name,
                cycle_obj=cycle_obj,
                segment_name=self.charge_segment_name,
                segment_index=0,
                cycle_type="charge",
            )
            if charge_cycle is not None:
                cycles.append(charge_cycle)

            discharge_cycle = self._segment_to_cycle(
                battery_id=battery_id,
                cycle_index=logical_cycle_index,
                cycle_name=cycle_name,
                cycle_obj=cycle_obj,
                segment_name=self.discharge_segment_name,
                segment_index=1,
                cycle_type="discharge",
            )
            if discharge_cycle is not None:
                cycles.append(discharge_cycle)

        if not cycles:
            raise ValueError(f"{battery_id} 存在，但未解析出任何有效 charge/discharge 片段。")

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

    def calculate_initial_capacity(self, battery_data: Dict, num_cycles: int = 3) -> float:
        capacities = self.extract_discharge_capacities(battery_data)
        if len(capacities) < num_cycles:
            raise ValueError(
                f"{battery_data['battery_id']} 只有 {len(capacities)} 个有效 discharge cycle，"
                f"不足以计算前 {num_cycles} 个周期的初始容量。"
            )
        return float(np.mean([item["capacity"] for item in capacities[:num_cycles]]))

    @staticmethod
    def calculate_soh(capacity: float, initial_capacity: float) -> float:
        if initial_capacity <= 0:
            return 0.0
        return float(capacity / initial_capacity)

    def build_charge_discharge_pairs(self, battery_data: Dict, initial_capacity: float) -> List[Dict]:
        """Oxford 每个 logical cycle 自带一对 charge/discharge，直接按同 cycle_index 配对。"""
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

    def _load_mat(self) -> dict:
        if self._mat_cache is None:
            mat_path = self.raw_data_dir / self.mat_filename
            if not mat_path.exists():
                raise FileNotFoundError(
                    f"未找到 Oxford 原始文件: {mat_path}. "
                    f"请确认文件已放入 {self.raw_data_dir}。"
                )
            self._mat_cache = loadmat(mat_path, squeeze_me=True, struct_as_record=False)
        return self._mat_cache

    @staticmethod
    def _parse_cycle_index(cycle_name: str) -> int:
        match = re.fullmatch(r"cyc(\d+)", cycle_name.lower())
        if not match:
            raise ValueError(f"无法解析 Oxford cycle 名称: {cycle_name}")
        raw_index = int(match.group(1))
        return raw_index // 100

    def _segment_to_cycle(
        self,
        battery_id: str,
        cycle_index: int,
        cycle_name: str,
        cycle_obj,
        segment_name: str,
        segment_index: int,
        cycle_type: str,
    ) -> Optional[Dict]:
        if not hasattr(cycle_obj, segment_name):
            return None

        segment_obj = getattr(cycle_obj, segment_name)
        required = ["t", "v", "q", "T"]
        if not all(hasattr(segment_obj, field) for field in required):
            return None

        time_days = np.asarray(getattr(segment_obj, "t"), dtype=np.float64).reshape(-1)
        voltage = np.asarray(getattr(segment_obj, "v"), dtype=np.float64).reshape(-1)
        charge_coulomb = np.asarray(getattr(segment_obj, "q"), dtype=np.float64).reshape(-1)
        temperature = np.asarray(getattr(segment_obj, "T"), dtype=np.float64).reshape(-1)

        if len(time_days) < self.min_segment_points:
            return None
        if not (len(time_days) == len(voltage) == len(charge_coulomb) == len(temperature)):
            return None
        if not np.all(np.diff(time_days) > 0):
            return None

        time_seconds = (time_days - time_days[0]) * 86400.0
        current = np.gradient(charge_coulomb, time_seconds)

        cycle = {
            "battery_id": battery_id,
            "cycle_index": int(cycle_index),
            "raw_cycle_name": cycle_name,
            "segment_index": int(segment_index),
            "type": cycle_type,
            "voltage": voltage,
            "current": current,
            "time": time_seconds,
            "temperature": temperature,
        }

        if cycle_type == "discharge":
            discharge_capacity = abs(charge_coulomb[-1] - charge_coulomb[0]) / 3600.0
            if discharge_capacity <= 0:
                return None
            cycle["discharge_capacity"] = float(discharge_capacity)

        return cycle
