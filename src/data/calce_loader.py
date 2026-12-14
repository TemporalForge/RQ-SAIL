"""
CALCE 数据加载器。
作用：
1. 解析 CALCE 常见的 xlsx/xls/csv/txt 循环寿命数据表。
2. 统一输出与 NASA loader 兼容的 charge/discharge cycle 结构。
3. 复用现有 IC 特征提取、Task1/Task2/Final-Test 元数据协议，避免下游脚本重写。

说明：
- 这里不假设某一种唯一文件格式，而是围绕 CALCE 官方常见导出表做鲁棒列名映射。
- 当前实现要求原始表至少能提供：cycle、voltage、current，以及 time 或 capacity 信息。
- 如果原始文件不满足这些最低条件，会明确报错，而不是静默伪造样本。
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


class CALCEBatteryLoader:
    """CALCE 电池循环数据加载器。"""

    DEFAULT_ALIASES = {
        "cycle_index": [
            "cycle_index",
            "cycle",
            "cycle_no",
            "cycle_number",
            "cycle_num",
            "cyc",
            "cyc_index",
            "pgm_cycle",
        ],
        "step_index": [
            "step_index",
            "step",
            "step_no",
            "step_number",
            "step_num",
            "step_id",
            "pgm_step",
        ],
        "status": [
            "status",
            "step_type",
            "step_name",
            "mode",
            "state",
            "operation",
        ],
        "time_seconds": [
            "test_time_s",
            "test_time_sec",
            "test_time_seconds",
            "test_time",
            "time_s",
            "time_sec",
            "time_seconds",
            "time",
            "time",
        ],
        "step_time_seconds": [
            "step_time_s",
            "step_time_sec",
            "step_time_seconds",
            "step_time",
        ],
        "voltage": [
            "voltage_v",
            "voltage",
            "volt",
            "cell_voltage",
            "mv",
        ],
        "current": [
            "current_a",
            "current",
            "ampere",
            "amps",
            "ma",
        ],
        "temperature": [
            "temperature_c",
            "temperature",
            "temp_c",
            "temp",
        ],
        "charge_capacity_ah": [
            "charge_capacity_ah",
            "charge_capacity",
            "chg_capacity",
            "chg_cap",
            "charge_ah",
        ],
        "discharge_capacity_ah": [
            "discharge_capacity_ah",
            "discharge_capacity",
            "dchg_capacity",
            "dchg_cap",
            "discharge_ah",
        ],
    }

    def __init__(self, config: dict):
        self.config = config
        data_cfg = config.get("data", {})
        parsing_cfg = config.get("parsing", {})
        preprocessing_cfg = config.get("preprocessing", {})
        full_cycle_cfg = preprocessing_cfg.get("full_cycle_filter", {})

        self.raw_data_dir = Path(data_cfg["raw_data_dir"])
        self.battery_ids = list(data_cfg.get("battery_ids", []))
        self.extensions = [
            ext.lower() for ext in parsing_cfg.get("extensions", [".xlsx", ".xls", ".csv", ".txt"])
        ]
        self.current_zero_eps = float(parsing_cfg.get("current_zero_eps", 1e-4))
        self.min_segment_points = int(parsing_cfg.get("min_segment_points", 20))
        self.csv_encodings = list(
            parsing_cfg.get("csv_encodings", ["utf-8", "utf-8-sig", "gbk", "latin1"])
        )
        self.column_aliases = self._build_aliases(config.get("column_aliases", {}))
        self.full_cycle_filter_enabled = bool(full_cycle_cfg.get("enabled", True))
        self.full_cycle_reference_top_k = int(full_cycle_cfg.get("reference_top_k", 10))
        self.full_cycle_min_fraction = float(full_cycle_cfg.get("min_fraction_of_reference", 0.2))
        self.full_cycle_initial_fraction = float(
            full_cycle_cfg.get("initial_fraction_of_reference", 0.6)
        )
        self.full_cycle_max_fraction = float(full_cycle_cfg.get("max_fraction_of_reference", 1.5))
        self.full_cycle_min_absolute_ah = float(full_cycle_cfg.get("min_absolute_capacity_ah", 0.2))
        self.initial_reference_floor_ratio = float(
            full_cycle_cfg.get("initial_reference_floor_ratio", 0.95)
        )
        self.initial_block_max_cycle_gap = int(
            full_cycle_cfg.get("initial_block_max_cycle_gap", 1)
        )

    def load_battery(self, battery_id: str) -> Dict:
        """加载单个电池的所有可解析文件并输出 cycle 列表。"""

        battery_files = self.find_battery_files(battery_id)
        if not battery_files:
            raise FileNotFoundError(
                f"未找到 CALCE 电池 {battery_id} 的原始文件。"
                f"请检查目录 {self.raw_data_dir} 下是否存在同名子目录或包含该 ID 的文件。"
            )

        all_cycles: List[Dict] = []
        cycle_offset = 0
        for file_path in battery_files:
            table_candidates = self._read_tables_from_file(file_path)
            if not table_candidates:
                continue

            for table_name, raw_df in table_candidates:
                try:
                    normalized = self._normalize_table(raw_df, file_path, table_name)
                    cycles = self._table_to_cycles(
                        normalized,
                        battery_id=battery_id,
                        source_file=file_path.name,
                        source_table=table_name,
                    )
                    if cycles:
                        local_cycle_ids = []
                        seen_ids = set()
                        for cycle in cycles:
                            local_id = int(cycle["cycle_index"])
                            if local_id not in seen_ids:
                                seen_ids.add(local_id)
                                local_cycle_ids.append(local_id)
                        local_to_global = {
                            local_id: cycle_offset + idx + 1
                            for idx, local_id in enumerate(local_cycle_ids)
                        }
                        for cycle in cycles:
                            cycle["local_cycle_index"] = int(cycle["cycle_index"])
                            cycle["cycle_index"] = int(local_to_global[int(cycle["cycle_index"])])
                        cycle_offset += len(local_cycle_ids)
                    all_cycles.extend(cycles)
                except Exception as exc:
                    warnings.warn(
                        f"解析 CALCE 文件失败: battery={battery_id} file={file_path.name} "
                        f"table={table_name} | error={exc}"
                    )

        if not all_cycles:
            raise ValueError(
                f"电池 {battery_id} 的原始文件存在，但未解析出任何有效 charge/discharge cycle。"
            )

        # 保持时间顺序稳定，cycle_index 相同的情况下 charge 往前。
        type_rank = {"charge": 0, "discharge": 1, "rest": 2}
        all_cycles.sort(
            key=lambda item: (
                int(item.get("cycle_index", 0)),
                type_rank.get(str(item.get("type", "rest")), 99),
                int(item.get("segment_index", 0)),
            )
        )

        return {
            "battery_id": battery_id,
            "cycles": all_cycles,
            "num_cycles": len(all_cycles),
        }

    def find_battery_files(self, battery_id: str) -> List[Path]:
        """寻找单个 CALCE 电池的所有候选原始文件。"""

        candidates: List[Path] = []
        battery_dir = self.raw_data_dir / battery_id
        if battery_dir.exists():
            for ext in self.extensions:
                candidates.extend(battery_dir.rglob(f"*{ext}"))

        for ext in self.extensions:
            candidates.extend(self.raw_data_dir.rglob(f"*{battery_id}*{ext}"))

        deduped: List[Path] = []
        seen = set()
        for path in sorted(candidates):
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            deduped.append(path)

        ordered = sorted(deduped, key=self._file_sort_key)
        spreadsheet_like = [path for path in ordered if path.suffix.lower() in {".xlsx", ".xls", ".csv"}]
        text_like = [path for path in ordered if path.suffix.lower() == ".txt"]

        # When both spreadsheet exports and legacy txt exports coexist for the
        # same battery, prefer the spreadsheet family to avoid double-counting
        # the same history across tester/export formats. Pure-CADEX batteries
        # (only txt available) still fall back to the text family.
        if spreadsheet_like:
            return spreadsheet_like
        return text_like

    def extract_discharge_capacities(self, battery_data: Dict) -> List[Dict]:
        """提取所有放电 cycle 的容量。"""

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
        """用前 N 个有效放电 cycle 的容量均值定义初始容量。"""

        capacities = self.extract_discharge_capacities(battery_data)
        filter_info = self.build_full_cycle_filter(capacities)
        usable, _ = self.select_initial_capacity_records(filter_info, num_cycles)
        if len(usable) < num_cycles:
            raise ValueError(
                f"电池 {battery_data['battery_id']} 只有 {len(usable)} 个可用整循环放电容量，"
                f"不足以计算初始容量（要求至少 {num_cycles} 个）。"
            )
        return float(max(float(item["capacity"]) for item in usable[:num_cycles]))

    def calculate_soh(self, capacity: float, initial_capacity: float) -> float:
        """计算 SOH。"""

        if initial_capacity <= 0:
            return 0.0
        return float(np.clip(capacity / initial_capacity, 0.0, 1.0))

    def select_initial_capacity_records(
        self,
        filter_info: Dict[str, object],
        num_cycles: int,
    ) -> Tuple[List[Dict], str]:
        valid_records = list(filter_info.get("valid_records", []))
        if not valid_records:
            return [], "empty"

        reference_capacity = float(filter_info.get("reference_capacity", np.nan))
        high_capacity_floor = max(
            float(filter_info.get("lower_bound", 0.0)),
            self.initial_reference_floor_ratio * reference_capacity
            if np.isfinite(reference_capacity)
            else 0.0,
        )
        high_capacity_records = [
            item for item in valid_records if float(item["capacity"]) >= high_capacity_floor
        ]
        selected = self._select_earliest_contiguous_block(high_capacity_records, num_cycles)
        if selected:
            return selected, "earliest_high_capacity_block"

        initial_candidates = list(filter_info.get("initial_capacity_records", []))
        selected = self._select_earliest_contiguous_block(initial_candidates, num_cycles)
        if selected:
            return selected, "earliest_initial_candidate_block"

        selected = self._select_earliest_contiguous_block(valid_records, num_cycles)
        if selected:
            return selected, "earliest_valid_block"

        return valid_records[:num_cycles], "fallback_first_valid_records"

    def build_charge_discharge_pairs(
        self,
        battery_data: Dict,
        initial_capacity: float,
        filter_info: Optional[Dict] = None,
    ) -> List[Dict]:
        """构建与 NASA 主线一致的 charge-discharge 配对样本。"""

        cycles = battery_data["cycles"]
        pairs = []
        valid_cycle_indices = None
        lower_bound = None
        upper_bound = None
        if filter_info is not None:
            valid_cycle_indices = set(filter_info.get("valid_cycle_indices", []))
            lower_bound = filter_info.get("lower_bound")
            upper_bound = filter_info.get("upper_bound")

        for i, curr_cycle in enumerate(cycles):
            if curr_cycle.get("type") != "charge":
                continue

            matched_discharge = None
            for j in range(i + 1, len(cycles)):
                future_cycle = cycles[j]
                if future_cycle.get("type") == "charge":
                    break
                if future_cycle.get("type") == "discharge":
                    matched_discharge = future_cycle
                    break

            if matched_discharge is None:
                continue

            discharge_capacity = float(matched_discharge.get("discharge_capacity", np.nan))
            if not np.isfinite(discharge_capacity) or discharge_capacity <= 0:
                continue
            if valid_cycle_indices is not None and int(matched_discharge["cycle_index"]) not in valid_cycle_indices:
                continue
            if lower_bound is not None and discharge_capacity < float(lower_bound):
                continue
            if upper_bound is not None and discharge_capacity > float(upper_bound):
                continue

            temperature = curr_cycle.get("temperature")
            if temperature is None:
                temperature = np.full_like(curr_cycle["time"], np.nan, dtype=np.float64)

            sample = {
                "battery_id": battery_data["battery_id"],
                "charge_cycle_index": int(curr_cycle["cycle_index"]),
                "discharge_cycle_index": int(matched_discharge["cycle_index"]),
                "voltage": curr_cycle["voltage"].copy(),
                "current": curr_cycle["current"].copy(),
                "time": curr_cycle["time"].copy(),
                "temperature": temperature,
                "discharge_capacity": discharge_capacity,
                "initial_capacity": initial_capacity,
                "soh": self.calculate_soh(discharge_capacity, initial_capacity),
            }
            pairs.append(sample)

        return pairs

    def get_charge_data_for_ic(self, cycle_data: Dict) -> Optional[Dict]:
        """获取 charge cycle 的 V/I/t，用于 IC 特征提取。"""

        if cycle_data.get("type") != "charge":
            return None
        required_keys = ["voltage", "current", "time"]
        if not all(key in cycle_data for key in required_keys):
            return None
        return {key: cycle_data[key] for key in required_keys}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _build_aliases(self, user_aliases: dict) -> Dict[str, List[str]]:
        merged = {}
        for canonical, aliases in self.DEFAULT_ALIASES.items():
            merged[canonical] = list(aliases)
        for canonical, aliases in user_aliases.items():
            merged.setdefault(canonical, [])
            for alias in aliases:
                if alias not in merged[canonical]:
                    merged[canonical].append(alias)
        return merged

    def _read_tables_from_file(self, file_path: Path) -> List[Tuple[str, pd.DataFrame]]:
        ext = file_path.suffix.lower()
        if ext not in self.extensions:
            return []

        if ext in {".xlsx", ".xls"}:
            return self._read_excel_tables(file_path)
        return self._read_text_tables(file_path)

    def _read_excel_tables(self, file_path: Path) -> List[Tuple[str, pd.DataFrame]]:
        results: List[Tuple[str, pd.DataFrame]] = []
        excel = pd.ExcelFile(file_path)
        for sheet_name in excel.sheet_names:
            try:
                df = pd.read_excel(file_path, sheet_name=sheet_name)
            except Exception:
                continue
            if self._score_raw_columns(df.columns) >= 3:
                results.append((sheet_name, df))
        return results

    def _read_text_tables(self, file_path: Path) -> List[Tuple[str, pd.DataFrame]]:
        results: List[Tuple[str, pd.DataFrame]] = []
        separators = [",", "\t", ";", r"\s+"]
        for encoding in self.csv_encodings:
            for sep in separators:
                try:
                    df = pd.read_csv(file_path, sep=sep, engine="python", encoding=encoding)
                except Exception:
                    continue
                if self._score_raw_columns(df.columns) >= 3:
                    results.append(("default", df))
                    return results
        return results

    def _score_raw_columns(self, columns: Iterable[object]) -> int:
        normalized = {self._normalize_name(col) for col in columns}
        score = 0
        for aliases in self.column_aliases.values():
            alias_set = {self._normalize_name(alias) for alias in aliases}
            if normalized.intersection(alias_set):
                score += 1
        return score

    def _normalize_table(self, raw_df: pd.DataFrame, file_path: Path, table_name: str) -> pd.DataFrame:
        if raw_df is None or len(raw_df) == 0:
            raise ValueError("空表")

        rename_map: Dict[str, str] = {}
        for column in raw_df.columns:
            normalized = self._normalize_name(column)
            for canonical, aliases in self.column_aliases.items():
                if normalized in {self._normalize_name(alias) for alias in aliases}:
                    rename_map[column] = canonical
                    break

        df = raw_df.rename(columns=rename_map).copy()

        required_any = ["cycle_index", "voltage", "current"]
        missing = [column for column in required_any if column not in df.columns]
        if missing:
            raise ValueError(f"缺少关键列: {missing}")

        # 数值列标准化
        numeric_columns = [
            "cycle_index",
            "step_index",
            "time_seconds",
            "step_time_seconds",
            "voltage",
            "current",
            "temperature",
            "charge_capacity_ah",
            "discharge_capacity_ah",
        ]
        for column in numeric_columns:
            if column in df.columns:
                df[column] = self._to_numeric_series(df[column])

        self._apply_unit_normalization(df)

        if "time_seconds" not in df.columns:
            if "step_time_seconds" in df.columns:
                df["time_seconds"] = self._repair_step_time_to_global(df)
            else:
                # 缺少绝对时间时只保留顺序，不伪造物理单位；容量优先使用原表列。
                df["time_seconds"] = np.arange(len(df), dtype=np.float64)

        df["cycle_index"] = df["cycle_index"].astype("Int64")
        df = df.dropna(subset=["cycle_index", "voltage", "current", "time_seconds"]).copy()
        if len(df) == 0:
            raise ValueError("去除缺失值后为空")

        if "status" in df.columns:
            df["status"] = df["status"].astype(str)

        df["_source_file"] = file_path.name
        df["_source_table"] = str(table_name)
        return df.reset_index(drop=True)

    def _apply_unit_normalization(self, df: pd.DataFrame) -> None:
        """Normalize common CALCE raw units to project canonical units.

        CALCE Arbin exports already use ``A``/``V``/``Ah``, while CADEX text
        exports often use ``mA``/``mV``. We normalize by a conservative
        magnitude check instead of hard-coding one file family.
        """

        def maybe_scale(series_name: str, threshold: float, scale: float) -> None:
            if series_name not in df.columns:
                return
            values = df[series_name].to_numpy(dtype=np.float64)
            finite = values[np.isfinite(values)]
            if finite.size == 0:
                return
            if float(np.nanmedian(np.abs(finite))) > threshold:
                df[series_name] = df[series_name] / scale

        maybe_scale("voltage", threshold=20.0, scale=1000.0)
        maybe_scale("current", threshold=20.0, scale=1000.0)
        maybe_scale("charge_capacity_ah", threshold=5.0, scale=1000.0)
        maybe_scale("discharge_capacity_ah", threshold=5.0, scale=1000.0)

    def _repair_step_time_to_global(self, df: pd.DataFrame) -> np.ndarray:
        global_time = np.zeros(len(df), dtype=np.float64)
        if "cycle_index" not in df.columns:
            values = df["step_time_seconds"].to_numpy(dtype=np.float64)
            return np.nan_to_num(values, nan=0.0)

        for _, group in df.groupby("cycle_index", sort=False):
            indices = group.index.to_numpy()
            values = np.nan_to_num(group["step_time_seconds"].to_numpy(dtype=np.float64), nan=0.0)
            repaired = np.zeros(len(values), dtype=np.float64)
            offset = 0.0
            prev = values[0] if len(values) else 0.0
            for i, value in enumerate(values):
                if i > 0 and value < prev:
                    offset += prev
                repaired[i] = offset + value
                prev = value
            global_time[indices] = repaired
        return global_time

    def _table_to_cycles(
        self,
        df: pd.DataFrame,
        battery_id: str,
        source_file: str,
        source_table: str,
    ) -> List[Dict]:
        cycles: List[Dict] = []

        for cycle_index, cycle_df in df.groupby("cycle_index", sort=True):
            if pd.isna(cycle_index):
                continue
            cycle_df = cycle_df.sort_values("time_seconds").reset_index(drop=True)
            states = self._infer_states(cycle_df)
            state_series = pd.Series(states, index=cycle_df.index)

            # CALCE 文件经常把一个物理 cycle 拆成多个 step（如 CC/CV）。
            # 这里按 cycle_index 聚合，只保留该 cycle 的主 charge / discharge 轨迹，
            # 避免后续 pair 构造拿到大量 20 点左右的碎片段。
            for seg_counter, state in enumerate(["charge", "discharge"]):
                seg_df = cycle_df.loc[state_series == state].copy().reset_index(drop=True)
                if len(seg_df) < self.min_segment_points:
                    continue

                time = seg_df["time_seconds"].to_numpy(dtype=np.float64)
                voltage = seg_df["voltage"].to_numpy(dtype=np.float64)
                current = seg_df["current"].to_numpy(dtype=np.float64)
                if not np.all(np.diff(time) >= 0):
                    order = np.argsort(time)
                    time = time[order]
                    voltage = voltage[order]
                    current = current[order]
                    seg_df = seg_df.iloc[order].reset_index(drop=True)

                temperature = None
                if "temperature" in seg_df.columns:
                    temperature = seg_df["temperature"].to_numpy(dtype=np.float64)
                    if len(temperature) != len(time):
                        temperature = None

                cycle = {
                    "battery_id": battery_id,
                    "cycle_index": int(cycle_index),
                    "segment_index": seg_counter,
                    "type": state,
                    "voltage": voltage,
                    "current": current,
                    "time": time,
                    "temperature": temperature
                    if temperature is not None
                    else np.full_like(time, np.nan, dtype=np.float64),
                    "source_file": source_file,
                    "source_table": source_table,
                }

                if state == "discharge":
                    discharge_capacity = self._extract_discharge_capacity(seg_df, current, time)
                    if discharge_capacity is None or not np.isfinite(discharge_capacity) or discharge_capacity <= 0:
                        continue
                    cycle["discharge_capacity"] = float(discharge_capacity)

                cycles.append(cycle)

        return cycles

    def _infer_states(self, cycle_df: pd.DataFrame) -> List[str]:
        if "status" in cycle_df.columns:
            inferred = [self._infer_state_from_text(value) for value in cycle_df["status"].tolist()]
            if any(state in {"charge", "discharge"} for state in inferred):
                return inferred

        current = cycle_df["current"].to_numpy(dtype=np.float64)
        states = []
        for value in current:
            if value > self.current_zero_eps:
                states.append("charge")
            elif value < -self.current_zero_eps:
                states.append("discharge")
            else:
                states.append("rest")
        return states

    @staticmethod
    def _infer_state_from_text(text: object) -> str:
        normalized = str(text).strip().lower()
        if any(token in normalized for token in ["discharge", "dchg", "dsg"]):
            return "discharge"
        if any(token in normalized for token in ["charge", "chg", "cccv", "cc_cv"]):
            return "charge"
        if any(token in normalized for token in ["rest", "idle", "pause"]):
            return "rest"
        return "unknown"

    def _extract_discharge_capacity(
        self,
        seg_df: pd.DataFrame,
        current: np.ndarray,
        time: np.ndarray,
    ) -> Optional[float]:
        if "discharge_capacity_ah" in seg_df.columns:
            capacity = seg_df["discharge_capacity_ah"].to_numpy(dtype=np.float64)
            capacity = capacity[np.isfinite(capacity)]
            if capacity.size > 0:
                delta = float(np.nanmax(capacity) - np.nanmin(capacity))
                if delta > 0:
                    return delta
                max_value = float(np.nanmax(capacity))
                if max_value > 0:
                    return max_value

        if len(time) < 2:
            return None
        discharge_current = np.clip(-current, a_min=0.0, a_max=None)
        capacity_ah = float(np.trapz(discharge_current, time) / 3600.0)
        return capacity_ah if capacity_ah > 0 else None

    def build_full_cycle_filter(self, capacities: List[Dict]) -> Dict[str, object]:
        """Estimate one robust full-cycle capacity window for CALCE cells.

        CALCE Arbin logs for Type1/Type2 cells often contain many tiny charge/discharge
        fragments in addition to the periodic full reference discharges used by SOH papers.
        We follow the common preprocessing principle of retaining only plausible
        full-discharge cycles and dropping milliamp-hour-scale fragments.
        """

        valid_positive = [
            item
            for item in capacities
            if np.isfinite(item.get("capacity", np.nan)) and float(item["capacity"]) > 0
        ]
        if not valid_positive:
            return {
                "reference_capacity": np.nan,
                "lower_bound": np.nan,
                "upper_bound": np.nan,
                "valid_records": [],
                "initial_capacity_records": [],
                "valid_cycle_indices": [],
            }

        values = np.array([float(item["capacity"]) for item in valid_positive], dtype=np.float64)
        top_k = min(max(self.full_cycle_reference_top_k, 1), values.size)
        rough_reference = float(np.median(np.sort(values)[-top_k:]))
        lower_bound = max(self.full_cycle_min_absolute_ah, self.full_cycle_min_fraction * rough_reference)
        upper_bound = self.full_cycle_max_fraction * rough_reference

        valid_records = [
            item
            for item in valid_positive
            if lower_bound <= float(item["capacity"]) <= upper_bound
        ]
        if valid_records:
            refined_values = np.array([float(item["capacity"]) for item in valid_records], dtype=np.float64)
            top_k_refined = min(max(self.full_cycle_reference_top_k, 1), refined_values.size)
            reference_capacity = float(np.median(np.sort(refined_values)[-top_k_refined:]))
            lower_bound = max(
                self.full_cycle_min_absolute_ah,
                self.full_cycle_min_fraction * reference_capacity,
            )
            upper_bound = self.full_cycle_max_fraction * reference_capacity
            valid_records = [
                item
                for item in valid_positive
                if lower_bound <= float(item["capacity"]) <= upper_bound
            ]
        else:
            reference_capacity = rough_reference

        initial_lower_bound = max(
            self.full_cycle_min_absolute_ah,
            self.full_cycle_initial_fraction * reference_capacity,
        )
        initial_capacity_records = [
            item for item in valid_records if float(item["capacity"]) >= initial_lower_bound
        ]

        return {
            "reference_capacity": reference_capacity,
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "valid_records": valid_records,
            "initial_capacity_records": initial_capacity_records,
            "valid_cycle_indices": [int(item["cycle_index"]) for item in valid_records],
        }

    def _select_earliest_contiguous_block(
        self,
        records: List[Dict],
        min_length: int,
    ) -> List[Dict]:
        if len(records) < min_length:
            return []

        sorted_records = sorted(records, key=lambda item: int(item["cycle_index"]))
        blocks: List[List[Dict]] = []
        current_block: List[Dict] = []
        prev_cycle_index: Optional[int] = None

        for record in sorted_records:
            cycle_index = int(record["cycle_index"])
            if (
                prev_cycle_index is None
                or cycle_index - prev_cycle_index <= self.initial_block_max_cycle_gap
            ):
                current_block.append(record)
            else:
                if current_block:
                    blocks.append(current_block)
                current_block = [record]
            prev_cycle_index = cycle_index

        if current_block:
            blocks.append(current_block)

        for block in blocks:
            if len(block) >= min_length:
                return block[:min_length]
        return []

    @staticmethod
    def _normalize_name(name: object) -> str:
        text = str(name).strip().lower()
        text = text.replace("(s)", "_s").replace("(sec)", "_sec").replace("(seconds)", "_seconds")
        text = text.replace("(v)", "_v").replace("(a)", "_a").replace("(ah)", "_ah").replace("(c)", "_c")
        text = re.sub(r"[^a-z0-9]+", "_", text)
        return re.sub(r"_+", "_", text).strip("_")

    @staticmethod
    def _to_numeric_series(series: pd.Series) -> pd.Series:
        if pd.api.types.is_numeric_dtype(series):
            return series.astype(float)
        cleaned = (
            series.astype(str)
            .str.replace(",", "", regex=False)
            .str.replace(r"[^\d\.\-\+eE]", "", regex=True)
        )
        cleaned = cleaned.replace("", np.nan)
        return pd.to_numeric(cleaned, errors="coerce")

    @staticmethod
    def _file_sort_key(path: Path):
        stem = path.stem
        match = re.search(r"_(\d{1,2})_(\d{1,2})_(\d{2})$", stem)
        if match:
            month, day, year = (int(match.group(i)) for i in range(1, 4))
            year += 2000
            return (year, month, day, path.name.lower())
        return (9999, 12, 31, path.name.lower())
