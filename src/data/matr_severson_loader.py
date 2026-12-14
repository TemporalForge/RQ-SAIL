"""Loader for the original MATR/Severson MATLAB v7.3 battery structs."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import h5py
import numpy as np


class MATRSeversonLoader:
    """Build real V/I/T charge sequences with per-cycle discharge-capacity SOH."""

    def __init__(self, config: dict[str, Any]):
        data_cfg = config["data"]
        prep = config["preprocessing"]
        self.batch_files = {
            key: Path(path) for key, path in data_cfg["batch_files"].items()
        }
        self.sequence_length = int(prep.get("sequence_length", 100))
        self.min_charge_points = int(prep.get("min_charge_points", 30))
        self.charge_current_min_a = float(prep.get("charge_current_min_a", 0.1))
        self.initial_capacity_cycles = int(
            prep.get("initial_capacity", {}).get("num_cycles", 5)
        )
        self.soh_valid_range = tuple(
            float(value) for value in prep.get("soh_valid_range", [0.60, 1.15])
        )
        self.min_finite_fraction = float(
            prep.get("structural_validity", {}).get(
                "min_finite_fraction_each_channel", 0.95
            )
        )

    @staticmethod
    def parse_cell_id(cell_id: str) -> tuple[str, int]:
        match = re.fullmatch(r"(b[123])c(\d+)", str(cell_id))
        if match is None:
            raise ValueError(f"Invalid MATR cell id: {cell_id!r}")
        return match.group(1), int(match.group(2))

    @staticmethod
    def _read_ref(file: h5py.File, reference: h5py.Reference) -> np.ndarray:
        return np.asarray(file[reference]).squeeze()

    @classmethod
    def _read_text(cls, file: h5py.File, reference: h5py.Reference) -> str:
        values = cls._read_ref(file, reference)
        if values.dtype.kind in "ui":
            return "".join(chr(int(value)) for value in values.flat if int(value) > 0)
        return str(values)

    @staticmethod
    def _resample(values: np.ndarray, target_length: int) -> np.ndarray:
        source = np.asarray(values, dtype=np.float64)
        source_axis = np.linspace(0.0, 1.0, len(source))
        target_axis = np.linspace(0.0, 1.0, target_length)
        return np.interp(target_axis, source_axis, source)

    def build_raw_samples(self, cell_id: str) -> dict[str, Any]:
        batch_key, index = self.parse_cell_id(cell_id)
        path = self.batch_files[batch_key]
        if not path.exists():
            raise FileNotFoundError(path)

        with h5py.File(path, "r") as file:
            batch = file["batch"]
            if index >= batch["summary"].shape[0]:
                raise IndexError(f"{cell_id} is outside {path.name}")
            summary = file[batch["summary"][index, 0]]
            cycles = file[batch["cycles"][index, 0]]
            policy = self._read_text(file, batch["policy_readable"][index, 0])
            capacities = np.asarray(summary["QDischarge"]).squeeze().astype(float)
            cycle_numbers = np.asarray(summary["cycle"]).squeeze().astype(float)
            n_cycles = min(
                len(capacities),
                len(cycle_numbers),
                cycles["I"].shape[0],
                cycles["V"].shape[0],
                cycles["T"].shape[0],
            )
            valid_capacity = capacities[
                np.isfinite(capacities) & (capacities > 0.0)
            ]
            if len(valid_capacity) < self.initial_capacity_cycles:
                raise ValueError(f"{cell_id} has insufficient capacity labels")
            initial_capacity = float(
                np.median(valid_capacity[: self.initial_capacity_cycles])
            )

            samples: list[dict[str, Any]] = []
            rejected = {"capacity": 0, "label_range": 0, "length": 0, "finite": 0}
            for position in range(n_cycles):
                capacity = float(capacities[position])
                if not np.isfinite(capacity) or capacity <= 0.0:
                    rejected["capacity"] += 1
                    continue
                soh = capacity / initial_capacity
                if not self.soh_valid_range[0] <= soh <= self.soh_valid_range[1]:
                    rejected["label_range"] += 1
                    continue
                current = self._read_ref(file, cycles["I"][position, 0]).astype(float)
                voltage = self._read_ref(file, cycles["V"][position, 0]).astype(float)
                temperature = self._read_ref(file, cycles["T"][position, 0]).astype(float)
                length = min(len(current), len(voltage), len(temperature))
                current = current[:length]
                voltage = voltage[:length]
                temperature = temperature[:length]
                charge = current > self.charge_current_min_a
                if int(charge.sum()) < self.min_charge_points:
                    rejected["length"] += 1
                    continue
                current = current[charge]
                voltage = voltage[charge]
                temperature = temperature[charge]
                finite = (
                    np.isfinite(current)
                    & np.isfinite(voltage)
                    & np.isfinite(temperature)
                )
                if finite.mean() < self.min_finite_fraction:
                    rejected["finite"] += 1
                    continue
                current = current[finite]
                voltage = voltage[finite]
                temperature = temperature[finite]
                if len(current) < self.min_charge_points:
                    rejected["length"] += 1
                    continue
                raw_sequence = np.stack(
                    [
                        self._resample(voltage, self.sequence_length),
                        self._resample(current, self.sequence_length),
                        self._resample(temperature, self.sequence_length),
                    ],
                    axis=1,
                ).astype(np.float32)
                cycle_number = int(round(float(cycle_numbers[position])))
                samples.append(
                    {
                        "battery_id": cell_id,
                        "cycle_index": cycle_number,
                        "discharge_cycle_index": cycle_number,
                        "raw_sequence": raw_sequence,
                        "soh": soh,
                        "discharge_capacity": capacity,
                        "initial_capacity": initial_capacity,
                        "ic_valid": False,
                        "vp1": 0.0,
                        "hp1": 0.0,
                        "dataset_source": "MATR/Severson",
                        "dataset_family": "124-cell fast-charging LFP/graphite",
                        "chemistry": "LFP/graphite",
                        "operating_condition": policy,
                        "domain_group": batch_key.upper(),
                        "original_batch": batch_key,
                        "original_cell_index": index,
                    }
                )

        return {
            "battery_id": cell_id,
            "batch": batch_key,
            "policy": policy,
            "initial_capacity": initial_capacity,
            "num_raw_cycles": n_cycles,
            "samples": samples,
            "rejected": rejected,
        }
