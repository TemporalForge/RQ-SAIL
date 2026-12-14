#!/usr/bin/env python3
"""Run one existing training entry point and record CUDA peak memory and wall time.

The target script is executed in this process so that PyTorch's CUDA peak-memory
counters cover the complete update pipeline. Interpreter and torch import time
are intentionally excluded; config loading, data loading, model construction,
calibration, optimization, validation, and checkpoint writing are included.
"""

from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
import time
import traceback
from pathlib import Path

import torch


CORE_TRAINING: dict[str, object] = {}


def install_training_profiler(project_root: Path) -> None:
    """Wrap the trainer calls used by the benchmarked entry points."""

    sys.path.insert(0, str(project_root))
    from src.continual import incremental_trainer as trainers

    targets = (
        (trainers.NaiveIncrementalTrainer, "train_full"),
        (trainers.LossTrimmedIncrementalTrainer, "train_full"),
        (trainers.DefenseIncrementalTrainer, "train_full_with_defense"),
        (trainers.ReplayIncrementalTrainer, "train_full_with_replay"),
        (trainers.DAILInspiredIncrementalTrainer, "train_full_with_dail"),
        (trainers.AGEMIncrementalTrainer, "train_full_with_agem"),
        (trainers.EWCIncrementalTrainer, "train_full_with_ewc"),
        (trainers.LwFIncrementalTrainer, "train_full_with_lwf"),
        (trainers.CFlatIncrementalTrainer, "train_full_with_cflat"),
    )
    for trainer_class, method_name in targets:
        original = getattr(trainer_class, method_name)

        def measured(*args, _profiled_method=method_name, _original=original, **kwargs):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                pre_peak_allocated = int(torch.cuda.max_memory_allocated())
                pre_peak_reserved = int(torch.cuda.max_memory_reserved())
                torch.cuda.reset_peak_memory_stats()
            else:
                pre_peak_allocated = None
                pre_peak_reserved = None
            started = time.perf_counter()
            result = _original(*args, **kwargs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            call = {
                "method": _profiled_method,
                "elapsed_seconds": time.perf_counter() - started,
                "peak_cuda_allocated_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None,
                "peak_cuda_reserved_bytes": int(torch.cuda.max_memory_reserved()) if torch.cuda.is_available() else None,
                "pre_training_peak_cuda_allocated_bytes": pre_peak_allocated,
                "pre_training_peak_cuda_reserved_bytes": pre_peak_reserved,
            }
            calls = CORE_TRAINING.setdefault("calls", [])
            calls.append(call)
            CORE_TRAINING["method"] = _profiled_method if len(calls) == 1 else "multiple_trainer_calls"
            CORE_TRAINING["call_count"] = len(calls)
            CORE_TRAINING["elapsed_seconds"] = sum(float(item["elapsed_seconds"]) for item in calls)
            for key in (
                "peak_cuda_allocated_bytes",
                "peak_cuda_reserved_bytes",
                "pre_training_peak_cuda_allocated_bytes",
                "pre_training_peak_cuda_reserved_bytes",
            ):
                values = [item[key] for item in calls if item[key] is not None]
                CORE_TRAINING[key] = max(values) if values else None
            return result

        setattr(trainer_class, method_name, measured)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entrypoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-json", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    entrypoint = Path(args.entrypoint).resolve()
    config = Path(args.config).resolve()
    output_json = Path(args.output_json).resolve()
    output_json.parent.mkdir(parents=True, exist_ok=True)

    if not entrypoint.is_file():
        raise FileNotFoundError(entrypoint)
    if not config.is_file():
        raise FileNotFoundError(config)

    install_training_profiler(entrypoint.parent.parent)

    cuda_available = torch.cuda.is_available()
    if cuda_available:
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    started = time.perf_counter()
    status = "completed"
    exit_code = 0
    error = None
    try:
        sys.argv = [str(entrypoint), "--config", str(config)]
        runpy.run_path(str(entrypoint), run_name="__main__")
    except SystemExit as exc:
        exit_code = int(exc.code or 0)
        if exit_code != 0:
            status = "failed"
            error = f"SystemExit({exit_code})"
    except BaseException:
        status = "failed"
        exit_code = 1
        error = traceback.format_exc()
    finally:
        if cuda_available:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started

    post_reset_peak_allocated = int(torch.cuda.max_memory_allocated()) if cuda_available else None
    post_reset_peak_reserved = int(torch.cuda.max_memory_reserved()) if cuda_available else None
    full_peak_allocated = post_reset_peak_allocated
    full_peak_reserved = post_reset_peak_reserved
    if CORE_TRAINING:
        full_peak_allocated = max(value for value in (CORE_TRAINING.get("pre_training_peak_cuda_allocated_bytes"), CORE_TRAINING.get("peak_cuda_allocated_bytes")) if value is not None)
        full_peak_reserved = max(value for value in (CORE_TRAINING.get("pre_training_peak_cuda_reserved_bytes"), CORE_TRAINING.get("peak_cuda_reserved_bytes")) if value is not None)

    metrics = {
        "status": status,
        "exit_code": exit_code,
        "error": error,
        "elapsed_seconds": elapsed,
        "timing_boundary": (
            "config load through checkpoint completion; excludes interpreter and torch import"
        ),
        "cuda_available": cuda_available,
        "device_name": torch.cuda.get_device_name(0) if cuda_available else "CPU",
        "torch_version": torch.__version__,
        "python_executable": sys.executable,
        "peak_cuda_allocated_bytes": full_peak_allocated,
        "peak_cuda_reserved_bytes": full_peak_reserved,
        "core_training": CORE_TRAINING or None,
        "entrypoint": str(entrypoint),
        "config": str(config),
        "deterministic_env": os.environ.get("PHSAIL_DETERMINISTIC"),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
    output_json.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("BENCHMARK_METRICS=" + json.dumps(metrics, ensure_ascii=False))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
