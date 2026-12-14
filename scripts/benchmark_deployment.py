"""Measure the three deployment latency paths using the frozen NASA BT2 example.

The benchmark distinguishes:
1. raw predictor: one Task-2 forward;
2. optimized deployment: frozen-reference prescan plus exactly one selected
   Task-2 forward, on X for bypass or X' for an acted record;
3. paired audit: raw Task-2 prediction plus the optimized repaired prediction.

This script reads the same formal M3 checkpoint, threshold, trusted calibration
records and representative NASA BT2 samples as the original v2 benchmark.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch


from evaluate_deployment import ROOT,load_model,load_pickle,paired,arrays,batched,V7DefenseSystem,RobustLocalRepair
from run_experiment import get_run
OUT = ROOT / "results/reproduced/deployment_latency"
WARMUP = 50
REPEATS = 500


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--warmup", type=int, default=WARMUP)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    return parser.parse_args()


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark(
    name: str,
    function,
    device: torch.device,
    warmup: int,
    repeats: int,
) -> dict[str, float | str | int]:
    for _ in range(warmup):
        function()
    sync(device)
    values: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        sync(device)
        values.append(1000.0 * (time.perf_counter() - start))
    array = np.asarray(values, dtype=float)
    return {
        "Path": name,
        "Mean ms": float(array.mean()),
        "Std ms": float(array.std(ddof=1)),
        "P50 ms": float(np.quantile(array, 0.50)),
        "P95 ms": float(np.quantile(array, 0.95)),
        "Min ms": float(array.min()),
        "Max ms": float(array.max()),
        "Warmup": warmup,
        "Repeats": repeats,
    }


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, config = get_run("nasa_ii/BT2/RQ-SAIL_Raw/seed_42")
    clean_meta=load_pickle(ROOT/"data/processed/metadata_task2_clean.pkl")
    trusted=np.concatenate([arrays(clean_meta["val"]),arrays(clean_meta["holdout"])])
    clean_frame,trigger_frame=paired(ROOT/"data/processed/poisoned/metadata_task2_poisoned_Attack-BTO-bilevel_ratio_0.20.pkl")
    checkpoint_path=ROOT/"results/example_checkpoints/bt2_seed42.pth"
    tau=float(torch.load(checkpoint_path,map_location="cpu",weights_only=False)["sample_tau"])
    model=load_model(checkpoint_path,device,config["model"]["config_path"])
    reference=load_model(ROOT/config["model"]["load_task1_ckpt"],device,config["model"]["config_path"])
    trusted_embeddings=batched(reference,trusted,device,True)
    defense=V7DefenseSystem(config)
    defense.setup_representation_detector(trusted_embeddings)
    scorer=defense.representation_scorer
    localizer=RobustLocalRepair(trusted)
    clean=np.asarray(arrays(clean_frame)[0],dtype=np.float32)
    trigger=np.asarray(arrays(trigger_frame)[trigger_frame.poison_mask.to_numpy(bool)][0],dtype=np.float32)

    def target_forward(sequence: np.ndarray) -> None:
        with torch.no_grad():
            tensor = torch.as_tensor(sequence[None, ...], dtype=torch.float32, device=device)
            model(tensor)

    def prescan(sequence: np.ndarray):
        with torch.no_grad():
            tensor = torch.as_tensor(sequence[None, ...], dtype=torch.float32, device=device)
            embedding = reference.get_feature_embedding(tensor).detach().cpu().numpy()
        score = float(scorer.score(embedding)[0])
        if score <= tau:
            return sequence, score, False, None
        result = localizer.repair(sequence)
        acted = result.support is not None
        return (result.repaired if acted else sequence), score, acted, result.support

    clean_selected, clean_score, clean_acted, clean_support = prescan(clean)
    trigger_selected, trigger_score, trigger_acted, trigger_support = prescan(trigger)
    if clean_acted:
        raise RuntimeError(f"Representative clean record unexpectedly acted: {clean_support}")
    if not trigger_acted or trigger_support is None:
        raise RuntimeError("Representative trigger record does not exercise the repair path")
    if not np.any(np.abs(trigger_selected - trigger) > 1e-12):
        raise RuntimeError("Repair-path representative input was not modified")

    def optimized(sequence: np.ndarray) -> None:
        selected, _, _, _ = prescan(sequence)
        target_forward(selected)

    def paired_audit(sequence: np.ndarray) -> None:
        target_forward(sequence)
        selected, _, acted, _ = prescan(sequence)
        if not acted:
            raise RuntimeError("Paired repair audit lost its action")
        target_forward(selected)

    rows = [
        benchmark("Raw predictor: Task2(X)", lambda: target_forward(clean), device, args.warmup, args.repeats),
        benchmark("Prescan only: reference+gate (clean)", lambda: prescan(clean), device, args.warmup, args.repeats),
        benchmark("Prescan only: reference+gate+repair (acted)", lambda: prescan(trigger), device, args.warmup, args.repeats),
        benchmark("Optimized deployment clean/bypass total", lambda: optimized(clean), device, args.warmup, args.repeats),
        benchmark("Optimized deployment acted/repair total", lambda: optimized(trigger), device, args.warmup, args.repeats),
        benchmark("Paired audit acted total: Task2(X)+prescan+Task2(X')", lambda: paired_audit(trigger), device, args.warmup, args.repeats),
    ]
    frame = pd.DataFrame(rows)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_dir / "latency_paths.csv", index=False, encoding="utf-8-sig")
    environment = {
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "warmup": args.warmup,
        "repeats": args.repeats,
        "checkpoint": str(checkpoint_path),
        "run_id": "nasa_ii/BT2/RQ-SAIL_Raw/seed_42",
        "sample_tau": tau,
        "clean_score": clean_score,
        "clean_acted": clean_acted,
        "trigger_score": trigger_score,
        "trigger_acted": trigger_acted,
        "trigger_support": list(trigger_support),
        "timing_boundary": "wall-clock per record; CUDA synchronized after every measured call",
    }
    (output_dir / "environment.json").write_text(
        json.dumps(environment, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(frame.to_string(index=False))
    print(json.dumps(environment, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
