#!/usr/bin/env python3
"""Train the DAIL-MMD adaptation under the common SOH protocol."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).parent.parent))

from src.continual.incremental_trainer import DAILInspiredIncrementalTrainer  # noqa: E402
from src.data.dataset import BatteryDataModule, BatteryDataset  # noqa: E402
from src.models.modern_tcn import ModernTCN  # noqa: E402
from src.utils.utils import get_device, load_config, set_seed  # noqa: E402


def parse_args() -> argparse.Namespace:
    default_config = Path(__file__).parent.parent / "configs" / "train" / "incremental_dail_mmd.yaml"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default=str(default_config))
    return parser.parse_args()


def reservoir_indices(n_items: int, reservoir_size: int, seed: int) -> list[int]:
    """Return one-pass reservoir-sampled row indices from a source stream."""

    if reservoir_size <= 0 or n_items <= reservoir_size:
        return list(range(n_items))
    rng = random.Random(seed)
    reservoir = list(range(reservoir_size))
    for stream_index in range(reservoir_size, n_items):
        replace_at = rng.randint(0, stream_index)
        if replace_at < reservoir_size:
            reservoir[replace_at] = stream_index
    return sorted(reservoir)


def build_source_loader(config: dict, seed: int) -> tuple[torch.utils.data.DataLoader, dict]:
    """Build a Task1 source-domain loader for retention and alignment."""

    task1_module = BatteryDataModule(config)
    task1_module.load_processed_data(task="task1")
    dail_cfg = config.get("dail", {})
    source_df = task1_module.train_data.copy()
    source_buffer_size = int(
        dail_cfg.get("source_memory_budget", dail_cfg.get("source_buffer_size", 0))
    )
    if source_buffer_size > 0 and len(source_df) > source_buffer_size:
        selected_indices = reservoir_indices(len(source_df), source_buffer_size, seed)
        source_df = source_df.iloc[selected_indices].copy()
        sampling = "one_pass_reservoir"
    else:
        sampling = "full_task1_train"

    sort_cols = [col for col in ("battery_id", "cycle_index") if col in source_df.columns]
    if sort_cols:
        source_df = source_df.sort_values(sort_cols)
    source_df = source_df.reset_index(drop=True)

    source_dataset = BatteryDataset(
        source_df,
        task1_module.feature_columns,
        ic_features=None,
    )
    source_loader = torch.utils.data.DataLoader(
        source_dataset,
        batch_size=int(dail_cfg.get("source_batch_size", config.get("data", {}).get("batch_size", 32))),
        shuffle=True,
        num_workers=int(config.get("data", {}).get("num_workers", 0)),
        pin_memory=False,
        drop_last=False,
    )
    manifest = {
        "sampling": sampling,
        "seed": int(seed),
        "source_task1_train_samples": int(len(task1_module.train_data)),
        "source_memory_budget_requested": int(source_buffer_size),
        "source_memory_budget_actual": int(len(source_dataset)),
        "alignment_loss": str(dail_cfg.get("alignment_loss", "coral")).lower(),
    }
    print(
        "DAIL-inspired source domain built: "
        f"{manifest['source_memory_budget_actual']}/{manifest['source_task1_train_samples']} "
        f"samples | {manifest['sampling']} | align={manifest['alignment_loss']}"
    )
    return source_loader, manifest


def main() -> int:
    args = parse_args()
    print("=" * 60)
    print("DAIL-inspired incremental training")
    print("=" * 60)
    print(f"Config: {args.config}")

    config = load_config(args.config)
    seed = int(config.get("experiment", {}).get("seed", 42))
    set_seed(seed)
    device = get_device(prefer_gpu=True)

    data_module = BatteryDataModule(config)
    poisoned_path = config.get("data", {}).get("poisoned_metadata_path", "")
    if poisoned_path and poisoned_path.lower() not in {"__none__", "none", "null"} and Path(poisoned_path).exists():
        print(f"Using poisoned metadata: {poisoned_path}")
        data_module.load_poisoned_data(poisoned_path)
    else:
        processed_dir = Path(
            config.get("data", {}).get("processed_data_dir")
            or config.get("data", {}).get("processed_dir", "data/processed")
        )
        task2_clean_path = processed_dir / "metadata_task2_clean.pkl"
        if not task2_clean_path.exists():
            raise FileNotFoundError(f"Missing {task2_clean_path}. Run preprocessing first.")
        print(f"Using clean Task2 metadata: {task2_clean_path}")
        data_module.load_processed_data(task="task2_clean")

    train_loader, val_loader, _ = data_module.get_dataloaders()
    source_loader, source_manifest = build_source_loader(config, seed)

    model_config_path = config["model"].get(
        "config_path",
        str(Path(__file__).parent.parent / "configs" / "model" / "modern_tcn.yaml"),
    )
    model = ModernTCN(load_config(model_config_path)).to(device)

    task1_ckpt_path = config["model"].get(
        "load_task1_ckpt",
        "results/ckpts/task1_baseline/best_model.pth",
    )
    if Path(task1_ckpt_path).exists():
        print(f"Loading Task1 checkpoint: {task1_ckpt_path}")
        checkpoint = torch.load(task1_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        print(f"[WARN] Missing Task1 checkpoint, start from random init: {task1_ckpt_path}")

    trainer = DAILInspiredIncrementalTrainer(model, config)
    save_dir = Path(config.get("checkpoint", {}).get("save_dir", "results/ckpts/incremental_dail"))
    best_ckpt_path = save_dir / "best_model.pth"
    trainer.train_full_with_dail(
        train_loader=train_loader,
        source_loader=source_loader,
        val_loader=val_loader,
        save_path=str(best_ckpt_path),
    )
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "dail_source_memory_manifest.json").write_text(
        json.dumps(source_manifest, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("DAIL-inspired incremental training finished")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
