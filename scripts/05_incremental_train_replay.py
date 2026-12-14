#!/usr/bin/env python3
"""Train the experience-replay baseline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.append(str(Path(__file__).parent.parent))

from src.continual.incremental_trainer import ReplayIncrementalTrainer  # noqa: E402
from src.data.dataset import BatteryDataModule, BatteryDataset  # noqa: E402
from src.models.modern_tcn import ModernTCN  # noqa: E402
from src.utils.utils import get_device, load_config, set_seed  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    default_config = Path(__file__).parent.parent / "configs" / "train" / "incremental_replay.yaml"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=str,
        default=str(default_config),
        help="Path to the replay incremental training YAML config.",
    )
    return parser.parse_args()


def build_replay_loader(config: dict, seed: int):
    """Build one replay dataloader from Task1 train data."""

    task1_module = BatteryDataModule(config)
    task1_module.load_processed_data(task="task1")
    replay_cfg = config.get("replay", {})
    buffer_size = int(replay_cfg.get("buffer_size", 64))

    replay_df = task1_module.train_data.copy()
    if buffer_size > 0 and len(replay_df) > buffer_size:
        replay_df = (
            replay_df.sample(n=buffer_size, random_state=seed)
            .sort_values(["battery_id", "cycle_index"])
            .reset_index(drop=True)
        )

    replay_dataset = BatteryDataset(
        replay_df,
        task1_module.feature_columns,
        ic_features=None,
    )
    replay_loader = torch.utils.data.DataLoader(
        replay_dataset,
        batch_size=int(replay_cfg.get("batch_size", config.get("data", {}).get("batch_size", 32))),
        shuffle=True,
        num_workers=int(config.get("data", {}).get("num_workers", 0)),
        pin_memory=False,
        drop_last=False,
    )
    print(f"Replay buffer built: {len(replay_dataset)} samples")
    return replay_loader


def main() -> int:
    """Run replay incremental training."""

    args = parse_args()
    print("=" * 60)
    print("Replay 增量训练")
    print("=" * 60)
    print(f"Config: {args.config}")

    config = load_config(args.config)
    seed = int(config.get("experiment", {}).get("seed", 42))
    set_seed(seed)
    device = get_device(prefer_gpu=True)

    data_module = BatteryDataModule(config)
    poisoned_path = config.get("data", {}).get("poisoned_metadata_path", "")
    if poisoned_path and Path(poisoned_path).exists():
        print(f"Using poisoned metadata: {poisoned_path}")
        data_module.load_poisoned_data(poisoned_path)
    else:
        processed_dir = Path(
            config.get("data", {}).get("processed_data_dir")
            or config.get("data", {}).get("processed_dir", "data/processed")
        )
        task2_clean_path = processed_dir / "metadata_task2_clean.pkl"
        if not task2_clean_path.exists():
            raise FileNotFoundError(
                f"Missing {task2_clean_path}. Run scripts/02_preprocess_nasa.py first."
            )
        print(f"Using clean Task2 metadata: {task2_clean_path}")
        data_module.load_processed_data(task="task2_clean")

    train_loader, val_loader, _ = data_module.get_dataloaders()
    replay_loader = build_replay_loader(config, seed)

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

    trainer = ReplayIncrementalTrainer(model, config)
    save_dir = Path(config.get("checkpoint", {}).get("save_dir", "results/ckpts/incremental_replay"))
    best_ckpt_path = save_dir / "best_model.pth"
    trainer.train_full_with_replay(
        train_loader=train_loader,
        replay_loader=replay_loader,
        val_loader=val_loader,
        save_path=str(best_ckpt_path),
    )

    print("\n" + "=" * 60)
    print("Replay 增量训练完成")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
