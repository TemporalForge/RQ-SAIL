#!/usr/bin/env python3
"""Train the small-loss output-layer fine-tuning baseline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).parent.parent))

from src.continual.incremental_trainer import LossTrimmedIncrementalTrainer  # noqa: E402
from src.data.dataset import BatteryDataModule  # noqa: E402
from src.models.modern_tcn import ModernTCN  # noqa: E402
from src.utils.utils import get_device, load_config, set_seed  # noqa: E402


def parse_args() -> argparse.Namespace:
    default_config = (
        Path(__file__).parent.parent
        / "configs"
        / "train"
        / "incremental_loss_trimmed_head_only.yaml"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default=str(default_config))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    seed = int(config.get("experiment", {}).get("seed", 42))
    set_seed(seed)
    device = get_device(prefer_gpu=True)

    data_module = BatteryDataModule(config)
    poisoned_path_value = config.get("data", {}).get("poisoned_metadata_path", "")
    poisoned_path = Path(poisoned_path_value) if poisoned_path_value else None
    if poisoned_path is not None and poisoned_path.exists():
        data_module.load_poisoned_data(str(poisoned_path))
    else:
        processed_dir = Path(
            config.get("data", {}).get("processed_data_dir")
            or config.get("data", {}).get("processed_dir", "data/processed")
        )
        clean_path = processed_dir / "metadata_task2_clean.pkl"
        if not clean_path.exists():
            raise FileNotFoundError(f"Missing clean Task 2 metadata: {clean_path}")
        data_module.load_processed_data(task="task2_clean")
    train_loader, val_loader, _ = data_module.get_dataloaders()

    model_config_path = config["model"]["config_path"]
    model = ModernTCN(load_config(model_config_path)).to(device)
    task1_ckpt_path = Path(config["model"]["load_task1_ckpt"])
    if not task1_ckpt_path.exists():
        raise FileNotFoundError(f"Missing frozen Task 1 checkpoint: {task1_ckpt_path}")
    checkpoint = torch.load(task1_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.get_last_layer().parameters():
        parameter.requires_grad = True

    trainable_count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    expected_count = int(config.get("loss_trimming", {}).get("expected_trainable_parameters", 65))
    if trainable_count != expected_count:
        raise RuntimeError(
            f"Output-layer scope mismatch: expected {expected_count}, found {trainable_count}."
        )
    print(f"Trainable scope verified: {trainable_count} output-layer parameters")

    trainer = LossTrimmedIncrementalTrainer(model, config)
    save_dir = Path(config["checkpoint"]["save_dir"])
    trainer.train_full(
        train_loader=train_loader,
        val_loader=val_loader,
        physics_teacher=None,
        save_path=str(save_dir / "best_model.pth"),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
