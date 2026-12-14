#!/usr/bin/env python3
"""Train TimeGuard-adapted for scalar SOH regression."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.continual.timeguard_adapted_trainer import (  # noqa: E402
    TimeGuardAdaptedIncrementalTrainer,
)
from src.data.dataset import BatteryDataModule  # noqa: E402
from src.models.modern_tcn import ModernTCN  # noqa: E402
from src.utils.utils import get_device, load_config, set_seed  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    seed = int(config.get("experiment", {}).get("seed", 42))
    set_seed(seed)
    device = get_device(prefer_gpu=True)

    data = BatteryDataModule(config)
    poison_path = Path(config["data"]["poisoned_metadata_path"])
    if not poison_path.exists():
        raise FileNotFoundError(poison_path)
    data.load_poisoned_data(str(poison_path))
    _, val_loader, _ = data.get_dataloaders()

    model_config = load_config(config["model"]["config_path"])
    model = ModernTCN(model_config).to(device)
    task1_path = Path(config["model"]["load_task1_ckpt"])
    checkpoint = torch.load(task1_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    frame = data.train_data.reset_index(drop=True)
    features = np.stack(frame["sequence"].to_numpy()).astype(np.float32)
    labels = frame["soh"].to_numpy(dtype=np.float32)
    trainer = TimeGuardAdaptedIncrementalTrainer(model, config)
    save_path = config["checkpoint"]["save_path"]
    trainer.train_full(features, labels, val_loader, save_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
