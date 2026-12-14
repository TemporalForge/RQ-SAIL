#!/usr/bin/env python3
"""Train the full-model fine-tuning baseline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).parent.parent))

from src.continual.incremental_trainer import NaiveIncrementalTrainer  # noqa: E402
from src.data.dataset import BatteryDataModule  # noqa: E402
from src.models.modern_tcn import ModernTCN  # noqa: E402
from src.utils.utils import get_device, load_config, resolve_config_templates, set_seed  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    default_config = Path(__file__).parent.parent / "configs" / "train" / "incremental_naive.yaml"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=str,
        default=str(default_config),
        help="Path to the naive incremental training YAML config.",
    )
    return parser.parse_args()


def main() -> int:
    """Run naive incremental training."""

    args = parse_args()
    print("=" * 60)
    print("朴素增量训练 (无防御)")
    print("=" * 60)
    print(f"Config: {args.config}")

    config = load_config(args.config)

    protocol_v3 = config.get("protocol_v3", {})
    print("\n[协议域分离]")
    print(f"  Incremental Domain: {protocol_v3.get('incremental_domain', 'B0007')}")
    print(f"  Final Test Domain:  {protocol_v3.get('final_test_domain', 'B0018')}")
    print(f"  Data Source:        {protocol_v3.get('data_source', '04_build_task2_poison.py')}")

    seed = int(config.get("experiment", {}).get("seed", 42))
    config = resolve_config_templates(config, {"seed": seed, "experiment_seed": seed})
    set_seed(seed)
    device = get_device(prefer_gpu=True)

    data_module = BatteryDataModule(config)
    poisoned_path = config.get("data", {}).get("poisoned_metadata_path", "")
    if poisoned_path and Path(poisoned_path).exists():
        print(f"Using poisoned metadata: {poisoned_path}")
        data_module.load_poisoned_data(poisoned_path)
        using_poisoned = True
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
        using_poisoned = False

    train_loader, val_loader, _ = data_module.get_dataloaders()

    if using_poisoned:
        print("Naive incremental training on poisoned Task2 data.")
    else:
        print("Naive incremental training on clean Task2 data.")

    model_config_path = config["model"].get(
        "config_path",
        str(Path(__file__).parent.parent / "configs" / "model" / "modern_tcn.yaml"),
    )
    model_config = load_config(model_config_path)
    model = ModernTCN(model_config).to(device)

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

    trainer = NaiveIncrementalTrainer(model, config)
    save_dir = Path(config.get("checkpoint", {}).get("save_dir", "results/ckpts/incremental_naive"))
    best_ckpt_path = save_dir / "best_model.pth"
    trainer.train_full(
        train_loader=train_loader,
        val_loader=val_loader,
        physics_teacher=None,
        save_path=str(best_ckpt_path),
    )

    print("\n" + "=" * 60)
    print("Naive incremental training finished")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
