#!/usr/bin/env python3
"""Train the Bi-EWC adaptation under the common SOH protocol."""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).parent.parent))

from src.continual.incremental_trainer import EWCIncrementalTrainer  # noqa: E402
from src.continual.validation_mse import evaluate_validation_mse  # noqa: E402
from src.data.dataset import BatteryDataModule  # noqa: E402
from src.models.modern_tcn import ModernTCN  # noqa: E402
from src.utils.utils import get_device, load_config, set_seed  # noqa: E402


def parse_args() -> argparse.Namespace:
    default_config = Path(__file__).parent.parent / "configs" / "train" / "incremental_biewc.yaml"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, default=str(default_config))
    return parser.parse_args()


def load_task1_model(config: dict, device: torch.device) -> ModernTCN:
    """Load a fresh ModernTCN initialized from the Task1 checkpoint."""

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
        checkpoint = torch.load(task1_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        print(f"[WARN] Missing Task1 checkpoint, start from random init: {task1_ckpt_path}")
    return model


def build_task_loaders(config: dict):
    """Build Task2 and Task1 loaders used by EWC."""

    task2_module = BatteryDataModule(config)
    poisoned_path = config.get("data", {}).get("poisoned_metadata_path", "")
    if poisoned_path and poisoned_path.lower() not in {"__none__", "none", "null"} and Path(poisoned_path).exists():
        print(f"Using poisoned metadata: {poisoned_path}")
        task2_module.load_poisoned_data(poisoned_path)
    else:
        processed_dir = Path(
            config.get("data", {}).get("processed_data_dir")
            or config.get("data", {}).get("processed_dir", "data/processed")
        )
        task2_clean_path = processed_dir / "metadata_task2_clean.pkl"
        if not task2_clean_path.exists():
            raise FileNotFoundError(f"Missing {task2_clean_path}. Run preprocessing first.")
        print(f"Using clean Task2 metadata: {task2_clean_path}")
        task2_module.load_processed_data(task="task2_clean")
    train_loader, val_loader, _ = task2_module.get_dataloaders()

    task1_module = BatteryDataModule(config)
    task1_module.load_processed_data(task="task1")
    task1_train_loader, _, _ = task1_module.get_dataloaders()
    return train_loader, val_loader, task1_train_loader


def select_lambda(
    config: dict,
    train_loader,
    val_loader,
    reference_loader,
    device: torch.device,
) -> tuple[float, list[dict[str, float]]]:
    """Select the EWC strength with an outer validation loop."""

    biewc_cfg = config.get("biewc", {})
    lambda_grid = [float(value) for value in biewc_cfg.get("lambda_grid", [10.0, 100.0, 1000.0])]
    selection_epochs = int(biewc_cfg.get("selection_epochs", 5))
    selection_records: list[dict[str, float]] = []
    best_lambda = lambda_grid[0]
    best_val = float("inf")

    print(f"Bi-EWC-inspired lambda grid: {lambda_grid} | selection_epochs={selection_epochs}")
    for lambda_value in lambda_grid:
        trial_config = copy.deepcopy(config)
        trial_config.setdefault("ewc", {})["lambda_ewc"] = float(lambda_value)
        trial_config.setdefault("training", {})["epochs"] = int(selection_epochs)
        model = load_task1_model(trial_config, device)
        trainer = EWCIncrementalTrainer(model, trial_config)
        trainer.train_full_with_ewc(
            train_loader=train_loader,
            val_loader=val_loader,
            reference_loader=reference_loader,
            save_path=None,
        )
        # Preserve the historical terminal-epoch rule for comparing lambda trials.
        scores = evaluate_validation_mse(model, val_loader, device)
        val_loss = scores.record_mean
        record = {
            "lambda_ewc": float(lambda_value),
            "selection_val_loss": val_loss,
        }
        if scores.batch_mean is not None:
            record["legacy_batch_mse"] = scores.batch_mean
        selection_records.append(record)
        print(f"  candidate lambda={lambda_value:g} | val_loss={val_loss:.6f}")
        if val_loss < best_val:
            best_val = val_loss
            best_lambda = float(lambda_value)

    print(f"Selected Bi-EWC-inspired lambda={best_lambda:g} | val_loss={best_val:.6f}")
    return best_lambda, selection_records


def main() -> int:
    args = parse_args()
    print("=" * 60)
    print("Bi-EWC-inspired incremental training")
    print("=" * 60)
    print(f"Config: {args.config}")

    config = load_config(args.config)
    seed = int(config.get("experiment", {}).get("seed", 42))
    set_seed(seed)
    device = get_device(prefer_gpu=True)

    train_loader, val_loader, task1_train_loader = build_task_loaders(config)
    best_lambda, selection_records = select_lambda(
        config=config,
        train_loader=train_loader,
        val_loader=val_loader,
        reference_loader=task1_train_loader,
        device=device,
    )

    final_config = copy.deepcopy(config)
    final_config.setdefault("ewc", {})["lambda_ewc"] = float(best_lambda)
    model = load_task1_model(final_config, device)
    trainer = EWCIncrementalTrainer(model, final_config)
    save_dir = Path(config.get("checkpoint", {}).get("save_dir", "results/ckpts/incremental_biewc"))
    best_ckpt_path = save_dir / "best_model.pth"
    trainer.train_full_with_ewc(
        train_loader=train_loader,
        val_loader=val_loader,
        reference_loader=task1_train_loader,
        save_path=str(best_ckpt_path),
    )

    if best_ckpt_path.exists():
        checkpoint = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        checkpoint["biewc_selection"] = {
            "selected_lambda_ewc": float(best_lambda),
            "records": selection_records,
            "note": "Validation-selected EWC strength; Bi-EWC-inspired, not exact bilevel reproduction.",
        }
        if "legacy_batch_mse" in selection_records[0]:
            checkpoint["biewc_selection"]["legacy_selected_lambda_ewc"] = min(
                selection_records, key=lambda row: row["legacy_batch_mse"]
            )["lambda_ewc"]
        torch.save(checkpoint, best_ckpt_path)

    print("\n" + "=" * 60)
    print("Bi-EWC-inspired incremental training finished")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
