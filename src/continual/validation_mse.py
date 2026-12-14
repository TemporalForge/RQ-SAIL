"""Record-weighted checkpoint selection with a parallel historical comparison."""

from dataclasses import dataclass
import csv
import math
import os
from pathlib import Path

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class ValidationMSE:
    record_mean: float
    batch_mean: float | None
    batch_sizes: tuple[int, ...]
    batch_losses: tuple[float, ...]


@torch.no_grad()
def evaluate_validation_mse(model, val_loader, device, *, include_legacy=None) -> ValidationMSE:
    if include_legacy is None:
        include_legacy = os.environ.get("RQ_SAIL_VALIDATION_DIAGNOSTICS", "1") != "0"
    model.eval()
    batch_sizes = []
    batch_losses = []
    record_losses = []
    for batch in val_loader:
        features = batch["features"].to(device)
        count = len(features)
        predictions = model(features).reshape(count, -1)
        targets = batch["label"].to(device).reshape(count, -1)
        if predictions.shape != targets.shape:
            raise ValueError("Validation predictions and targets have different shapes")
        if include_legacy:
            batch_sizes.append(count)
            batch_losses.append(F.mse_loss(predictions, targets).item())
        errors = (predictions - targets).square().to(device="cpu", dtype=torch.float64)
        record_losses.extend(errors.mean(dim=1).tolist())
    if not record_losses:
        raise ValueError("Cannot select a checkpoint from an empty validation set")
    return ValidationMSE(
        record_mean=math.fsum(record_losses) / len(record_losses),
        batch_mean=sum(batch_losses) / len(batch_losses) if include_legacy else None,
        batch_sizes=tuple(batch_sizes),
        batch_losses=tuple(batch_losses),
    )


class MSECheckpointSelection:
    """Keep both strict minima without changing the training trajectory."""

    def __init__(self, save_path: str | Path | None):
        self.path = Path(save_path) if save_path is not None else None
        self.best = float("inf")
        self.best_legacy = float("inf")
        self.best_epoch = None
        self.best_legacy_epoch = None
        self.last_scores = None

    def update(self, epoch: int, scores: ValidationMSE, state: dict) -> None:
        self.last_scores = scores
        legacy = scores.batch_mean
        if not math.isfinite(scores.record_mean) or (legacy is not None and not math.isfinite(legacy)):
            raise ValueError(f"Non-finite validation MSE at epoch {epoch}")
        is_best = scores.record_mean < self.best
        is_legacy_best = legacy is not None and legacy < self.best_legacy
        if is_best:
            self.best = scores.record_mean
            self.best_epoch = epoch
        if is_legacy_best:
            self.best_legacy = scores.batch_mean
            self.best_legacy_epoch = epoch
        if self.path is None:
            return

        self.path.parent.mkdir(parents=True, exist_ok=True)
        if is_best or is_legacy_best:
            checkpoint = {
                **state,
                "epoch": epoch,
                "validation_record_mse": scores.record_mean,
            }
            if legacy is not None:
                checkpoint["validation_batch_mse"] = legacy
            if is_best:
                torch.save(
                    {**checkpoint, "val_loss": scores.record_mean, "validation_rule": "record_mean"},
                    self.path,
                )
            if is_legacy_best:
                legacy_path = self.path.with_stem(self.path.stem + "_legacy_batch_mean")
                if "metrics" in checkpoint:
                    checkpoint["metrics"] = {**checkpoint["metrics"], "val_loss": scores.batch_mean}
                torch.save(
                    {**checkpoint, "val_loss": scores.batch_mean, "validation_rule": "batch_mean"},
                    legacy_path,
                )
        if legacy is None:
            return
        history_path = self.path.with_name(self.path.stem + "_validation_mse.csv")
        row = {
            "epoch": epoch,
            "record_mse": scores.record_mean,
            "batch_mean_mse": scores.batch_mean,
            "batch_sizes": "|".join(map(str, scores.batch_sizes)),
            "batch_mses": "|".join(map(str, scores.batch_losses)),
            "record_best_epoch": self.best_epoch,
            "legacy_best_epoch": self.best_legacy_epoch,
        }
        with history_path.open("w" if epoch == 1 else "a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            if epoch == 1:
                writer.writeheader()
            writer.writerow(row)
