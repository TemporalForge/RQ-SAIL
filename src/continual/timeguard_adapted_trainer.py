"""Training loop for the scalar-regression adaptation of TimeGuard."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.continual.validation_mse import MSECheckpointSelection, evaluate_validation_mse
from src.defenses.timeguard_adapted import (
    TimeGuardAdaptedConfig,
    TimeGuardAdaptedSelector,
)


class TimeGuardAdaptedIncrementalTrainer:
    """Train an SOH model using TimeGuard-style progressive reliable pools."""

    def __init__(self, model: nn.Module, config: dict):
        self.model = model
        self.config = config
        self.device = next(model.parameters()).device
        tg = config.get("timeguard_adapted", {})
        self.stage1_epochs = int(tg.get("stage1_epochs", 5))
        self.selector = TimeGuardAdaptedSelector(TimeGuardAdaptedConfig(
            alpha=float(tg.get("alpha", 0.20)),
            beta=float(tg.get("beta", 0.50)),
            pi=float(tg.get("pi", 1.25)),
            k_nn=int(tg.get("k_nn", 20)),
            backcaster_epochs=int(tg.get("backcaster_epochs", 10)),
            backcaster_hidden=int(tg.get("backcaster_hidden", 64)),
            backcaster_lr=float(tg.get("backcaster_lr", 1.0e-3)),
            batch_size=int(config.get("data", {}).get("batch_size", 32)),
            stage2_epochs=int(tg.get("stage2_epochs", 45)),
        ))
        self.batch_size = int(config.get("data", {}).get("batch_size", 32))
        self._configure_update_scope(str(tg.get("parameter_update", "head_only")))
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        if not trainable:
            raise ValueError("TimeGuard-adapted found no trainable parameters.")
        optimizer = config.get("training", {}).get("optimizer", {})
        self.optimizer = torch.optim.AdamW(
            trainable,
            lr=float(optimizer.get("lr", 5.0e-4)),
            weight_decay=float(optimizer.get("weight_decay", 1.0e-4)),
        )

    def _configure_update_scope(self, mode: str) -> None:
        mode = mode.lower()
        if mode == "full":
            for parameter in self.model.parameters():
                parameter.requires_grad = True
            return
        if mode != "head_only":
            raise ValueError(f"Unsupported TimeGuard-adapted update scope: {mode}")
        for parameter in self.model.parameters():
            parameter.requires_grad = False
        for parameter in self.model.get_last_layer().parameters():
            parameter.requires_grad = True

    def _weighted_epoch(
        self,
        features: torch.Tensor,
        labels: torch.Tensor,
        weights: np.ndarray,
    ) -> float:
        index = torch.arange(len(features), dtype=torch.long)
        loader = DataLoader(
            TensorDataset(features, labels, index),
            batch_size=self.batch_size,
            shuffle=True,
        )
        weight_tensor = torch.from_numpy(weights.astype(np.float32))
        self.model.train()
        total = 0.0
        batches = 0
        for batch_features, batch_labels, batch_index in loader:
            batch_features = batch_features.to(self.device)
            batch_labels = batch_labels.to(self.device)
            batch_weights = weight_tensor[batch_index].to(self.device)
            if float(batch_weights.sum()) <= 0.0:
                continue
            self.optimizer.zero_grad()
            prediction = self.model(batch_features).squeeze(-1)
            per_sample = torch.square(prediction - batch_labels)
            loss = torch.sum(per_sample * batch_weights) / torch.clamp(
                batch_weights.sum(), min=1.0e-8
            )
            loss.backward()
            self.optimizer.step()
            total += float(loss.item())
            batches += 1
        if batches == 0:
            raise RuntimeError("TimeGuard-adapted reliable pool produced no trainable batch.")
        return total / batches

    def _model_losses(self, features: torch.Tensor, labels: torch.Tensor) -> np.ndarray:
        loader = DataLoader(TensorDataset(features, labels), batch_size=self.batch_size)
        records: list[np.ndarray] = []
        self.model.eval()
        with torch.no_grad():
            for batch_features, batch_labels in loader:
                prediction = self.model(batch_features.to(self.device)).squeeze(-1)
                records.append(
                    torch.square(prediction - batch_labels.to(self.device)).cpu().numpy()
                )
        return np.concatenate(records).astype(np.float32)

    def validate(self, loader: DataLoader) -> float:
        return evaluate_validation_mse(self.model, loader, self.device).record_mean

    def train_full(
        self,
        train_features: np.ndarray,
        train_labels: np.ndarray,
        val_loader: DataLoader,
        save_path: str,
    ) -> None:
        features_np = np.asarray(train_features, dtype=np.float32)
        labels_np = np.asarray(train_labels, dtype=np.float32).reshape(-1)
        if len(features_np) != len(labels_np):
            raise ValueError("Training features and labels are misaligned.")
        features = torch.from_numpy(features_np)
        labels = torch.from_numpy(labels_np)
        weights = self.selector.fit_initial(features_np, self.device)
        selection = MSECheckpointSelection(save_path)
        epoch = 0

        def run_and_save(current_weights: np.ndarray, phase: str) -> None:
            nonlocal epoch
            epoch += 1
            train_loss = self._weighted_epoch(features, labels, current_weights)
            scores = evaluate_validation_mse(self.model, val_loader, self.device)
            print(
                f"Epoch {epoch} [{phase}] | train={train_loss:.6f} | "
                f"val={scores.record_mean:.6f} | selected_mean={current_weights.mean():.4f}"
            )
            selection.update(
                epoch,
                scores,
                {
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "timeguard_adapted": True,
                    "sample_weights": current_weights,
                    "channel_reliable_pool": self.selector.reliable,
                },
            )

        for _ in range(self.stage1_epochs):
            run_and_save(weights, "stage1")
        for stage2_epoch in range(self.selector.config.stage2_epochs):
            losses = self._model_losses(features, labels)
            weights = self.selector.update(losses, stage2_epoch)
            run_and_save(weights, "stage2")
        print(f"TimeGuard-adapted completed: best clean validation MSE={selection.best:.6f}")
