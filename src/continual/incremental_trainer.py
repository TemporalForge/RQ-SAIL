"""增量训练器实现。

作用：
1. 提供 naive / replay / EWC 等经典持续学习 baseline。
2. 提供 defense_v7 的异常感知训练逻辑。
3. 统一处理单调性损失、参数冻结范围和最后层梯度替换。
"""

from __future__ import annotations

import copy
import csv
from pathlib import Path
from typing import Dict, Iterator, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.continual.orthogonal_editing import (
    ORTCLEditBank,
    apply_ortcl_projection_edit,
    collect_decoder_edit_bank,
    compute_ortcl_official_finedit_projection_edit,
    compute_ortcl_projection_edit,
)
from src.continual.validation_mse import MSECheckpointSelection, evaluate_validation_mse
from src.defenses.thermal_features import extract_thermal_summary_features
from src.optim.cflat import CFlatOptimizer


def _to_python_list(values: Sequence | torch.Tensor) -> list:
    """Convert tensors or sequences to a Python list."""

    if isinstance(values, torch.Tensor):
        return values.detach().cpu().tolist()
    return list(values)


def compute_adjacent_monotonicity_loss(
    predictions: torch.Tensor,
    battery_ids: Sequence | torch.Tensor,
    cycle_indices: Sequence | torch.Tensor,
    margin: float,
) -> Optional[torch.Tensor]:
    """Compute monotonicity loss only on true adjacent cycles.

    The loss is defined as:
    ``relu(pred_next - pred_now + margin)``
    and is only applied when two samples belong to the same battery and their
    cycle indices differ by exactly ``1``.
    """

    battery_list = _to_python_list(battery_ids)
    cycle_list = [int(value) for value in _to_python_list(cycle_indices)]

    if len(battery_list) < 2 or len(cycle_list) != len(battery_list):
        return None

    losses: list[torch.Tensor] = []
    unique_batteries = sorted(set(str(bid) for bid in battery_list))

    for battery_id in unique_batteries:
        items = [
            (cycle_list[idx], idx)
            for idx, bid in enumerate(battery_list)
            if str(bid) == battery_id
        ]
        if len(items) < 2:
            continue

        items.sort(key=lambda pair: pair[0])
        for (cycle_now, idx_now), (cycle_next, idx_next) in zip(items[:-1], items[1:]):
            if cycle_next != cycle_now + 1:
                continue
            diff = predictions[idx_next] - predictions[idx_now] + margin
            losses.append(torch.relu(diff))

    if not losses:
        return None

    return torch.stack(losses).mean()


class NaiveIncrementalTrainer:
    """Plain fine-tuning baseline on the incremental domain."""

    def __init__(self, model: nn.Module, config: dict):
        """Initialize the trainer."""

        self.model = model
        self.config = config
        self.device = next(model.parameters()).device

        train_config = config.get("training", {})
        optimizer_config = train_config.get("optimizer", {})

        self.epochs = int(train_config.get("epochs", 50))
        self.lambda_phys = float(train_config.get("loss", {}).get("lambda_phys", 0.1))
        self.lambda_mono = float(train_config.get("loss", {}).get("lambda_mono", 0.1))
        self.mono_margin = float(train_config.get("loss", {}).get("mono_margin", 0.005))

        optimizer_name = str(optimizer_config.get("name", "adamw")).lower()
        optimizer_cls = torch.optim.AdamW if optimizer_name == "adamw" else torch.optim.Adam
        trainable_parameters = [param for param in model.parameters() if param.requires_grad]
        if not trainable_parameters:
            raise ValueError("Naive trainer found no trainable parameters.")
        self.optimizer = optimizer_cls(
            trainable_parameters,
            lr=float(optimizer_config.get("lr", 5e-4)),
            weight_decay=float(optimizer_config.get("weight_decay", 1e-4)),
        )
        self.criterion = nn.MSELoss()

    def train_epoch(self, train_loader: DataLoader, physics_teacher=None) -> float:
        """Train one epoch."""

        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            features = batch["features"].to(self.device)
            labels = batch["label"].to(self.device).squeeze(-1)

            self.optimizer.zero_grad()
            outputs = self.model(features).squeeze(-1)

            loss_total = self.criterion(outputs, labels)

            if physics_teacher is not None and "ic_features" in batch:
                ic_features = batch["ic_features"].to(self.device)
                with torch.no_grad():
                    phys_outputs = physics_teacher(ic_features).squeeze(-1)

                loss_phys = self.criterion(outputs, phys_outputs)
                loss_total = loss_total + self.lambda_phys * loss_phys

                if "cycle_index" in batch:
                    loss_mono = compute_adjacent_monotonicity_loss(
                        predictions=outputs,
                        battery_ids=batch["battery_id"],
                        cycle_indices=batch["cycle_index"],
                        margin=self.mono_margin,
                    )
                    if loss_mono is not None:
                        loss_total = loss_total + self.lambda_mono * loss_mono

            loss_total.backward()
            self.optimizer.step()

            total_loss += float(loss_total.item())
            n_batches += 1

        return total_loss / max(n_batches, 1)

    def validate(self, val_loader: DataLoader) -> float:
        return evaluate_validation_mse(self.model, val_loader, self.device).record_mean

    def train_full(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        physics_teacher: Optional[nn.Module] = None,
        save_path: Optional[str] = None,
    ) -> None:
        """Run full naive incremental training."""

        selection = MSECheckpointSelection(save_path)
        print("开始朴素增量训练...")

        for epoch in range(1, self.epochs + 1):
            train_loss = self.train_epoch(train_loader, physics_teacher)
            scores = evaluate_validation_mse(self.model, val_loader, self.device)
            val_loss = scores.record_mean
            print(
                f"Epoch {epoch}/{self.epochs} | "
                f"Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}"
            )

            selection.update(
                epoch, scores,
                {
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                },
            )

        print(f"朴素增量训练完成! 最佳验证损失: {selection.best:.6f}")


class LossTrimmedIncrementalTrainer(NaiveIncrementalTrainer):
    """Single-model small-loss control for output-layer fine-tuning.

    Each mini-batch is ranked by per-record supervised MSE and only the
    lowest-loss ``floor((1 - trim_fraction) * batch_size)`` records contribute
    gradients.  The rule intentionally does not inspect poison identities.
    Validation remains the ordinary, untrimmed MSE used by the matched
    output-layer fine-tuning baseline.
    """

    def __init__(self, model: nn.Module, config: dict):
        super().__init__(model, config)
        trim_cfg = config.get("loss_trimming", {})
        self.trim_fraction = float(trim_cfg.get("trim_fraction", 0.20))
        if not 0.0 <= self.trim_fraction < 1.0:
            raise ValueError("loss_trimming.trim_fraction must be in [0, 1).")
        self.selection_rule = "lowest_per_record_supervised_mse"
        self.last_epoch_selection: dict[str, float | int] = {}

    def select_small_loss_indices(self, per_record_loss: torch.Tensor) -> torch.Tensor:
        """Return stable indices of the remembered low-loss records."""

        if per_record_loss.ndim != 1:
            raise ValueError("per_record_loss must be a one-dimensional tensor.")
        batch_size = int(per_record_loss.numel())
        if batch_size < 1:
            raise ValueError("Cannot trim an empty mini-batch.")
        num_remember = max(1, int((1.0 - self.trim_fraction) * batch_size))
        return torch.argsort(per_record_loss.detach(), stable=True)[:num_remember]

    def train_epoch(self, train_loader: DataLoader, physics_teacher=None) -> float:
        """Train one epoch using hard small-loss trimming."""

        if physics_teacher is not None:
            raise ValueError("Loss-trimmed control does not use a physics teacher.")

        self.model.train()
        total_loss = 0.0
        n_batches = 0
        total_seen = 0
        total_remembered = 0

        for batch in train_loader:
            features = batch["features"].to(self.device)
            labels = batch["label"].to(self.device).squeeze(-1)

            self.optimizer.zero_grad()
            outputs = self.model(features).squeeze(-1)
            per_record_loss = torch.square(outputs - labels)
            remembered = self.select_small_loss_indices(per_record_loss)
            loss_total = per_record_loss[remembered].mean()
            loss_total.backward()
            self.optimizer.step()

            total_loss += float(loss_total.item())
            n_batches += 1
            total_seen += int(per_record_loss.numel())
            total_remembered += int(remembered.numel())

        self.last_epoch_selection = {
            "records_seen": total_seen,
            "records_remembered": total_remembered,
            "empirical_remember_rate": (
                float(total_remembered) / float(total_seen) if total_seen else 0.0
            ),
        }
        return total_loss / max(n_batches, 1)

    def train_full(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        physics_teacher: Optional[nn.Module] = None,
        save_path: Optional[str] = None,
    ) -> None:
        """Run matched output-layer fine-tuning with small-loss trimming."""

        if physics_teacher is not None:
            raise ValueError("Loss-trimmed control does not use a physics teacher.")

        selection = MSECheckpointSelection(save_path)
        print(
            "Starting loss-trimmed output-layer fine-tuning "
            f"(trim_fraction={self.trim_fraction:.3f})..."
        )
        for epoch in range(1, self.epochs + 1):
            train_loss = self.train_epoch(train_loader)
            scores = evaluate_validation_mse(self.model, val_loader, self.device)
            val_loss = scores.record_mean
            remember_rate = self.last_epoch_selection.get("empirical_remember_rate", 0.0)
            print(
                f"Epoch {epoch}/{self.epochs} | Train Loss: {train_loss:.6f} | "
                f"Val Loss: {val_loss:.6f} | Remembered: {remember_rate:.4f}"
            )

            selection.update(
                epoch, scores,
                {
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "loss_trimming": {
                        "trim_fraction": self.trim_fraction,
                        "selection_rule": self.selection_rule,
                        **self.last_epoch_selection,
                    },
                },
            )

        print(f"Loss-trimmed output-layer training complete. Best val loss: {selection.best:.6f}")


def _cycle_loader(loader: DataLoader) -> Iterator[dict]:
    """Cycle indefinitely over a dataloader."""

    while True:
        for batch in loader:
            yield batch


class ReplayIncrementalTrainer(NaiveIncrementalTrainer):
    """Replay baseline that mixes Task1 memory with Task2 batches."""

    def __init__(self, model: nn.Module, config: dict):
        super().__init__(model, config)
        replay_cfg = config.get("replay", {})
        self.replay_weight = float(replay_cfg.get("replay_weight", 1.0))
        self.replay_batches_per_step = int(replay_cfg.get("replay_batches_per_step", 1))

    def train_epoch(
        self,
        train_loader: DataLoader,
        replay_loader: DataLoader,
        physics_teacher=None,
    ) -> float:
        """Train one epoch by replaying old Task1 samples in each step."""

        self.model.train()
        total_loss = 0.0
        n_batches = 0
        replay_iter = _cycle_loader(replay_loader)

        for batch in train_loader:
            features = batch["features"].to(self.device)
            labels = batch["label"].to(self.device).squeeze(-1)

            self.optimizer.zero_grad()
            outputs = self.model(features).squeeze(-1)
            loss_new = self.criterion(outputs, labels)
            loss_total = loss_new

            replay_losses: list[torch.Tensor] = []
            for _ in range(max(self.replay_batches_per_step, 1)):
                replay_batch = next(replay_iter)
                replay_features = replay_batch["features"].to(self.device)
                replay_labels = replay_batch["label"].to(self.device).squeeze(-1)
                replay_outputs = self.model(replay_features).squeeze(-1)
                replay_losses.append(self.criterion(replay_outputs, replay_labels))

            if replay_losses:
                loss_replay = torch.stack(replay_losses).mean()
                loss_total = loss_total + self.replay_weight * loss_replay

            loss_total.backward()
            self.optimizer.step()

            total_loss += float(loss_total.item())
            n_batches += 1

        return total_loss / max(n_batches, 1)

    def train_full_with_replay(
        self,
        train_loader: DataLoader,
        replay_loader: DataLoader,
        val_loader: DataLoader,
        save_path: Optional[str] = None,
    ) -> None:
        """Run full replay-based incremental training."""

        selection = MSECheckpointSelection(save_path)
        print("开始 Replay 增量训练...")

        for epoch in range(1, self.epochs + 1):
            train_loss = self.train_epoch(train_loader, replay_loader)
            scores = evaluate_validation_mse(self.model, val_loader, self.device)
            val_loss = scores.record_mean
            print(
                f"Epoch {epoch}/{self.epochs} | "
                f"Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}"
            )

            selection.update(
                epoch, scores,
                {
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                },
            )

        print(f"Replay 增量训练完成! 最佳验证损失: {selection.best:.6f}")


class DAILInspiredIncrementalTrainer(NaiveIncrementalTrainer):
    """Domain-adaptation-inspired incremental baseline for SOH regression.

    This is not a literal reproduction of Che et al.'s full DAIL protocol.
    It adapts the idea to this project's full-label security protocol by
    combining target-domain supervised learning, source-domain supervised
    retention, and source/target representation alignment.
    """

    def __init__(self, model: nn.Module, config: dict):
        super().__init__(model, config)
        dail_cfg = config.get("dail", {})
        self.domain_weight = float(dail_cfg.get("domain_weight", 0.1))
        self.source_supervised_weight = float(dail_cfg.get("source_supervised_weight", 0.5))
        self.source_batches_per_step = int(dail_cfg.get("source_batches_per_step", 1))
        self.alignment_loss = str(dail_cfg.get("alignment_loss", "coral")).lower()
        self.mmd_sigma = float(dail_cfg.get("mmd_sigma", 1.0))

    @staticmethod
    def _coral_loss(source_features: torch.Tensor, target_features: torch.Tensor) -> torch.Tensor:
        """Compute CORAL covariance alignment loss between two feature batches."""

        if source_features.shape[0] < 2 or target_features.shape[0] < 2:
            return torch.zeros((), device=source_features.device)
        source_centered = source_features - source_features.mean(dim=0, keepdim=True)
        target_centered = target_features - target_features.mean(dim=0, keepdim=True)
        source_cov = source_centered.T @ source_centered / float(source_features.shape[0] - 1)
        target_cov = target_centered.T @ target_centered / float(target_features.shape[0] - 1)
        feature_dim = max(int(source_features.shape[1]), 1)
        return torch.mean((source_cov - target_cov) ** 2) / (4.0 * feature_dim * feature_dim)

    def _mmd_loss(self, source_features: torch.Tensor, target_features: torch.Tensor) -> torch.Tensor:
        """Compute an RBF-kernel MMD loss."""

        if source_features.numel() == 0 or target_features.numel() == 0:
            return torch.zeros((), device=source_features.device)
        sigma = max(self.mmd_sigma, 1.0e-6)
        gamma = 1.0 / (2.0 * sigma * sigma)
        xx = torch.exp(-gamma * torch.cdist(source_features, source_features) ** 2).mean()
        yy = torch.exp(-gamma * torch.cdist(target_features, target_features) ** 2).mean()
        xy = torch.exp(-gamma * torch.cdist(source_features, target_features) ** 2).mean()
        return xx + yy - 2.0 * xy

    def _alignment(self, source_features: torch.Tensor, target_features: torch.Tensor) -> torch.Tensor:
        """Return the configured feature-alignment loss."""

        if self.alignment_loss == "mmd":
            return self._mmd_loss(source_features, target_features)
        if self.alignment_loss == "coral":
            return self._coral_loss(source_features, target_features)
        if self.alignment_loss in {"none", "off", "0"}:
            return torch.zeros((), device=source_features.device)
        raise ValueError(f"Unsupported DAIL-inspired alignment loss: {self.alignment_loss}")

    def train_epoch(
        self,
        train_loader: DataLoader,
        source_loader: DataLoader,
        physics_teacher=None,
    ) -> float:
        """Train one epoch with target supervision plus source/target alignment."""

        del physics_teacher
        self.model.train()
        total_loss = 0.0
        n_batches = 0
        source_iter = _cycle_loader(source_loader)

        for batch in train_loader:
            target_features = batch["features"].to(self.device)
            target_labels = batch["label"].to(self.device).squeeze(-1)

            self.optimizer.zero_grad()
            target_outputs = self.model(target_features).squeeze(-1)
            target_embedding = self.model.get_feature_embedding(target_features)
            loss_target = self.criterion(target_outputs, target_labels)

            source_losses: list[torch.Tensor] = []
            alignment_losses: list[torch.Tensor] = []
            for _ in range(max(self.source_batches_per_step, 1)):
                source_batch = next(source_iter)
                source_features = source_batch["features"].to(self.device)
                source_labels = source_batch["label"].to(self.device).squeeze(-1)
                source_outputs = self.model(source_features).squeeze(-1)
                source_embedding = self.model.get_feature_embedding(source_features)
                source_losses.append(self.criterion(source_outputs, source_labels))
                alignment_losses.append(self._alignment(source_embedding, target_embedding))

            loss_source = (
                torch.stack(source_losses).mean()
                if source_losses
                else torch.zeros((), device=self.device)
            )
            loss_alignment = (
                torch.stack(alignment_losses).mean()
                if alignment_losses
                else torch.zeros((), device=self.device)
            )
            loss_total = (
                loss_target
                + self.source_supervised_weight * loss_source
                + self.domain_weight * loss_alignment
            )
            loss_total.backward()
            self.optimizer.step()

            total_loss += float(loss_total.item())
            n_batches += 1

        return total_loss / max(n_batches, 1)

    def train_full_with_dail(
        self,
        train_loader: DataLoader,
        source_loader: DataLoader,
        val_loader: DataLoader,
        save_path: Optional[str] = None,
    ) -> None:
        """Run full DAIL-inspired incremental training."""

        selection = MSECheckpointSelection(save_path)
        print("Starting DAIL-inspired incremental training...")
        for epoch in range(1, self.epochs + 1):
            train_loss = self.train_epoch(train_loader, source_loader)
            scores = evaluate_validation_mse(self.model, val_loader, self.device)
            val_loss = scores.record_mean
            print(
                f"Epoch {epoch}/{self.epochs} | "
                f"Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} | "
                f"Align: {self.alignment_loss}"
            )

            selection.update(
                epoch, scores,
                {
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "dail_config": {
                        "domain_weight": self.domain_weight,
                        "source_supervised_weight": self.source_supervised_weight,
                        "alignment_loss": self.alignment_loss,
                },
                },
            )

        print(f"DAIL-inspired incremental training finished. Best val loss: {selection.best:.6f}")


class AGEMIncrementalTrainer(NaiveIncrementalTrainer):
    """A-GEM baseline with replay-memory gradient projection."""

    def __init__(self, model: nn.Module, config: dict):
        super().__init__(model, config)
        agem_cfg = config.get("agem", {})
        self.memory_batches_per_step = int(agem_cfg.get("memory_batches_per_step", 1))

    def _trainable_named_params(self) -> list[tuple[str, nn.Parameter]]:
        """Return all trainable parameters in a stable order."""

        return [(name, param) for name, param in self.model.named_parameters() if param.requires_grad]

    @staticmethod
    def _flatten_gradients(named_params: list[tuple[str, nn.Parameter]]) -> torch.Tensor:
        """Flatten trainable gradients into a single vector."""

        chunks: list[torch.Tensor] = []
        for _, param in named_params:
            if param.grad is None:
                chunks.append(torch.zeros(param.numel(), device=param.device, dtype=param.dtype))
            else:
                chunks.append(param.grad.detach().reshape(-1))
        return torch.cat(chunks) if chunks else torch.zeros(0)

    @staticmethod
    def _assign_flattened_gradients(
        named_params: list[tuple[str, nn.Parameter]],
        flat_grad: torch.Tensor,
    ) -> None:
        """Write a flattened gradient vector back to parameter grads."""

        offset = 0
        for _, param in named_params:
            numel = param.numel()
            grad_chunk = flat_grad[offset : offset + numel].view_as(param)
            if param.grad is None:
                param.grad = grad_chunk.clone()
            else:
                param.grad.detach().copy_(grad_chunk)
            offset += numel

    def train_epoch(
        self,
        train_loader: DataLoader,
        memory_loader: DataLoader,
        physics_teacher=None,
    ) -> float:
        """Train one epoch with A-GEM projection against memory gradients."""

        self.model.train()
        total_loss = 0.0
        n_batches = 0
        memory_iter = _cycle_loader(memory_loader)
        named_params = self._trainable_named_params()

        for batch in train_loader:
            features = batch["features"].to(self.device)
            labels = batch["label"].to(self.device).squeeze(-1)

            self.optimizer.zero_grad()
            outputs = self.model(features).squeeze(-1)
            loss_current = self.criterion(outputs, labels)
            loss_current.backward()
            grad_current = self._flatten_gradients(named_params)

            self.model.zero_grad(set_to_none=True)
            memory_losses: list[torch.Tensor] = []
            for _ in range(max(self.memory_batches_per_step, 1)):
                memory_batch = next(memory_iter)
                memory_features = memory_batch["features"].to(self.device)
                memory_labels = memory_batch["label"].to(self.device).squeeze(-1)
                memory_outputs = self.model(memory_features).squeeze(-1)
                memory_losses.append(self.criterion(memory_outputs, memory_labels))

            loss_memory = torch.stack(memory_losses).mean()
            loss_memory.backward()
            grad_memory = self._flatten_gradients(named_params)

            projected_grad = grad_current
            if grad_current.numel() > 0 and grad_memory.numel() > 0:
                dot_product = torch.dot(grad_current, grad_memory)
                if float(dot_product.item()) < 0.0:
                    denominator = torch.dot(grad_memory, grad_memory) + 1e-12
                    projected_grad = grad_current - (dot_product / denominator) * grad_memory

            self.model.zero_grad(set_to_none=True)
            self._assign_flattened_gradients(named_params, projected_grad)
            self.optimizer.step()

            total_loss += float(loss_current.item())
            n_batches += 1

        return total_loss / max(n_batches, 1)

    def train_full_with_agem(
        self,
        train_loader: DataLoader,
        memory_loader: DataLoader,
        val_loader: DataLoader,
        save_path: Optional[str] = None,
    ) -> None:
        """Run full A-GEM incremental training."""

        selection = MSECheckpointSelection(save_path)
        print("Start A-GEM incremental training...")

        for epoch in range(1, self.epochs + 1):
            train_loss = self.train_epoch(train_loader, memory_loader)
            scores = evaluate_validation_mse(self.model, val_loader, self.device)
            val_loss = scores.record_mean
            print(
                f"Epoch {epoch}/{self.epochs} | "
                f"Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}"
            )

            selection.update(
                epoch, scores,
                {
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                },
            )

        print(f"A-GEM incremental training done! Best val loss: {selection.best:.6f}")


class EWCIncrementalTrainer(NaiveIncrementalTrainer):
    """Elastic Weight Consolidation baseline for incremental learning."""

    def __init__(self, model: nn.Module, config: dict):
        super().__init__(model, config)
        ewc_cfg = config.get("ewc", {})
        self.lambda_ewc = float(ewc_cfg.get("lambda_ewc", 100.0))
        self.fisher_max_batches = int(ewc_cfg.get("fisher_max_batches", 0))
        self.fisher_eps = float(ewc_cfg.get("fisher_eps", 1e-8))
        self.reference_params: dict[str, torch.Tensor] = {}
        self.fisher_diagonal: dict[str, torch.Tensor] = {}

    def estimate_fisher(self, reference_loader: DataLoader) -> None:
        """Estimate the diagonal Fisher information on Task1 clean train data."""

        self.model.eval()
        named_params = {
            name: param
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }
        fisher = {
            name: torch.zeros_like(param, device=self.device)
            for name, param in named_params.items()
        }

        n_batches = 0
        for batch_idx, batch in enumerate(reference_loader):
            if self.fisher_max_batches > 0 and batch_idx >= self.fisher_max_batches:
                break

            self.model.zero_grad(set_to_none=True)
            features = batch["features"].to(self.device)
            labels = batch["label"].to(self.device).squeeze(-1)
            outputs = self.model(features).squeeze(-1)
            loss = self.criterion(outputs, labels)
            loss.backward()

            for name, param in named_params.items():
                if param.grad is not None:
                    fisher[name] += param.grad.detach() ** 2
            n_batches += 1

        if n_batches == 0:
            raise ValueError("EWC fisher estimation received no reference batches.")

        self.reference_params = {
            name: param.detach().clone()
            for name, param in named_params.items()
        }
        self.fisher_diagonal = {
            name: fisher[name] / float(n_batches) + self.fisher_eps
            for name in fisher
        }
        print(f"EWC Fisher estimated on {n_batches} batches.")

    def compute_ewc_penalty(self) -> torch.Tensor:
        """Compute the diagonal EWC penalty."""

        if not self.reference_params or not self.fisher_diagonal:
            return torch.zeros((), device=self.device)

        penalty = torch.zeros((), device=self.device)
        for name, param in self.model.named_parameters():
            if name not in self.reference_params:
                continue
            penalty = penalty + torch.sum(
                self.fisher_diagonal[name] * (param - self.reference_params[name]) ** 2
            )
        return penalty

    def train_epoch(self, train_loader: DataLoader, physics_teacher=None) -> float:
        """Train one epoch with EWC regularization."""

        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            features = batch["features"].to(self.device)
            labels = batch["label"].to(self.device).squeeze(-1)

            self.optimizer.zero_grad()
            outputs = self.model(features).squeeze(-1)
            loss_data = self.criterion(outputs, labels)
            loss_ewc = self.compute_ewc_penalty()
            loss_total = loss_data + self.lambda_ewc * loss_ewc
            loss_total.backward()
            self.optimizer.step()

            total_loss += float(loss_total.item())
            n_batches += 1

        return total_loss / max(n_batches, 1)

    def train_full_with_ewc(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        reference_loader: DataLoader,
        save_path: Optional[str] = None,
    ) -> None:
        """Run full EWC incremental training."""

        self.estimate_fisher(reference_loader)
        selection = MSECheckpointSelection(save_path)
        print("开始 EWC 增量训练...")

        for epoch in range(1, self.epochs + 1):
            train_loss = self.train_epoch(train_loader)
            scores = evaluate_validation_mse(self.model, val_loader, self.device)
            val_loss = scores.record_mean
            print(
                f"Epoch {epoch}/{self.epochs} | "
                f"Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}"
            )

            selection.update(
                epoch, scores,
                {
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "lambda_ewc": self.lambda_ewc,
                },
            )

        print(f"EWC 增量训练完成! 最佳验证损失: {selection.best:.6f}")


class LwFIncrementalTrainer(NaiveIncrementalTrainer):
    """Learning without Forgetting baseline for incremental regression."""

    def __init__(self, model: nn.Module, teacher_model: nn.Module, config: dict):
        super().__init__(model, config)
        self.teacher_model = teacher_model
        self.teacher_model.eval()
        for param in self.teacher_model.parameters():
            param.requires_grad = False

        lwf_cfg = config.get("lwf", {})
        self.lambda_kd = float(lwf_cfg.get("lambda_kd", 1.0))

    def train_epoch(self, train_loader: DataLoader, physics_teacher=None) -> float:
        """Train one epoch with task-label supervision and teacher distillation."""

        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            features = batch["features"].to(self.device)
            labels = batch["label"].to(self.device).squeeze(-1)

            self.optimizer.zero_grad()
            outputs = self.model(features).squeeze(-1)
            with torch.no_grad():
                teacher_outputs = self.teacher_model(features).squeeze(-1)

            loss_data = self.criterion(outputs, labels)
            loss_kd = self.criterion(outputs, teacher_outputs)
            loss_total = loss_data + self.lambda_kd * loss_kd
            loss_total.backward()
            self.optimizer.step()

            total_loss += float(loss_total.item())
            n_batches += 1

        return total_loss / max(n_batches, 1)

    def train_full_with_lwf(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        save_path: Optional[str] = None,
    ) -> None:
        """Run full LwF incremental training."""

        selection = MSECheckpointSelection(save_path)
        print("开始 LwF / Distillation 增量训练...")

        for epoch in range(1, self.epochs + 1):
            train_loss = self.train_epoch(train_loader)
            scores = evaluate_validation_mse(self.model, val_loader, self.device)
            val_loss = scores.record_mean
            print(
                f"Epoch {epoch}/{self.epochs} | "
                f"Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}"
            )

            selection.update(
                epoch, scores,
                {
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "lambda_kd": self.lambda_kd,
                },
            )

        print(f"LwF 增量训练完成! 最佳验证损失: {selection.best:.6f}")


class CFlatIncrementalTrainer(NaiveIncrementalTrainer):
    """Faithful C-Flat optimizer applied to incremental SOH regression."""

    def __init__(self, model: nn.Module, config: dict):
        super().__init__(model, config)
        cflat_cfg = config.get("cflat", {})
        self.rho = float(cflat_cfg.get("rho", 0.2))
        self.lambda_flat = float(
            cflat_cfg.get("lamb", cflat_cfg.get("lambda_flat", 0.2))
        )
        self.eps = float(cflat_cfg.get("eps", 1e-12))
        self.optimizer = CFlatOptimizer(
            [parameter for parameter in self.model.parameters() if parameter.requires_grad],
            self.optimizer,
            self.model,
            rho=self.rho,
            lamb=self.lambda_flat,
            adaptive=bool(cflat_cfg.get("adaptive", False)),
            perturb_eps=self.eps,
        )

    def train_epoch(self, train_loader: DataLoader, physics_teacher=None) -> float:
        """Train one epoch with the official C-Flat update sequence."""

        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            features = batch["features"].to(self.device)
            labels = batch["label"].to(self.device).squeeze(-1)

            def closure() -> tuple[torch.Tensor, list[torch.Tensor]]:
                outputs = self.model(features).squeeze(-1)
                loss = self.criterion(outputs, labels)
                return outputs, [loss]

            _, losses = self.optimizer.step(closure)
            total_loss += float(sum(losses).detach().item())
            n_batches += 1

        return total_loss / max(n_batches, 1)

    def train_full_with_cflat(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        save_path: Optional[str] = None,
    ) -> None:
        """Run full incremental training with the C-Flat baseline."""

        selection = MSECheckpointSelection(save_path)
        print("Start C-Flat incremental training...")

        for epoch in range(1, self.epochs + 1):
            train_loss = self.train_epoch(train_loader)
            scores = evaluate_validation_mse(self.model, val_loader, self.device)
            val_loss = scores.record_mean
            print(
                f"Epoch {epoch}/{self.epochs} | "
                f"Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}"
            )

            selection.update(
                epoch, scores,
                {
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "rho": self.rho,
                    "lamb": self.lambda_flat,
                    "implementation": "official_update_sequence",
                },
            )

        print(f"C-Flat incremental training done! Best val loss: {selection.best:.6f}")


class CFlatReplayIncrementalTrainer(ReplayIncrementalTrainer):
    """Replay baseline whose joint new/replay loss is optimized by C-Flat."""

    def __init__(self, model: nn.Module, config: dict):
        super().__init__(model, config)
        cflat_cfg = config.get("cflat", {})
        self.rho = float(cflat_cfg.get("rho", 0.2))
        self.lambda_flat = float(
            cflat_cfg.get("lamb", cflat_cfg.get("lambda_flat", 0.2))
        )
        self.eps = float(cflat_cfg.get("eps", 1e-12))
        self.optimizer = CFlatOptimizer(
            [parameter for parameter in self.model.parameters() if parameter.requires_grad],
            self.optimizer,
            self.model,
            rho=self.rho,
            lamb=self.lambda_flat,
            adaptive=bool(cflat_cfg.get("adaptive", False)),
            perturb_eps=self.eps,
        )

    def train_epoch(
        self,
        train_loader: DataLoader,
        replay_loader: DataLoader,
        physics_teacher=None,
    ) -> float:
        """Optimize the identical Replay objective with four C-Flat passes."""

        del physics_teacher
        self.model.train()
        total_loss = 0.0
        n_batches = 0
        replay_iter = _cycle_loader(replay_loader)

        for batch in train_loader:
            features = batch["features"].to(self.device)
            labels = batch["label"].to(self.device).squeeze(-1)

            # Freeze the sampled replay batches across all four closure calls.
            replay_tensors: list[tuple[torch.Tensor, torch.Tensor]] = []
            for _ in range(max(self.replay_batches_per_step, 1)):
                replay_batch = next(replay_iter)
                replay_tensors.append(
                    (
                        replay_batch["features"].to(self.device),
                        replay_batch["label"].to(self.device).squeeze(-1),
                    )
                )

            def closure() -> tuple[torch.Tensor, list[torch.Tensor]]:
                outputs = self.model(features).squeeze(-1)
                loss_new = self.criterion(outputs, labels)
                replay_losses = [
                    self.criterion(self.model(old_x).squeeze(-1), old_y)
                    for old_x, old_y in replay_tensors
                ]
                if replay_losses:
                    loss_replay = torch.stack(replay_losses).mean()
                    return outputs, [loss_new, self.replay_weight * loss_replay]
                return outputs, [loss_new]

            _, losses = self.optimizer.step(closure)
            total_loss += float(sum(losses).detach().item())
            n_batches += 1

        return total_loss / max(n_batches, 1)

    def train_full_with_cflat_replay(
        self,
        train_loader: DataLoader,
        replay_loader: DataLoader,
        val_loader: DataLoader,
        save_path: Optional[str] = None,
    ) -> None:
        """Run C-Flat + Replay and retain the clean-validation checkpoint."""

        selection = MSECheckpointSelection(save_path)
        print("Start C-Flat + Replay incremental training...")
        for epoch in range(1, self.epochs + 1):
            train_loss = self.train_epoch(train_loader, replay_loader)
            scores = evaluate_validation_mse(self.model, val_loader, self.device)
            val_loss = scores.record_mean
            print(
                f"Epoch {epoch}/{self.epochs} | "
                f"Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}"
            )
            selection.update(
                epoch, scores,
                {
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "rho": self.rho,
                    "lamb": self.lambda_flat,
                    "replay_weight": self.replay_weight,
                    "replay_batches_per_step": self.replay_batches_per_step,
                    "implementation": "official_cflat_update_on_replay_objective",
                },
            )
        print(f"C-Flat + Replay done! Best val loss: {selection.best:.6f}")


class DefenseIncrementalTrainer:
    """Incremental trainer with anomaly-aware gradient defense."""

    @staticmethod
    def _compute_monotonicity_loss(
        outputs: torch.Tensor,
        batch: dict,
        margin: float,
    ) -> Optional[torch.Tensor]:
        """Compute the cycle constraint independently of the IC teacher.

        Monotonicity is a trajectory constraint on model outputs.  It must not
        disappear when an ablation disables the PhysicsTeacher; otherwise a
        ``w/o IC consistency`` run also becomes an undocumented
        ``w/o monotonicity`` run.
        """

        battery_ids = batch.get("battery_id")
        cycle_indices = batch.get("cycle_index")
        if battery_ids is None or cycle_indices is None:
            return None
        return compute_adjacent_monotonicity_loss(
            predictions=outputs,
            battery_ids=battery_ids,
            cycle_indices=cycle_indices,
            margin=margin,
        )

    @staticmethod
    def _compute_label_weights(
        clean_weights: torch.Tensor,
        suspicious_weights: torch.Tensor,
        anomaly_scores: torch.Tensor,
        tau: float,
        suspicious_data_weight: float,
        mode: str,
        hard_label_weight: float,
        eligibility_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build label-supervision weights without consulting poison labels.

        ``soft`` preserves the historical PH-SAIL weighting.  In
        ``hard_above_tau`` mode, samples whose causal training-time anomaly
        score exceeds the calibrated sample threshold receive the configured
        hard label weight (zero in the screening experiment).  Reference and
        physics consistency terms remain available for those samples.
        """

        label_weights = (
            clean_weights + suspicious_data_weight * suspicious_weights
        )
        hard_mask = torch.zeros_like(label_weights, dtype=torch.bool)
        if mode == "hard_above_tau":
            hard_mask = anomaly_scores > float(tau)
            if eligibility_mask is not None:
                hard_mask = hard_mask & eligibility_mask.bool()
            replacement = torch.full_like(label_weights, hard_label_weight)
            label_weights = torch.where(hard_mask, replacement, label_weights)
        elif mode != "soft":
            raise ValueError(f"Unsupported label gate mode: {mode}")
        return label_weights, hard_mask

    @staticmethod
    def _apply_trusted_support_contract(
        label_weights: torch.Tensor,
        hard_mask: torch.Tensor,
        trusted_support: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Keep explicitly trusted calibration-support labels fully active."""

        if trusted_support is None:
            return label_weights, hard_mask
        trusted = trusted_support.to(label_weights.device).bool()
        label_weights = torch.where(
            trusted, torch.ones_like(label_weights), label_weights
        )
        hard_mask = hard_mask & ~trusted
        return label_weights, hard_mask

    def __init__(
        self,
        model: nn.Module,
        physics_teacher: Optional[nn.Module],
        defense_system,
        config: dict,
        reference_model: Optional[nn.Module] = None,
        old_reference_loader: Optional[DataLoader] = None,
        new_reference_loader: Optional[DataLoader] = None,
    ):
        """Initialize the defended trainer."""

        self.model = model
        self.physics_teacher = physics_teacher
        self.defense_system = defense_system
        self.config = config
        self.reference_model = reference_model
        self.device = next(model.parameters()).device

        diagnostics_cfg = config.get("diagnostics", {}).get("training_layer", {})
        self.training_diagnostics_enabled = bool(diagnostics_cfg.get("enabled", False))
        self.training_adamw_counterfactual_enabled = bool(
            diagnostics_cfg.get("adamw_counterfactual", False)
        )
        if self.training_adamw_counterfactual_enabled and not self.training_diagnostics_enabled:
            raise ValueError(
                "AdamW counterfactual diagnostics require training diagnostics to be enabled."
            )
        self.training_diagnostics_attack = str(
            diagnostics_cfg.get("attack", "unknown")
        )
        self.training_diagnostics_seed = int(
            config.get("experiment", {}).get("seed", 0)
        )
        default_diagnostics_dir = (
            Path(config.get("logging", {}).get("log_dir", "results/logs"))
            / "training_layer_diagnostics"
        )
        self.training_diagnostics_dir = Path(
            diagnostics_cfg.get("output_dir", default_diagnostics_dir)
        )
        self._training_diagnostics_epoch = 0
        self._training_diagnostics_rows: list[
            dict[str, float | int | str]
        ] = []

        modulation_cfg = config.get("diagnostics", {}).get(
            "batch_modulation_control", {}
        )
        self.batch_modulation_control_enabled = bool(
            modulation_cfg.get("enabled", False)
        )
        self.batch_modulation_control_mode = str(
            modulation_cfg.get("mode", "adaptive")
        ).strip().lower()
        if self.batch_modulation_control_mode not in {
            "adaptive", "constant", "shuffled"
        }:
            raise ValueError(
                "batch_modulation_control.mode must be adaptive, constant, or shuffled."
            )
        self.batch_modulation_reference_suite = str(
            modulation_cfg.get(
                "adaptive_reference_suite",
                "nasa_rq_sail_adamw_counterfactual_v1",
            )
        )
        self.batch_modulation_reference_variant = str(
            modulation_cfg.get("adaptive_reference_variant", "m3_gradient_modulation")
        )
        self.batch_modulation_permutation_seed = int(
            modulation_cfg.get("permutation_seed", self.training_diagnostics_seed)
        )
        default_modulation_dir = (
            Path(config.get("logging", {}).get("log_dir", "results/logs"))
            / "batch_modulation_control"
        )
        self.batch_modulation_control_dir = Path(
            modulation_cfg.get("output_dir", default_modulation_dir)
        )
        self._batch_modulation_reference: dict[int, list[float]] = {}
        self._batch_modulation_schedule: dict[int, list[float]] = {}
        self._batch_modulation_q_const = float("nan")
        self._batch_modulation_rows: list[dict[str, float | int | str]] = []

        train_config = config.get("training", {})
        optimizer_config = train_config.get("optimizer", {})

        self.epochs = int(train_config.get("epochs", 50))
        self.lambda_phys = float(train_config.get("loss", {}).get("lambda_phys", 0.1))
        self.lambda_mono = float(train_config.get("loss", {}).get("lambda_mono", 0.1))
        self.mono_margin = float(train_config.get("loss", {}).get("mono_margin", 0.005))

        defense_cfg = config.get("defense_mechanism", {})
        gradient_update_cfg = defense_cfg.get("gradient_update", {})
        self.gradient_update_enabled = bool(gradient_update_cfg.get("enabled", True))
        parameter_cfg = defense_cfg.get("parameter_update", {})
        self.parameter_update_mode = str(parameter_cfg.get("mode", "head_only")).lower()
        consistency_cfg = defense_cfg.get("consistency", {})
        self.use_reference_consistency = bool(
            consistency_cfg.get("use_reference_consistency", True)
        )
        self.reference_weight = float(consistency_cfg.get("reference_weight", 1.0))
        self.physics_consistency_weight = float(
            consistency_cfg.get("physics_weight", 1.0)
        )
        self.ic_target_mode = str(
            consistency_cfg.get("ic_target_mode", "raw")
        ).strip().lower()
        if self.ic_target_mode not in {"raw", "conservative_min"}:
            raise ValueError(
                "defense_mechanism.consistency.ic_target_mode must be "
                "'raw' or 'conservative_min'."
            )
        self.suspicious_data_weight = float(
            consistency_cfg.get("suspicious_data_weight", 0.10)
        )
        self.label_gate_mode = str(
            consistency_cfg.get("label_gate_mode", "soft")
        ).strip().lower()
        if self.label_gate_mode not in {"soft", "hard_above_tau"}:
            raise ValueError(
                "defense_mechanism.consistency.label_gate_mode must be "
                "'soft' or 'hard_above_tau'."
            )
        self.hard_label_weight = float(
            consistency_cfg.get("hard_label_weight", 0.0)
        )
        if not 0.0 <= self.hard_label_weight <= 1.0:
            raise ValueError(
                "defense_mechanism.consistency.hard_label_weight must be in [0, 1]."
            )
        proxy_cfg = consistency_cfg.get("proxy_repair", {})
        self.proxy_repair_enabled = bool(proxy_cfg.get("enabled", False))
        self.proxy_consistency_weight = float(
            proxy_cfg.get("consistency_weight", 1.0)
        )
        self.proxy_reference_target = bool(
            proxy_cfg.get("reference_on_repaired", True)
        )
        self.hard_gate_requires_repair = bool(
            proxy_cfg.get("hard_gate_requires_repair", True)
        )
        self.counterfactual_overestimation_weight = float(
            consistency_cfg.get("counterfactual_overestimation_weight", 0.0)
        )
        if self.counterfactual_overestimation_weight < 0.0:
            raise ValueError(
                "counterfactual_overestimation_weight must be non-negative."
            )
        ortcl_cfg = defense_cfg.get("ortcl_assist", {})
        self.ortcl_assist_enabled = bool(ortcl_cfg.get("enabled", False))
        self.ortcl_assist_algorithm = str(
            ortcl_cfg.get("algorithm", "projected_svd")
        ).strip().lower()
        if self.ortcl_assist_algorithm not in {"projected_svd", "official_finedit"}:
            raise ValueError(
                "defense_mechanism.ortcl_assist.algorithm must be "
                "'projected_svd' or 'official_finedit'."
            )
        self.ortcl_assist_rank = ortcl_cfg.get("rank")
        self.ortcl_assist_rank = (
            None
            if self.ortcl_assist_rank in (None, "", 0)
            else int(self.ortcl_assist_rank)
        )
        self.ortcl_assist_ridge = float(ortcl_cfg.get("ridge", 1.0e-6))
        self.ortcl_assist_blend = float(ortcl_cfg.get("blend", 0.25))
        self.ortcl_assist_anomaly_aware = bool(ortcl_cfg.get("anomaly_aware", False))
        self.ortcl_assist_blend_min_factor = float(
            ortcl_cfg.get("blend_min_factor", 0.25)
        )
        self.ortcl_assist_blend_ref_anomaly_ratio = float(
            ortcl_cfg.get("blend_ref_anomaly_ratio", 0.25)
        )
        self.ortcl_assist_warmup_epochs = int(ortcl_cfg.get("warmup_epochs", 5))
        self.ortcl_assist_edit_frequency = int(
            ortcl_cfg.get("edit_frequency_epochs", 1)
        )
        acceptance_cfg = ortcl_cfg.get("acceptance_gate", {})
        self.ortcl_acceptance_enabled = bool(
            acceptance_cfg.get("enabled", False)
        )
        self.ortcl_acceptance_blend_factors = [
            float(value)
            for value in acceptance_cfg.get(
                "blend_factors", [1.0, 0.5, 0.25, 0.125]
            )
            if 0.0 < float(value) <= 1.0
        ]
        if not self.ortcl_acceptance_blend_factors:
            raise ValueError(
                "ORTCL acceptance_gate.blend_factors must contain a value in (0, 1]"
            )
        self.ortcl_acceptance_max_val_increase = float(
            acceptance_cfg.get("max_relative_val_increase", 0.0)
        )
        self.ortcl_acceptance_max_old_increase = float(
            acceptance_cfg.get("max_relative_old_reference_increase", 0.0)
        )
        self.ortcl_acceptance_abs_tolerance = float(
            acceptance_cfg.get("absolute_tolerance", 1.0e-8)
        )
        self.ortcl_assist_old_bank_max_batches = ortcl_cfg.get("old_bank_max_batches")
        self.ortcl_assist_new_bank_max_batches = ortcl_cfg.get("new_bank_max_batches")
        if self.ortcl_assist_old_bank_max_batches is not None:
            self.ortcl_assist_old_bank_max_batches = int(
                self.ortcl_assist_old_bank_max_batches
            )
        if self.ortcl_assist_new_bank_max_batches is not None:
            self.ortcl_assist_new_bank_max_batches = int(
                self.ortcl_assist_new_bank_max_batches
            )
        self.old_reference_loader = old_reference_loader
        self.new_reference_loader = new_reference_loader

        if not hasattr(model, "get_last_layer"):
            raise ValueError("Model must implement get_last_layer() for Defense V7.")
        self.last_layer = model.get_last_layer()
        self.edit_layer: Optional[nn.Linear] = None
        self.reference_edit_weight: Optional[torch.Tensor] = None
        self.old_edit_bank: Optional[ORTCLEditBank] = None
        if self.ortcl_assist_enabled:
            if reference_model is None:
                raise ValueError("ORTCL assist requires a frozen reference model.")
            if old_reference_loader is None or new_reference_loader is None:
                raise ValueError(
                    "ORTCL assist requires both old_reference_loader and new_reference_loader."
                )
            if not hasattr(model, "get_decoder_edit_layer"):
                raise ValueError("ORTCL assist requires model.get_decoder_edit_layer().")
            self.edit_layer = model.get_decoder_edit_layer()
            self.reference_edit_weight = (
                reference_model.get_decoder_edit_layer().weight.detach().clone().to(self.device)
            )
            self.old_edit_bank = collect_decoder_edit_bank(
                model=reference_model,
                data_loader=old_reference_loader,
                device=self.device,
                max_batches=self.ortcl_assist_old_bank_max_batches,
            )
        self._configure_trainable_parameters()

        trainable_parameters = [param for param in model.parameters() if param.requires_grad]
        if not trainable_parameters:
            raise ValueError("Defense trainer found no trainable parameters after freezing.")

        self.optimizer = torch.optim.AdamW(
            trainable_parameters,
            lr=float(optimizer_config.get("lr", 5e-4)),
            weight_decay=float(optimizer_config.get("weight_decay", 1e-4)),
        )
        self.criterion = nn.MSELoss()
        self.n_trainable_parameters = int(
            sum(param.numel() for param in trainable_parameters)
        )
        self.n_total_parameters = int(sum(param.numel() for param in model.parameters()))
        if self.batch_modulation_control_enabled:
            self._prepare_batch_modulation_control()


    def _prepare_batch_modulation_control(self) -> None:
        """Load the frozen formal q_B trace and construct the requested control."""

        poisoned_metadata_path = str(
            self.config.get("data", {}).get("poisoned_metadata_path", "")
        ).lower()
        if "strong" in poisoned_metadata_path:
            attack = "BT1"
            attack_key = "bt1_ratio_0.20"
        elif "bilevel" in poisoned_metadata_path:
            attack = "BT2"
            attack_key = "bt2_ratio_0.20"
        else:
            raise ValueError(
                "Cannot infer BT1/BT2 from data.poisoned_metadata_path for "
                "batch modulation control."
            )

        project_root = Path(__file__).resolve().parents[2]
        reference_path = (
            project_root
            / "results"
            / "experiments"
            / self.batch_modulation_reference_suite
            / attack_key
            / self.batch_modulation_reference_variant
            / f"seed_{self.training_diagnostics_seed}"
            / "logs"
            / self.batch_modulation_reference_variant
            / "training_layer_diagnostics"
            / "adamw_counterfactual_step_diagnostics.csv"
        )
        if not reference_path.exists():
            raise FileNotFoundError(
                f"Frozen adaptive-q reference trace not found: {reference_path}"
            )

        reference: dict[int, list[float]] = {}
        with reference_path.open("r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            required = {"attack", "seed", "epoch", "step", "q_B"}
            missing = required.difference(reader.fieldnames or [])
            if missing:
                raise ValueError(
                    f"Reference q trace is missing columns {sorted(missing)}: "
                    f"{reference_path}"
                )
            for row in reader:
                if str(row["attack"]) != attack:
                    raise ValueError(
                        f"Reference trace attack mismatch: expected {attack}, "
                        f"found {row['attack']}"
                    )
                if int(row["seed"]) != self.training_diagnostics_seed:
                    raise ValueError(
                        "Reference trace seed does not match the current run."
                    )
                epoch = int(row["epoch"])
                step = int(row["step"])
                values = reference.setdefault(epoch, [])
                if step != len(values) + 1:
                    raise ValueError(
                        f"Non-contiguous reference steps at epoch {epoch}: "
                        f"expected {len(values) + 1}, found {step}."
                    )
                values.append(float(row["q_B"]))

        expected_epochs = list(range(1, self.epochs + 1))
        if sorted(reference) != expected_epochs:
            raise ValueError(
                "Reference q trace does not cover exactly the configured epochs."
            )
        if any(len(values) == 0 for values in reference.values()):
            raise ValueError("Reference q trace contains an empty epoch.")

        all_q = np.asarray(
            [q for epoch in expected_epochs for q in reference[epoch]],
            dtype=np.float64,
        )
        self._batch_modulation_q_const = float(np.median(all_q))
        schedule: dict[int, list[float]] = {}
        if self.batch_modulation_control_mode == "adaptive":
            schedule = {epoch: list(reference[epoch]) for epoch in expected_epochs}
        elif self.batch_modulation_control_mode == "constant":
            schedule = {
                epoch: [self._batch_modulation_q_const] * len(reference[epoch])
                for epoch in expected_epochs
            }
        else:
            for epoch in expected_epochs:
                source = np.asarray(reference[epoch], dtype=np.float64)
                rng = np.random.default_rng(
                    self.batch_modulation_permutation_seed + 1009 * epoch
                )
                permuted = source[rng.permutation(source.size)]
                if not np.array_equal(np.sort(source), np.sort(permuted)):
                    raise RuntimeError(
                        f"Shuffled-q multiset mismatch in epoch {epoch}."
                    )
                schedule[epoch] = permuted.tolist()

        self._batch_modulation_reference = reference
        self._batch_modulation_schedule = schedule
        self.training_diagnostics_attack = attack
        print(
            "Batch modulation causal control prepared: "
            f"attack={attack}, mode={self.batch_modulation_control_mode}, "
            f"q_const={self._batch_modulation_q_const:.12f}, "
            f"reference={reference_path}"
        )

    def _resolve_batch_modulation(
        self,
        adaptive_q: float,
        epoch: int,
        step: int,
    ) -> tuple[float, float]:
        """Return the control q and frozen formal adaptive-q reference."""

        try:
            reference_q = float(self._batch_modulation_reference[epoch][step - 1])
            scheduled_q = float(self._batch_modulation_schedule[epoch][step - 1])
        except (KeyError, IndexError) as exc:
            raise RuntimeError(
                f"No batch modulation schedule for epoch={epoch}, step={step}."
            ) from exc
        if self.batch_modulation_control_mode == "adaptive" and not np.isclose(
            adaptive_q, reference_q, rtol=0.0, atol=1.0e-12
        ):
            raise RuntimeError(
                "Adaptive-q no longer reproduces the frozen formal q trace: "
                f"epoch={epoch}, step={step}, current={adaptive_q:.17g}, "
                f"reference={reference_q:.17g}."
            )
        return scheduled_q, reference_q

    def _record_batch_modulation_control(
        self,
        batch: dict,
        step: int,
        anomaly_score: float,
        adaptive_q: float,
        reference_q: float,
        used_q: float,
    ) -> None:
        """Record ordered batch identity and q assignment without consuming RNG."""

        cycle_index = batch.get("cycle_index")
        if cycle_index is None:
            raise KeyError(
                "Batch modulation control requires cycle_index for order auditing."
            )
        if torch.is_tensor(cycle_index):
            ordered_indices = cycle_index.detach().cpu().reshape(-1).tolist()
        else:
            ordered_indices = np.asarray(cycle_index).reshape(-1).tolist()
        signature = "|".join(str(int(value)) for value in ordered_indices)
        self._batch_modulation_rows.append(
            {
                "attack": self.training_diagnostics_attack,
                "control": self.batch_modulation_control_mode,
                "seed": self.training_diagnostics_seed,
                "epoch": self._training_diagnostics_epoch,
                "step": step,
                "batch_size": len(ordered_indices),
                "batch_cycle_signature": signature,
                "A_B": float(anomaly_score),
                "adaptive_q": float(adaptive_q),
                "reference_q": float(reference_q),
                "used_q": float(used_q),
                "q_const": (
                    self._batch_modulation_q_const
                    if self.batch_modulation_control_mode == "constant"
                    else float("nan")
                ),
            }
        )

    def _shadow_adamw_step(
        self,
        grad_weight_raw: torch.Tensor,
        grad_bias_raw: torch.Tensor,
        scale: float,
    ) -> tuple[float, float, float, torch.Tensor, torch.Tensor]:
        """Run an isolated AdamW step from the real pre-step state."""

        if not isinstance(self.optimizer, torch.optim.AdamW):
            raise TypeError("Matched counterfactual diagnostics require AdamW.")
        if len(self.optimizer.param_groups) != 1:
            raise ValueError("Matched diagnostics require one formal AdamW parameter group.")

        real_parameters = list(self.optimizer.param_groups[0]["params"])
        weight = self.last_layer.weight
        bias = self.last_layer.bias
        if bias is None:
            raise ValueError("Matched diagnostics require a final-layer bias.")
        if len(real_parameters) != 2 or {id(p) for p in real_parameters} != {
            id(weight), id(bias)
        }:
            raise ValueError(
                "Matched diagnostics require the formal head-only W/b update scope."
            )

        shadow_parameters: list[nn.Parameter] = []
        shadow_by_real_id: dict[int, nn.Parameter] = {}
        for parameter in real_parameters:
            shadow = nn.Parameter(parameter.detach().clone(), requires_grad=True)
            shadow_parameters.append(shadow)
            shadow_by_real_id[id(parameter)] = shadow

        # load_state_dict restores the complete current pre-step AdamW state,
        # including moments, step counters, and all parameter-group options.
        shadow_optimizer = torch.optim.AdamW(shadow_parameters, lr=1.0)
        shadow_optimizer.load_state_dict(copy.deepcopy(self.optimizer.state_dict()))

        shadow_weight = shadow_by_real_id[id(weight)]
        shadow_bias = shadow_by_real_id[id(bias)]
        weight_before = shadow_weight.detach().clone()
        bias_before = shadow_bias.detach().clone()
        shadow_weight.grad = (float(scale) * grad_weight_raw).reshape_as(shadow_weight)
        shadow_bias.grad = (float(scale) * grad_bias_raw).reshape_as(shadow_bias)
        shadow_optimizer.step()

        delta_weight = float(torch.norm(shadow_weight.detach() - weight_before).item())
        delta_bias = float(torch.norm(shadow_bias.detach() - bias_before).item())
        delta_theta = float(np.sqrt(delta_weight ** 2 + delta_bias ** 2))
        return (
            delta_weight,
            delta_bias,
            delta_theta,
            shadow_weight.detach().clone(),
            shadow_bias.detach().clone(),
        )

    def _configure_trainable_parameters(self) -> None:
        """Freeze or unfreeze parameters according to the configured update mode."""

        mode = self.parameter_update_mode
        if mode == "full":
            for param in self.model.parameters():
                param.requires_grad = True
            return

        for param in self.model.parameters():
            param.requires_grad = False

        if mode == "head_only":
            for param in self.last_layer.parameters():
                param.requires_grad = True
            return

        if mode == "decoder":
            decoder = getattr(self.model, "decoder", None)
            if decoder is None:
                raise ValueError("Decoder update mode requires model.decoder to exist.")
            for param in decoder.parameters():
                param.requires_grad = True
            return

        if mode == "tail_only":
            if not hasattr(self.model, "get_tail_modules"):
                raise ValueError("Tail-only update mode requires model.get_tail_modules().")
            for module in self.model.get_tail_modules():
                for param in module.parameters():
                    param.requires_grad = True
            return

        raise ValueError(
            f"Unsupported defense parameter_update mode: {self.parameter_update_mode}"
        )

    def get_trainable_parameter_summary(self) -> Dict[str, float]:
        """Return a concise summary of the active incremental update scope."""

        return {
            "mode": self.parameter_update_mode,
            "trainable_parameters": self.n_trainable_parameters,
            "total_parameters": self.n_total_parameters,
            "trainable_ratio": self.n_trainable_parameters / max(self.n_total_parameters, 1),
        }

    def _reference_consistency_mse(self, data_loader: DataLoader) -> float:
        """Measure prediction drift from the frozen Task 1 model."""

        if self.reference_model is None:
            return float("nan")
        self.model.eval()
        self.reference_model.eval()
        total_squared_error = 0.0
        total_samples = 0
        with torch.no_grad():
            for batch in data_loader:
                features = batch["features"].to(self.device)
                predictions = self.model(features).squeeze(-1)
                references = self.reference_model(features).squeeze(-1)
                total_squared_error += float(
                    torch.sum(torch.square(predictions - references)).item()
                )
                total_samples += int(predictions.numel())
        return total_squared_error / max(total_samples, 1)

    @staticmethod
    def _ortcl_candidate_is_acceptable(
        baseline_val: float,
        candidate_val: float,
        baseline_old: float,
        candidate_old: float,
        max_relative_val_increase: float,
        max_relative_old_increase: float,
        absolute_tolerance: float,
    ) -> bool:
        """Return whether a candidate satisfies both trusted-data constraints."""

        val_limit = (
            baseline_val * (1.0 + max_relative_val_increase)
            + absolute_tolerance
        )
        old_limit = (
            baseline_old * (1.0 + max_relative_old_increase)
            + absolute_tolerance
        )
        return bool(
            np.isfinite(candidate_val)
            and np.isfinite(candidate_old)
            and candidate_val <= val_limit
            and candidate_old <= old_limit
        )

    def apply_ortcl_assist(
        self,
        anomaly_ratio: Optional[float] = None,
        val_loader: Optional[DataLoader] = None,
    ) -> Dict[str, float]:
        """Apply one blended ORTCL decoder projection edit as a retention assist.

        This helper does not replace the defense_v7 safety-controlled training loop.
        It only nudges the first decoder projection toward an ORTCL edited solution
        after selected epochs.  ``algorithm='official_finedit'`` follows the public
        ORTCL ``finedit`` SVD sequence adapted to this decoder projection.
        """

        if (
            not self.ortcl_assist_enabled
            or self.edit_layer is None
            or self.reference_edit_weight is None
            or self.old_edit_bank is None
            or self.new_reference_loader is None
        ):
            return {
                "enabled": 0.0,
                "proposed": 0.0,
                "applied": 0.0,
                "accepted": 0.0,
                "attempts": 0.0,
                "blend": 0.0,
                "input_rotation_error": 0.0,
                "output_rotation_error": 0.0,
                "old_bank_samples": 0.0,
                "new_bank_samples": 0.0,
                "val_before": float("nan"),
                "val_after": float("nan"),
                "old_reference_before": float("nan"),
                "old_reference_after": float("nan"),
            }

        new_bank = collect_decoder_edit_bank(
            model=self.model,
            data_loader=self.new_reference_loader,
            device=self.device,
            max_batches=self.ortcl_assist_new_bank_max_batches,
        )
        if self.ortcl_assist_algorithm == "official_finedit":
            edit_result = compute_ortcl_official_finedit_projection_edit(
                reference_weight=self.reference_edit_weight,
                old_bank=self.old_edit_bank,
                new_bank=new_bank,
                rank=self.ortcl_assist_rank,
                ridge=self.ortcl_assist_ridge,
            )
        else:
            edit_result = compute_ortcl_projection_edit(
                reference_weight=self.reference_edit_weight,
                old_bank=self.old_edit_bank,
                new_bank=new_bank,
                rank=self.ortcl_assist_rank,
                ridge=self.ortcl_assist_ridge,
            )
        current_weight = self.edit_layer.weight.detach().clone()
        effective_blend = float(self.ortcl_assist_blend)
        if self.ortcl_assist_anomaly_aware and anomaly_ratio is not None:
            ref_ratio = max(self.ortcl_assist_blend_ref_anomaly_ratio, 1.0e-6)
            blend_scale = max(
                self.ortcl_assist_blend_min_factor,
                min(1.0, float(anomaly_ratio) / ref_ratio),
            )
            effective_blend *= blend_scale
        edited_weight = edit_result.edited_weight.to(
            device=current_weight.device,
            dtype=current_weight.dtype,
        )
        accepted = True
        attempts = 1
        selected_blend = effective_blend
        val_before = float("nan")
        val_after = float("nan")
        old_before = float("nan")
        old_after = float("nan")

        if self.ortcl_acceptance_enabled:
            if val_loader is None or self.old_reference_loader is None:
                raise ValueError(
                    "ORTCL acceptance gate requires validation and old-reference loaders"
                )
            val_before = evaluate_validation_mse(
                self.model, val_loader, self.device, include_legacy=True
            ).batch_mean
            old_before = self._reference_consistency_mse(
                self.old_reference_loader
            )
            accepted = False
            attempts = 0
            for factor in self.ortcl_acceptance_blend_factors:
                attempts += 1
                candidate_blend = effective_blend * factor
                candidate_weight = current_weight + candidate_blend * (
                    edited_weight - current_weight
                )
                apply_ortcl_projection_edit(self.edit_layer, candidate_weight)
                candidate_val = evaluate_validation_mse(
                    self.model, val_loader, self.device, include_legacy=True
                ).batch_mean
                candidate_old = self._reference_consistency_mse(
                    self.old_reference_loader
                )
                if self._ortcl_candidate_is_acceptable(
                    baseline_val=val_before,
                    candidate_val=candidate_val,
                    baseline_old=old_before,
                    candidate_old=candidate_old,
                    max_relative_val_increase=self.ortcl_acceptance_max_val_increase,
                    max_relative_old_increase=self.ortcl_acceptance_max_old_increase,
                    absolute_tolerance=self.ortcl_acceptance_abs_tolerance,
                ):
                    accepted = True
                    selected_blend = candidate_blend
                    val_after = candidate_val
                    old_after = candidate_old
                    break
            if not accepted:
                apply_ortcl_projection_edit(self.edit_layer, current_weight)
                selected_blend = 0.0
                val_after = val_before
                old_after = old_before
        else:
            blended_weight = current_weight + effective_blend * (
                edited_weight - current_weight
            )
            apply_ortcl_projection_edit(self.edit_layer, blended_weight)

        return {
            "enabled": 1.0,
            "proposed": 1.0,
            "applied": 1.0 if accepted else 0.0,
            "accepted": 1.0 if accepted else 0.0,
            "attempts": float(attempts),
            "blend": float(selected_blend),
            "algorithm_official_finedit": (
                1.0 if self.ortcl_assist_algorithm == "official_finedit" else 0.0
            ),
            "input_rotation_error": float(edit_result.input_rotation_error),
            "output_rotation_error": float(edit_result.output_rotation_error),
            "old_bank_samples": float(edit_result.bank_old_samples),
            "new_bank_samples": float(edit_result.bank_new_samples),
            "val_before": float(val_before),
            "val_after": float(val_after),
            "old_reference_before": float(old_before),
            "old_reference_after": float(old_after),
        }

    def train_epoch_with_defense(self, train_loader: DataLoader) -> Dict[str, float]:
        """Train one epoch with gradient-alignment defense."""

        self.model.train()
        total_loss = 0.0
        n_batches = 0
        stats = {
            "total_samples": 0,
            "anomalous_detected": 0,
            "hard_label_suppressed": 0,
            "proxy_repair_supported": 0,
            "conflicts_detected": 0,
            "avg_gate_weight": 0.0,
            "avg_label_weight": 0.0,
            "avg_proxy_consistency": 0.0,
            "avg_counterfactual_overestimation": 0.0,
            "avg_anomaly_score": 0.0,
            "avg_cosine_similarity": 0.0,
            "avg_ic_score": 0.0,
            "avg_representation_score": 0.0,
        }

        for step, batch in enumerate(train_loader, start=1):
            features = batch["features"].to(self.device)
            labels = batch["label"].to(self.device).squeeze(-1)
            repaired_features: Optional[torch.Tensor] = None
            repair_valid = torch.zeros(
                len(features), dtype=torch.bool, device=self.device
            )
            if self.proxy_repair_enabled and "repaired_features" in batch:
                repaired_features = batch["repaired_features"].to(self.device)
                repair_valid = batch.get(
                    "repair_valid", torch.zeros(len(features), dtype=torch.bool)
                ).to(self.device).bool()

            self.optimizer.zero_grad()
            outputs = self.model(features).squeeze(-1)
            repaired_outputs: Optional[torch.Tensor] = None
            if repaired_features is not None:
                repaired_outputs = self.model(repaired_features).squeeze(-1)
            per_sample_data = (outputs - labels) ** 2
            loss_data = per_sample_data.mean()

            loss_phys: Optional[torch.Tensor] = None
            loss_mono: Optional[torch.Tensor] = None
            reference_outputs: Optional[torch.Tensor] = None
            per_sample_reference: Optional[torch.Tensor] = None
            per_sample_repaired_reference: Optional[torch.Tensor] = None
            per_sample_physics: Optional[torch.Tensor] = None
            physics_valid_mask: Optional[torch.Tensor] = None
            batch_ic_np = None
            batch_repr_np = None

            loss_mono = self._compute_monotonicity_loss(
                outputs=outputs,
                batch=batch,
                margin=self.mono_margin,
            )

            if self.reference_model is not None:
                with torch.no_grad():
                    reference_outputs = self.reference_model(features).squeeze(-1)
                    batch_repr_np = (
                        self.reference_model.get_feature_embedding(features)
                        .detach()
                        .cpu()
                        .numpy()
                    )
                per_sample_reference = (outputs - reference_outputs) ** 2
                if repaired_features is not None and self.proxy_reference_target:
                    with torch.no_grad():
                        repaired_reference_outputs = self.reference_model(
                            repaired_features
                        ).squeeze(-1)
                    per_sample_repaired_reference = (
                        outputs - repaired_reference_outputs
                    ) ** 2

            if self.physics_teacher is not None and "ic_features" in batch:
                ic_features = batch["ic_features"].to(self.device)
                batch_ic_np = batch["ic_features"].detach().cpu().numpy()
                physics_valid_mask = batch.get(
                    "ic_valid",
                    torch.ones(len(ic_features), dtype=torch.bool),
                ).to(self.device).bool()
                batch_ic_np = batch_ic_np.astype(np.float32, copy=True)
                batch_ic_np[~physics_valid_mask.detach().cpu().numpy()] = np.nan

                if torch.any(physics_valid_mask):
                    phys_outputs = torch.zeros_like(outputs)
                    with torch.no_grad():
                        phys_outputs[physics_valid_mask] = self.physics_teacher(
                            ic_features[physics_valid_mask]
                        ).squeeze(-1)
                        if (
                            self.ic_target_mode == "conservative_min"
                            and reference_outputs is not None
                        ):
                            phys_outputs[physics_valid_mask] = torch.minimum(
                                phys_outputs[physics_valid_mask],
                                reference_outputs[physics_valid_mask],
                            )
                        phys_outputs[physics_valid_mask] = torch.clamp(
                            phys_outputs[physics_valid_mask],
                            min=0.0,
                            max=1.0,
                        )
                    per_sample_physics = torch.zeros_like(outputs)
                    per_sample_physics[physics_valid_mask] = (
                        outputs[physics_valid_mask] - phys_outputs[physics_valid_mask]
                    ) ** 2
                    loss_phys = per_sample_physics[physics_valid_mask].mean()

            loss_phys_total: Optional[torch.Tensor] = None
            if loss_phys is not None:
                loss_phys_total = loss_phys
                if loss_mono is not None:
                    loss_phys_total = loss_phys_total + self.lambda_mono * loss_mono

            if self.gradient_update_enabled:
                defense_result = self.defense_system.detect_and_defend(
                    loss_data=loss_data,
                    loss_phys_total=loss_phys_total,
                    batch_ic_features=batch_ic_np,
                    batch_repr_features=batch_repr_np,
                    batch_thermal_features=None,
                    last_layer=self.last_layer,
                )
            else:
                defense_result = self.defense_system.score_batch(
                    loss_data=loss_data,
                    loss_phys_total=loss_phys_total,
                    batch_ic_features=batch_ic_np,
                    batch_repr_features=batch_repr_np,
                    batch_thermal_features=None,
                    last_layer=self.last_layer,
                    include_gradient=False,
                )
                threshold_calibrated = self.defense_system.calibrator.tau is not None
                tau = self.defense_system.calibrator.tau if threshold_calibrated else 1.0
                defense_result.update(
                    {
                        "tau": float(tau),
                        "sample_tau": (
                            float(self.defense_system.sample_tau)
                            if self.defense_system.sample_tau is not None
                            else float(tau)
                        ),
                        "threshold_calibrated": threshold_calibrated,
                        "is_anomalous": float(defense_result["anomaly_score"]) > float(tau),
                        "gate_weight": 1.0,
                        "gradient_applied": None,
                        "g_data_norm": 0.0,
                        "g_phys_norm": 0.0,
                    }
                )
            sample_scores = self.defense_system.score_samples(
                batch_ic_features=batch_ic_np,
                batch_repr_features=batch_repr_np,
                batch_thermal_features=None,
                cosine_similarity=defense_result.get("cosine_similarity"),
                tau=defense_result.get("sample_tau"),
            )
            clean_weights = torch.tensor(
                sample_scores["clean_weights"],
                dtype=torch.float32,
                device=self.device,
            )
            suspicious_weights = torch.tensor(
                sample_scores["suspicious_weights"],
                dtype=torch.float32,
                device=self.device,
            )
            tau = float(defense_result.get("tau", 1.0))
            sample_tau = float(sample_scores.get("tau", tau))
            sample_anomaly_scores = torch.tensor(
                sample_scores["anomaly_scores"],
                dtype=torch.float32,
                device=self.device,
            )
            label_weights, hard_label_mask = self._compute_label_weights(
                clean_weights=clean_weights,
                suspicious_weights=suspicious_weights,
                anomaly_scores=sample_anomaly_scores,
                tau=sample_tau,
                suspicious_data_weight=self.suspicious_data_weight,
                mode=self.label_gate_mode,
                hard_label_weight=self.hard_label_weight,
                eligibility_mask=(
                    repair_valid
                    if self.proxy_repair_enabled and self.hard_gate_requires_repair
                    else None
                ),
            )
            label_weights, hard_label_mask = self._apply_trusted_support_contract(
                label_weights=label_weights,
                hard_mask=hard_label_mask,
                trusted_support=batch.get("trusted_support"),
            )
            weighted_data = torch.mean(label_weights * per_sample_data)
            loss_total = weighted_data
            loss_alignment = torch.zeros((), device=self.device)
            ref_loss = torch.zeros((), device=self.device)

            if self.use_reference_consistency and per_sample_reference is not None:
                if per_sample_repaired_reference is not None:
                    per_sample_reference = torch.where(
                        hard_label_mask,
                        per_sample_repaired_reference,
                        per_sample_reference,
                    )
                ref_loss = torch.mean(suspicious_weights * per_sample_reference)
                loss_alignment = loss_alignment + self.reference_weight * ref_loss

            proxy_consistency = torch.zeros((), device=self.device)
            if repaired_outputs is not None and torch.any(hard_label_mask):
                proxy_error = (outputs - repaired_outputs.detach()) ** 2
                proxy_weights = hard_label_mask.float()
                proxy_consistency = torch.sum(proxy_weights * proxy_error) / torch.clamp(
                    proxy_weights.sum(), min=1.0
                )
                loss_alignment = (
                    loss_alignment
                    + self.proxy_consistency_weight * proxy_consistency
                )

            counterfactual_overestimation = torch.zeros((), device=self.device)
            counterfactual_mask = batch.get("counterfactual_support")
            if (
                self.counterfactual_overestimation_weight > 0.0
                and counterfactual_mask is not None
            ):
                counterfactual_mask = counterfactual_mask.to(self.device).bool()
                if torch.any(counterfactual_mask):
                    positive_error = torch.relu(
                        outputs[counterfactual_mask] - labels[counterfactual_mask]
                    )
                    counterfactual_overestimation = torch.mean(positive_error ** 2)
                    loss_alignment = (
                        loss_alignment
                        + self.counterfactual_overestimation_weight
                        * counterfactual_overestimation
                    )

            if per_sample_physics is not None:
                valid_weights = suspicious_weights
                if physics_valid_mask is not None:
                    valid_weights = valid_weights * physics_valid_mask.float()
                denominator = torch.clamp(valid_weights.sum(), min=1.0)
                phys_consistency = torch.sum(
                    valid_weights * per_sample_physics
                ) / denominator
                loss_alignment = (
                    loss_alignment + self.physics_consistency_weight * self.lambda_phys * phys_consistency
                )

            if loss_mono is not None:
                loss_alignment = (
                    loss_alignment + torch.mean(clean_weights) * self.lambda_mono * loss_mono
                )

            loss_total = loss_total + loss_alignment

            if self.gradient_update_enabled:
                # Two gradient passes are intentional here:
                # 1) detect_and_defend() scores the batch on the raw clean/physics objectives.
                # 2) After the sample-wise gates are known, recompute last-layer alignment
                #    on the final weighted objective that will actually be optimized.
                g_data, g_phys, cosine_similarity = (
                    self.defense_system.grad_detector.compute_gradient_alignment(
                        loss_data=weighted_data,
                        loss_phys_total=loss_alignment if loss_alignment.requires_grad else None,
                        last_layer=self.last_layer,
                    )
                )
                anomaly_score = self.defense_system.fusion.fuse(
                    ic_score=defense_result.get("ic_score"),
                    representation_score=defense_result.get("representation_score"),
                    thermal_score=defense_result.get("thermal_score"),
                    cosine_similarity=cosine_similarity,
                )
                defended_gradient = self.defense_system.pcgrad_defense.apply_defense(
                    g_data=g_data,
                    g_phys=g_phys,
                    anomaly_score=anomaly_score,
                    tau=tau,
                )
                gate_weight = self.defense_system.pcgrad_defense.compute_gate_weight(
                    anomaly_score=anomaly_score,
                    tau=tau,
                )
            else:
                g_data = torch.zeros(0, device=self.device)
                g_phys = torch.zeros(0, device=self.device)
                cosine_similarity = None
                defended_gradient = None
                gate_weight = 1.0

            if self.batch_modulation_control_enabled:
                if not self.gradient_update_enabled:
                    raise ValueError(
                        "Batch modulation control requires gradient_update.enabled=true."
                    )
                if self.defense_system.pcgrad_defense.pcgrad_enabled:
                    raise ValueError(
                        "Batch modulation control is restricted to the formal "
                        "PCGrad-disabled configuration."
                    )
                if (
                    self.defense_system.pcgrad_defense.auxiliary_gradient_mode
                    != "score_only"
                ):
                    raise ValueError(
                        "Batch modulation control requires auxiliary_gradient_mode=score_only."
                    )
                adaptive_gate_weight = float(gate_weight)
                gate_weight, reference_q = self._resolve_batch_modulation(
                    adaptive_q=adaptive_gate_weight,
                    epoch=self._training_diagnostics_epoch,
                    step=step,
                )
                defended_gradient = float(gate_weight) * g_data
                self._record_batch_modulation_control(
                    batch=batch,
                    step=step,
                    anomaly_score=float(anomaly_score),
                    adaptive_q=adaptive_gate_weight,
                    reference_q=reference_q,
                    used_q=float(gate_weight),
                )

            loss_total.backward()

            diagnostics_row: Optional[dict[str, float | int | str]] = None
            weight_before: Optional[torch.Tensor] = None
            bias_before: Optional[torch.Tensor] = None
            grad_weight_raw_diagnostic: Optional[torch.Tensor] = None
            grad_bias_raw_diagnostic: Optional[torch.Tensor] = None
            shadow_mod_weight_after: Optional[torch.Tensor] = None
            shadow_mod_bias_after: Optional[torch.Tensor] = None
            if self.training_diagnostics_enabled:
                if "poison_mask" not in batch:
                    raise KeyError(
                        "Training-layer diagnostics require the existing poison_mask "
                        "for post-hoc batch composition logging."
                    )
                if not hasattr(self.last_layer, "weight"):
                    raise ValueError(
                        "Training-layer diagnostics require a final layer weight."
                    )
                bias = getattr(self.last_layer, "bias", None)
                if bias is None or bias.grad is None:
                    raise ValueError(
                        "Training-layer diagnostics require the scalar output bias gradient."
                    )

                poison_count = int(batch["poison_mask"].sum().item())
                diagnostic_batch_size = int(features.shape[0])
                weight_before = self.last_layer.weight.detach().clone()
                bias_before = bias.detach().clone()
                grad_weight_raw_diagnostic = g_data.detach().clone()
                grad_bias_raw_diagnostic = bias.grad.detach().clone()
                grad_conflict = (
                    self.defense_system.fusion.cosine_to_anomaly(cosine_similarity)
                    if cosine_similarity is not None
                    else 0.0
                )
                diagnostics_row = {
                    "attack": self.training_diagnostics_attack,
                    "seed": self.training_diagnostics_seed,
                    "epoch": self._training_diagnostics_epoch,
                    "step": step,
                    "batch_size": diagnostic_batch_size,
                    "poison_count": poison_count,
                    "poison_fraction": poison_count / max(diagnostic_batch_size, 1),
                    "repr_topk": float(defense_result.get("representation_score") or 0.0),
                    "grad_conflict": float(grad_conflict),
                    "A_B": float(anomaly_score),
                    "tau_batch": float(tau),
                    "q_B": float(gate_weight),
                    "L_label": float(weighted_data.detach().item()),
                    "L_ref": float(ref_loss.detach().item()),
                    "L_upd": float(loss_total.detach().item()),
                    "grad_W_raw_norm": float(torch.norm(grad_weight_raw_diagnostic).item()),
                    "grad_b_raw_abs": float(torch.norm(grad_bias_raw_diagnostic).item()),
                    "grad_W_scaled_norm": float("nan"),
                    "grad_b_scaled_abs": float("nan"),
                    "delta_W_norm": float("nan"),
                    "delta_b_abs": float("nan"),
                    "delta_theta_norm": float("nan"),
                    "delta_theta_mod": float("nan"),
                    "delta_theta_unmod": float("nan"),
                    "step_attenuation_ratio": float("nan"),
                }

            if (
                defended_gradient is not None
                and hasattr(self.last_layer, "weight")
                and self.last_layer.weight.grad is not None
            ):
                self.last_layer.weight.grad.data.copy_(
                    defended_gradient.reshape_as(self.last_layer.weight.grad)
                )
                if hasattr(self.last_layer, "bias") and self.last_layer.bias is not None:
                    if self.last_layer.bias.grad is not None:
                        self.last_layer.bias.grad.data.mul_(gate_weight)

            if diagnostics_row is not None:
                diagnostics_row["grad_W_scaled_norm"] = float(
                    torch.norm(self.last_layer.weight.grad.detach()).item()
                )
                diagnostics_row["grad_b_scaled_abs"] = float(
                    torch.norm(self.last_layer.bias.grad.detach()).item()
                )

                if self.training_adamw_counterfactual_enabled:
                    if grad_weight_raw_diagnostic is None or grad_bias_raw_diagnostic is None:
                        raise RuntimeError("Missing raw gradients for AdamW diagnostics.")
                    if self.defense_system.pcgrad_defense.pcgrad_enabled:
                        raise ValueError(
                            "The formal matched diagnostic expects PCGrad projection disabled."
                        )
                    expected_weight_grad = (
                        float(gate_weight) * grad_weight_raw_diagnostic
                    ).reshape_as(self.last_layer.weight.grad)
                    expected_bias_grad = (
                        float(gate_weight) * grad_bias_raw_diagnostic
                    ).reshape_as(self.last_layer.bias.grad)
                    torch.testing.assert_close(
                        self.last_layer.weight.grad.detach(), expected_weight_grad
                    )
                    torch.testing.assert_close(
                        self.last_layer.bias.grad.detach(), expected_bias_grad
                    )

                    (
                        _,
                        _,
                        delta_theta_mod,
                        shadow_mod_weight_after,
                        shadow_mod_bias_after,
                    ) = self._shadow_adamw_step(
                        grad_weight_raw=grad_weight_raw_diagnostic,
                        grad_bias_raw=grad_bias_raw_diagnostic,
                        scale=float(gate_weight),
                    )
                    (
                        _,
                        _,
                        delta_theta_unmod,
                        _,
                        _,
                    ) = self._shadow_adamw_step(
                        grad_weight_raw=grad_weight_raw_diagnostic,
                        grad_bias_raw=grad_bias_raw_diagnostic,
                        scale=1.0,
                    )
                    diagnostics_row["delta_theta_mod"] = delta_theta_mod
                    diagnostics_row["delta_theta_unmod"] = delta_theta_unmod
                    diagnostics_row["step_attenuation_ratio"] = float(
                        delta_theta_mod / (delta_theta_unmod + 1.0e-12)
                    )

            self.optimizer.step()

            if diagnostics_row is not None:
                if weight_before is None or bias_before is None:
                    raise RuntimeError("Missing pre-step diagnostic parameter snapshot.")
                delta_w = float(
                    torch.norm(self.last_layer.weight.detach() - weight_before).item()
                )
                delta_b = float(
                    torch.norm(self.last_layer.bias.detach() - bias_before).item()
                )
                diagnostics_row["delta_W_norm"] = delta_w
                diagnostics_row["delta_b_abs"] = delta_b
                diagnostics_row["delta_theta_norm"] = float(
                    np.sqrt(delta_w ** 2 + delta_b ** 2)
                )
                if self.training_adamw_counterfactual_enabled:
                    if shadow_mod_weight_after is None or shadow_mod_bias_after is None:
                        raise RuntimeError("Missing modulated shadow-step outputs.")
                    torch.testing.assert_close(
                        self.last_layer.weight.detach(), shadow_mod_weight_after
                    )
                    torch.testing.assert_close(
                        self.last_layer.bias.detach(), shadow_mod_bias_after
                    )
                self._training_diagnostics_rows.append(diagnostics_row)

            batch_size = int(features.shape[0])
            stats["total_samples"] += batch_size
            anomalous_mask = sample_scores["anomaly_scores"] > sample_tau
            stats["anomalous_detected"] += int(np.sum(anomalous_mask))
            stats["hard_label_suppressed"] += int(hard_label_mask.sum().item())
            stats["proxy_repair_supported"] += int(repair_valid.sum().item())
            if g_data.numel() > 0 and float(torch.dot(g_data, g_phys).item()) < 0.0:
                stats["conflicts_detected"] += batch_size
            stats["avg_gate_weight"] += float(gate_weight) * batch_size
            stats["avg_label_weight"] += float(label_weights.mean().item()) * batch_size
            stats["avg_proxy_consistency"] += float(proxy_consistency.item()) * batch_size
            stats["avg_counterfactual_overestimation"] += float(
                counterfactual_overestimation.item()
            ) * batch_size
            stats["avg_anomaly_score"] += float(np.mean(sample_scores["anomaly_scores"])) * batch_size
            stats["avg_cosine_similarity"] += float(cosine_similarity if cosine_similarity is not None else 0.0) * batch_size
            stats["avg_ic_score"] += float(defense_result.get("ic_score") or 0.0) * batch_size
            stats["avg_representation_score"] += (
                float(defense_result.get("representation_score") or 0.0) * batch_size
            )

            total_loss += float(loss_total.item())
            n_batches += 1

        if stats["total_samples"] > 0:
            for key in (
                "avg_gate_weight",
                "avg_label_weight",
                "avg_proxy_consistency",
                "avg_counterfactual_overestimation",
                "avg_anomaly_score",
                "avg_cosine_similarity",
                "avg_ic_score",
                "avg_representation_score",
            ):
                stats[key] /= stats["total_samples"]

        stats["loss"] = total_loss / max(n_batches, 1)
        return stats

    def _write_batch_modulation_control_trace(self) -> None:
        """Write the causal-control q assignment and ordered batch trace."""

        if not self.batch_modulation_control_enabled:
            return
        expected_rows = sum(
            len(values) for values in self._batch_modulation_schedule.values()
        )
        if len(self._batch_modulation_rows) != expected_rows:
            raise RuntimeError(
                "Batch modulation control trace length mismatch: "
                f"expected {expected_rows}, found {len(self._batch_modulation_rows)}."
            )
        self.batch_modulation_control_dir.mkdir(parents=True, exist_ok=True)
        output_path = (
            self.batch_modulation_control_dir
            / "batch_modulation_control_trace.csv"
        )
        fieldnames = [
            "attack",
            "control",
            "seed",
            "epoch",
            "step",
            "batch_size",
            "batch_cycle_signature",
            "A_B",
            "adaptive_q",
            "reference_q",
            "used_q",
            "q_const",
        ]
        with output_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self._batch_modulation_rows)
        print(f"Batch modulation causal-control trace saved: {output_path}")


    def _write_training_layer_diagnostics(self) -> None:
        """Write optional mini-batch observations without affecting training."""

        if not self.training_diagnostics_enabled:
            return
        if not self._training_diagnostics_rows:
            raise RuntimeError("Training-layer diagnostics produced no batch rows.")

        self.training_diagnostics_dir.mkdir(parents=True, exist_ok=True)
        if self.training_adamw_counterfactual_enabled:
            output_path = (
                self.training_diagnostics_dir
                / "adamw_counterfactual_step_diagnostics.csv"
            )
            fieldnames = [
                "attack",
                "seed",
                "epoch",
                "step",
                "batch_size",
                "repr_topk",
                "grad_conflict",
                "A_B",
                "tau_batch",
                "q_B",
                "L_label",
                "L_ref",
                "L_upd",
                "grad_W_raw_norm",
                "grad_b_raw_abs",
                "delta_theta_mod",
                "delta_theta_unmod",
                "step_attenuation_ratio",
                "poison_count",
                "poison_fraction",
            ]
        else:
            output_path = (
                self.training_diagnostics_dir
                / "nasa_rq_sail_batch_diagnostics.csv"
            )
            fieldnames = [
                "attack",
                "seed",
                "epoch",
                "step",
                "batch_size",
                "poison_count",
                "poison_fraction",
                "repr_topk",
                "grad_conflict",
                "A_B",
                "tau_batch",
                "q_B",
                "L_label",
                "L_ref",
                "L_upd",
                "grad_W_raw_norm",
                "grad_b_raw_abs",
                "grad_W_scaled_norm",
                "grad_b_scaled_abs",
                "delta_W_norm",
                "delta_b_abs",
                "delta_theta_norm",
            ]
        with output_path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(self._training_diagnostics_rows)
        print(f"Training-layer batch diagnostics saved: {output_path}")

    def validate(self, val_loader: DataLoader) -> float:
        return evaluate_validation_mse(self.model, val_loader, self.device).record_mean

    def train_full_with_defense(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        save_path: Optional[str] = None,
    ) -> None:
        """Run full defended incremental training."""

        selection = MSECheckpointSelection(save_path)
        tau = self.defense_system.calibrator.tau

        print("开始V7防御增量训练...")
        if tau is None:
            print("阈值 tau=未校准")
        else:
            print(f"阈值 tau={tau:.6f}")

        ortcl_acceptance_history: list[dict[str, float]] = []
        for epoch in range(1, self.epochs + 1):
            self._training_diagnostics_epoch = epoch
            result = self.train_epoch_with_defense(train_loader)
            ortcl_result = {
                "enabled": 1.0 if self.ortcl_assist_enabled else 0.0,
                "proposed": 0.0,
                "applied": 0.0,
                "accepted": 0.0,
                "attempts": 0.0,
                "blend": float(self.ortcl_assist_blend) if self.ortcl_assist_enabled else 0.0,
                "input_rotation_error": 0.0,
                "output_rotation_error": 0.0,
                "old_bank_samples": (
                    float(self.old_edit_bank.decoder_input.shape[0])
                    if self.old_edit_bank is not None
                    else 0.0
                ),
                "new_bank_samples": 0.0,
                "val_before": float("nan"),
                "val_after": float("nan"),
                "old_reference_before": float("nan"),
                "old_reference_after": float("nan"),
            }
            if (
                self.ortcl_assist_enabled
                and self.ortcl_assist_edit_frequency > 0
                and epoch >= self.ortcl_assist_warmup_epochs
                and epoch % self.ortcl_assist_edit_frequency == 0
            ):
                anomaly_ratio = None
                if result["total_samples"] > 0:
                    anomaly_ratio = result["anomalous_detected"] / result["total_samples"]
                ortcl_result = self.apply_ortcl_assist(
                    anomaly_ratio=anomaly_ratio,
                    val_loader=val_loader,
                )
            ortcl_epoch_record = {
                "epoch": float(epoch),
                **{
                    key: float(value)
                    for key, value in ortcl_result.items()
                },
            }
            ortcl_acceptance_history.append(ortcl_epoch_record)
            scores = evaluate_validation_mse(self.model, val_loader, self.device)
            val_loss = scores.record_mean
            print(
                f"Epoch {epoch}/{self.epochs} | "
                f"Train Loss: {result['loss']:.6f} | "
                f"Val Loss: {val_loss:.6f} | "
                f"Anomalies: {result['anomalous_detected']}/{result['total_samples']} | "
                f"Avg Gate Weight: {result['avg_gate_weight']:.4f} | "
                f"Avg Anomaly: {result['avg_anomaly_score']:.4f} | "
                f"Avg Cos: {result['avg_cosine_similarity']:.4f} | "
                f"Avg IC: {result['avg_ic_score']:.4f} | "
                f"Avg Repr: {result['avg_representation_score']:.4f} | "
                f"ORTCL-Accepted: {int(ortcl_result['accepted'])} | "
                f"ORTCL-Assist(S/R): {ortcl_result['input_rotation_error']:.3e}/{ortcl_result['output_rotation_error']:.3e}"
            )

            selection.update(
                epoch, scores,
                {
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "defense_stats": result,
                    "train_tau": (
                        float(self.defense_system.calibrator.tau)
                        if self.defense_system.calibrator.tau is not None
                        else None
                ),
                    "sample_tau": (
                        float(self.defense_system.sample_tau)
                        if getattr(self.defense_system, "sample_tau", None) is not None
                        else None
                ),
                    "ortcl_assist_stats": ortcl_result,
                    "ortcl_acceptance_history": list(
                        ortcl_acceptance_history
                ),
                },
            )

        self._write_training_layer_diagnostics()
        self._write_batch_modulation_control_trace()
        print(f"V7防御增量训练完成! 最佳验证损失: {selection.best:.6f}")


class ORTCLPSD2IncrementalTrainer:
    """ORTCL-style orthogonal editing + PSD 2.0(light) trainer."""

    def __init__(
        self,
        model: nn.Module,
        physics_teacher: Optional[nn.Module],
        defense_system,
        config: dict,
        reference_model: nn.Module,
        old_reference_loader: DataLoader,
        new_reference_loader: DataLoader,
    ):
        self.model = model
        self.physics_teacher = physics_teacher
        self.defense_system = defense_system
        self.config = config
        self.reference_model = reference_model
        self.old_reference_loader = old_reference_loader
        self.new_reference_loader = new_reference_loader
        self.device = next(model.parameters()).device

        train_config = config.get("training", {})
        optimizer_config = train_config.get("optimizer", {})
        defense_cfg = config.get("defense_mechanism", {})
        parameter_cfg = defense_cfg.get("parameter_update", {})
        consistency_cfg = defense_cfg.get("consistency", {})
        relax_cfg = defense_cfg.get("adaptive_relaxation", {})
        ortcl_cfg = config.get("ortcl", {})

        self.epochs = int(train_config.get("epochs", 50))
        self.lambda_phys = float(train_config.get("loss", {}).get("lambda_phys", 0.1))
        self.lambda_mono = float(train_config.get("loss", {}).get("lambda_mono", 0.1))
        self.mono_margin = float(train_config.get("loss", {}).get("mono_margin", 0.005))

        self.parameter_update_mode = str(parameter_cfg.get("mode", "decoder")).lower()
        self.use_reference_consistency = bool(
            consistency_cfg.get("use_reference_consistency", True)
        )
        self.reference_consistency_weight = float(consistency_cfg.get("reference_weight", 1.0))
        self.physics_consistency_weight = float(consistency_cfg.get("physics_weight", 1.0))

        self.adaptive_relaxation_enabled = bool(relax_cfg.get("enabled", True))
        self.relax_anomaly_weight = float(relax_cfg.get("anomaly_weight", 1.0))
        self.relax_reference_weight = float(relax_cfg.get("reference_weight", 0.75))
        self.relax_physics_weight = float(relax_cfg.get("physics_weight", 0.50))
        self.relax_bias = float(relax_cfg.get("bias", 0.75))
        self.relax_sharpness = float(relax_cfg.get("sharpness", 0.20))
        self.relax_label_floor = float(relax_cfg.get("label_floor", 0.02))
        self.relax_suspicious_label_cap = float(
            relax_cfg.get("suspicious_label_cap", 0.10)
        )

        self.ortcl_rank = ortcl_cfg.get("rank")
        self.ortcl_rank = None if self.ortcl_rank in (None, "", 0) else int(self.ortcl_rank)
        self.ortcl_ridge = float(ortcl_cfg.get("ridge", 1.0e-6))
        self.ortcl_edit_frequency = int(ortcl_cfg.get("edit_frequency_epochs", 1))
        self.ortcl_old_bank_max_batches = ortcl_cfg.get("old_bank_max_batches")
        self.ortcl_new_bank_max_batches = ortcl_cfg.get("new_bank_max_batches")
        if self.ortcl_old_bank_max_batches is not None:
            self.ortcl_old_bank_max_batches = int(self.ortcl_old_bank_max_batches)
        if self.ortcl_new_bank_max_batches is not None:
            self.ortcl_new_bank_max_batches = int(self.ortcl_new_bank_max_batches)
        self.thermal_enabled = bool(
            config.get("anomaly_detection", {})
            .get("thermal", {})
            .get("enabled", False)
        )

        if not hasattr(model, "get_last_layer"):
            raise ValueError("ORTCL trainer requires model.get_last_layer().")
        if not hasattr(model, "get_decoder_edit_layer"):
            raise ValueError("ORTCL trainer requires model.get_decoder_edit_layer().")

        self.last_layer = model.get_last_layer()
        self.edit_layer = model.get_decoder_edit_layer()
        self.reference_edit_weight = (
            reference_model.get_decoder_edit_layer().weight.detach().clone().to(self.device)
        )
        self.old_edit_bank = collect_decoder_edit_bank(
            model=reference_model,
            data_loader=old_reference_loader,
            device=self.device,
            max_batches=self.ortcl_old_bank_max_batches,
        )

        self._configure_trainable_parameters()
        trainable_parameters = [param for param in model.parameters() if param.requires_grad]
        if not trainable_parameters:
            raise ValueError("ORTCL trainer found no trainable parameters after freezing.")

        optimizer_name = str(optimizer_config.get("name", "adamw")).lower()
        optimizer_cls = torch.optim.AdamW if optimizer_name == "adamw" else torch.optim.Adam
        self.optimizer = optimizer_cls(
            trainable_parameters,
            lr=float(optimizer_config.get("lr", 5e-4)),
            weight_decay=float(optimizer_config.get("weight_decay", 1e-4)),
        )
        self.criterion = nn.MSELoss()
        self.n_trainable_parameters = int(
            sum(param.numel() for param in trainable_parameters)
        )
        self.n_total_parameters = int(sum(param.numel() for param in model.parameters()))

    def _configure_trainable_parameters(self) -> None:
        """Freeze/unfreeze parameters for ORTCL-PSD2 training."""

        mode = self.parameter_update_mode
        if mode == "full":
            for param in self.model.parameters():
                param.requires_grad = True
            return

        for param in self.model.parameters():
            param.requires_grad = False

        if mode == "head_only":
            for param in self.last_layer.parameters():
                param.requires_grad = True
            return

        if mode == "projection_only":
            for param in self.edit_layer.parameters():
                param.requires_grad = True
            return

        if mode == "decoder":
            decoder = getattr(self.model, "decoder", None)
            if decoder is None:
                raise ValueError("Decoder update mode requires model.decoder to exist.")
            for param in decoder.parameters():
                param.requires_grad = True
            return

        raise ValueError(f"Unsupported ORTCL parameter_update mode: {mode}")

    @staticmethod
    def _normalize_per_sample(values: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """Normalize one per-sample tensor into [0, 1] without breaking gradients."""

        if values is None:
            return None
        detached = values.detach()
        minimum = detached.min()
        maximum = detached.max()
        denom = torch.clamp(maximum - minimum, min=1.0e-6)
        return (values - minimum) / denom

    def _compute_thermal_features(self, features: torch.Tensor) -> Optional[np.ndarray]:
        """Extract thermal summary features when the thermal branch is enabled."""

        if not self.thermal_enabled:
            return None
        return extract_thermal_summary_features(features)

    def apply_ortcl_edit(self) -> Dict[str, float]:
        """Apply one ORTCL-style orthogonal projection edit to the decoder."""

        new_bank = collect_decoder_edit_bank(
            model=self.model,
            data_loader=self.new_reference_loader,
            device=self.device,
            max_batches=self.ortcl_new_bank_max_batches,
        )
        edit_result = compute_ortcl_projection_edit(
            reference_weight=self.reference_edit_weight,
            old_bank=self.old_edit_bank,
            new_bank=new_bank,
            rank=self.ortcl_rank,
            ridge=self.ortcl_ridge,
        )
        apply_ortcl_projection_edit(self.edit_layer, edit_result.edited_weight)
        return {
            "input_rotation_error": edit_result.input_rotation_error,
            "output_rotation_error": edit_result.output_rotation_error,
            "old_bank_samples": float(edit_result.bank_old_samples),
            "new_bank_samples": float(edit_result.bank_new_samples),
        }

    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """Train one epoch with PSD 2.0(light) sample-wise adaptive relaxation."""

        self.model.train()
        total_loss = 0.0
        n_batches = 0
        stats = {
            "total_samples": 0,
            "anomalous_detected": 0,
            "avg_anomaly_score": 0.0,
            "avg_clean_weight": 0.0,
            "avg_relax_weight": 0.0,
            "avg_label_weight": 0.0,
            "avg_reference_disagreement": 0.0,
            "avg_physics_disagreement": 0.0,
        }

        for batch in train_loader:
            features = batch["features"].to(self.device)
            labels = batch["label"].to(self.device).squeeze(-1)

            self.optimizer.zero_grad()
            outputs = self.model(features).squeeze(-1)
            per_sample_data = (outputs - labels) ** 2

            batch_repr_np = (
                self.reference_model.get_feature_embedding(features).detach().cpu().numpy()
            )
            batch_ic_np = None
            per_sample_physics: Optional[torch.Tensor] = None
            loss_mono: Optional[torch.Tensor] = None
            if self.physics_teacher is not None and "ic_features" in batch:
                ic_features = batch["ic_features"].to(self.device)
                batch_ic_np = batch["ic_features"].detach().cpu().numpy()
                with torch.no_grad():
                    phys_outputs = self.physics_teacher(ic_features).squeeze(-1)
                per_sample_physics = (outputs - phys_outputs) ** 2
                if "cycle_index" in batch:
                    loss_mono = compute_adjacent_monotonicity_loss(
                        predictions=outputs,
                        battery_ids=batch["battery_id"],
                        cycle_indices=batch["cycle_index"],
                        margin=self.mono_margin,
                    )

            batch_thermal_np = self._compute_thermal_features(features)
            sample_scores = self.defense_system.score_samples(
                batch_ic_features=batch_ic_np,
                batch_repr_features=batch_repr_np,
                batch_thermal_features=batch_thermal_np,
                cosine_similarity=None,
            )
            clean_weights = torch.tensor(
                sample_scores["clean_weights"],
                dtype=torch.float32,
                device=self.device,
            )
            suspicious_weights = torch.tensor(
                sample_scores["suspicious_weights"],
                dtype=torch.float32,
                device=self.device,
            )
            anomaly_tensor = torch.tensor(
                sample_scores["anomaly_scores"],
                dtype=torch.float32,
                device=self.device,
            )

            per_sample_reference: Optional[torch.Tensor] = None
            if self.use_reference_consistency:
                with torch.no_grad():
                    reference_outputs = self.reference_model(features).squeeze(-1)
                per_sample_reference = (outputs - reference_outputs) ** 2

            normalized_reference = self._normalize_per_sample(per_sample_reference)
            normalized_physics = self._normalize_per_sample(per_sample_physics)

            if self.adaptive_relaxation_enabled:
                adaptive_signal = self.relax_anomaly_weight * anomaly_tensor - self.relax_bias
                if normalized_reference is not None:
                    adaptive_signal = adaptive_signal + self.relax_reference_weight * normalized_reference
                if normalized_physics is not None:
                    adaptive_signal = adaptive_signal + self.relax_physics_weight * normalized_physics

                relax_weights = torch.sigmoid(adaptive_signal / max(self.relax_sharpness, 1.0e-6))
                suspicious_label_weight = self.relax_label_floor + (
                    1.0 - relax_weights
                ) * self.relax_suspicious_label_cap
                label_weights = clean_weights + suspicious_weights * suspicious_label_weight
                consistency_weights = suspicious_weights * relax_weights
            else:
                relax_weights = torch.zeros_like(anomaly_tensor)
                suspicious_label_weight = torch.full_like(
                    anomaly_tensor,
                    fill_value=self.relax_suspicious_label_cap,
                )
                label_weights = clean_weights + suspicious_weights * suspicious_label_weight
                consistency_weights = suspicious_weights

            loss_total = torch.mean(label_weights * per_sample_data)
            if per_sample_reference is not None:
                loss_total = loss_total + self.reference_consistency_weight * torch.mean(
                    consistency_weights * per_sample_reference
                )
            if per_sample_physics is not None:
                loss_total = loss_total + (
                    self.physics_consistency_weight
                    * self.lambda_phys
                    * torch.mean(consistency_weights * per_sample_physics)
                )
            if loss_mono is not None:
                loss_total = loss_total + torch.mean(clean_weights) * self.lambda_mono * loss_mono

            loss_total.backward()
            self.optimizer.step()

            batch_size = int(features.shape[0])
            stats["total_samples"] += batch_size
            anomalous_mask = sample_scores["anomaly_scores"] > float(sample_scores["tau"])
            stats["anomalous_detected"] += int(np.sum(anomalous_mask))
            stats["avg_anomaly_score"] += float(np.mean(sample_scores["anomaly_scores"])) * batch_size
            stats["avg_clean_weight"] += float(clean_weights.mean().item()) * batch_size
            stats["avg_relax_weight"] += float(relax_weights.mean().item()) * batch_size
            stats["avg_label_weight"] += float(label_weights.mean().item()) * batch_size
            if normalized_reference is not None:
                stats["avg_reference_disagreement"] += float(normalized_reference.mean().item()) * batch_size
            if normalized_physics is not None:
                stats["avg_physics_disagreement"] += float(normalized_physics.mean().item()) * batch_size

            total_loss += float(loss_total.item())
            n_batches += 1

        if stats["total_samples"] > 0:
            for key in (
                "avg_anomaly_score",
                "avg_clean_weight",
                "avg_relax_weight",
                "avg_label_weight",
                "avg_reference_disagreement",
                "avg_physics_disagreement",
            ):
                stats[key] /= stats["total_samples"]

        stats["loss"] = total_loss / max(n_batches, 1)
        return stats

    def validate(self, val_loader: DataLoader) -> float:
        return evaluate_validation_mse(self.model, val_loader, self.device).record_mean

    def train_full(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        save_path: Optional[str] = None,
    ) -> None:
        """Run full ORTCL-PSD2 incremental training."""

        selection = MSECheckpointSelection(save_path)
        print("开始 ORTCL-PSD2 增量训练...")
        for epoch in range(1, self.epochs + 1):
            result = self.train_epoch(train_loader)
            ortcl_result = {
                "input_rotation_error": 0.0,
                "output_rotation_error": 0.0,
                "old_bank_samples": float(self.old_edit_bank.decoder_input.shape[0]),
                "new_bank_samples": 0.0,
            }
            if self.ortcl_edit_frequency > 0 and epoch % self.ortcl_edit_frequency == 0:
                ortcl_result = self.apply_ortcl_edit()

            scores = evaluate_validation_mse(self.model, val_loader, self.device)
            val_loss = scores.record_mean
            print(
                f"Epoch {epoch}/{self.epochs} | "
                f"Train Loss: {result['loss']:.6f} | "
                f"Val Loss: {val_loss:.6f} | "
                f"Anomalies: {result['anomalous_detected']}/{result['total_samples']} | "
                f"CleanW: {result['avg_clean_weight']:.4f} | "
                f"RelaxW: {result['avg_relax_weight']:.4f} | "
                f"LabelW: {result['avg_label_weight']:.4f} | "
                f"ORTCL(S/R): {ortcl_result['input_rotation_error']:.3e}/{ortcl_result['output_rotation_error']:.3e}"
            )

            selection.update(
                epoch, scores,
                {
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "ortcl_stats": ortcl_result,
                    "train_stats": result,
                    "train_tau": (
                        float(self.defense_system.calibrator.tau)
                        if self.defense_system.calibrator.tau is not None
                        else None
                ),
                    "sample_tau": (
                        float(self.defense_system.sample_tau)
                        if getattr(self.defense_system, "sample_tau", None) is not None
                        else None
                ),
                },
            )

        print(f"ORTCL-PSD2 增量训练完成! 最佳验证损失: {selection.best:.6f}")
