"""Task-adapted TimeGuard reliable-pool selection for scalar SOH regression.

The official TimeGuard implementation assumes multichannel forecasting and
therefore maintains one training weight per output channel.  SOH estimation
has a scalar target.  This adaptation preserves its channel-wise reliable-pool
construction and averages channel memberships into one sample weight.

No poison annotation is accepted by this module.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import DataLoader, TensorDataset


@dataclass(frozen=True)
class TimeGuardAdaptedConfig:
    """Configuration for the SOH task adaptation."""

    alpha: float = 0.20
    beta: float = 0.50
    pi: float = 1.25
    k_nn: int = 20
    backcaster_epochs: int = 10
    backcaster_hidden: int = 64
    backcaster_lr: float = 1.0e-3
    batch_size: int = 128
    stage2_epochs: int = 90

    def validate(self) -> None:
        if not 0.0 < self.alpha <= self.beta <= 1.0:
            raise ValueError("Require 0 < alpha <= beta <= 1.")
        if self.pi <= 0.0 or self.k_nn < 1:
            raise ValueError("pi and k_nn must be positive.")
        if self.backcaster_epochs < 1 or self.stage2_epochs < 1:
            raise ValueError("Training epochs must be positive.")


class SegmentBackcaster(nn.Module):
    """Predict the first half of every channel from its reversed second half."""

    def __init__(self, channels: int, half_length: int, hidden: int):
        super().__init__()
        width = channels * half_length
        self.channels = channels
        self.half_length = half_length
        self.network = nn.Sequential(
            nn.Linear(width, hidden),
            nn.GELU(),
            nn.Linear(hidden, width),
        )

    def forward(self, tail: torch.Tensor) -> torch.Tensor:
        batch = tail.shape[0]
        output = self.network(tail.reshape(batch, -1))
        return output.reshape(batch, self.half_length, self.channels)


class TimeGuardAdaptedSelector:
    """Construct channel-wise reliable pools without poison supervision."""

    def __init__(self, config: TimeGuardAdaptedConfig):
        config.validate()
        self.config = config
        self.reliable: np.ndarray | None = None  # (C, N)
        self.normalized: np.ndarray | None = None  # (N, T, C)
        self.backcast_loss: np.ndarray | None = None  # (N, C)
        self.initial_distance: np.ndarray | None = None  # (N, C)

    @staticmethod
    def _validate_features(features: np.ndarray) -> np.ndarray:
        array = np.asarray(features, dtype=np.float32)
        if array.ndim != 3:
            raise ValueError("features must have shape (samples, time, channels).")
        if array.shape[0] < 3 or array.shape[1] < 4 or array.shape[2] < 1:
            raise ValueError("Insufficient samples, time points, or channels.")
        if not np.isfinite(array).all():
            raise ValueError("features contain non-finite values.")
        return array

    @staticmethod
    def _normalize(features: np.ndarray) -> np.ndarray:
        mean = features.mean(axis=(0, 1), keepdims=True)
        std = features.std(axis=(0, 1), keepdims=True)
        return (features - mean) / np.maximum(std, 1.0e-6)

    def _fit_backcaster(
        self,
        normalized: np.ndarray,
        device: torch.device,
    ) -> np.ndarray:
        n_samples, time_steps, channels = normalized.shape
        half = time_steps // 2
        head = torch.from_numpy(normalized[:, :half, :])
        tail = torch.from_numpy(normalized[:, -half:, :][:, ::-1, :].copy())
        dataset = TensorDataset(tail, head)
        loader = DataLoader(
            dataset,
            batch_size=min(self.config.batch_size, n_samples),
            shuffle=True,
        )
        model = SegmentBackcaster(
            channels=channels,
            half_length=half,
            hidden=self.config.backcaster_hidden,
        ).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.config.backcaster_lr)
        criterion = nn.SmoothL1Loss(reduction="mean")
        model.train()
        for _ in range(self.config.backcaster_epochs):
            for tail_batch, head_batch in loader:
                tail_batch = tail_batch.to(device)
                head_batch = head_batch.to(device)
                optimizer.zero_grad()
                loss = criterion(model(tail_batch), head_batch)
                loss.backward()
                optimizer.step()

        model.eval()
        records: list[np.ndarray] = []
        eval_loader = DataLoader(dataset, batch_size=self.config.batch_size, shuffle=False)
        with torch.no_grad():
            for tail_batch, head_batch in eval_loader:
                prediction = model(tail_batch.to(device)).cpu()
                per_channel = nn.functional.smooth_l1_loss(
                    prediction, head_batch, reduction="none"
                ).mean(dim=1)
                records.append(per_channel.numpy())
        return np.concatenate(records, axis=0).reshape(n_samples, channels)

    def _knn_distance(
        self,
        normalized: np.ndarray,
        pools: list[np.ndarray] | None = None,
    ) -> np.ndarray:
        n_samples, time_steps, channels = normalized.shape
        position = np.linspace(-1.0, 1.0, time_steps, dtype=np.float32)
        gaussian = np.exp(-0.5 * (position / 0.45) ** 2).astype(np.float32)
        output = np.full((n_samples, channels), np.inf, dtype=np.float32)
        for channel in range(channels):
            vectors = normalized[:, :, channel] * gaussian[None, :]
            pool = np.arange(n_samples) if pools is None else np.asarray(pools[channel])
            if pool.size == 0:
                continue
            query_k = min(self.config.k_nn + 1, pool.size)
            neighbors = NearestNeighbors(
                n_neighbors=query_k,
                algorithm="brute",
                metric="euclidean",
                n_jobs=-1,
            ).fit(vectors[pool])
            distances, indices = neighbors.kneighbors(vectors, return_distance=True)
            pool_lookup = pool[indices]
            channel_distances = np.empty(n_samples, dtype=np.float32)
            for sample in range(n_samples):
                valid = distances[sample][pool_lookup[sample] != sample]
                if valid.size == 0:
                    valid = distances[sample]
                channel_distances[sample] = float(valid[: self.config.k_nn].mean())
            output[:, channel] = channel_distances
        return output

    def fit_initial(self, features: np.ndarray, device: torch.device) -> np.ndarray:
        """Fit the reverse predictor and initialize channel-wise reliable pools."""

        array = self._validate_features(features)
        normalized = self._normalize(array)
        losses = self._fit_backcaster(normalized, device)
        distances = self._knn_distance(normalized)
        n_samples, _, channels = normalized.shape
        count = max(1, int(np.floor(n_samples * self.config.alpha)))
        reliable = np.zeros((channels, n_samples), dtype=bool)
        for channel in range(channels):
            low_backcast = np.argsort(losses[:, channel])[:count]
            high_distance = np.argsort(distances[:, channel])[-count:]
            reliable[channel, np.intersect1d(low_backcast, high_distance)] = True
        self.normalized = normalized
        self.backcast_loss = losses
        self.initial_distance = distances
        self.reliable = reliable
        return self.sample_weights()

    def gamma(self, stage2_epoch: int) -> float:
        """Return the official linear pool-growth schedule."""

        index = int(np.clip(stage2_epoch, 0, self.config.stage2_epochs - 1))
        if self.config.stage2_epochs == 1:
            return self.config.beta
        fraction = index / float(self.config.stage2_epochs - 1)
        return self.config.alpha + fraction * (self.config.beta - self.config.alpha)

    def update(self, model_losses: np.ndarray, stage2_epoch: int) -> np.ndarray:
        """Perform one distance-regularized low-loss selection step."""

        if self.reliable is None or self.normalized is None:
            raise RuntimeError("fit_initial must be called before update.")
        losses = np.asarray(model_losses, dtype=np.float32).reshape(-1)
        n_samples = self.reliable.shape[1]
        if losses.shape[0] != n_samples or not np.isfinite(losses).all():
            raise ValueError("model_losses must be finite with one value per sample.")
        pools = [np.flatnonzero(~self.reliable[c]) for c in range(self.reliable.shape[0])]
        distances = self._knn_distance(self.normalized, pools=pools)
        gamma = self.gamma(stage2_epoch)
        candidate_count = max(1, min(n_samples, int(n_samples * min(self.config.pi * gamma, 1.0))))
        selected_count = max(1, min(candidate_count, int(n_samples * gamma)))
        updated = np.zeros_like(self.reliable)
        for channel in range(updated.shape[0]):
            candidates = np.argsort(distances[:, channel])[-candidate_count:]
            selected = candidates[np.argsort(losses[candidates])[:selected_count]]
            updated[channel, selected] = True
        self.reliable = updated
        return self.sample_weights()

    def sample_weights(self) -> np.ndarray:
        """Average channel memberships into scalar-regression sample weights."""

        if self.reliable is None:
            raise RuntimeError("Reliable pools are not initialized.")
        return self.reliable.mean(axis=0, dtype=np.float32)
