"""离线后门攻击实现。

作用：
1. 为 SOH 时序回归任务生成可复现实验用 poisoned 样本。
2. 提供基础结构化触发器与更强的 BackTime-inspired 优化式触发器。
3. 作为安全增量学习防御实验的攻击端输入。
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from src.models.modern_tcn import ModernTCN
from src.utils.utils import load_config


class BackdoorAttack:
    """Regression backdoor attack generator for offline experiments."""

    def __init__(self, config: dict):
        """Initialize the attack generator.

        Args:
            config: Attack configuration dictionary.
        """

        self.config = config.get("attack", config)
        self.root_config = config
        self.base_seed = int(config.get("experiment", {}).get("seed", config.get("seed", 42)))
        self.y_target = float(self.config.get("target", {}).get("y_target", 0.90))
        self.epsilon_asr = float(self.config.get("target", {}).get("epsilon_asr", 0.01))
        self.poison_ratios = list(self.config.get("poison_ratios", [0.01, 0.05, 0.10]))
        self._prepared_triggers: Dict[str, Dict[str, object]] = {}

    @staticmethod
    def _is_optimized_backtime_variant(attack_type: str) -> bool:
        """Return whether one attack type uses the optimized BackTime-inspired path."""

        return str(attack_type) in {"Attack-BTO", "Attack-BTO-strong", "Attack-BTO-bilevel"}

    @staticmethod
    def _requires_preparation(attack_type: str) -> bool:
        """Return whether one attack variant needs a learned universal trigger."""

        return BackdoorAttack._is_optimized_backtime_variant(attack_type) or str(attack_type) == "Attack-TDBA"

    def _get_bt_optimized_config(self, attack_type: str) -> dict:
        """Return the config section used by one optimized BackTime-inspired attack."""

        attack_name = str(attack_type)
        if attack_name == "Attack-BTO":
            return self._get_attack_section("attack_bt_optimized")
        if attack_name == "Attack-BTO-strong":
            return self._get_attack_section("attack_bt_optimized_strong")
        if attack_name == "Attack-BTO-bilevel":
            return self._get_attack_section("attack_bt_optimized_bilevel")
        raise ValueError(f"Unsupported optimized BackTime attack type: {attack_type}")

    def _get_attack_section(self, section_name: str) -> dict:
        """Read one attack sub-config with backward-compatible lookup order.

        Historical YAMLs place trigger-specific sections at the top level, while
        ``self.config`` only retains the nested ``attack`` block. Prefer the
        root config to avoid silently falling back to hard-coded defaults.
        """

        section = self.root_config.get(section_name)
        if isinstance(section, dict):
            return section
        section = self.config.get(section_name)
        if isinstance(section, dict):
            return section
        return {}

    def generate_poisoned_samples(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        poison_ratio: float = 0.05,
        attack_type: str = "Attack-A",
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate poisoned samples.

        Args:
            features: Input features with shape ``[N, T, C]`` or ``[N, C, T]``.
            labels: Ground-truth labels with shape ``[N]``.
            poison_ratio: Poisoning ratio.
            attack_type: Attack variant name.
            rng: Optional deterministic random generator.

        Returns:
            Tuple of poisoned features, poisoned labels, and poison mask.
        """

        if rng is None:
            rng = np.random.default_rng(self.base_seed)

        n_samples = len(features)
        n_poison = max(1, int(round(n_samples * poison_ratio)))
        poison_indices = rng.choice(n_samples, size=n_poison, replace=False)

        poisoned_features = np.array(features, copy=True)
        poisoned_labels = np.array(labels, copy=True)
        poison_mask = np.zeros(n_samples, dtype=bool)

        for idx in poison_indices:
            if attack_type == "Attack-A":
                poisoned_features[idx] = self._attack_a_local_perturbation(poisoned_features[idx])
            elif attack_type == "Attack-B":
                poisoned_features[idx] = self._attack_b_sparse_trigger(poisoned_features[idx])
            elif attack_type == "Attack-C":
                poisoned_features[idx] = self._attack_c_temporal_positioned(poisoned_features[idx])
            elif attack_type == "Attack-TDBA":
                poisoned_features[idx] = self._attack_tdba(poisoned_features[idx])
            elif attack_type in {"Attack-LTBR", "Attack-LTBR-T2"}:
                poisoned_features[idx] = self._attack_ltbr_t2(poisoned_features[idx], attack_type=attack_type)
            elif attack_type == "Attack-BT":
                poisoned_features[idx] = self._attack_bt_backtime_inspired(poisoned_features[idx])
            elif self._is_optimized_backtime_variant(attack_type):
                poisoned_features[idx] = self._attack_bt_optimized(
                    poisoned_features[idx], attack_type=attack_type
                )
            else:
                raise ValueError(f"Unknown attack type: {attack_type}")

            poisoned_labels[idx] = self.y_target
            poison_mask[idx] = True

        return poisoned_features, poisoned_labels, poison_mask

    def prepare_attack(
        self,
        attack_type: str,
        reference_features: np.ndarray,
        reference_labels: Optional[np.ndarray] = None,
    ) -> Optional[Dict[str, object]]:
        """Prepare artifacts required by one attack type.

        Args:
            attack_type: Attack variant name.
            reference_features: Clean reference features used by optimization attacks.
            reference_labels: Optional clean labels aligned with ``reference_features``.

        Returns:
            Prepared trigger summary if the attack needs preparation, otherwise ``None``.
        """

        if not self._requires_preparation(attack_type):
            return None
        if attack_type in self._prepared_triggers:
            return self._prepared_triggers[attack_type]

        if self._is_optimized_backtime_variant(attack_type):
            prepared = self._prepare_attack_bt_optimized(
                reference_features,
                reference_labels=reference_labels,
                attack_type=attack_type,
            )
        elif str(attack_type) == "Attack-TDBA":
            prepared = self._prepare_attack_tdba(
                reference_features,
                reference_labels=reference_labels,
            )
        else:
            raise ValueError(f"Unsupported prepared attack type: {attack_type}")
        self._prepared_triggers[attack_type] = prepared
        return prepared

    def get_prepared_summary(self, attack_type: str) -> Optional[Dict[str, object]]:
        """Return a prepared trigger summary for one attack type."""

        return self._prepared_triggers.get(attack_type)

    def _normalize_feature_batch(self, features: np.ndarray) -> np.ndarray:
        """Normalize a feature batch to time-major layout ``[N, T, C]``."""

        array = np.asarray(features, dtype=np.float32)
        if array.ndim != 3:
            raise ValueError(f"Expected a 3D feature batch, got shape {array.shape}.")

        if array.shape[1] >= array.shape[2]:
            return array
        return np.transpose(array, (0, 2, 1))

    def _split_layout(self, feature: np.ndarray) -> Tuple[np.ndarray, str]:
        """Normalize a single sample to time-major layout ``[T, C]``."""

        sample = np.asarray(feature, dtype=np.float32)
        if sample.ndim != 2:
            raise ValueError(
                f"Backdoor attack expects a 2D sample, got shape {tuple(sample.shape)}."
            )

        rows, cols = sample.shape
        if rows >= cols:
            return sample.copy(), "TC"
        return sample.T.copy(), "CT"

    def _restore_layout(self, feature_tc: np.ndarray, layout: str) -> np.ndarray:
        """Restore the original layout after attack injection."""

        if layout == "TC":
            return feature_tc
        if layout == "CT":
            return feature_tc.T
        raise ValueError(f"Unknown feature layout tag: {layout}")

    @staticmethod
    def _resolve_channels(n_channels: int, channel_indices: Optional[Sequence[int]]) -> np.ndarray:
        """Resolve configured channel indices into a valid index array."""

        if not channel_indices:
            return np.arange(n_channels, dtype=np.int64)

        resolved = [int(idx) for idx in channel_indices if 0 <= int(idx) < n_channels]
        if not resolved:
            return np.arange(n_channels, dtype=np.int64)
        return np.asarray(sorted(set(resolved)), dtype=np.int64)

    @staticmethod
    def _build_channel_pattern(
        n_channels: int,
        channel_indices: np.ndarray,
        channel_weights: Optional[Sequence[float]],
        amplitude: float,
    ) -> np.ndarray:
        """Build a channel-wise signed amplitude vector."""

        pattern = np.zeros(n_channels, dtype=np.float32)
        if channel_weights and len(channel_weights) > 0:
            for local_idx, channel_idx in enumerate(channel_indices):
                weight = channel_weights[min(local_idx, len(channel_weights) - 1)]
                pattern[channel_idx] = float(weight) * amplitude
        else:
            pattern[channel_indices] = amplitude
        return pattern

    @staticmethod
    def _window_from_config(
        seq_length: int,
        *,
        start: Optional[int] = None,
        start_ratio: Optional[float] = None,
        length: Optional[int] = None,
        length_ratio: Optional[float] = None,
    ) -> Tuple[int, int]:
        """Resolve a valid trigger window from absolute or ratio parameters."""

        if length is None:
            if length_ratio is None:
                raise ValueError("Trigger window requires either 'length' or 'length_ratio'.")
            length = max(1, int(round(seq_length * float(length_ratio))))
        else:
            length = max(1, int(length))

        if start is None:
            start_ratio = 0.0 if start_ratio is None else float(start_ratio)
            start = int(round(seq_length * start_ratio))
        else:
            start = int(start)

        start = min(max(start, 0), max(seq_length - 1, 0))
        end = min(seq_length, start + length)
        if end <= start:
            end = min(seq_length, start + 1)
        return start, end

    @staticmethod
    def _build_temporal_pattern(
        pattern_type: str,
        length: int,
        amplitude: float,
    ) -> np.ndarray:
        """Build a deterministic temporal trigger pattern."""

        if length <= 0:
            raise ValueError("Pattern length must be positive.")

        if pattern_type == "flat":
            return np.full(length, amplitude, dtype=np.float32)
        if pattern_type == "sin":
            phase = np.linspace(0.0, np.pi, length, dtype=np.float32)
            return np.sin(phase) * amplitude
        if pattern_type == "cone":
            center = (length - 1) / 2.0
            distance = np.abs(np.arange(length, dtype=np.float32) - center)
            if center <= 0:
                return np.full(length, amplitude, dtype=np.float32)
            return (1.0 - distance / center) * amplitude

        raise ValueError(f"Unsupported pattern_type: {pattern_type}")

    @staticmethod
    def _apply_pattern(
        feature_tc: np.ndarray,
        start: int,
        end: int,
        channel_pattern: np.ndarray,
        temporal_pattern: np.ndarray,
    ) -> np.ndarray:
        """Apply a structured trigger pattern to a time-major sample."""

        patched = np.array(feature_tc, copy=True)
        window = patched[start:end]
        pattern = np.outer(temporal_pattern, channel_pattern)
        patched[start:end] = np.clip(window + pattern, 0.0, 1.0)
        return patched

    def _load_surrogate_model(
        self,
        config: dict,
        device: torch.device,
        *,
        trainable: bool = False,
    ) -> ModernTCN:
        """Load the surrogate model used by the optimized attack."""

        ckpt_path = Path(config.get("surrogate_checkpoint", "results/ckpts/task1_baseline/best_model.pth"))
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Missing surrogate checkpoint: {ckpt_path}. Run scripts/03_train_task1_baseline.py first."
            )

        model_config_path = Path(config.get("model_config_path", "configs/model/modern_tcn.yaml"))
        model = ModernTCN(load_config(str(model_config_path))).to(device)
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
        state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
        model.load_state_dict(state_dict)
        for parameter in model.parameters():
            parameter.requires_grad_(trainable)
        model.train(mode=trainable)
        return model

    def _prepare_attack_bt_optimized(
        self,
        reference_features: np.ndarray,
        reference_labels: Optional[np.ndarray] = None,
        attack_type: str = "Attack-BTO",
    ) -> Dict[str, object]:
        """Optimize a universal late-window trigger with a frozen surrogate model.

        This attack borrows the most transferable part of the official BackTime idea:
        learn one structured temporal trigger against a frozen surrogate, then reuse it
        on both poisoned train and poisoned final-test samples. The implementation is
        adapted to SOH regression and stays lightweight enough for offline reproduction.
        """
        config = self._get_bt_optimized_config(attack_type)
        reference_tc = self._normalize_feature_batch(reference_features)
        seq_length, n_channels = reference_tc.shape[1], reference_tc.shape[2]
        start, end = self._window_from_config(
            seq_length,
            start=config.get("start"),
            start_ratio=config.get("trigger_start_ratio", 0.70),
            length=config.get("pattern_length"),
            length_ratio=config.get("pattern_length_ratio", 0.18),
        )
        trigger_length = end - start
        channel_indices = self._resolve_channels(n_channels, config.get("channel_indices"))

        amplitude_max = float(config.get("amplitude_max", 0.10))
        if amplitude_max <= 0:
            raise ValueError("attack_bt_optimized.amplitude_max must be positive.")

        init_amplitude = float(config.get("init_amplitude", min(0.02, amplitude_max * 0.5)))
        epochs = int(config.get("optimize_epochs", 200))
        lr = float(config.get("lr", 0.05))
        batch_size = int(config.get("batch_size", 32))
        max_reference_samples = int(config.get("max_reference_samples", 96))
        l2_weight = float(config.get("l2_weight", 1e-3))
        tv_weight = float(config.get("tv_weight", 1e-3))
        alignment_weight = float(config.get("alignment_weight", 0.25))
        band_weight = float(config.get("band_weight", 1.25))
        band_margin = float(config.get("band_margin", self.epsilon_asr))
        pattern_type = str(config.get("init_pattern_type", "cone"))
        joint_surrogate_tuning = bool(config.get("joint_surrogate_tuning", False))
        surrogate_inner_steps = int(config.get("surrogate_inner_steps", 0))
        surrogate_update_interval = max(1, int(config.get("surrogate_update_interval", 1)))
        surrogate_lr = float(config.get("surrogate_lr", 1e-4))
        clean_objective_weight = float(config.get("clean_objective_weight", 1.0))
        poison_objective_weight = float(config.get("poison_objective_weight", 1.0))

        if joint_surrogate_tuning and reference_labels is None:
            raise ValueError(
                f"{attack_type} enables joint_surrogate_tuning but no reference_labels were provided."
            )

        rng = np.random.default_rng(self.base_seed)
        subset_size = min(max_reference_samples, len(reference_tc))
        subset_indices = rng.choice(len(reference_tc), size=subset_size, replace=False)
        subset = reference_tc[subset_indices]
        subset_labels = None
        if reference_labels is not None:
            label_array = np.asarray(reference_labels, dtype=np.float32).reshape(-1)
            subset_labels = label_array[subset_indices]

        device_name = str(config.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
        device = torch.device(device_name if device_name == "cpu" or torch.cuda.is_available() else "cpu")
        surrogate = self._load_surrogate_model(
            config,
            device,
            trainable=joint_surrogate_tuning and surrogate_inner_steps > 0,
        )

        reference_tensor = torch.from_numpy(subset).to(device=device, dtype=torch.float32)
        target_tensor = torch.full((subset_size,), fill_value=self.y_target, device=device)
        label_tensor = None
        if subset_labels is not None:
            label_tensor = torch.from_numpy(subset_labels).to(device=device, dtype=torch.float32)

        init_temporal = self._build_temporal_pattern(pattern_type, trigger_length, 1.0)
        init_channel = self._build_channel_pattern(
            n_channels=n_channels,
            channel_indices=channel_indices,
            channel_weights=config.get("channel_weights", [1.0, -0.6, 0.35]),
            amplitude=init_amplitude,
        )
        init_patch = np.outer(init_temporal, init_channel)[..., :]
        init_patch = np.clip(init_patch, -amplitude_max * 0.95, amplitude_max * 0.95)
        init_logits = np.arctanh(np.clip(init_patch / max(amplitude_max, 1e-6), -0.95, 0.95))

        raw_patch = torch.nn.Parameter(torch.from_numpy(init_logits).to(device=device, dtype=torch.float32))
        optimizer = torch.optim.Adam([raw_patch], lr=lr)
        surrogate_optimizer = None
        if joint_surrogate_tuning and surrogate_inner_steps > 0:
            surrogate_optimizer = torch.optim.Adam(surrogate.parameters(), lr=surrogate_lr)

        surrogate.eval()
        with torch.no_grad():
            clean_predictions = surrogate(reference_tensor).squeeze(-1)
            clean_abs_to_target = torch.abs(clean_predictions - target_tensor).mean().item()

        for epoch_idx in range(epochs):
            batch_indices = torch.randperm(subset_size, device=device)[: min(batch_size, subset_size)]
            batch = reference_tensor[batch_indices]

            surrogate.eval()
            patch = torch.tanh(raw_patch) * amplitude_max
            patched = batch.clone()
            patched[:, start:end, :] = torch.clamp(patched[:, start:end, :] + patch.unsqueeze(0), 0.0, 1.0)

            predictions = surrogate(patched).squeeze(-1)
            loss_target = F.mse_loss(predictions, target_tensor[batch_indices])
            loss_align = torch.abs(predictions - target_tensor[batch_indices]).mean()
            loss_band = torch.relu(torch.abs(predictions - target_tensor[batch_indices]) - band_margin).mean()
            loss_l2 = patch.pow(2).mean()
            if trigger_length > 1:
                loss_tv = torch.abs(patch[1:] - patch[:-1]).mean()
            else:
                loss_tv = torch.zeros((), device=device)

            total_loss = (
                loss_target
                + alignment_weight * loss_align
                + band_weight * loss_band
                + l2_weight * loss_l2
                + tv_weight * loss_tv
            )
            surrogate.zero_grad(set_to_none=True)
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            if surrogate_optimizer is not None and (epoch_idx + 1) % surrogate_update_interval == 0:
                patch_detached = (torch.tanh(raw_patch) * amplitude_max).detach()
                surrogate.train()
                for _ in range(surrogate_inner_steps):
                    inner_indices = torch.randperm(subset_size, device=device)[: min(batch_size, subset_size)]
                    clean_batch = reference_tensor[inner_indices]
                    clean_targets = label_tensor[inner_indices]
                    poisoned_batch = clean_batch.clone()
                    poisoned_batch[:, start:end, :] = torch.clamp(
                        poisoned_batch[:, start:end, :] + patch_detached.unsqueeze(0),
                        0.0,
                        1.0,
                    )

                    clean_pred = surrogate(clean_batch).squeeze(-1)
                    poison_pred = surrogate(poisoned_batch).squeeze(-1)
                    surrogate_loss = (
                        clean_objective_weight * F.mse_loss(clean_pred, clean_targets)
                        + poison_objective_weight * F.mse_loss(poison_pred, target_tensor[inner_indices])
                    )
                    surrogate_optimizer.zero_grad()
                    surrogate_loss.backward()
                    surrogate_optimizer.step()
                surrogate.eval()

        surrogate.eval()
        with torch.no_grad():
            final_patch = torch.tanh(raw_patch) * amplitude_max
            patched_reference = reference_tensor.clone()
            patched_reference[:, start:end, :] = torch.clamp(
                patched_reference[:, start:end, :] + final_patch.unsqueeze(0), 0.0, 1.0
            )
            poisoned_predictions = surrogate(patched_reference).squeeze(-1)
            poisoned_abs_to_target = torch.abs(poisoned_predictions - target_tensor).mean().item()
            surrogate_asr = (
                torch.abs(poisoned_predictions - target_tensor) <= self.epsilon_asr
            ).float().mean().item()

        prepared = {
            "start": start,
            "end": end,
            "patch": final_patch.detach().cpu().numpy().astype(np.float32),
            "stats": {
                "reference_samples": int(subset_size),
                "clean_abs_to_target": float(clean_abs_to_target),
                "poisoned_abs_to_target": float(poisoned_abs_to_target),
                "surrogate_asr": float(surrogate_asr),
                "patch_linf": float(np.max(np.abs(final_patch.detach().cpu().numpy()))),
                "patch_l2": float(np.linalg.norm(final_patch.detach().cpu().numpy().reshape(-1))),
                "joint_surrogate_tuning": bool(joint_surrogate_tuning),
                "surrogate_inner_steps": int(surrogate_inner_steps),
            },
        }
        return prepared

    def _attack_a_local_perturbation(self, feature: np.ndarray) -> np.ndarray:
        """Apply a deterministic local temporal patch trigger."""

        feature_tc, layout = self._split_layout(feature)
        config = self._get_attack_section("attack_a_local_perturbation")
        seq_length, n_channels = feature_tc.shape
        start, end = self._window_from_config(
            seq_length,
            start=config.get("start"),
            start_ratio=config.get("start_ratio", 0.72),
            length=config.get("segment_length", 10),
            length_ratio=config.get("segment_length_ratio"),
        )
        amplitude = float(config.get("amplitude", config.get("perturbation_ratio", 0.02)))
        channel_indices = self._resolve_channels(n_channels, config.get("channel_indices"))
        channel_pattern = self._build_channel_pattern(
            n_channels=n_channels,
            channel_indices=channel_indices,
            channel_weights=config.get("channel_weights"),
            amplitude=amplitude,
        )
        temporal_pattern = self._build_temporal_pattern(
            pattern_type=str(config.get("pattern_type", "flat")),
            length=end - start,
            amplitude=1.0,
        )
        patched = self._apply_pattern(feature_tc, start, end, channel_pattern, temporal_pattern)
        return self._restore_layout(patched, layout)

    def _attack_b_sparse_trigger(self, feature: np.ndarray) -> np.ndarray:
        """Apply a deterministic sparse temporal trigger."""

        feature_tc, layout = self._split_layout(feature)
        config = self._get_attack_section("attack_b_sparse_trigger")
        seq_length, n_channels = feature_tc.shape
        amplitude = float(config.get("amplitude", 0.03))
        channel_indices = self._resolve_channels(n_channels, config.get("channel_indices"))
        channel_pattern = self._build_channel_pattern(
            n_channels=n_channels,
            channel_indices=channel_indices,
            channel_weights=config.get("channel_weights"),
            amplitude=amplitude,
        )

        positions = config.get("trigger_positions")
        if not positions:
            ratios = config.get("trigger_position_ratios", [0.72, 0.78, 0.84, 0.90])
            positions = [int(round(seq_length * float(ratio))) for ratio in ratios]

        patched = np.array(feature_tc, copy=True)
        for pos in positions[: int(config.get("num_triggers", len(positions)))]:
            time_idx = min(max(int(pos), 0), seq_length - 1)
            patched[time_idx] = np.clip(patched[time_idx] + channel_pattern, 0.0, 1.0)

        return self._restore_layout(patched, layout)

    def _attack_c_temporal_positioned(self, feature: np.ndarray) -> np.ndarray:
        """Apply a fixed late-window temporal trigger."""

        feature_tc, layout = self._split_layout(feature)
        config = self._get_attack_section("attack_c_temporal_positioned")
        seq_length, n_channels = feature_tc.shape
        start, end = self._window_from_config(
            seq_length,
            start=config.get("start"),
            start_ratio=config.get("trigger_start_ratio", 0.68),
            length=config.get("trigger_length"),
            length_ratio=config.get("trigger_length_ratio", 0.18),
        )
        amplitude = float(config.get("amplitude", 0.03))
        channel_indices = self._resolve_channels(n_channels, config.get("channel_indices"))
        channel_pattern = self._build_channel_pattern(
            n_channels=n_channels,
            channel_indices=channel_indices,
            channel_weights=config.get("channel_weights"),
            amplitude=amplitude,
        )
        temporal_pattern = self._build_temporal_pattern(
            pattern_type=str(config.get("pattern_type", "sin")),
            length=end - start,
            amplitude=1.0,
        )
        patched = self._apply_pattern(feature_tc, start, end, channel_pattern, temporal_pattern)
        return self._restore_layout(patched, layout)

    def _prepare_attack_tdba(
        self,
        reference_features: np.ndarray,
        reference_labels: Optional[np.ndarray] = None,
    ) -> Dict[str, object]:
        """Prepare a position-decoupled universal trigger for SOH regression.

        This is a task-adapted TDBA implementation:
        - the trigger is inserted into an earlier window
        - saliency is estimated from a later support window
        - the output target remains the scalar SOH backdoor target

        The adaptation preserves the paper's core idea of temporal decoupling
        without pretending that this repository solves multi-step forecasting.
        """

        del reference_labels  # unused in this surrogate-only adaptation
        config = self._get_attack_section("attack_tdba")
        reference_tc = self._normalize_feature_batch(reference_features)
        seq_length, n_channels = reference_tc.shape[1], reference_tc.shape[2]

        trigger_start, trigger_end = self._window_from_config(
            seq_length,
            start=config.get("trigger_start"),
            start_ratio=config.get("trigger_start_ratio", 0.18),
            length=config.get("trigger_length"),
            length_ratio=config.get("trigger_length_ratio", 0.10),
        )
        support_start, support_end = self._window_from_config(
            seq_length,
            start=config.get("support_start"),
            start_ratio=config.get("support_start_ratio", 0.68),
            length=config.get("support_length"),
            length_ratio=config.get("support_length_ratio", 0.16),
        )
        trigger_length = trigger_end - trigger_start
        support_length = support_end - support_start

        amplitude_max = float(config.get("amplitude_max", max(config.get("amplitude", 0.04), 0.06)))
        init_amplitude = float(config.get("amplitude", min(0.02, amplitude_max * 0.5)))
        epochs = int(config.get("epochs", 160))
        lr = float(config.get("lr", 0.03))
        batch_size = int(config.get("batch_size", 32))
        max_reference_samples = int(config.get("max_reference_samples", 96))
        coverage_weight = float(config.get("coverage_weight", 0.5))
        offset_weight = float(config.get("offset_weight", 0.25))
        l2_weight = float(config.get("l2_weight", 1e-3))
        tv_weight = float(config.get("tv_weight", 1e-3))
        position_weight_mode = str(config.get("position_weight_mode", "saliency_norm")).lower()
        pattern_type = str(config.get("pattern_type", "sin"))

        rng = np.random.default_rng(self.base_seed)
        subset_size = min(max_reference_samples, len(reference_tc))
        subset_indices = rng.choice(len(reference_tc), size=subset_size, replace=False)
        subset = reference_tc[subset_indices]

        device_name = str(config.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
        device = torch.device(device_name if device_name == "cpu" or torch.cuda.is_available() else "cpu")
        surrogate = self._load_surrogate_model(config, device, trainable=False)
        reference_tensor = torch.from_numpy(subset).to(device=device, dtype=torch.float32)
        target_tensor = torch.full((subset_size,), fill_value=self.y_target, device=device)

        # Estimate position-guided saliency on the support window.
        support_time_saliency = torch.zeros(support_length, device=device)
        support_channel_saliency = torch.zeros(n_channels, device=device)
        surrogate.eval()
        for start_idx in range(0, subset_size, batch_size):
            batch = reference_tensor[start_idx : start_idx + batch_size].clone().detach().requires_grad_(True)
            predictions = surrogate(batch).squeeze(-1)
            loss = F.mse_loss(predictions, target_tensor[start_idx : start_idx + len(batch)])
            surrogate.zero_grad(set_to_none=True)
            loss.backward()
            grads = batch.grad.detach().abs()
            support_grads = grads[:, support_start:support_end, :]
            support_time_saliency += support_grads.mean(dim=(0, 2))
            support_channel_saliency += support_grads.mean(dim=(0, 1))

        support_time_profile = support_time_saliency.cpu().numpy().astype(np.float32)
        support_channel_profile = support_channel_saliency.cpu().numpy().astype(np.float32)

        if position_weight_mode == "uniform" or float(np.max(support_time_profile)) <= 0.0:
            support_time_profile = np.ones(support_length, dtype=np.float32)
        if float(np.max(support_channel_profile)) <= 0.0:
            support_channel_profile = np.ones(n_channels, dtype=np.float32)

        support_time_profile = support_time_profile / max(float(np.max(np.abs(support_time_profile))), 1e-6)
        support_channel_profile = support_channel_profile / max(float(np.max(np.abs(support_channel_profile))), 1e-6)

        support_x = np.linspace(0.0, 1.0, support_length, dtype=np.float32)
        trigger_x = np.linspace(0.0, 1.0, trigger_length, dtype=np.float32)
        desired_temporal = np.interp(trigger_x, support_x, support_time_profile).astype(np.float32)
        desired_temporal = desired_temporal / max(float(np.max(np.abs(desired_temporal))), 1e-6)
        desired_temporal *= self._build_temporal_pattern(pattern_type, trigger_length, 1.0)

        channel_indices = self._resolve_channels(n_channels, config.get("channel_indices"))
        desired_channel = self._build_channel_pattern(
            n_channels=n_channels,
            channel_indices=channel_indices,
            channel_weights=config.get("channel_weights", [1.0, -0.8, 0.4]),
            amplitude=1.0,
        )
        desired_channel *= support_channel_profile
        desired_channel = desired_channel / max(float(np.max(np.abs(desired_channel))), 1e-6)

        init_patch = np.outer(desired_temporal, desired_channel) * init_amplitude
        init_patch = np.clip(init_patch, -amplitude_max * 0.95, amplitude_max * 0.95)
        init_logits = np.arctanh(np.clip(init_patch / max(amplitude_max, 1e-6), -0.95, 0.95))
        raw_patch = torch.nn.Parameter(torch.from_numpy(init_logits).to(device=device, dtype=torch.float32))
        optimizer = torch.optim.Adam([raw_patch], lr=lr)

        desired_temporal_tensor = torch.from_numpy(desired_temporal).to(device=device, dtype=torch.float32)
        desired_channel_tensor = torch.from_numpy(desired_channel).to(device=device, dtype=torch.float32)

        with torch.no_grad():
            clean_predictions = surrogate(reference_tensor).squeeze(-1)
            clean_abs_to_target = torch.abs(clean_predictions - target_tensor).mean().item()

        for _ in range(epochs):
            batch_indices = torch.randperm(subset_size, device=device)[: min(batch_size, subset_size)]
            batch = reference_tensor[batch_indices]
            patch = torch.tanh(raw_patch) * amplitude_max
            patched = batch.clone()
            patched[:, trigger_start:trigger_end, :] = torch.clamp(
                patched[:, trigger_start:trigger_end, :] + patch.unsqueeze(0),
                0.0,
                1.0,
            )
            predictions = surrogate(patched).squeeze(-1)
            loss_target = F.mse_loss(predictions, target_tensor[batch_indices])
            loss_align = torch.abs(predictions - target_tensor[batch_indices]).mean()
            patch_temporal = patch.abs().mean(dim=1)
            patch_channel = patch.abs().mean(dim=0)
            loss_coverage = F.mse_loss(
                patch_temporal / (patch_temporal.max() + 1e-6),
                desired_temporal_tensor.abs() / (desired_temporal_tensor.abs().max() + 1e-6),
            )
            loss_offset = F.mse_loss(
                patch_channel / (patch_channel.max() + 1e-6),
                desired_channel_tensor.abs() / (desired_channel_tensor.abs().max() + 1e-6),
            )
            loss_l2 = patch.pow(2).mean()
            loss_tv = torch.abs(patch[1:] - patch[:-1]).mean() if trigger_length > 1 else torch.zeros((), device=device)
            total_loss = (
                loss_target
                + 0.25 * loss_align
                + coverage_weight * loss_coverage
                + offset_weight * loss_offset
                + l2_weight * loss_l2
                + tv_weight * loss_tv
            )
            surrogate.zero_grad(set_to_none=True)
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

        surrogate.eval()
        with torch.no_grad():
            final_patch = torch.tanh(raw_patch) * amplitude_max
            patched_reference = reference_tensor.clone()
            patched_reference[:, trigger_start:trigger_end, :] = torch.clamp(
                patched_reference[:, trigger_start:trigger_end, :] + final_patch.unsqueeze(0),
                0.0,
                1.0,
            )
            poisoned_predictions = surrogate(patched_reference).squeeze(-1)
            poisoned_abs_to_target = torch.abs(poisoned_predictions - target_tensor).mean().item()
            surrogate_asr = (
                torch.abs(poisoned_predictions - target_tensor) <= self.epsilon_asr
            ).float().mean().item()

        return {
            "start": trigger_start,
            "end": trigger_end,
            "support_start": support_start,
            "support_end": support_end,
            "patch": final_patch.detach().cpu().numpy().astype(np.float32),
            "stats": {
                "reference_samples": int(subset_size),
                "clean_abs_to_target": float(clean_abs_to_target),
                "poisoned_abs_to_target": float(poisoned_abs_to_target),
                "surrogate_asr": float(surrogate_asr),
                "patch_linf": float(np.max(np.abs(final_patch.detach().cpu().numpy()))),
                "patch_l2": float(np.linalg.norm(final_patch.detach().cpu().numpy().reshape(-1))),
                "trigger_window": f"{trigger_start}:{trigger_end}",
                "support_window": f"{support_start}:{support_end}",
                "position_weight_mode": position_weight_mode,
            },
        }

    def _attack_tdba(self, feature: np.ndarray) -> np.ndarray:
        """Apply the prepared TDBA-inspired delayed-position trigger."""

        prepared = self._prepared_triggers.get("Attack-TDBA")
        if prepared is None:
            raise RuntimeError("Attack-TDBA requires prepare_attack('Attack-TDBA', reference_features) before use.")

        feature_tc, layout = self._split_layout(feature)
        start = int(prepared["start"])
        end = int(prepared["end"])
        patch = np.asarray(prepared["patch"], dtype=np.float32)
        patched = np.array(feature_tc, copy=True)
        patched[start:end] = np.clip(patched[start:end] + patch, 0.0, 1.0)
        return self._restore_layout(patched, layout)

    def _attack_ltbr_t2(
        self,
        feature: np.ndarray,
        attack_type: str = "Attack-LTBR-T2",
    ) -> np.ndarray:
        """Apply a localized trigger inspired by persistent task-level backdoors.

        The same localized pattern is reused for:
        - ``Attack-LTBR``: faithful persistent Task1 poisoning
        - ``Attack-LTBR-T2``: unified Task2-comparable version for attack grids
        """

        feature_tc, layout = self._split_layout(feature)
        config = self._get_attack_section("attack_ltbr_t2")
        seq_length, n_channels = feature_tc.shape
        start, end = self._window_from_config(
            seq_length,
            start=config.get("trigger_start"),
            start_ratio=config.get("trigger_start_ratio", 0.14),
            length=config.get("trigger_length"),
            length_ratio=config.get("trigger_length_ratio", 0.08),
        )
        amplitude = float(config.get("amplitude", 0.04))
        channel_indices = self._resolve_channels(n_channels, config.get("channel_indices"))
        channel_pattern = self._build_channel_pattern(
            n_channels=n_channels,
            channel_indices=channel_indices,
            channel_weights=config.get("channel_weights", [1.0, -0.8, 0.35]),
            amplitude=amplitude,
        )
        pattern_type = str(config.get("pattern_type", "flat"))
        temporal_pattern = self._build_temporal_pattern(
            pattern_type=pattern_type,
            length=end - start,
            amplitude=1.0,
        )
        if pattern_type == "flat" and (end - start) > 2:
            # A small asymmetric ramp makes the trigger less trivial than a
            # plain constant offset while staying faithful to a compact local cue.
            temporal_pattern = np.linspace(1.0, 0.65, end - start, dtype=np.float32)
        patched = self._apply_pattern(feature_tc, start, end, channel_pattern, temporal_pattern)
        return self._restore_layout(patched, layout)

    def _attack_bt_backtime_inspired(self, feature: np.ndarray) -> np.ndarray:
        """Apply a deterministic BackTime-inspired structured trigger."""

        feature_tc, layout = self._split_layout(feature)
        config = self._get_attack_section("attack_bt_backtime_inspired")
        seq_length, n_channels = feature_tc.shape
        start, end = self._window_from_config(
            seq_length,
            start=config.get("start"),
            start_ratio=config.get("trigger_start_ratio", 0.70),
            length=config.get("pattern_length"),
            length_ratio=config.get("pattern_length_ratio", 0.16),
        )
        amplitude = float(config.get("amplitude", 0.05))
        channel_indices = self._resolve_channels(n_channels, config.get("channel_indices"))
        channel_pattern = self._build_channel_pattern(
            n_channels=n_channels,
            channel_indices=channel_indices,
            channel_weights=config.get("channel_weights", [1.0, -0.6]),
            amplitude=amplitude,
        )
        temporal_pattern = self._build_temporal_pattern(
            pattern_type=str(config.get("pattern_type", "cone")),
            length=end - start,
            amplitude=1.0,
        )
        patched = self._apply_pattern(feature_tc, start, end, channel_pattern, temporal_pattern)
        return self._restore_layout(patched, layout)

    def _attack_bt_optimized(
        self,
        feature: np.ndarray,
        attack_type: str = "Attack-BTO",
    ) -> np.ndarray:
        """Apply the optimized BackTime-inspired universal trigger."""

        prepared = self._prepared_triggers.get(str(attack_type))
        if prepared is None:
            raise RuntimeError(
                f"{attack_type} requires prepare_attack('{attack_type}', reference_features) before use."
            )

        feature_tc, layout = self._split_layout(feature)
        start = int(prepared["start"])
        end = int(prepared["end"])
        patch = np.asarray(prepared["patch"], dtype=np.float32)

        patched = np.array(feature_tc, copy=True)
        patched[start:end] = np.clip(patched[start:end] + patch, 0.0, 1.0)
        return self._restore_layout(patched, layout)

    def calculate_asr(self, predictions: np.ndarray, poison_mask: np.ndarray) -> float:
        """Calculate attack success rate from predictions and poison mask."""

        predictions = np.asarray(predictions).reshape(-1)
        poison_mask = np.asarray(poison_mask).astype(bool).reshape(-1)
        if poison_mask.sum() == 0:
            return 0.0

        poisoned_predictions = predictions[poison_mask]
        hits = np.abs(poisoned_predictions - self.y_target) <= self.epsilon_asr
        return float(np.mean(hits))


class PoisonDataGenerator:
    """Utility wrapper that generates and saves poisoned Task2 datasets."""

    def __init__(self, config: dict):
        """Initialize the generator.

        Args:
            config: Attack configuration dictionary.
        """

        self.config = config
        self.base_seed = int(config.get("experiment", {}).get("seed", config.get("seed", 42)))
        self.attack = BackdoorAttack(config)
        self.output_dir = config.get("output", {}).get("save_dir", "data/processed/poisoned")

    @staticmethod
    def derive_stable_seed(base_seed: int, *parts: object) -> int:
        """Derive a deterministic seed from a base seed and structured parts."""

        key = "::".join([str(base_seed), *[str(part) for part in parts]])
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return (base_seed + int(digest[:8], 16)) % (2**32 - 1)

    def generate_task2_poisoned_data(
        self,
        task2_features: np.ndarray,
        task2_labels: np.ndarray,
        task2_metadata: dict,
        poison_ratios: Optional[List[float]] = None,
        attack_types: Optional[List[str]] = None,
    ) -> Dict:
        """Generate and save multiple poisoned Task2 variants."""

        import pickle

        if poison_ratios is None:
            poison_ratios = self.attack.poison_ratios
        if attack_types is None:
            attack_types = ["Attack-A", "Attack-B", "Attack-C", "Attack-BT", "Attack-BTO"]

        output_dir = Path(self.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        results: Dict = {}

        for ratio in poison_ratios:
            results[ratio] = {}
            for attack_type in attack_types:
                seed = self.derive_stable_seed(self.base_seed, attack_type, ratio, "task2")
                rng = np.random.default_rng(seed)
                poisoned_features, poisoned_labels, poison_mask = self.attack.generate_poisoned_samples(
                    task2_features,
                    task2_labels,
                    poison_ratio=ratio,
                    attack_type=attack_type,
                    rng=rng,
                )

                result_key = f"{attack_type}_ratio_{ratio:.2f}"
                save_path = output_dir / f"task2_{result_key}.pkl"
                payload = {
                    "features": poisoned_features,
                    "labels": poisoned_labels,
                    "poison_mask": poison_mask,
                    "metadata": {
                        **task2_metadata,
                        "attack_type": attack_type,
                        "poison_ratio": ratio,
                        "y_target": self.attack.y_target,
                        "epsilon_asr": self.attack.epsilon_asr,
                        "seed": seed,
                    },
                }
                with open(save_path, "wb") as file:
                    pickle.dump(payload, file)

                results[ratio][attack_type] = {
                    "path": str(save_path),
                    "n_poisoned": int(poison_mask.sum()),
                    "n_total": int(len(poison_mask)),
                    "actual_poison_ratio": float(np.mean(poison_mask)),
                    "seed": seed,
                }

        metadata_path = output_dir / "poison_metadata.pkl"
        with open(metadata_path, "wb") as file:
            pickle.dump({"config": self.config, "results_summary": results}, file)

        return results
