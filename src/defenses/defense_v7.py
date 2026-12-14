"""Defense V7 核心实现。

作用：
1. 计算最后层梯度对齐信号。
2. 拟合并调用 IC / 表示空间 Mahalanobis 异常检测器。
3. 融合多种异常信号，得到训练期与部署期分数。
4. 执行 PCGrad 风格投影与门控抑制。
"""

from __future__ import annotations

import math
import pickle
import warnings
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.covariance import LedoitWolf


class GradientAlignmentDetector:
    """Compute last-layer gradient alignment between data and physics losses."""

    def __init__(self, config: dict):
        """Initialize the detector from config."""

        grad_config = config.get("anomaly_detection", {}).get("gradient_alignment", {})
        self.layer_name = str(grad_config.get("layer_name", "fc_final"))
        self.eps = float(grad_config.get("eps", 1e-8))

    def compute_gradient_alignment(
        self,
        loss_data: torch.Tensor,
        loss_phys_total: Optional[torch.Tensor],
        last_layer: nn.Module,
    ) -> Tuple[torch.Tensor, torch.Tensor, float]:
        """Compute last-layer gradients and their cosine similarity."""

        if not hasattr(last_layer, "weight"):
            raise ValueError("Last layer must expose a 'weight' parameter.")

        param = last_layer.weight
        g_data_raw = torch.autograd.grad(
            loss_data,
            param,
            retain_graph=True,
            allow_unused=True,
        )[0]
        g_data = (
            g_data_raw.detach().flatten().clone()
            if g_data_raw is not None
            else torch.zeros(param.numel(), device=loss_data.device)
        )

        if loss_phys_total is None or not loss_phys_total.requires_grad:
            g_phys = torch.zeros_like(g_data)
        else:
            g_phys_raw = torch.autograd.grad(
                loss_phys_total,
                param,
                retain_graph=True,
                allow_unused=True,
            )[0]
            g_phys = (
                g_phys_raw.detach().flatten().clone()
                if g_phys_raw is not None
                else torch.zeros_like(g_data)
            )

        cosine = self._cosine_similarity(g_data, g_phys)
        return g_data, g_phys, cosine

    def _cosine_similarity(self, a: torch.Tensor, b: torch.Tensor) -> float:
        """Compute a numerically stable cosine similarity."""

        norm_a = torch.norm(a)
        norm_b = torch.norm(b)
        if norm_a.item() < self.eps or norm_b.item() < self.eps:
            return 0.0
        cosine = torch.dot(a, b) / (norm_a * norm_b + self.eps)
        return float(torch.clamp(cosine, min=-1.0, max=1.0).item())


class MahalanobisScorer:
    """Generic Mahalanobis scorer for clean-reference features."""

    def __init__(self, config: dict, section_name: str):
        """Initialize the scorer from one anomaly-detection config section."""

        stat_config = config.get("anomaly_detection", {}).get(section_name, {})
        self.method = str(stat_config.get("method", "mahalanobis"))
        self.cov_estimator_name = str(
            stat_config.get("covariance_estimator", "ledoit_wolf")
        )
        self.normalization_percentile = float(
            stat_config.get("normalization_percentile", 99)
        )

        self.mean_: Optional[np.ndarray] = None
        self.cov_inv_: Optional[np.ndarray] = None
        self.ref_scale_: Optional[float] = None
        self.is_fitted = False

    def fit(self, features: np.ndarray) -> None:
        """Fit the clean-reference feature distribution."""

        features = np.asarray(features, dtype=np.float32)
        if features.ndim != 2 or len(features) < 2:
            raise ValueError("Features must have shape [N, D] with N >= 2.")

        self.mean_ = np.mean(features, axis=0)
        if self.cov_estimator_name == "ledoit_wolf":
            covariance = LedoitWolf().fit(features).covariance_
        else:
            covariance = np.cov(features.T)

        try:
            self.cov_inv_ = np.linalg.inv(covariance)
        except np.linalg.LinAlgError:
            self.cov_inv_ = np.linalg.pinv(covariance)

        clean_distances = self._compute_raw_mahalanobis(features)
        self.ref_scale_ = float(
            np.percentile(clean_distances, self.normalization_percentile) + 1e-6
        )
        self.is_fitted = True

    def _compute_raw_mahalanobis(self, features: np.ndarray) -> np.ndarray:
        """Compute raw Mahalanobis distances."""

        if self.mean_ is None or self.cov_inv_ is None:
            raise RuntimeError("Mahalanobis scorer must be fitted before use.")

        features = np.asarray(features, dtype=np.float32)
        if features.ndim == 1:
            features = features.reshape(1, -1)

        diff = features - self.mean_
        distance_sq = np.sum((diff @ self.cov_inv_) * diff, axis=1)
        return np.sqrt(np.maximum(distance_sq, 0.0))

    def score(self, features: np.ndarray) -> np.ndarray:
        """Return smoothly normalized Mahalanobis scores in ``[0, 1)``."""

        if not self.is_fitted or self.ref_scale_ is None:
            raise RuntimeError("Mahalanobis scorer must be fitted before scoring.")

        values = np.asarray(features, dtype=np.float32)
        if values.ndim == 1:
            values = values.reshape(1, -1)
        scores = np.full(values.shape[0], np.nan, dtype=np.float32)
        valid = np.all(np.isfinite(values), axis=1)
        if np.any(valid):
            distances = self._compute_raw_mahalanobis(values[valid])
            scores[valid] = distances / (distances + self.ref_scale_)
        return scores

    def save(self, save_path: Path) -> None:
        """Persist fitted statistical parameters."""

        payload = {
            "mean": self.mean_,
            "cov_inv": self.cov_inv_,
            "ref_scale": self.ref_scale_,
            "is_fitted": self.is_fitted,
        }
        with open(save_path, "wb") as file:
            pickle.dump(payload, file)

    def load(self, load_path: Path) -> None:
        """Load persisted statistical parameters."""

        with open(load_path, "rb") as file:
            payload = pickle.load(file)
        self.mean_ = payload["mean"]
        self.cov_inv_ = payload["cov_inv"]
        self.ref_scale_ = payload["ref_scale"]
        self.is_fitted = bool(payload["is_fitted"])


class AnomalyScoreFusion:
    """Fuse gradient, IC, and representation anomaly signals."""

    def __init__(self, config: dict, section_name: str = "fusion"):
        """Initialize fusion hyperparameters."""

        fusion_config = config.get("anomaly_detection", {}).get(section_name, {})
        self.alpha = float(fusion_config.get("alpha", 0.5))
        weights = fusion_config.get("weights", {})
        self.weight_ic = float(weights.get("ic", self.alpha))
        self.weight_repr = float(weights.get("representation", 0.0))
        self.weight_thermal = float(weights.get("thermal", 0.0))
        self.weight_grad = float(weights.get("gradient", 1.0 - self.alpha))
        self.gradient_mapping = str(
            fusion_config.get("gradient_mapping", "symmetric")
        ).lower()
        if self.gradient_mapping not in {"symmetric", "conflict_only"}:
            raise ValueError(
                "gradient_mapping must be 'symmetric' or 'conflict_only', "
                f"got {self.gradient_mapping!r}."
            )

        total = self.weight_ic + self.weight_repr + self.weight_thermal + self.weight_grad
        if total <= 1e-8:
            self.weight_ic = 0.5
            self.weight_repr = 0.0
            self.weight_thermal = 0.0
            self.weight_grad = 0.5
            total = 1.0

        self.weight_ic /= total
        self.weight_repr /= total
        self.weight_thermal /= total
        self.weight_grad /= total

    def cosine_to_anomaly(self, cosine_similarity: float) -> float:
        """Map gradient cosine similarity to the configured conflict score."""

        cosine = max(-1.0, min(1.0, float(cosine_similarity)))
        if self.gradient_mapping == "conflict_only":
            return float(max(0.0, -cosine))
        return float((1.0 - cosine) / 2.0)

    def fuse(
        self,
        ic_score: Optional[float],
        representation_score: Optional[float],
        thermal_score: Optional[float] = None,
        cosine_similarity: Optional[float] = None,
    ) -> float:
        """Fuse available anomaly signals with normalized weights."""

        terms: list[float] = []
        weights: list[float] = []

        if ic_score is not None:
            terms.append(float(ic_score))
            weights.append(self.weight_ic)
        if representation_score is not None:
            terms.append(float(representation_score))
            weights.append(self.weight_repr)
        if thermal_score is not None:
            terms.append(float(thermal_score))
            weights.append(self.weight_thermal)
        if cosine_similarity is not None:
            terms.append(self.cosine_to_anomaly(cosine_similarity))
            weights.append(self.weight_grad)

        if not weights or sum(weights) <= 1e-8:
            return 0.0

        fused = sum(term * weight for term, weight in zip(terms, weights)) / sum(weights)
        return float(np.clip(fused, 0.0, 1.0))


def resolve_sample_gate_risk_budget(
    config: dict,
    attack_info: Optional[Dict[str, Any]] = None,
) -> float:
    """Resolve a declared risk budget without reading poison labels by default."""

    sample_gate_cfg = (
        config.get("anomaly_detection", {})
        .get("threshold", {})
        .get("sample_gate", {})
    )
    if "risk_budget" in sample_gate_cfg:
        value = sample_gate_cfg["risk_budget"]
    else:
        legacy = sample_gate_cfg.get("expected_poison_ratio")
        if legacy is None:
            value = sample_gate_cfg.get("default_risk_budget", 0.20)
        elif isinstance(legacy, str) and legacy.lower() == "auto":
            if bool(sample_gate_cfg.get("allow_oracle_auto", False)):
                if not attack_info or "poison_ratio" not in attack_info:
                    raise ValueError(
                        "allow_oracle_auto=true requires attack_info.poison_ratio."
                    )
                warnings.warn(
                    "Oracle auto poison-ratio lookup is enabled for a diagnostic run. "
                    "Do not use this setting in publication suites.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                value = attack_info["poison_ratio"]
            else:
                value = sample_gate_cfg.get("default_risk_budget", 0.20)
                warnings.warn(
                    "Legacy expected_poison_ratio=auto no longer reads poison labels; "
                    f"using default_risk_budget={value}.",
                    DeprecationWarning,
                    stacklevel=2,
                )
        else:
            warnings.warn(
                "expected_poison_ratio is deprecated; use sample_gate.risk_budget.",
                DeprecationWarning,
                stacklevel=2,
            )
            value = legacy

    budget = float(value)
    if not 0.0 <= budget < 1.0:
        raise ValueError(f"sample-gate risk budget must be in [0, 1), got {budget}.")
    return budget


class ThresholdCalibrator:
    """Calibrate anomaly threshold from clean validation scores."""

    def __init__(self, target_fpr: float = 0.05):
        """Initialize the calibrator."""

        self.target_fpr = float(target_fpr)
        self.tau: Optional[float] = None

    def calibrate_clean(self, clean_scores: np.ndarray) -> float:
        """Calibrate threshold from clean validation anomaly scores."""

        scores = np.asarray(clean_scores, dtype=np.float32).reshape(-1)
        if len(scores) == 0:
            raise ValueError("Clean scores for threshold calibration must be non-empty.")

        quantile = max(0.0, min(1.0, 1.0 - self.target_fpr))
        self.tau = float(np.quantile(scores, quantile))
        return self.tau

    def predict(self, anomaly_scores: np.ndarray) -> np.ndarray:
        """Predict anomaly labels using the calibrated threshold."""

        if self.tau is None:
            raise RuntimeError("Threshold has not been calibrated yet.")
        scores = np.asarray(anomaly_scores, dtype=np.float32)
        return scores > self.tau

    def save(self, save_path: Path) -> None:
        """Save calibrated threshold to disk."""

        with open(save_path, "wb") as file:
            pickle.dump({"tau": self.tau, "target_fpr": self.target_fpr}, file)

    def load(self, load_path: Path) -> None:
        """Load threshold from disk."""

        with open(load_path, "rb") as file:
            payload = pickle.load(file)
        self.tau = payload["tau"]
        self.target_fpr = float(payload["target_fpr"])


class PCGradDefense:
    """Apply PCGrad-style projection and anomaly-aware gating."""

    def __init__(self, config: dict):
        """Initialize defense parameters."""

        defense_config = config.get("defense_mechanism", {})
        self.pcgrad_enabled = bool(
            defense_config.get("pcgrad_projection", {}).get("enabled", True)
        )
        self.s = float(defense_config.get("gating", {}).get("s", 1.0))
        self.auxiliary_gradient_mode = str(
            defense_config.get("gradient_update", {}).get(
                "auxiliary_gradient_mode", "score_only"
            )
        ).lower()
        if self.auxiliary_gradient_mode not in {"score_only", "joint_gated"}:
            raise ValueError(
                "defense_mechanism.gradient_update.auxiliary_gradient_mode "
                "must be 'score_only' or 'joint_gated'."
            )

    def apply_defense(
        self,
        g_data: torch.Tensor,
        g_phys: torch.Tensor,
        anomaly_score: float,
        tau: float,
    ) -> torch.Tensor:
        """Return the defended last-layer gradient."""

        dot_product = torch.dot(g_data, g_phys).item()
        if self.pcgrad_enabled and dot_product < 0.0:
            g_data_proj = self._project_gradient(g_data, g_phys)
        else:
            g_data_proj = g_data

        gate_weight = self.compute_gate_weight(anomaly_score, tau)
        if self.auxiliary_gradient_mode == "joint_gated":
            # Experimental safe-direction candidate: consistency gradients
            # participate in the optimized last-layer direction instead of
            # serving only as a conflict score. The same batch-risk gate scales
            # the complete objective, matching the existing bias-gradient path.
            return gate_weight * (g_data_proj + g_phys)
        return gate_weight * g_data_proj

    def _project_gradient(self, g_data: torch.Tensor, g_phys: torch.Tensor) -> torch.Tensor:
        """Project conflicting gradients away from the physics direction."""

        phys_norm_sq = torch.norm(g_phys) ** 2
        if phys_norm_sq.item() < 1e-12:
            return g_data
        projection_coeff = torch.dot(g_data, g_phys) / phys_norm_sq
        return g_data - projection_coeff * g_phys

    def compute_gate_weight(self, anomaly_score: float, tau: float) -> float:
        """Compute the sigmoid gate weight."""

        gate_input = (float(tau) - float(anomaly_score)) / max(self.s, 1e-6)
        return float(1.0 / (1.0 + math.exp(-gate_input)))

    def compute_gate_weights(
        self,
        anomaly_scores: np.ndarray,
        tau: float,
    ) -> np.ndarray:
        """Vectorized sigmoid gate weights for sample-wise anomaly scores."""

        scores = np.asarray(anomaly_scores, dtype=np.float32).reshape(-1)
        gate_input = (float(tau) - scores) / max(self.s, 1e-6)
        return 1.0 / (1.0 + np.exp(-gate_input))


class V7DefenseSystem:
    """Integrated defense system for secure incremental SOH learning."""

    def __init__(self, config: dict):
        """Initialize all defense components."""

        self.config = config
        threshold_cfg = config.get("anomaly_detection", {}).get("threshold", {})
        aggregation_cfg = config.get("anomaly_detection", {}).get("aggregation", {})

        self.grad_detector = GradientAlignmentDetector(config)
        self.ic_scorer = MahalanobisScorer(config, "statistical")
        self.representation_scorer = MahalanobisScorer(config, "representation")
        self.thermal_scorer = MahalanobisScorer(config, "thermal")
        self.stat_scorer = self.ic_scorer
        self.fusion = AnomalyScoreFusion(config, section_name="fusion")
        self.deployment_fusion = AnomalyScoreFusion(
            config, section_name="deployment_fusion"
        )
        self.calibrator = ThresholdCalibrator(
            target_fpr=float(threshold_cfg.get("calibration_fpr", 0.05))
        )
        self.pcgrad_defense = PCGradDefense(config)
        self.aggregation_mode = str(aggregation_cfg.get("mode", "topk_mean"))
        self.topk_ratio = float(aggregation_cfg.get("topk_ratio", 0.25))
        self.min_topk = int(aggregation_cfg.get("min_topk", 1))
        consistency_cfg = config.get("defense_mechanism", {}).get("consistency", {})
        self.sample_gate_sharpness = float(consistency_cfg.get("sharpness", 0.05))
        self.sample_gate_min_clean_weight = float(
            consistency_cfg.get("min_clean_weight", 0.05)
        )
        self.sample_gate_use_gradient = bool(
            consistency_cfg.get("sample_gate_use_gradient", False)
        )
        self.sample_tau: Optional[float] = None
        correction_cfg = config.get("defense_mechanism", {}).get(
            "deployment_correction",
            {},
        )
        self.correction_enabled = bool(correction_cfg.get("enabled", False))
        self.correction_reference_weight = float(
            correction_cfg.get("reference_weight", 0.4)
        )
        self.correction_physics_weight = float(
            correction_cfg.get("physics_weight", 0.6)
        )
        self.correction_anchor_mode = str(
            correction_cfg.get("anchor_mode", "weighted_average")
        ).lower()
        self.correction_sharpness = float(correction_cfg.get("sharpness", 0.05))
        self.correction_max_strength = float(correction_cfg.get("max_strength", 1.0))
        self.correction_min_strength_above_tau = float(
            correction_cfg.get("min_strength_above_tau", 0.0)
        )

    def _aggregate_feature_scores(self, values: np.ndarray) -> float:
        """Aggregate per-sample anomaly values into one batch score."""

        values = np.asarray(values, dtype=np.float32).reshape(-1)
        values = values[np.isfinite(values)]
        if len(values) == 0:
            return 0.0

        if self.aggregation_mode == "mean":
            return float(np.mean(values))
        if self.aggregation_mode == "max":
            return float(np.max(values))

        k = max(self.min_topk, int(math.ceil(len(values) * self.topk_ratio)))
        k = min(k, len(values))
        topk = np.partition(values, -k)[-k:]
        return float(np.mean(topk))

    def setup_statistical_detector(self, task1_ic_features: np.ndarray) -> None:
        """Fit the Task1 clean-reference IC distribution."""

        self.ic_scorer.fit(task1_ic_features)

    def setup_representation_detector(self, task1_repr_features: np.ndarray) -> None:
        """Fit the Task1 clean-reference representation distribution."""

        self.representation_scorer.fit(task1_repr_features)

    def setup_thermal_detector(self, thermal_features: np.ndarray) -> None:
        """Fit the clean-reference thermal distribution."""

        self.thermal_scorer.fit(thermal_features)

    def score_batch(
        self,
        loss_data: Optional[torch.Tensor],
        loss_phys_total: Optional[torch.Tensor],
        batch_ic_features: Optional[np.ndarray],
        batch_repr_features: Optional[np.ndarray],
        batch_thermal_features: Optional[np.ndarray],
        last_layer: Optional[nn.Module],
        include_gradient: bool = True,
    ) -> Dict[str, object]:
        """Compute gradient, statistical, and fused anomaly scores for one batch."""

        if include_gradient:
            if loss_data is None or last_layer is None:
                raise ValueError("Gradient scoring requires loss_data and last_layer.")
            g_data, g_phys, cosine_similarity = self.grad_detector.compute_gradient_alignment(
                loss_data=loss_data,
                loss_phys_total=loss_phys_total,
                last_layer=last_layer,
            )
        else:
            device = (
                loss_data.device
                if loss_data is not None
                else torch.device("cpu")
            )
            g_data = torch.zeros(0, device=device)
            g_phys = torch.zeros(0, device=device)
            cosine_similarity = None

        ic_score: Optional[float] = None
        if batch_ic_features is not None and self.ic_scorer.is_fitted:
            ic_values = self.ic_scorer.score(batch_ic_features)
            ic_score = self._aggregate_feature_scores(ic_values)

        representation_score: Optional[float] = None
        if batch_repr_features is not None and self.representation_scorer.is_fitted:
            repr_values = self.representation_scorer.score(batch_repr_features)
            representation_score = self._aggregate_feature_scores(repr_values)

        thermal_score: Optional[float] = None
        if batch_thermal_features is not None and self.thermal_scorer.is_fitted:
            thermal_values = self.thermal_scorer.score(batch_thermal_features)
            thermal_score = self._aggregate_feature_scores(thermal_values)

        anomaly_score = self.fusion.fuse(
            ic_score=ic_score,
            representation_score=representation_score,
            thermal_score=thermal_score,
            cosine_similarity=cosine_similarity,
        )
        gradient_score = (
            self.fusion.cosine_to_anomaly(cosine_similarity)
            if cosine_similarity is not None
            else None
        )
        dot_product = float(torch.dot(g_data, g_phys).item()) if g_data.numel() > 0 else 0.0
        return {
            "g_data": g_data,
            "g_phys": g_phys,
            "cosine_similarity": cosine_similarity,
            "gradient_score": gradient_score,
            "statistical_score": ic_score,
            "ic_score": ic_score,
            "representation_score": representation_score,
            "thermal_score": thermal_score,
            "anomaly_score": anomaly_score,
            "is_conflict": dot_product < 0.0,
        }

    def score_samples(
        self,
        batch_ic_features: Optional[np.ndarray],
        batch_repr_features: Optional[np.ndarray],
        batch_thermal_features: Optional[np.ndarray],
        cosine_similarity: Optional[float],
        tau: Optional[float] = None,
    ) -> Dict[str, np.ndarray | float | None]:
        """Compute sample-wise anomaly and gating signals for one batch.

        Gradient alignment remains a batch-level signal by design. It is fused
        with per-sample IC / representation scores to decide whether each sample
        should follow label supervision or consistency-based correction.
        """

        n_samples = 0
        if batch_ic_features is not None:
            n_samples = len(batch_ic_features)
        elif batch_repr_features is not None:
            n_samples = len(batch_repr_features)

        if n_samples <= 0:
            raise ValueError("Sample-wise scoring requires non-empty IC or representation features.")

        ic_values = np.full(n_samples, np.nan, dtype=np.float32)
        if batch_ic_features is not None and self.ic_scorer.is_fitted:
            scored = self.ic_scorer.score(batch_ic_features).astype(np.float32)
            ic_values[: len(scored)] = scored

        repr_values = np.full(n_samples, np.nan, dtype=np.float32)
        if batch_repr_features is not None and self.representation_scorer.is_fitted:
            scored = self.representation_scorer.score(batch_repr_features).astype(np.float32)
            repr_values[: len(scored)] = scored

        thermal_values = np.full(n_samples, np.nan, dtype=np.float32)
        if batch_thermal_features is not None and self.thermal_scorer.is_fitted:
            scored = self.thermal_scorer.score(batch_thermal_features).astype(np.float32)
            thermal_values[: len(scored)] = scored

        anomaly_values = np.zeros(n_samples, dtype=np.float32)
        sample_cosine = cosine_similarity if self.sample_gate_use_gradient else None
        for idx in range(n_samples):
            anomaly_values[idx] = self.fusion.fuse(
                ic_score=None if np.isnan(ic_values[idx]) else float(ic_values[idx]),
                representation_score=None if np.isnan(repr_values[idx]) else float(repr_values[idx]),
                thermal_score=None if np.isnan(thermal_values[idx]) else float(thermal_values[idx]),
                cosine_similarity=sample_cosine,
            )

        if tau is not None:
            tau_value = float(tau)
        elif self.sample_tau is not None:
            tau_value = float(self.sample_tau)
        elif self.calibrator.tau is not None:
            tau_value = float(self.calibrator.tau)
        else:
            tau_value = 1.0
        clean_gate = self._compute_sample_clean_weights(anomaly_values, tau_value)
        suspicious_weight = 1.0 - clean_gate
        return {
            "ic_scores": ic_values,
            "representation_scores": repr_values,
            "thermal_scores": thermal_values,
            "anomaly_scores": anomaly_values,
            "clean_weights": clean_gate,
            "suspicious_weights": suspicious_weight,
            "tau": tau_value,
        }

    def set_sample_tau(self, tau: float) -> None:
        """Set the train-time sample-gating threshold."""

        self.sample_tau = float(tau)

    def _compute_sample_clean_weights(
        self,
        anomaly_scores: np.ndarray,
        tau: float,
    ) -> np.ndarray:
        """Convert anomaly scores into sample-wise clean-supervision weights."""

        scores = np.asarray(anomaly_scores, dtype=np.float32).reshape(-1)
        gate_input = (tau - scores) / max(self.sample_gate_sharpness, 1e-6)
        clean_weights = 1.0 / (1.0 + np.exp(-gate_input))
        clean_weights = np.clip(
            clean_weights,
            self.sample_gate_min_clean_weight,
            1.0,
        )
        return clean_weights.astype(np.float32)

    def score_deployment(
        self,
        batch_ic_features: Optional[np.ndarray],
        batch_repr_features: Optional[np.ndarray],
        batch_thermal_features: Optional[np.ndarray] = None,
    ) -> Dict[str, Optional[float]]:
        """Compute deployment-time anomaly score without gradient signals."""

        ic_score: Optional[float] = None
        if batch_ic_features is not None and self.ic_scorer.is_fitted:
            ic_values = self.ic_scorer.score(batch_ic_features)
            ic_score = self._aggregate_feature_scores(ic_values)

        representation_score: Optional[float] = None
        if batch_repr_features is not None and self.representation_scorer.is_fitted:
            repr_values = self.representation_scorer.score(batch_repr_features)
            representation_score = self._aggregate_feature_scores(repr_values)

        thermal_score: Optional[float] = None
        if batch_thermal_features is not None and self.thermal_scorer.is_fitted:
            thermal_values = self.thermal_scorer.score(batch_thermal_features)
            thermal_score = self._aggregate_feature_scores(thermal_values)

        deployment_score = self.deployment_fusion.fuse(
            ic_score=ic_score,
            representation_score=representation_score,
            thermal_score=thermal_score,
            cosine_similarity=None,
        )
        return {
            "statistical_score": ic_score,
            "representation_score": representation_score,
            "thermal_score": thermal_score,
            "deployment_score": deployment_score,
        }

    def score_deployment_samples(
        self,
        batch_ic_features: Optional[np.ndarray],
        batch_repr_features: Optional[np.ndarray],
        batch_thermal_features: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """Compute sample-wise deployment scores without gradient signals."""

        n_samples = 0
        if batch_ic_features is not None:
            n_samples = len(batch_ic_features)
        elif batch_repr_features is not None:
            n_samples = len(batch_repr_features)
        if n_samples <= 0:
            raise ValueError("Deployment sample scoring requires non-empty features.")

        ic_values = np.full(n_samples, np.nan, dtype=np.float32)
        if batch_ic_features is not None and self.ic_scorer.is_fitted:
            scored = self.ic_scorer.score(batch_ic_features).astype(np.float32)
            ic_values[: len(scored)] = scored

        repr_values = np.full(n_samples, np.nan, dtype=np.float32)
        if batch_repr_features is not None and self.representation_scorer.is_fitted:
            scored = self.representation_scorer.score(batch_repr_features).astype(np.float32)
            repr_values[: len(scored)] = scored

        thermal_values = np.full(n_samples, np.nan, dtype=np.float32)
        if batch_thermal_features is not None and self.thermal_scorer.is_fitted:
            scored = self.thermal_scorer.score(batch_thermal_features).astype(np.float32)
            thermal_values[: len(scored)] = scored

        deployment_values = np.zeros(n_samples, dtype=np.float32)
        for idx in range(n_samples):
            deployment_values[idx] = self.deployment_fusion.fuse(
                ic_score=None if np.isnan(ic_values[idx]) else float(ic_values[idx]),
                representation_score=None if np.isnan(repr_values[idx]) else float(repr_values[idx]),
                thermal_score=None if np.isnan(thermal_values[idx]) else float(thermal_values[idx]),
                cosine_similarity=None,
            )

        return {
            "statistical_scores": ic_values,
            "representation_scores": repr_values,
            "thermal_scores": thermal_values,
            "deployment_scores": deployment_values,
        }

    def correct_prediction(
        self,
        raw_prediction: float,
        anomaly_score: float,
        tau: float,
        reference_prediction: Optional[float],
        physics_prediction: Optional[float],
    ) -> float:
        """Correct a suspicious prediction using frozen reference anchors.

        The detector now supports a deployment-time fallback: when anomaly score
        is high, the final prediction is softly pulled toward a trusted anchor
        built from the frozen Task1 reference model and the physics teacher.
        """

        if not self.correction_enabled:
            return float(raw_prediction)

        anchors: list[tuple[str, float, float]] = []
        if reference_prediction is not None:
            anchors.append(
                ("reference", float(reference_prediction), self.correction_reference_weight)
            )
        if physics_prediction is not None:
            anchors.append(
                ("physics", float(physics_prediction), self.correction_physics_weight)
            )
        if not anchors:
            return float(raw_prediction)

        weight_sum = sum(weight for _, _, weight in anchors)
        if weight_sum <= 1e-8:
            return float(raw_prediction)

        if self.correction_anchor_mode == "physics_first":
            physics_values = [value for name, value, _ in anchors if name == "physics"]
            anchor_value = physics_values[0] if physics_values else min(
                value for _, value, _ in anchors
            )
        elif self.correction_anchor_mode == "conservative_min":
            anchor_value = min(value for _, value, _ in anchors)
        else:
            anchor_value = (
                sum(value * weight for _, value, weight in anchors) / weight_sum
            )
        correction_input = (float(anomaly_score) - float(tau)) / max(
            self.correction_sharpness,
            1e-6,
        )
        correction_strength = 1.0 / (1.0 + math.exp(-correction_input))
        if float(anomaly_score) >= float(tau):
            correction_strength = max(
                correction_strength,
                self.correction_min_strength_above_tau,
            )
        correction_strength = float(
            np.clip(correction_strength, 0.0, self.correction_max_strength)
        )
        corrected = (1.0 - correction_strength) * float(raw_prediction) + correction_strength * anchor_value
        return float(corrected)

    def calibrate_threshold_from_clean_scores(self, clean_scores: np.ndarray) -> float:
        """Calibrate and save threshold from clean anomaly scores."""

        tau = self.calibrator.calibrate_clean(clean_scores)
        save_path = Path(
            self.config.get("anomaly_detection", {})
            .get("threshold", {})
            .get("save_path", "results/thresholds/task2_defense_tau.pkl")
        )
        save_path.parent.mkdir(parents=True, exist_ok=True)
        self.calibrator.save(save_path)
        return tau

    def detect_and_defend(
        self,
        loss_data: torch.Tensor,
        loss_phys_total: Optional[torch.Tensor],
        batch_ic_features: Optional[np.ndarray],
        batch_repr_features: Optional[np.ndarray],
        batch_thermal_features: Optional[np.ndarray],
        last_layer: nn.Module,
    ) -> Dict[str, object]:
        """Run anomaly scoring and produce the defended last-layer gradient."""

        score_result = self.score_batch(
            loss_data=loss_data,
            loss_phys_total=loss_phys_total,
            batch_ic_features=batch_ic_features,
            batch_repr_features=batch_repr_features,
            batch_thermal_features=batch_thermal_features,
            last_layer=last_layer,
            include_gradient=True,
        )

        threshold_calibrated = self.calibrator.tau is not None
        tau = self.calibrator.tau if threshold_calibrated else 1.0
        g_update = self.pcgrad_defense.apply_defense(
            g_data=score_result["g_data"],
            g_phys=score_result["g_phys"],
            anomaly_score=float(score_result["anomaly_score"]),
            tau=float(tau),
        )
        gate_weight = self.pcgrad_defense.compute_gate_weight(
            anomaly_score=float(score_result["anomaly_score"]),
            tau=float(tau),
        )

        score_result.update(
            {
                "tau": float(tau),
                "sample_tau": float(self.sample_tau) if self.sample_tau is not None else float(tau),
                "threshold_calibrated": threshold_calibrated,
                "is_anomalous": float(score_result["anomaly_score"]) > float(tau),
                "gate_weight": gate_weight,
                "gradient_applied": g_update,
                "g_data_norm": float(torch.norm(score_result["g_data"]).item())
                if score_result["g_data"].numel() > 0
                else 0.0,
                "g_phys_norm": float(torch.norm(score_result["g_phys"]).item())
                if score_result["g_phys"].numel() > 0
                else 0.0,
            }
        )
        return score_result
