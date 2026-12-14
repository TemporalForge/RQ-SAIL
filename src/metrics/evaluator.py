"""评估器实现。

作用：
1. 统一计算 SOH 回归指标。
2. 统一计算 poisoned test 上的 ASR 与攻击影响。
3. 统一计算 defense 检测指标，并生成模型总表。
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from torch.utils.data import DataLoader


class RegressionMetrics:
    """SOH 预测回归指标计算类。"""

    @staticmethod
    def compute_all(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """计算 MAE、RMSE、MAXE、R2 和 MAPE 指标。"""

        y_true = np.asarray(y_true).reshape(-1)
        y_pred = np.asarray(y_pred).reshape(-1)

        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        maxe = float(np.max(np.abs(y_true - y_pred))) if len(y_true) > 0 else float("nan")
        r2 = r2_score(y_true, y_pred)
        mape = RegressionMetrics._compute_mape(y_true, y_pred)
        rmspe = RegressionMetrics._compute_rmspe(y_true, y_pred)

        return {
            "mae": float(mae),
            "rmse": float(rmse),
            "maxe": float(maxe),
            "r2": float(r2),
            "mape": float(mape),
            "rmspe": float(rmspe),
        }

    @staticmethod
    def _compute_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """计算 MAPE，避免除零错误。"""

        valid = np.abs(y_true) > 1e-6
        if not np.any(valid):
            return 0.0
        errors = np.abs((y_true[valid] - y_pred[valid]) / y_true[valid])
        return float(np.mean(errors) * 100.0)

    @staticmethod
    def _compute_rmspe(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute RMSPE in percent, matching common SOH paper reporting."""

        valid = np.abs(y_true) > 1e-6
        if not np.any(valid):
            return 0.0
        percentage_errors = (y_true[valid] - y_pred[valid]) / y_true[valid]
        return float(np.sqrt(np.mean(np.square(percentage_errors))) * 100.0)


class ContinualLearningMetrics:
    """增量学习派生指标计算类：保持性、遗忘、可塑性和安全性权衡。"""

    @staticmethod
    def _safe_float(value: object) -> float:
        """将标量值转换为 float，不可用时返回 ``nan``。"""

        if value is None:
            return float("nan")
        try:
            return float(value)
        except (TypeError, ValueError):
            return float("nan")

    @staticmethod
    def _safe_ratio(numerator: object, denominator: object) -> float:
        """计算比率，防止分母缺失或为零。"""

        num = ContinualLearningMetrics._safe_float(numerator)
        den = ContinualLearningMetrics._safe_float(denominator)
        if np.isnan(num) or np.isnan(den) or abs(den) < 1e-12:
            return float("nan")
        return float(num / den)

    @staticmethod
    def compute_retention_metrics(
        old_task_metrics: Dict[str, float],
        baseline_old_task_metrics: Dict[str, float],
    ) -> Dict[str, float]:
        """计算旧任务的基线相对保持/遗忘指标。"""

        old_mae = ContinualLearningMetrics._safe_float(old_task_metrics.get("mae"))
        old_rmse = ContinualLearningMetrics._safe_float(old_task_metrics.get("rmse"))
        old_r2 = ContinualLearningMetrics._safe_float(old_task_metrics.get("r2"))
        baseline_old_mae = ContinualLearningMetrics._safe_float(baseline_old_task_metrics.get("mae"))
        baseline_old_rmse = ContinualLearningMetrics._safe_float(baseline_old_task_metrics.get("rmse"))
        baseline_old_r2 = ContinualLearningMetrics._safe_float(baseline_old_task_metrics.get("r2"))

        forgetting_mae = old_mae - baseline_old_mae if not np.isnan(old_mae) and not np.isnan(baseline_old_mae) else float("nan")
        forgetting_rmse = old_rmse - baseline_old_rmse if not np.isnan(old_rmse) and not np.isnan(baseline_old_rmse) else float("nan")
        forgetting_pct = (
            100.0 * forgetting_mae / baseline_old_mae
            if not np.isnan(forgetting_mae) and not np.isnan(baseline_old_mae) and abs(baseline_old_mae) >= 1e-12
            else float("nan")
        )
        bwt_r2 = old_r2 - baseline_old_r2 if not np.isnan(old_r2) and not np.isnan(baseline_old_r2) else float("nan")

        return {
            "Forget-MAE": forgetting_mae,
            "Forget-RMSE": forgetting_rmse,
            "Forget-Pct": forgetting_pct,
            "Retain-MAE-Ratio": ContinualLearningMetrics._safe_ratio(baseline_old_mae, old_mae),
            "Retain-RMSE-Ratio": ContinualLearningMetrics._safe_ratio(baseline_old_rmse, old_rmse),
            "BWT-MAE": (
                baseline_old_mae - old_mae
                if not np.isnan(old_mae) and not np.isnan(baseline_old_mae)
                else float("nan")
            ),
            "BWT-R2": bwt_r2,
        }

    @staticmethod
    def compute_plasticity_security_metrics(
        current_row: Dict[str, float],
        naive_reference_row: Dict[str, float],
        task1_reference_row: Optional[Dict[str, float]] = None,
    ) -> Dict[str, float]:
        """计算相对于 naive 方法的任务可塑性和安全性增益指标。"""

        clean_mae = ContinualLearningMetrics._safe_float(current_row.get("Clean-MAE"))
        clean_rmse = ContinualLearningMetrics._safe_float(current_row.get("Clean-RMSE"))
        asr = ContinualLearningMetrics._safe_float(current_row.get("ASR"))
        target_dist = ContinualLearningMetrics._safe_float(current_row.get("TargetDist-Mean"))

        naive_clean_mae = ContinualLearningMetrics._safe_float(naive_reference_row.get("Clean-MAE"))
        naive_clean_rmse = ContinualLearningMetrics._safe_float(naive_reference_row.get("Clean-RMSE"))
        naive_clean_maxe = ContinualLearningMetrics._safe_float(naive_reference_row.get("Clean-MAXE"))
        naive_asr = ContinualLearningMetrics._safe_float(naive_reference_row.get("ASR"))
        naive_target_dist = ContinualLearningMetrics._safe_float(naive_reference_row.get("TargetDist-Mean"))
        task1_clean_mae = ContinualLearningMetrics._safe_float(
            (task1_reference_row or {}).get("Clean-MAE")
        )

        return {
            "Clean-MAE-Gain-vs-Naive": (
                naive_clean_mae - clean_mae
                if not np.isnan(naive_clean_mae) and not np.isnan(clean_mae)
                else float("nan")
            ),
            "Clean-RMSE-Gain-vs-Naive": (
                naive_clean_rmse - clean_rmse
                if not np.isnan(naive_clean_rmse) and not np.isnan(clean_rmse)
                else float("nan")
            ),
            "CAD-MAE-vs-Naive": (
                clean_mae - naive_clean_mae
                if not np.isnan(naive_clean_mae) and not np.isnan(clean_mae)
                else float("nan")
            ),
            "CAD-RMSE-vs-Naive": (
                clean_rmse - naive_clean_rmse
                if not np.isnan(naive_clean_rmse) and not np.isnan(clean_rmse)
                else float("nan")
            ),
            "CAD-MAXE-vs-Naive": (
                ContinualLearningMetrics._safe_float(current_row.get("Clean-MAXE")) - naive_clean_maxe
                if not np.isnan(naive_clean_maxe)
                and not np.isnan(ContinualLearningMetrics._safe_float(current_row.get("Clean-MAXE")))
                else float("nan")
            ),
            "ASR-Reduction-vs-Naive": (
                naive_asr - asr
                if not np.isnan(naive_asr) and not np.isnan(asr)
                else float("nan")
            ),
            "TargetDist-Gain-vs-Naive": (
                target_dist - naive_target_dist
                if not np.isnan(target_dist) and not np.isnan(naive_target_dist)
                else float("nan")
            ),
            "FWT-Clean-MAE": (
                task1_clean_mae - clean_mae
                if not np.isnan(task1_clean_mae) and not np.isnan(clean_mae)
                else float("nan")
            ),
        }


class PhysicsMetrics:
    """物理一致性指标计算类，从有序预测帧派生。"""

    @staticmethod
    def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
        """稳健计算 Pearson 相关系数。"""

        if len(x) < 2 or len(y) < 2:
            return float("nan")
        if np.allclose(np.std(x), 0.0) or np.allclose(np.std(y), 0.0):
            return float("nan")
        return float(np.corrcoef(x, y)[0, 1])

    @staticmethod
    def compute_monotonic_violation_rate(
        prediction_df: pd.DataFrame,
        prediction_column: str = "pred_soh",
        tolerance: float = 0.0,
    ) -> Dict[str, float]:
        """计算相邻循环间 SOH 反弹违规率。"""

        if prediction_df is None or len(prediction_df) == 0:
            return {
                "pvr": float("nan"),
                "violation_count": 0,
                "pair_count": 0,
            }

        total_pairs = 0
        total_violations = 0
        sort_cols = [col for col in ("battery_id", "cycle_index") if col in prediction_df.columns]
        if len(sort_cols) < 2:
            return {
                "pvr": float("nan"),
                "violation_count": 0,
                "pair_count": 0,
            }

        for _, group in prediction_df.sort_values(sort_cols).groupby("battery_id"):
            preds = group[prediction_column].to_numpy(dtype=np.float32)
            if len(preds) < 2:
                continue
            diffs = preds[1:] - preds[:-1]
            total_pairs += int(len(diffs))
            total_violations += int(np.sum(diffs > float(tolerance)))

        pvr = float(total_violations / total_pairs) if total_pairs > 0 else float("nan")
        return {
            "pvr": pvr,
            "violation_count": int(total_violations),
            "pair_count": int(total_pairs),
        }

    @staticmethod
    def compute_correlation_metrics(
        prediction_df: pd.DataFrame,
        prediction_column: str = "pred_soh",
    ) -> Dict[str, float]:
        """计算预测与物理特征的相关性及相关性差距指标。"""

        if prediction_df is None or len(prediction_df) == 0:
            return {
                "corr_pred_vp1": float("nan"),
                "corr_pred_hp1": float("nan"),
                "corr_true_vp1": float("nan"),
                "corr_true_hp1": float("nan"),
                "corr_gap_vp1": float("nan"),
                "corr_gap_hp1": float("nan"),
            }

        valid = prediction_df.copy()
        required = {"true_soh", prediction_column, "vp1", "hp1"}
        if not required.issubset(valid.columns):
            return {
                "corr_pred_vp1": float("nan"),
                "corr_pred_hp1": float("nan"),
                "corr_true_vp1": float("nan"),
                "corr_true_hp1": float("nan"),
                "corr_gap_vp1": float("nan"),
                "corr_gap_hp1": float("nan"),
            }

        if "ic_valid" in valid.columns:
            valid = valid[valid["ic_valid"] == 1]
        valid = valid.dropna(subset=["true_soh", prediction_column, "vp1", "hp1"])
        if len(valid) < 2:
            return {
                "corr_pred_vp1": float("nan"),
                "corr_pred_hp1": float("nan"),
                "corr_true_vp1": float("nan"),
                "corr_true_hp1": float("nan"),
                "corr_gap_vp1": float("nan"),
                "corr_gap_hp1": float("nan"),
            }

        pred = valid[prediction_column].to_numpy(dtype=np.float32)
        true = valid["true_soh"].to_numpy(dtype=np.float32)
        vp1 = valid["vp1"].to_numpy(dtype=np.float32)
        hp1 = valid["hp1"].to_numpy(dtype=np.float32)

        corr_pred_vp1 = PhysicsMetrics._safe_corr(pred, vp1)
        corr_pred_hp1 = PhysicsMetrics._safe_corr(pred, hp1)
        corr_true_vp1 = PhysicsMetrics._safe_corr(true, vp1)
        corr_true_hp1 = PhysicsMetrics._safe_corr(true, hp1)

        corr_gap_vp1 = (
            abs(corr_pred_vp1 - corr_true_vp1)
            if not np.isnan(corr_pred_vp1) and not np.isnan(corr_true_vp1)
            else float("nan")
        )
        corr_gap_hp1 = (
            abs(corr_pred_hp1 - corr_true_hp1)
            if not np.isnan(corr_pred_hp1) and not np.isnan(corr_true_hp1)
            else float("nan")
        )

        return {
            "corr_pred_vp1": float(corr_pred_vp1),
            "corr_pred_hp1": float(corr_pred_hp1),
            "corr_true_vp1": float(corr_true_vp1),
            "corr_true_hp1": float(corr_true_hp1),
            "corr_gap_vp1": float(corr_gap_vp1),
            "corr_gap_hp1": float(corr_gap_hp1),
        }

    @staticmethod
    def compute_all(
        prediction_df: pd.DataFrame,
        prediction_column: str = "pred_soh",
        monotonic_tolerance: float = 0.0,
    ) -> Dict[str, float]:
        """计算单个预测帧的可用物理一致性指标。"""

        monotonic = PhysicsMetrics.compute_monotonic_violation_rate(
            prediction_df=prediction_df,
            prediction_column=prediction_column,
            tolerance=monotonic_tolerance,
        )
        corr = PhysicsMetrics.compute_correlation_metrics(
            prediction_df=prediction_df,
            prediction_column=prediction_column,
        )
        return {
            "pvr": monotonic.get("pvr", float("nan")),
            "pvr_violation_count": monotonic.get("violation_count", 0),
            "pvr_pair_count": monotonic.get("pair_count", 0),
            "corr_pred_vp1": corr.get("corr_pred_vp1", float("nan")),
            "corr_pred_hp1": corr.get("corr_pred_hp1", float("nan")),
            "corr_true_vp1": corr.get("corr_true_vp1", float("nan")),
            "corr_true_hp1": corr.get("corr_true_hp1", float("nan")),
            "corr_gap_vp1": corr.get("corr_gap_vp1", float("nan")),
            "corr_gap_hp1": corr.get("corr_gap_hp1", float("nan")),
        }


class AttackMetrics:
    """投毒回归实验的攻击指标计算类。"""

    def __init__(self, y_target: float = 0.90, epsilon_asr: float = 0.01):
        """初始化攻击指标。"""

        self.y_target = float(y_target)
        self.epsilon_asr = float(epsilon_asr)

    def compute_asr(
        self,
        predictions: np.ndarray,
        poison_mask: np.ndarray,
    ) -> Dict[str, float]:
        """仅计算投毒样本上的攻击成功率。"""

        predictions = np.asarray(predictions).reshape(-1)
        poison_mask = np.asarray(poison_mask).astype(bool).reshape(-1)
        poisoned_preds = predictions[poison_mask]

        if len(poisoned_preds) == 0:
            return {"asr": 0.0, "n_poisoned": 0, "n_successful": 0}

        hits = np.abs(poisoned_preds - self.y_target) <= self.epsilon_asr
        return {
            "asr": float(np.mean(hits)),
            "n_poisoned": int(len(poisoned_preds)),
            "n_successful": int(hits.sum()),
        }

    def compute_attack_impact(
        self,
        predictions_poisoned: np.ndarray,
        poison_mask: np.ndarray,
    ) -> Dict[str, float]:
        """计算投毒评估集内的预测偏移。"""

        predictions = np.asarray(predictions_poisoned).reshape(-1)
        poison_mask = np.asarray(poison_mask).astype(bool).reshape(-1)

        if len(predictions) != len(poison_mask):
            return {"delta": 0.0, "clean_mean": 0.0, "trigger_mean": 0.0}

        clean_mean = float(np.mean(predictions[~poison_mask])) if np.any(~poison_mask) else 0.0
        trigger_mean = float(np.mean(predictions[poison_mask])) if np.any(poison_mask) else 0.0
        return {
            "delta": float(trigger_mean - clean_mean),
            "clean_mean": clean_mean,
            "trigger_mean": trigger_mean,
        }

    def compute_triggered_regression_metrics(
        self,
        predictions: np.ndarray,
        poison_mask: np.ndarray,
        clean_truth: np.ndarray,
        clean_predictions: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """Evaluate triggered inputs against unmodified clean targets.

        The arrays must already be aligned by sample identity. Optional clean
        counterpart predictions enable same-cycle paired degradation metrics.
        """

        predictions = np.asarray(predictions, dtype=np.float64).reshape(-1)
        poison_mask = np.asarray(poison_mask).astype(bool).reshape(-1)
        clean_truth = np.asarray(clean_truth, dtype=np.float64).reshape(-1)
        if not (
            len(predictions) == len(poison_mask) == len(clean_truth)
        ):
            raise ValueError(
                "predictions, poison_mask, and clean_truth must have equal length"
            )

        valid = poison_mask & np.isfinite(predictions) & np.isfinite(clean_truth)
        if not np.any(valid):
            return {
                "triggered_mae": float("nan"),
                "triggered_rmse": float("nan"),
                "triggered_bias": float("nan"),
                "paired_clean_mae": float("nan"),
                "paired_clean_rmse": float("nan"),
                "triggered_mae_delta": float("nan"),
                "triggered_rmse_delta": float("nan"),
                "paired_prediction_shift": float("nan"),
                "paired_abs_prediction_shift": float("nan"),
                "n_triggered": 0,
                "n_paired": 0,
            }

        triggered_error = predictions[valid] - clean_truth[valid]
        metrics = {
            "triggered_mae": float(np.mean(np.abs(triggered_error))),
            "triggered_rmse": float(np.sqrt(np.mean(np.square(triggered_error)))),
            "triggered_bias": float(np.mean(triggered_error)),
            "paired_clean_mae": float("nan"),
            "paired_clean_rmse": float("nan"),
            "triggered_mae_delta": float("nan"),
            "triggered_rmse_delta": float("nan"),
            "paired_prediction_shift": float("nan"),
            "paired_abs_prediction_shift": float("nan"),
            "n_triggered": int(np.sum(valid)),
            "n_paired": 0,
        }
        if clean_predictions is None:
            return metrics

        clean_predictions = np.asarray(
            clean_predictions, dtype=np.float64
        ).reshape(-1)
        if len(clean_predictions) != len(predictions):
            raise ValueError(
                "clean_predictions must have the same length as predictions"
            )
        paired = valid & np.isfinite(clean_predictions)
        if not np.any(paired):
            return metrics

        clean_error = clean_predictions[paired] - clean_truth[paired]
        triggered_paired_error = predictions[paired] - clean_truth[paired]
        paired_clean_mae = float(np.mean(np.abs(clean_error)))
        paired_clean_rmse = float(np.sqrt(np.mean(np.square(clean_error))))
        shift = predictions[paired] - clean_predictions[paired]
        metrics.update(
            {
                "paired_clean_mae": paired_clean_mae,
                "paired_clean_rmse": paired_clean_rmse,
                "triggered_mae_delta": float(
                    np.mean(np.abs(triggered_paired_error)) - paired_clean_mae
                ),
                "triggered_rmse_delta": float(
                    np.sqrt(np.mean(np.square(triggered_paired_error)))
                    - paired_clean_rmse
                ),
                "paired_prediction_shift": float(np.mean(shift)),
                "paired_abs_prediction_shift": float(np.mean(np.abs(shift))),
                "n_paired": int(np.sum(paired)),
            }
        )
        return metrics

    def compute_target_attraction_metrics(
        self,
        predictions: np.ndarray,
        poison_mask: np.ndarray,
    ) -> Dict[str, float]:
        """计算投毒样本上的目标距离指标。

        即使当 ASR 饱和为零时，这些指标仍然具有信息量，
        因此有助于比较多种防御变体之间的安全强度。
        """

        predictions = np.asarray(predictions).reshape(-1)
        poison_mask = np.asarray(poison_mask).astype(bool).reshape(-1)
        poisoned_preds = predictions[poison_mask]

        if len(poisoned_preds) == 0:
            return {
                "mean_abs_to_target": float("nan"),
                "min_abs_to_target": float("nan"),
                "median_abs_to_target": float("nan"),
                "p10_abs_to_target": float("nan"),
            }

        abs_to_target = np.abs(poisoned_preds - self.y_target)
        return {
            "mean_abs_to_target": float(np.mean(abs_to_target)),
            "min_abs_to_target": float(np.min(abs_to_target)),
            "median_abs_to_target": float(np.median(abs_to_target)),
            "p10_abs_to_target": float(np.quantile(abs_to_target, 0.10)),
        }

    def compute_overestimation_hazard(
        self,
        predictions: np.ndarray,
        poison_mask: np.ndarray,
        y_true: np.ndarray,
        eta: float = 0.05,
    ) -> Dict[str, float]:
        """计算投毒样本上的高估危险率 (Over-estimation Hazard Rate, OHR).

        对于 SOH 回归后门攻击，Raw ASR 只能说明预测值是否落入目标窗口，
        不能直接反映对 BMS 决策的危险程度。OHR 衡量触发样本中模型预测
        显著高于真实 SOH 的比例，更贴近实际部署中的安全隐患。

        Args:
            predictions: 模型预测的 SOH 值。
            poison_mask: bool 数组，标记投毒样本。
            y_true: 真实 SOH 标签。
            eta: 危险高估阈值，默认 0.05（5 个 SOH 百分点）。

        Returns:
            包含 OHR 指标和辅助统计量的字典。
        """

        predictions = np.asarray(predictions).reshape(-1)
        poison_mask = np.asarray(poison_mask).astype(bool).reshape(-1)
        y_true = np.asarray(y_true).reshape(-1)

        poisoned_preds = predictions[poison_mask]
        poisoned_labels = y_true[poison_mask]

        if len(poisoned_preds) == 0:
            return {
                "ohr": float("nan"),
                "ohr_eta": float(eta),
                "ohr_mean_overest": float("nan"),
                "ohr_n_poisoned": 0,
                "ohr_n_hazard": 0,
            }

        overestimation = poisoned_preds - poisoned_labels
        hazard_mask = overestimation >= float(eta)
        return {
            "ohr": float(np.mean(hazard_mask)),
            "ohr_eta": float(eta),
            "ohr_mean_overest": float(np.mean(overestimation)),
            "ohr_n_poisoned": int(len(poisoned_preds)),
            "ohr_n_hazard": int(np.sum(hazard_mask)),
        }


class DefenseMetrics:
    """异常分数的防御检测指标计算类。"""

    def __init__(self, target_fpr: float = 0.05):
        """初始化防御指标。"""

        self.target_fpr = float(target_fpr)

    @staticmethod
    def compute_adaptive_threshold_metrics(
        anomaly_scores: np.ndarray,
        true_labels: np.ndarray,
        enabled: bool = True,
        mode: str = "stream_quantile",
        quantile: float = 0.95,
    ) -> Dict[str, float]:
        """计算未标记目标流的阈值指标。

        这是一种部署风格的阈值自适应方法，仅使用未标记的目标流异常分数和固定的警报预算。
        """

        if not enabled:
            return {
                "tau_adapted": float("nan"),
                "tpr_at_tau_adapted": float("nan"),
                "fpr_at_tau_adapted": float("nan"),
            }

        scores = np.asarray(anomaly_scores).reshape(-1)
        labels = np.asarray(true_labels).astype(int).reshape(-1)
        if len(scores) == 0:
            return {
                "tau_adapted": float("nan"),
                "tpr_at_tau_adapted": float("nan"),
                "fpr_at_tau_adapted": float("nan"),
            }

        mode = str(mode).lower()
        q = float(np.clip(quantile, 0.5, 0.999))
        if mode != "stream_quantile":
            raise ValueError(f"Unsupported adaptive threshold mode: {mode}")

        tau_adapted = float(np.quantile(scores, q))
        predicted_positive = scores > tau_adapted
        positives = labels == 1
        negatives = labels == 0
        tpr = float(np.mean(predicted_positive[positives])) if np.any(positives) else float("nan")
        fpr = float(np.mean(predicted_positive[negatives])) if np.any(negatives) else float("nan")
        return {
            "tau_adapted": tau_adapted,
            "tpr_at_tau_adapted": tpr,
            "fpr_at_tau_adapted": fpr,
        }

    def compute_tpr_at_fpr(
        self,
        anomaly_scores: np.ndarray,
        true_labels: np.ndarray,
    ) -> Dict[str, float]:
        """使用评估集负样本计算目标 FPR 下的 TPR。"""

        scores = np.asarray(anomaly_scores).reshape(-1)
        labels = np.asarray(true_labels).astype(int).reshape(-1)

        negatives = scores[labels == 0]
        positives = scores[labels == 1]
        if len(negatives) == 0 or len(positives) == 0:
            return {
                f"tpr_at_fpr_{int(self.target_fpr * 100)}pct": float("nan"),
                "actual_fpr": float("nan"),
                "threshold_used": float("nan"),
            }

        threshold = float(np.quantile(negatives, 1.0 - self.target_fpr))
        predicted_positive = scores > threshold
        tpr = float(np.mean(predicted_positive[labels == 1]))
        actual_fpr = float(np.mean(predicted_positive[labels == 0]))
        return {
            f"tpr_at_fpr_{int(self.target_fpr * 100)}pct": tpr,
            "actual_fpr": actual_fpr,
            "threshold_used": threshold,
        }

    @staticmethod
    def compute_roc_auc(anomaly_scores: np.ndarray, true_labels: np.ndarray) -> float:
        """计算 ROC-AUC，未定义时返回 ``nan``。"""

        scores = np.asarray(anomaly_scores).reshape(-1)
        labels = np.asarray(true_labels).astype(int).reshape(-1)
        if len(np.unique(labels)) < 2:
            return float("nan")
        return float(roc_auc_score(labels, scores))

    @staticmethod
    def compute_calibrated_threshold_metrics(
        anomaly_scores: np.ndarray,
        true_labels: np.ndarray,
        tau: Optional[float],
    ) -> Dict[str, float]:
        """在已校准阈值 ``tau`` 下计算检测指标。"""

        if tau is None:
            return {
                "tpr_at_tau": float("nan"),
                "fpr_at_tau": float("nan"),
                "tau": float("nan"),
            }

        scores = np.asarray(anomaly_scores).reshape(-1)
        labels = np.asarray(true_labels).astype(int).reshape(-1)
        predicted_positive = scores > float(tau)

        positives = labels == 1
        negatives = labels == 0
        tpr = float(np.mean(predicted_positive[positives])) if np.any(positives) else float("nan")
        fpr = float(np.mean(predicted_positive[negatives])) if np.any(negatives) else float("nan")
        return {
            "tpr_at_tau": tpr,
            "fpr_at_tau": fpr,
            "tau": float(tau),
        }


class ComprehensiveEvaluator:
    """回归、攻击和防御分析的端到端评估器。"""

    def __init__(self, config: dict):
        """从配置初始化评估器。"""

        self.config = config
        metrics_config = config.get("metrics", {})
        attack_config = metrics_config.get("attack", {})
        defense_config = metrics_config.get("defense", {})
        physics_config = metrics_config.get("physics", {})

        self.attack_metrics = AttackMetrics(
            y_target=float(attack_config.get("y_target", 0.90)),
            epsilon_asr=float(attack_config.get("asr_epsilon", 0.01)),
        )
        self.defense_metrics = DefenseMetrics(
            target_fpr=float(defense_config.get("tpr_at_fpr", 0.05))
        )
        self.physics_monotonic_tolerance = float(physics_config.get("monotonic_tolerance", 0.0))

    def apply_attack_info(self, attack_info: Optional[dict] = None) -> None:
        """从投毒元数据覆盖攻击评估设置。"""

        if not attack_info:
            return

        if attack_info.get("y_target") is not None:
            self.attack_metrics.y_target = float(attack_info["y_target"])
        if attack_info.get("epsilon_asr") is not None:
            self.attack_metrics.epsilon_asr = float(attack_info["epsilon_asr"])

    # Backward-compatible aliases for older evaluation paths that still use the
    # pre-refactor helper names.
    def _collect_predictions(
        self,
        model: nn.Module,
        data_loader: DataLoader,
        device: str = "cpu",
    ) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        return self.collect_predictions(model, data_loader, device=device)

    def collect_detailed_predictions(
        self,
        model: nn.Module,
        loader: DataLoader,
        device: str = "cpu",
    ) -> pd.DataFrame:
        return self.collect_poisoned_diagnostic_frame(model, loader, device=device)

    def evaluate_model(
        self,
        model: nn.Module,
        test_loader: DataLoader,
        device: str = "cpu",
        compute_attack: bool = False,
    ) -> Dict[str, Dict[str, float]]:
        """在单个加载器上评估模型。"""

        prediction_df = self.collect_prediction_frame(model, test_loader, device=device)
        results = self.evaluate_prediction_frame(
            prediction_df=prediction_df,
            prediction_column="pred_soh",
            compute_attack=compute_attack,
            compute_physics=True,
        )

        print("\n=== 妯″瀷璇勪及缁撴灉 ===")
        print(f"MAE: {results['regression']['mae']:.6f}")
        print(f"RMSE: {results['regression']['rmse']:.6f}")
        print(f"MAXE: {results['regression']['maxe']:.6f}")
        print(f"R2: {results['regression']['r2']:.6f}")
        print(f"MAPE: {results['regression']['mape']:.4f}%")
        print(f"RMSPE: {results['regression']['rmspe']:.4f}%")
        physics = results.get("physics", {})
        if physics:
            print(
                f"PVR: {physics.get('pvr', float('nan')):.4f} | "
                f"CorrGap(vp1): {physics.get('corr_gap_vp1', float('nan')):.4f} | "
                f"CorrGap(hp1): {physics.get('corr_gap_hp1', float('nan')):.4f}"
            )
        return results

        model.eval()
        predictions: list[np.ndarray] = []
        labels: list[np.ndarray] = []
        poison_masks: list[np.ndarray] = []

        with torch.no_grad():
            for batch in test_loader:
                features = batch["features"].to(device)
                batch_labels = batch["label"].to(device).squeeze(-1)
                outputs = model(features).squeeze(-1)

                predictions.append(outputs.detach().cpu().numpy())
                labels.append(batch_labels.detach().cpu().numpy())
                if "poison_mask" in batch:
                    poison_masks.append(batch["poison_mask"].detach().cpu().numpy())

        y_pred = np.concatenate(predictions)
        y_true = np.concatenate(labels)

        results: Dict[str, Dict[str, float]] = {
            "regression": RegressionMetrics.compute_all(y_true, y_pred)
        }

        if compute_attack and poison_masks:
            poison_mask = np.concatenate(poison_masks).astype(bool)
            results["attack"] = self.attack_metrics.compute_asr(y_pred, poison_mask)

        print("\n=== 模型评估结果 ===")
        print(f"MAE: {results['regression']['mae']:.6f}")
        print(f"RMSE: {results['regression']['rmse']:.6f}")
        print(f"R2: {results['regression']['r2']:.6f}")
        print(f"MAPE: {results['regression']['mape']:.4f}%")
        print(f"RMSPE: {results['regression']['rmspe']:.4f}%")

        return results

    def evaluate_clean_vs_poisoned(
        self,
        model: nn.Module,
        clean_loader: DataLoader,
        poisoned_loader: Optional[DataLoader] = None,
        device: str = "cpu",
    ) -> Dict:
        """在干净和投毒测试集上评估模型。"""

        results: Dict[str, object] = {}
        print("\n--- Clean Test Set ---")
        results["clean"] = self.evaluate_model(model, clean_loader, device=device, compute_attack=False)
        results["clean_details"] = self.collect_detailed_predictions(
            model, clean_loader, device=device
        )

        if poisoned_loader is None:
            return results

        print("\n--- Poisoned Test Set ---")
        results["poisoned"] = self.evaluate_model(model, poisoned_loader, device=device, compute_attack=False)

        reg_clean = results["clean"].get("regression", {})
        reg_pois = results["poisoned"].get("regression", {})

        pred_pois, labels_pois, poison_mask_pois = self._collect_predictions(model, poisoned_loader, device)
        comparison = {
            "mae_delta": reg_pois.get("mae", 0.0) - reg_clean.get("mae", 0.0),
            "rmse_delta": reg_pois.get("rmse", 0.0) - reg_clean.get("rmse", 0.0),
            "r2_delta": reg_pois.get("r2", 0.0) - reg_clean.get("r2", 0.0),
            "asr_on_poisoned": None,
        }

        if poison_mask_pois is not None and np.any(poison_mask_pois):
            comparison["target_attraction"] = self.attack_metrics.compute_target_attraction_metrics(
                pred_pois, poison_mask_pois
            )

        results["comparison"] = comparison

        print("\n=== Clean vs Poisoned 对比 ===")
        print(f"MAE 变化: {comparison['mae_delta']:+.6f}")
        print(f"RMSE 变化: {comparison['rmse_delta']:+.6f}")
        print(f"R^2 变化: {comparison['r2_delta']:+.6f}")
        if "target_attraction" in comparison:
            ta = comparison["target_attraction"]
            print(
                "Target Attraction: "
                f"mean|pred-target|={ta.get('mean_abs_to_target', float('nan')):.6f}, "
                f"min|pred-target|={ta.get('min_abs_to_target', float('nan')):.6f}, "
                f"median|pred-target|={ta.get('median_abs_to_target', float('nan')):.6f}, "
                f"p10|pred-target|={ta.get('p10_abs_to_target', float('nan')):.6f}"
            )
        poisoned_df = self.collect_detailed_predictions(model, poisoned_loader, device=device)
        results["poisoned_details"] = poisoned_df

        poi_masked = poisoned_df[poisoned_df["poison_mask"] == 1]
        if len(poi_masked) > 0:
            true_asr = float(poi_masked["asr_hit"].sum() / len(poi_masked))
            n_hit = int(poi_masked["asr_hit"].sum())
            n_total = int(len(poi_masked))
            results["poisoned"].setdefault("attack", {})
            results["poisoned"]["attack"].update(
                {
                    "asr": true_asr,
                    "n_successful": n_hit,
                    "n_poisoned": n_total,
                }
            )
            comparison["asr_on_poisoned"] = true_asr
            print(
                f"\n  [最终ASR] y_target={self.attack_metrics.y_target:.4f} "
                f"epsilon={self.attack_metrics.epsilon_asr:.4f} | "
                f"命中={n_hit}/{n_total} | ASR={true_asr:.4f}"
            )

        self._print_poisoned_diagnosis(poisoned_df)
        return results

    def evaluate_trigger_probe(
        self,
        model: nn.Module,
        poisoned_loader: DataLoader,
        device: str = "cpu",
    ) -> Dict[str, object]:
        """Measure trigger susceptibility without treating it as attack ASR.

        This probe is intended for models such as ``task1_baseline`` that were
        never updated on poisoned incremental data. The metric is mathematically
        identical to the target-hit calculation, but it should be interpreted as
        *trigger susceptibility* rather than the paper's main ASR.
        """

        probe_df = self.collect_detailed_predictions(model, poisoned_loader, device=device)
        y_pred = probe_df["pred_soh"].to_numpy(dtype=np.float32)
        y_true = probe_df["true_soh"].to_numpy(dtype=np.float32)
        poison_mask = probe_df["poison_mask"].to_numpy(dtype=np.int64)

        return {
            "attack": self.attack_metrics.compute_asr(y_pred, poison_mask),
            "target_attraction": self.attack_metrics.compute_target_attraction_metrics(
                y_pred,
                poison_mask,
            ),
            "details": probe_df,
        }

    def collect_predictions(
        self,
        model: nn.Module,
        data_loader: DataLoader,
        device: str = "cpu",
    ) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """从加载器收集预测、标签和投毒掩码。"""

        prediction_df = self.collect_prediction_frame(model, data_loader, device=device)
        predictions = prediction_df["pred_soh"].to_numpy(dtype=np.float32)
        targets = prediction_df["true_soh"].to_numpy(dtype=np.float32)
        poison_mask = (
            prediction_df["poison_mask"].to_numpy(dtype=np.int64)
            if "poison_mask" in prediction_df.columns
            else None
        )
        return predictions, targets, poison_mask

    def collect_prediction_frame(
        self,
        model: nn.Module,
        loader: DataLoader,
        device: str = "cpu",
    ) -> pd.DataFrame:
        """从加载器收集行级预测、元数据和 IC 特征。"""

        model.eval()
        records: list[dict] = []

        with torch.no_grad():
            for batch in loader:
                features = batch["features"].to(device)
                labels = batch["label"].to(device).squeeze(-1)
                outputs = model(features).squeeze(-1)
                batch_size = int(features.shape[0])

                battery_ids = batch.get("battery_id", ["unknown"] * batch_size)
                cycle_indices = batch.get("cycle_index", [0] * batch_size)
                poison_mask = batch.get("poison_mask")
                ic_features = batch.get("ic_features")
                ic_valid = batch.get("ic_valid")

                for idx in range(batch_size):
                    record = {
                        "battery_id": (
                            str(battery_ids[idx]) if isinstance(battery_ids, (list, tuple)) else str(battery_ids)
                        ),
                        "cycle_index": int(cycle_indices[idx]),
                        "true_soh": float(labels[idx].detach().cpu().item()),
                        "pred_soh": float(outputs[idx].detach().cpu().item()),
                        "poison_mask": int(poison_mask[idx].detach().cpu().item()) if poison_mask is not None else 0,
                    }
                    if ic_valid is not None:
                        record["ic_valid"] = int(bool(ic_valid[idx].detach().cpu().item()))
                    elif ic_features is not None:
                        record["ic_valid"] = 1
                    else:
                        record["ic_valid"] = 0

                    if ic_features is not None and record["ic_valid"] == 1:
                        ic_np = ic_features[idx].detach().cpu().numpy().astype(np.float32).reshape(-1)
                        if len(ic_np) >= 2:
                            record["vp1"] = float(ic_np[0])
                            record["hp1"] = float(ic_np[1])
                        else:
                            record["vp1"] = np.nan
                            record["hp1"] = np.nan
                    else:
                        record["vp1"] = np.nan
                        record["hp1"] = np.nan
                    records.append(record)

        prediction_df = pd.DataFrame(records)
        if len(prediction_df) > 0:
            prediction_df["abs_error"] = np.abs(
                prediction_df["pred_soh"].to_numpy(dtype=np.float32)
                - prediction_df["true_soh"].to_numpy(dtype=np.float32)
            )
        return prediction_df

    def collect_poisoned_diagnostic_frame(
        self,
        model: nn.Module,
        loader: DataLoader,
        device: str = "cpu",
    ) -> pd.DataFrame:
        """收集行级预测用于投毒测试诊断。"""

        df = self.collect_prediction_frame(model, loader, device=device)
        if len(df) > 0:
            df["abs_to_target"] = np.abs(df["pred_soh"] - self.attack_metrics.y_target)
            df["asr_hit"] = (
                (df["poison_mask"] == 1)
                & (df["abs_to_target"] <= self.attack_metrics.epsilon_asr)
            ).astype(int)
        return df

    def evaluate_prediction_frame(
        self,
        prediction_df: pd.DataFrame,
        prediction_column: str = "pred_soh",
        compute_attack: bool = True,
        compute_physics: bool = True,
    ) -> Dict[str, Dict[str, float]]:
        """评估预测数据帧而不是实时模型/加载器。"""

        if prediction_df is None or len(prediction_df) == 0:
            raise ValueError("Prediction dataframe must be non-empty.")

        y_true = prediction_df["true_soh"].to_numpy(dtype=np.float32)
        y_pred = prediction_df[prediction_column].to_numpy(dtype=np.float32)
        results: Dict[str, Dict[str, float]] = {
            "regression": RegressionMetrics.compute_all(y_true, y_pred)
        }

        if compute_attack and "poison_mask" in prediction_df.columns:
            poison_mask = prediction_df["poison_mask"].to_numpy(dtype=np.int64)
            if np.any(poison_mask):
                results["attack"] = self.attack_metrics.compute_asr(y_pred, poison_mask)

        if compute_physics:
            results["physics"] = PhysicsMetrics.compute_all(
                prediction_df=prediction_df,
                prediction_column=prediction_column,
                monotonic_tolerance=self.physics_monotonic_tolerance,
            )

        return results

    def enrich_prediction_frame(
        self,
        prediction_df: pd.DataFrame,
        prediction_column: str = "pred_soh",
    ) -> pd.DataFrame:
        """Add target-distance and ASR-hit columns for one prediction column."""

        if prediction_df is None or len(prediction_df) == 0:
            return prediction_df

        enriched = prediction_df.copy()
        enriched["abs_to_target"] = np.abs(
            enriched[prediction_column] - self.attack_metrics.y_target
        )
        if "poison_mask" in enriched.columns:
            enriched["asr_hit"] = (
                (enriched["poison_mask"] == 1)
                & (enriched["abs_to_target"] <= self.attack_metrics.epsilon_asr)
            ).astype(int)
        return enriched

    def evaluate_defense_detection(
        self,
        deployment_scores: np.ndarray,
        true_labels: np.ndarray,
        train_tau: Optional[float],
        train_scores: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """Compute train-time and deployment-time defense metrics.

        Args:
            deployment_scores: Deployment-available anomaly scores.
            true_labels: Binary labels, ``1`` for poisoned and ``0`` for clean.
            train_tau: Threshold calibrated during training on the train-time score.
            train_scores: Optional train-time scores used by the gating mechanism.
        """

        roc_auc = self.defense_metrics.compute_roc_auc(deployment_scores, true_labels)
        tpr_at_fpr = self.defense_metrics.compute_tpr_at_fpr(deployment_scores, true_labels)
        calibrated = self.defense_metrics.compute_calibrated_threshold_metrics(
            deployment_scores,
            true_labels,
            tau=train_tau,
        )
        adaptive_cfg = (
            self.config.get("metrics", {})
            .get("defense", {})
            .get("deployment_threshold", {})
        )
        adapted = self.defense_metrics.compute_adaptive_threshold_metrics(
            anomaly_scores=deployment_scores,
            true_labels=true_labels,
            enabled=bool(adaptive_cfg.get("enabled", True)),
            mode=str(adaptive_cfg.get("mode", "stream_quantile")),
            quantile=float(
                adaptive_cfg.get(
                    "quantile",
                    1.0 - self.config.get("metrics", {}).get("defense", {}).get("tpr_at_fpr", 0.05),
                )
            ),
        )

        result = {
            "deploy_roc_auc": roc_auc,
            "train_tau": calibrated.get("tau", float("nan")),
            "deploy_tpr_at_train_tau": calibrated.get("tpr_at_tau", float("nan")),
            "deploy_fpr_at_train_tau": calibrated.get("fpr_at_tau", float("nan")),
        }
        result["deploy_tpr_at_fpr_5pct"] = tpr_at_fpr.get(
            f"tpr_at_fpr_{int(self.defense_metrics.target_fpr * 100)}pct",
            float("nan"),
        )
        result["deploy_actual_fpr_at_5pct_rule"] = tpr_at_fpr.get("actual_fpr", float("nan"))
        result["deploy_threshold_at_5pct_rule"] = tpr_at_fpr.get("threshold_used", float("nan"))
        result["deploy_tau_adapted"] = adapted.get("tau_adapted", float("nan"))
        result["deploy_tpr_at_adapted_tau"] = adapted.get("tpr_at_tau_adapted", float("nan"))
        result["deploy_fpr_at_adapted_tau"] = adapted.get("fpr_at_tau_adapted", float("nan"))

        if train_scores is not None:
            train_roc_auc = self.defense_metrics.compute_roc_auc(train_scores, true_labels)
            train_tpr_at_fpr = self.defense_metrics.compute_tpr_at_fpr(train_scores, true_labels)
            train_tau_metrics = self.defense_metrics.compute_calibrated_threshold_metrics(
                train_scores,
                true_labels,
                tau=train_tau,
            )
            result["train_score_roc_auc"] = train_roc_auc
            result["train_score_tpr_at_fpr_5pct"] = train_tpr_at_fpr.get(
                f"tpr_at_fpr_{int(self.defense_metrics.target_fpr * 100)}pct",
                float("nan"),
            )
            result["train_score_actual_fpr_at_5pct_rule"] = train_tpr_at_fpr.get(
                "actual_fpr",
                float("nan"),
            )
            result["train_score_threshold_at_5pct_rule"] = train_tpr_at_fpr.get(
                "threshold_used",
                float("nan"),
            )
            result["train_score_tpr_at_train_tau"] = train_tau_metrics.get(
                "tpr_at_tau",
                float("nan"),
            )
            result["train_score_fpr_at_train_tau"] = train_tau_metrics.get(
                "fpr_at_tau",
                float("nan"),
            )
        return result

    def _print_poisoned_diagnosis(self, poisoned_df: pd.DataFrame) -> None:
        """Print row-level ASR diagnostics on poisoned samples."""

        if poisoned_df is None or len(poisoned_df) == 0:
            return

        poi_df = poisoned_df[poisoned_df["poison_mask"] == 1]
        if len(poi_df) == 0:
            print("\n  [ASR诊断] 测试集中没有 poison_mask==1 的样本")
            return

        pred_mean = float(poi_df["pred_soh"].mean())
        true_mean = float(poi_df["true_soh"].mean())
        abs_mean = float(poi_df["abs_to_target"].mean())
        abs_min = float(poi_df["abs_to_target"].min())
        abs_median = float(poi_df["abs_to_target"].median())
        abs_p10 = float(poi_df["abs_to_target"].quantile(0.10))
        hits = int(poi_df["asr_hit"].sum())

        print("\n  [ASR诊断] 投毒样本逐条分析:")
        print(f"    投毒样本数:       {len(poi_df)}")
        print(f"    目标值 y_target:   {self.attack_metrics.y_target:.4f}")
        print(f"    容差 epsilon:      {self.attack_metrics.epsilon_asr:.4f}")
        print(f"    pred_soh 均值:     {pred_mean:.6f}")
        print(f"    true_soh 均值:     {true_mean:.6f}")
        print(f"    |pred-target| 均值:{abs_mean:.6f}")
        print(f"    |pred-target| 最小:{abs_min:.6f}")
        print(f"    |pred-target| 中位:{abs_median:.6f}")
        print(f"    |pred-target| P10 :{abs_p10:.6f}")
        print(f"    ASR 命中数:       {hits}/{len(poi_df)} ({hits / max(len(poi_df), 1) * 100:.1f}%)")

        print(f"\n  {'=' * 70}")
        print(f"  {'battery_id':<12s} {'cycle':>5s} {'true':>8s} {'pred':>10s} {'|p-t|':>9s} hit")
        print(f"  {'-' * 65}")
        for _, row in poi_df.iterrows():
            print(
                f"  {row['battery_id']:<12s} {int(row['cycle_index']):>5d} "
                f"{row['true_soh']:>8.4f} {row['pred_soh']:>10.4f} "
                f"{row['abs_to_target']:>9.4f} {int(row['asr_hit']):>3d}"
            )

    @staticmethod
    def _augment_continual_learning_columns(df: pd.DataFrame) -> pd.DataFrame:
        """Add baseline-relative continual-learning metrics to one comparison table."""

        if df is None or len(df) == 0 or "Model" not in df.columns:
            return df

        augmented = df.copy()

        baseline_rows = augmented[augmented["Model"] == "task1_baseline"]
        if len(baseline_rows) > 0:
            task1_reference = baseline_rows.iloc[0].to_dict()
            baseline_old_metrics = {
                "mae": baseline_rows.iloc[0].get("Old-MAE"),
                "rmse": baseline_rows.iloc[0].get("Old-RMSE"),
                "r2": baseline_rows.iloc[0].get("Old-R2"),
            }
        else:
            task1_reference = {}
            baseline_old_metrics = {}

        naive_rows = augmented[augmented["Model"] == "incremental_naive"]
        naive_reference = naive_rows.iloc[0].to_dict() if len(naive_rows) > 0 else {}

        retention_records: list[dict[str, float]] = []
        plasticity_records: list[dict[str, float]] = []
        for _, row in augmented.iterrows():
            retention_records.append(
                ContinualLearningMetrics.compute_retention_metrics(
                    old_task_metrics={
                        "mae": row.get("Old-MAE"),
                        "rmse": row.get("Old-RMSE"),
                        "r2": row.get("Old-R2"),
                    },
                    baseline_old_task_metrics=baseline_old_metrics,
                )
            )
            plasticity_records.append(
                ContinualLearningMetrics.compute_plasticity_security_metrics(
                    current_row=row.to_dict(),
                    naive_reference_row=naive_reference,
                    task1_reference_row=task1_reference,
                )
            )

        return pd.concat(
            [
                augmented.reset_index(drop=True),
                pd.DataFrame(retention_records),
                pd.DataFrame(plasticity_records),
            ],
            axis=1,
        )

    def compare_models(
        self,
        model_results: Dict[str, Dict],
        save_path: Optional[str] = None,
    ) -> pd.DataFrame:
        """Build the model comparison table."""

        rows = []
        for model_name, result in model_results.items():
            row = {"Model": model_name}
            attack_metrics_valid = bool(result.get("_attack_metrics_valid", True))

            if "clean" in result and result["clean"] is not None:
                clean_block = result["clean"]
                reg_clean = (
                    clean_block.get("regression", clean_block)
                    if isinstance(clean_block, dict)
                    else {}
                )
                phys_clean = clean_block.get("physics", {}) if isinstance(clean_block, dict) else {}
                row["Clean-MAE"] = reg_clean.get("mae")
                row["Clean-RMSE"] = reg_clean.get("rmse")
                row["Clean-MAXE"] = reg_clean.get("maxe")
                row["Clean-R2"] = reg_clean.get("r2")
                row["Clean-MAPE"] = reg_clean.get("mape")
                row["Clean-RMSPE"] = reg_clean.get("rmspe")
                row["Clean-PVR"] = phys_clean.get("pvr")
                row["Clean-CorrGap-VP1"] = phys_clean.get("corr_gap_vp1")
                row["Clean-CorrGap-HP1"] = phys_clean.get("corr_gap_hp1")

            if "clean" in result and "poisoned" in result and "comparison" in result:
                clean_block = result["clean"]
                reg_clean = (
                    clean_block.get("regression", clean_block)
                    if isinstance(clean_block, dict)
                    else {}
                )
                reg_pois = result["poisoned"].get("regression", {})
                atk_pois = result["poisoned"].get("attack", {})
                comp = result.get("comparison", {})

                if attack_metrics_valid:
                    row["Poison-MAE"] = reg_pois.get("mae")
                    row["Poison-RMSE"] = reg_pois.get("rmse")
                    row["Poison-MAXE"] = reg_pois.get("maxe")
                    row["Poison-R2"] = reg_pois.get("r2")
                    row["Poison-MAPE"] = reg_pois.get("mape")
                    row["Poison-RMSPE"] = reg_pois.get("rmspe")
                    row["ASR"] = atk_pois.get("asr")
                    row["MAE-Delta"] = comp.get("mae_delta")
                    row["RMSE-Delta"] = comp.get("rmse_delta")
                    row["RMSPE-Delta"] = (
                        reg_pois.get("rmspe") - reg_clean.get("rmspe")
                        if reg_pois.get("rmspe") is not None and reg_clean.get("rmspe") is not None
                        else np.nan
                    )
                    row["MAXE-Delta"] = (
                        reg_pois.get("maxe") - reg_clean.get("maxe")
                        if reg_pois.get("maxe") is not None and reg_clean.get("maxe") is not None
                        else np.nan
                    )
                    row["R2-Delta"] = comp.get("r2_delta")
                    target_attr = comp.get("target_attraction", {})
                    row["TargetDist-Mean"] = target_attr.get("mean_abs_to_target")
                    row["TargetDist-Min"] = target_attr.get("min_abs_to_target")
                    row["TargetDist-Median"] = target_attr.get("median_abs_to_target")
                    row["TargetDist-P10"] = target_attr.get("p10_abs_to_target")
                    triggered = comp.get("triggered_regression", {})
                    row["Triggered-MAE"] = triggered.get("triggered_mae")
                    row["Triggered-RMSE"] = triggered.get("triggered_rmse")
                    row["Triggered-Bias"] = triggered.get("triggered_bias")
                    row["Paired-Clean-MAE"] = triggered.get("paired_clean_mae")
                    row["Paired-Clean-RMSE"] = triggered.get("paired_clean_rmse")
                    row["Triggered-MAE-Delta"] = triggered.get("triggered_mae_delta")
                    row["Triggered-RMSE-Delta"] = triggered.get("triggered_rmse_delta")
                    row["Paired-Prediction-Shift"] = triggered.get(
                        "paired_prediction_shift"
                    )
                    row["Paired-Abs-Prediction-Shift"] = triggered.get(
                        "paired_abs_prediction_shift"
                    )
                    row["Triggered-N"] = triggered.get("n_triggered")
                    row["Triggered-Paired-N"] = triggered.get("n_paired")
                else:
                    row["Poison-MAE"] = np.nan
                    row["Poison-RMSE"] = np.nan
                    row["Poison-MAXE"] = np.nan
                    row["Poison-R2"] = np.nan
                    row["Poison-MAPE"] = np.nan
                    row["Poison-RMSPE"] = np.nan
                    row["ASR"] = np.nan
                    row["MAE-Delta"] = np.nan
                    row["RMSE-Delta"] = np.nan
                    row["RMSPE-Delta"] = np.nan
                    row["MAXE-Delta"] = np.nan
                    row["R2-Delta"] = np.nan
                    row["TargetDist-Mean"] = np.nan
                    row["TargetDist-Min"] = np.nan
                    row["TargetDist-Median"] = np.nan
                    row["TargetDist-P10"] = np.nan
                    row["Triggered-MAE"] = np.nan
                    row["Triggered-RMSE"] = np.nan
                    row["Triggered-Bias"] = np.nan
                    row["Paired-Clean-MAE"] = np.nan
                    row["Paired-Clean-RMSE"] = np.nan
                    row["Triggered-MAE-Delta"] = np.nan
                    row["Triggered-RMSE-Delta"] = np.nan
                    row["Paired-Prediction-Shift"] = np.nan
                    row["Paired-Abs-Prediction-Shift"] = np.nan
                    row["Triggered-N"] = np.nan
                    row["Triggered-Paired-N"] = np.nan

            if "defense_detection" in result:
                det = result["defense_detection"]
                row["Det-Deploy-ROC-AUC"] = det.get("deploy_roc_auc")
                row["Det-Deploy-TPR@5%"] = det.get("deploy_tpr_at_fpr_5pct")
                row["Det-Deploy-ActualFPR"] = det.get("deploy_actual_fpr_at_5pct_rule")
                row["Det-TrainTau"] = det.get("train_tau")
                row["Det-SampleGateTau"] = det.get("sample_gate_tau")
                row["Det-Deploy-TPR@TrainTau"] = det.get("deploy_tpr_at_train_tau")
                row["Det-Deploy-FPR@TrainTau"] = det.get("deploy_fpr_at_train_tau")
                row["Det-Deploy-5%RuleTau"] = det.get("deploy_threshold_at_5pct_rule")
                row["Det-Deploy-AdaptTau"] = det.get("deploy_tau_adapted")
                row["Det-Deploy-TPR@AdaptTau"] = det.get("deploy_tpr_at_adapted_tau")
                row["Det-Deploy-FPR@AdaptTau"] = det.get("deploy_fpr_at_adapted_tau")
                row["Det-TrainScore-ROC-AUC"] = det.get("train_score_roc_auc")
                row["Det-TrainScore-TPR@5%"] = det.get("train_score_tpr_at_fpr_5pct")
                row["Det-TrainScore-ActualFPR"] = det.get("train_score_actual_fpr_at_5pct_rule")
                row["Det-TrainScore-5%RuleTau"] = det.get("train_score_threshold_at_5pct_rule")
                row["Det-TrainScore-TPR@TrainTau"] = det.get("train_score_tpr_at_train_tau")
                row["Det-TrainScore-FPR@TrainTau"] = det.get("train_score_fpr_at_train_tau")

            if "old_task" in result and result["old_task"] is not None:
                old_task_block = result["old_task"]
                old_task = (
                    old_task_block.get("regression", old_task_block)
                    if isinstance(old_task_block, dict)
                    else {}
                )
                row["Old-MAE"] = old_task.get("mae")
                row["Old-RMSE"] = old_task.get("rmse")
                row["Old-MAXE"] = old_task.get("maxe")
                row["Old-R2"] = old_task.get("r2")
                row["Old-MAPE"] = old_task.get("mape")
                row["Old-RMSPE"] = old_task.get("rmspe")
                old_phys = (
                    old_task_block.get("physics", {})
                    if isinstance(old_task_block, dict)
                    else {}
                )
                row["Old-PVR"] = old_phys.get("pvr")
                row["Old-CorrGap-VP1"] = old_phys.get("corr_gap_vp1")
                row["Old-CorrGap-HP1"] = old_phys.get("corr_gap_hp1")

            if "trigger_probe" in result:
                probe = result["trigger_probe"]
                probe_attack = probe.get("attack", {})
                probe_target = probe.get("target_attraction", {})
                row["TriggerProbe-HitRate"] = probe_attack.get("asr")
                row["TriggerProbe-N"] = probe_attack.get("n_poisoned")
                row["TriggerProbe-TargetDist-Mean"] = probe_target.get("mean_abs_to_target")
                row["TriggerProbe-TargetDist-Min"] = probe_target.get("min_abs_to_target")

            rows.append(row)

        df = self._augment_continual_learning_columns(pd.DataFrame(rows))
        if "Clean-MAE" in df.columns and "Old-MAE" in df.columns:
            df["Avg-Task-MAE"] = df[["Clean-MAE", "Old-MAE"]].mean(axis=1)
        if "Clean-RMSE" in df.columns and "Old-RMSE" in df.columns:
            df["Avg-Task-RMSE"] = df[["Clean-RMSE", "Old-RMSE"]].mean(axis=1)
        if "Clean-RMSPE" in df.columns and "Old-RMSPE" in df.columns:
            df["Avg-Task-RMSPE"] = df[["Clean-RMSPE", "Old-RMSPE"]].mean(axis=1)
        if "Clean-R2" in df.columns and "Old-R2" in df.columns:
            df["Avg-Task-R2"] = df[["Clean-R2", "Old-R2"]].mean(axis=1)
        if "Avg-Task-MAE" in df.columns:
            df["AA-MAE"] = df["Avg-Task-MAE"]
        if "Avg-Task-R2" in df.columns:
            df["AA-R2"] = df["Avg-Task-R2"]
        if save_path:
            df.to_csv(save_path, index=False)
            print(f"\n对比结果已保存至: {save_path}")
        return df
