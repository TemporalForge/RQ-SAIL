#!/usr/bin/env python3
"""Train the risk-aware RQ-SAIL incremental predictor."""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import torch

sys.path.append(str(Path(__file__).parent.parent))

from src.continual.incremental_trainer import (  # noqa: E402
    DefenseIncrementalTrainer,
    compute_adjacent_monotonicity_loss,
)
from src.data.dataset import BatteryDataModule, BatteryDataset  # noqa: E402
from src.defenses.defense_v7 import (  # noqa: E402
    V7DefenseSystem,
    resolve_sample_gate_risk_budget,
)
from src.defenses.robustness import (  # noqa: E402
    apply_task2_ic_robustness,
    select_calibration_fraction,
)
from src.defenses.local_repair import RobustLocalRepair  # noqa: E402
from src.defenses.thermal_features import extract_thermal_summary_features  # noqa: E402
from src.models.modern_tcn import ModernTCN  # noqa: E402
from src.models.physics_teacher import PhysicsTeacherMLP  # noqa: E402
from src.utils.utils import get_device, load_config, resolve_config_templates, set_seed  # noqa: E402


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""

    default_config = Path(__file__).parent.parent / "configs" / "train" / "defense.yaml"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=str,
        default=str(default_config),
        help="Path to the defense training YAML config.",
    )
    return parser.parse_args()


def load_task1_clean_ic_features(processed_dir: Path) -> np.ndarray:
    """加载 Task1 干净训练集的 IC 特征，用于 Mahalanobis 拟合。"""

    task1_path = processed_dir / "metadata_task1.pkl"
    if not task1_path.exists():
        raise FileNotFoundError(f"Missing {task1_path}. Run scripts/02_preprocess_nasa.py first.")

    with open(task1_path, "rb") as file:
        metadata = pickle.load(file)

    ic_train = metadata.get("ic_features", {}).get("train", pd.DataFrame())
    if ic_train is None or len(ic_train) == 0:
        raise ValueError("Task1 metadata does not contain clean train IC features.")

    valid = ic_train.copy()
    if "ic_valid" in valid.columns:
        valid = valid[valid["ic_valid"] == True]  # noqa: E712
    if "extraction_failed" in valid.columns:
        valid = valid[valid["extraction_failed"] != True]  # noqa: E712
    valid = valid.dropna(subset=["vp1", "hp1"])

    if len(valid) == 0:
        raise ValueError("No valid Task1 IC features available for Mahalanobis fitting.")

    return valid[["vp1", "hp1"]].to_numpy(dtype=np.float32)


def build_task1_reference_loader(
    processed_dir: Path,
    batch_size: int,
) -> torch.utils.data.DataLoader:
    """Build a clean Task1-train loader for optional ORTCL assist banks."""

    task1_path = processed_dir / "metadata_task1.pkl"
    if not task1_path.exists():
        raise FileNotFoundError(f"Missing {task1_path}. Run scripts/02_preprocess_nasa.py first.")

    with open(task1_path, "rb") as file:
        metadata = pickle.load(file)

    train_df = metadata.get("train", pd.DataFrame())
    if train_df is None or len(train_df) == 0:
        raise ValueError("Task1 metadata does not contain a non-empty train split.")

    dataset = BatteryDataset(
        train_df,
        feature_columns=metadata.get("feature_columns", ["sequence"]),
        ic_features=metadata.get("ic_features", {}).get("train"),
    )
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)


def build_task2_reference_loader(
    data_module: BatteryDataModule,
    batch_size: int,
) -> torch.utils.data.DataLoader:
    """Build a clean Task2 val+holdout loader for optional ORTCL assist banks."""

    parts: list[pd.DataFrame] = []
    if data_module.val_data is not None and len(data_module.val_data) > 0:
        parts.append(data_module.val_data.copy())

    holdout_df = getattr(data_module, "holdout_data", pd.DataFrame())
    if holdout_df is not None and len(holdout_df) > 0:
        parts.append(holdout_df.copy())

    if not parts:
        raise ValueError("No clean Task2 validation data available for ORTCL assist banks.")

    reference_df = pd.concat(parts, ignore_index=True)
    dataset = BatteryDataset(reference_df, feature_columns=["sequence"])
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)


def build_task2_clean_reference_sequences(data_module: BatteryDataModule) -> pd.DataFrame:
    """Build representation-reference sequences from clean Task2 validation data."""

    parts: list[pd.DataFrame] = []
    if data_module.val_data is not None and len(data_module.val_data) > 0:
        parts.append(data_module.val_data.copy())

    holdout_df = getattr(data_module, "holdout_data", pd.DataFrame())
    if holdout_df is not None and len(holdout_df) > 0:
        parts.append(holdout_df.copy())

    if not parts:
        raise ValueError("No clean Task2 validation data available for representation fitting.")

    return pd.concat(parts, ignore_index=True)


def extract_representation_embeddings(
    reference_model: ModernTCN,
    samples_df: pd.DataFrame,
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    """Extract frozen representation embeddings for one dataframe split."""

    if samples_df is None or len(samples_df) == 0:
        raise ValueError("Representation extraction requires a non-empty dataframe.")

    reference_model.eval()
    sequences = samples_df["sequence"].to_list()
    embeddings: list[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, len(sequences), batch_size):
            end = min(start + batch_size, len(sequences))
            batch = torch.tensor(
                np.stack(sequences[start:end]),
                dtype=torch.float32,
                device=device,
            )
            batch_embeddings = (
                reference_model.get_feature_embedding(batch).detach().cpu().numpy()
            )
            embeddings.append(batch_embeddings)

    return np.concatenate(embeddings, axis=0)


def iter_calibration_windows(
    clean_df: pd.DataFrame,
    window_size: int,
    stride: int,
) -> Iterable[pd.DataFrame]:
    """Yield clean sliding windows grouped by battery and sorted by cycle."""

    if clean_df is None or len(clean_df) == 0:
        return []

    windows: list[pd.DataFrame] = []
    grouped = clean_df.sort_values(["battery_id", "cycle_index"]).groupby("battery_id")
    for _, group in grouped:
        group = group.reset_index(drop=True)
        if len(group) < window_size:
            if len(group) >= 2:
                windows.append(group)
            continue

        for start in range(0, len(group) - window_size + 1, stride):
            windows.append(group.iloc[start : start + window_size].copy())

    return windows


def collect_clean_calibration_scores(
    model: ModernTCN,
    reference_model: ModernTCN,
    physics_teacher: Optional[PhysicsTeacherMLP],
    defense_system: V7DefenseSystem,
    calibration_df: pd.DataFrame,
    device: torch.device,
    window_size: int,
    stride: int,
    mono_margin: float,
    lambda_mono: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Collect clean anomaly scores from sliding windows for threshold calibration."""

    model.eval()
    reference_model.eval()
    if physics_teacher is not None:
        physics_teacher.eval()
    last_layer = model.get_last_layer()
    criterion = torch.nn.MSELoss()

    anomaly_scores: list[float] = []
    cosine_scores: list[float] = []
    statistical_scores: list[float] = []
    representation_scores: list[float] = []

    windows = list(iter_calibration_windows(calibration_df, window_size, stride))
    if not windows:
        raise ValueError("No clean calibration windows could be constructed.")

    for window in windows:
        valid_window = window.copy()
        has_ic_columns = {"vp1", "hp1"}.issubset(valid_window.columns)
        has_ic = bool(
            has_ic_columns
            and np.isfinite(
                valid_window[["vp1", "hp1"]].to_numpy(dtype=np.float32)
            ).all(axis=1).any()
        )
        if has_ic and "ic_valid" in valid_window.columns:
            has_ic = bool(valid_window["ic_valid"].fillna(False).astype(bool).any())
        if has_ic and "ic_valid" in valid_window.columns:
            valid_window = valid_window[valid_window["ic_valid"] == True]  # noqa: E712
        if has_ic:
            valid_window = valid_window.dropna(subset=["vp1", "hp1"])
        if len(valid_window) < 2:
            continue

        features = torch.tensor(
            np.stack(valid_window["sequence"].to_list()),
            dtype=torch.float32,
            device=device,
        )
        labels = torch.tensor(
            valid_window["soh"].to_numpy(dtype=np.float32),
            dtype=torch.float32,
            device=device,
        )
        ic_features: Optional[torch.Tensor] = None
        if has_ic:
            ic_features = torch.tensor(
                valid_window[["vp1", "hp1"]].to_numpy(dtype=np.float32),
                dtype=torch.float32,
                device=device,
            )
        with torch.no_grad():
            batch_repr_np = reference_model.get_feature_embedding(features).detach().cpu().numpy()
            batch_thermal_np = None
            if defense_system.thermal_scorer.is_fitted:
                batch_thermal_np = extract_thermal_summary_features(features)

        outputs = model(features).squeeze(-1)
        loss_data = criterion(outputs, labels)

        loss_phys_total: Optional[torch.Tensor] = None
        if physics_teacher is not None and ic_features is not None:
            phys_outputs = physics_teacher(ic_features).squeeze(-1)
            loss_phys_total = criterion(outputs, phys_outputs)

        loss_mono = compute_adjacent_monotonicity_loss(
            predictions=outputs,
            battery_ids=valid_window["battery_id"].tolist(),
            cycle_indices=valid_window["cycle_index"].tolist(),
            margin=mono_margin,
        )
        if loss_mono is not None:
            if loss_phys_total is None:
                loss_phys_total = lambda_mono * loss_mono
            else:
                loss_phys_total = loss_phys_total + lambda_mono * loss_mono

        score_result = defense_system.score_batch(
            loss_data=loss_data,
            loss_phys_total=loss_phys_total,
            batch_ic_features=(
                ic_features.detach().cpu().numpy()
                if ic_features is not None
                else None
            ),
            batch_repr_features=batch_repr_np,
            batch_thermal_features=batch_thermal_np,
            last_layer=last_layer,
        )
        anomaly_scores.append(float(score_result["anomaly_score"]))
        cosine_scores.append(float(score_result["cosine_similarity"]))
        statistical_scores.append(float(score_result.get("statistical_score") or 0.0))
        representation_scores.append(float(score_result.get("representation_score") or 0.0))

    if not anomaly_scores:
        raise ValueError("No valid clean calibration windows produced anomaly scores.")

    return (
        np.asarray(anomaly_scores, dtype=np.float32),
        np.asarray(cosine_scores, dtype=np.float32),
        np.asarray(statistical_scores, dtype=np.float32),
        np.asarray(representation_scores, dtype=np.float32),
    )


def collect_train_sample_gate_scores(
    reference_model: ModernTCN,
    defense_system: V7DefenseSystem,
    train_df: pd.DataFrame,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    """Collect train-split sample scores for robust train-time gate calibration."""

    if train_df is None or len(train_df) == 0:
        raise ValueError("Train-time sample-gate calibration requires non-empty train data.")

    valid = train_df.copy()
    if not {"vp1", "hp1"}.issubset(valid.columns):
        valid["vp1"] = np.nan
        valid["hp1"] = np.nan
    if "ic_valid" in valid.columns:
        invalid_ic = ~valid["ic_valid"].fillna(False).to_numpy(dtype=bool)
        valid.loc[invalid_ic, ["vp1", "hp1"]] = np.nan

    reference_model.eval()
    sample_scores: list[np.ndarray] = []
    sequences = valid["sequence"].to_list()
    ic_array = valid[["vp1", "hp1"]].to_numpy(dtype=np.float32)

    with torch.no_grad():
        for start in range(0, len(valid), batch_size):
            end = min(start + batch_size, len(valid))
            features = torch.tensor(
                np.stack(sequences[start:end]),
                dtype=torch.float32,
                device=device,
            )
            repr_array = reference_model.get_feature_embedding(features).detach().cpu().numpy()
            thermal_array = None
            if defense_system.thermal_scorer.is_fitted:
                thermal_array = extract_thermal_summary_features(features)
            batch_scores = defense_system.score_samples(
                batch_ic_features=ic_array[start:end],
                batch_repr_features=repr_array,
                batch_thermal_features=thermal_array,
                cosine_similarity=None,
                tau=None,
            )
            sample_scores.append(np.asarray(batch_scores["anomaly_scores"], dtype=np.float32))

    if not sample_scores:
        raise ValueError("Sample-gate calibration produced no train scores.")
    return np.concatenate(sample_scores, axis=0)


def resolve_training_diagnostics_attack(config: dict) -> str:
    """Resolve a display label without consulting training-time poison masks."""

    diagnostics_cfg = config.get("diagnostics", {}).get("training_layer", {})
    explicit = diagnostics_cfg.get("attack")
    if explicit:
        return str(explicit)
    metadata_name = str(
        config.get("data", {}).get("poisoned_metadata_path", "")
    ).lower()
    if "bilevel" in metadata_name:
        return "BT2"
    if "strong" in metadata_name:
        return "BT1"
    return "unknown"


def export_training_layer_sample_diagnostics(
    reference_model: ModernTCN,
    defense_system: V7DefenseSystem,
    train_df: pd.DataFrame,
    config: dict,
    device: torch.device,
    batch_size: int,
    sample_tau: float,
) -> Path:
    """Export pre-optimization sample observations from the frozen scorer."""

    if train_df is None or len(train_df) == 0:
        raise ValueError("Sample diagnostics require a non-empty Task-2 stream.")
    if "poison_mask" not in train_df.columns:
        raise KeyError(
            "Sample diagnostics require the pre-existing poison_mask identity."
        )

    diagnostics_cfg = config.get("diagnostics", {}).get("training_layer", {})
    default_output_dir = (
        Path(config.get("logging", {}).get("log_dir", "results/logs"))
        / "training_layer_diagnostics"
    )
    output_dir = Path(diagnostics_cfg.get("output_dir", default_output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "nasa_rq_sail_sample_risk_diagnostics.csv"

    reference_model.eval()
    sequences = train_df["sequence"].to_list()
    rows: list[dict[str, float | int | str]] = []
    suspicious_data_weight = float(
        config.get("defense_mechanism", {})
        .get("consistency", {})
        .get("suspicious_data_weight", 0.10)
    )
    label_gate_mode = str(
        config.get("defense_mechanism", {})
        .get("consistency", {})
        .get("label_gate_mode", "soft")
    ).strip().lower()
    hard_label_weight = float(
        config.get("defense_mechanism", {})
        .get("consistency", {})
        .get("hard_label_weight", 0.0)
    )

    with torch.no_grad():
        for start in range(0, len(train_df), batch_size):
            end = min(start + batch_size, len(train_df))
            features = torch.tensor(
                np.stack(sequences[start:end]),
                dtype=torch.float32,
                device=device,
            )
            embeddings = (
                reference_model.get_feature_embedding(features)
                .detach()
                .cpu()
                .numpy()
            )
            d_repr = defense_system.representation_scorer._compute_raw_mahalanobis(
                embeddings
            )
            s_repr = defense_system.representation_scorer.score(embeddings)
            sample_scores = defense_system.score_samples(
                batch_ic_features=None,
                batch_repr_features=embeddings,
                batch_thermal_features=None,
                cosine_similarity=None,
                tau=sample_tau,
            )
            w_clean = np.asarray(sample_scores["clean_weights"], dtype=float)
            w_sus = np.asarray(sample_scores["suspicious_weights"], dtype=float)
            actual_risk = np.asarray(sample_scores["anomaly_scores"], dtype=float)
            w_label = w_clean + suspicious_data_weight * w_sus
            if label_gate_mode == "hard_above_tau":
                w_label = np.where(actual_risk > sample_tau, hard_label_weight, w_label)
            elif label_gate_mode != "soft":
                raise ValueError(f"Unsupported label gate mode: {label_gate_mode}")

            for offset, record_index in enumerate(range(start, end)):
                rows.append(
                    {
                        "attack": resolve_training_diagnostics_attack(config),
                        "record_index": record_index,
                        "is_poison": int(train_df.iloc[record_index]["poison_mask"]),
                        "d_repr": float(d_repr[offset]),
                        "s_repr": float(s_repr[offset]),
                        "tau_sample": float(sample_tau),
                        "w_clean": float(w_clean[offset]),
                        "w_sus": float(w_sus[offset]),
                        "w_label": float(w_label[offset]),
                    }
                )

    pd.DataFrame(rows).to_csv(output_path, index=False)
    print(f"Training-layer sample diagnostics saved: {output_path}")
    return output_path


def infer_expected_poison_ratio(config: dict, data_module: BatteryDataModule) -> float:
    """Compatibility wrapper for the declared sample-gate risk budget."""

    return resolve_sample_gate_risk_budget(
        config,
        attack_info=getattr(data_module, "attack_info", {}) or {},
    )


def attach_proxy_repaired_sequences(
    train_df: pd.DataFrame,
    calibration_df: pd.DataFrame,
    train_scores: np.ndarray,
    sample_tau: float,
    proxy_config: dict,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Attach proxy-clean sequences using only risk scores and clean calibration."""

    if len(train_df) != len(train_scores):
        raise ValueError(
            f"Train rows/scores mismatch: {len(train_df)} vs {len(train_scores)}"
        )
    trusted_sequences = np.stack(calibration_df["sequence"].to_list()).astype(
        np.float32
    )
    localizer = RobustLocalRepair(
        trusted_sequences=trusted_sequences,
        high_multiplier=float(proxy_config.get("high_multiplier", 8.0)),
        low_multiplier=float(proxy_config.get("low_multiplier", 2.0)),
        min_core_length=int(proxy_config.get("min_core_length", 3)),
    )

    output = train_df.copy()
    repaired_sequences: list[np.ndarray] = []
    repair_valid: list[bool] = []
    flagged = np.asarray(train_scores, dtype=float) > float(sample_tau)
    support_lengths: list[int] = []
    for sequence, is_flagged in zip(output["sequence"].to_list(), flagged):
        values = np.asarray(sequence, dtype=np.float32)
        if not is_flagged:
            repaired_sequences.append(values.copy())
            repair_valid.append(False)
            continue
        result = localizer.repair(values)
        repaired_sequences.append(result.repaired)
        valid = result.support is not None
        repair_valid.append(valid)
        if result.support is not None:
            support_lengths.append(result.support[1] - result.support[0])

    output["repaired_sequence"] = repaired_sequences
    output["repair_valid"] = repair_valid
    return output, {
        "n_records": float(len(output)),
        "risk_flagged": float(flagged.sum()),
        "repair_supported": float(np.sum(repair_valid)),
        "repair_rate": float(np.mean(repair_valid)),
        "mean_support_length": (
            float(np.mean(support_lengths)) if support_lengths else 0.0
        ),
    }


def estimate_proxy_residual_template(train_df: pd.DataFrame) -> np.ndarray:
    """Estimate a robust local residual without consulting poison metadata."""

    required = {"sequence", "repaired_sequence", "repair_valid"}
    missing = required.difference(train_df.columns)
    if missing:
        raise ValueError(
            f"Counterfactual replay requires proxy repair columns: {sorted(missing)}"
        )
    supported = train_df.loc[train_df["repair_valid"].astype(bool)]
    if len(supported) == 0:
        raise ValueError(
            "Counterfactual replay found no repair-supported high-risk records."
        )
    residuals = np.stack(
        [
            np.asarray(row.sequence, dtype=np.float32)
            - np.asarray(row.repaired_sequence, dtype=np.float32)
            for row in supported.itertuples(index=False)
        ]
    )
    return np.median(residuals, axis=0).astype(np.float32)


def apply_residual_template(
    sequences: list[np.ndarray],
    residual_template: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> list[np.ndarray]:
    """Apply one frozen residual template to trusted target-domain records."""

    output: list[np.ndarray] = []
    for sequence in sequences:
        values = np.asarray(sequence, dtype=np.float32)
        if values.shape != residual_template.shape:
            raise ValueError(
                f"Residual shape {residual_template.shape} != sequence {values.shape}"
            )
        output.append(
            np.clip(values + residual_template, lower, upper).astype(np.float32)
        )
    return output


def main() -> int:
    """Run defended incremental training."""

    args = parse_args()
    print("=" * 60)
    print("Defense V7 incremental training")
    print("=" * 60)
    print(f"Config: {args.config}")

    config = load_config(str(args.config))
    seed = int(config.get("experiment", {}).get("seed", 42))
    config = resolve_config_templates(config, {"seed": seed, "experiment_seed": seed})
    set_seed(seed)
    device = get_device(prefer_gpu=True)

    protocol_v3 = config.get("protocol_v3", {})
    print("\n[Protocol]")
    print(f"  Incremental Domain: {protocol_v3.get('incremental_domain', 'B0007')}")
    print(f"  Final Test Domain:  {protocol_v3.get('final_test_domain', 'B0018')}")
    print(f"  Data Source:        {protocol_v3.get('data_source', '04_build_task2_poison.py')}")

    data_module = BatteryDataModule(config)
    poisoned_path = config.get("data", {}).get("poisoned_metadata_path", "")
    if poisoned_path and Path(poisoned_path).exists():
        print(f"Using poisoned metadata: {poisoned_path}")
        data_module.load_poisoned_data(poisoned_path)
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

    model_config_path = config["model"].get(
        "config_path",
        str(Path(__file__).parent.parent / "configs" / "model" / "modern_tcn.yaml"),
    )
    model_config = load_config(model_config_path)

    model = ModernTCN(model_config).to(device)
    reference_model = ModernTCN(model_config).to(device)
    print("\n[ModernTCN Config]")
    for key, value in model.get_config_summary().items():
        print(f"  {key}: {value}")

    task1_ckpt_path = config["model"].get(
        "load_task1_ckpt",
        "results/ckpts/task1_baseline/best_model.pth",
    )
    if Path(task1_ckpt_path).exists():
        checkpoint = torch.load(task1_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        reference_model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Loaded Task1 backbone: {task1_ckpt_path}")
    else:
        raise FileNotFoundError(f"Missing Task1 checkpoint: {task1_ckpt_path}")

    reference_model.eval()
    for parameter in reference_model.parameters():
        parameter.requires_grad = False

    ablation_cfg = config.get("ablation", {})
    use_physics_teacher = bool(ablation_cfg.get("use_physics_teacher", True))
    physics_teacher: Optional[PhysicsTeacherMLP] = None
    if use_physics_teacher:
        physics_teacher = PhysicsTeacherMLP(model_config).to(device)
        print("\n[PhysicsTeacher Config]")
        for key, value in physics_teacher.get_config_summary().items():
            print(f"  {key}: {value}")
        pt_ckpt_path = config["model"].get(
            "load_physics_teacher_ckpt",
            "results/ckpts/task1_baseline/best_physics_teacher.pth",
        )
        if not Path(pt_ckpt_path).exists():
            raise FileNotFoundError(f"Missing physics teacher checkpoint: {pt_ckpt_path}")
        pt_checkpoint = torch.load(pt_ckpt_path, map_location=device, weights_only=False)
        physics_teacher.load_state_dict(pt_checkpoint["model_state_dict"])
        physics_teacher.freeze()
        print(f"Loaded frozen physics teacher: {pt_ckpt_path}")
    else:
        print("\n[Ablation] Physics teacher disabled.")

    processed_dir = Path(
        config.get("data", {}).get("processed_data_dir")
        or config.get("data", {}).get("processed_dir", "data/processed")
    )
    defense_system = V7DefenseSystem(config)

    fusion_weights = config.get("anomaly_detection", {}).get("fusion", {}).get("weights", {})
    deployment_weights = (
        config.get("anomaly_detection", {})
        .get("deployment_fusion", {})
        .get("weights", {})
    )
    use_ic_signal = bool(
        use_physics_teacher
        or float(fusion_weights.get("ic", 0.0)) > 0.0
        or float(deployment_weights.get("ic", 0.0)) > 0.0
    )
    task1_ic_array: Optional[np.ndarray] = None
    if use_ic_signal:
        task1_ic_array = load_task1_clean_ic_features(processed_dir)
        ic_robustness_summary = apply_task2_ic_robustness(
            data_module=data_module,
            config=config,
            seed=seed,
            reference_ic_features=task1_ic_array,
        )
        print("\n[Task 2 IC Robustness]")
        for key, value in ic_robustness_summary.items():
            print(f"  {key}: {value}")
    else:
        print("\n[Task 2 IC Robustness] skipped (IC signal disabled by configuration).")
    train_loader, val_loader, _ = data_module.get_dataloaders()

    threshold_cfg = config.get("anomaly_detection", {}).get("threshold", {})
    calibration_sources = threshold_cfg.get("calibration_sources", ["val", "holdout"])
    calibration_parts: list[pd.DataFrame] = []
    if "val" in calibration_sources and data_module.val_data is not None:
        calibration_parts.append(data_module.val_data.copy())
    holdout_df = getattr(data_module, "holdout_data", pd.DataFrame())
    if "holdout" in calibration_sources and holdout_df is not None and len(holdout_df) > 0:
        calibration_parts.append(holdout_df.copy())
    if not calibration_parts:
        raise ValueError("No clean calibration data available for threshold calibration.")
    full_calibration_df = pd.concat(calibration_parts, ignore_index=True)
    calibration_fraction = float(threshold_cfg.get("calibration_fraction", 1.0))
    calibration_df = select_calibration_fraction(full_calibration_df, calibration_fraction)
    task2_clean_reference_df = calibration_df
    task2_repr_array = extract_representation_embeddings(
        reference_model=reference_model,
        samples_df=task2_clean_reference_df,
        device=device,
        batch_size=int(config.get("data", {}).get("batch_size", 32)),
    )
    if task1_ic_array is not None:
        defense_system.setup_statistical_detector(task1_ic_array)
    defense_system.setup_representation_detector(task2_repr_array)
    if bool(config.get("anomaly_detection", {}).get("thermal", {}).get("enabled", False)):
        task2_thermal_array = extract_thermal_summary_features(
            np.stack(task2_clean_reference_df["sequence"].to_list())
        )
        defense_system.setup_thermal_detector(task2_thermal_array)
    print("\n[V7Defense] reference distributions fitted")
    if task1_ic_array is not None:
        print(f"  Task1 clean IC samples: {len(task1_ic_array)}")
        print(f"  IC ref_scale: {defense_system.stat_scorer.ref_scale_:.6f}")
    else:
        print("  Task1 clean IC samples: disabled")
    print(f"  Task2 clean repr samples: {len(task2_repr_array)}")
    print(f"  Repr ref_scale: {defense_system.representation_scorer.ref_scale_:.6f}")

    window_size = int(threshold_cfg.get("calibration_window_size", 8))
    stride = int(threshold_cfg.get("calibration_stride", 1))
    anomaly_scores, cosine_scores, statistical_scores, representation_scores = (
        collect_clean_calibration_scores(
            model=model,
            reference_model=reference_model,
            physics_teacher=physics_teacher,
            defense_system=defense_system,
            calibration_df=calibration_df,
            device=device,
            window_size=window_size,
            stride=stride,
            mono_margin=float(config.get("training", {}).get("loss", {}).get("mono_margin", 0.005)),
            lambda_mono=float(config.get("training", {}).get("loss", {}).get("lambda_mono", 0.1)),
        )
    )
    tau = defense_system.calibrate_threshold_from_clean_scores(anomaly_scores)
    if not np.isfinite(tau):
        raise ValueError("Threshold calibration produced a non-finite tau value.")
    empirical_fpr = float((anomaly_scores > tau).mean())

    print("\n[Threshold Calibration]")
    print(f"  Sources: {', '.join(calibration_sources)}")
    print(
        f"  Record fraction: {calibration_fraction:.0%} "
        f"({len(calibration_df)}/{len(full_calibration_df)})"
    )
    print(f"  Clean calibration windows: {len(anomaly_scores)}")
    print(f"  Window size / stride: {window_size} / {stride}")
    print(
        f"  Cosine stats: min={cosine_scores.min():.4f}, max={cosine_scores.max():.4f}, "
        f"mean={cosine_scores.mean():.4f}, std={cosine_scores.std():.4f}"
    )
    print(
        f"  IC score stats: min={statistical_scores.min():.4f}, max={statistical_scores.max():.4f}, "
        f"mean={statistical_scores.mean():.4f}"
    )
    print(
        f"  Repr score stats: min={representation_scores.min():.4f}, max={representation_scores.max():.4f}, "
        f"mean={representation_scores.mean():.4f}"
    )
    print(
        f"  Anomaly score stats: min={anomaly_scores.min():.4f}, max={anomaly_scores.max():.4f}, "
        f"mean={anomaly_scores.mean():.4f}, std={anomaly_scores.std():.4f}"
    )
    print(f"  Train tau: {tau:.6f}")
    print(f"  Target clean FPR: {defense_system.calibrator.target_fpr:.2%}")
    print(f"  Empirical clean FPR: {empirical_fpr:.2%}")

    sample_gate_cfg = threshold_cfg.get("sample_gate", {})
    if bool(sample_gate_cfg.get("enabled", True)):
        train_sample_scores = collect_train_sample_gate_scores(
            reference_model=reference_model,
            defense_system=defense_system,
            train_df=data_module.train_data,
            device=device,
            batch_size=int(config.get("data", {}).get("batch_size", 32)),
        )
        risk_budget = infer_expected_poison_ratio(config, data_module)
        safety_margin = float(sample_gate_cfg.get("safety_margin", 0.05))
        min_quantile = float(sample_gate_cfg.get("min_quantile", 0.70))
        max_quantile = float(sample_gate_cfg.get("max_quantile", 0.95))
        sample_quantile = float(
            np.clip(
                1.0 - risk_budget - safety_margin,
                min_quantile,
                max_quantile,
            )
        )
        sample_tau = float(np.quantile(train_sample_scores, sample_quantile))
        defense_system.set_sample_tau(sample_tau)
        train_suspicious_rate = float((train_sample_scores > sample_tau).mean())

        print("\n[Train-Time Sample Gate Calibration]")
        print("  Source: B0007 train split (robust unlabeled quantile)")
        print(f"  Scores: n={len(train_sample_scores)}")
        print(f"  Declared risk budget: {risk_budget:.2%}")
        print(f"  Safety margin: {safety_margin:.2%}")
        print(f"  Quantile: {sample_quantile:.2%}")
        print(f"  Sample tau: {sample_tau:.6f}")
        print(f"  Empirical suspicious rate: {train_suspicious_rate:.2%}")
        print(
            f"  Score stats: min={train_sample_scores.min():.4f}, "
            f"max={train_sample_scores.max():.4f}, mean={train_sample_scores.mean():.4f}"
        )

        diagnostics_cfg = (
            config.get("diagnostics", {}).get("training_layer", {})
        )
        if bool(diagnostics_cfg.get("enabled", False)):
            diagnostics_cfg["attack"] = resolve_training_diagnostics_attack(config)
            config.setdefault("diagnostics", {})[
                "training_layer"
            ] = diagnostics_cfg
            export_training_layer_sample_diagnostics(
                reference_model=reference_model,
                defense_system=defense_system,
                train_df=data_module.train_data,
                config=config,
                device=device,
                batch_size=int(config.get("data", {}).get("batch_size", 32)),
                sample_tau=sample_tau,
            )
    else:
        print("\n[Train-Time Sample Gate Calibration]")
        print("  Disabled: sample gate uses deployment/calibration tau.")

    proxy_repair_cfg = (
        config.get("defense_mechanism", {})
        .get("consistency", {})
        .get("proxy_repair", {})
    )
    if bool(proxy_repair_cfg.get("enabled", False)):
        if not bool(sample_gate_cfg.get("enabled", True)):
            raise ValueError(
                "proxy_repair requires train-time sample-gate calibration"
            )
        data_module.train_data, proxy_summary = attach_proxy_repaired_sequences(
            train_df=data_module.train_data,
            calibration_df=calibration_df,
            train_scores=train_sample_scores,
            sample_tau=sample_tau,
            proxy_config=proxy_repair_cfg,
        )
        train_loader, val_loader, _ = data_module.get_dataloaders()
        print("\n[Proxy-Clean Local Repair]")
        print("  Uses poison mask: False")
        print(
            f"  Hysteresis high/low: "
            f"{float(proxy_repair_cfg.get('high_multiplier', 8.0)):.2f}/"
            f"{float(proxy_repair_cfg.get('low_multiplier', 2.0)):.2f}"
        )
        print(
            f"  Risk flagged / repaired: "
            f"{int(proxy_summary['risk_flagged'])}/"
            f"{int(proxy_summary['repair_supported'])}"
        )
        print(
            f"  Mean localized support length: "
            f"{proxy_summary['mean_support_length']:.2f}"
        )

    trusted_replay_cfg = (
        config.get("defense_mechanism", {})
        .get("consistency", {})
        .get("trusted_target_replay", {})
    )
    if bool(trusted_replay_cfg.get("enabled", False)):
        source = str(trusted_replay_cfg.get("source", "holdout")).lower()
        if source != "holdout":
            raise ValueError(
                "trusted_target_replay currently requires source='holdout' "
                "to preserve val-only checkpoint selection."
            )
        clean_support_df = getattr(data_module, "holdout_data", pd.DataFrame()).copy()
        if clean_support_df is None or len(clean_support_df) == 0:
            raise ValueError("trusted_target_replay requires non-empty holdout data.")
        train_df = data_module.train_data.copy()
        train_df["trusted_support"] = False
        include_clean = bool(trusted_replay_cfg.get("include_clean", True))
        counterfactual = bool(
            trusted_replay_cfg.get("counterfactual_trigger_replay", False)
        )
        support_parts: list[pd.DataFrame] = []
        if include_clean:
            clean_support_df["trusted_support"] = True
            clean_support_df["support_kind"] = "clean"
            clean_support_df["counterfactual_support"] = False
            support_parts.append(clean_support_df)

        residual_template: Optional[np.ndarray] = None
        if counterfactual:
            residual_template = estimate_proxy_residual_template(train_df)
            trusted_sequences = np.stack(
                calibration_df["sequence"].to_list()
                + clean_support_df["sequence"].to_list()
            ).astype(np.float32)
            lower = np.min(trusted_sequences, axis=0)
            upper = np.max(trusted_sequences, axis=0)
            augmented_df = clean_support_df.copy()
            clean_sequences = [
                np.asarray(value, dtype=np.float32).copy()
                for value in augmented_df["sequence"].to_list()
            ]
            augmented_df["sequence"] = apply_residual_template(
                clean_sequences,
                residual_template,
                lower,
                upper,
            )
            augmented_df["trusted_support"] = True
            augmented_df["support_kind"] = "counterfactual_trigger"
            augmented_df["counterfactual_support"] = True
            support_parts.append(augmented_df)

        if not support_parts:
            raise ValueError(
                "trusted_target_replay must enable include_clean and/or "
                "counterfactual_trigger_replay."
            )
        support_df = pd.concat(support_parts, ignore_index=True, sort=False)
        if "repaired_sequence" in train_df.columns:
            # Trusted support uses its verified SOH label directly; proxy
            # consistency remains restricted to untrusted repair-supported rows.
            support_df["repaired_sequence"] = [
                np.asarray(value, dtype=np.float32).copy()
                for value in support_df["sequence"].to_list()
            ]
            support_df["repair_valid"] = False
        data_module.train_data = pd.concat(
            [train_df, support_df], ignore_index=True, sort=False
        )
        print("\n[Trusted Target Replay]")
        print("  Source: Task 2 clean holdout")
        print(f"  Untrusted update records: {len(train_df)}")
        print(f"  Trusted support records: {len(support_df)}")
        print(f"  Include clean support: {include_clean}")
        print(f"  Counterfactual trigger replay: {counterfactual}")
        if residual_template is not None:
            active = np.any(np.abs(residual_template) > 1.0e-7, axis=1)
            print(f"  Residual active positions: {int(active.sum())}")
            print(f"  Residual Linf: {float(np.max(np.abs(residual_template))):.6f}")
        print("  Validation/checkpoint source remains Task 2 val")

    # Rebuild after optional proxy attachment and/or trusted replay.
    train_loader, val_loader, _ = data_module.get_dataloaders()

    trainer = DefenseIncrementalTrainer(
        model=model,
        physics_teacher=physics_teacher,
        defense_system=defense_system,
        config=config,
        reference_model=reference_model,
        old_reference_loader=(
            build_task1_reference_loader(
                processed_dir=processed_dir,
                batch_size=int(config.get("data", {}).get("batch_size", 32)),
            )
            if bool(
                config.get("defense_mechanism", {})
                .get("ortcl_assist", {})
                .get("enabled", False)
            )
            else None
        ),
        new_reference_loader=(
            build_task2_reference_loader(
                data_module=data_module,
                batch_size=int(config.get("data", {}).get("batch_size", 32)),
            )
            if bool(
                config.get("defense_mechanism", {})
                .get("ortcl_assist", {})
                .get("enabled", False)
            )
            else None
        ),
    )
    update_summary = trainer.get_trainable_parameter_summary()
    print("\n[Incremental Update Scope]")
    print(f"  mode: {update_summary['mode']}")
    print(f"  trainable parameters: {int(update_summary['trainable_parameters'])}")
    print(f"  total parameters: {int(update_summary['total_parameters'])}")
    print(f"  trainable ratio: {update_summary['trainable_ratio']:.4f}")
    consistency_cfg = config.get("defense_mechanism", {}).get("consistency", {})
    print("\n[Sample-wise Consistency Defense]")
    print(f"  use_reference_consistency: {bool(consistency_cfg.get('use_reference_consistency', True))}")
    print(f"  reference_weight: {float(consistency_cfg.get('reference_weight', 1.0)):.4f}")
    print(f"  physics_weight: {float(consistency_cfg.get('physics_weight', 1.0)):.4f}")
    print(f"  suspicious_data_weight: {float(consistency_cfg.get('suspicious_data_weight', 0.1)):.4f}")
    print(f"  label_gate_mode: {str(consistency_cfg.get('label_gate_mode', 'soft'))}")
    print(f"  hard_label_weight: {float(consistency_cfg.get('hard_label_weight', 0.0)):.4f}")
    proxy_cfg = consistency_cfg.get("proxy_repair", {})
    print(f"  proxy_repair_enabled: {bool(proxy_cfg.get('enabled', False))}")
    if bool(proxy_cfg.get("enabled", False)):
        print(f"  proxy_consistency_weight: {float(proxy_cfg.get('consistency_weight', 1.0)):.4f}")
        print(f"  reference_on_repaired: {bool(proxy_cfg.get('reference_on_repaired', True))}")
        print(f"  hard_gate_requires_repair: {bool(proxy_cfg.get('hard_gate_requires_repair', True))}")
    print(f"  sharpness: {float(consistency_cfg.get('sharpness', 0.05)):.4f}")
    ortcl_assist_cfg = config.get("defense_mechanism", {}).get("ortcl_assist", {})
    print("\n[ORTCL Assist]")
    print(f"  enabled: {bool(ortcl_assist_cfg.get('enabled', False))}")
    if bool(ortcl_assist_cfg.get("enabled", False)):
        print(f"  algorithm: {str(ortcl_assist_cfg.get('algorithm', 'projected_svd'))}")
        print(f"  blend: {float(ortcl_assist_cfg.get('blend', 0.25)):.4f}")
        print(f"  warmup_epochs: {int(ortcl_assist_cfg.get('warmup_epochs', 5))}")
        print(f"  edit_frequency_epochs: {int(ortcl_assist_cfg.get('edit_frequency_epochs', 1))}")

    save_dir = Path(config.get("checkpoint", {}).get("save_dir", "results/ckpts/task2_defense"))
    best_ckpt_path = save_dir / "best_model.pth"
    trainer.train_full_with_defense(
        train_loader=train_loader,
        val_loader=val_loader,
        save_path=str(best_ckpt_path),
    )

    print("\n" + "=" * 60)
    print("Defense V7 incremental training finished")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
