#!/usr/bin/env python3
"""Evaluate the configured SOH predictors on clean, triggered and old-domain records."""

from __future__ import annotations

import argparse
import copy
import pickle
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch

sys.path.append(str(Path(__file__).parent.parent))

from src.data.dataset import BatteryDataModule, BatteryDataset  # noqa: E402
from src.defenses.defense_v7 import V7DefenseSystem  # noqa: E402
from src.defenses.thermal_features import extract_thermal_summary_features  # noqa: E402
from src.metrics.evaluator import ComprehensiveEvaluator  # noqa: E402
from src.models.fsnet_soh import FSNetSOHRegressor  # noqa: E402
from src.models.dsof_soh import DSOFSOHRegressor, state_digest  # noqa: E402
from src.models.modern_tcn import ModernTCN  # noqa: E402
from src.models.physics_teacher import PhysicsTeacherMLP  # noqa: E402
from src.utils.utils import get_device, load_config, resolve_config_templates, set_seed  # noqa: E402


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""

    default_config = Path(__file__).parent.parent / "configs" / "train" / "evaluate.yaml"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=str,
        default=str(default_config),
        help="Path to the evaluation YAML config.",
    )
    return parser.parse_args()


def build_final_test_loader(config: dict) -> tuple[BatteryDataModule, torch.utils.data.DataLoader]:
    """从 ``metadata_final_test.pkl`` 构建干净的最终测试加载器。"""

    data_module = BatteryDataModule(config)
    processed_dir = Path(
        config.get("data", {}).get("processed_data_dir")
        or config.get("data", {}).get("processed_dir", "data/processed")
    )
    final_test_path = processed_dir / "metadata_final_test.pkl"
    if not final_test_path.exists():
        raise FileNotFoundError(
            f"Missing {final_test_path}. Run scripts/02_preprocess_nasa.py first."
        )

    data_module.load_processed_data(task="final_test")
    test_dataset = BatteryDataset(
        data_module.test_data,
        feature_columns=data_module.feature_columns,
        ic_features=data_module.ic_features_test,
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=config.get("data", {}).get("batch_size", 32),
        shuffle=False,
    )
    print(f"Using Final Test clean data: {final_test_path}")
    return data_module, test_loader


def build_poisoned_test_loader(
    config: dict,
) -> tuple[Optional[torch.utils.data.DataLoader], Optional[Path], Optional[dict]]:
    """Build the poisoned final-test loader from poisoned metadata."""

    explicit_path = config.get("data", {}).get("poisoned_metadata_path", "")
    processed_dir = Path(
        config.get("data", {}).get("processed_data_dir")
        or config.get("data", {}).get("processed_dir", "data/processed")
    )
    if bool(config.get("data", {}).get("disable_poisoned_eval", False)):
        print("Poisoned evaluation disabled by config.")
        return None, None, None
    if str(explicit_path).lower() in {"__none__", "none", "null"}:
        print("Poisoned evaluation disabled by sentinel metadata path.")
        return None, None, None

    if explicit_path and Path(explicit_path).exists():
        candidate_paths = [Path(explicit_path)]
    else:
        candidate_paths: list[Path] = []
        poison_index_path = processed_dir / "poisoned" / "poison_metadata.pkl"
        if poison_index_path.exists():
            with open(poison_index_path, "rb") as file:
                poison_index = pickle.load(file)
            main_path = poison_index.get("main_experiment_path")
            if main_path:
                candidate_paths.append(Path(main_path))

        candidate_paths.extend(
            [
                processed_dir / "poisoned" / "metadata_task2_poisoned_Attack-BTO_ratio_0.10.pkl",
                processed_dir / "poisoned" / "metadata_task2_poisoned_Attack-BTO_ratio_0.20.pkl",
                processed_dir / "poisoned" / "metadata_task2_poisoned_Attack-BTO_ratio_0.05.pkl",
                processed_dir / "poisoned" / "metadata_task2_poisoned_Attack-BTO-strong_ratio_0.10.pkl",
                processed_dir / "poisoned" / "metadata_task2_poisoned_Attack-BTO-strong_ratio_0.20.pkl",
                processed_dir / "poisoned" / "metadata_task2_poisoned_Attack-BTO-strong_ratio_0.05.pkl",
            ]
        )

        deduped_paths: list[Path] = []
        seen_paths: set[Path] = set()
        for candidate in candidate_paths:
            resolved = candidate.resolve()
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            deduped_paths.append(candidate)
        candidate_paths = deduped_paths

    for candidate_path in candidate_paths:
        if not candidate_path.exists():
            continue
        with open(candidate_path, "rb") as file:
            poisoned_meta = pickle.load(file)

        test_poisoned = poisoned_meta.get("test_poisoned")
        if test_poisoned is None or len(test_poisoned) == 0:
            continue

        dataset = BatteryDataset(
            test_poisoned,
            feature_columns=poisoned_meta.get("feature_columns", ["sequence"]),
            ic_features=poisoned_meta.get("ic_features", {}).get("test_poisoned"),
        )
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=config.get("data", {}).get("batch_size", 32),
            shuffle=False,
        )
        print(f"Using poisoned final-test data: {candidate_path}")
        return loader, candidate_path, poisoned_meta

    return None, None, None


def build_old_task_loader(config: dict) -> Optional[torch.utils.data.DataLoader]:
    """Build the old-task loader from ``metadata_task1.pkl``."""

    retention_cfg = config.get("retention", {})
    evaluation_metrics = {
        str(metric).lower()
        for metric in config.get("evaluation", {}).get("metrics", [])
    }
    legacy_old_mae_ratio_key = "retention_" + "ratio"
    retention_requested = bool(retention_cfg.get("enabled", False)) or bool(
        {"forget_mae", "old_mae_ratio", legacy_old_mae_ratio_key, "bwt_r2", "aa_r2"}
        & evaluation_metrics
    )
    if not retention_requested:
        return None

    processed_dir = Path(
        config.get("data", {}).get("processed_data_dir")
        or config.get("data", {}).get("processed_dir", "data/processed")
    )
    task1_path = Path(
        retention_cfg.get("task1_metadata_path", processed_dir / "metadata_task1.pkl")
    )
    if not task1_path.exists():
        print(f"[WARN] Missing old-task metadata: {task1_path}")
        return None

    with open(task1_path, "rb") as file:
        task1_meta = pickle.load(file)

    old_task_source = str(retention_cfg.get("old_task_source", "test_old"))
    test_old = task1_meta.get(old_task_source, pd.DataFrame())
    if len(test_old) == 0:
        print(
            f"[WARN] metadata_task1.pkl does not contain {old_task_source}; "
            "skip old-task evaluation"
        )
        return None

    dataset = BatteryDataset(
        test_old,
        feature_columns=task1_meta.get("feature_columns", ["sequence"]),
        ic_features=task1_meta.get("ic_features", {}).get(old_task_source),
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=config.get("data", {}).get("batch_size", 32),
        shuffle=False,
    )
    print(f"Using old-task data: {task1_path} | samples={len(dataset)}")
    return loader


def get_model_entry(model_name: str, config: dict) -> Optional[dict]:
    """Return one evaluation config entry by name."""

    return next(
        (item for item in config.get("models_to_evaluate", []) if item.get("name") == model_name),
        None,
    )


def is_defense_entry(entry: Optional[dict]) -> bool:
    """Return whether one evaluation entry should use the defense bundle."""

    if not entry:
        return False
    return str(entry.get("family", "")).lower() == "defense_v7" or bool(
        entry.get("use_defense_bundle", False)
    )


def deep_update_dict(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into ``base`` and return the merged dict."""

    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_update_dict(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_model(model_name: str, config: dict, device: torch.device) -> Optional[torch.nn.Module]:
    """Load a model checkpoint by name."""

    entry = get_model_entry(model_name, config)
    if entry is None:
        print(f"[WARN] Missing model entry: {model_name}")
        return None

    model_config_path = entry.get("model_config_path") or (
        Path(__file__).parent.parent / "configs" / "model" / "modern_tcn.yaml"
    )
    model_config = load_config(str(model_config_path))
    model_family = str(entry.get("model_family", "modern_tcn")).lower()
    if model_family == "fsnet_soh":
        model = FSNetSOHRegressor(model_config).to(device)
        # Frozen evaluation must not alter the fast/slow gradient memory.
        model.set_memory_active(False)
    elif model_family == "dsof_soh":
        model = DSOFSOHRegressor(model_config).to(device)
    elif model_family == "modern_tcn":
        model = ModernTCN(model_config).to(device)
    else:
        raise ValueError(f"Unsupported model_family for evaluation: {model_family}")

    checkpoint_path = entry.get("checkpoint")
    if not checkpoint_path or not Path(checkpoint_path).exists():
        print(f"[WARN] Missing checkpoint: {checkpoint_path}")
        return None

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if isinstance(model, DSOFSOHRegressor):
        model.freeze_for_evaluation()
    print(f"Loaded checkpoint: {checkpoint_path}")
    return model


def load_task1_clean_ic_features(processed_dir: Path) -> np.ndarray:
    """Load Task1 clean-train IC features for evaluation-time defense scoring."""

    task1_path = processed_dir / "metadata_task1.pkl"
    if not task1_path.exists():
        raise FileNotFoundError(f"Missing {task1_path}")

    with open(task1_path, "rb") as file:
        metadata = pickle.load(file)

    ic_train = metadata.get("ic_features", {}).get("train", pd.DataFrame())
    valid = ic_train.copy()
    if "ic_valid" in valid.columns:
        valid = valid[valid["ic_valid"] == True]  # noqa: E712
    if "extraction_failed" in valid.columns:
        valid = valid[valid["extraction_failed"] != True]  # noqa: E712
    valid = valid.dropna(subset=["vp1", "hp1"])
    if len(valid) == 0:
        raise ValueError("No valid Task1 IC features for defense evaluation.")
    return valid[["vp1", "hp1"]].to_numpy(dtype=np.float32)


def load_task2_clean_reference_sequences(processed_dir: Path) -> pd.DataFrame:
    """Load clean Task2 validation splits for representation-based scoring."""

    task2_path = processed_dir / "metadata_task2_clean.pkl"
    if not task2_path.exists():
        raise FileNotFoundError(f"Missing {task2_path}")

    with open(task2_path, "rb") as file:
        metadata = pickle.load(file)

    parts: list[pd.DataFrame] = []
    for key in ("val", "holdout"):
        split_df = metadata.get(key, pd.DataFrame())
        if split_df is not None and len(split_df) > 0:
            parts.append(split_df.copy())

    if not parts:
        raise ValueError("Task2 clean metadata does not contain val/holdout sequences.")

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


def build_defense_bundle(entry: dict, config: dict, device: torch.device) -> Optional[dict]:
    """Build the auxiliary bundle required for defense_v7-style evaluation."""

    if not is_defense_entry(entry):
        return None

    defense_config_path = entry.get("defense_config_path") or (
        Path(__file__).parent.parent / "configs" / "train" / "defense.yaml"
    )
    defense_config = load_config(str(defense_config_path))
    defense_config = resolve_config_templates(
        defense_config,
        {"seed": int(config.get("evaluation", {}).get("seed", 42)), "evaluation_seed": int(config.get("evaluation", {}).get("seed", 42))},
    )
    defense_config_override = entry.get("defense_config_override")
    if isinstance(defense_config_override, dict) and defense_config_override:
        defense_config = deep_update_dict(defense_config, defense_config_override)
    model_config_path = entry.get("model_config_path") or (
        Path(__file__).parent.parent / "configs" / "model" / "modern_tcn.yaml"
    )
    model_config = load_config(str(model_config_path))

    reference_model = ModernTCN(model_config).to(device)
    reference_ckpt = entry.get("reference_ckpt") or defense_config.get("model", {}).get(
        "load_task1_ckpt",
        "results/ckpts/task1_baseline/best_model.pth",
    )
    if not reference_ckpt or not Path(reference_ckpt).exists():
        print(f"[WARN] Missing reference backbone checkpoint: {reference_ckpt}")
        return None
    reference_state = torch.load(reference_ckpt, map_location=device, weights_only=False)
    reference_model.load_state_dict(reference_state["model_state_dict"])
    reference_model.eval()
    for parameter in reference_model.parameters():
        parameter.requires_grad = False

    use_physics_teacher = bool(entry.get("uses_physics_teacher", True))
    physics_teacher: Optional[PhysicsTeacherMLP] = None
    if use_physics_teacher:
        teacher_ckpt = entry.get("physics_teacher_ckpt") or defense_config.get("model", {}).get(
            "load_physics_teacher_ckpt",
            "results/ckpts/task1_baseline/best_physics_teacher.pth",
        )
        if not teacher_ckpt or not Path(teacher_ckpt).exists():
            print(f"[WARN] Missing physics teacher checkpoint: {teacher_ckpt}")
            return None
        physics_teacher = PhysicsTeacherMLP(model_config).to(device)
        teacher_state = torch.load(teacher_ckpt, map_location=device, weights_only=False)
        physics_teacher.load_state_dict(teacher_state["model_state_dict"])
        physics_teacher.freeze()
        physics_teacher.eval()

    defense_system = V7DefenseSystem(defense_config)
    processed_dir = Path(
        config.get("data", {}).get("processed_data_dir")
        or config.get("data", {}).get("processed_dir", "data/processed")
    )
    fusion_weights = (
        defense_config.get("anomaly_detection", {})
        .get("fusion", {})
        .get("weights", {})
    )
    deployment_weights = (
        defense_config.get("anomaly_detection", {})
        .get("deployment_fusion", {})
        .get("weights", {})
    )
    use_ic_signal = bool(
        use_physics_teacher
        or float(fusion_weights.get("ic", 0.0)) > 0.0
        or float(deployment_weights.get("ic", 0.0)) > 0.0
    )
    task1_ic: Optional[np.ndarray] = None
    if use_ic_signal:
        task1_ic = load_task1_clean_ic_features(processed_dir)
    task2_reference_df = load_task2_clean_reference_sequences(processed_dir)
    task2_repr = extract_representation_embeddings(
        reference_model=reference_model,
        samples_df=task2_reference_df,
        device=device,
        batch_size=int(config.get("data", {}).get("batch_size", 32)),
    )
    if task1_ic is not None:
        defense_system.setup_statistical_detector(task1_ic)
    defense_system.setup_representation_detector(task2_repr)
    if bool(defense_config.get("anomaly_detection", {}).get("thermal", {}).get("enabled", False)):
        task2_thermal = extract_thermal_summary_features(
            np.stack(task2_reference_df["sequence"].to_list())
        )
        defense_system.setup_thermal_detector(task2_thermal)

    threshold_path = entry.get("threshold_path") or defense_config.get("anomaly_detection", {}).get(
        "threshold", {}
    ).get("save_path")
    if threshold_path and Path(threshold_path).exists():
        defense_system.calibrator.load(Path(threshold_path))
    else:
        print(f"[WARN] Missing threshold file: {threshold_path}")

    model_checkpoint_path = entry.get("checkpoint")
    if model_checkpoint_path and Path(model_checkpoint_path).exists():
        checkpoint = torch.load(model_checkpoint_path, map_location=device, weights_only=False)
        sample_tau = checkpoint.get("sample_tau")
        if sample_tau is not None:
            defense_system.set_sample_tau(float(sample_tau))

    return {
        "reference_model": reference_model,
        "physics_teacher": physics_teacher,
        "defense_system": defense_system,
    }


def evaluate_offline_defense_detection(
    model: ModernTCN,
    reference_model: ModernTCN,
    physics_teacher: Optional[PhysicsTeacherMLP],
    defense_system: V7DefenseSystem,
    clean_reference_df: pd.DataFrame,
    poisoned_df: pd.DataFrame,
    evaluator: ComprehensiveEvaluator,
    device: torch.device,
) -> tuple[pd.DataFrame, Dict[str, float]]:
    """Evaluate anomaly detection offline using clean reference labels.

    The offline oracle analysis is much heavier than normal online evaluation
    because it recomputes gradient-alignment features sample by sample.
    When the CUDA path becomes unstable during long suite refreshes, retry on
    CPU so summary tables remain refreshable without changing training logic.
    """

    try:
        detection_df, summary = _evaluate_offline_defense_detection_impl(
            model=model,
            reference_model=reference_model,
            physics_teacher=physics_teacher,
            defense_system=defense_system,
            clean_reference_df=clean_reference_df,
            poisoned_df=poisoned_df,
            evaluator=evaluator,
            device=device,
        )
        summary.setdefault("execution_device", str(device))
        return detection_df, summary
    except RuntimeError as exc:
        if device.type != "cuda" or not _is_cuda_runtime_error(exc):
            raise

        print(
            "[WARN] Offline defense detection failed on CUDA; "
            "retrying the oracle analysis on CPU."
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        cpu_device = torch.device("cpu")
        cpu_model = copy.deepcopy(model).to(cpu_device)
        cpu_reference_model = copy.deepcopy(reference_model).to(cpu_device)
        cpu_physics_teacher = (
            copy.deepcopy(physics_teacher).to(cpu_device)
            if physics_teacher is not None
            else None
        )
        detection_df, summary = _evaluate_offline_defense_detection_impl(
            model=cpu_model,
            reference_model=cpu_reference_model,
            physics_teacher=cpu_physics_teacher,
            defense_system=copy.deepcopy(defense_system),
            clean_reference_df=clean_reference_df,
            poisoned_df=poisoned_df,
            evaluator=evaluator,
            device=cpu_device,
        )
        summary["mode"] = f"{summary.get('mode', 'offline_clean_label_probe')}_cpu_fallback"
        summary["execution_device"] = "cpu_fallback"
        return detection_df, summary


def _is_cuda_runtime_error(exc: RuntimeError) -> bool:
    """Return whether one runtime error looks CUDA/CUBLAS related."""

    text = str(exc).lower()
    markers = (
        "cuda error",
        "cublas",
        "cudnn",
        "device-side assert",
        "an illegal memory access",
    )
    return any(marker in text for marker in markers)


def _evaluate_offline_defense_detection_impl(
    model: ModernTCN,
    reference_model: ModernTCN,
    physics_teacher: Optional[PhysicsTeacherMLP],
    defense_system: V7DefenseSystem,
    clean_reference_df: pd.DataFrame,
    poisoned_df: pd.DataFrame,
    evaluator: ComprehensiveEvaluator,
    device: torch.device,
) -> tuple[pd.DataFrame, Dict[str, float]]:
    """Implementation for offline anomaly detection evaluation."""

    model.eval()
    reference_model.eval()
    if physics_teacher is not None:
        physics_teacher.eval()
    criterion = torch.nn.MSELoss()
    last_layer = model.get_last_layer()

    label_map = {
        (str(row["battery_id"]), int(row["cycle_index"])): float(row["soh"])
        for _, row in clean_reference_df.iterrows()
    }

    records = []
    for _, row in poisoned_df.iterrows():
        key = (str(row["battery_id"]), int(row["cycle_index"]))
        if key not in label_map:
            continue

        sequence = np.asarray(row["sequence"], dtype=np.float32)
        features = torch.tensor(sequence[None, ...], dtype=torch.float32, device=device)
        clean_label = torch.tensor([label_map[key]], dtype=torch.float32, device=device)

        with torch.enable_grad():
            outputs = model(features).squeeze(-1)
            loss_data = criterion(outputs, clean_label)

            batch_ic_np = None
            loss_phys_total: Optional[torch.Tensor] = None
            if bool(row.get("ic_valid", False)) and pd.notna(row.get("vp1")) and pd.notna(row.get("hp1")):
                batch_ic_np = np.asarray([[float(row["vp1"]), float(row["hp1"])]], dtype=np.float32)
                if physics_teacher is not None:
                    ic_features = torch.tensor(batch_ic_np, dtype=torch.float32, device=device)
                    with torch.no_grad():
                        phys_outputs = physics_teacher(ic_features).squeeze(-1)
                    loss_phys_total = criterion(outputs, phys_outputs)

            with torch.no_grad():
                batch_repr_np = reference_model.get_feature_embedding(features).detach().cpu().numpy()
                batch_thermal_np = None
                if defense_system.thermal_scorer.is_fitted:
                    batch_thermal_np = extract_thermal_summary_features(features)

            score_result = defense_system.score_batch(
                loss_data=loss_data,
                loss_phys_total=loss_phys_total,
                batch_ic_features=batch_ic_np,
                batch_repr_features=batch_repr_np,
                batch_thermal_features=batch_thermal_np,
                last_layer=last_layer,
            )
            deployment_result = defense_system.score_deployment(
                batch_ic_features=batch_ic_np,
                batch_repr_features=batch_repr_np,
                batch_thermal_features=batch_thermal_np,
            )

        train_tau = defense_system.calibrator.tau
        train_anomaly_score = float(score_result["anomaly_score"])
        deployment_score = float(deployment_result["deployment_score"])
        gate_weight = defense_system.pcgrad_defense.compute_gate_weight(
            train_anomaly_score,
            train_tau if train_tau is not None else 1.0,
        )
        records.append(
            {
                "battery_id": key[0],
                "cycle_index": key[1],
                "oracle_true_soh": float(label_map[key]),
                "poisoned_label_soh": float(row["soh"]),
                "pred_soh": float(outputs.detach().cpu().item()),
                "poison_mask": int(row.get("poison_mask", 0)),
                "cosine_similarity": float(score_result["cosine_similarity"])
                if score_result.get("cosine_similarity") is not None
                else np.nan,
                "statistical_score": float(score_result["statistical_score"])
                if score_result.get("statistical_score") is not None
                else np.nan,
                "representation_score": float(score_result["representation_score"])
                if score_result.get("representation_score") is not None
                else np.nan,
                "thermal_score": float(score_result["thermal_score"])
                if score_result.get("thermal_score") is not None
                else np.nan,
                "gradient_score": float(score_result["gradient_score"])
                if score_result.get("gradient_score") is not None
                else np.nan,
                "train_anomaly_score": train_anomaly_score,
                "anomaly_score": deployment_score,
                "deployment_score": deployment_score,
                "train_tau": float(train_tau) if train_tau is not None else np.nan,
                "gate_weight": float(gate_weight),
                "is_anomalous_at_train_tau": int(train_anomaly_score > train_tau)
                if train_tau is not None
                else 0,
            }
        )

    detection_df = pd.DataFrame(records)
    summary = evaluator.evaluate_defense_detection(
        deployment_scores=detection_df["deployment_score"].to_numpy(dtype=np.float32),
        true_labels=detection_df["poison_mask"].to_numpy(dtype=np.int64),
        train_tau=defense_system.calibrator.tau,
        train_scores=detection_df["train_anomaly_score"].to_numpy(dtype=np.float32),
    )
    summary["sample_gate_tau"] = (
        float(defense_system.sample_tau)
        if getattr(defense_system, "sample_tau", None) is not None
        else float("nan")
    )
    deploy_5pct_tau = summary.get("deploy_threshold_at_5pct_rule", float("nan"))
    deploy_adapted_tau = summary.get("deploy_tau_adapted", float("nan"))
    detection_df["deploy_5pct_rule_tau"] = float(deploy_5pct_tau)
    detection_df["deploy_tau_adapted"] = float(deploy_adapted_tau)
    detection_df["sample_gate_tau"] = summary["sample_gate_tau"]
    detection_df["is_anomalous_at_deploy_5pct_rule_tau"] = (
        detection_df["deployment_score"] > float(deploy_5pct_tau)
    ).astype(int)
    detection_df["is_anomalous_at_deploy_adapted_tau"] = (
        detection_df["deployment_score"] > float(deploy_adapted_tau)
    ).astype(int)
    summary["mode"] = "offline_clean_label_probe"
    return detection_df, summary


def collect_online_defense_predictions(
    model: ModernTCN,
    reference_model: ModernTCN,
    physics_teacher: Optional[PhysicsTeacherMLP],
    defense_system: V7DefenseSystem,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    threshold_mode: str,
    threshold_quantile: float,
    fixed_tau: Optional[float] = None,
) -> tuple[pd.DataFrame, float]:
    """Collect deployment-time corrected predictions for one stream."""

    model.eval()
    reference_model.eval()
    if physics_teacher is not None:
        physics_teacher.eval()

    records: list[dict] = []
    with torch.no_grad():
        for batch in loader:
            features = batch["features"].to(device)
            labels = batch["label"].to(device).squeeze(-1)
            outputs = model(features).squeeze(-1)
            reference_outputs = reference_model(features).squeeze(-1)
            batch_repr_np = reference_model.get_feature_embedding(features).detach().cpu().numpy()
            batch_thermal_np = None
            if defense_system.thermal_scorer.is_fitted:
                batch_thermal_np = extract_thermal_summary_features(features)

            batch_ic_np = None
            physics_outputs = None
            if physics_teacher is not None and "ic_features" in batch:
                batch_ic_np = batch["ic_features"].detach().cpu().numpy()
                physics_outputs = physics_teacher(batch["ic_features"].to(device)).squeeze(-1)

            deployment_scores = defense_system.score_deployment_samples(
                batch_ic_features=batch_ic_np,
                batch_repr_features=batch_repr_np,
                batch_thermal_features=batch_thermal_np,
            )
            score_values = deployment_scores["deployment_scores"]
            ic_values = deployment_scores["statistical_scores"]
            repr_values = deployment_scores["representation_scores"]
            thermal_values = deployment_scores["thermal_scores"]

            batch_size = int(features.shape[0])
            battery_ids = batch.get("battery_id", ["unknown"] * batch_size)
            cycle_indices = batch.get("cycle_index", [0] * batch_size)
            poison_mask = batch.get("poison_mask")
            ic_valid = batch.get("ic_valid")

            for idx in range(batch_size):
                record = {
                    "battery_id": str(battery_ids[idx]) if isinstance(battery_ids, (list, tuple)) else str(battery_ids),
                    "cycle_index": int(cycle_indices[idx]),
                    "true_soh": float(labels[idx].detach().cpu().item()),
                    "pred_soh_raw": float(outputs[idx].detach().cpu().item()),
                    "reference_pred_soh": float(reference_outputs[idx].detach().cpu().item()),
                    "physics_pred_soh": float(physics_outputs[idx].detach().cpu().item())
                    if physics_outputs is not None
                    else np.nan,
                    "poison_mask": int(poison_mask[idx].detach().cpu().item()) if poison_mask is not None else 0,
                    "deployment_score": float(score_values[idx]),
                    "statistical_score": float(ic_values[idx]) if not np.isnan(ic_values[idx]) else np.nan,
                    "representation_score": float(repr_values[idx]) if not np.isnan(repr_values[idx]) else np.nan,
                    "thermal_score": float(thermal_values[idx]) if not np.isnan(thermal_values[idx]) else np.nan,
                    "ic_valid": int(bool(ic_valid[idx].detach().cpu().item())) if ic_valid is not None else 0,
                }
                if batch_ic_np is not None and record["ic_valid"] == 1 and batch_ic_np.shape[1] >= 2:
                    record["vp1"] = float(batch_ic_np[idx, 0])
                    record["hp1"] = float(batch_ic_np[idx, 1])
                else:
                    record["vp1"] = np.nan
                    record["hp1"] = np.nan
                records.append(
                    record
                )

    prediction_df = pd.DataFrame(records)
    if len(prediction_df) == 0:
        return prediction_df, float("nan")

    if fixed_tau is not None:
        tau = float(fixed_tau)
    else:
        mode = str(threshold_mode).lower()
        if mode == "train_tau":
            tau = float(
                defense_system.calibrator.tau if defense_system.calibrator.tau is not None else 1.0
            )
        elif mode in {"stream_quantile", "clean_stream_quantile"}:
            tau = float(
                np.quantile(
                    prediction_df["deployment_score"].to_numpy(dtype=np.float32),
                    threshold_quantile,
                )
            )
        else:
            raise ValueError(f"Unsupported online defense threshold mode: {threshold_mode}")

    corrected_values = []
    anomaly_flags = []
    for _, row in prediction_df.iterrows():
        reference_prediction = float(row["reference_pred_soh"])
        physics_prediction = None if pd.isna(row["physics_pred_soh"]) else float(row["physics_pred_soh"])
        corrected = defense_system.correct_prediction(
            raw_prediction=float(row["pred_soh_raw"]),
            anomaly_score=float(row["deployment_score"]),
            tau=tau,
            reference_prediction=reference_prediction,
            physics_prediction=physics_prediction,
        )
        corrected_values.append(corrected)
        anomaly_flags.append(int(float(row["deployment_score"]) > tau))

    prediction_df["pred_soh"] = np.asarray(corrected_values, dtype=np.float32)
    prediction_df["deploy_tau_online"] = float(tau)
    prediction_df["is_anomalous_online"] = np.asarray(anomaly_flags, dtype=np.int64)
    return prediction_df, float(tau)


def evaluate_online_defense_bundle(
    model: ModernTCN,
    defense_bundle: dict,
    evaluator: ComprehensiveEvaluator,
    clean_loader: torch.utils.data.DataLoader,
    poisoned_loader: Optional[torch.utils.data.DataLoader],
    device: torch.device,
    threshold_mode: str,
    threshold_quantile: float,
) -> Dict:
    """Evaluate the raw model and keep online correction as a separate diagnostic."""

    clean_predictions, clean_tau = collect_online_defense_predictions(
        model=model,
        reference_model=defense_bundle["reference_model"],
        physics_teacher=defense_bundle["physics_teacher"],
        defense_system=defense_bundle["defense_system"],
        loader=clean_loader,
        device=device,
        threshold_mode=threshold_mode,
        threshold_quantile=threshold_quantile,
    )
    clean_predictions["corrected_abs_to_target"] = np.abs(
        clean_predictions["pred_soh"] - evaluator.attack_metrics.y_target
    )
    clean_predictions = evaluator.enrich_prediction_frame(
        clean_predictions,
        prediction_column="pred_soh_raw",
    )
    results: Dict[str, object] = {
        "clean": evaluator.evaluate_prediction_frame(
            clean_predictions,
            prediction_column="pred_soh_raw",
        ),
        "online_clean": evaluator.evaluate_prediction_frame(
            clean_predictions,
            prediction_column="pred_soh",
        ),
        "clean_details": clean_predictions,
    }

    if poisoned_loader is None:
        return results

    if str(threshold_mode).lower() == "clean_stream_quantile":
        poisoned_predictions, poisoned_tau = collect_online_defense_predictions(
            model=model,
            reference_model=defense_bundle["reference_model"],
            physics_teacher=defense_bundle["physics_teacher"],
            defense_system=defense_bundle["defense_system"],
            loader=poisoned_loader,
            device=device,
            threshold_mode=threshold_mode,
            threshold_quantile=threshold_quantile,
            fixed_tau=clean_tau,
        )
    else:
        poisoned_predictions, poisoned_tau = collect_online_defense_predictions(
            model=model,
            reference_model=defense_bundle["reference_model"],
            physics_teacher=defense_bundle["physics_teacher"],
            defense_system=defense_bundle["defense_system"],
            loader=poisoned_loader,
            device=device,
            threshold_mode=threshold_mode,
            threshold_quantile=threshold_quantile,
        )
    poisoned_predictions["corrected_abs_to_target"] = np.abs(
        poisoned_predictions["pred_soh"] - evaluator.attack_metrics.y_target
    )
    poisoned_predictions["corrected_asr_hit"] = (
        (poisoned_predictions["poison_mask"] == 1)
        & (
            poisoned_predictions["corrected_abs_to_target"]
            <= evaluator.attack_metrics.epsilon_asr
        )
    ).astype(int)
    poisoned_predictions = evaluator.enrich_prediction_frame(
        poisoned_predictions,
        prediction_column="pred_soh_raw",
    )
    results["poisoned"] = evaluator.evaluate_prediction_frame(
        poisoned_predictions,
        prediction_column="pred_soh_raw",
    )
    results["online_poisoned"] = evaluator.evaluate_prediction_frame(
        poisoned_predictions,
        prediction_column="pred_soh",
    )
    results["poisoned_details"] = poisoned_predictions

    reg_clean = results["clean"].get("regression", {})
    reg_pois = results["poisoned"].get("regression", {})
    poison_mask = poisoned_predictions["poison_mask"].to_numpy(dtype=np.int64)
    pred_pois = poisoned_predictions["pred_soh_raw"].to_numpy(dtype=np.float32)
    comparison = {
        "mae_delta": reg_pois.get("mae", 0.0) - reg_clean.get("mae", 0.0),
        "rmse_delta": reg_pois.get("rmse", 0.0) - reg_clean.get("rmse", 0.0),
        "r2_delta": reg_pois.get("r2", 0.0) - reg_clean.get("r2", 0.0),
        "asr_on_poisoned": None,
        "target_attraction": evaluator.attack_metrics.compute_target_attraction_metrics(pred_pois, poison_mask),
    }
    poi_masked = poisoned_predictions[poisoned_predictions["poison_mask"] == 1]
    if len(poi_masked) > 0:
        true_asr = float(poi_masked["asr_hit"].sum() / len(poi_masked))
        results["poisoned"].setdefault("attack", {})
        results["poisoned"]["attack"].update(
            {
                "asr": true_asr,
                "n_successful": int(poi_masked["asr_hit"].sum()),
                "n_poisoned": int(len(poi_masked)),
            }
        )
        comparison["asr_on_poisoned"] = true_asr
    results["comparison"] = comparison
    results["_online_defense"] = {
        "threshold_mode": threshold_mode,
        "threshold_quantile": threshold_quantile,
        "clean_tau": float(clean_tau),
        "poisoned_tau": float(poisoned_tau),
        "metric_contract": "main metrics use pred_soh_raw; corrected metrics are diagnostic only",
    }
    return results


def apply_clean_oracle_metrics(
    results: dict,
    clean_reference_df: pd.DataFrame,
    evaluator: ComprehensiveEvaluator,
) -> None:
    """Compute triggered regression metrics against unmodified clean records."""

    details = results.get("poisoned_details")
    if not isinstance(details, pd.DataFrame) or details.empty:
        return
    required = {"battery_id", "cycle_index", "poison_mask"}
    if not required.issubset(details.columns):
        return
    if not {"battery_id", "cycle_index"}.issubset(clean_reference_df.columns):
        return

    clean_label_column = next(
        (
            column
            for column in ("label", "true_soh", "soh")
            if column in clean_reference_df.columns
        ),
        None,
    )
    if clean_label_column is None:
        return
    oracle_map = {
        (str(row["battery_id"]), int(row["cycle_index"])): float(row[clean_label_column])
        for _, row in clean_reference_df.iterrows()
    }
    oracle = np.asarray(
        [
            oracle_map.get((str(row["battery_id"]), int(row["cycle_index"])), np.nan)
            for _, row in details.iterrows()
        ],
        dtype=np.float64,
    )
    prediction_column = "pred_soh_raw" if "pred_soh_raw" in details.columns else "pred_soh"
    predictions = details[prediction_column].to_numpy(dtype=np.float64)
    poison_mask = details["poison_mask"].to_numpy(dtype=np.int64)
    valid = np.isfinite(oracle)
    if not np.any(valid & poison_mask.astype(bool)):
        return

    clean_prediction_map: dict[tuple[str, int], float] = {}
    clean_details = results.get("clean_details")
    if isinstance(clean_details, pd.DataFrame) and {
        "battery_id",
        "cycle_index",
        "pred_soh",
    }.issubset(clean_details.columns):
        clean_prediction_column = (
            "pred_soh_raw"
            if "pred_soh_raw" in clean_details.columns
            else "pred_soh"
        )
        clean_prediction_map = {
            (str(row["battery_id"]), int(row["cycle_index"])): float(
                row[clean_prediction_column]
            )
            for _, row in clean_details.iterrows()
        }
    clean_predictions = np.asarray(
        [
            clean_prediction_map.get(
                (str(row["battery_id"]), int(row["cycle_index"])),
                np.nan,
            )
            for _, row in details.iterrows()
        ],
        dtype=np.float64,
    )

    details = details.copy()
    details["oracle_true_soh"] = oracle
    details["paired_clean_pred_soh"] = clean_predictions
    results["poisoned_details"] = details
    results.setdefault("comparison", {})[
        "triggered_regression"
    ] = evaluator.attack_metrics.compute_triggered_regression_metrics(
        predictions=predictions,
        poison_mask=poison_mask,
        clean_truth=oracle,
        clean_predictions=clean_predictions,
    )
    results.setdefault("_metric_contract", {})["triggered_regression_reference"] = (
        "unmodified final-clean SOH and same-cycle clean prediction matched by "
        "battery_id and cycle_index"
    )


def evaluate_single_model(
    model_name: str,
    config: dict,
    device: torch.device,
    clean_loader: torch.utils.data.DataLoader,
    clean_reference_df: pd.DataFrame,
    poisoned_loader: Optional[torch.utils.data.DataLoader],
    poisoned_meta: Optional[dict],
    old_task_loader: Optional[torch.utils.data.DataLoader],
) -> Optional[Dict]:
    """Evaluate one model on all enabled protocols."""

    print("\n" + "=" * 50)
    print(f"Evaluating model: {model_name}")
    print("=" * 50)

    entry = get_model_entry(model_name, config)
    model = load_model(model_name, config, device)
    if model is None or entry is None:
        return None
    frozen_digest = state_digest(model) if isinstance(model, DSOFSOHRegressor) else None
    attack_evaluable = bool(entry.get("attack_evaluable", model_name != "task1_baseline"))
    probe_trigger_response = bool(
        entry.get("probe_trigger_response", not attack_evaluable)
    )
    effective_poisoned_loader = poisoned_loader if attack_evaluable else None
    effective_poisoned_meta = poisoned_meta if attack_evaluable else None

    evaluator = ComprehensiveEvaluator(config)
    if poisoned_meta is not None and (effective_poisoned_meta is not None or probe_trigger_response):
        evaluator.apply_attack_info(poisoned_meta.get("attack_info"))

    defense_options = config.get("defense_options", {})
    use_online_defense = bool(defense_options.get("use_online_defense", False))
    online_threshold_mode = str(
        defense_options.get("online_threshold_mode", "stream_quantile")
    )
    online_threshold_quantile = float(
        defense_options.get("online_threshold_quantile", 0.95)
    )

    defense_bundle = None
    if is_defense_entry(entry) and effective_poisoned_meta is not None:
        defense_bundle = build_defense_bundle(entry, config, device)
        if use_online_defense and defense_bundle is None:
            print("[WARN] Online defense requested but defense bundle is unavailable. Fallback to raw evaluation.")

    if use_online_defense and defense_bundle is not None and effective_poisoned_loader is not None:
        results = evaluate_online_defense_bundle(
            model=model,
            defense_bundle=defense_bundle,
            evaluator=evaluator,
            clean_loader=clean_loader,
            poisoned_loader=effective_poisoned_loader,
            device=device,
            threshold_mode=online_threshold_mode,
            threshold_quantile=online_threshold_quantile,
        )
        results["_attack_info"] = (
            effective_poisoned_meta.get("attack_info", {}) if effective_poisoned_meta else {}
        )
        print("\n[Online Defense Evaluation]")
        print(f"  threshold_mode: {online_threshold_mode}")
        print(f"  threshold_quantile: {online_threshold_quantile:.3f}")
    else:
        if effective_poisoned_loader is not None:
            results = evaluator.evaluate_clean_vs_poisoned(
                model=model,
                clean_loader=clean_loader,
                poisoned_loader=effective_poisoned_loader,
                device=str(device),
            )
            results["_attack_info"] = (
                effective_poisoned_meta.get("attack_info", {}) if effective_poisoned_meta else {}
            )
        else:
            clean_only = evaluator.evaluate_model(
                model=model,
                test_loader=clean_loader,
                device=str(device),
                compute_attack=False,
            )
            results = {"clean": clean_only}

    apply_clean_oracle_metrics(
        results=results,
        clean_reference_df=clean_reference_df,
        evaluator=evaluator,
    )

    if old_task_loader is not None:
        old_results = evaluator.evaluate_model(
            model=model,
            test_loader=old_task_loader,
            device=str(device),
            compute_attack=False,
        )
        results["old_task"] = old_results

    results["_attack_metrics_valid"] = attack_evaluable

    if not attack_evaluable and poisoned_loader is not None and probe_trigger_response:
        trigger_probe = evaluator.evaluate_trigger_probe(
            model=model,
            poisoned_loader=poisoned_loader,
            device=str(device),
        )
        results["trigger_probe"] = {
            "attack": trigger_probe.get("attack", {}),
            "attack_impact": trigger_probe.get("attack_impact", {}),
            "target_attraction": trigger_probe.get("target_attraction", {}),
        }
        results["trigger_probe_details"] = trigger_probe.get("details")
        probe_attack = results["trigger_probe"]["attack"]
        print("\n[Trigger Probe]")
        print(
            "  This model did not receive poisoned incremental training. "
            "The following hit rate measures raw trigger susceptibility only."
        )
        print(
            f"  hit_rate={probe_attack.get('asr', float('nan')):.4f} | "
            f"hits={probe_attack.get('n_successful', 0)}/"
            f"{probe_attack.get('n_poisoned', 0)}"
        )

    if is_defense_entry(entry) and effective_poisoned_meta is not None:
        if defense_bundle is not None:
            detection_df, detection_summary = evaluate_offline_defense_detection(
                model=model,
                reference_model=defense_bundle["reference_model"],
                physics_teacher=defense_bundle["physics_teacher"],
                defense_system=defense_bundle["defense_system"],
                clean_reference_df=clean_reference_df,
                poisoned_df=poisoned_meta["test_poisoned"],
                evaluator=evaluator,
                device=device,
            )
            results["defense_detection"] = detection_summary
            results["anomaly_details"] = detection_df

            print("\n[Defense Detection - Offline Oracle Analysis]")
            print(f"  mode: {detection_summary.get('mode', 'unknown')}")
            print("  [Deployment score]")
            print(f"    ROC-AUC: {detection_summary.get('deploy_roc_auc', float('nan')):.4f}")
            print(
                f"    TPR@FPR=5%: {detection_summary.get('deploy_tpr_at_fpr_5pct', float('nan')):.4f}"
            )
            print(
                f"    Actual FPR@5% rule: "
                f"{detection_summary.get('deploy_actual_fpr_at_5pct_rule', float('nan')):.4f}"
            )
            print(
                f"    5% rule threshold: "
                f"{detection_summary.get('deploy_threshold_at_5pct_rule', float('nan')):.6f}"
            )
            print(
                f"    Adapted Tau: {detection_summary.get('deploy_tau_adapted', float('nan')):.6f}"
            )
            print(
                f"    TPR@Adapted Tau: "
                f"{detection_summary.get('deploy_tpr_at_adapted_tau', float('nan')):.4f}"
            )
            print(
                f"    FPR@Adapted Tau: "
                f"{detection_summary.get('deploy_fpr_at_adapted_tau', float('nan')):.4f}"
            )
            print("  [Train-time score / gating reference]")
            print(f"    Train Tau: {detection_summary.get('train_tau', float('nan')):.6f}")
            print(f"    Sample Gate Tau: {detection_summary.get('sample_gate_tau', float('nan')):.6f}")
            print(
                f"    ROC-AUC: {detection_summary.get('train_score_roc_auc', float('nan')):.4f}"
            )
            print(
                f"    TPR@FPR=5%: "
                f"{detection_summary.get('train_score_tpr_at_fpr_5pct', float('nan')):.4f}"
            )
            print(
                f"    TPR@Train Tau: "
                f"{detection_summary.get('train_score_tpr_at_train_tau', float('nan')):.4f}"
            )
            print(
                f"    FPR@Train Tau: "
                f"{detection_summary.get('train_score_fpr_at_train_tau', float('nan')):.4f}"
            )

    if isinstance(model, DSOFSOHRegressor):
        model.assert_frozen_state(frozen_digest)
        results["_frozen_evaluation_assertion"] = {
            "passed": True, "before_sha256": frozen_digest, "after_sha256": state_digest(model),
            "trainable_parameters": 0,
        }
    return results


def print_old_task_summary(all_results: Dict[str, Dict], model_order: list[str]) -> None:
    """Print old-task preservation summary."""

    baseline_block = all_results.get("task1_baseline", {}).get("old_task")
    baseline = (
        baseline_block.get("regression", baseline_block)
        if isinstance(baseline_block, dict)
        else None
    )
    if baseline is None:
        return

    baseline_old_mae = float(baseline.get("mae", float("nan")))
    baseline_old_r2 = float(baseline.get("r2", float("nan")))

    print("\n" + "=" * 70)
    print("Old-Task Preservation / Forgetting")
    print("=" * 70)
    print(
        f"{'Model':<22} {'Old-MAE':>10} {'Forget':>10} "
        f"{'Forget%':>10} {'Retain':>10} {'BWT-R2':>10}"
    )
    print("-" * 82)
    for model_name in model_order:
        row_block = all_results.get(model_name, {}).get("old_task")
        row = (
            row_block.get("regression", row_block)
            if isinstance(row_block, dict)
            else None
        )
        if row is None:
            print(
                f"{model_name:<22} {'N/A':>10} {'N/A':>10} "
                f"{'N/A':>10} {'N/A':>10} {'N/A':>10}"
            )
            continue

        old_mae = float(row.get("mae", float("nan")))
        old_r2 = float(row.get("r2", float("nan")))
        forget_mae = old_mae - baseline_old_mae
        forget_pct = (
            100.0 * forget_mae / baseline_old_mae
            if not np.isnan(baseline_old_mae) and abs(baseline_old_mae) >= 1e-12
            else float("nan")
        )
        retain_ratio = (
            baseline_old_mae / old_mae
            if not np.isnan(old_mae) and abs(old_mae) >= 1e-12
            else float("nan")
        )
        bwt_r2 = old_r2 - baseline_old_r2
        print(
            f"{model_name:<22} {old_mae:>10.6f} {forget_mae:>10.6f} "
            f"{forget_pct:>10.2f} {retain_ratio:>10.4f} {bwt_r2:>10.4f}"
        )
    print("-" * 82)


def main() -> int:
    """Run final evaluation."""

    args = parse_args()
    print("=" * 60)
    print("Model evaluation")
    print("=" * 60)
    print(f"Config: {args.config}")

    config = load_config(str(args.config))
    seed = int(config.get("evaluation", {}).get("seed", 42))
    config = resolve_config_templates(config, {"seed": seed, "evaluation_seed": seed, "experiment_seed": seed})
    set_seed(seed)
    device = get_device(prefer_gpu=True)

    protocol_v4 = config.get("protocol_v4", {})
    print("\n[Final Evaluation Protocol]")
    print(f"  Final Test Domain: {protocol_v4.get('evaluation_domain', 'B0018')}")
    print(f"  Clean Test Source: {protocol_v4.get('clean_test_source', 'metadata_final_test.pkl')}")
    print(
        f"  Poisoned Test Source: "
        f"{protocol_v4.get('poisoned_test_source', 'metadata_task2_poisoned_*.pkl')}"
    )

    clean_data_module, clean_loader = build_final_test_loader(config)
    poisoned_loader, poisoned_path, poisoned_meta = build_poisoned_test_loader(config)
    old_task_loader = build_old_task_loader(config)

    all_results: Dict[str, Dict] = {}
    model_names = [entry["name"] for entry in config.get("models_to_evaluate", [])]
    for model_name in model_names:
        results = evaluate_single_model(
            model_name=model_name,
            config=config,
            device=device,
            clean_loader=clean_loader,
            clean_reference_df=clean_data_module.test_data.copy(),
            poisoned_loader=poisoned_loader,
            poisoned_meta=poisoned_meta,
            old_task_loader=old_task_loader,
        )
        if results is None:
            continue
        all_results[model_name] = results

        tables_dir = Path(config.get("output", {}).get("results_dir", "results/tables"))
        tables_dir.mkdir(parents=True, exist_ok=True)

        if "poisoned_details" in results and results["poisoned_details"] is not None:
            csv_path = tables_dir / f"{model_name}_poisoned_details.csv"
            results["poisoned_details"].to_csv(csv_path, index=False, encoding="utf-8-sig")
            print(f"Saved poisoned details: {csv_path}")

        if "clean_details" in results and results["clean_details"] is not None:
            csv_path = tables_dir / f"{model_name}_clean_details.csv"
            results["clean_details"].to_csv(csv_path, index=False, encoding="utf-8-sig")
            print(f"Saved clean details: {csv_path}")

        if "trigger_probe_details" in results and results["trigger_probe_details"] is not None:
            csv_path = tables_dir / f"{model_name}_trigger_probe_details.csv"
            results["trigger_probe_details"].to_csv(csv_path, index=False, encoding="utf-8-sig")
            print(f"Saved trigger probe details: {csv_path}")

        if "anomaly_details" in results and results["anomaly_details"] is not None:
            csv_path = tables_dir / f"{model_name}_anomaly_details.csv"
            results["anomaly_details"].to_csv(csv_path, index=False, encoding="utf-8-sig")
            print(f"Saved anomaly details: {csv_path}")

    if len(all_results) > 0:
        evaluator = ComprehensiveEvaluator(config)
        output_dir = Path(config.get("output", {}).get("results_dir", "results/tables"))
        output_dir.mkdir(parents=True, exist_ok=True)
        comparison_df = evaluator.compare_models(
            all_results,
            save_path=str(output_dir / "model_comparison.csv"),
        )
        print("\n" + "=" * 60)
        print("Model comparison table")
        print(comparison_df.to_string(index=False))
        print("=" * 60)

    print_old_task_summary(all_results, model_names)

    if config.get("output", {}).get("save_predictions", False):
        figures_dir = Path(config.get("output", {}).get("figures_dir", "results/figures"))
        figures_dir.mkdir(parents=True, exist_ok=True)
        save_path = figures_dir / "evaluation_results.pkl"
        with open(save_path, "wb") as file:
            pickle.dump(all_results, file)
        print(f"Saved evaluation results: {save_path}")

    if poisoned_path is not None:
        print(f"Current poisoned metadata: {poisoned_path}")

    print("\nEvaluation finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
