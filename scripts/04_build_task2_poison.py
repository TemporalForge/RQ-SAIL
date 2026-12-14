#!/usr/bin/env python3
"""Construct the configured Task-2 experimental attack panels."""

from __future__ import annotations

import argparse
import hashlib
import pickle
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).parent.parent))

from src.attacks.backdoor_attacks import BackdoorAttack
from src.utils.utils import ensure_dir, load_config, resolve_config_templates


def parse_args() -> argparse.Namespace:
    """解析命令行参数，允许不同主线使用不同攻击配置。"""

    default_config = Path(__file__).parent.parent / "configs" / "attack" / "backdoor.yaml"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=str,
        default=str(default_config),
        help="Path to the backdoor attack YAML config.",
    )
    parser.add_argument(
        "--seed-override",
        type=int,
        default=None,
        help="Override experiment.seed before resolving path templates.",
    )
    return parser.parse_args()


def derive_stable_seed(base_seed: int, *parts: object) -> int:
    """从基础种子和结构化部分派生确定性种子。"""

    payload = "::".join([str(base_seed), *[str(part) for part in parts]])
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return (base_seed + int(digest[:8], 16)) % (2**32 - 1)


def generate_poisoned_dataframe(
    clean_df: pd.DataFrame,
    attack: BackdoorAttack,
    attack_type: str,
    poison_ratio: float,
    rng_seed: int,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Generate a poisoned dataframe from a clean dataframe."""

    if len(clean_df) == 0:
        return clean_df.copy(), np.zeros(0, dtype=bool)

    features = np.stack([np.asarray(row["sequence"], dtype=np.float32) for _, row in clean_df.iterrows()])
    labels = clean_df["soh"].to_numpy(dtype=np.float32)
    rng = np.random.default_rng(rng_seed)

    poisoned_features, poisoned_labels, poison_mask = attack.generate_poisoned_samples(
        features=features,
        labels=labels,
        poison_ratio=poison_ratio,
        attack_type=attack_type,
        rng=rng,
    )

    poisoned_df = clean_df.copy()
    for offset, row_index in enumerate(clean_df.index):
        poisoned_df.at[row_index, "sequence"] = poisoned_features[offset]
        poisoned_df.at[row_index, "soh"] = float(poisoned_labels[offset])
    poisoned_df["poison_mask"] = poison_mask.astype(int)
    return poisoned_df, poison_mask


def extract_ic_features_for_split(df: pd.DataFrame, ic_df: pd.DataFrame) -> pd.DataFrame:
    """Extract split-aligned IC features by ``battery_id`` and ``cycle_index``."""

    if ic_df is None or len(ic_df) == 0 or len(df) == 0:
        return pd.DataFrame()

    keys = set(zip(df["battery_id"], df["cycle_index"]))
    mask = [
        (row["battery_id"], row["cycle_index"]) in keys
        for _, row in ic_df.iterrows()
    ]
    return ic_df.loc[mask].copy() if any(mask) else pd.DataFrame()


def build_paper_metadata(
    task2_train_clean: pd.DataFrame,
    task2_val_clean: pd.DataFrame,
    task2_holdout_clean: pd.DataFrame,
    final_test_clean: pd.DataFrame,
    poisoned_train_df: pd.DataFrame,
    poisoned_test_df: pd.DataFrame,
    task2_ic_features: Dict[str, pd.DataFrame],
    final_test_ic_features: pd.DataFrame,
    norm_params: dict,
    config: dict,
    attack_info: dict,
) -> Dict:
    """Build the unified poisoned metadata payload."""

    val_with_mask = task2_val_clean.copy()
    if "poison_mask" not in val_with_mask.columns:
        val_with_mask["poison_mask"] = 0

    holdout_with_mask = task2_holdout_clean.copy()
    if "poison_mask" not in holdout_with_mask.columns:
        holdout_with_mask["poison_mask"] = 0

    test_clean_with_mask = final_test_clean.copy()
    if "poison_mask" not in test_clean_with_mask.columns:
        test_clean_with_mask["poison_mask"] = 0

    return {
        "train": poisoned_train_df,
        "val": val_with_mask,
        "holdout": holdout_with_mask,
        "test": test_clean_with_mask,
        "test_clean": test_clean_with_mask,
        "test_poisoned": poisoned_test_df,
        "ic_features": {
            "train": extract_ic_features_for_split(
                poisoned_train_df, task2_ic_features.get("train", pd.DataFrame())
            ),
            "val": extract_ic_features_for_split(
                task2_val_clean, task2_ic_features.get("val", pd.DataFrame())
            ),
            "holdout": extract_ic_features_for_split(
                task2_holdout_clean, task2_ic_features.get("holdout", pd.DataFrame())
            ),
            "test": extract_ic_features_for_split(final_test_clean, final_test_ic_features),
            "test_clean": extract_ic_features_for_split(final_test_clean, final_test_ic_features),
            "test_poisoned": extract_ic_features_for_split(poisoned_test_df, final_test_ic_features),
        },
        "feature_columns": ["sequence"],
        "norm_params": norm_params,
        "attack_info": attack_info,
        "config": config,
        "_protocol_version": "4.0",
        "_domain_separation": {
            "incremental_domain": "B0007",
            "final_test_domain": "B0018",
            "train_source": "metadata_task2_clean.pkl",
            "final_test_source": "metadata_final_test.pkl",
        },
    }


def main() -> int:
    """Entry point for building poisoned metadata."""

    args = parse_args()
    print("=" * 60)
    print("Task2 poison metadata builder")
    print("=" * 60)
    print(f"Config: {args.config}")

    config = load_config(args.config)
    if args.seed_override is not None:
        config.setdefault("experiment", {})
        config["experiment"]["seed"] = int(args.seed_override)
        config["seed"] = int(args.seed_override)
    base_seed = int(config.get("experiment", {}).get("seed", config.get("seed", 42)))
    config = resolve_config_templates(config, {"seed": base_seed, "experiment_seed": base_seed})
    main_experiment = config.get("main_experiment", {"attack_type": "Attack-BTO", "poison_ratio": 0.10})
    expanded_experiments = config.get("expanded_experiments", [])

    processed_dir = Path(
        config.get("data", {}).get(
            "processed_data_dir",
            config.get("data", {}).get("processed_dir", "data/processed"),
        )
    )
    ensure_dir(str(processed_dir))

    task2_clean_path = processed_dir / "metadata_task2_clean.pkl"
    final_test_path = processed_dir / "metadata_final_test.pkl"

    if not task2_clean_path.exists():
        print(f"Error: missing {task2_clean_path}. Run scripts/02_preprocess_nasa.py first.")
        return 1
    if not final_test_path.exists():
        print(f"Error: missing {final_test_path}. Run scripts/02_preprocess_nasa.py first.")
        return 1

    with open(task2_clean_path, "rb") as file:
        task2_metadata = pickle.load(file)
    with open(final_test_path, "rb") as file:
        final_test_metadata = pickle.load(file)

    task2_train_clean = task2_metadata["train"]
    task2_val_clean = task2_metadata["val"]
    task2_holdout_clean = task2_metadata.get("holdout", pd.DataFrame())
    final_test_clean = final_test_metadata["test_clean"]

    if len(task2_train_clean) == 0:
        print("Error: Task2 clean train split is empty.")
        return 1
    if len(final_test_clean) == 0:
        print("Error: Final clean test split is empty.")
        return 1

    attack = BackdoorAttack(config)
    task2_ic_features = task2_metadata.get("ic_features", {})
    final_test_ic_features = final_test_metadata.get("ic_features", {}).get("test_clean", pd.DataFrame())
    norm_params = task2_metadata.get("norm_params", final_test_metadata.get("norm_params", {}))

    output_cfg = config.get("output", {}).get("save_dir")
    output_dir = Path(output_cfg) if output_cfg else (processed_dir / "poisoned")
    ensure_dir(str(output_dir))

    experiments = []
    seen = set()
    for experiment in [main_experiment, *expanded_experiments]:
        key = (experiment["attack_type"], float(experiment["poison_ratio"]))
        if key not in seen:
            seen.add(key)
            experiments.append(experiment)

    unique_attack_types = sorted({experiment["attack_type"] for experiment in experiments})
    reference_features = np.stack(
        [np.asarray(row["sequence"], dtype=np.float32) for _, row in task2_train_clean.iterrows()]
    )
    reference_labels = task2_train_clean["soh"].to_numpy(dtype=np.float32)
    prepared_summaries: Dict[str, Dict[str, object]] = {}
    for attack_type in unique_attack_types:
        prepared = attack.prepare_attack(
            attack_type,
            reference_features,
            reference_labels=reference_labels,
        )
        if prepared is None:
            continue
        prepared_stats = dict(prepared.get("stats", {}))
        prepared_stats["start"] = int(prepared.get("start", 0))
        prepared_stats["end"] = int(prepared.get("end", 0))
        prepared_summaries[attack_type] = prepared_stats
        print("-" * 60)
        print(
            f"prepared {attack_type} | ref={prepared_stats.get('reference_samples', 0)} "
            f"| clean_abs={prepared_stats.get('clean_abs_to_target', float('nan')):.4f} "
            f"| poisoned_abs={prepared_stats.get('poisoned_abs_to_target', float('nan')):.4f} "
            f"| surrogate_asr={prepared_stats.get('surrogate_asr', float('nan')):.4f} "
            f"| patch_linf={prepared_stats.get('patch_linf', float('nan')):.4f}"
        )

    generated_paths: Dict[Tuple[str, float], str] = {}
    summaries: Dict[Tuple[str, float], Dict[str, object]] = {}

    for experiment in experiments:
        attack_type = experiment["attack_type"]
        poison_ratio = float(experiment["poison_ratio"])
        train_seed = derive_stable_seed(base_seed, attack_type, poison_ratio, "train")
        test_seed = derive_stable_seed(base_seed, attack_type, poison_ratio, "final_test")

        print("-" * 60)
        print(
            f"attack={attack_type} ratio={poison_ratio:.2f} "
            f"| train_seed={train_seed} | final_test_seed={test_seed}"
        )

        poisoned_train_df, train_mask = generate_poisoned_dataframe(
            clean_df=task2_train_clean,
            attack=attack,
            attack_type=attack_type,
            poison_ratio=poison_ratio,
            rng_seed=train_seed,
        )
        poisoned_test_df, test_mask = generate_poisoned_dataframe(
            clean_df=final_test_clean,
            attack=attack,
            attack_type=attack_type,
            poison_ratio=poison_ratio,
            rng_seed=test_seed,
        )

        attack_info = {
            "attack_type": attack_type,
            "poison_ratio": poison_ratio,
            "y_target": attack.y_target,
            "epsilon_asr": attack.epsilon_asr,
            "n_poisoned_train": int(train_mask.sum()),
            "n_poisoned_test": int(test_mask.sum()),
            "base_seed": base_seed,
            "train_seed": train_seed,
            "test_seed": test_seed,
            "incremental_domain": "B0007",
            "final_test_domain": "B0018",
            "prepared_trigger_stats": prepared_summaries.get(attack_type, {}),
        }

        payload = build_paper_metadata(
            task2_train_clean=task2_train_clean,
            task2_val_clean=task2_val_clean,
            task2_holdout_clean=task2_holdout_clean,
            final_test_clean=final_test_clean,
            poisoned_train_df=poisoned_train_df,
            poisoned_test_df=poisoned_test_df,
            task2_ic_features=task2_ic_features,
            final_test_ic_features=final_test_ic_features,
            norm_params=norm_params,
            config=config,
            attack_info=attack_info,
        )

        filename = f"metadata_task2_poisoned_{attack_type}_ratio_{poison_ratio:.2f}.pkl"
        save_path = output_dir / filename
        with open(save_path, "wb") as file:
            pickle.dump(payload, file)

        key = (attack_type, poison_ratio)
        generated_paths[key] = str(save_path)
        summaries[key] = {
            "path": str(save_path),
            "n_poisoned_train": int(train_mask.sum()),
            "n_poisoned_test": int(test_mask.sum()),
            "actual_poison_ratio_train": float(train_mask.mean()),
            "actual_poison_ratio_test": float(test_mask.mean()),
            "train_seed": train_seed,
            "test_seed": test_seed,
            "prepared_trigger_stats": prepared_summaries.get(attack_type, {}),
        }

        print(
            f"saved={filename} | train={int(train_mask.sum())}/{len(train_mask)} | "
            f"final_test={int(test_mask.sum())}/{len(test_mask)}"
        )

    main_key = (main_experiment["attack_type"], float(main_experiment["poison_ratio"]))
    index_payload = {
        "config": config,
        "main_experiment": {
            "attack_type": main_experiment["attack_type"],
            "poison_ratio": float(main_experiment["poison_ratio"]),
            "metadata_path": generated_paths.get(main_key, ""),
            "summary": summaries.get(main_key, {}),
        },
        "expanded_experiments": [
            {
                "attack_type": item["attack_type"],
                "poison_ratio": float(item["poison_ratio"]),
                "metadata_path": generated_paths.get((item["attack_type"], float(item["poison_ratio"])), ""),
                "summary": summaries.get((item["attack_type"], float(item["poison_ratio"])), {}),
            }
            for item in expanded_experiments
        ],
        "paper_metadata_files": {
            f"{attack_type}_{ratio:.2f}": path
            for (attack_type, ratio), path in generated_paths.items()
        },
    }

    master_path = output_dir / "poison_metadata.pkl"
    with open(master_path, "wb") as file:
        pickle.dump(index_payload, file)

    print("=" * 60)
    print("Poison metadata generation completed")
    print(f"main={generated_paths.get(main_key, 'N/A')}")
    print(f"index={master_path}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
