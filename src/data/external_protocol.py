"""外部数据集分割协议的共享辅助函数。"""

from __future__ import annotations

from typing import Any

import pandas as pd


def ensure_str_list(value: Any) -> list[str]:
    """将配置值规范化为字符串列表。"""

    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value if item is not None]
    return [str(value)]


def get_protocol_lists(protocol: dict[str, Any]) -> dict[str, Any]:
    """从协议块中提取规范化的电池列表。"""

    task1_cfg = protocol.get("task1_split", {})
    task2_cfg = protocol.get("task2_split", {})
    return {
        "task1_train_batteries": ensure_str_list(
            task1_cfg.get("train_batteries", task1_cfg.get("train_battery"))
        ),
        "task1_old_test_batteries": ensure_str_list(task1_cfg.get("old_test_batteries")),
        "task1_val_batteries": ensure_str_list(
            task1_cfg.get("val_batteries", task1_cfg.get("val_battery"))
        ),
        "task2_incremental_batteries": ensure_str_list(
            task2_cfg.get("incremental_batteries", task2_cfg.get("incremental_battery"))
        ),
        "final_test_batteries": ensure_str_list(
            protocol.get("final_test_batteries", protocol.get("final_test_battery"))
        ),
    }


def filter_ic_by_dataframe(df: pd.DataFrame, ic_df: pd.DataFrame) -> pd.DataFrame:
    """通过 ``battery_id`` 和 ``cycle_index`` 提取分割对齐的 IC 行。"""

    if ic_df is None or len(ic_df) == 0 or len(df) == 0:
        return pd.DataFrame()
    keys = set(zip(df["battery_id"], df["cycle_index"]))
    mask = [(row["battery_id"], row["cycle_index"]) in keys for _, row in ic_df.iterrows()]
    return ic_df.loc[mask].copy() if any(mask) else pd.DataFrame()


def concat_frames(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """连接帧列表，同时丢弃空成员。"""

    valid_frames = [frame for frame in frames if frame is not None and len(frame) > 0]
    if not valid_frames:
        return pd.DataFrame()
    return pd.concat(valid_frames, ignore_index=True)


def split_external_protocol(
    all_batteries_data: list[dict[str, Any]],
    protocol: dict[str, Any],
) -> dict[str, Any]:
    """从外部协议构建 task1/task2/final-test 分割。"""

    task1_cfg = protocol.get("task1_split", {})
    task2_cfg = protocol.get("task2_split", {})
    split_lists = get_protocol_lists(protocol)

    battery_samples = {item["battery_id"]: item["samples"] for item in all_batteries_data}
    battery_ic_features = {item["battery_id"]: item["ic_features"] for item in all_batteries_data}

    task1_train_frames: list[pd.DataFrame] = []
    task1_old_test_frames: list[pd.DataFrame] = []
    task1_val_frames: list[pd.DataFrame] = []
    task1_train_ic_frames: list[pd.DataFrame] = []
    task1_old_test_ic_frames: list[pd.DataFrame] = []
    task1_val_ic_frames: list[pd.DataFrame] = []

    train_ratio = float(task1_cfg.get("train_ratio", 0.8))
    explicit_old_test = bool(split_lists["task1_old_test_batteries"])

    for battery_id in split_lists["task1_train_batteries"]:
        if battery_id not in battery_samples:
            continue
        df = pd.DataFrame(battery_samples[battery_id]).sort_values("cycle_index").reset_index(drop=True)
        ic_df = pd.DataFrame(battery_ic_features.get(battery_id, []))
        if explicit_old_test:
            task1_train_frames.append(df)
            task1_train_ic_frames.append(ic_df)
        else:
            n_train = int(len(df) * train_ratio)
            train_df = df.iloc[:n_train].copy().reset_index(drop=True)
            old_test_df = df.iloc[n_train:].copy().reset_index(drop=True)
            task1_train_frames.append(train_df)
            task1_old_test_frames.append(old_test_df)
            task1_train_ic_frames.append(filter_ic_by_dataframe(train_df, ic_df))
            task1_old_test_ic_frames.append(filter_ic_by_dataframe(old_test_df, ic_df))

    for battery_id in split_lists["task1_old_test_batteries"]:
        if battery_id not in battery_samples:
            continue
        df = pd.DataFrame(battery_samples[battery_id]).sort_values("cycle_index").reset_index(drop=True)
        ic_df = pd.DataFrame(battery_ic_features.get(battery_id, []))
        task1_old_test_frames.append(df)
        task1_old_test_ic_frames.append(ic_df)

    for battery_id in split_lists["task1_val_batteries"]:
        if battery_id not in battery_samples:
            continue
        df = pd.DataFrame(battery_samples[battery_id]).sort_values("cycle_index").reset_index(drop=True)
        ic_df = pd.DataFrame(battery_ic_features.get(battery_id, []))
        task1_val_frames.append(df)
        task1_val_ic_frames.append(ic_df)

    task1_train_df = concat_frames(task1_train_frames)
    task1_old_test_df = concat_frames(task1_old_test_frames)
    task1_val_df = concat_frames(task1_val_frames)
    task1_train_ic = concat_frames(task1_train_ic_frames)
    task1_old_test_ic = concat_frames(task1_old_test_ic_frames)
    task1_val_ic = concat_frames(task1_val_ic_frames)

    task2_train_frames: list[pd.DataFrame] = []
    task2_val_frames: list[pd.DataFrame] = []
    task2_holdout_frames: list[pd.DataFrame] = []
    task2_train_ic_frames: list[pd.DataFrame] = []
    task2_val_ic_frames: list[pd.DataFrame] = []
    task2_holdout_ic_frames: list[pd.DataFrame] = []

    task2_train_ratio = float(task2_cfg.get("train_ratio", 0.6))
    task2_val_ratio = float(task2_cfg.get("val_ratio", 0.2))
    for battery_id in split_lists["task2_incremental_batteries"]:
        if battery_id not in battery_samples:
            continue
        df = pd.DataFrame(battery_samples[battery_id]).sort_values("cycle_index").reset_index(drop=True)
        ic_df = pd.DataFrame(battery_ic_features.get(battery_id, []))
        n_total = len(df)
        n_train = int(n_total * task2_train_ratio)
        n_val = int(n_total * task2_val_ratio)
        train_df = df.iloc[:n_train].copy().reset_index(drop=True)
        val_df = df.iloc[n_train : n_train + n_val].copy().reset_index(drop=True)
        holdout_df = df.iloc[n_train + n_val :].copy().reset_index(drop=True)
        task2_train_frames.append(train_df)
        task2_val_frames.append(val_df)
        task2_holdout_frames.append(holdout_df)
        task2_train_ic_frames.append(filter_ic_by_dataframe(train_df, ic_df))
        task2_val_ic_frames.append(filter_ic_by_dataframe(val_df, ic_df))
        task2_holdout_ic_frames.append(filter_ic_by_dataframe(holdout_df, ic_df))

    task2_train_df = concat_frames(task2_train_frames)
    task2_val_df = concat_frames(task2_val_frames)
    task2_holdout_df = concat_frames(task2_holdout_frames)
    task2_train_ic = concat_frames(task2_train_ic_frames)
    task2_val_ic = concat_frames(task2_val_ic_frames)
    task2_holdout_ic = concat_frames(task2_holdout_ic_frames)

    final_test_frames: list[pd.DataFrame] = []
    final_test_ic_frames: list[pd.DataFrame] = []
    for battery_id in split_lists["final_test_batteries"]:
        if battery_id not in battery_samples:
            continue
        df = pd.DataFrame(battery_samples[battery_id]).sort_values("cycle_index").reset_index(drop=True)
        ic_df = pd.DataFrame(battery_ic_features.get(battery_id, []))
        final_test_frames.append(df)
        final_test_ic_frames.append(ic_df)

    final_test_df = concat_frames(final_test_frames)
    final_test_ic_df = concat_frames(final_test_ic_frames)

    return {
        "task1": {
            "train": task1_train_df,
            "val": task1_val_df,
            "test_old": task1_old_test_df,
            "ic_features": {
                "train": task1_train_ic,
                "val": task1_val_ic,
                "test_old": task1_old_test_ic,
            },
        },
        "task2": {
            "train": task2_train_df,
            "val": task2_val_df,
            "holdout": task2_holdout_df,
            "ic_features": {
                "train": task2_train_ic,
                "val": task2_val_ic,
                "holdout": task2_holdout_ic,
            },
        },
        "final_test": {
            "test_clean": final_test_df,
            "ic_features": {"test_clean": final_test_ic_df},
        },
    }
