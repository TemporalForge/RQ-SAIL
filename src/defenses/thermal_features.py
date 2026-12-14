"""热分支辅助特征。

作用：
1. 从预处理后的三通道序列中提取温度统计摘要，供 PSD 2.0 的候选热分支使用。
2. 保持实现足够轻量，不引入额外传感器假设或复杂热模型。
3. 默认仅作为候选增强分支，不改变当前主线默认行为。
"""

from __future__ import annotations

from typing import Union

import numpy as np
import torch


ArrayLike = Union[np.ndarray, torch.Tensor]


def extract_thermal_summary_features(sequences: ArrayLike) -> np.ndarray:
    """从一批序列中提取简单的温度统计摘要特征。

    预期输入形状：
    - 单个样本：``[T, C]``
    - 一批样本：``[B, T, C]``

    当前预处理管道将温度存储为最后一个通道。
    """

    if isinstance(sequences, torch.Tensor):
        array = sequences.detach().cpu().numpy()
    else:
        array = np.asarray(sequences)

    if array.ndim == 2:
        array = array[None, ...]
    if array.ndim != 3:
        raise ValueError(f"Thermal summary expects [B, T, C], got shape {array.shape}.")
    if array.shape[-1] < 3:
        raise ValueError("Thermal summary requires the temperature channel to be present.")

    temperature = array[..., -1].astype(np.float32)
    start_temp = temperature[:, :1]
    delta = temperature - start_temp
    diff = np.diff(temperature, axis=1, prepend=temperature[:, :1])

    summary = np.stack(
        [
            np.mean(temperature, axis=1),
            np.std(temperature, axis=1),
            temperature[:, -1] - temperature[:, 0],
            np.max(delta, axis=1),
            np.mean(np.abs(diff), axis=1),
        ],
        axis=1,
    )
    return summary.astype(np.float32)
