"""冻结物理教师 MLP。

作用：
1. 输入 IC 峰特征，输出 SOH 物理先验预测。
2. 在 Task1 干净样本上训练，随后在增量阶段保持冻结。
3. 为 defense_v7 提供 physics consistency 信号。
"""

from __future__ import annotations

from typing import Any, Dict, List

import torch
import torch.nn as nn


def normalize_physics_teacher_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """将物理教师配置规范化为直接教师配置段。

    Args:
        config: 原始配置字典。

    Returns:
        规范化后的物理教师配置字典。
    """

    if not isinstance(config, dict):
        raise TypeError(f"PhysicsTeacherMLP config must be a dict, got {type(config)!r}.")

    if "physics_teacher" in config and isinstance(config["physics_teacher"], dict):
        teacher_cfg = config["physics_teacher"]
    else:
        teacher_cfg = config

    return teacher_cfg


class PhysicsTeacherMLP(nn.Module):
    """小型 MLP，将 IC 特征映射到 SOH。"""

    def __init__(self, config: Dict[str, Any]) -> None:
        """初始化物理教师。

        Args:
            config: 直接物理教师配置或包含 ``physics_teacher`` 的根配置。
        """

        super().__init__()
        teacher_cfg = normalize_physics_teacher_config(config)

        self.config = teacher_cfg
        self.input_dim = int(teacher_cfg.get("input_dim", 2))
        self.hidden_dims = [int(dim) for dim in teacher_cfg.get("hidden_dims", [64, 32])]
        self.output_dim = int(teacher_cfg.get("output_dim", 1))
        self.activation_name = str(teacher_cfg.get("activation", "relu")).lower()

        layers: List[nn.Module] = []
        prev_dim = self.input_dim
        activation_layer: type[nn.Module] = nn.GELU if self.activation_name == "gelu" else nn.ReLU

        for hidden_dim in self.hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(activation_layer())
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, self.output_dim))
        self.network = nn.Sequential(*layers)
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """使用 Xavier 均匀初始化线性层权重。"""

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, ic_features: torch.Tensor) -> torch.Tensor:
        """从 IC 特征预测 SOH。

        Args:
            ic_features: 形状为 ``[B, 2]`` 的张量。

        Returns:
            预测的 SOH 张量，形状为 ``[B, 1]``。
        """

        return self.network(ic_features)

    def freeze(self) -> None:
        """冻结所有参数并切换到评估模式。"""

        for param in self.parameters():
            param.requires_grad = False
        self.eval()

    def unfreeze(self) -> None:
        """解冻所有参数并切换到训练模式。"""

        for param in self.parameters():
            param.requires_grad = True
        self.train()

    def get_config_summary(self) -> Dict[str, Any]:
        """返回当前教师超参数的简洁摘要。"""

        return {
            "input_dim": self.input_dim,
            "hidden_dims": self.hidden_dims,
            "output_dim": self.output_dim,
            "activation": self.activation_name,
        }
