"""DSOF-adapted: a ModernTCN teacher plus a scalar residual student.

Mechanism reference: yyalau/iclr2025_dsof, commit
11cebd980a1f77ef0e1db9ac313dbfe6d37984e9. This is an original task adaptation,
not an exact reproduction of the original multistep forecasting experiment.
"""

from __future__ import annotations

import hashlib

import torch
from torch import nn

from src.models.modern_tcn import ModernTCN
from src.utils.utils import load_config


def state_digest(model: nn.Module) -> str:
    """Hash parameters and persistent buffers, including BatchNorm statistics."""
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        array = value.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


class DSOFSOHRegressor(nn.Module):
    """Predict scalar SOH; detach the teacher in the student residual path."""

    def __init__(self, config: dict, teacher: nn.Module | None = None):
        super().__init__()
        self.teacher = teacher if teacher is not None else ModernTCN(
            load_config(config["teacher_config_path"])
        )
        self.sequence_length = int(config.get("sequence_length", 100))
        self.input_channels = int(config.get("input_channels", 3))
        student = config.get("student", {})
        if not student.get("zero_initialize_output", True):
            raise ValueError("DSOF-adapted requires a zero-initialized residual output.")
        widths = [self.sequence_length * self.input_channels + 1]
        widths.extend(int(width) for width in student.get("hidden_dims", [16, 16]))
        if len(widths) < 2 or min(widths) < 1:
            raise ValueError("Student hidden dimensions must be positive.")
        activation = student.get("activation", "Identity")
        if activation not in {"Identity", "GELU", "ReLU"}:
            raise ValueError("Unsupported residual student activation.")
        layers = []
        for before, after in zip(widths[:-1], widths[1:]):
            layers.extend([nn.Linear(before, after), getattr(nn, activation)()])
        self.student = nn.Sequential(*layers, nn.Linear(widths[-1], 1))
        nn.init.zeros_(self.student[-1].weight)
        nn.init.zeros_(self.student[-1].bias)
        self._frozen_for_evaluation = False

    def residual(self, features: torch.Tensor, teacher_prediction: torch.Tensor):
        values = torch.cat([features.flatten(1), teacher_prediction.detach()], dim=1)
        return self.student(values)

    def forward(self, features: torch.Tensor):
        if features.ndim != 3 or tuple(features.shape[1:]) != (
            self.sequence_length, self.input_channels
        ):
            raise ValueError("DSOF-adapted requires (batch, sequence_length, channels).")
        if self._frozen_for_evaluation:
            if torch.is_grad_enabled() or any(module.training for module in self.modules()):
                raise RuntimeError("Frozen evaluation requires eval mode and no gradients.")
            if any(parameter.requires_grad for parameter in self.parameters()):
                raise RuntimeError("Frozen evaluation has trainable parameters.")
        coarse = self.teacher(features)
        return coarse + self.residual(features, coarse)

    def freeze_for_evaluation(self):
        self.eval()
        self.requires_grad_(False)
        self._frozen_for_evaluation = True

    def assert_frozen_state(self, expected_digest: str):
        if not self._frozen_for_evaluation:
            raise AssertionError("Evaluation was not frozen.")
        if state_digest(self) != expected_digest:
            raise AssertionError("Parameters or persistent buffers changed during evaluation.")
        if any(parameter.grad is not None for parameter in self.parameters()):
            raise AssertionError("Evaluation produced gradients.")
