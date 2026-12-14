"""Faithful single-process implementation of the C-Flat optimizer.

The update follows Eqs. (5)--(8) of Bian et al., NeurIPS 2024, and the
authors' public implementation at commit
``f57a557523136834bdc28a4902cde9842859b2a8``.  The implementation below is
written for this project rather than copied from the authors' repository.  It
preserves the official four-gradient evaluation order, perturbation order,
and final gradient aggregation while removing distributed-only plumbing.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

import torch
import torch.nn as nn


def _disable_batchnorm_running_stats(model: nn.Module) -> None:
    """Freeze BatchNorm running statistics during perturbed forward passes."""

    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            if not hasattr(module, "_cflat_backup_momentum"):
                module._cflat_backup_momentum = module.momentum  # type: ignore[attr-defined]
            module.momentum = 0.0


def _enable_batchnorm_running_stats(model: nn.Module) -> None:
    """Restore BatchNorm momentum after a C-Flat step."""

    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm) and hasattr(
            module, "_cflat_backup_momentum"
        ):
            module.momentum = module._cflat_backup_momentum  # type: ignore[attr-defined]


Closure = Callable[[], tuple[torch.Tensor, list[torch.Tensor]]]


class CFlatOptimizer(torch.optim.Optimizer):
    """C-Flat wrapper around a standard PyTorch optimizer.

    Parameters mirror the official implementation.  ``rho=0.2`` and
    ``lamb=0.2`` are the authors' public defaults.  ``step`` requires a
    closure that performs a fresh forward/backward pass and returns
    ``(outputs, component_losses)``.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        base_optimizer: torch.optim.Optimizer,
        model: nn.Module,
        *,
        rho: float = 0.2,
        lamb: float = 0.2,
        adaptive: bool = False,
        perturb_eps: float = 1e-12,
    ) -> None:
        params = list(params)
        if rho < 0:
            raise ValueError(f"rho must be non-negative, got {rho}")
        defaults: dict[str, Any] = {"adaptive": bool(adaptive)}
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer
        self.param_groups = self.base_optimizer.param_groups
        self.model = model
        self.rho = float(rho)
        self.lamb = float(lamb)
        self.adaptive = bool(adaptive)
        self.perturb_eps = float(perturb_eps)

    def zero_grad(self, set_to_none: bool = False) -> None:
        self.base_optimizer.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict[str, Any]:
        return self.base_optimizer.state_dict()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.base_optimizer.load_state_dict(state_dict)
        self.param_groups = self.base_optimizer.param_groups

    def _parameters_with_grad(self) -> list[torch.nn.Parameter]:
        return [
            parameter
            for group in self.param_groups
            for parameter in group["params"]
            if parameter.grad is not None
        ]

    @torch.no_grad()
    def _gradient_norm(self) -> torch.Tensor:
        parameters = self._parameters_with_grad()
        if not parameters:
            return torch.zeros((), device=next(self.model.parameters()).device)
        norms = []
        for parameter in parameters:
            scale = torch.abs(parameter) if self.adaptive else 1.0
            norms.append((scale * parameter.grad).norm(p=2))
        return torch.stack(norms).norm(p=2)

    @torch.no_grad()
    def _first_perturbation(self) -> None:
        scale = self.rho / (self._gradient_norm() + self.perturb_eps)
        for parameter in self._parameters_with_grad():
            state = self.state[parameter]
            state["g0"] = parameter.grad.detach().clone()
            perturbation = parameter.grad * scale.to(parameter)
            parameter.add_(perturbation)
            state["e0"] = perturbation

    @torch.no_grad()
    def _restore(self, key: str) -> None:
        for group in self.param_groups:
            for parameter in group["params"]:
                perturbation = self.state[parameter].get(key)
                if perturbation is not None:
                    parameter.sub_(perturbation)

    @torch.no_grad()
    def _gradient_norm_ascent(self) -> None:
        for parameter in self._parameters_with_grad():
            state = self.state[parameter]
            state["g1"] = parameter.grad.detach().clone()
            parameter.grad.sub_(state["g0"])

        scale = self.rho / (self._gradient_norm() + self.perturb_eps)
        for parameter in self._parameters_with_grad():
            perturbation = parameter.grad * scale.to(parameter)
            if self.adaptive:
                perturbation = perturbation * parameter.pow(2)
            parameter.add_(perturbation)
            self.state[parameter]["e12"] = perturbation

    @torch.no_grad()
    def _second_perturbation(self) -> None:
        scale = self.rho / (self._gradient_norm() + self.perturb_eps)
        for parameter in self._parameters_with_grad():
            state = self.state[parameter]
            state["g2"] = parameter.grad.detach().clone()
            perturbation = parameter.grad * scale.to(parameter)
            parameter.add_(perturbation)
            state["e12"] = state["e12"] + perturbation

    @torch.no_grad()
    def _aggregate_gradients(self) -> None:
        for parameter in self._parameters_with_grad():
            state = self.state[parameter]
            parameter.grad.copy_(
                state["g1"] + self.lamb * (parameter.grad.detach() - state["g2"])
            )

    def _forward_backward(self, closure: Closure) -> tuple[torch.Tensor, list[torch.Tensor]]:
        self.zero_grad(set_to_none=False)
        with torch.enable_grad():
            outputs, losses = closure()
            if not losses:
                raise ValueError("C-Flat closure returned no loss components.")
            sum(losses).backward()
        return outputs, losses

    def step(
        self,
        closure: Closure | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if closure is None:
            raise ValueError("CFlatOptimizer.step requires a closure.")

        outputs, losses = self._forward_backward(closure)
        self._first_perturbation()
        _disable_batchnorm_running_stats(self.model)
        try:
            self._forward_backward(closure)
            self._restore("e0")
            self._gradient_norm_ascent()
            self._forward_backward(closure)
            self._second_perturbation()
            self._forward_backward(closure)
            self._aggregate_gradients()
            self._restore("e12")
            self.base_optimizer.step()
        finally:
            _enable_batchnorm_running_stats(self.model)

        return outputs, losses
