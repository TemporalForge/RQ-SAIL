"""FSNet adapted from online forecasting to sequence-to-one SOH regression.

The gradient adapter, fast/slow gradient memories, trigger rule, and associative
memory follow the Salesforce FSNet implementation at commit
``c776afc623fa6384a6a559121aacadd2bbea5968``.  Engineering changes are limited
to device-agnostic buffers, checkpoint-persistent online state, and a scalar SOH
regression head.  The original project is distributed under BSD-3-Clause; its
notice is retained in ``third_party/fsnet/LICENSE``.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F


def _normalize_memory(memory: torch.Tensor) -> torch.Tensor:
    norm = torch.norm(memory)
    norm = torch.relu(norm - 1.0) + 1.0
    return memory / norm


class FSNetAdaptiveConv1d(nn.Module):
    """Official FSNet gradient adapter and associative memory for one Conv1d."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        dilation: int = 1,
        slow_gamma: float = 0.9,
        fast_gamma: float = 0.3,
        trigger_threshold: float = 0.75,
        memory_slots: int = 32,
        controller_hidden: int = 64,
        attention_temperature: float = 0.5,
        topk: int = 2,
    ) -> None:
        super().__init__()
        if out_channels % in_channels != 0:
            raise ValueError(
                "FSNet adaptive convolution requires out_channels divisible by "
                f"in_channels, got {in_channels}->{out_channels}."
            )
        receptive_field = (kernel_size - 1) * dilation + 1
        self.padding = receptive_field // 2
        self.remove = 1 if receptive_field % 2 == 0 else 0
        self.dilation = int(dilation)
        self.kernel_size = int(kernel_size)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)

        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            padding=self.padding,
            dilation=dilation,
            bias=False,
        )
        self.bias = nn.Parameter(torch.zeros(out_channels))

        weight_dim = self.conv.weight.numel()
        self.n_chunks = in_channels
        self.chunk_in_dim = weight_dim // self.n_chunks
        self.chunk_weight_dim = in_channels * kernel_size // self.n_chunks
        self.output_per_chunk = out_channels // in_channels

        self.controller = nn.Sequential(
            nn.Linear(self.chunk_in_dim, controller_hidden),
            nn.SiLU(),
        )
        self.calib_weight = nn.Linear(controller_hidden, self.chunk_weight_dim)
        self.calib_bias = nn.Linear(controller_hidden, self.output_per_chunk)
        self.calib_feature = nn.Linear(controller_hidden, self.output_per_chunk)

        memory_dim = self.n_chunks * (
            self.chunk_weight_dim + 2 * self.output_per_chunk
        )
        memory = torch.empty(memory_dim, memory_slots)
        nn.init.xavier_uniform_(memory)
        self.memory = nn.Parameter(_normalize_memory(memory), requires_grad=False)

        self.register_buffer("slow_gradient", torch.zeros(weight_dim))
        self.register_buffer("fast_gradient", torch.zeros(weight_dim))
        self.register_buffer("query_ema", torch.zeros(memory_dim))
        self.register_buffer(
            "query_ema_initialized", torch.tensor(False, dtype=torch.bool)
        )
        self.register_buffer("memory_trigger", torch.tensor(False, dtype=torch.bool))

        self.slow_gamma = float(slow_gamma)
        self.fast_gamma = float(fast_gamma)
        self.trigger_threshold = float(trigger_threshold)
        self.attention_temperature = float(attention_temperature)
        self.topk = int(topk)

    def controller_parameters(self) -> Iterator[nn.Parameter]:
        for module in (
            self.controller,
            self.calib_weight,
            self.calib_bias,
            self.calib_feature,
        ):
            yield from module.parameters()

    @torch.no_grad()
    def store_gradient(self, *, memory_active: bool) -> None:
        """Update the official fast/slow normalized-gradient traces."""

        if self.conv.weight.grad is None:
            return
        gradient = F.normalize(self.conv.weight.grad.detach().clone()).reshape(-1)
        self.fast_gradient.mul_(self.fast_gamma).add_(
            gradient, alpha=1.0 - self.fast_gamma
        )
        if memory_active:
            similarity = F.cosine_similarity(
                self.fast_gradient,
                self.slow_gradient,
                dim=0,
                eps=1e-6,
            )
            if similarity < -self.trigger_threshold:
                self.memory_trigger.fill_(True)
        self.slow_gradient.mul_(self.slow_gamma).add_(
            gradient, alpha=1.0 - self.slow_gamma
        )

    def _calibration(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        chunks = self.slow_gradient.view(self.n_chunks, -1)
        representation = self.controller(chunks)
        weight = self.calib_weight(representation)
        bias = self.calib_bias(representation)
        feature = self.calib_feature(representation)
        query = torch.cat([weight.reshape(-1), bias.reshape(-1), feature.reshape(-1)])

        if not bool(self.query_ema_initialized.item()):
            self.query_ema.copy_(query.detach())
            self.query_ema_initialized.fill_(True)
        else:
            self.query_ema.mul_(self.fast_gamma).add_(
                query.detach(), alpha=1.0 - self.fast_gamma
            )
            query = self.query_ema

        if bool(self.memory_trigger.item()):
            self.memory_trigger.fill_(False)
            attention = F.softmax(
                query @ self.memory / self.attention_temperature,
                dim=-1,
            )
            values, indices = torch.topk(attention, self.topk)
            selected = torch.index_select(self.memory, 1, indices)

            # The public FSNet implementation uses the selected slot indices as
            # the retrieval coefficients.  This is retained for fidelity.
            retrieved = selected @ indices.unsqueeze(1).to(selected.dtype)

            sparse_attention = torch.zeros_like(attention)
            sparse_attention[indices] = values
            update = retrieved @ sparse_attention.unsqueeze(0)
            mask = torch.ones_like(update)
            mask[:, indices] = self.trigger_threshold
            with torch.no_grad():
                self.memory.copy_(
                    _normalize_memory(
                        mask * self.memory + (1.0 - mask) * update
                    )
                )

            chunk_dim = weight.size(0)
            retrieved_chunks = torch.split(retrieved, chunk_dim)
            n_weight = weight.size(1)
            n_bias = bias.size(1)
            n_feature = feature.size(1)
            old_weight = torch.cat(retrieved_chunks[:n_weight])
            old_bias = torch.cat(
                retrieved_chunks[n_weight : n_weight + n_bias]
            )
            old_feature = torch.cat(retrieved_chunks[-n_feature:])
            keep = self.trigger_threshold
            weight = keep * weight + (1.0 - keep) * old_weight.view_as(weight)
            bias = keep * bias + (1.0 - keep) * old_bias.view_as(bias)
            feature = keep * feature + (1.0 - keep) * old_feature.view_as(feature)

        return weight.unsqueeze(0), bias.reshape(-1), feature.reshape(1, -1, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        weight_scale, bias_scale, feature_scale = self._calibration()
        calibrated_weight = self.conv.weight * weight_scale
        output = F.conv1d(
            inputs,
            calibrated_weight,
            bias=self.bias * bias_scale,
            padding=self.padding,
            dilation=self.dilation,
        )
        output = feature_scale * output
        if self.remove > 0:
            output = output[..., : -self.remove]
        return output


class FSNetConvBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        kernel_size: int,
        dilation: int,
        slow_gamma: float,
        fast_gamma: float,
        trigger_threshold: float,
        memory_slots: int,
        controller_hidden: int,
        attention_temperature: float,
        topk: int,
        final: bool,
    ) -> None:
        super().__init__()
        kwargs = {
            "kernel_size": kernel_size,
            "dilation": dilation,
            "slow_gamma": slow_gamma,
            "fast_gamma": fast_gamma,
            "trigger_threshold": trigger_threshold,
            "memory_slots": memory_slots,
            "controller_hidden": controller_hidden,
            "attention_temperature": attention_temperature,
            "topk": topk,
        }
        self.conv1 = FSNetAdaptiveConv1d(in_channels, out_channels, **kwargs)
        self.conv2 = FSNetAdaptiveConv1d(out_channels, out_channels, **kwargs)
        self.projector = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels or final
            else None
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = inputs if self.projector is None else self.projector(inputs)
        hidden = self.conv1(F.gelu(inputs))
        hidden = self.conv2(F.gelu(hidden))
        return hidden + residual


class FSNetSOHRegressor(nn.Module):
    """Official FSNet TCN and online adapter with a scalar SOH head."""

    def __init__(self, config: dict) -> None:
        super().__init__()
        cfg = config.get("model", config)
        self.input_channels = int(cfg.get("input_channels", 3))
        self.sequence_length = int(cfg.get("sequence_length", 100))
        self.hidden_dim = int(cfg.get("hidden_dim", 64))
        self.output_dim = int(cfg.get("output_dim", 320))
        self.depth = int(cfg.get("depth", 10))
        self.kernel_size = int(cfg.get("kernel_size", 3))
        self.dropout = float(cfg.get("dropout", 0.1))
        self.memory_active = False

        slow_gamma = float(cfg.get("slow_gamma", 0.9))
        fast_gamma = float(cfg.get("fast_gamma", 0.3))
        trigger_threshold = float(cfg.get("trigger_threshold", 0.75))
        memory_slots = int(cfg.get("memory_slots", 32))
        controller_hidden = int(cfg.get("controller_hidden", 64))
        attention_temperature = float(cfg.get("attention_temperature", 0.5))
        topk = int(cfg.get("topk", 2))

        self.input_projection = nn.Linear(self.input_channels, self.hidden_dim)
        channels = [self.hidden_dim] * self.depth + [self.output_dim]
        blocks = []
        for index, out_channels in enumerate(channels):
            in_channels = channels[index - 1] if index > 0 else self.hidden_dim
            blocks.append(
                FSNetConvBlock(
                    in_channels,
                    out_channels,
                    kernel_size=self.kernel_size,
                    dilation=2**index,
                    slow_gamma=slow_gamma,
                    fast_gamma=fast_gamma,
                    trigger_threshold=trigger_threshold,
                    memory_slots=memory_slots,
                    controller_hidden=controller_hidden,
                    attention_temperature=attention_temperature,
                    topk=topk,
                    final=index == len(channels) - 1,
                )
            )
        self.feature_extractor = nn.Sequential(*blocks)
        self.representation_dropout = nn.Dropout(self.dropout)
        self.regressor = nn.Linear(self.output_dim, 1)

    def set_memory_active(self, active: bool) -> None:
        self.memory_active = bool(active)

    @torch.no_grad()
    def store_gradients(self) -> None:
        for module in self.modules():
            if isinstance(module, FSNetAdaptiveConv1d):
                module.store_gradient(memory_active=self.memory_active)

    def get_feature_embedding(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.dim() != 3:
            raise ValueError(f"Expected 3D input, got {tuple(inputs.shape)}")
        if inputs.shape[-1] != self.input_channels and inputs.shape[1] == self.input_channels:
            inputs = inputs.transpose(1, 2)
        if inputs.shape[-1] != self.input_channels:
            raise ValueError(
                f"Expected {self.input_channels} input channels, got {tuple(inputs.shape)}"
            )
        hidden = self.input_projection(inputs).transpose(1, 2)
        hidden = self.representation_dropout(self.feature_extractor(hidden))
        return hidden[:, :, -1]

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.regressor(self.get_feature_embedding(inputs))

    def get_last_layer(self) -> nn.Linear:
        return self.regressor

    def get_config_summary(self) -> dict[str, int | float | str]:
        return {
            "variant": "fsnet_adapted_sequence_to_one",
            "input_channels": self.input_channels,
            "sequence_length": self.sequence_length,
            "hidden_dim": self.hidden_dim,
            "output_dim": self.output_dim,
            "depth": self.depth,
            "kernel_size": self.kernel_size,
        }
