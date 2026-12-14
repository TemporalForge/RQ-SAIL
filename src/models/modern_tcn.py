"""ModernTCN 主模型。

作用：
1. 为当前项目同时保留两套主干实现：
   - `simple`: 之前已经验证可跑通、结果更稳的简化版 ModernTCN 风格主干
   - `official_like`: 更接近官方 ModernTCN 思路的增强版主干
2. 通过统一的 `ModernTCN` 包装类按配置选择实现，避免脚本接口变化。
3. 保证现有训练、防御、攻击脚本继续复用 `get_last_layer()` 与 `get_feature_embedding()`。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

import torch
import torch.nn as nn


def normalize_modern_tcn_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize ModernTCN configuration to the direct model section."""

    if not isinstance(config, dict):
        raise TypeError(f"ModernTCN config must be a dict, got {type(config)!r}.")

    if "model" in config and isinstance(config["model"], dict):
        model_cfg = config["model"]
    else:
        model_cfg = config

    if "encoder" not in model_cfg:
        raise KeyError("ModernTCN config is missing the required 'encoder' section.")
    if "decoder" not in model_cfg:
        raise KeyError("ModernTCN config is missing the required 'decoder' section.")
    return model_cfg


def _ensure_list(value: Any, expected_len: int, name: str) -> List[Any]:
    """Expand a scalar config value to a fixed-length list when needed."""

    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        value_list = list(value)
    else:
        value_list = [value for _ in range(expected_len)]

    if len(value_list) != expected_len:
        raise ValueError(
            f"ModernTCN config '{name}' expects {expected_len} values, got {len(value_list)}."
        )
    return value_list


class DepthwiseSeparableConv1d(nn.Module):
    """Depthwise separable 1D convolution block used by the simple variant."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        padding: int = 0,
    ) -> None:
        super().__init__()
        self.depthwise = nn.Conv1d(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=kernel_size,
            padding=padding,
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            bias=True,
        )
        self.norm = nn.BatchNorm1d(out_channels)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.norm(x)
        x = self.activation(x)
        return x


class TCNEncoderBlock(nn.Module):
    """Residual temporal encoder block for the simple variant."""

    def __init__(self, channels: int, kernel_size: int, dropout: float) -> None:
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.block = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=padding),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            DepthwiseSeparableConv1d(
                in_channels=channels,
                out_channels=channels,
                kernel_size=kernel_size,
                padding=padding,
            ),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class ModernTCNSimpleBackbone(nn.Module):
    """Previously validated simple ModernTCN-style backbone."""

    def __init__(self, model_cfg: Dict[str, Any]) -> None:
        super().__init__()
        encoder_cfg = model_cfg["encoder"]
        decoder_cfg = model_cfg["decoder"]

        self.input_channels = int(model_cfg.get("input_channels", 3))
        self.sequence_length = int(model_cfg.get("sequence_length", 100))
        self.hidden_dim = int(encoder_cfg.get("hidden_dim", 64))
        self.num_blocks = int(
            encoder_cfg.get("num_blocks", encoder_cfg.get("num_layers", 4))
        )
        self.kernel_size = int(encoder_cfg.get("kernel_size", 7))
        self.dropout = float(encoder_cfg.get("dropout", 0.1))
        self.decoder_hidden_dim = int(decoder_cfg.get("hidden_dim", 32))
        self.output_dim = int(decoder_cfg.get("output_dim", 1))

        self.input_proj = nn.Conv1d(
            in_channels=self.input_channels,
            out_channels=self.hidden_dim,
            kernel_size=1,
        )
        self.encoder = nn.Sequential(
            *[
                TCNEncoderBlock(
                    channels=self.hidden_dim,
                    kernel_size=self.kernel_size,
                    dropout=self.dropout,
                )
                for _ in range(self.num_blocks)
            ]
        )
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.decoder = nn.Sequential(
            nn.Linear(self.hidden_dim, self.decoder_hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.decoder_hidden_dim, self.output_dim),
        )
        self.fc_final = self.decoder[-1]
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if x.dim() != 3:
            raise ValueError(f"Expected 3D input, got shape {tuple(x.shape)}.")

        if x.shape[1] != self.input_channels and x.shape[2] == self.input_channels:
            x = x.permute(0, 2, 1)
        elif x.shape[1] != self.input_channels:
            raise ValueError(
                "Input tensor must have channel dimension equal to "
                f"{self.input_channels}, got shape {tuple(x.shape)}."
            )

        x = self.input_proj(x)
        x = self.encoder(x)
        features = self.global_pool(x).squeeze(-1)
        output = self.decoder(features)
        if return_features:
            return output, features
        return output

    def get_last_layer(self) -> nn.Module:
        return self.fc_final

    def get_feature_embedding(self, x: torch.Tensor) -> torch.Tensor:
        _, features = self.forward(x, return_features=True)
        return features

    def get_decoder_edit_layer(self) -> nn.Linear:
        """Return the first decoder projection used by ORTCL-style editing."""

        edit_layer = self.decoder[0]
        if not isinstance(edit_layer, nn.Linear):
            raise TypeError("ModernTCN decoder[0] must be nn.Linear for ORTCL editing.")
        return edit_layer

    def get_decoder_edit_features(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Return ORTCL editing features around the first decoder projection."""

        features = self.get_feature_embedding(x)
        edit_layer = self.get_decoder_edit_layer()
        projected = edit_layer(features)
        if edit_layer.bias is not None:
            projected = projected - edit_layer.bias
        return {
            "decoder_input": features,
            "decoder_projected": projected,
        }

    def get_config_summary(self) -> Dict[str, Any]:
        return {
            "variant": "simple",
            "input_channels": self.input_channels,
            "sequence_length": self.sequence_length,
            "hidden_dim": self.hidden_dim,
            "num_blocks": self.num_blocks,
            "kernel_size": self.kernel_size,
            "dropout": self.dropout,
            "decoder_hidden_dim": self.decoder_hidden_dim,
            "output_dim": self.output_dim,
        }

    def get_tail_modules(self) -> List[nn.Module]:
        """Return the late-stage modules for controlled tail-only updates."""

        tail_modules: List[nn.Module] = []
        if len(self.encoder) > 0:
            tail_modules.append(self.encoder[-1])
        tail_modules.append(self.decoder)
        return tail_modules


class ChannelLayerNorm(nn.Module):
    """LayerNorm over the channel dimension for tensors shaped ``[B, C, T]``."""

    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(num_channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class RevIN(nn.Module):
    """Reversible instance normalization for multivariate time series."""

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = True) -> None:
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.affine_weight = nn.Parameter(torch.ones(1, 1, num_features))
            self.affine_bias = nn.Parameter(torch.zeros(1, 1, num_features))
        else:
            self.register_parameter("affine_weight", None)
            self.register_parameter("affine_bias", None)

    def forward(
        self,
        x: torch.Tensor,
        mode: str,
        stats: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        if mode == "norm":
            mean = x.mean(dim=1, keepdim=True)
            std = torch.clamp(x.std(dim=1, keepdim=True, unbiased=False), min=self.eps)
            x = (x - mean) / std
            if self.affine:
                x = x * self.affine_weight + self.affine_bias
            return x, (mean, std)
        if mode == "denorm":
            if stats is None:
                raise ValueError("RevIN denorm requires cached normalization stats.")
            mean, std = stats
            if self.affine:
                x = (x - self.affine_bias) / torch.clamp(self.affine_weight, min=self.eps)
            return x * std + mean
        raise ValueError(f"Unsupported RevIN mode: {mode}")


class TemporalLargeKernelBlock(nn.Module):
    """Large-kernel temporal mixing with a small-kernel auxiliary branch."""

    def __init__(
        self,
        channels: int,
        large_kernel: int,
        small_kernel: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.large_branch = nn.Conv1d(
            channels,
            channels,
            kernel_size=large_kernel,
            padding=large_kernel // 2,
            groups=channels,
            bias=False,
        )
        self.small_branch = nn.Conv1d(
            channels,
            channels,
            kernel_size=small_kernel,
            padding=small_kernel // 2,
            groups=channels,
            bias=False,
        )
        self.proj = nn.Conv1d(channels, channels, kernel_size=1, bias=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.large_branch(x) + self.small_branch(x)
        x = self.proj(x)
        return self.dropout(x)


class ChannelMixer(nn.Module):
    """ConvNeXt-style feed-forward channel mixer."""

    def __init__(self, channels: int, ffn_ratio: float, dropout: float) -> None:
        super().__init__()
        hidden_channels = max(channels, int(round(channels * ffn_ratio)))
        self.net = nn.Sequential(
            nn.Conv1d(channels, hidden_channels, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_channels, channels, kernel_size=1),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ModernTCNBlock(nn.Module):
    """One official-like ModernTCN stage block."""

    def __init__(
        self,
        channels: int,
        large_kernel: int,
        small_kernel: int,
        ffn_ratio: float,
        dropout: float,
        layer_scale_init_value: float,
    ) -> None:
        super().__init__()
        self.norm1 = ChannelLayerNorm(channels)
        self.temporal_mixer = TemporalLargeKernelBlock(
            channels=channels,
            large_kernel=large_kernel,
            small_kernel=small_kernel,
            dropout=dropout,
        )
        self.norm2 = ChannelLayerNorm(channels)
        self.channel_mixer = ChannelMixer(
            channels=channels,
            ffn_ratio=ffn_ratio,
            dropout=dropout,
        )
        self.layer_scale_1 = nn.Parameter(torch.ones(channels) * float(layer_scale_init_value))
        self.layer_scale_2 = nn.Parameter(torch.ones(channels) * float(layer_scale_init_value))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale_1 = self.layer_scale_1.view(1, -1, 1)
        scale_2 = self.layer_scale_2.view(1, -1, 1)
        x = x + scale_1 * self.temporal_mixer(self.norm1(x))
        x = x + scale_2 * self.channel_mixer(self.norm2(x))
        return x


class PatchStem(nn.Module):
    """Patch-style stem embedding for short time series."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        patch_size: int,
        patch_stride: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.proj = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=patch_size,
            stride=patch_stride,
            padding=patch_size // 2,
            bias=True,
        )
        self.norm = ChannelLayerNorm(out_channels)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = self.norm(x)
        x = self.activation(x)
        return self.dropout(x)


class DownsampleLayer(nn.Module):
    """Stage transition layer for the official-like variant."""

    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.norm = ChannelLayerNorm(in_channels)
        self.proj = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=max(1, stride),
            stride=max(1, stride),
            padding=0,
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.norm(x))


@dataclass
class ModernTCNStageConfig:
    channels: int
    num_blocks: int
    large_kernel: int
    small_kernel: int
    stride: int


class ModernTCNOfficialLikeBackbone(nn.Module):
    """More official-like ModernTCN backbone."""

    def __init__(self, model_cfg: Dict[str, Any]) -> None:
        super().__init__()
        encoder_cfg = model_cfg["encoder"]
        decoder_cfg = model_cfg["decoder"]
        patch_cfg = model_cfg.get("patch", {})
        revin_cfg = model_cfg.get("revin", {})

        self.input_channels = int(model_cfg.get("input_channels", 3))
        self.sequence_length = int(model_cfg.get("sequence_length", 100))
        self.use_revin = bool(revin_cfg.get("enabled", True))
        self.revin_affine = bool(revin_cfg.get("affine", True))
        self.patch_size = int(patch_cfg.get("patch_size", 3))
        self.patch_stride = int(patch_cfg.get("patch_stride", 1))
        self.dropout = float(encoder_cfg.get("dropout", 0.1))
        self.ffn_ratio = float(encoder_cfg.get("ffn_ratio", 2.0))
        self.layer_scale_init_value = float(
            encoder_cfg.get("layer_scale_init_value", 1e-3)
        )

        if "stage_dims" in encoder_cfg:
            stage_dims = [int(v) for v in encoder_cfg["stage_dims"]]
            stage_blocks = [int(v) for v in encoder_cfg.get("stage_blocks", [2] * len(stage_dims))]
            stage_large = [int(v) for v in encoder_cfg.get("large_kernels", [9] * len(stage_dims))]
            stage_small = [int(v) for v in encoder_cfg.get("small_kernels", [3] * len(stage_dims))]
            stage_strides = [int(v) for v in encoder_cfg.get("stage_strides", [1] * len(stage_dims))]
        else:
            hidden_dim = int(encoder_cfg.get("hidden_dim", 64))
            num_blocks = int(encoder_cfg.get("num_blocks", encoder_cfg.get("num_layers", 4)))
            kernel_size = int(encoder_cfg.get("kernel_size", 7))
            stage_dims = [hidden_dim]
            stage_blocks = [num_blocks]
            stage_large = [kernel_size]
            stage_small = [max(3, kernel_size // 2 * 2 + 1 if kernel_size > 3 else 3)]
            stage_strides = [1]

        n_stages = len(stage_dims)
        stage_blocks = [int(v) for v in _ensure_list(stage_blocks, n_stages, "stage_blocks")]
        stage_large = [int(v) for v in _ensure_list(stage_large, n_stages, "large_kernels")]
        stage_small = [int(v) for v in _ensure_list(stage_small, n_stages, "small_kernels")]
        stage_strides = [int(v) for v in _ensure_list(stage_strides, n_stages, "stage_strides")]

        self.stage_configs = [
            ModernTCNStageConfig(
                channels=stage_dims[idx],
                num_blocks=stage_blocks[idx],
                large_kernel=stage_large[idx],
                small_kernel=stage_small[idx],
                stride=stage_strides[idx],
            )
            for idx in range(n_stages)
        ]

        self.hidden_dim = int(stage_dims[0])
        self.num_blocks = int(sum(stage_blocks))
        self.kernel_size = int(max(stage_large))
        self.stage_dims = stage_dims
        self.stage_blocks = stage_blocks
        self.output_dim = int(decoder_cfg.get("output_dim", 1))
        self.decoder_hidden_dim = int(decoder_cfg.get("hidden_dim", stage_dims[-1] // 2))

        self.revin = RevIN(
            num_features=self.input_channels,
            affine=self.revin_affine,
        ) if self.use_revin else None

        self.stem = PatchStem(
            in_channels=self.input_channels,
            out_channels=stage_dims[0],
            patch_size=self.patch_size,
            patch_stride=self.patch_stride,
            dropout=self.dropout,
        )

        stages: List[nn.Module] = []
        transitions: List[nn.Module] = []
        for idx, stage_cfg in enumerate(self.stage_configs):
            stages.append(
                nn.Sequential(
                    *[
                        ModernTCNBlock(
                            channels=stage_cfg.channels,
                            large_kernel=stage_cfg.large_kernel,
                            small_kernel=stage_cfg.small_kernel,
                            ffn_ratio=self.ffn_ratio,
                            dropout=self.dropout,
                            layer_scale_init_value=self.layer_scale_init_value,
                        )
                        for _ in range(stage_cfg.num_blocks)
                    ]
                )
            )
            if idx < len(self.stage_configs) - 1:
                next_cfg = self.stage_configs[idx + 1]
                transitions.append(
                    DownsampleLayer(
                        in_channels=stage_cfg.channels,
                        out_channels=next_cfg.channels,
                        stride=max(1, next_cfg.stride),
                    )
                )

        self.stages = nn.ModuleList(stages)
        self.transitions = nn.ModuleList(transitions)
        self.final_norm = ChannelLayerNorm(stage_dims[-1])
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.decoder = nn.Sequential(
            nn.Linear(stage_dims[-1], self.decoder_hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.decoder_hidden_dim, self.output_dim),
        )
        self.fc_final = self.decoder[-1]
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        if self.revin is not None:
            x, _ = self.revin(x, mode="norm")
        x = x.permute(0, 2, 1)
        x = self.stem(x)
        for idx, stage in enumerate(self.stages):
            x = stage(x)
            if idx < len(self.transitions):
                x = self.transitions[idx](x)
        x = self.final_norm(x)
        return self.global_pool(x).squeeze(-1)

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if x.dim() != 3:
            raise ValueError(f"Expected 3D input, got shape {tuple(x.shape)}.")

        if x.shape[-1] == self.input_channels:
            x_tc = x
        elif x.shape[1] == self.input_channels:
            x_tc = x.transpose(1, 2)
        else:
            raise ValueError(
                "Input tensor must contain the configured channel dimension "
                f"{self.input_channels}, got shape {tuple(x.shape)}."
            )

        features = self.forward_features(x_tc)
        output = self.decoder(features)
        if return_features:
            return output, features
        return output

    def get_last_layer(self) -> nn.Module:
        return self.fc_final

    def get_feature_embedding(self, x: torch.Tensor) -> torch.Tensor:
        _, features = self.forward(x, return_features=True)
        return features

    def get_decoder_edit_layer(self) -> nn.Linear:
        """Return the first decoder projection used by ORTCL-style editing."""

        edit_layer = self.decoder[0]
        if not isinstance(edit_layer, nn.Linear):
            raise TypeError("ModernTCN decoder[0] must be nn.Linear for ORTCL editing.")
        return edit_layer

    def get_decoder_edit_features(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Return ORTCL editing features around the first decoder projection."""

        features = self.get_feature_embedding(x)
        edit_layer = self.get_decoder_edit_layer()
        projected = edit_layer(features)
        if edit_layer.bias is not None:
            projected = projected - edit_layer.bias
        return {
            "decoder_input": features,
            "decoder_projected": projected,
        }

    def get_config_summary(self) -> Dict[str, Any]:
        return {
            "variant": "official_like",
            "input_channels": self.input_channels,
            "sequence_length": self.sequence_length,
            "hidden_dim": self.hidden_dim,
            "num_blocks": self.num_blocks,
            "kernel_size": self.kernel_size,
            "dropout": self.dropout,
            "decoder_hidden_dim": self.decoder_hidden_dim,
            "output_dim": self.output_dim,
            "stage_dims": self.stage_dims,
            "stage_blocks": self.stage_blocks,
            "patch_size": self.patch_size,
            "patch_stride": self.patch_stride,
            "ffn_ratio": self.ffn_ratio,
            "use_revin": self.use_revin,
        }

    def get_tail_modules(self) -> List[nn.Module]:
        """Return the late-stage modules for controlled tail-only updates."""

        tail_modules: List[nn.Module] = []
        if len(self.stages) > 0:
            tail_modules.append(self.stages[-1])
        tail_modules.append(self.final_norm)
        tail_modules.append(self.decoder)
        return tail_modules


class ModernTCN(nn.Module):
    """Wrapper that selects the configured ModernTCN backbone variant."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__()
        model_cfg = normalize_modern_tcn_config(config)
        self.config = model_cfg
        self.variant = str(model_cfg.get("variant", "simple")).lower()

        if self.variant == "simple":
            self.impl = ModernTCNSimpleBackbone(model_cfg)
        elif self.variant == "official_like":
            self.impl = ModernTCNOfficialLikeBackbone(model_cfg)
        else:
            raise ValueError(
                f"Unsupported ModernTCN variant: {self.variant}. "
                "Use 'simple' or 'official_like'."
            )

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return self.impl(x, return_features=return_features)

    def get_last_layer(self) -> nn.Module:
        return self.impl.get_last_layer()

    @property
    def decoder(self) -> nn.Module:
        """Expose the regression decoder for controlled incremental updates."""

        return self.impl.decoder

    def get_feature_embedding(self, x: torch.Tensor) -> torch.Tensor:
        return self.impl.get_feature_embedding(x)

    def get_decoder_edit_layer(self) -> nn.Linear:
        """Expose the first editable decoder projection for ORTCL-style editing."""

        if hasattr(self.impl, "get_decoder_edit_layer"):
            return self.impl.get_decoder_edit_layer()
        raise AttributeError("Current ModernTCN implementation does not expose ORTCL edit layer.")

    def get_decoder_edit_features(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Expose ORTCL editing features around the first decoder projection."""

        if hasattr(self.impl, "get_decoder_edit_features"):
            return self.impl.get_decoder_edit_features(x)
        raise AttributeError("Current ModernTCN implementation does not expose ORTCL edit features.")

    def get_config_summary(self) -> Dict[str, Any]:
        return self.impl.get_config_summary()

    def get_tail_modules(self) -> List[nn.Module]:
        """Expose late-stage modules for tail-only fine-tuning."""

        if hasattr(self.impl, "get_tail_modules"):
            return self.impl.get_tail_modules()
        return [self.get_last_layer()]
