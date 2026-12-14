"""ORTCL 风格正交编辑工具。

作用：
1. 按官方 ORTCL 仓库 `finedit()` 的核心公式，对单个线性投影层做一次正交旋转编辑。
2. 从模型中提取“投影前输入 K / 投影后输出 V”特征库，用于旧域 vs 新域的权重编辑。
3. 为增量训练器提供与主流程解耦的可复用数学与特征采样工具。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


@dataclass
class ORTCLEditBank:
    """One compact feature bank used by ORTCL-style weight editing."""

    decoder_input: torch.Tensor
    decoder_projected: torch.Tensor


@dataclass
class ORTCLEditResult:
    """Output of one ORTCL-style weight editing step."""

    edited_weight: torch.Tensor
    input_rotation_error: float
    output_rotation_error: float
    bank_old_samples: int
    bank_new_samples: int


def _orthogonality_error(matrix: torch.Tensor) -> float:
    """Return Frobenius orthogonality error for a square/rectangular matrix."""

    if matrix.numel() == 0:
        return 0.0
    dim = matrix.shape[1]
    identity = torch.eye(dim, device=matrix.device, dtype=matrix.dtype)
    return float(torch.norm(matrix.T @ matrix - identity, p="fro").item())


def collect_decoder_edit_bank(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    max_batches: Optional[int] = None,
) -> ORTCLEditBank:
    """Collect decoder edit features from a dataloader."""

    model.eval()
    inputs: list[torch.Tensor] = []
    projected: list[torch.Tensor] = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(data_loader):
            features = batch["features"].to(device)
            edit_features = model.get_decoder_edit_features(features)
            inputs.append(edit_features["decoder_input"].detach())
            projected.append(edit_features["decoder_projected"].detach())
            if max_batches is not None and (batch_idx + 1) >= max_batches:
                break

    if not inputs or not projected:
        raise ValueError("ORTCL edit bank collection produced no samples.")

    return ORTCLEditBank(
        decoder_input=torch.cat(inputs, dim=0),
        decoder_projected=torch.cat(projected, dim=0),
    )


def compute_ortcl_projection_edit(
    reference_weight: torch.Tensor,
    old_bank: ORTCLEditBank,
    new_bank: ORTCLEditBank,
    rank: Optional[int] = None,
    ridge: float = 1.0e-6,
) -> ORTCLEditResult:
    """Compute one ORTCL-style edited projection weight.

    This follows the public ORTCL repository's `finedit()` logic:
    1. SVD on the original projection weight.
    2. Project concatenated old/new decoder inputs onto the weight row-space.
    3. Solve one input-side orthogonal basis `S`.
    4. Solve one output-side orthogonal rotation `R`.
    5. Compose edited weight `W* = R @ W @ S^T`.
    """

    if reference_weight.ndim != 2:
        raise ValueError("ORTCL reference weight must be a 2D matrix.")

    device = reference_weight.device
    dtype = reference_weight.dtype
    weight = reference_weight.detach().to(device=device, dtype=dtype)

    k_old = old_bank.decoder_input.detach().to(device=device, dtype=dtype).T
    v_old = old_bank.decoder_projected.detach().to(device=device, dtype=dtype).T
    k_new = new_bank.decoder_input.detach().to(device=device, dtype=dtype).T
    v_new = new_bank.decoder_projected.detach().to(device=device, dtype=dtype).T

    _, singular_values, v0_t = torch.linalg.svd(weight, full_matrices=False)
    if rank is not None:
        kept = max(1, min(int(rank), singular_values.shape[0]))
        v0_t = v0_t[:kept, :]
    v0 = v0_t.T

    k_combined = torch.cat([k_old, k_new], dim=1)
    k_proj = v0 @ (v0_t @ k_combined)
    u_x, _, _ = torch.linalg.svd(k_proj, full_matrices=True)
    s_matrix = u_x

    a_term = weight @ (s_matrix.T @ k_old)
    b_term = weight @ (s_matrix.T @ k_new)

    ridge_eye = ridge * torch.eye(weight.shape[0], device=device, dtype=dtype)
    m_matrix = v_old @ a_term.T + v_new @ b_term.T + ridge_eye
    u_m, _, v_m_t = torch.linalg.svd(m_matrix, full_matrices=False)
    r_matrix = u_m @ v_m_t

    edited_weight = r_matrix @ (weight @ s_matrix.T)
    return ORTCLEditResult(
        edited_weight=edited_weight.detach(),
        input_rotation_error=_orthogonality_error(s_matrix),
        output_rotation_error=_orthogonality_error(r_matrix),
        bank_old_samples=int(old_bank.decoder_input.shape[0]),
        bank_new_samples=int(new_bank.decoder_input.shape[0]),
    )


def compute_ortcl_official_finedit_projection_edit(
    reference_weight: torch.Tensor,
    old_bank: ORTCLEditBank,
    new_bank: ORTCLEditBank,
    rank: Optional[int] = None,
    ridge: float = 1.0e-6,
) -> ORTCLEditResult:
    """Compute a decoder projection edit aligned with official ORTCL ``finedit``.

    This function adapts the public ORTCL implementation in
    ``kaiwxai/ORTCL::exp/exp_forecast.py::finedit`` to this project's decoder
    projection layer.  The original code edits a Transformer attention
    out-projection with:

    ``W_star = R @ (W @ S.T)``

    using old-window and new-window pre-/post-projection features.  Here the same
    SVD sequence is applied to ``get_decoder_edit_layer()`` features:

    1. SVD of the reference projection weight ``W``.
    2. Project concatenated old/new inputs onto the row-space of ``W``.
    3. Obtain the input rotation ``S`` from ``torch.linalg.svd(K_proj.T)``.
    4. Obtain the output rotation ``R`` from ``torch.linalg.svd(M)``.
    5. Compose the edited weight exactly as ``R @ (W @ S.T)``.

    The adaptation is faithful to ORTCL's editing formula, but it is not the
    full Timer/Transformer benchmark protocol from the ORTCL paper.
    """

    if reference_weight.ndim != 2:
        raise ValueError("ORTCL reference weight must be a 2D matrix.")

    device = reference_weight.device
    dtype = reference_weight.dtype
    weight = reference_weight.detach().to(device=device, dtype=dtype)

    k_old = old_bank.decoder_input.detach().to(device=device, dtype=dtype).T
    v_old = old_bank.decoder_projected.detach().to(device=device, dtype=dtype).T
    k_new = new_bank.decoder_input.detach().to(device=device, dtype=dtype).T
    v_new = new_bank.decoder_projected.detach().to(device=device, dtype=dtype).T

    _, singular_values, v0_t = torch.linalg.svd(weight, full_matrices=False)
    if rank is not None:
        kept = max(1, min(int(rank), singular_values.shape[0]))
        v0_t = v0_t[:kept, :]
    v0 = v0_t.T

    k_combined = torch.cat([k_old, k_new], dim=1)
    k_proj = v0 @ (v0_t @ k_combined)

    # Official ORTCL finedit uses SVD(K_proj.T, full_matrices=False) and S=X_T.T.
    _, _, x_t = torch.linalg.svd(k_proj.T, full_matrices=False)
    s_matrix = x_t.T
    if s_matrix.shape[0] != weight.shape[1] or s_matrix.shape[1] != weight.shape[1]:
        raise ValueError(
            "Official ORTCL finedit requires enough edit-bank samples to form a "
            f"square input rotation. Got S={tuple(s_matrix.shape)} for W={tuple(weight.shape)}. "
            "Increase old/new reference bank size or use algorithm='projected_svd'."
        )

    a_term = weight @ (s_matrix.T @ k_old)
    b_term = weight @ (s_matrix.T @ k_new)

    ridge_eye = ridge * torch.eye(weight.shape[0], device=device, dtype=dtype)
    m_matrix = v_old @ a_term.T + v_new @ b_term.T + ridge_eye
    u_m, _, v_m_t = torch.linalg.svd(m_matrix, full_matrices=True)
    r_matrix = u_m @ v_m_t

    edited_weight = r_matrix @ (weight @ s_matrix.T)
    return ORTCLEditResult(
        edited_weight=edited_weight.detach(),
        input_rotation_error=_orthogonality_error(s_matrix),
        output_rotation_error=_orthogonality_error(r_matrix),
        bank_old_samples=int(old_bank.decoder_input.shape[0]),
        bank_new_samples=int(new_bank.decoder_input.shape[0]),
    )


def apply_ortcl_projection_edit(layer: nn.Linear, edited_weight: torch.Tensor) -> None:
    """Copy one edited weight into the target projection layer."""

    if layer.weight.shape != edited_weight.shape:
        raise ValueError(
            "Edited ORTCL weight shape mismatch: "
            f"expected {tuple(layer.weight.shape)}, got {tuple(edited_weight.shape)}."
        )
    layer.weight.data.copy_(edited_weight.to(device=layer.weight.device, dtype=layer.weight.dtype))
