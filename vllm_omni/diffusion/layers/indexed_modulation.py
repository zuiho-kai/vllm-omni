# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fused indexed modulation with FP32 accumulation."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from vllm.triton_utils import HAS_TRITON, tl, triton

# Ascend CANN limits the launch coreDim to uint16; persistent kernels cap to 48 AIV cores.
_MAX_1D_GRID_SIZE = 65535
_NPU_PERSISTENT_AIV_PROGRAMS = 48
_SWIGLU_QUANT_MAX_1HALF = 8192
_SWIGLU_QUANT_MAX_2HALF = 16384
_NPU_MOD_QUANT_TRITON_DISABLED = False
_NPU_FINAL_NORM_TRITON_DISABLED = False


def _iter_row_chunks(rows: int):
    for row_offset in range(0, rows, _MAX_1D_GRID_SIZE):
        yield row_offset, min(rows - row_offset, _MAX_1D_GRID_SIZE)


def _launch_row_chunks(kernel, rows: int, device_type: str, *args, **kwargs) -> None:
    if device_type != "npu":
        kernel[(rows,)](*args, 0, **kwargs)
        return
    for row_offset, chunk_rows in _iter_row_chunks(rows):
        kernel[(chunk_rows,)](*args, row_offset, **kwargs)


@triton.jit
def _indexed_scale_shift_kernel(
    output_ptr,
    x_ptr,
    shift_ptr,
    scale_ptr,
    indices_ptr,
    hidden_size,
    stride_x_row,
    stride_shift_row,
    stride_scale_row,
    stride_indices,
    row_offset,
    block_n: tl.constexpr,
):
    row = tl.program_id(0) + row_offset
    columns = tl.arange(0, block_n)
    mask = columns < hidden_size
    index = tl.load(indices_ptr + row * stride_indices)

    x = tl.load(x_ptr + row * stride_x_row + columns, mask=mask, other=0.0).to(tl.float32)
    shift = tl.load(shift_ptr + index * stride_shift_row + columns, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr + index * stride_scale_row + columns, mask=mask, other=0.0).to(tl.float32)

    tl.store(
        output_ptr + row * stride_x_row + columns,
        x * (1.0 + scale) + shift,
        mask=mask,
    )


@triton.jit
def _indexed_gate_kernel(
    output_ptr,
    x_ptr,
    gate_ptr,
    other_ptr,
    indices_ptr,
    hidden_size,
    stride_output_row,
    stride_x_row,
    stride_gate_row,
    stride_other_row,
    stride_indices,
    row_offset,
    block_n: tl.constexpr,
):
    row = tl.program_id(0) + row_offset
    columns = tl.arange(0, block_n)
    mask = columns < hidden_size
    index = tl.load(indices_ptr + row * stride_indices)

    x = tl.load(x_ptr + row * stride_x_row + columns, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + index * stride_gate_row + columns, mask=mask, other=0.0).to(tl.float32)
    other = tl.load(other_ptr + row * stride_other_row + columns, mask=mask, other=0.0).to(tl.float32)

    tl.store(
        output_ptr + row * stride_output_row + columns,
        x + gate * other,
        mask=mask,
    )


@triton.jit
def _rms_norm_indexed_scale_shift_kernel(
    output_ptr,
    x_ptr,
    weight_ptr,
    shift_ptr,
    scale_ptr,
    indices_ptr,
    hidden_size: tl.constexpr,
    eps: tl.constexpr,
    stride_x_row,
    stride_shift_row,
    stride_scale_row,
    stride_indices,
    row_offset,
    block_n: tl.constexpr,
):
    row = tl.program_id(0) + row_offset
    columns = tl.arange(0, block_n)
    mask = columns < hidden_size
    index = tl.load(indices_ptr + row * stride_indices)

    x = tl.load(x_ptr + row * stride_x_row + columns, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + columns, mask=mask, other=0.0).to(tl.float32)
    variance = tl.sum(x * x, axis=0) / hidden_size
    # Keep RMSNorm and AdaLN intermediates in FP32 on every architecture.
    # Rounding the normalized value to BF16 before the affine transform
    # changes the fused computation, including values at rounding boundaries.
    normalized = x * tl.rsqrt(variance + eps) * weight
    shift = tl.load(shift_ptr + index * stride_shift_row + columns, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr + index * stride_scale_row + columns, mask=mask, other=0.0).to(tl.float32)
    output = normalized * (1.0 + scale) + shift
    tl.store(
        output_ptr + row * hidden_size + columns,
        output,
        mask=mask,
    )


@triton.jit
def _indexed_gate_rms_norm_scale_shift_kernel(
    residual_out_ptr,
    modulated_out_ptr,
    residual_ptr,
    gate_ptr,
    branch_ptr,
    weight_ptr,
    shift_ptr,
    scale_ptr,
    indices_ptr,
    hidden_size: tl.constexpr,
    eps: tl.constexpr,
    stride_residual_row,
    stride_gate_row,
    stride_branch_row,
    stride_shift_row,
    stride_scale_row,
    stride_indices,
    row_offset,
    block_n: tl.constexpr,
):
    row = tl.program_id(0) + row_offset
    columns = tl.arange(0, block_n)
    mask = columns < hidden_size
    index = tl.load(indices_ptr + row * stride_indices)

    residual = tl.load(residual_ptr + row * stride_residual_row + columns, mask=mask, other=0.0).to(tl.float32)
    gate = tl.load(gate_ptr + index * stride_gate_row + columns, mask=mask, other=0.0).to(tl.float32)
    branch = tl.load(branch_ptr + row * stride_branch_row + columns, mask=mask, other=0.0).to(tl.float32)
    # Match the BF16 residual value consumed by the unfused RMSNorm path.
    updated = (residual + gate * branch).to(tl.bfloat16).to(tl.float32)
    tl.store(residual_out_ptr + row * hidden_size + columns, updated, mask=mask)

    weight = tl.load(weight_ptr + columns, mask=mask, other=0.0).to(tl.float32)
    variance = tl.sum(updated * updated, axis=0) / hidden_size
    normalized = updated * tl.rsqrt(variance + eps) * weight
    shift = tl.load(shift_ptr + index * stride_shift_row + columns, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr + index * stride_scale_row + columns, mask=mask, other=0.0).to(tl.float32)
    output = normalized * (1.0 + scale) + shift
    tl.store(
        modulated_out_ptr + row * hidden_size + columns,
        output,
        mask=mask,
    )


@triton.jit
def _rms_norm_indexed_scale_shift_quant_kernel(
    q_out_ptr,
    scale_out_ptr,
    x_ptr,
    weight_ptr,
    shift_ptr,
    scale_ptr,
    indices_ptr,
    smooth_ptr,
    hidden_size: tl.constexpr,
    eps: tl.constexpr,
    stride_x_row,
    stride_shift_row,
    stride_scale_row,
    stride_indices,
    row_offset,
    has_smooth: tl.constexpr,
    block_n: tl.constexpr,
):
    """Fuse RMSNorm + indexed AdaLN + optional SmoothQuant inv_s + symmetric per-row INT8 quant."""
    row = (tl.program_id(0) + row_offset).to(tl.int64)
    columns = tl.arange(0, block_n)
    mask = columns < hidden_size
    index = tl.load(indices_ptr + row * stride_indices).to(tl.int64)

    x = tl.load(x_ptr + row * stride_x_row.to(tl.int64) + columns, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + columns, mask=mask, other=0.0).to(tl.float32)
    variance = tl.sum(x * x, axis=0) / hidden_size
    normalized = x * tl.rsqrt(variance + eps) * weight
    shift = tl.load(shift_ptr + index * stride_shift_row.to(tl.int64) + columns, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr + index * stride_scale_row.to(tl.int64) + columns, mask=mask, other=0.0).to(tl.float32)
    # Match BF16 activation value fed into standalone npu_dynamic_quant.
    y = (normalized * (1.0 + scale) + shift).to(tl.bfloat16).to(tl.float32)
    if has_smooth:
        inv_s = tl.load(smooth_ptr + columns, mask=mask, other=1.0).to(tl.float32)
        y = y * inv_s
    y_masked = tl.where(mask, y, 0.0)
    amax = tl.max(tl.abs(y_masked), axis=0)
    row_scale = tl.maximum(amax, 1e-12) / 127.0
    inv_row_scale = 1.0 / row_scale
    scaled = y_masked * inv_row_scale
    rounded = tl.where(scaled >= 0.0, tl.floor(scaled + 0.5), tl.ceil(scaled - 0.5))
    q_i8 = tl.minimum(tl.maximum(rounded, -128.0), 127.0).to(tl.int8)
    tl.store(q_out_ptr + row * hidden_size + columns, q_i8, mask=mask)
    tl.store(scale_out_ptr + row, row_scale)


@triton.jit
def _indexed_gate_rms_norm_scale_shift_quant_kernel(
    residual_out_ptr,
    q_out_ptr,
    scale_out_ptr,
    residual_ptr,
    gate_ptr,
    branch_ptr,
    weight_ptr,
    shift_ptr,
    scale_ptr,
    indices_ptr,
    smooth_ptr,
    hidden_size: tl.constexpr,
    eps: tl.constexpr,
    stride_residual_row,
    stride_gate_row,
    stride_branch_row,
    stride_shift_row,
    stride_scale_row,
    stride_indices,
    row_offset,
    has_smooth: tl.constexpr,
    block_n: tl.constexpr,
):
    """Fuse gated residual + RMSNorm + indexed AdaLN + SmoothQuant inv_s + symmetric INT8 quant."""
    row = (tl.program_id(0) + row_offset).to(tl.int64)
    columns = tl.arange(0, block_n)
    mask = columns < hidden_size
    index = tl.load(indices_ptr + row * stride_indices).to(tl.int64)

    residual = tl.load(residual_ptr + row * stride_residual_row.to(tl.int64) + columns, mask=mask, other=0.0).to(
        tl.float32
    )
    gate = tl.load(gate_ptr + index * stride_gate_row.to(tl.int64) + columns, mask=mask, other=0.0).to(tl.float32)
    branch = tl.load(branch_ptr + row * stride_branch_row.to(tl.int64) + columns, mask=mask, other=0.0).to(tl.float32)
    updated = (residual + gate * branch).to(tl.bfloat16).to(tl.float32)
    tl.store(residual_out_ptr + row * hidden_size + columns, updated, mask=mask)

    weight = tl.load(weight_ptr + columns, mask=mask, other=0.0).to(tl.float32)
    variance = tl.sum(updated * updated, axis=0) / hidden_size
    normalized = updated * tl.rsqrt(variance + eps) * weight
    shift = tl.load(shift_ptr + index * stride_shift_row.to(tl.int64) + columns, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr + index * stride_scale_row.to(tl.int64) + columns, mask=mask, other=0.0).to(tl.float32)
    y = (normalized * (1.0 + scale) + shift).to(tl.bfloat16).to(tl.float32)
    if has_smooth:
        inv_s = tl.load(smooth_ptr + columns, mask=mask, other=1.0).to(tl.float32)
        y = y * inv_s
    y_masked = tl.where(mask, y, 0.0)
    amax = tl.max(tl.abs(y_masked), axis=0)
    row_scale = tl.maximum(amax, 1e-12) / 127.0
    inv_row_scale = 1.0 / row_scale
    scaled = y_masked * inv_row_scale
    rounded = tl.where(scaled >= 0.0, tl.floor(scaled + 0.5), tl.ceil(scaled - 0.5))
    q_i8 = tl.minimum(tl.maximum(rounded, -128.0), 127.0).to(tl.int8)
    tl.store(q_out_ptr + row * hidden_size + columns, q_i8, mask=mask)
    tl.store(scale_out_ptr + row, row_scale)


@triton.jit
def _swiglu_dynamic_quant_1half_kernel(
    q_out_ptr,
    scale_out_ptr,
    gate_up_ptr,
    smooth_ptr,
    ffn_dim: tl.constexpr,
    stride_gu_row,
    row_offset,
    has_smooth: tl.constexpr,
    block_n: tl.constexpr,
):
    """Single-pass SwiGLU (silu(gate)*up) + optional SmoothQuant inv_s + INT8 quant (ffn_dim <= 8192)."""
    row = (tl.program_id(0) + row_offset).to(tl.int64)
    cols = tl.arange(0, block_n)
    mask = cols < ffn_dim
    row_base = row * stride_gu_row.to(tl.int64)

    gate = tl.load(gate_up_ptr + row_base + cols, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(gate_up_ptr + row_base + ffn_dim + cols, mask=mask, other=0.0).to(tl.float32)
    y = (gate * tl.sigmoid(gate) * up).to(tl.bfloat16).to(tl.float32)
    if has_smooth:
        inv_s = tl.load(smooth_ptr + cols, mask=mask, other=1.0).to(tl.float32)
        y = y * inv_s
    y_masked = tl.where(mask, y, 0.0)
    amax = tl.max(tl.abs(y_masked), axis=0)
    row_scale = tl.maximum(amax, 1e-12) / 127.0
    inv_row_scale = 1.0 / row_scale
    scaled = y_masked * inv_row_scale
    rounded = tl.where(scaled >= 0.0, tl.floor(scaled + 0.5), tl.ceil(scaled - 0.5))
    q_i8 = tl.minimum(tl.maximum(rounded, -128.0), 127.0).to(tl.int8)
    tl.store(q_out_ptr + row * ffn_dim + cols, q_i8, mask=mask)
    tl.store(scale_out_ptr + row, row_scale)


@triton.jit
def _swiglu_dynamic_quant_2half_kernel(
    q_out_ptr,
    scale_out_ptr,
    gate_up_ptr,
    smooth_ptr,
    ffn_dim: tl.constexpr,
    half_dim: tl.constexpr,
    stride_gu_row,
    row_offset,
    has_smooth: tl.constexpr,
    block_half: tl.constexpr,
):
    """UB-safe single-pass 2-half SwiGLU + SmoothQuant inv_s + INT8 quant for MiniMax-H3 (ffn_dim=14336).

    Splits ffn_dim=14336 into two halves of 7168 (block_half=8192 -> 32 KiB FP32 / 16 KiB BF16).
    Reads [T, 28672] BF16 from HBM ONCE and writes ONLY [T, 14336] INT8 + [T] FP32 scale,
    keeping peak UB <= ~128 KiB (well under Ascend 910C's 192 KiB AIV UB limit).
    """
    row = (tl.program_id(0) + row_offset).to(tl.int64)
    cols = tl.arange(0, block_half)
    m0 = cols < half_dim
    rem_dim: tl.constexpr = ffn_dim - half_dim
    m1 = cols < rem_dim
    row_base = row * stride_gu_row.to(tl.int64)

    # Half 0: [0 : half_dim]
    g0 = tl.load(gate_up_ptr + row_base + cols, mask=m0, other=0.0).to(tl.float32)
    u0 = tl.load(gate_up_ptr + row_base + ffn_dim + cols, mask=m0, other=0.0).to(tl.float32)
    y0 = (g0 * tl.sigmoid(g0) * u0).to(tl.bfloat16).to(tl.float32)
    if has_smooth:
        inv0 = tl.load(smooth_ptr + cols, mask=m0, other=1.0).to(tl.float32)
        y0 = y0 * inv0
    y0 = tl.where(m0, y0, 0.0)
    amax0 = tl.max(tl.abs(y0), axis=0)

    # Half 1: [half_dim : ffn_dim]
    g1 = tl.load(gate_up_ptr + row_base + half_dim + cols, mask=m1, other=0.0).to(tl.float32)
    u1 = tl.load(gate_up_ptr + row_base + ffn_dim + half_dim + cols, mask=m1, other=0.0).to(tl.float32)
    y1 = (g1 * tl.sigmoid(g1) * u1).to(tl.bfloat16).to(tl.float32)
    if has_smooth:
        inv1 = tl.load(smooth_ptr + half_dim + cols, mask=m1, other=1.0).to(tl.float32)
        y1 = y1 * inv1
    y1 = tl.where(m1, y1, 0.0)
    amax1 = tl.max(tl.abs(y1), axis=0)

    row_scale = tl.maximum(tl.maximum(amax0, amax1), 1e-12) / 127.0
    inv_row_scale = 1.0 / row_scale

    s0 = y0 * inv_row_scale
    r0 = tl.where(s0 >= 0.0, tl.floor(s0 + 0.5), tl.ceil(s0 - 0.5))
    q0 = tl.minimum(tl.maximum(r0, -128.0), 127.0).to(tl.int8)

    s1 = y1 * inv_row_scale
    r1 = tl.where(s1 >= 0.0, tl.floor(s1 + 0.5), tl.ceil(s1 - 0.5))
    q1 = tl.minimum(tl.maximum(r1, -128.0), 127.0).to(tl.int8)

    out_base = row * ffn_dim
    tl.store(q_out_ptr + out_base + cols, q0, mask=m0)
    tl.store(q_out_ptr + out_base + half_dim + cols, q1, mask=m1)
    tl.store(scale_out_ptr + row, row_scale)


@triton.jit
def _npu_rms_norm_indexed_scale_shift_quant_persistent_kernel(
    q_out_ptr,
    scale_out_ptr,
    x_ptr,
    weight_ptr,
    shift_ptr,
    scale_ptr,
    indices_ptr,
    smooth_ptr,
    n_rows,
    hidden_size: tl.constexpr,
    eps: tl.constexpr,
    stride_x_row,
    stride_shift_row,
    stride_scale_row,
    stride_indices,
    has_smooth: tl.constexpr,
    block_n: tl.constexpr,
):
    """Ascend 910C persistent (<=48 AIV cores) RMSNorm + AdaLN + SmoothQuant + INT8 quant."""
    pid = tl.program_id(0).to(tl.int64)
    n_progs = tl.num_programs(0).to(tl.int64)
    total_rows = n_rows.to(tl.int64)
    sx = stride_x_row.to(tl.int64)
    ssh = stride_shift_row.to(tl.int64)
    ssc = stride_scale_row.to(tl.int64)
    sid = stride_indices.to(tl.int64)

    columns = tl.arange(0, block_n)
    mask = columns < hidden_size
    weight = tl.load(weight_ptr + columns, mask=mask, other=0.0).to(tl.float32)
    if has_smooth:
        inv_s = tl.load(smooth_ptr + columns, mask=mask, other=1.0).to(tl.float32)

    for row in range(pid, total_rows, n_progs):
        index = tl.load(indices_ptr + row * sid).to(tl.int64)
        x = tl.load(x_ptr + row * sx + columns, mask=mask, other=0.0).to(tl.float32)
        variance = tl.sum(x * x, axis=0) / hidden_size
        normalized = x * tl.rsqrt(variance + eps) * weight
        shift = tl.load(shift_ptr + index * ssh + columns, mask=mask, other=0.0).to(tl.float32)
        scale = tl.load(scale_ptr + index * ssc + columns, mask=mask, other=0.0).to(tl.float32)
        y = (normalized * (1.0 + scale) + shift).to(tl.bfloat16).to(tl.float32)
        if has_smooth:
            y = y * inv_s
        y_masked = tl.where(mask, y, 0.0)
        amax = tl.max(tl.abs(y_masked), axis=0)
        row_scale = tl.maximum(amax, 1e-12) / 127.0
        scaled = y_masked * (1.0 / row_scale)
        rounded = tl.where(scaled >= 0.0, tl.floor(scaled + 0.5), tl.ceil(scaled - 0.5))
        q_i8 = tl.minimum(tl.maximum(rounded, -128.0), 127.0).to(tl.int8)
        tl.store(q_out_ptr + row * hidden_size + columns, q_i8, mask=mask)
        tl.store(scale_out_ptr + row, row_scale)


@triton.jit
def _npu_indexed_gate_rms_norm_scale_shift_quant_persistent_kernel(
    residual_out_ptr,
    q_out_ptr,
    scale_out_ptr,
    residual_ptr,
    gate_ptr,
    branch_ptr,
    weight_ptr,
    shift_ptr,
    scale_ptr,
    indices_ptr,
    smooth_ptr,
    n_rows,
    hidden_size: tl.constexpr,
    eps: tl.constexpr,
    stride_residual_row,
    stride_gate_row,
    stride_branch_row,
    stride_shift_row,
    stride_scale_row,
    stride_indices,
    has_smooth: tl.constexpr,
    block_n: tl.constexpr,
):
    """Ascend 910C persistent (<=48 AIV cores) cross-block defer_gate + ModNorm + SmoothQuant + INT8 quant."""
    pid = tl.program_id(0).to(tl.int64)
    n_progs = tl.num_programs(0).to(tl.int64)
    total_rows = n_rows.to(tl.int64)
    sr = stride_residual_row.to(tl.int64)
    sg = stride_gate_row.to(tl.int64)
    sb = stride_branch_row.to(tl.int64)
    ssh = stride_shift_row.to(tl.int64)
    ssc = stride_scale_row.to(tl.int64)
    sid = stride_indices.to(tl.int64)

    columns = tl.arange(0, block_n)
    mask = columns < hidden_size
    weight = tl.load(weight_ptr + columns, mask=mask, other=0.0).to(tl.float32)
    if has_smooth:
        inv_s = tl.load(smooth_ptr + columns, mask=mask, other=1.0).to(tl.float32)

    for row in range(pid, total_rows, n_progs):
        index = tl.load(indices_ptr + row * sid).to(tl.int64)
        residual = tl.load(residual_ptr + row * sr + columns, mask=mask, other=0.0).to(tl.float32)
        gate = tl.load(gate_ptr + index * sg + columns, mask=mask, other=0.0).to(tl.float32)
        branch = tl.load(branch_ptr + row * sb + columns, mask=mask, other=0.0).to(tl.float32)
        updated = (residual + gate * branch).to(tl.bfloat16).to(tl.float32)
        tl.store(residual_out_ptr + row * hidden_size + columns, updated, mask=mask)

        variance = tl.sum(updated * updated, axis=0) / hidden_size
        normalized = updated * tl.rsqrt(variance + eps) * weight
        shift = tl.load(shift_ptr + index * ssh + columns, mask=mask, other=0.0).to(tl.float32)
        scale = tl.load(scale_ptr + index * ssc + columns, mask=mask, other=0.0).to(tl.float32)
        y = (normalized * (1.0 + scale) + shift).to(tl.bfloat16).to(tl.float32)
        if has_smooth:
            y = y * inv_s
        y_masked = tl.where(mask, y, 0.0)
        amax = tl.max(tl.abs(y_masked), axis=0)
        row_scale = tl.maximum(amax, 1e-12) / 127.0
        scaled = y_masked * (1.0 / row_scale)
        rounded = tl.where(scaled >= 0.0, tl.floor(scaled + 0.5), tl.ceil(scaled - 0.5))
        q_i8 = tl.minimum(tl.maximum(rounded, -128.0), 127.0).to(tl.int8)
        tl.store(q_out_ptr + row * hidden_size + columns, q_i8, mask=mask)
        tl.store(scale_out_ptr + row, row_scale)


@triton.jit
def _npu_swiglu_dynamic_quant_14336_persistent_kernel(
    q_out_ptr,
    scale_out_ptr,
    gate_up_ptr,
    smooth_ptr,
    n_rows,
    stride_gu_row,
    has_smooth: tl.constexpr,
):
    """Exact zero-mask 7x2048 persistent SwiGLU + SmoothQuant + INT8 quant for MiniMax-H3 (ffn_dim=14336).

    Peak UB is < 96 KiB (7 * 8 KiB cached tiles + 32 KiB transient tile workspace << 192 KiB AIV UB),
    reading [rows, 28672] BF16 once with 0 padding/masking and <=48 persistent AIV programs.
    """
    pid = tl.program_id(0).to(tl.int64)
    n_progs = tl.num_programs(0).to(tl.int64)
    total_rows = n_rows.to(tl.int64)
    s_gu = stride_gu_row.to(tl.int64)
    ffn_dim: tl.constexpr = 14336
    tile: tl.constexpr = 2048
    cols = tl.arange(0, tile)

    for row in range(pid, total_rows, n_progs):
        rb = row * s_gu

        g0 = tl.load(gate_up_ptr + rb + 0 * tile + cols).to(tl.float32)
        u0 = tl.load(gate_up_ptr + rb + ffn_dim + 0 * tile + cols).to(tl.float32)
        y0 = (g0 * tl.sigmoid(g0) * u0).to(tl.bfloat16).to(tl.float32)
        if has_smooth:
            y0 = y0 * tl.load(smooth_ptr + 0 * tile + cols).to(tl.float32)
        amax = tl.max(tl.abs(y0), axis=0)

        g1 = tl.load(gate_up_ptr + rb + 1 * tile + cols).to(tl.float32)
        u1 = tl.load(gate_up_ptr + rb + ffn_dim + 1 * tile + cols).to(tl.float32)
        y1 = (g1 * tl.sigmoid(g1) * u1).to(tl.bfloat16).to(tl.float32)
        if has_smooth:
            y1 = y1 * tl.load(smooth_ptr + 1 * tile + cols).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(y1), axis=0))

        g2 = tl.load(gate_up_ptr + rb + 2 * tile + cols).to(tl.float32)
        u2 = tl.load(gate_up_ptr + rb + ffn_dim + 2 * tile + cols).to(tl.float32)
        y2 = (g2 * tl.sigmoid(g2) * u2).to(tl.bfloat16).to(tl.float32)
        if has_smooth:
            y2 = y2 * tl.load(smooth_ptr + 2 * tile + cols).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(y2), axis=0))

        g3 = tl.load(gate_up_ptr + rb + 3 * tile + cols).to(tl.float32)
        u3 = tl.load(gate_up_ptr + rb + ffn_dim + 3 * tile + cols).to(tl.float32)
        y3 = (g3 * tl.sigmoid(g3) * u3).to(tl.bfloat16).to(tl.float32)
        if has_smooth:
            y3 = y3 * tl.load(smooth_ptr + 3 * tile + cols).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(y3), axis=0))

        g4 = tl.load(gate_up_ptr + rb + 4 * tile + cols).to(tl.float32)
        u4 = tl.load(gate_up_ptr + rb + ffn_dim + 4 * tile + cols).to(tl.float32)
        y4 = (g4 * tl.sigmoid(g4) * u4).to(tl.bfloat16).to(tl.float32)
        if has_smooth:
            y4 = y4 * tl.load(smooth_ptr + 4 * tile + cols).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(y4), axis=0))

        g5 = tl.load(gate_up_ptr + rb + 5 * tile + cols).to(tl.float32)
        u5 = tl.load(gate_up_ptr + rb + ffn_dim + 5 * tile + cols).to(tl.float32)
        y5 = (g5 * tl.sigmoid(g5) * u5).to(tl.bfloat16).to(tl.float32)
        if has_smooth:
            y5 = y5 * tl.load(smooth_ptr + 5 * tile + cols).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(y5), axis=0))

        g6 = tl.load(gate_up_ptr + rb + 6 * tile + cols).to(tl.float32)
        u6 = tl.load(gate_up_ptr + rb + ffn_dim + 6 * tile + cols).to(tl.float32)
        y6 = (g6 * tl.sigmoid(g6) * u6).to(tl.bfloat16).to(tl.float32)
        if has_smooth:
            y6 = y6 * tl.load(smooth_ptr + 6 * tile + cols).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(y6), axis=0))

        row_scale = tl.maximum(amax, 1e-12) / 127.0
        inv_sc = 1.0 / row_scale
        ob = row * ffn_dim

        s0 = y0 * inv_sc
        r0 = tl.where(s0 >= 0.0, tl.floor(s0 + 0.5), tl.ceil(s0 - 0.5))
        tl.store(q_out_ptr + ob + 0 * tile + cols, tl.minimum(tl.maximum(r0, -128.0), 127.0).to(tl.int8))

        s1 = y1 * inv_sc
        r1 = tl.where(s1 >= 0.0, tl.floor(s1 + 0.5), tl.ceil(s1 - 0.5))
        tl.store(q_out_ptr + ob + 1 * tile + cols, tl.minimum(tl.maximum(r1, -128.0), 127.0).to(tl.int8))

        s2 = y2 * inv_sc
        r2 = tl.where(s2 >= 0.0, tl.floor(s2 + 0.5), tl.ceil(s2 - 0.5))
        tl.store(q_out_ptr + ob + 2 * tile + cols, tl.minimum(tl.maximum(r2, -128.0), 127.0).to(tl.int8))

        s3 = y3 * inv_sc
        r3 = tl.where(s3 >= 0.0, tl.floor(s3 + 0.5), tl.ceil(s3 - 0.5))
        tl.store(q_out_ptr + ob + 3 * tile + cols, tl.minimum(tl.maximum(r3, -128.0), 127.0).to(tl.int8))

        s4 = y4 * inv_sc
        r4 = tl.where(s4 >= 0.0, tl.floor(s4 + 0.5), tl.ceil(s4 - 0.5))
        tl.store(q_out_ptr + ob + 4 * tile + cols, tl.minimum(tl.maximum(r4, -128.0), 127.0).to(tl.int8))

        s5 = y5 * inv_sc
        r5 = tl.where(s5 >= 0.0, tl.floor(s5 + 0.5), tl.ceil(s5 - 0.5))
        tl.store(q_out_ptr + ob + 5 * tile + cols, tl.minimum(tl.maximum(r5, -128.0), 127.0).to(tl.int8))

        s6 = y6 * inv_sc
        r6 = tl.where(s6 >= 0.0, tl.floor(s6 + 0.5), tl.ceil(s6 - 0.5))
        tl.store(q_out_ptr + ob + 6 * tile + cols, tl.minimum(tl.maximum(r6, -128.0), 127.0).to(tl.int8))

        tl.store(scale_out_ptr + row, row_scale)


@triton.jit
def _final_norm_indexed_scale_shift_fp32_kernel(
    out_f32_ptr,
    x_ptr,
    gate_ptr,
    branch_ptr,
    gate_indices_ptr,
    weight_ptr,
    shift_ptr,
    scale_ptr,
    mod_indices_ptr,
    n_rows,
    hidden_size: tl.constexpr,
    eps: tl.constexpr,
    stride_x_row,
    stride_gate_row,
    stride_branch_row,
    stride_gate_indices,
    stride_shift_row,
    stride_scale_row,
    stride_mod_indices,
    has_deferred_gate: tl.constexpr,
    block_n: tl.constexpr,
):
    """Fuse optional Block-49 deferred gate + FinalLayer RMSNorm + indexed_scale_shift_ + FP32 cast.

    Preserves exact BF16 rounding boundaries of ``indexed_gate -> RMSNorm -> indexed_scale_shift_ -> .to(fp32)``.
    """
    pid = tl.program_id(0).to(tl.int64)
    n_progs = tl.num_programs(0).to(tl.int64)
    total_rows = n_rows.to(tl.int64)
    sx = stride_x_row.to(tl.int64)
    sg = stride_gate_row.to(tl.int64)
    sb = stride_branch_row.to(tl.int64)
    sgi = stride_gate_indices.to(tl.int64)
    ssh = stride_shift_row.to(tl.int64)
    ssc = stride_scale_row.to(tl.int64)
    smi = stride_mod_indices.to(tl.int64)

    columns = tl.arange(0, block_n)
    mask = columns < hidden_size
    weight = tl.load(weight_ptr + columns, mask=mask, other=0.0).to(tl.float32)

    for row in range(pid, total_rows, n_progs):
        x_val = tl.load(x_ptr + row * sx + columns, mask=mask, other=0.0).to(tl.float32)
        if has_deferred_gate:
            g_idx = tl.load(gate_indices_ptr + row * sgi).to(tl.int64)
            gate = tl.load(gate_ptr + g_idx * sg + columns, mask=mask, other=0.0).to(tl.float32)
            branch = tl.load(branch_ptr + row * sb + columns, mask=mask, other=0.0).to(tl.float32)
            x_val = (x_val + gate * branch).to(tl.bfloat16).to(tl.float32)

        variance = tl.sum(x_val * x_val, axis=0) / hidden_size
        normed_bf16 = (x_val * tl.rsqrt(variance + eps) * weight).to(tl.bfloat16).to(tl.float32)

        m_idx = tl.load(mod_indices_ptr + row * smi).to(tl.int64)
        shift = tl.load(shift_ptr + m_idx * ssh + columns, mask=mask, other=0.0).to(tl.float32)
        scale = tl.load(scale_ptr + m_idx * ssc + columns, mask=mask, other=0.0).to(tl.float32)
        out_f32 = (normed_bf16 * (1.0 + scale) + shift).to(tl.bfloat16).to(tl.float32)
        tl.store(out_f32_ptr + row * hidden_size + columns, out_f32, mask=mask)


def indexed_scale_shift_(
    x: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    """Apply indexed scale/shift in-place to a disposable contiguous input."""
    if x.is_cpu:
        x.copy_((x * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)).to(x.dtype))
        return x
    rows, hidden_size = x.shape
    if rows == 0:
        return x
    _launch_row_chunks(
        _indexed_scale_shift_kernel,
        rows,
        x.device.type,
        x,
        x,
        shift,
        scale,
        indices,
        hidden_size,
        x.stride(0),
        shift.stride(0),
        scale.stride(0),
        indices.stride(0),
        block_n=triton.next_power_of_2(hidden_size),
        num_warps=8,
    )
    return x


def indexed_gate(
    x: torch.Tensor,
    gate: torch.Tensor,
    other: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    """Return ``x + gate[indices] * other`` without indexed temporaries."""
    if x.is_cpu:
        return (x + gate.index_select(0, indices) * other).to(x.dtype)
    output = torch.empty_like(x)
    rows, hidden_size = x.shape
    if rows == 0:
        return output
    _launch_row_chunks(
        _indexed_gate_kernel,
        rows,
        x.device.type,
        output,
        x,
        gate,
        other,
        indices,
        hidden_size,
        output.stride(0),
        x.stride(0),
        gate.stride(0),
        other.stride(0),
        indices.stride(0),
        block_n=triton.next_power_of_2(hidden_size),
        num_warps=8,
    )
    return output


def rms_norm_indexed_scale_shift(
    x: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Fuse RMSNorm with an indexed affine transform."""
    if x.is_cpu:
        input_dtype = x.dtype
        normalized = x.float()
        variance = normalized.pow(2).mean(-1, keepdim=True)
        normalized = normalized * torch.rsqrt(variance + eps)
        normalized = (weight.float() * normalized).to(input_dtype)
        return (normalized * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)).to(input_dtype)
    output = torch.empty_like(x)
    rows, hidden_size = x.shape
    if rows:
        _launch_row_chunks(
            _rms_norm_indexed_scale_shift_kernel,
            rows,
            x.device.type,
            output,
            x,
            weight,
            shift,
            scale,
            indices,
            hidden_size,
            eps,
            x.stride(0),
            shift.stride(0),
            scale.stride(0),
            indices.stride(0),
            block_n=triton.next_power_of_2(hidden_size),
            num_warps=8,
        )
    return output


def indexed_gate_rms_norm_scale_shift(
    residual: torch.Tensor,
    gate: torch.Tensor,
    branch: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse gated residual, the following RMSNorm, and AdaLN affine."""
    if residual.is_cpu:
        input_dtype = residual.dtype
        residual_out = (residual + gate.index_select(0, indices) * branch).to(input_dtype)
        normalized = residual_out.float()
        variance = normalized.pow(2).mean(-1, keepdim=True)
        normalized = normalized * torch.rsqrt(variance + eps)
        normalized = (weight.float() * normalized).to(input_dtype)
        modulated_out = (normalized * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)).to(
            input_dtype
        )
        return residual_out, modulated_out
    residual_out = torch.empty_like(residual)
    modulated_out = torch.empty_like(residual)
    rows, hidden_size = residual.shape
    if rows:
        _launch_row_chunks(
            _indexed_gate_rms_norm_scale_shift_kernel,
            rows,
            residual.device.type,
            residual_out,
            modulated_out,
            residual,
            gate,
            branch,
            weight,
            shift,
            scale,
            indices,
            hidden_size,
            eps,
            residual.stride(0),
            gate.stride(0),
            branch.stride(0),
            shift.stride(0),
            scale.stride(0),
            indices.stride(0),
            block_n=triton.next_power_of_2(hidden_size),
            num_warps=8,
        )
    return residual_out, modulated_out


def _cpu_symmetric_dynamic_quant(
    y: torch.Tensor,
    smooth_inv_s: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact symmetric per-row dynamic INT8 quantization matching the fused Triton kernels."""
    yf = y.to(torch.bfloat16).float() if y.dtype == torch.bfloat16 else y.float()
    if smooth_inv_s is not None:
        yf = yf * smooth_inv_s.float()
    amax = yf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    row_scale = (amax / 127.0).squeeze(-1).contiguous()
    scaled = yf / row_scale.unsqueeze(-1)
    rounded = torch.where(scaled >= 0.0, torch.floor(scaled + 0.5), torch.ceil(scaled - 0.5))
    q_i8 = rounded.clamp(-128.0, 127.0).to(torch.int8).contiguous()
    return q_i8, row_scale


def rms_norm_indexed_scale_shift_quant(
    x: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
    smooth_inv_s: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse RMSNorm + indexed AdaLN + optional SmoothQuant inv_s + per-row dynamic INT8 quant."""
    global _NPU_MOD_QUANT_TRITON_DISABLED
    if x.is_cpu or not HAS_TRITON:
        h = rms_norm_indexed_scale_shift(x, weight, shift, scale, indices, eps)
        return _cpu_symmetric_dynamic_quant(h, smooth_inv_s)
    if x.device.type == "npu" and _NPU_MOD_QUANT_TRITON_DISABLED:
        import torch_npu

        h = rms_norm_indexed_scale_shift(x, weight, shift, scale, indices, eps)
        return (
            torch_npu.npu_dynamic_quant(h, smooth_scales=smooth_inv_s)
            if smooth_inv_s is not None
            else torch_npu.npu_dynamic_quant(h)
        )
    rows, hidden_size = x.shape
    q_out = torch.empty((rows, hidden_size), dtype=torch.int8, device=x.device)
    scale_out = torch.empty((rows,), dtype=torch.float32, device=x.device)
    if rows:
        smooth_arg = smooth_inv_s.contiguous() if smooth_inv_s is not None else weight
        if x.device.type == "npu":
            try:
                grid = (min(rows, _NPU_PERSISTENT_AIV_PROGRAMS),)
                _npu_rms_norm_indexed_scale_shift_quant_persistent_kernel[grid](
                    q_out,
                    scale_out,
                    x,
                    weight,
                    shift,
                    scale,
                    indices,
                    smooth_arg,
                    rows,
                    hidden_size=hidden_size,
                    eps=eps,
                    stride_x_row=x.stride(0),
                    stride_shift_row=shift.stride(0),
                    stride_scale_row=scale.stride(0),
                    stride_indices=indices.stride(0),
                    has_smooth=smooth_inv_s is not None,
                    block_n=triton.next_power_of_2(hidden_size),
                )
                return q_out, scale_out
            except Exception:
                _NPU_MOD_QUANT_TRITON_DISABLED = True
                import torch_npu

                h = rms_norm_indexed_scale_shift(x, weight, shift, scale, indices, eps)
                return (
                    torch_npu.npu_dynamic_quant(h, smooth_scales=smooth_inv_s)
                    if smooth_inv_s is not None
                    else torch_npu.npu_dynamic_quant(h)
                )
        _launch_row_chunks(
            _rms_norm_indexed_scale_shift_quant_kernel,
            rows,
            x.device.type,
            q_out,
            scale_out,
            x,
            weight,
            shift,
            scale,
            indices,
            smooth_arg,
            hidden_size,
            eps,
            x.stride(0),
            shift.stride(0),
            scale.stride(0),
            indices.stride(0),
            has_smooth=smooth_inv_s is not None,
            block_n=triton.next_power_of_2(hidden_size),
            num_warps=8,
        )
    return q_out, scale_out


def indexed_gate_rms_norm_scale_shift_quant(
    residual: torch.Tensor,
    gate: torch.Tensor,
    branch: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    indices: torch.Tensor,
    eps: float,
    smooth_inv_s: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse gated residual + RMSNorm + indexed AdaLN + optional SmoothQuant inv_s + INT8 quant."""
    global _NPU_MOD_QUANT_TRITON_DISABLED
    if residual.is_cpu or not HAS_TRITON:
        residual_out, h = indexed_gate_rms_norm_scale_shift(
            residual, gate, branch, weight, shift, scale, indices, eps
        )
        q_out, scale_out = _cpu_symmetric_dynamic_quant(h, smooth_inv_s)
        return residual_out, q_out, scale_out
    if residual.device.type == "npu" and _NPU_MOD_QUANT_TRITON_DISABLED:
        import torch_npu

        residual_out, h = indexed_gate_rms_norm_scale_shift(
            residual, gate, branch, weight, shift, scale, indices, eps
        )
        q_out, scale_out = (
            torch_npu.npu_dynamic_quant(h, smooth_scales=smooth_inv_s)
            if smooth_inv_s is not None
            else torch_npu.npu_dynamic_quant(h)
        )
        return residual_out, q_out, scale_out
    rows, hidden_size = residual.shape
    residual_out = torch.empty_like(residual)
    q_out = torch.empty((rows, hidden_size), dtype=torch.int8, device=residual.device)
    scale_out = torch.empty((rows,), dtype=torch.float32, device=residual.device)
    if rows:
        smooth_arg = smooth_inv_s.contiguous() if smooth_inv_s is not None else weight
        if residual.device.type == "npu":
            try:
                grid = (min(rows, _NPU_PERSISTENT_AIV_PROGRAMS),)
                _npu_indexed_gate_rms_norm_scale_shift_quant_persistent_kernel[grid](
                    residual_out,
                    q_out,
                    scale_out,
                    residual,
                    gate,
                    branch,
                    weight,
                    shift,
                    scale,
                    indices,
                    smooth_arg,
                    rows,
                    hidden_size=hidden_size,
                    eps=eps,
                    stride_residual_row=residual.stride(0),
                    stride_gate_row=gate.stride(0),
                    stride_branch_row=branch.stride(0),
                    stride_shift_row=shift.stride(0),
                    stride_scale_row=scale.stride(0),
                    stride_indices=indices.stride(0),
                    has_smooth=smooth_inv_s is not None,
                    block_n=triton.next_power_of_2(hidden_size),
                )
                return residual_out, q_out, scale_out
            except Exception:
                _NPU_MOD_QUANT_TRITON_DISABLED = True
                import torch_npu

                residual_out, h = indexed_gate_rms_norm_scale_shift(
                    residual, gate, branch, weight, shift, scale, indices, eps
                )
                q_out, scale_out = (
                    torch_npu.npu_dynamic_quant(h, smooth_scales=smooth_inv_s)
                    if smooth_inv_s is not None
                    else torch_npu.npu_dynamic_quant(h)
                )
                return residual_out, q_out, scale_out
        _launch_row_chunks(
            _indexed_gate_rms_norm_scale_shift_quant_kernel,
            rows,
            residual.device.type,
            residual_out,
            q_out,
            scale_out,
            residual,
            gate,
            branch,
            weight,
            shift,
            scale,
            indices,
            smooth_arg,
            hidden_size,
            eps,
            residual.stride(0),
            gate.stride(0),
            branch.stride(0),
            shift.stride(0),
            scale.stride(0),
            indices.stride(0),
            has_smooth=smooth_inv_s is not None,
            block_n=triton.next_power_of_2(hidden_size),
            num_warps=8,
        )
    return residual_out, q_out, scale_out


def swiglu_dynamic_quant(
    gate_up: torch.Tensor,
    smooth_inv_s: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse SwiGLU (silu(gate) * up) + optional SmoothQuant inv_s + per-row dynamic INT8 quant."""
    global _NPU_MOD_QUANT_TRITON_DISABLED
    if gate_up.ndim != 2 or gate_up.shape[-1] % 2 != 0:
        raise ValueError(f"swiglu_dynamic_quant expects [rows, 2*ffn_dim], got {tuple(gate_up.shape)}")
    rows, two_ffn = gate_up.shape
    ffn_dim = two_ffn // 2
    if gate_up.is_cpu or not HAS_TRITON or ffn_dim > _SWIGLU_QUANT_MAX_2HALF:
        gate, up = gate_up.chunk(2, dim=-1)
        act = (F.silu(gate.float()) * up.float()).to(gate_up.dtype)
        return _cpu_symmetric_dynamic_quant(act, smooth_inv_s)
    if gate_up.device.type == "npu" and _NPU_MOD_QUANT_TRITON_DISABLED:
        import torch_npu

        act = torch_npu.npu_swiglu(gate_up, dim=-1)
        return (
            torch_npu.npu_dynamic_quant(act, smooth_scales=smooth_inv_s)
            if smooth_inv_s is not None
            else torch_npu.npu_dynamic_quant(act)
        )

    gu = gate_up if gate_up.stride(1) == 1 else gate_up.contiguous()
    q_out = torch.empty((rows, ffn_dim), dtype=torch.int8, device=gu.device)
    scale_out = torch.empty((rows,), dtype=torch.float32, device=gu.device)
    if rows == 0:
        return q_out, scale_out
    smooth_arg = smooth_inv_s.contiguous() if smooth_inv_s is not None else gu
    if gu.device.type == "npu" and ffn_dim == 14336:
        try:
            grid = (min(rows, _NPU_PERSISTENT_AIV_PROGRAMS),)
            _npu_swiglu_dynamic_quant_14336_persistent_kernel[grid](
                q_out,
                scale_out,
                gu,
                smooth_arg,
                rows,
                gu.stride(0),
                has_smooth=smooth_inv_s is not None,
            )
            return q_out, scale_out
        except Exception:
            _NPU_MOD_QUANT_TRITON_DISABLED = True
            import torch_npu

            act = torch_npu.npu_swiglu(gate_up, dim=-1)
            return (
                torch_npu.npu_dynamic_quant(act, smooth_scales=smooth_inv_s)
                if smooth_inv_s is not None
                else torch_npu.npu_dynamic_quant(act)
            )
    if ffn_dim <= _SWIGLU_QUANT_MAX_1HALF:
        _launch_row_chunks(
            _swiglu_dynamic_quant_1half_kernel,
            rows,
            gu.device.type,
            q_out,
            scale_out,
            gu,
            smooth_arg,
            ffn_dim,
            gu.stride(0),
            has_smooth=smooth_inv_s is not None,
            block_n=triton.next_power_of_2(ffn_dim),
            num_warps=8,
        )
    else:
        half_dim = (ffn_dim + 1) // 2
        _launch_row_chunks(
            _swiglu_dynamic_quant_2half_kernel,
            rows,
            gu.device.type,
            q_out,
            scale_out,
            gu,
            smooth_arg,
            ffn_dim,
            half_dim,
            gu.stride(0),
            has_smooth=smooth_inv_s is not None,
            block_half=triton.next_power_of_2(half_dim),
            num_warps=8,
        )
    return q_out, scale_out


def final_norm_indexed_scale_shift_fp32(
    x: torch.Tensor,
    weight: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    mod_indices: torch.Tensor,
    eps: float,
    *,
    deferred_in: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    gate_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fuse optional Block-49 deferred gate + FinalLayer RMSNorm + indexed_scale_shift_ + FP32 cast."""
    global _NPU_FINAL_NORM_TRITON_DISABLED
    if deferred_in is not None and gate_indices is None:
        raise ValueError("gate_indices is required when deferred_in is provided")

    def _eager_ref() -> torch.Tensor:
        cur = x
        if deferred_in is not None:
            assert gate_indices is not None
            p_res, p_gate, p_branch = deferred_in
            cur = indexed_gate(p_res, p_gate, p_branch, gate_indices)
        in_dtype = cur.dtype
        norm_f = cur.float()
        var = norm_f.pow(2).mean(-1, keepdim=True)
        normed = (weight.float() * (norm_f * torch.rsqrt(var + eps))).to(in_dtype).contiguous()
        modulated = indexed_scale_shift_(normed, shift, scale, mod_indices)
        return modulated.to(torch.float32)

    base = deferred_in[0] if deferred_in is not None else x
    if (
        base.is_cpu
        or not HAS_TRITON
        or base.dtype != torch.bfloat16
        or (base.device.type == "npu" and _NPU_FINAL_NORM_TRITON_DISABLED)
    ):
        return _eager_ref()

    rows, hidden_size = base.shape
    out_f32 = torch.empty((rows, hidden_size), dtype=torch.float32, device=base.device)
    if rows == 0:
        return out_f32

    has_defer = deferred_in is not None
    x_arg = deferred_in[0] if has_defer else x
    gate_arg = deferred_in[1] if has_defer else shift
    branch_arg = deferred_in[2] if has_defer else x
    g_idx_arg = gate_indices if (has_defer and gate_indices is not None) else mod_indices
    n_progs = min(rows, _NPU_PERSISTENT_AIV_PROGRAMS) if base.device.type == "npu" else min(rows, 256)
    try:
        _final_norm_indexed_scale_shift_fp32_kernel[(n_progs,)](
            out_f32,
            x_arg,
            gate_arg,
            branch_arg,
            g_idx_arg,
            weight,
            shift,
            scale,
            mod_indices,
            rows,
            hidden_size=hidden_size,
            eps=eps,
            stride_x_row=x_arg.stride(0),
            stride_gate_row=gate_arg.stride(0),
            stride_branch_row=branch_arg.stride(0),
            stride_gate_indices=g_idx_arg.stride(0),
            stride_shift_row=shift.stride(0),
            stride_scale_row=scale.stride(0),
            stride_mod_indices=mod_indices.stride(0),
            has_deferred_gate=has_defer,
            block_n=triton.next_power_of_2(hidden_size),
        )
        return out_f32
    except Exception:
        if base.device.type == "npu":
            _NPU_FINAL_NORM_TRITON_DISABLED = True
        return _eager_ref()


__all__ = [
    "final_norm_indexed_scale_shift_fp32",
    "indexed_gate",
    "indexed_gate_rms_norm_scale_shift",
    "indexed_gate_rms_norm_scale_shift_quant",
    "indexed_scale_shift_",
    "rms_norm_indexed_scale_shift",
    "rms_norm_indexed_scale_shift_quant",
    "swiglu_dynamic_quant",
]
