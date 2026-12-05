"""Context-local MiniMax-H3 attention routing and FP16 workspace guards."""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from typing import Any

import torch

FP16_MIN_NORMAL = 2.0**-14

_FORCE_EXACT_FA: ContextVar[bool] = ContextVar("h3_force_exact_fa", default=False)
_EAGLE_QKV_ENABLED: ContextVar[bool] = ContextVar("h3_eagle_qkv_enabled", default=False)
_DYNAMIC_LASER_SCALE: ContextVar[bool] = ContextVar("h3_dynamic_laser_scale", default=False)
_EMBED_ROW_INDICES_CACHE: ContextVar[dict[Any, Any] | None] = ContextVar("h3_embed_row_indices_cache", default=None)


def is_force_exact_npu_attention() -> bool:
    return _FORCE_EXACT_FA.get()


@contextmanager
def force_exact_npu_attention(enabled: bool = True) -> Iterator[None]:
    if not enabled:
        yield
        return
    token = _FORCE_EXACT_FA.set(True)
    try:
        yield
    finally:
        _FORCE_EXACT_FA.reset(token)


def is_npu_eagle_qkv_enabled() -> bool:
    return _EAGLE_QKV_ENABLED.get()


@contextmanager
def enable_npu_eagle_qkv(enabled: bool = True) -> Iterator[None]:
    token = _EAGLE_QKV_ENABLED.set(enabled)
    try:
        yield
    finally:
        _EAGLE_QKV_ENABLED.reset(token)


def is_dynamic_laser_scale_enabled() -> bool:
    return _DYNAMIC_LASER_SCALE.get()


@contextmanager
def enable_dynamic_laser_scale(enabled: bool = True) -> Iterator[None]:
    token = _DYNAMIC_LASER_SCALE.set(enabled)
    try:
        yield
    finally:
        _DYNAMIC_LASER_SCALE.reset(token)


def get_embed_row_indices_cache() -> dict[Any, Any] | None:
    return _EMBED_ROW_INDICES_CACHE.get()


@contextmanager
def enable_embed_row_indices_cache(enabled: bool = True) -> Iterator[None]:
    if not enabled:
        yield
        return
    token = _EMBED_ROW_INDICES_CACHE.set({})
    try:
        yield
    finally:
        _EMBED_ROW_INDICES_CACHE.reset(token)


@dataclass(frozen=True)
class LaserDispatchDecision:
    use_laser: bool
    qk_scale: float
    v_scale: float
    reason: str
    estimated_s_peak: float
    subnormal_floor_dot: float


@dataclass(frozen=True)
class TrajectoryRegimeDecision:
    exact_steps: int
    edge_kurtosis: float
    hf_laplacian_ratio: float
    bimodal_std: float
    reason: str


@dataclass(frozen=True)
class DynamicAttentionConfig:
    fp16_workspace_ceiling: float = 32768.0
    max_lossless_qk_scale: float = 16.0
    min_normal_headroom: float = 8.0
    always_exact_min_steps: int = 1
    edge_kurtosis_threshold: float = 3.6
    hf_laplacian_threshold: float = 2.15
    high_contrast_std_threshold: float = 1.20
    composite_regime_threshold: float | None = None
    velocity_curvature_threshold: float = 0.65

    @classmethod
    def a3_calibrated(cls, *, always_exact_min_steps: int = 1) -> DynamicAttentionConfig:
        """Thresholds calibrated against live Ascend A3 4096x4096 Step-0 x0_hat telemetry.

        On real H3-Image latents (128x128 patch grid, 32 px/patch):
        - Smooth/lattice PASS cases (p01, p25, p27): hf_lap in [0.230, 0.469],
          kurt in [2.002, 2.919], std in [0.833, 0.961], composite in [0.614, 0.975].
        - Bimodal typography poster p20: hf_lap = 0.895 (1.91x margin),
          kurt = 3.269, std = 1.031, composite = 3.016 (3.09x margin).
        """
        return cls(
            always_exact_min_steps=always_exact_min_steps,
            edge_kurtosis_threshold=3.10,
            hf_laplacian_threshold=0.65,
            high_contrast_std_threshold=1.00,
            composite_regime_threshold=1.75,
        )


def safe_tensor_cache_identity(tensor: torch.Tensor) -> tuple[int, torch.dtype, torch.device, int]:
    version = -1 if tensor.is_inference() else int(tensor._version)
    return int(tensor.data_ptr()), tensor.dtype, tensor.device, version


def _next_pow2_ge_one(value: float) -> float:
    return 1.0 if value <= 1.0 else float(2.0 ** math.ceil(math.log2(value)))


def _laser_dispatch_decision(
    s_peak: float, typical_dot: float, v_scale: float, cfg: DynamicAttentionConfig
) -> LaserDispatchDecision:
    if not math.isfinite(s_peak) or not math.isfinite(typical_dot):
        return LaserDispatchDecision(False, 1.0, v_scale, "non_finite_input_stats", math.inf, math.inf)
    qk_scale = _next_pow2_ge_one(math.sqrt(s_peak / cfg.fp16_workspace_ceiling))
    subnormal_floor_dot = FP16_MIN_NORMAL * (qk_scale**2)
    if qk_scale > cfg.max_lossless_qk_scale:
        reason = f"qk_scale={qk_scale:g}_exceeds_max_lossless_{cfg.max_lossless_qk_scale:g}"
        use_laser = False
    elif typical_dot < cfg.min_normal_headroom * subnormal_floor_dot:
        reason = "typical_dot_near_fp16_subnormal_floor"
        use_laser = False
    else:
        reason = "lossless_fp16_window"
        use_laser = True
    return LaserDispatchDecision(use_laser, qk_scale, v_scale, reason, s_peak, subnormal_floor_dot)


def resolve_layer_laser_policy(
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    *,
    rot_dim: int = 96,
    head_dim: int = 128,
    fp16_workspace_ceiling: float = 32768.0,
    max_lossless_qk_scale: float = 16.0,
    min_normal_headroom: float = 8.0,
) -> LaserDispatchDecision:
    """Bound half-split RoPE QK products from the per-head RMSNorm gains."""
    if head_dim <= 0 or not 0 <= rot_dim <= head_dim or rot_dim % 2:
        raise ValueError("rot_dim must be even and in [0, head_dim], with head_dim positive")
    if q_weight.shape != (head_dim,) or k_weight.shape != (head_dim,):
        raise ValueError("Q/K RMSNorm weights must have shape [head_dim]")
    # Do NOT cache in a global dict keyed by data_ptr(): under 2-die DLO
    # (weight_transfer="allgather"), prefetch_layer streams blocks into shared
    # double-buffer slots without bumping _version. Callers cache per-module on
    # MiniMaxH3Attention._cached_laser_policy instead.
    half = rot_dim // 2
    gq = q_weight.detach().float().abs().cpu()
    gk = k_weight.detach().float().abs().cpu()
    rot_bound = 0.0
    if rot_dim > 0:
        pair_max_q = torch.maximum(gq[:half], gq[half:rot_dim])
        pair_max_k = torch.maximum(gk[:half], gk[half:rot_dim])
        rot_bound = float((pair_max_q * pair_max_k).max().item())
    pass_bound = float((gq[rot_dim:] * gk[rot_dim:]).max().item()) if rot_dim < head_dim else 0.0
    s_peak = float(head_dim) * max(rot_bound, pass_bound)
    typical_dot = float(torch.linalg.vector_norm(gq * gk).item())
    cfg = DynamicAttentionConfig(
        fp16_workspace_ceiling=fp16_workspace_ceiling,
        max_lossless_qk_scale=max_lossless_qk_scale,
        min_normal_headroom=min_normal_headroom,
    )
    return _laser_dispatch_decision(s_peak, typical_dot, 1.0, cfg)


def resolve_laser_scale_or_fallback(
    q_amax: float,
    k_amax: float,
    v_amax: float,
    *,
    q_rms: float,
    k_rms: float,
    head_dim: int = 128,
    cfg: DynamicAttentionConfig = DynamicAttentionConfig(),
) -> LaserDispatchDecision:
    """Select independent QK/V scales from runtime activation statistics."""
    if not all(math.isfinite(value) for value in (q_amax, k_amax, v_amax, q_rms, k_rms)):
        return LaserDispatchDecision(False, 1.0, 1.0, "non_finite_input_stats", math.inf, math.inf)
    s_peak = float(head_dim) * max(q_amax, 0.0) * max(k_amax, 0.0)
    typical_dot = math.sqrt(float(head_dim)) * max(q_rms, 1e-12) * max(k_rms, 1e-12)
    v_scale = _next_pow2_ge_one(v_amax / cfg.fp16_workspace_ceiling)
    return _laser_dispatch_decision(s_peak, typical_dot, v_scale, cfg)


def assess_step0_latent_regime(
    x0_pred_grid: torch.Tensor,
    *,
    num_steps: int = 6,
    cfg: DynamicAttentionConfig = DynamicAttentionConfig(),
) -> TrajectoryRegimeDecision:
    """Classify the clean-latent geometry with one device-to-host transfer."""
    if x0_pred_grid.ndim != 3:
        raise ValueError(f"Expected [H_p, W_p, C_p] patch grid, got shape {tuple(x0_pred_grid.shape)}")
    height, width, _ = x0_pred_grid.shape
    if height < 4 or width < 4:
        raise ValueError(f"Grid too small for spatial finite differences: {(height, width)}")
    grid = x0_pred_grid.detach().float()
    dx = (grid[:, 1:, :] - grid[:, :-1, :]).norm(dim=-1)
    dy = (grid[1:, :, :] - grid[:-1, :, :]).norm(dim=-1)
    grad_mag = dx[:-1, :] + dy[:, :-1]
    center = grid[1:-1, 1:-1, :]
    lap = 4.0 * center - grid[:-2, 1:-1, :] - grid[2:, 1:-1, :] - grid[1:-1, :-2, :] - grid[1:-1, 2:, :]
    centered = center - center.mean(dim=(0, 1), keepdim=True)
    bimodal_std_t = grid.std()
    lap_norm_t = lap.norm()
    centered_norm_t = centered.norm()
    stats = torch.cat(
        [grad_mag.reshape(-1), torch.stack([bimodal_std_t, lap_norm_t, centered_norm_t])]
    ).cpu()
    gradients = stats[:-3]
    bimodal_std, lap_norm, centered_norm = stats[-3:].tolist()
    edge_kurtosis = float(torch.quantile(gradients, 0.99).item()) / max(float(gradients.mean().item()), 1e-6)
    hf_laplacian_ratio = lap_norm / max(centered_norm, 1e-6)
    if not (math.isfinite(edge_kurtosis) and math.isfinite(hf_laplacian_ratio) and math.isfinite(bimodal_std)):
        return TrajectoryRegimeDecision(num_steps, edge_kurtosis, hf_laplacian_ratio, bimodal_std, "non_finite_step0_stats")
    sharp_bimodal = edge_kurtosis >= cfg.edge_kurtosis_threshold and bimodal_std >= cfg.high_contrast_std_threshold
    extreme_edges = edge_kurtosis >= cfg.edge_kurtosis_threshold * 1.25
    composite_score = hf_laplacian_ratio * edge_kurtosis * bimodal_std
    composite_hit = (
        cfg.composite_regime_threshold is not None and composite_score >= cfg.composite_regime_threshold
    )
    if sharp_bimodal or extreme_edges or composite_hit:
        exact_steps = num_steps
        reason = "sharp_bimodal_or_glyph_boundary"
    elif hf_laplacian_ratio >= cfg.hf_laplacian_threshold:
        exact_steps = num_steps
        reason = "high_frequency_periodic_lattice"
    else:
        exact_steps = min(cfg.always_exact_min_steps, num_steps)
        reason = "smooth_natural_basin_fast_laser"
    return TrajectoryRegimeDecision(exact_steps, edge_kurtosis, hf_laplacian_ratio, bimodal_std, reason)


def should_escalate_on_velocity_curvature(
    v_prev: torch.Tensor,
    v_curr: torch.Tensor,
    *,
    cfg: DynamicAttentionConfig = DynamicAttentionConfig(),
) -> tuple[bool, float]:
    """Measure relative velocity rotation with one two-scalar host sync."""
    vp = v_prev.detach().float()
    vc = v_curr.detach().float()
    delta_norm, prev_norm = torch.stack([(vc - vp).norm(), vp.norm()]).cpu().tolist()
    if not (math.isfinite(delta_norm) and math.isfinite(prev_norm)):
        return True, math.inf
    rel_rot = delta_norm / max(prev_norm, 1e-6)
    return rel_rot >= cfg.velocity_curvature_threshold, rel_rot
