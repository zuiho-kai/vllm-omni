# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in Ascend A3 Round-4/5 candidate runtime switches for MiniMax-H3-Image.

All four candidate families are strictly opt-in (default OFF) via
``od_config.additional_config`` so existing baseline and verified optimized
configurations execute unchanged:

1. Late-step DiT linear dynamic W8A8 quantization:
   - ``npu_dit_w8a8_dynamic`` (bool, default False)
   - ``npu_dit_w8a8_min_step`` (int in [0, 6], default 4 -> last 2 of 6 steps)
   - ``npu_dit_w8a8_modules`` (list/CSV/alias in {qkv_proj, out_proj, fc1, fc2})
   - ``npu_dit_w8a8_step_modules`` (optional dict {step_or_range: module_spec}, overrides uniform min_step/modules)
   - ``npu_dit_w8a8_step_skip_layers`` (optional dict {step_or_range: layer_spec}, keeps sensitive blocks BF16 on chosen steps)
   - ``npu_dit_w8a8_smooth_alpha`` (float in [0, 1] or {module: alpha}, default 0 -> online dummy-run SmoothQuant via fused smooth_scales)
   - ``npu_dit_w8a8_cache_mb`` (int MiB, default 0 -> zero extra HBM)
   - ``npu_dit_w8a8_cache_nz`` (bool, default False -> cast cached INT8 weights to FRACTAL_NZ once)
   - ``npu_dit_w8a8_skip_dlo`` (bool, default False -> bypass DLO H2D/AllGather on full-W8A8 steps once INT8/AdaLN/norm caches are warm)
2. DiT 2-slot intra-block pure-compute static subgraph (NPUGraph):
   - ``npu_dit_subblock_graph`` (bool, default False)
   - ``npu_dit_subblock_graph_mode`` ("dual" | "mlp_only", default "dual")
   - ``npu_dit_subblock_max_graphs`` (int, default 16)
   - ``npu_dit_subblock_streamed_only`` (bool, default True)
3. Permanent HBM residency for leading N=18..23 DiT blocks + idle visual tower offload:
   - ``npu_resident_dit_blocks`` (int in [0, 23], default 0)
   - ``npu_resident_hbm_reserve_gib`` (float, default 4.2 -> keeps <60.9 GiB/die)
   - ``npu_offload_text_encoder_visual`` (bool, default False)
4. Single-segment exact ``npu_fusion_attention`` + per-step layer-hybrid attention:
   - ``npu_exact_single_seg_fa`` (bool, default False)
   - ``npu_exact_single_seg_inner_precise`` (int in {0, 1}, default 0)
   - ``npu_hybrid_exact_layers`` (dict[step, layers] | list[int] | str | None)
"""

from __future__ import annotations

import os
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Any

import torch
from torch import nn

VALID_DIT_W8A8_MODULES = frozenset({"qkv_proj", "out_proj", "fc1", "fc2"})
MAX_SAFE_RESIDENT_DIT_BLOCKS = 23
MAX_SAFE_BF16_BYPASS_RESIDENT_LAYERS = 12
A3_USABLE_HBM_BYTES = int(60.90 * (1024**3))
A3_HOST_CGROUP_CEILING_BYTES = 128 * (1024**3)
DEFAULT_HOST_RAM_RESERVE_BYTES = 8 * (1024**3)

_W8A8_ACTIVE_CFG: ContextVar[LateStepW8A8Config | None] = ContextVar("h3_npu_w8a8_cfg", default=None)
_W8A8_CACHE_STORE: ContextVar[W8A8WeightCache | None] = ContextVar("h3_npu_w8a8_cache", default=None)
_W8A8_DLO_BYPASS: ContextVar[W8A8DloBypassController | None] = ContextVar("h3_npu_w8a8_dlo_bypass", default=None)
_W8A8_IS_DUMMY_RUN: ContextVar[bool] = ContextVar("h3_npu_w8a8_is_dummy_run", default=False)
_ADALN_STEP_KEY: ContextVar[tuple[str, tuple[Any, ...]] | None] = ContextVar("h3_npu_adaln_step_key", default=None)
_DENOISE_STEP_IDX: ContextVar[int | None] = ContextVar("h3_npu_denoise_step_idx", default=None)
_STEP_EXACT_LAYERS: ContextVar[frozenset[int] | None] = ContextVar("h3_npu_step_exact_layers", default=None)
_SINGLE_SEG_EXACT_FA: ContextVar[bool] = ContextVar("h3_npu_single_seg_exact_fa", default=False)
_SINGLE_SEG_INNER_PRECISE: ContextVar[int] = ContextVar("h3_npu_single_seg_inner_precise", default=0)
_ULYSSES_HEAD_BUCKETS: ContextVar[int] = ContextVar("h3_npu_ulysses_head_buckets", default=1)
_TRITON_QK_PREPACK_ULYSSES: ContextVar[bool] = ContextVar("h3_npu_triton_qk_prepack_ulysses", default=False)


# ---------------------------------------------------------------------------
# 1. Late-Step Dynamic W8A8 Linear Quantization
# ---------------------------------------------------------------------------


def parse_w8a8_modules(raw: Any) -> frozenset[str]:
    """Normalize a module selector into a validated subset of DiT block linears."""
    if raw is None:
        return VALID_DIT_W8A8_MODULES
    if isinstance(raw, str):
        key = raw.strip().lower()
        if key == "all":
            return VALID_DIT_W8A8_MODULES
        if key == "mlp":
            return frozenset({"fc1", "fc2"})
        if key == "attn":
            return frozenset({"qkv_proj", "out_proj"})
        items = [part.strip() for part in raw.split(",") if part.strip()]
    elif isinstance(raw, Sequence):
        if any(not isinstance(item, str) for item in raw):
            raise ValueError("npu_dit_w8a8_modules entries must be strings")
        items = [item.strip() for item in raw if item.strip()]
    else:
        raise ValueError(
            "npu_dit_w8a8_modules must be a string ('all', 'mlp', 'attn', CSV) or sequence of module names"
        )
    if not items:
        raise ValueError("npu_dit_w8a8_modules must select at least one module when provided")
    expanded: set[str] = set()
    for item in items:
        if item == "all":
            expanded.update(VALID_DIT_W8A8_MODULES)
        elif item == "mlp":
            expanded.update(("fc1", "fc2"))
        elif item == "attn":
            expanded.update(("qkv_proj", "out_proj"))
        else:
            expanded.add(item)
    unknown = sorted(expanded - VALID_DIT_W8A8_MODULES)
    if unknown:
        raise ValueError(
            f"Unsupported npu_dit_w8a8_modules {unknown}; choose from {sorted(VALID_DIT_W8A8_MODULES)}"
        )
    return frozenset(expanded)


def parse_w8a8_step_modules(
    raw: Any,
    *,
    num_steps: int = 6,
) -> dict[int, frozenset[str]]:
    """Parse ``npu_dit_w8a8_step_modules`` into ``{step_idx: frozenset(module_names)}``.

    Supports step keys like ``"3"``, ``"4-5"``, or ``"*"`` mapped to any valid
    module selector (``"all"``, ``"mlp"``, ``"attn"``, CSV, list, or ``"none"``).
    """
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError("npu_dit_w8a8_step_modules must be a mapping {step_or_range: module_spec}")

    default_mods: frozenset[str] | None = None
    schedule: dict[int, frozenset[str]] = {}
    for raw_step, mod_spec in raw.items():
        key = str(raw_step).strip()
        if mod_spec is None or (isinstance(mod_spec, str) and mod_spec.strip().lower() in ("", "none")):
            mods: frozenset[str] = frozenset()
        else:
            mods = parse_w8a8_modules(mod_spec)
        if key == "*":
            default_mods = mods
            continue
        if "-" in key:
            lo_s, hi_s = key.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if lo > hi or lo < 0 or hi >= num_steps:
                raise ValueError(f"Step range {key!r} out of bounds [0, {num_steps - 1}]")
            for step in range(lo, hi + 1):
                schedule[step] = mods
        else:
            step = int(key)
            if not 0 <= step < num_steps:
                raise ValueError(f"Step index {step} out of bounds [0, {num_steps - 1}]")
            schedule[step] = mods

    if default_mods is not None:
        for step in range(num_steps):
            schedule.setdefault(step, default_mods)
    return {step: mset for step, mset in schedule.items() if mset}


def parse_w8a8_smooth_alpha(raw: Any) -> dict[str, float] | None:
    """Parse ``npu_dit_w8a8_smooth_alpha`` into ``{module_name: alpha}`` or None when disabled."""
    if raw is None or raw is False:
        return None
    if type(raw) is bool:
        raise ValueError("npu_dit_w8a8_smooth_alpha must be a float in [0.0, 1.0] or {module: alpha} mapping")
    if isinstance(raw, (int, float)):
        val = float(raw)
        if not 0.0 <= val <= 1.0:
            raise ValueError(f"npu_dit_w8a8_smooth_alpha must be in [0.0, 1.0], got {raw!r}")
        if val == 0.0:
            return None
        return {mod: val for mod in VALID_DIT_W8A8_MODULES}
    if isinstance(raw, Mapping):
        out: dict[str, float] = {}
        for k, v in raw.items():
            if type(v) is bool or not isinstance(v, (int, float)) or not 0.0 <= float(v) <= 1.0:
                raise ValueError(f"npu_dit_w8a8_smooth_alpha[{k!r}] must be a float in [0.0, 1.0], got {v!r}")
            val = float(v)
            for mod in parse_w8a8_modules(str(k)):
                if val > 0.0:
                    out[mod] = val
                else:
                    out.pop(mod, None)
        return out or None
    raise ValueError("npu_dit_w8a8_smooth_alpha must be a float in [0.0, 1.0] or {module: alpha} mapping")


@dataclass(frozen=True)
class LateStepW8A8Config:
    enabled: bool = False
    min_step: int = 4
    modules: frozenset[str] = VALID_DIT_W8A8_MODULES
    step_modules: dict[int, frozenset[str]] | None = None
    step_skip_layers: dict[int, frozenset[int]] | None = None
    smooth_alpha: dict[str, float] | None = None
    cache_mb: int = 0
    cache_nz: bool = False
    skip_dlo: bool = False
    fuse_quant: bool = False
    bf16_resident_layers: frozenset[int] | None = None
    hbm_reserve_gib: float = 4.2

    def alpha_for(self, module_name: str) -> float:
        if not self.smooth_alpha:
            return 0.0
        return float(self.smooth_alpha.get(module_name, 0.0))

    def is_layer_skipped(self, step: int, layer_index: int) -> bool:
        if not self.step_skip_layers:
            return False
        skipped = self.step_skip_layers.get(int(step))
        return bool(skipped and int(layer_index) in skipped)

    def last_active_step_for(self, module_name: str, *, num_steps: int = 6) -> int | None:
        if not self.enabled:
            return None
        if self.step_modules is not None:
            active = [s for s, mods in self.step_modules.items() if 0 <= s < num_steps and module_name in mods]
            return max(active) if active else None
        if module_name not in self.modules or self.min_step >= num_steps:
            return None
        return num_steps - 1

    @classmethod
    def from_additional_config(
        cls,
        additional: Mapping[str, Any] | None,
        *,
        num_steps: int = 6,
        num_layers: int = 50,
    ) -> LateStepW8A8Config:
        cfg = additional or {}
        has_explicit_step = "npu_dit_w8a8_min_step" in cfg and cfg["npu_dit_w8a8_min_step"] is not None
        has_step_modules = "npu_dit_w8a8_step_modules" in cfg and cfg["npu_dit_w8a8_step_modules"] is not None
        raw_enabled = cfg.get("npu_dit_w8a8_dynamic", has_explicit_step or has_step_modules)
        if type(raw_enabled) is not bool:
            raise ValueError("npu_dit_w8a8_dynamic must be a bool")
        raw_min_step = cfg.get("npu_dit_w8a8_min_step", 4)
        if raw_min_step is None:
            raw_min_step = 4
        if type(raw_min_step) is not int or not 0 <= raw_min_step <= 6:
            raise ValueError("npu_dit_w8a8_min_step must be an integer in [0, 6]")
        modules = parse_w8a8_modules(cfg.get("npu_dit_w8a8_modules"))
        step_modules = parse_w8a8_step_modules(cfg.get("npu_dit_w8a8_step_modules"), num_steps=num_steps)
        raw_skip_layers = cfg.get("npu_dit_w8a8_step_skip_layers")
        step_skip_layers = (
            parse_hybrid_exact_layers(raw_skip_layers, num_steps=num_steps, num_layers=num_layers)
            if raw_skip_layers is not None
            else {}
        )
        smooth_alpha = parse_w8a8_smooth_alpha(cfg.get("npu_dit_w8a8_smooth_alpha"))
        cache_mb = cfg.get("npu_dit_w8a8_cache_mb", 0)
        if type(cache_mb) is not int or not 0 <= cache_mb <= 24576:
            raise ValueError("npu_dit_w8a8_cache_mb must be an integer in [0, 24576]")
        cache_nz = cfg.get("npu_dit_w8a8_cache_nz", False)
        if type(cache_nz) is not bool:
            raise ValueError("npu_dit_w8a8_cache_nz must be a bool")
        skip_dlo = cfg.get("npu_dit_w8a8_skip_dlo", False)
        if type(skip_dlo) is not bool:
            raise ValueError("npu_dit_w8a8_skip_dlo must be a bool")
        fuse_quant = cfg.get("npu_dit_w8a8_fuse_quant", False)
        if type(fuse_quant) is not bool:
            raise ValueError("npu_dit_w8a8_fuse_quant must be a bool")
        bf16_resident_layers = parse_bf16_resident_layers(
            cfg.get("npu_bf16_resident_layers"),
            num_layers=num_layers,
        )
        if skip_dlo and cache_mb <= 0:
            raise ValueError("npu_dit_w8a8_skip_dlo requires npu_dit_w8a8_cache_mb > 0")
        if bf16_resident_layers and not skip_dlo:
            raise ValueError("npu_bf16_resident_layers requires npu_dit_w8a8_skip_dlo=true")
        if smooth_alpha and cache_mb <= 0:
            raise ValueError("npu_dit_w8a8_smooth_alpha requires npu_dit_w8a8_cache_mb > 0")
        if fuse_quant and cache_mb <= 0:
            raise ValueError("npu_dit_w8a8_fuse_quant requires npu_dit_w8a8_cache_mb > 0")
        reserve_gib = cfg.get("npu_resident_hbm_reserve_gib", 4.2)
        if type(reserve_gib) is bool or not isinstance(reserve_gib, (int, float)) or not 1.0 <= float(reserve_gib) <= 30.0:
            raise ValueError("npu_resident_hbm_reserve_gib must be a float in [1.0, 30.0]")
        return cls(
            enabled=raw_enabled,
            min_step=raw_min_step,
            modules=modules,
            step_modules=step_modules or None,
            step_skip_layers=step_skip_layers or None,
            smooth_alpha=smooth_alpha,
            cache_mb=cache_mb,
            cache_nz=cache_nz,
            skip_dlo=skip_dlo,
            fuse_quant=fuse_quant,
            bf16_resident_layers=bf16_resident_layers or None,
            hbm_reserve_gib=float(reserve_gib),
        )


def compute_smoothquant_scales(
    act_amax: torch.Tensor,
    weight: torch.Tensor,
    *,
    alpha: float,
    dtype: torch.dtype,
    clamp_min: float = 1.0,
    clamp_max: float = 16.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute median-normalized, non-amplifying, BF16-roundtrip-exact SmoothQuant scales.

    Normalizing by ``median(s)`` and clamping ``s >= clamp_min`` (default ``1.0``)
    guarantees ``inv_s <= 1.0`` so channels that are quiet during ``dummy_run``
    calibration can NEVER be artificially amplified on out-of-distribution textured
    prompts, while persistent structural activation outliers (e.g., ``fc2``) are
    still fully attenuated. Returns ``(inv_s_dtype, s_exact_f32)`` satisfying
    ``inv_s_dtype.float() * s_exact_f32 == 1.0`` for zero scale-rounding drift.
    """
    a = act_amax.detach().float().clamp(min=1e-5)
    w_col = weight.detach().float().abs().amax(dim=0).clamp(min=1e-5)
    s = a.pow(float(alpha)) / w_col.pow(1.0 - float(alpha))
    med = torch.median(s.clamp(min=1e-6))
    s = (s / med).clamp(min=float(clamp_min), max=float(clamp_max))
    inv_s = (1.0 / s).to(dtype).contiguous()
    # Guard against any subnormal/zero rounding in reduced precision.
    inv_s = torch.where(inv_s == 0, torch.ones_like(inv_s), inv_s)
    s_exact_f32 = (1.0 / inv_s.float()).contiguous()
    return inv_s, s_exact_f32


class W8A8WeightCache:
    """Bounded per-(layer_index, module_name) INT8 weight cache safe under DLO.

    Keys never use ``weight.data_ptr()`` because 2-slot DLO rotates shared
    device buffers across all streamed layers without bumping ``_version``.
    Optionally folds online SmoothQuant channel migration scales ``s`` into
    cached INT8 weights (FP32-quantized row-chunked) and stores the paired
    ``inv_s`` vector for zero-overhead fused ``npu_dynamic_quant(..., smooth_scales=inv_s)``.
    """

    def __init__(self, *, max_bytes: int, hbm_reserve_bytes: int, use_nz: bool = False) -> None:
        self.max_bytes = max(0, int(max_bytes))
        self.hbm_reserve_bytes = max(0, int(hbm_reserve_bytes))
        self.use_nz = bool(use_nz)
        self._nz_disabled = False
        self.used_bytes = 0
        self._entries: dict[
            tuple[int, str, tuple[int, int], str], tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]
        ] = {}
        self._by_layer_mod: dict[
            tuple[int, str],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, tuple[int, int], torch.dtype, str],
        ] = {}
        self._act_amax: dict[tuple[int, str], torch.Tensor] = {}
        self.hits = 0
        self.misses = 0
        self.nz_entries = 0
        self.smooth_entries = 0

    def clear(self) -> None:
        self._entries.clear()
        self._by_layer_mod.clear()
        self._act_amax.clear()
        self.used_bytes = 0
        self.nz_entries = 0
        self.smooth_entries = 0

    def has_all_modules(self, layer_index: int) -> bool:
        idx = int(layer_index)
        return all((idx, mod) in self._by_layer_mod for mod in VALID_DIT_W8A8_MODULES)

    def has_entry(self, layer_index: int, module_name: str) -> bool:
        return (int(layer_index), module_name) in self._by_layer_mod

    def observe_act_amax(self, layer_index: int, module_name: str, x_2d: torch.Tensor) -> None:
        key = (int(layer_index), module_name)
        cur = x_2d.detach().abs().amax(dim=0).float()
        prev = self._act_amax.get(key)
        if prev is None or prev.shape != cur.shape or prev.device != cur.device:
            self._act_amax[key] = cur
        else:
            self._act_amax[key] = torch.maximum(prev, cur)

    def peek_cached(
        self,
        *,
        layer_index: int,
        module_name: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, tuple[int, int], torch.dtype, str] | None:
        return self._by_layer_mod.get((int(layer_index), module_name))

    def get_cached(
        self,
        *,
        layer_index: int,
        module_name: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, tuple[int, int], torch.dtype, str] | None:
        entry = self._by_layer_mod.get((int(layer_index), module_name))
        if entry is not None:
            self.hits += 1
        return entry

    def demote_all_nz_to_nd(self) -> None:
        """Fallback if CANN rejects FRACTAL_NZ weight format on npu_quant_matmul."""
        self._nz_disabled = True
        if self.nz_entries == 0:
            return
        try:
            import torch_npu
        except Exception:
            return
        for key, (w_i8, w_sc, inv_s) in list(self._entries.items()):
            if w_i8.device.type == "npu":
                w_nd = torch_npu.npu_format_cast(w_i8, 2).contiguous()
                self._entries[key] = (w_nd, w_sc, inv_s)
                lm = (key[0], key[1])
                old = self._by_layer_mod.get(lm)
                if old is not None:
                    self._by_layer_mod[lm] = (w_nd, w_sc, inv_s, old[3], old[4], old[5])
        self.nz_entries = 0

    def get_or_quantize_entry(
        self,
        *,
        layer_index: int,
        module_name: str,
        weight: torch.Tensor,
        quantize_fn: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
        x_2d: torch.Tensor | None = None,
        smooth_alpha: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        shape_2d = (int(weight.shape[0]), int(weight.shape[1]))
        dev_str = str(weight.device)
        key = (int(layer_index), module_name, shape_2d, dev_str)
        cached = self._entries.get(key)
        if cached is not None:
            self.hits += 1
            return cached
        self.misses += 1

        inv_s: torch.Tensor | None = None
        if smooth_alpha > 0.0:
            lm_key = (int(layer_index), module_name)
            if x_2d is not None:
                self.observe_act_amax(layer_index, module_name, x_2d)
            act_amax = self._act_amax.get(lm_key)
            if act_amax is not None and int(act_amax.numel()) == shape_2d[1]:
                inv_s, s_exact_f32 = compute_smoothquant_scales(
                    act_amax.to(weight.device),
                    weight,
                    alpha=smooth_alpha,
                    dtype=weight.dtype,
                )
                n_rows, k_cols = shape_2d
                w_int8_nk = torch.empty((n_rows, k_cols), dtype=torch.int8, device=weight.device)
                w_scale_fp32 = torch.empty((n_rows,), dtype=torch.float32, device=weight.device)
                chunk = 4096
                for start in range(0, n_rows, chunk):
                    end = min(start + chunk, n_rows)
                    w_blk = weight[start:end].detach().float() * s_exact_f32[None, :]
                    amax = w_blk.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
                    sc = (amax / 127.0).squeeze(-1)
                    w_scale_fp32[start:end] = sc
                    w_int8_nk[start:end] = torch.clamp(torch.round(w_blk / sc[:, None]), -128.0, 127.0).to(torch.int8)
                    del w_blk
                w_int8_kn = w_int8_nk.t().contiguous()
                del w_int8_nk
                self._act_amax.pop(lm_key, None)
            else:
                w_contig = weight if weight.is_contiguous() else weight.contiguous()
                w_int8_nk, w_scale = quantize_fn(w_contig)
                w_int8_kn = w_int8_nk.t().contiguous()
                w_scale_fp32 = w_scale.reshape(-1)
        else:
            w_contig = weight if weight.is_contiguous() else weight.contiguous()
            w_int8_nk, w_scale = quantize_fn(w_contig)
            w_int8_kn = w_int8_nk.t().contiguous()
            w_scale_fp32 = w_scale.reshape(-1)

        if w_scale_fp32.dtype != torch.float32:
            w_scale_fp32 = w_scale_fp32.to(torch.float32)
        if not w_scale_fp32.is_contiguous():
            w_scale_fp32 = w_scale_fp32.contiguous()
        entry_bytes = (
            w_int8_kn.numel() * w_int8_kn.element_size()
            + w_scale_fp32.numel() * w_scale_fp32.element_size()
            + (inv_s.numel() * inv_s.element_size() if inv_s is not None else 0)
        )
        if (
            self.max_bytes > 0
            and self.used_bytes + entry_bytes <= self.max_bytes
            and check_npu_hbm_headroom(weight.device, entry_bytes, self.hbm_reserve_bytes / (1024**3))
        ):
            if self.use_nz and not self._nz_disabled and w_int8_kn.device.type == "npu":
                try:
                    import torch_npu

                    w_nz = torch_npu.npu_format_cast(w_int8_kn, 29)
                    if getattr(torch_npu, "get_npu_format", lambda _t: 29)(w_nz) == 29:
                        w_int8_kn = w_nz
                        self.nz_entries += 1
                    else:
                        self._nz_disabled = True
                except Exception:
                    self._nz_disabled = True
            self._entries[key] = (w_int8_kn, w_scale_fp32, inv_s)
            self._by_layer_mod[(int(layer_index), module_name)] = (
                w_int8_kn,
                w_scale_fp32,
                inv_s,
                shape_2d,
                weight.dtype,
                dev_str,
            )
            self.used_bytes += entry_bytes
            if inv_s is not None:
                self.smooth_entries += 1
        return w_int8_kn, w_scale_fp32, inv_s

    def get_or_quantize(
        self,
        *,
        layer_index: int,
        module_name: str,
        weight: torch.Tensor,
        quantize_fn: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        w_int8_kn, w_scale_fp32, _ = self.get_or_quantize_entry(
            layer_index=layer_index,
            module_name=module_name,
            weight=weight,
            quantize_fn=quantize_fn,
        )
        return w_int8_kn, w_scale_fp32


_BYPASS_TINY_NORM_NAMES = (
    "norm1.weight",
    "norm2.weight",
    "attn.q_norm.weight",
    "attn.k_norm.weight",
)
_BYPASS_BF16_LINEAR_NAMES = (
    "attn.qkv_proj.weight",
    "attn.out_proj.weight",
    "mlp.fc1.weight",
    "mlp.fc2.weight",
)
_BYPASS_LINEAR_TO_MOD_NAME = (
    ("attn.qkv_proj.weight", "qkv_proj"),
    ("attn.out_proj.weight", "out_proj"),
    ("mlp.fc1.weight", "fc1"),
    ("mlp.fc2.weight", "fc2"),
)
_BYPASS_ALLOWED_BLOCK_PARAMS = frozenset(
    {
        *_BYPASS_TINY_NORM_NAMES,
        *_BYPASS_BF16_LINEAR_NAMES,
        "adaln_proj.linear.weight",
        "adaln_proj.linear.bias",
    }
)


def parse_bf16_resident_layers(raw: Any, *, num_layers: int = 50) -> frozenset[int]:
    """Parse ``npu_bf16_resident_layers`` (count ``K`` -> ``0..K-1``, or layer selector CSV/range/list)."""
    if raw is None or raw is False:
        return frozenset()
    if type(raw) is bool:
        raise ValueError("npu_bf16_resident_layers must be an int count, CSV/range string, or list of layer indices")
    if type(raw) is int:
        if not 0 <= raw <= min(num_layers, MAX_SAFE_BF16_BYPASS_RESIDENT_LAYERS):
            raise ValueError(
                f"npu_bf16_resident_layers count must be in [0, {min(num_layers, MAX_SAFE_BF16_BYPASS_RESIDENT_LAYERS)}], got {raw}"
            )
        return frozenset(range(raw))
    layers = _parse_layer_selector(raw, num_layers=num_layers)
    if len(layers) > MAX_SAFE_BF16_BYPASS_RESIDENT_LAYERS:
        raise ValueError(
            f"npu_bf16_resident_layers selects {len(layers)} blocks (> {MAX_SAFE_BF16_BYPASS_RESIDENT_LAYERS} safe HBM limit)"
        )
    return layers


class W8A8DloBypassController:
    """Bypass DLO H2D + AllGather on warm full-W8A8 steps AND selected BF16-resident blocks.

    Each MiniMax-H3 DiT block's 4 large linear weights (~735 MiB BF16) are served
    directly from ``W8A8WeightCache`` on W8A8 steps (or from ``_resident_bf16_linears``
    for the 6-8 configured sensitive BF16 blocks on Steps 0/1, saving 496 MiB/block
    vs full-block residency by omitting ``adaln_proj.linear.weight``), while its
    ``adaln_proj.linear`` output (192 KB/step) is memoized by exact ``t_emb`` byte
    digest and its 4 tiny RMSNorm weights (22 KB/block = 1.07 MB across 50 blocks)
    stay resident on NPU. Any unseen timestep, unsupported parameter, active LoRA/VDN/VSA
    gate, or cold cache entry automatically falls back to standard DLO streaming.
    """

    def __init__(
        self,
        *,
        w8a8_cfg: LateStepW8A8Config,
        w8a8_cache: W8A8WeightCache,
        num_steps: int = 6,
        num_layers: int = 50,
        max_adaln_bytes: int = 384 * 1024 * 1024,
    ) -> None:
        self.w8a8_cfg = w8a8_cfg
        self.w8a8_cache = w8a8_cache
        self.num_steps = max(1, int(num_steps))
        self.num_layers = max(1, int(num_layers))
        self.max_adaln_bytes = max(0, int(max_adaln_bytes))
        self._eligible_blocks: dict[int, bool] = {}
        self._resident_norms: dict[int, dict[str, torch.Tensor]] = {}
        self._resident_bf16_linears: dict[int, dict[str, torch.Tensor]] = {}
        self.bf16_resident_bytes = 0
        self._bf16_group_synced = not (torch.distributed.is_available() and torch.distributed.is_initialized())
        self._adaln_outputs: OrderedDict[tuple[int, str, tuple[Any, ...]], tuple[torch.Tensor, int]] = OrderedDict()
        self._adaln_bytes = 0
        self._step_adaln_keys: dict[tuple[int, int], tuple[str, tuple[Any, ...]]] = {}
        self._current_t_emb_rows: int | None = None
        self.dlo_blocks_skipped = 0
        self.bf16_dlo_blocks_skipped = 0
        self.dlo_prefetches_skipped = 0
        self.adaln_hits = 0
        self.adaln_misses = 0

    def clear_adaln(self) -> None:
        self._adaln_outputs.clear()
        self._adaln_bytes = 0
        self._step_adaln_keys.clear()
        self._current_t_emb_rows = None

    def clear(self) -> None:
        self.clear_adaln()
        self._resident_norms.clear()
        self._resident_bf16_linears.clear()
        self.bf16_resident_bytes = 0
        self._eligible_blocks.clear()

    def active_w8a8_modules_for_step(self, step: int, layer_index: int) -> frozenset[str]:
        if not self.w8a8_cfg.enabled or self.w8a8_cfg.is_layer_skipped(step, layer_index):
            return frozenset()
        if self.w8a8_cfg.step_modules is not None:
            return self.w8a8_cfg.step_modules.get(int(step), frozenset())
        if int(step) < self.w8a8_cfg.min_step:
            return frozenset()
        return self.w8a8_cfg.modules

    def is_step_full_w8a8(self, step: int, layer_index: int | None = None) -> bool:
        if not self.w8a8_cfg.enabled:
            return False
        if layer_index is not None and self.w8a8_cfg.is_layer_skipped(step, layer_index):
            return False
        if self.w8a8_cfg.step_modules is not None:
            mods = self.w8a8_cfg.step_modules.get(int(step))
            return bool(mods and VALID_DIT_W8A8_MODULES.issubset(mods))
        return int(step) >= self.w8a8_cfg.min_step and VALID_DIT_W8A8_MODULES.issubset(self.w8a8_cfg.modules)

    def is_block_eligible(self, block: nn.Module) -> bool:
        layer_idx = getattr(block, "layer_index", None)
        if type(layer_idx) is not int or layer_idx < 0:
            return False
        if any(getattr(m, "_diffusion_lora_active_slices", None) for m in block.modules()):
            return False
        cached = self._eligible_blocks.get(layer_idx)
        if cached is not None:
            return cached
        attn = getattr(block, "attn", None)
        if attn is None or getattr(attn, "vdn", None) is not None or getattr(attn, "to_gate_compress", None) is not None:
            self._eligible_blocks[layer_idx] = False
            return False
        if any(True for _ in block.named_buffers()):
            self._eligible_blocks[layer_idx] = False
            return False
        param_names = {name for name, _ in block.named_parameters()}
        ok = set(_BYPASS_TINY_NORM_NAMES).issubset(param_names) and param_names.issubset(_BYPASS_ALLOWED_BLOCK_PARAMS)
        self._eligible_blocks[layer_idx] = ok
        return ok

    def maybe_snapshot_tiny_norms(self, block: nn.Module) -> None:
        if not self.is_block_eligible(block):
            return
        layer_idx = int(getattr(block, "layer_index"))
        params: dict[str, nn.Parameter] | None = None
        if layer_idx not in self._resident_norms:
            params = dict(block.named_parameters())
            snaps: dict[str, torch.Tensor] = {}
            for name in _BYPASS_TINY_NORM_NAMES:
                p = params.get(name)
                if p is None or p.is_meta or p.data.numel() == 0:
                    return
                snaps[name] = p.detach().clone()
            self._resident_norms[layer_idx] = snaps
        self.maybe_snapshot_bf16_linears(block, params=params)

    def maybe_snapshot_bf16_linears(
        self,
        block: nn.Module,
        *,
        params: dict[str, nn.Parameter] | None = None,
    ) -> None:
        target_layers = self.w8a8_cfg.bf16_resident_layers
        if not target_layers or getattr(block, "_h3_w8a8_norms_only", False):
            return
        layer_idx = int(getattr(block, "layer_index", -1))
        if layer_idx not in target_layers or layer_idx in self._resident_bf16_linears:
            return
        if not self.is_block_eligible(block):
            return
        if params is None:
            params = dict(block.named_parameters())
        needed_bytes = 0
        first_dev: torch.device | None = None
        for name in _BYPASS_BF16_LINEAR_NAMES:
            p = params.get(name)
            if p is None or p.is_meta or p.data.numel() == 0:
                return
            needed_bytes += int(p.data.numel()) * int(p.data.element_size())
            if first_dev is None:
                first_dev = p.data.device
        if first_dev is None:
            return
        # Reserve space for the W8A8 INT8 cache budget if it has not filled yet, so BF16 residency
        # never starves the 20 GB INT8 cache on Steps 2-5.
        pending_w8a8_bytes = max(0, int(self.w8a8_cache.max_bytes) - int(self.w8a8_cache.used_bytes))
        if not check_npu_hbm_headroom(
            first_dev,
            needed_bytes + min(pending_w8a8_bytes, int(18.5 * (1024**3)) - int(self.w8a8_cache.used_bytes)),
            min(float(self.w8a8_cfg.hbm_reserve_gib), 2.5),
        ):
            return
        snaps_lin: dict[str, torch.Tensor] = {}
        for name in _BYPASS_BF16_LINEAR_NAMES:
            snaps_lin[name] = params[name].detach().clone()
        self._resident_bf16_linears[layer_idx] = snaps_lin
        self.bf16_resident_bytes += needed_bytes

    def sync_bf16_resident_across_group(self, group: Any | None, device: torch.device) -> None:
        """Intersect ``_resident_bf16_linears`` across all DP/SP ranks using HCCL-safe ``ReduceOp.SUM``."""
        if not (torch.distributed.is_available() and torch.distributed.is_initialized()) or group is None:
            self._bf16_group_synced = True
            return
        world = int(torch.distributed.get_world_size(group))
        if world <= 1:
            self._bf16_group_synced = True
            return
        vec = torch.zeros((self.num_layers,), dtype=torch.int32, device=device)
        for idx in self._resident_bf16_linears:
            if 0 <= idx < self.num_layers:
                vec[idx] = 1
        torch.distributed.all_reduce(vec, op=torch.distributed.ReduceOp.SUM, group=group)
        counts = vec.cpu().tolist()
        for idx in list(self._resident_bf16_linears):
            if idx >= len(counts) or int(counts[idx]) != world:
                dropped = self._resident_bf16_linears.pop(idx)
                self.bf16_resident_bytes -= sum(
                    int(t.numel()) * int(t.element_size()) for t in dropped.values()
                )
        self._bf16_group_synced = True

    def bind_tiny_norms(self, block: nn.Module) -> None:
        layer_idx = int(getattr(block, "layer_index"))
        snaps = self._resident_norms[layer_idx]
        params = dict(block.named_parameters())
        for name, resident in snaps.items():
            params[name].data = resident

    def bind_bypass_weights(self, block: nn.Module) -> bool:
        """Bind resident tiny norms and (on non-full-W8A8 steps) resident BF16 linears.

        Returns True when BF16 resident linears were bound for this forward.
        """
        layer_idx = int(getattr(block, "layer_index"))
        params = dict(block.named_parameters())
        for name, resident in self._resident_norms[layer_idx].items():
            params[name].data = resident
        step = _DENOISE_STEP_IDX.get()
        if step is not None and not self.is_step_full_w8a8(step, layer_index=layer_idx):
            bf16_snaps = self._resident_bf16_linears[layer_idx]
            active_w8 = self.active_w8a8_modules_for_step(step, layer_idx)
            for param_name, mod_name in _BYPASS_LINEAR_TO_MOD_NAME:
                if mod_name not in active_w8:
                    params[param_name].data = bf16_snaps[param_name]
            self.bf16_dlo_blocks_skipped += 1
            return True
        return False

    def record_step_adaln_key(self, step: int, t_emb_rows: int, key_pair: tuple[str, tuple[Any, ...]]) -> None:
        self._current_t_emb_rows = int(t_emb_rows)
        self._step_adaln_keys[(int(step), int(t_emb_rows))] = key_pair

    def get_adaln_output(self, layer_index: int) -> torch.Tensor | None:
        step_key = _ADALN_STEP_KEY.get()
        if step_key is None or torch.is_grad_enabled():
            return None
        digest, num_sig = step_key
        full_key = (int(layer_index), digest, num_sig)
        hit = self._adaln_outputs.get(full_key)
        if hit is not None:
            self._adaln_outputs.move_to_end(full_key)
            self.adaln_hits += 1
            return hit[0]
        self.adaln_misses += 1
        return None

    def put_adaln_output(self, layer_index: int, value: torch.Tensor) -> None:
        step_key = _ADALN_STEP_KEY.get()
        if step_key is None or torch.is_grad_enabled() or self.max_adaln_bytes <= 0:
            return
        digest, num_sig = step_key
        full_key = (int(layer_index), digest, num_sig)
        if full_key in self._adaln_outputs:
            self._adaln_outputs.move_to_end(full_key)
            return
        entry_bytes = value.numel() * value.element_size()
        if entry_bytes > self.max_adaln_bytes:
            return
        while self._adaln_bytes + entry_bytes > self.max_adaln_bytes and self._adaln_outputs:
            _, (_, old_bytes) = self._adaln_outputs.popitem(last=False)
            self._adaln_bytes -= old_bytes
        self._adaln_outputs[full_key] = (value.detach().clone(), entry_bytes)
        self._adaln_bytes += entry_bytes

    def _has_step_weights_ready(self, step: int, layer_idx: int) -> bool:
        if layer_idx not in self._resident_norms:
            return False
        if self.is_step_full_w8a8(step, layer_index=layer_idx):
            return self.w8a8_cache.has_all_modules(layer_idx)
        # Non-full-W8A8 step (e.g. Step 0 BF16, Step 1 BF16 protected block, or partial MLP-only W8A8):
        if _W8A8_IS_DUMMY_RUN.get() or not self._bf16_group_synced:
            return False
        if layer_idx not in self._resident_bf16_linears:
            return False
        active_w8 = self.active_w8a8_modules_for_step(step, layer_idx)
        if active_w8 and not all(self.w8a8_cache.has_entry(layer_idx, mod) for mod in active_w8):
            return False
        return True

    def can_bypass_module(self, block: nn.Module) -> bool:
        if torch.is_grad_enabled() or torch.compiler.is_compiling():
            return False
        if _W8A8_IS_DUMMY_RUN.get() and bool(self.w8a8_cfg.smooth_alpha):
            return False
        step = _DENOISE_STEP_IDX.get()
        step_key = _ADALN_STEP_KEY.get()
        if step is None or step_key is None:
            return False
        if not self.is_block_eligible(block):
            return False
        layer_idx = int(getattr(block, "layer_index"))
        if not self._has_step_weights_ready(step, layer_idx):
            return False
        digest, num_sig = step_key
        return (layer_idx, digest, num_sig) in self._adaln_outputs

    def can_skip_prefetch_for_next(self, cur_block: nn.Module, next_block: nn.Module) -> bool:
        if torch.is_grad_enabled() or torch.compiler.is_compiling():
            return False
        if _W8A8_IS_DUMMY_RUN.get() and bool(self.w8a8_cfg.smooth_alpha):
            return False
        step = _DENOISE_STEP_IDX.get()
        cur_idx = getattr(cur_block, "layer_index", None)
        next_idx = getattr(next_block, "layer_index", None)
        if step is None or type(cur_idx) is not int or type(next_idx) is not int:
            return False
        if next_idx > cur_idx:
            return self.can_bypass_module(next_block)
        if next_idx == 0:
            next_step = (step + 1) % self.num_steps
            if not self.is_block_eligible(next_block) or not self._has_step_weights_ready(next_step, 0):
                return False
            cur_rows = self._current_t_emb_rows
            if cur_rows is None:
                return False
            next_key = self._step_adaln_keys.get((next_step, cur_rows))
            if next_key is None:
                return False
            digest, num_sig = next_key
            return (0, digest, num_sig) in self._adaln_outputs
        return False


def get_active_w8a8_dlo_bypass() -> W8A8DloBypassController | None:
    return _W8A8_DLO_BYPASS.get()


@contextmanager
def npu_bind_adaln_step_key(t_emb: torch.Tensor, precomputed_digest: str | None = None) -> Iterator[None]:
    """Bind exact timestep-embedding digest once per DiT step for DLO-safe AdaLN memoization."""
    bypass = _W8A8_DLO_BYPASS.get()
    if bypass is None or torch.is_grad_enabled() or torch.compiler.is_compiling():
        yield
        return
    digest = precomputed_digest
    if digest is None:
        from vllm_omni.diffusion.cache.exact_projection_cache import tensor_digest

        digest = tensor_digest(t_emb)
    dev_type = t_emb.device.type
    num_sig = (
        str(t_emb.device),
        torch.is_autocast_enabled(dev_type),
        torch.get_autocast_dtype(dev_type),
    )
    key_pair = (digest, num_sig)
    step = _DENOISE_STEP_IDX.get()
    if step is not None:
        t_emb_rows = int(t_emb.shape[0]) if t_emb.ndim >= 1 else 1
        bypass.record_step_adaln_key(step, t_emb_rows, key_pair)
    tok = _ADALN_STEP_KEY.set(key_pair)
    try:
        yield
    finally:
        _ADALN_STEP_KEY.reset(tok)


def w8a8_dynamic_linear_cpu_ref(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Exact symmetric per-token / per-channel dynamic W8A8 reference matching aclnnDynamicQuant."""
    orig_shape = x.shape
    in_features = int(orig_shape[-1])
    x_2d = x.reshape(-1, in_features).float()
    x_amax = x_2d.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    x_scale = (x_amax / 127.0).squeeze(-1)  # [M] float32
    x_q = torch.clamp(torch.round(x_2d / x_scale.unsqueeze(-1)), -128.0, 127.0).to(torch.int8)

    w_2d = weight.float()
    w_amax = w_2d.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    w_scale = (w_amax / 127.0).squeeze(-1)  # [N] float32
    w_q = torch.clamp(torch.round(w_2d / w_scale.unsqueeze(-1)), -128.0, 127.0).to(torch.int8)

    # Exact integer dot product followed by FP32 scale multiply and target cast.
    acc_f32 = torch.matmul(x_q.to(torch.float32), w_q.t().to(torch.float32))
    out_2d = (acc_f32 * (x_scale[:, None] * w_scale[None, :])).to(x.dtype)
    return out_2d.reshape(*orig_shape[:-1], int(weight.shape[0]))


def is_w8a8_step_active() -> bool:
    cfg = _W8A8_ACTIVE_CFG.get()
    step = _DENOISE_STEP_IDX.get()
    if cfg is None or not cfg.enabled or step is None:
        return False
    if cfg.step_modules is not None:
        return bool(cfg.step_modules.get(step))
    return step >= cfg.min_step


def is_w8a8_active_for(module_name: str, layer_index: int | None) -> bool:
    if layer_index is None:
        return False
    cfg = _W8A8_ACTIVE_CFG.get()
    step = _DENOISE_STEP_IDX.get()
    if cfg is None or not cfg.enabled or step is None:
        return False
    if cfg.is_layer_skipped(step, layer_index):
        return False
    if cfg.step_modules is not None:
        mods = cfg.step_modules.get(step)
        return bool(mods and module_name in mods)
    if step < cfg.min_step:
        return False
    return module_name in cfg.modules


def _run_npu_w8a8_matmul_prequant(
    torch_npu_mod: Any,
    x_int8: torch.Tensor,
    x_scale: torch.Tensor,
    w_int8_kn: torch.Tensor,
    w_scale_fp32: torch.Tensor,
    output_dtype: torch.dtype,
    cache_store: W8A8WeightCache | None,
    layer_index: int | None,
    module_name: str,
) -> torch.Tensor:
    x_scale_fp32 = x_scale.reshape(-1)
    if x_scale_fp32.dtype != torch.float32:
        x_scale_fp32 = x_scale_fp32.to(torch.float32)
    try:
        return torch_npu_mod.npu_quant_matmul(
            x_int8,
            w_int8_kn,
            w_scale_fp32,
            offset=None,
            pertoken_scale=x_scale_fp32,
            bias=None,
            output_dtype=output_dtype,
        )
    except Exception:
        if cache_store is not None and cache_store.use_nz and not cache_store._nz_disabled:
            cache_store.demote_all_nz_to_nd()
            re_cached = (
                cache_store.get_cached(layer_index=layer_index, module_name=module_name)
                if layer_index is not None
                else None
            )
            if re_cached is not None:
                return torch_npu_mod.npu_quant_matmul(
                    x_int8,
                    re_cached[0],
                    re_cached[1],
                    offset=None,
                    pertoken_scale=x_scale_fp32,
                    bias=None,
                    output_dtype=output_dtype,
                )
        raise


def _run_npu_w8a8_matmul(
    torch_npu_mod: Any,
    x_2d: torch.Tensor,
    w_int8_kn: torch.Tensor,
    w_scale_fp32: torch.Tensor,
    inv_s: torch.Tensor | None,
    cache_store: W8A8WeightCache | None,
    layer_index: int | None,
    module_name: str,
) -> torch.Tensor:
    if inv_s is not None:
        x_int8, x_scale = torch_npu_mod.npu_dynamic_quant(x_2d, smooth_scales=inv_s)
    else:
        x_int8, x_scale = torch_npu_mod.npu_dynamic_quant(x_2d)
    return _run_npu_w8a8_matmul_prequant(
        torch_npu_mod,
        x_int8,
        x_scale,
        w_int8_kn,
        w_scale_fp32,
        x_2d.dtype,
        cache_store,
        layer_index,
        module_name,
    )


def get_w8a8_fused_quant_spec(
    linear_mod: nn.Module,
    *,
    layer_index: int | None,
    module_name: str,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, tuple[int, int]] | None:
    """Return warm ``(w_int8_kn, w_scale_fp32, inv_s, shape_2d)`` if fused mod/SwiGLU+quant is eligible.

    Stays disabled during startup ``is_dummy_run`` calibration so online SmoothQuant
    continues to observe exact BF16 activation statistics.
    """
    if layer_index is None or _W8A8_IS_DUMMY_RUN.get() or torch.is_grad_enabled():
        return None
    cfg = _W8A8_ACTIVE_CFG.get()
    if cfg is None or not cfg.enabled or not cfg.fuse_quant:
        return None
    if not is_w8a8_active_for(module_name, layer_index):
        return None
    if getattr(linear_mod, "bias", None) is not None:
        return None
    if dtype not in (torch.bfloat16, torch.float16):
        return None
    use_npu = device.type == "npu" or os.environ.get("VLLM_OMNI_TEST_FORCE_NPU_W8A8") == "1"
    if not use_npu:
        return None
    cache_store = _W8A8_CACHE_STORE.get()
    if cache_store is None or cache_store.max_bytes <= 0:
        return None
    cached = cache_store.peek_cached(layer_index=layer_index, module_name=module_name)
    if cached is None:
        return None
    w_int8_kn, w_scale_fp32, inv_s, shape_2d, orig_dtype, dev_str = cached
    if dtype != orig_dtype or str(device) != dev_str:
        return None
    return w_int8_kn, w_scale_fp32, inv_s, shape_2d


def run_dit_linear_w8a8_prequant(
    linear_mod: nn.Module,
    x_int8: torch.Tensor,
    x_scale: torch.Tensor,
    *,
    orig_shape: tuple[int, ...],
    layer_index: int,
    module_name: str,
    output_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run cached W8A8 ``npu_quant_matmul`` directly on pre-quantized ``(x_int8, x_scale)``."""
    import torch_npu

    cache_store = _W8A8_CACHE_STORE.get()
    assert cache_store is not None
    cached = cache_store.get_cached(layer_index=layer_index, module_name=module_name)
    if cached is None:
        raise RuntimeError(f"Expected warm W8A8 cache entry for layer={layer_index} module={module_name}")
    w_int8_kn, w_scale_fp32, _inv_s, shape_2d, _orig_dtype, _dev_str = cached
    x_i8_2d = x_int8.reshape(-1, shape_2d[1])
    if not x_i8_2d.is_contiguous():
        x_i8_2d = x_i8_2d.contiguous()
    out_2d = _run_npu_w8a8_matmul_prequant(
        torch_npu,
        x_i8_2d,
        x_scale,
        w_int8_kn,
        w_scale_fp32,
        output_dtype,
        cache_store,
        layer_index,
        module_name,
    )
    out = out_2d.reshape(*orig_shape[:-1], shape_2d[0])
    tp_size = int(getattr(linear_mod, "tp_size", 1))
    if tp_size > 1 and getattr(linear_mod, "reduce_results", False):
        from vllm.distributed import tensor_model_parallel_all_reduce

        out = tensor_model_parallel_all_reduce(out)
    return out, None


def run_dit_linear_maybe_w8a8(
    linear_mod: nn.Module,
    x: torch.Tensor,
    *,
    layer_index: int | None,
    module_name: str,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Dispatch an eligible DiT block linear through Ascend dynamic W8A8 on late steps."""
    if not is_w8a8_active_for(module_name, layer_index):
        res = linear_mod(x)
        return res if isinstance(res, tuple) else (res, None)

    bias = getattr(linear_mod, "bias", None)
    use_npu = x.device.type == "npu" or os.environ.get("VLLM_OMNI_TEST_FORCE_NPU_W8A8") == "1"
    cache_store = _W8A8_CACHE_STORE.get()
    cfg = _W8A8_ACTIVE_CFG.get()
    tp_size = int(getattr(linear_mod, "tp_size", 1))
    alpha = cfg.alpha_for(module_name) if (cfg is not None and tp_size == 1) else 0.0

    # Online SmoothQuant multi-step calibration during startup dummy_run (zero benchmark prompt touch).
    if (
        use_npu
        and bias is None
        and layer_index is not None
        and alpha > 0.0
        and cache_store is not None
        and cache_store.max_bytes > 0
        and _W8A8_IS_DUMMY_RUN.get()
        and not cache_store.has_entry(layer_index, module_name)
        and x.dtype in (torch.bfloat16, torch.float16)
    ):
        step = _DENOISE_STEP_IDX.get()
        last_step = cfg.last_active_step_for(module_name) if cfg is not None else None
        x_2d_obs = x.reshape(-1, int(x.shape[-1]))
        cache_store.observe_act_amax(layer_index, module_name, x_2d_obs)
        if step is not None and last_step is not None and step < last_step:
            res = linear_mod(x)
            return res if isinstance(res, tuple) else (res, None)

    # Fast cache-hit path: supports DLO-bypassed blocks whose BF16 weight is a 0-byte placeholder.
    if (
        use_npu
        and bias is None
        and layer_index is not None
        and cache_store is not None
        and cache_store.max_bytes > 0
        and x.dtype in (torch.bfloat16, torch.float16)
    ):
        cached = cache_store.get_cached(layer_index=layer_index, module_name=module_name)
        if cached is not None:
            w_int8_kn, w_scale_fp32, inv_s, shape_2d, orig_dtype, dev_str = cached
            if (
                int(x.shape[-1]) == shape_2d[1]
                and x.dtype == orig_dtype
                and str(x.device) == dev_str
            ):
                import torch_npu

                orig_shape = x.shape
                x_2d = x.reshape(-1, int(orig_shape[-1]))
                if not x_2d.is_contiguous():
                    x_2d = x_2d.contiguous()
                out_2d = _run_npu_w8a8_matmul(
                    torch_npu, x_2d, w_int8_kn, w_scale_fp32, inv_s, cache_store, layer_index, module_name
                )
                out = out_2d.reshape(*orig_shape[:-1], shape_2d[0])
                if tp_size > 1 and getattr(linear_mod, "reduce_results", False):
                    from vllm.distributed import tensor_model_parallel_all_reduce

                    out = tensor_model_parallel_all_reduce(out)
                return out, None

    weight = getattr(linear_mod, "weight", None)
    if (
        weight is None
        or bias is not None
        or weight.ndim != 2
        or weight.dtype not in (torch.bfloat16, torch.float16)
        or x.dtype != weight.dtype
        or int(x.shape[-1]) != int(weight.shape[1])
    ):
        res = linear_mod(x)
        return res if isinstance(res, tuple) else (res, None)

    if use_npu:
        import torch_npu

        orig_shape = x.shape
        x_2d = x.reshape(-1, int(orig_shape[-1]))
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()

        assert layer_index is not None
        if cache_store is not None and cache_store.max_bytes > 0:
            w_int8_kn, w_scale_fp32, inv_s = cache_store.get_or_quantize_entry(
                layer_index=layer_index,
                module_name=module_name,
                weight=weight,
                quantize_fn=torch_npu.npu_dynamic_quant,
                x_2d=x_2d if alpha > 0.0 else None,
                smooth_alpha=alpha,
            )
        else:
            w_contig = weight if weight.is_contiguous() else weight.contiguous()
            w_int8_nk, w_scale = torch_npu.npu_dynamic_quant(w_contig)
            w_int8_kn = w_int8_nk.t().contiguous()
            w_scale_fp32 = w_scale.reshape(-1)
            if w_scale_fp32.dtype != torch.float32:
                w_scale_fp32 = w_scale_fp32.to(torch.float32)
            inv_s = None

        out_2d = _run_npu_w8a8_matmul(
            torch_npu, x_2d, w_int8_kn, w_scale_fp32, inv_s, cache_store, layer_index, module_name
        )
        out = out_2d.reshape(*orig_shape[:-1], int(weight.shape[0]))
    elif x.device.type == "cpu" and os.environ.get("VLLM_OMNI_CPU_SIMULATE_W8A8") == "1":
        out = w8a8_dynamic_linear_cpu_ref(x, weight)
    else:
        res = linear_mod(x)
        return res if isinstance(res, tuple) else (res, None)

    if tp_size > 1 and getattr(linear_mod, "reduce_results", False):
        from vllm.distributed import tensor_model_parallel_all_reduce

        out = tensor_model_parallel_all_reduce(out)
    return out, None


# ---------------------------------------------------------------------------
# 2. DiT 2-Slot Intra-Block Pure-Compute Static Subgraph (NPUGraph)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DiTSubblockGraphConfig:
    enabled: bool = False
    mode: str = "dual"
    max_graphs: int = 16
    streamed_slots_only: bool = True

    @classmethod
    def from_additional_config(cls, additional: Mapping[str, Any] | None) -> DiTSubblockGraphConfig:
        cfg = additional or {}
        enabled = cfg.get("npu_dit_subblock_graph", False)
        if type(enabled) is not bool:
            raise ValueError("npu_dit_subblock_graph must be a bool")
        mode = cfg.get("npu_dit_subblock_graph_mode", "dual")
        if not isinstance(mode, str) or mode not in ("dual", "mlp_only", "pure_mlp"):
            raise ValueError("npu_dit_subblock_graph_mode must be 'dual', 'mlp_only', or 'pure_mlp'")
        max_graphs = cfg.get("npu_dit_subblock_max_graphs", 16)
        if type(max_graphs) is not int or not 2 <= max_graphs <= 128:
            raise ValueError("npu_dit_subblock_max_graphs must be an integer in [2, 128]")
        streamed_only = cfg.get("npu_dit_subblock_streamed_only", True)
        if type(streamed_only) is not bool:
            raise ValueError("npu_dit_subblock_streamed_only must be a bool")
        return cls(
            enabled=enabled,
            mode=mode,
            max_graphs=max_graphs,
            streamed_slots_only=streamed_only,
        )


@dataclass
class _CapturedSubblockEntry:
    graph: Any
    static_inputs: tuple[torch.Tensor, ...]
    static_outputs: tuple[torch.Tensor, ...]


class DiT2SlotSubblockGraphRunner:
    """Capture & replay pure-compute DiT sub-blocks keyed by DLO slot weight pointers.

    * Never captures Ulysses ``AllToAll``, varlen FlashAttention, or DLO
      ``AllGather`` / ``prefetch_layer`` hooks.
    * Uses a dedicated side ``torch.npu.Stream`` for capture (syncing only
      with ``current_stream``, never blocking DLO's background ``comm_stream``).
    * Shares static input staging buffers across slots of identical tensor
      signature so 2-slot DLO incurs only 1× input staging footprint.
    * Gracefully degrades to eager execution per-operation on capture failure.
    """

    def __init__(self, cfg: DiTSubblockGraphConfig) -> None:
        self.cfg = cfg
        self._graphs: dict[tuple[Any, ...], _CapturedSubblockEntry] = {}
        self._shared_inputs: dict[tuple[Any, ...], tuple[torch.Tensor, ...]] = {}
        self._disabled_ops: set[str] = set()
        self._seen_slot_ptrs: dict[str, set[tuple[int, ...]]] = {}
        self._graph_pool: object | None = None
        self.captures = 0
        self.hits = 0
        self.eager_fallbacks = 0

    @staticmethod
    def is_npu_graph_supported() -> bool:
        npu = getattr(torch, "npu", None)
        return npu is not None and all(
            hasattr(npu, attr) for attr in ("NPUGraph", "Stream", "graph", "stream", "current_stream")
        )

    @staticmethod
    def _is_capturing() -> bool:
        npu = getattr(torch, "npu", None)
        fn = getattr(npu, "is_current_stream_capturing", None)
        if not callable(fn):
            return False
        try:
            return bool(fn())
        except Exception:
            return False

    def run_subgraph(
        self,
        op_name: str,
        *,
        weight_ptrs: tuple[int, ...],
        inputs: tuple[torch.Tensor, ...],
        constants: tuple[Any, ...],
        is_resident_block: bool,
        compute: Callable[..., tuple[torch.Tensor, ...]],
    ) -> tuple[torch.Tensor, ...]:
        force_test_graph = os.environ.get("VLLM_OMNI_TEST_FORCE_NPU_SUBBLOCK_GRAPH") == "1"
        if (
            not self.cfg.enabled
            or op_name in self._disabled_ops
            or (self.cfg.mode == "mlp_only" and op_name not in ("post_attn_mlp", "pure_mlp"))
            or (self.cfg.mode == "pure_mlp" and op_name != "pure_mlp")
            or (self.cfg.streamed_slots_only and is_resident_block)
            or is_w8a8_step_active()
            or torch.is_grad_enabled()
            or not inputs
            or (not force_test_graph and any(t.device.type != "npu" for t in inputs))
            or not self.is_npu_graph_supported()
            or self._is_capturing()
        ):
            return compute(*inputs)

        if os.environ.get("TASK_QUEUE_ENABLE") == "2" or os.environ.get("ASCEND_LAUNCH_BLOCKING") == "1":
            self._disabled_ops.add(op_name)
            self.eager_fallbacks += 1
            return compute(*inputs)

        in_sig = tuple((tuple(t.shape), str(t.dtype), tuple(t.stride()), str(t.device)) for t in inputs)
        full_key = (op_name, weight_ptrs, constants, in_sig)
        entry = self._graphs.get(full_key)
        if entry is not None:
            self.hits += 1
            for s_in, cur_in in zip(entry.static_inputs, inputs, strict=True):
                s_in.copy_(cur_in)
            entry.graph.replay()
            return tuple(out.clone() for out in entry.static_outputs)

        # Bound distinct weight-pointer sets to 2 DLO slots when streamed_slots_only=True.
        slot_set = self._seen_slot_ptrs.setdefault(op_name, set())
        if self.cfg.streamed_slots_only and weight_ptrs not in slot_set and len(slot_set) >= 2:
            self.eager_fallbacks += 1
            return compute(*inputs)

        if len(self._graphs) >= self.cfg.max_graphs:
            self.eager_fallbacks += 1
            return compute(*inputs)

        # Warm eager execution first (primes allocator, CANN op workspaces & Triton caches).
        eager_out = compute(*inputs)
        try:
            npu = torch.npu
            device = inputs[0].device
            shared_key = (op_name, constants, in_sig)
            static_inputs = self._shared_inputs.get(shared_key)
            if static_inputs is None:
                static_inputs = tuple(t.detach().clone() for t in inputs)
                for s_t in static_inputs:
                    try:
                        s_t._h3_disable_cos_sin_attr_cache = True  # type: ignore[attr-defined]
                    except AttributeError:
                        pass
                self._shared_inputs[shared_key] = static_inputs
            else:
                for s_in, cur_in in zip(static_inputs, inputs, strict=True):
                    s_in.copy_(cur_in)

            if self._graph_pool is None:
                try:
                    from vllm.platforms import current_platform

                    self._graph_pool = current_platform.get_global_graph_pool()
                except Exception:
                    self._graph_pool = None

            cur_stream = npu.current_stream(device)
            cap_stream = npu.Stream(device=device)
            cap_stream.wait_stream(cur_stream)
            with npu.stream(cap_stream):
                _ = compute(*static_inputs)
            cur_stream.wait_stream(cap_stream)

            graph = npu.NPUGraph()
            graph_kwargs: dict[str, Any] = {"stream": cap_stream}
            if self._graph_pool is not None:
                graph_kwargs["pool"] = self._graph_pool
            with npu.graph(graph, **graph_kwargs):
                static_outputs = compute(*static_inputs)
            cur_stream.wait_stream(cap_stream)

            slot_set.add(weight_ptrs)
            self._graphs[full_key] = _CapturedSubblockEntry(
                graph=graph,
                static_inputs=static_inputs,
                static_outputs=static_outputs,
            )
            self.captures += 1
        except Exception:
            # Never crash serving if a kernel refuses stream capture; fall back cleanly.
            self._disabled_ops.add(op_name)
            self.eager_fallbacks += 1
        return eager_out


# ---------------------------------------------------------------------------
# 3. Permanent HBM Residency for Leading N=18..23 DiT Blocks & Memory Guards
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResidentDiTConfig:
    resident_blocks: int = 0
    hbm_reserve_gib: float = 4.2
    offload_text_encoder_visual: bool = False

    @classmethod
    def from_additional_config(cls, additional: Mapping[str, Any] | None) -> ResidentDiTConfig:
        cfg = additional or {}
        n_blocks = cfg.get("npu_resident_dit_blocks", 0)
        if type(n_blocks) is not int or not 0 <= n_blocks <= MAX_SAFE_RESIDENT_DIT_BLOCKS:
            raise ValueError(
                f"npu_resident_dit_blocks must be an integer in [0, {MAX_SAFE_RESIDENT_DIT_BLOCKS}] "
                "(bounded to keep single-die peak HBM < 60.9 GiB)"
            )
        reserve_gib = cfg.get("npu_resident_hbm_reserve_gib", 4.2)
        if type(reserve_gib) is bool or not isinstance(reserve_gib, (int, float)) or not 1.0 <= float(reserve_gib) <= 30.0:
            raise ValueError("npu_resident_hbm_reserve_gib must be a float in [1.0, 30.0]")
        has_visual = "npu_offload_text_encoder_visual" in cfg
        has_vision = "npu_offload_text_encoder_vision" in cfg
        if has_visual and has_vision and cfg["npu_offload_text_encoder_visual"] != cfg["npu_offload_text_encoder_vision"]:
            raise ValueError("Conflicting npu_offload_text_encoder_visual and npu_offload_text_encoder_vision values")
        offload_vis = cfg.get("npu_offload_text_encoder_visual", cfg.get("npu_offload_text_encoder_vision", False))
        if type(offload_vis) is not bool:
            raise ValueError("npu_offload_text_encoder_visual must be a bool")
        # Static worst-case single-die HBM guard for 2-die A3 (base 32.47 GiB + N * 1.2024 GiB <= 60.90 GiB):
        est_base_gib = 31.52 if offload_vis else 32.47
        est_peak_gib = est_base_gib + n_blocks * 1.2025
        if est_peak_gib > 60.85:
            raise ValueError(
                f"npu_resident_dit_blocks={n_blocks} with npu_offload_text_encoder_visual={offload_vis} "
                f"estimates {est_peak_gib:.2f} GiB/die (> 60.85 GiB safe ceiling); "
                "enable npu_offload_text_encoder_visual=true or reduce npu_resident_dit_blocks <= 22"
            )
        return cls(
            resident_blocks=n_blocks,
            hbm_reserve_gib=float(reserve_gib),
            offload_text_encoder_visual=offload_vis,
        )


def read_host_memory_usage_bytes() -> int | None:
    """Read container cgroup v2/v1 anonymous memory usage (or process RSS fallback)."""
    for cg_path in (
        Path("/sys/fs/cgroup/memory.current"),
        Path("/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    ):
        try:
            if cg_path.is_file():
                val = int(cg_path.read_text(encoding="utf-8").strip())
                if 0 < val < (1 << 50):
                    return val
        except Exception:
            pass
    return None


def check_npu_hbm_headroom(device: torch.device, required_bytes: int, reserve_gib: float = 4.2) -> bool:
    """Verify sufficient free NPU HBM remains above ``reserve_gib`` (< 60.9 GiB/die)."""
    reserve_bytes = int(reserve_gib * (1024**3))
    if device.type != "npu":
        return True
    npu = getattr(torch, "npu", None)
    mem_get_info = getattr(npu, "mem_get_info", None)
    if not callable(mem_get_info):
        return True
    try:
        free_bytes, total_bytes = mem_get_info(device)
        used_after = (int(total_bytes) - int(free_bytes)) + int(required_bytes)
        if int(free_bytes) - int(required_bytes) < reserve_bytes:
            return False
        if used_after > A3_USABLE_HBM_BYTES:
            return False
        return True
    except Exception:
        return True


def check_host_ram_headroom(extra_host_bytes: int = 0) -> bool:
    """Ensure container host memory stays strictly below 128 GiB minus safety reserve."""
    used = read_host_memory_usage_bytes()
    if used is None:
        return True
    return (used + int(extra_host_bytes)) <= (A3_HOST_CGROUP_CEILING_BYTES - DEFAULT_HOST_RAM_RESERVE_BYTES)


def materialize_permanent_resident_dit_blocks(
    blocks: Sequence[nn.Module],
    *,
    requested_count: int,
    device: torch.device,
    mmap_transforms_by_tensor_id: dict[int, Any] | None,
    hbm_reserve_gib: float = 4.2,
    dp_group: Any | None = None,
    dp_size: int = 1,
) -> tuple[list[nn.Module], list[nn.Module]]:
    """Pin leading ``blocks[0..K-1]`` permanently onto NPU, returning ``(resident, streaming)``.

    Applies deferred ``_mmap_transforms_by_tensor_id`` (e.g. ``_reorder_grouped_qkv_to_qkv``)
    directly before moving each block to ``device`` so resident blocks never
    allocate duplicate host pinned shards and preserve exact QKV channel order.
    Synchronizes ``K`` via ``ReduceOp.MIN`` across ``dp_group`` when ``dp_size > 1``
    so asymmetric per-die CANN carve-outs never cause mismatched AllGather rings.
    """
    total = len(blocks)
    if requested_count <= 0 or total == 0:
        return [], list(blocks)

    target_k = min(int(requested_count), total)
    # Never leave a single streaming block (DLO circular ring requires 0 or >= 2 blocks).
    if total - target_k == 1:
        target_k = max(0, total - 2)

    # Pre-synchronize HBM-admissible block count across DP/SP AllGather ranks if NPU mem_get_info is available.
    if device.type == "npu":
        npu = getattr(torch, "npu", None)
        mem_get_info = getattr(npu, "mem_get_info", None)
        if callable(mem_get_info):
            try:
                free_b, total_b = mem_get_info(device)
                reserve_b = int(hbm_reserve_gib * (1024**3))
                usable_ceiling_budget = A3_USABLE_HBM_BYTES - (int(total_b) - int(free_b))
                avail_b = max(0, min(int(free_b) - reserve_b, usable_ceiling_budget))
                acc_b = 0
                admissible_k = 0
                for idx in range(target_k):
                    blk_b = sum(
                        int(t.numel()) * int(t.element_size())
                        for t in chain(blocks[idx].parameters(), blocks[idx].buffers())
                        if not getattr(t, "is_meta", False)
                    )
                    if acc_b + blk_b > avail_b:
                        break
                    acc_b += blk_b
                    admissible_k = idx + 1
                target_k = min(target_k, admissible_k)
            except Exception:
                pass

    if dp_size > 1 and dp_group is not None and torch.distributed.is_initialized():
        k_tensor = torch.tensor([target_k], dtype=torch.int64, device=device)
        torch.distributed.all_reduce(k_tensor, op=torch.distributed.ReduceOp.MIN, group=dp_group)
        target_k = int(k_tensor.item())

    if total - target_k == 1:
        target_k = max(0, total - 2)

    transforms = mmap_transforms_by_tensor_id if mmap_transforms_by_tensor_id is not None else {}
    resident: list[nn.Module] = []

    for idx in range(target_k):
        if total - (idx + 1) == 1 and target_k < total:
            break
        block = blocks[idx]
        block_bytes = sum(
            int(t.numel()) * int(t.element_size())
            for t in chain(block.parameters(), block.buffers())
            if not getattr(t, "is_meta", False)
        )
        if not check_npu_hbm_headroom(device, block_bytes, hbm_reserve_gib) or not check_host_ram_headroom(0):
            break

        if transforms:
            for sub in block.modules():
                for p_name, param in list(sub._parameters.items()):
                    if param is not None and id(param) in transforms:
                        xform = transforms.pop(id(param))
                        sub._parameters[p_name] = torch.nn.Parameter(
                            xform(param.data), requires_grad=param.requires_grad
                        )
                for b_name, buf in list(sub._buffers.items()):
                    if buf is not None and id(buf) in transforms:
                        xform = transforms.pop(id(buf))
                        sub._buffers[b_name] = xform(buf)

        block.to(device)
        block._npu_permanently_resident = True  # type: ignore[attr-defined]
        resident.append(block)

    if dp_size > 1 and dp_group is not None and torch.distributed.is_initialized():
        fin_tensor = torch.tensor([len(resident)], dtype=torch.int64, device=device)
        torch.distributed.all_reduce(fin_tensor, op=torch.distributed.ReduceOp.MIN, group=dp_group)
        agreed_k = int(fin_tensor.item())
        if total - agreed_k == 1 and agreed_k > 0:
            agreed_k -= 1
        while len(resident) > agreed_k:
            demoted = resident.pop()
            demoted._npu_permanently_resident = False  # type: ignore[attr-defined]
            demoted.to("cpu")

    # Final guard: if dynamic HBM stop happened to leave len(blocks) - len(resident) == 1,
    # demote the last resident block back to CPU so the streaming ring has >= 2 blocks.
    if total - len(resident) == 1 and resident:
        demoted = resident.pop()
        demoted._npu_permanently_resident = False  # type: ignore[attr-defined]
        demoted.to("cpu")

    streaming = list(blocks[len(resident) :])
    return resident, streaming


# ---------------------------------------------------------------------------
# 4. Single-Segment Exact npu_fusion_attention + Layer-Granular Hybrid Attention
# ---------------------------------------------------------------------------


def _parse_layer_selector(spec: Any, *, num_layers: int) -> frozenset[int]:
    if spec is None:
        return frozenset()
    if isinstance(spec, str):
        text = spec.strip().lower()
        if not text or text == "none":
            return frozenset()
        if text == "all":
            return frozenset(range(num_layers))
        out: set[int] = set()
        for part in text.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                lo_s, hi_s = part.split("-", 1)
                lo, hi = int(lo_s.strip()), int(hi_s.strip())
                if lo > hi or lo < 0 or hi >= num_layers:
                    raise ValueError(f"Layer range {part!r} out of bounds [0, {num_layers - 1}]")
                out.update(range(lo, hi + 1))
            else:
                idx = int(part)
                if not 0 <= idx < num_layers:
                    raise ValueError(f"Layer index {idx} out of bounds [0, {num_layers - 1}]")
                out.add(idx)
        return frozenset(out)
    if isinstance(spec, Sequence):
        out_seq: set[int] = set()
        for item in spec:
            if type(item) is not int or not 0 <= item < num_layers:
                raise ValueError(f"Layer index {item!r} must be an int in [0, {num_layers - 1}]")
            out_seq.add(item)
        return frozenset(out_seq)
    raise ValueError("Layer selector must be 'all', 'none', CSV/range string (e.g. '0-5,44-49'), or list of ints")


def parse_hybrid_exact_layers(
    raw: Any,
    *,
    num_steps: int = 6,
    num_layers: int = 50,
) -> dict[int, frozenset[int]]:
    """Parse ``npu_hybrid_exact_layers`` into ``{step_idx: frozenset(exact_layer_indices)}``."""
    if raw is None:
        return {}
    if isinstance(raw, (str, Sequence)) and not isinstance(raw, Mapping):
        layers = _parse_layer_selector(raw, num_layers=num_layers)
        return {step: layers for step in range(num_steps)} if layers else {}
    if not isinstance(raw, Mapping):
        raise ValueError("npu_hybrid_exact_layers must be a mapping {step: layers}, list of ints, or range string")

    default_layers: frozenset[int] | None = None
    schedule: dict[int, frozenset[int]] = {}
    for raw_step, layer_spec in raw.items():
        key = str(raw_step).strip()
        layers = _parse_layer_selector(layer_spec, num_layers=num_layers)
        if key == "*":
            default_layers = layers
            continue
        if "-" in key:
            lo_s, hi_s = key.split("-", 1)
            lo, hi = int(lo_s.strip()), int(hi_s.strip())
            if lo > hi or lo < 0 or hi >= num_steps:
                raise ValueError(f"Step range {key!r} out of bounds [0, {num_steps - 1}]")
            for step in range(lo, hi + 1):
                schedule[step] = layers
        else:
            step = int(key)
            if not 0 <= step < num_steps:
                raise ValueError(f"Step index {step} out of bounds [0, {num_steps - 1}]")
            schedule[step] = layers

    if default_layers is not None:
        for step in range(num_steps):
            schedule.setdefault(step, default_layers)
    return {step: lset for step, lset in schedule.items() if lset}


@dataclass(frozen=True)
class HybridExactAttentionConfig:
    single_seg_exact_fa: bool = False
    single_seg_inner_precise: int = 0
    step_exact_layers: dict[int, frozenset[int]] | None = None

    @classmethod
    def from_additional_config(
        cls,
        additional: Mapping[str, Any] | None,
        *,
        num_steps: int = 6,
        num_layers: int = 50,
    ) -> HybridExactAttentionConfig:
        cfg = additional or {}
        single_seg = cfg.get("npu_exact_single_seg_fa", False)
        if type(single_seg) is not bool:
            raise ValueError("npu_exact_single_seg_fa must be a bool")
        inner_precise = cfg.get("npu_exact_single_seg_inner_precise", 0)
        if type(inner_precise) is not int or inner_precise not in (0, 1):
            raise ValueError("npu_exact_single_seg_inner_precise must be 0 or 1")
        schedule = parse_hybrid_exact_layers(
            cfg.get("npu_hybrid_exact_layers"),
            num_steps=num_steps,
            num_layers=num_layers,
        )
        return cls(
            single_seg_exact_fa=single_seg,
            single_seg_inner_precise=inner_precise,
            step_exact_layers=schedule or None,
        )


def is_single_seg_exact_npu_attention_enabled() -> bool:
    return _SINGLE_SEG_EXACT_FA.get()


def get_single_seg_inner_precise() -> int:
    return _SINGLE_SEG_INNER_PRECISE.get()


def is_layer_forced_exact_npu_attention(layer_index: int | None) -> bool:
    """Return True when the current layer must run Exact FA instead of LaserAttention."""
    from .minimax_h3_dynamic_attn import is_force_exact_npu_attention

    if is_force_exact_npu_attention():
        return True
    exact_layers = _STEP_EXACT_LAYERS.get()
    if exact_layers is None:
        return False
    if layer_index is None:
        # Always protect non-main-block attention (e.g. token_refiner) under hybrid schedules.
        return True
    return int(layer_index) in exact_layers


def parse_ulysses_head_buckets(raw: Any) -> int:
    """Validate ``npu_ulysses_head_buckets`` (1 = off, 2 = 2x28 dual-bucket pipeline, 4 = 4x14)."""
    if raw is None:
        return 1
    if type(raw) is not int or raw not in (1, 2, 4):
        raise ValueError(f"npu_ulysses_head_buckets must be 1, 2, or 4, got {raw!r}")
    return raw


def get_active_ulysses_head_buckets() -> int:
    return _ULYSSES_HEAD_BUCKETS.get()


def is_triton_qk_prepack_ulysses_enabled() -> bool:
    return _TRITON_QK_PREPACK_ULYSSES.get()


@contextmanager
def npu_ulysses_head_buckets_scope(num_buckets: int = 1, *, prepack_qk: bool = False) -> Iterator[None]:
    tok_b = _ULYSSES_HEAD_BUCKETS.set(parse_ulysses_head_buckets(num_buckets))
    tok_p = _TRITON_QK_PREPACK_ULYSSES.set(bool(prepack_qk))
    try:
        yield
    finally:
        _TRITON_QK_PREPACK_ULYSSES.reset(tok_p)
        _ULYSSES_HEAD_BUCKETS.reset(tok_b)


@contextmanager
def npu_denoise_step_candidates_scope(
    *,
    step: int,
    w8a8_cfg: LateStepW8A8Config | None = None,
    w8a8_cache: W8A8WeightCache | None = None,
    w8a8_dlo_bypass: W8A8DloBypassController | None = None,
    attn_cfg: HybridExactAttentionConfig | None = None,
    is_dummy_run: bool = False,
    ulysses_head_buckets: int = 1,
    triton_qk_prepack_ulysses: bool = False,
) -> Iterator[None]:
    """Bind per-step W8A8, DLO bypass, Ulysses pipelining, and hybrid/single-segment attention policies."""
    with ExitStack() as stack:
        tok_step = _DENOISE_STEP_IDX.set(int(step))
        stack.callback(_DENOISE_STEP_IDX.reset, tok_step)
        tok_dummy = _W8A8_IS_DUMMY_RUN.set(bool(is_dummy_run))
        stack.callback(_W8A8_IS_DUMMY_RUN.reset, tok_dummy)
        if ulysses_head_buckets > 1:
            tok_ub = _ULYSSES_HEAD_BUCKETS.set(int(ulysses_head_buckets))
            stack.callback(_ULYSSES_HEAD_BUCKETS.reset, tok_ub)
        if triton_qk_prepack_ulysses:
            tok_qp = _TRITON_QK_PREPACK_ULYSSES.set(True)
            stack.callback(_TRITON_QK_PREPACK_ULYSSES.reset, tok_qp)

        if w8a8_cfg is not None and w8a8_cfg.enabled:
            tok_w8 = _W8A8_ACTIVE_CFG.set(w8a8_cfg)
            stack.callback(_W8A8_ACTIVE_CFG.reset, tok_w8)
            if w8a8_cache is not None:
                tok_wc = _W8A8_CACHE_STORE.set(w8a8_cache)
                stack.callback(_W8A8_CACHE_STORE.reset, tok_wc)
            if w8a8_dlo_bypass is not None:
                tok_bp = _W8A8_DLO_BYPASS.set(w8a8_dlo_bypass)
                stack.callback(_W8A8_DLO_BYPASS.reset, tok_bp)

        if attn_cfg is not None:
            if attn_cfg.single_seg_exact_fa:
                tok_ss = _SINGLE_SEG_EXACT_FA.set(True)
                stack.callback(_SINGLE_SEG_EXACT_FA.reset, tok_ss)
                tok_ip = _SINGLE_SEG_INNER_PRECISE.set(int(attn_cfg.single_seg_inner_precise))
                stack.callback(_SINGLE_SEG_INNER_PRECISE.reset, tok_ip)
            if attn_cfg.step_exact_layers:
                step_layers = attn_cfg.step_exact_layers.get(int(step))
                if step_layers:
                    tok_el = _STEP_EXACT_LAYERS.set(step_layers)
                    stack.callback(_STEP_EXACT_LAYERS.reset, tok_el)
        yield
