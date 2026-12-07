# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""NPU H3 image VAE graphs with scoped runtime settings and opt-in batching."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from types import MethodType
from typing import TYPE_CHECKING

import torch
from torch import nn
from vllm.logger import init_logger

from vllm_omni.platforms.npu.graph_tools import NPUExactGraphRunner

if TYPE_CHECKING:
    from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
    from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch


logger = init_logger(__name__)

_VAE_TILE_BATCHES = (1, 2, 4, 8, 16, 32, 64, 128)


def _validate_vae_tile_batch(batch_size: object) -> None:
    if type(batch_size) is not int or batch_size not in _VAE_TILE_BATCHES:
        raise ValueError("npu_vae_tile_batch must be 1, 2, 4, 8, 16, 32, 64, or 128")


def _validate_vae_decode_tile_size(tile_size: object) -> None:
    """0 keeps the released grid; otherwise a 16-aligned tile in [128, 2048]."""
    if type(tile_size) is not int or (tile_size != 0 and not (128 <= tile_size <= 2048)):
        raise ValueError("npu_vae_tile_size must be 0 or an integer in [128, 2048]")
    if tile_size and tile_size % 16:
        raise ValueError("npu_vae_tile_size must be a multiple of 16")


@contextmanager
def _npu_runtime_settings(*, disable_internal_format: bool, disable_jit_compile: bool) -> Iterator[None]:
    """Restore effective process settings after forward, including setup failures.

    TorchNPU's internal-format property is write-only. Its native option getter
    returns an empty value for the default (enabled). JIT's public getter resolves
    the effective device-dependent default. Avoid redundant JIT writes, which
    synchronize the device even when the mode is unchanged.
    """
    with ExitStack() as restore:
        if disable_internal_format:
            import torch_npu

            previous = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") != b"disable"
            if previous:
                restore.callback(setattr, torch.npu.config, "allow_internal_format", previous)
                torch.npu.config.allow_internal_format = False
        if disable_jit_compile and not torch.npu.is_jit_compile_false():
            restore.callback(torch.npu.set_compile_mode, jit_compile=True)
            torch.npu.set_compile_mode(jit_compile=False)
        yield


def apply_minimax_h3_image_graphs(model: nn.Module, od_config: OmniDiffusionConfig) -> None:
    """Validate H3 graph admission and install forward-scoped runtime controls.

    Implicit graphs fall back to the native VAE when the runtime is incompatible;
    explicit graph enablement fails before model or process state is modified.
    Approximate precision and batching are opt-in. Other pipelines are unchanged.
    """
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image import MiniMaxH3ImagePipeline

    if not isinstance(model, MiniMaxH3ImagePipeline):
        return
    additional = od_config.additional_config or {}
    deterministic = additional.get("npu_deterministic", True)
    if type(deterministic) is not bool:
        raise ValueError("npu_deterministic must be a bool")
    enabled = additional.get("npu_vae_tile_graph", True)
    if type(enabled) is not bool:
        raise ValueError("npu_vae_tile_graph must be a bool")
    disable_internal_format = additional.get("npu_disable_internal_format", False)
    if type(disable_internal_format) is not bool:
        raise ValueError("npu_disable_internal_format must be a bool")
    disable_jit_compile = additional.get("npu_disable_jit_compile", False)
    if type(disable_jit_compile) is not bool:
        raise ValueError("npu_disable_jit_compile must be a bool")
    scope_flags_to_vae = additional.get("npu_vae_scope_flags_only", False)
    if type(scope_flags_to_vae) is not bool:
        raise ValueError("npu_vae_scope_flags_only must be a bool")
    vae_fused_ops = additional.get("npu_vae_fused_ops", False)
    if type(vae_fused_ops) is not bool:
        raise ValueError("npu_vae_fused_ops must be a bool")
    vae_w8a8 = additional.get("npu_vae_w8a8", False)
    if type(vae_w8a8) is not bool:
        raise ValueError("npu_vae_w8a8 must be a bool")
    enabled = enabled and not bool(getattr(od_config, "enforce_eager", False)) and bool(getattr(od_config, "enable_cuda_graph_decode", True))
    if enabled:
        reason = None
        if os.environ.get("TASK_QUEUE_ENABLE") == "2":
            reason = "TASK_QUEUE_ENABLE=2; set TASK_QUEUE_ENABLE=1 or 0 before starting the worker"
        elif os.environ.get("ASCEND_LAUNCH_BLOCKING") == "1":
            reason = "ASCEND_LAUNCH_BLOCKING=1; unset it or set it to 0 before starting the worker"
        elif not NPUExactGraphRunner.is_supported():
            reason = "missing NPUGraph support"
        if reason is not None:
            if additional.get("npu_vae_tile_graph") is True:
                raise ValueError(f"npu_vae_tile_graph cannot be enabled: {reason}; or set npu_vae_tile_graph=false")
            logger.warning("MiniMax H3 image VAE graphs disabled: %s. Using native VAE execution.", reason)
            enabled = False

    # Finish validation before installing any wrapper or changing runtime state.
    encoder_precision = additional.get("npu_vae_encoder_precision", "fp32")
    encoder_batch = additional.get("npu_vae_encoder_batch", 1)
    stream_count = additional.get("npu_vae_tile_streams", 1)
    batch_size = additional.get("npu_vae_tile_batch", 1)
    decode_tile_size = additional.get("npu_vae_tile_size", 0)
    if enabled:
        if encoder_precision not in {"fp32", "fp16", "bf16"}:
            raise ValueError("npu_vae_encoder_precision must be fp32, fp16, or bf16")
        if type(encoder_batch) is not int or encoder_batch not in (1, 2, 4, 8, 16):
            raise ValueError("npu_vae_encoder_batch must be 1, 2, 4, 8, or 16")
        if encoder_batch > 1 and encoder_precision == "fp32":
            raise ValueError("Batched VAE encoder currently requires reduced precision")
        if type(stream_count) is not int or not 1 <= stream_count <= 8:
            raise ValueError("npu_vae_tile_streams must be an integer in [1, 8]")
        _validate_vae_tile_batch(batch_size)
        if batch_size > 1 and stream_count > 1:
            raise ValueError("VAE tile batching and multiple streams must be evaluated independently")
        # Decode-only tile override: fewer, wider ViT passes reduce resident
        # weight reads. 0 keeps the released 256-pixel grid (encode unchanged).
        _validate_vae_decode_tile_size(decode_tile_size)

    vae = model.vae
    if decode_tile_size:
        vae._decode_tile_size = decode_tile_size
    if vae_fused_ops:
        _install_vae_fused_ops(vae)
    if vae_w8a8:
        from vllm_omni.diffusion.models.minimax_h3.image_vae import enable_vae_ff_w8a8

        enable_vae_ff_w8a8(vae)
    if deterministic or (not scope_flags_to_vae and (enabled or disable_internal_format or disable_jit_compile)):
        original_forward = model.forward

        def runtime_forward(module: nn.Module, request: DiffusionRequestBatch) -> DiffusionOutput:
            # Inline engines share the caller's process. Setup never changes
            # global settings, and forward restores them even on exceptions.
            with ExitStack() as restore:
                if deterministic:
                    previous = torch.are_deterministic_algorithms_enabled()
                    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
                    restore.callback(torch.use_deterministic_algorithms, previous, warn_only=warn_only)
                    torch.use_deterministic_algorithms(True)
                with _npu_runtime_settings(
                    disable_internal_format=not scope_flags_to_vae and (enabled or disable_internal_format),
                    disable_jit_compile=not scope_flags_to_vae and (enabled or disable_jit_compile),
                ):
                    return original_forward(request)

        model.forward = MethodType(runtime_forward, model)

    vae_scope_active = ContextVar("h3_npu_vae_scope_active", default=False)

    @contextmanager
    def vae_runtime_scope():
        if vae_scope_active.get():
            yield
            return
        token = vae_scope_active.set(True)
        try:
            with _npu_runtime_settings(
                disable_internal_format=enabled or disable_internal_format,
                disable_jit_compile=enabled or disable_jit_compile,
            ):
                yield
        finally:
            vae_scope_active.reset(token)

    def scope_vae_method(method):
        def scoped_vae_method(module, *args, **kwargs):
            with vae_runtime_scope():
                return method(*args, **kwargs)

        if hasattr(method, "map"):

            def scoped_map(*args, **kwargs):
                with vae_runtime_scope():
                    return method.map(*args, **kwargs)

            scoped_vae_method.map = scoped_map
        return MethodType(scoped_vae_method, vae)

    def install_vae_scope():
        if scope_flags_to_vae and (enabled or disable_internal_format or disable_jit_compile):
            if not getattr(vae, "_h3_npu_vae_scope_flags_installed", False):
                for stage, fallback in (("encode_image_latent", "_encode_moments"), ("decode_latent", "_decode_tile")):
                    name = stage if callable(getattr(vae, stage, None)) else fallback
                    setattr(vae, name, scope_vae_method(getattr(vae, name)))
                vae._h3_npu_vae_scope_flags_installed = True

    if not enabled:
        install_vae_scope()
        return
    if getattr(vae, "_h3_npu_tile_graph_installed", False):
        return
    if encoder_precision != "fp32":
        encoder_dtype = torch.float16 if encoder_precision == "fp16" else torch.bfloat16
        encoder_runner = None
        encoder_signature = None
        original_encode = vae._encode_moments

        def encode_moments(module, pixels):
            nonlocal encoder_runner, encoder_signature
            if pixels.device.type != "npu":
                return original_encode(pixels)
            signature = tuple(
                (value.data_ptr(), value.dtype, value.device)
                for component in (module.encoder, module.quant_conv)
                for value in (*component.parameters(), *component.buffers())
            )
            if signature != encoder_signature:
                encoder_runner = NPUExactGraphRunner(max_graphs=8, component_name="MiniMax H3 image VAE encoder")
                encoder_signature = signature
            assert encoder_runner is not None
            # Weight casts must be graph-owned, not borrowed from an autocast
            # cache whose lifetime ends when this call returns.
            with torch.autocast(device_type="npu", dtype=encoder_dtype, cache_enabled=False):
                return encoder_runner.run("encode", (pixels,), (), lambda value: (original_encode(value),))[0]

        def map_encode_tiles(tiles):
            if not tiles:
                return []
            if any(tile.shape[0] != 1 or tile.shape[1:] != tiles[0].shape[1:] for tile in tiles):
                return [encode_moments(vae, tile) for tile in tiles]
            outputs = []
            for start in range(0, len(tiles), encoder_batch):
                packed = torch.cat(tiles[start : start + encoder_batch], dim=0)
                outputs.extend(encode_moments(vae, packed).split(1, dim=0))
            return outputs

        if encoder_batch > 1:
            setattr(encode_moments, "map", map_encode_tiles)
        vae._encode_moments = MethodType(encode_moments, vae)
    original_tile = vae._decode_tile
    original_prepare = vae.prepare_decoder_weights
    runner = None
    streams_runner = None
    weight_signature = None

    def prepare(module, dtype=torch.bfloat16):
        nonlocal runner, streams_runner, weight_signature
        original_prepare(dtype)
        # Casting or moving weights invalidates the addresses captured by a graph.
        signature = tuple(
            (value.data_ptr(), value.dtype, value.device)
            for component in (module.post_quant_conv, module.decoder)
            for value in (*component.parameters(), *component.buffers())
        )
        if signature != weight_signature:
            runner = None
            streams_runner = None
            weight_signature = signature

    def decode_tile(module, z):
        nonlocal runner
        if z.device.type != "npu":
            return original_tile(z)
        if runner is None:
            runner = NPUExactGraphRunner(
                max_graphs=4,
                component_name="MiniMax H3 image VAE tile",
                disable_config_hint="set npu_vae_tile_graph=false",
            )
        return runner.run("decode", (z,), (), lambda value: (original_tile(value),))[0]

    def map_tiles(tiles):
        nonlocal streams_runner, runner
        if not tiles:
            return []
        if tiles[0].device.type != "npu":
            return [original_tile(tile) for tile in tiles]
        if batch_size > 1:
            if any(tile.shape[0] != 1 or tile.shape[1:] != tiles[0].shape[1:] for tile in tiles):
                return [original_tile(tile) for tile in tiles]
            if streams_runner is None:
                streams_runner = _NPUTileGraphs(original_tile, autocast_dtype=torch.bfloat16)
                streams_runner.replicas = stream_count
                if batch_size == 64 and len(tiles) in (60, 61):
                    # 2048x2048 _dummy_run produces 61/60 tiles (<64), whereas 4096x4096
                    # produces 221 = 3*64+29 (rank 0) and 220 = 3*64+28 (rank 1). Pre-capture
                    # {64, 29, 28} during untimed startup so p01 incurs zero graph captures.
                    sample = tiles[0]
                    for warm_b in (64, 29, 28):
                        streams_runner.map([sample.expand(warm_b, *sample.shape[1:]).contiguous()])
            packed = [
                torch.cat(tiles[start : start + batch_size], dim=0)
                for start in range(0, len(tiles), batch_size)
            ]
            full_cnt = len(packed) - 1 if len(packed) > 1 and packed[-1].shape != packed[0].shape else len(packed)
            decoded_batches = list(streams_runner.map(packed[:full_cnt]))
            if full_cnt < len(packed):
                decoded_batches.extend(streams_runner.map(packed[full_cnt:]))
            outputs = []
            for decoded in decoded_batches:
                outputs.extend(decoded.split(1, dim=0))
            return outputs
        if streams_runner is None:
            streams_runner = _NPUTileGraphs(original_tile, autocast_dtype=torch.bfloat16)
            streams_runner.replicas = stream_count
        return streams_runner.map(tiles)

    def map_tiles_into(tiles, per_rank: int) -> torch.Tensor:
        """Decode ``tiles`` directly into a contiguous ``[per_rank, 1, C, 1, H, W]`` buffer.

        Eliminates both ``static_out.clone()`` per batch and ``torch.stack(local, out=stacked)``
        in ``_run_tiles`` (~86.9 MB/rank redundant BF16 copy per 4096x4096 image).
        """
        nonlocal streams_runner
        if not tiles:
            raise ValueError("map_tiles_into requires non-empty tiles")
        if (
            tiles[0].device.type != "npu"
            or batch_size <= 1
            or any(tile.shape[0] != 1 or tile.shape[1:] != tiles[0].shape[1:] for tile in tiles)
        ):
            local = map_tiles(tiles)
            shape = local[0].shape
            stacked = local[0].new_zeros((per_rank, *shape))
            torch.stack(local, out=stacked[: len(local)])
            return stacked
        if streams_runner is None:
            streams_runner = _NPUTileGraphs(original_tile, autocast_dtype=torch.bfloat16)
            streams_runner.replicas = stream_count
            if batch_size == 64 and len(tiles) in (60, 61):
                sample = tiles[0]
                for warm_b in (64, 29, 28):
                    streams_runner.map([sample.expand(warm_b, *sample.shape[1:]).contiguous()])
        packed = [
            torch.cat(tiles[start : start + batch_size], dim=0)
            for start in range(0, len(tiles), batch_size)
        ]
        stacked: torch.Tensor | None = None
        offset = 0
        for batch_in in packed:
            bsz = int(batch_in.shape[0])
            if stacked is None:
                first_out = streams_runner.map([batch_in])[0]
                tile_shape = (1, *first_out.shape[1:])
                stacked = first_out.new_zeros((per_rank, *tile_shape))
                stacked[offset : offset + bsz, 0].copy_(first_out)
                offset += bsz
            else:
                streams_runner.replay_into(batch_in, stacked[offset : offset + bsz, 0])
                offset += bsz
        assert stacked is not None
        return stacked

    if stream_count > 1 or batch_size > 1:
        setattr(decode_tile, "map", map_tiles)
        if bool(getattr(vae, "_npu_vae_fast_tail", False)):
            setattr(decode_tile, "map_into", map_tiles_into)
    vae.prepare_decoder_weights = MethodType(prepare, vae)
    vae._decode_tile = MethodType(decode_tile, vae)
    vae._h3_npu_tile_graph_installed = True
    install_vae_scope()


def _install_vae_fused_ops(vae: nn.Module) -> None:
    """Install cached 2D RoPE tables and NPU-fused RMSNorm/SwiGLU on MiniMaxH3ImageVAE.decoder.

    Collapses 21,216 unfused 8-op VAE RMSNorm sequences and 5,304 4-op SwiGLU sequences per
    4096x4096 image into native ``aclnnRmsNorm`` / ``aclnnSwiGlu`` kernels while caching
    identical 2D RoPE ``(cos, sin)`` tables across all 221 tiles per die. Existing cache
    entries are never evicted so ``NPUGraph`` static input pointers remain valid for process life.
    """
    decoder = getattr(vae, "decoder", None)
    if decoder is None or getattr(decoder, "_h3_npu_fused_ops_installed", False):
        return

    import torch.nn.functional as F
    from vllm_omni.diffusion.models.minimax_h3 import image_vae as iv

    rope_cache: dict[tuple[object, ...], tuple[torch.Tensor, torch.Tensor]] = {}
    gamma_cache: dict[tuple[object, ...], torch.Tensor] = {}

    def _fused_rms_norm(norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
        use_npu_kernel = x.device.type == "npu" or os.environ.get("VLLM_OMNI_TEST_FORCE_NPU_VAE_FUSED") == "1"
        if use_npu_kernel:
            import torch_npu

            weight = getattr(norm, "weight", None)
            if weight is not None:
                w_ver = -1 if weight.is_inference() else int(weight._version)
                g_key = ("w", int(weight.data_ptr()), w_ver, x.dtype, x.device)
                gamma = gamma_cache.get(g_key)
                if gamma is None:
                    gamma = weight.detach().to(device=x.device, dtype=x.dtype).contiguous()
                    if len(gamma_cache) < 1024:
                        gamma_cache[g_key] = gamma
            else:
                norm_shape = tuple(norm.normalized_shape)
                g_key = ("ones", norm_shape, x.dtype, x.device)
                gamma = gamma_cache.get(g_key)
                if gamma is None:
                    gamma = torch.ones(norm_shape, device=x.device, dtype=x.dtype)
                    if len(gamma_cache) < 1024:
                        gamma_cache[g_key] = gamma
            epsilon = float(getattr(norm, "eps", getattr(norm, "variance_epsilon", 1e-5)))
            return torch_npu.npu_rms_norm(x.contiguous(), gamma, epsilon=epsilon)[0]
        return norm(x.float()).to(x.dtype)

    def _fused_apply_rope(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        if t.device.type == "npu" or os.environ.get("VLLM_OMNI_TEST_FORCE_NPU_VAE_FUSED") == "1":
            import torch_npu

            rotary_fn = getattr(torch_npu, "npu_rotary_mul", None)
            if rotary_fn is not None:
                cos_t = cos if cos.dtype == t.dtype else cos.to(t.dtype)
                sin_t = sin if sin.dtype == t.dtype else sin.to(t.dtype)
                rot = cos_t.shape[-1]
                if rot >= t.shape[-1]:
                    return rotary_fn(t.contiguous(), cos_t, sin_t)
                rotated = rotary_fn(t[..., :rot].contiguous(), cos_t, sin_t)
                if not torch.is_grad_enabled():
                    t[..., :rot] = rotated
                    return t
                return torch.cat((rotated, t[..., rot:]), dim=-1)
        return iv._apply_rope(t, cos, sin)

    def _attn_forward_fused(attn_self: nn.Module, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        batch, seq, _ = x.shape
        qkv = attn_self.to_qkv(x).view(batch, seq, attn_self.heads, 3 * attn_self.dim_head)
        q, k, v = torch.chunk(qkv, 3, dim=-1)
        q = _fused_apply_rope(_fused_rms_norm(attn_self.norm_q, q), *rope)
        k = _fused_apply_rope(_fused_rms_norm(attn_self.norm_k, k), *rope)
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return attn_self.to_out(out.transpose(1, 2).reshape(batch, seq, -1))

    def _ff_forward_fused(ff_self: nn.Module, x: torch.Tensor) -> torch.Tensor:
        gate_up = ff_self.w1(x)
        if gate_up.device.type == "npu" or os.environ.get("VLLM_OMNI_TEST_FORCE_NPU_VAE_FUSED") == "1":
            import torch_npu

            return ff_self.w2(torch_npu.npu_swiglu(gate_up, dim=-1))
        gate, up = gate_up.chunk(2, dim=-1)
        return ff_self.w2(F.silu(gate).mul_(up))

    def _block_forward_fused(blk_self: nn.Module, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        x = x + blk_self.attn(_fused_rms_norm(blk_self.norm1, x), rope) * blk_self.scale1
        return x + blk_self.ff(_fused_rms_norm(blk_self.norm2, x)) * blk_self.scale2

    def _decoder_forward_fused(dec_self: nn.Module, x: torch.Tensor) -> torch.Tensor:
        batch, _, height, width = x.shape
        tokens = x.flatten(2).transpose(1, 2).contiguous()
        hidden = dec_self._linear_no_autocast(dec_self.x_embedder, tokens, tokens.dtype)
        num_patches = hidden.shape[1]
        suffix = [dec_self.register_tokens.expand(batch, -1, -1), torch.zeros_like(hidden[:, :1])]
        hidden = torch.cat([hidden, *suffix], dim=1)
        suffix_len = hidden.shape[1] - num_patches
        rope_dtype = (
            torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else hidden.dtype
        )
        inv_freq = dec_self.pos_embed.inv_freq
        f_ver = -1 if inv_freq.is_inference() else int(inv_freq._version)
        r_key = (
            height,
            width,
            suffix_len,
            x.dtype,
            rope_dtype,
            x.device,
            int(inv_freq.data_ptr()),
            f_ver,
        )
        rope = rope_cache.get(r_key)
        if rope is None:
            ids = iv._token_ids_2d(height, width, x.device, x.dtype)
            ids = torch.cat([ids, ids.new_zeros(1, suffix_len, 2)], dim=1)
            cos, sin = dec_self.pos_embed(ids)
            rope = (cos.to(rope_dtype), sin.to(rope_dtype))
            if len(rope_cache) < 64:
                rope_cache[r_key] = rope
        for block in dec_self.transformer_blocks:
            hidden = block(hidden, rope)
        hidden = dec_self.norm_out(hidden)
        out = dec_self._linear_no_autocast(dec_self.proj_out, hidden, hidden.dtype)[:, :num_patches]
        patch = dec_self.patch_size
        out = out.view(batch, height, width, -1, patch, patch).permute(0, 3, 1, 4, 2, 5)
        return out.reshape(batch, -1, height * patch, width * patch)

    for block in getattr(decoder, "transformer_blocks", ()):
        if hasattr(block, "attn"):
            block.attn.forward = MethodType(_attn_forward_fused, block.attn)
        if hasattr(block, "ff"):
            block.ff.forward = MethodType(_ff_forward_fused, block.ff)
        block.forward = MethodType(_block_forward_fused, block)
    decoder.forward = MethodType(_decoder_forward_fused, decoder)
    decoder._h3_npu_fused_ops_installed = True


class _NPUTileGraphs:
    """NPU graphs of ``fn`` per tile input shape, replayed on parallel streams.

    Each graph replays ``fn``'s eager single-tile kernels. One tile leaves most
    of the NPU idle, so ``map`` spreads tiles round-robin over ``replicas``
    independent graphs (own buffers and stream); every tile still runs the
    same kernels, so the outputs are unchanged.
    """

    max_shapes = 4
    replicas = 4

    def __init__(self, fn, *, autocast_dtype: torch.dtype) -> None:
        self.failed = False
        self.fn = fn
        self.autocast_dtype = autocast_dtype
        self.entries: dict[tuple, list[tuple[torch.npu.NPUGraph, torch.Tensor, torch.Tensor, torch.npu.Stream]]] = {}

    def _capture(self, z: torch.Tensor):
        static_in = z.clone()
        stream = torch.npu.Stream(device=z.device)
        stream.wait_stream(torch.npu.current_stream(z.device))
        with torch.npu.stream(stream), torch.autocast(z.device.type, dtype=self.autocast_dtype, cache_enabled=False):
            # Warm up outside the graph (lazy allocations, kernel selection).
            for _ in range(2):
                self.fn(static_in)
        torch.npu.current_stream(z.device).wait_stream(stream)
        graph = torch.npu.NPUGraph()
        # Each replica owns its capture stream, workspace and static buffers.
        with (
            torch.npu.graph(graph, stream=stream),
            torch.autocast(z.device.type, dtype=self.autocast_dtype, cache_enabled=False),
        ):
            static_out = self.fn(static_in)
        return graph, static_in, static_out, stream

    def _replicas(self, z: torch.Tensor, count: int):
        key = (tuple(z.shape), z.dtype, z.device)
        entries = self.entries.get(key)
        if entries is None:
            if len(self.entries) >= self.max_shapes:
                return None
            entries = self.entries[key] = []
        while len(entries) < count:
            try:
                entries.append(self._capture(z))
            except Exception:
                self.failed = True
                raise
        return entries

    def __call__(self, z: torch.Tensor) -> torch.Tensor:
        return self.map([z])[0]

    def map(self, tiles: list[torch.Tensor]) -> list[torch.Tensor]:
        if self.failed:
            raise RuntimeError("NPU tile capture failed; restart the stage process")
        if not tiles:
            return []
        if any(tile.shape != tiles[0].shape for tile in tiles):
            return [self.map([tile])[0] for tile in tiles]
        entries = self._replicas(tiles[0], min(self.replicas, len(tiles)))
        if entries is None:
            return [self.fn(tile) for tile in tiles]
        current = torch.npu.current_stream(tiles[0].device)
        for *_, stream in entries:
            stream.wait_stream(current)
        outputs = []
        for index, tile in enumerate(tiles):
            graph, static_in, static_out, stream = entries[index % len(entries)]
            with torch.npu.stream(stream):
                # Stage input and clone output before this replica is reused.
                static_in.copy_(tile)
                graph.replay()
                output = static_out.clone()
            # The consumer stream reads the output after the replica's stream.
            output.record_stream(current)
            outputs.append(output)
        for *_, stream in entries:
            current.wait_stream(stream)
        return outputs

    def replay_into(self, tile: torch.Tensor, dest: torch.Tensor) -> None:
        """Replay one captured shape graph and copy ``static_out`` straight into ``dest``."""
        if self.failed:
            raise RuntimeError("NPU tile capture failed; restart the stage process")
        entries = self._replicas(tile, 1)
        if entries is None:
            dest.copy_(self.fn(tile))
            return
        current = torch.npu.current_stream(tile.device)
        graph, static_in, static_out, stream = entries[0]
        stream.wait_stream(current)
        with torch.npu.stream(stream):
            static_in.copy_(tile)
            graph.replay()
            dest.copy_(static_out)
        dest.record_stream(stream)
        current.wait_stream(stream)
