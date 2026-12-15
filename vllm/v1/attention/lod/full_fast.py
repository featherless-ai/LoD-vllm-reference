# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reference-compatible three-tier global LoD with segmented decode execution.

This private adapter has deliberately narrow semantics: 16-token physical
blocks, 64-token chunks, four opened chunks and two opened pages per 1024-token
super-tile, a 256-token sink and 1024-token local region. Routing coherence is
clamped to [1, 2.5]; residuals use unscaled means. It must not be used for other
FullAttLoDConfig policies. All storage is allocated before graph capture.

Native writes and publication run on one stream. Writable pages are exclusive
and contiguous in slot order; KV imports require a full maintenance pass. KV
scales are weight-loaded constants and must remain fixed during serving.
"""

import math

import torch

from vllm.triton_utils import triton

from .full_fast_kernels import (
    _compute_lod_route_lse_kernel,
    _publish_page_centroids_kernel,
    _publish_subchunks_kernel,
    _publish_tail_fused_kernel,
    _reduce_lod_route_lse_kernel,
    kernel_unified_attention,
    reduce_segments,
)
from .reservation import FULL_LOD_DECODE_CAPACITY, FULL_LOD_SEGMENTS

_FP8_LIMITS = {
    torch.float8_e4m3fn: (
        float(torch.finfo(torch.float8_e4m3fn).min),
        float(torch.finfo(torch.float8_e4m3fn).max),
    ),
    torch.float8_e4m3fnuz: (
        float(torch.finfo(torch.float8_e4m3fnuz).min),
        float(torch.finfo(torch.float8_e4m3fnuz).max),
    ),
}
_SHARED_3D_SCRATCH: dict[
    tuple[torch.device, int, int, int, int],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
] = {}
_SHARED_ROUTE_SCRATCH: dict[
    tuple[torch.device, int, int],
    tuple[torch.Tensor, torch.Tensor],
] = {}


def clear_shared_3d_scratch() -> None:
    """Release cached per-device 3D and route-LSE scratch tensors on teardown."""
    _SHARED_3D_SCRATCH.clear()
    _SHARED_ROUTE_SCRATCH.clear()


class FullAttLoDFast:
    """Own reference-format summaries and bounded segmented-attention scratch.

    ``cache`` is the native packed [blocks, heads, 16, 2*D] floating view,
    including reinterpretation of uint8 FP8 storage by the caller. This class
    never owns/replaces native KV or introduces another block table.
    """

    def __init__(
        self,
        cache,
        *,
        heads,
        max_tokens,
        max_queries,
        decode_capacity=FULL_LOD_DECODE_CAPACITY,
        share_scratch=False,
        config=None,
    ):
        if (
            cache.ndim != 4
            or cache.shape[2] != 16
            or cache.shape[3] % 2
            or cache.stride(-1) != 1
        ):
            raise ValueError("Fast LoD requires packed 16-token native blocks")
        if not cache.is_cuda or cache.dtype not in (
            torch.float16,
            torch.bfloat16,
            torch.float8_e4m3fn,
            torch.float8_e4m3fnuz,
        ):
            raise ValueError("Fast LoD requires native FP16/BF16 or E4M3 GPU KV")
        if (
            any(
                type(x) is not int or x <= 0
                for x in (
                    heads,
                    max_tokens,
                    max_queries,
                    decode_capacity,
                )
            )
            or cache.shape[0] <= 0
            or cache.shape[1] <= 0
        ):
            raise ValueError("Fast LoD capacities and head counts must be positive")
        d = cache.shape[3] // 2
        h = cache.shape[1]
        if d not in (64, 128, 256, 512) or heads % h or (heads // h) & (heads // h - 1):
            raise ValueError(
                "Fast LoD requires supported head dimension and power-of-two GQA"
            )
        self.cache, self.heads, self.dim = cache, heads, d
        self.kv_heads, self.ratio = h, heads // h
        self.max_tokens, self.max_queries = max_tokens, max_queries
        self.decode_capacity = min(max_queries, decode_capacity)
        self.segments = FULL_LOD_SEGMENTS
        self.window_chunks = 16 if config is None else int(config.window_chunks)
        self.top_chunks = 4 if config is None else int(config.top_chunks)
        self.top_pages = 2 if config is None else int(config.top_pages)
        sink_tokens = 256 if config is None else int(config.sink_tokens)
        local_tokens = 1024 if config is None else int(config.local_tokens)
        min_active_tokens = 4096 if config is None else int(config.min_active_tokens)
        if (
            self.window_chunks not in (8, 16, 32)
            or not (1 <= self.top_chunks <= min(self.window_chunks, 16))
            or not (1 <= self.top_pages <= self.top_chunks * 4)
            or sink_tokens < 0
            or sink_tokens % 64 != 0
            or local_tokens < 128
            or local_tokens % 16 != 0
            or min_active_tokens < 0
            or min_active_tokens % 16 != 0
        ):
            raise ValueError("Fast LoD geometry violates 16-page / 64-chunk invariants")
        self.sink_tiles = sink_tokens // 16
        self.local_tiles = local_tokens // 16
        raw_min_tiles = min_active_tokens // 16
        self.min_active_tiles = max(
            raw_min_tiles, self.sink_tiles + self.local_tiles + 16
        )
        self.routing_rms = (
            True if config is None else (config.routing_key_scaling == "rms")
        )
        res_str = "mean" if config is None else str(config.residual_key_scaling)
        self.residual_mode = {"none": 0, "mean": 1, "rms": 2}[res_str]
        rms_max = 2.5 if config is None else config.rms_scale_max
        self.rms_clamp = 0.0 if rms_max is None else float(rms_max)
        self.allow_2tier_mid = (
            self.window_chunks == 16
            and self.top_chunks == 4
            and self.top_pages == 2
            and self.sink_tiles == 16
            and self.local_tiles == 64
            and self.min_active_tiles == 256
        )
        routing_str = "topk" if config is None else str(config.routing_mode)
        pf_routing_str = (
            routing_str
            if (config is None or config.prefill_routing_mode is None)
            else str(config.prefill_routing_mode)
        )
        dc_routing_str = (
            routing_str
            if (config is None or config.decode_routing_mode is None)
            else str(config.decode_routing_mode)
        )
        page_routing_str = (
            "threshold" if config is None else str(config.page_routing_mode)
        )
        rule_str = "entry" if config is None else str(config.threshold_rule)
        if (
            routing_str not in ("topk", "threshold")
            or pf_routing_str not in ("topk", "threshold")
            or dc_routing_str not in ("topk", "threshold")
            or page_routing_str not in ("topk", "threshold")
            or rule_str not in ("region", "entry")
        ):
            raise ValueError("Fast LoD routing policy violates supported modes")
        self.prefill_routing_mode = 1 if pf_routing_str == "threshold" else 0
        self.decode_routing_mode = 1 if dc_routing_str == "threshold" else 0
        self.routing_mode = (
            1
            if (self.prefill_routing_mode == 1 or self.decode_routing_mode == 1)
            else 0
        )
        self.page_routing_mode = (
            1 if (self.routing_mode == 1 and page_routing_str == "threshold") else 0
        )
        self.threshold_rule = 1 if rule_str == "entry" else 0
        reg_thr = 64.0 if config is None else float(config.region_threshold)
        pf_reg_thr = (
            reg_thr
            if (config is None or config.prefill_region_threshold is None)
            else float(config.prefill_region_threshold)
        )
        page_thr = 0.5 if config is None else float(config.page_threshold)
        pf_page_thr = (
            page_thr
            if (config is None or config.prefill_page_threshold is None)
            else float(config.prefill_page_threshold)
        )
        if (
            any(
                not math.isfinite(v) or v <= 0.0
                for v in (reg_thr, pf_reg_thr, page_thr, pf_page_thr)
            )
            or page_thr > 4.0
            or pf_page_thr > 4.0
        ):
            raise ValueError(
                "Fast LoD threshold parameters must be finite positive "
                "(with page_threshold <= 4.0)"
            )
        self.log_region_threshold = math.log(reg_thr)
        self.prefill_log_region_threshold = math.log(pf_reg_thr)
        self.page_thr_quarter = page_thr * 0.25
        self.prefill_page_thr_quarter = pf_page_thr * 0.25
        adap_min_tok = None if config is None else config.adaptive_min_active_tokens
        if adap_min_tok is not None and (
            int(adap_min_tok) < min_active_tokens or int(adap_min_tok) % 16 != 0
        ):
            raise ValueError(
                "Fast LoD adaptive_min_active_tokens must be 16-aligned "
                ">= min_active_tokens"
            )
        self.adaptive_min_tiles = (
            self.min_active_tiles
            if adap_min_tok is None
            else max(self.min_active_tiles, int(adap_min_tok) // 16)
        )
        self.normalize_routing_query = (
            False if config is None else bool(config.normalize_routing_query)
        )
        native = cache.transpose(1, 2)
        self.k_view, self.v_view = native.split(d, dim=-1)
        self.quant_mode = 0 if cache.dtype in (torch.float16, torch.bfloat16) else 1
        shape = (cache.shape[0], h, d)
        # Zero-initialization covers dummy capture before any real prefill.
        self.page_k = torch.zeros(shape, device=cache.device, dtype=torch.bfloat16)
        self.page_v = torch.zeros_like(self.page_k)
        self.chunk_k = torch.zeros_like(self.page_k)
        self.chunk_v = torch.zeros_like(self.page_k)
        self.page_coh = torch.ones(shape[:2], device=cache.device, dtype=torch.float32)
        self.chunk_coh = torch.ones_like(self.page_coh)
        partial = (self.decode_capacity, heads, self.segments)
        key = (cache.device, self.decode_capacity, heads, self.segments, d)
        if share_scratch:
            scratch = _SHARED_3D_SCRATCH.get(key)
            if scratch is None:
                scratch = (
                    torch.empty(
                        (*partial, d), device=cache.device, dtype=torch.float32
                    ),
                    torch.empty(partial, device=cache.device, dtype=torch.float32),
                    torch.empty(partial, device=cache.device, dtype=torch.float32),
                )
                _SHARED_3D_SCRATCH[key] = scratch
            self.partial, self.maximum, self.expsum = scratch
        else:
            self.partial = torch.empty(
                (*partial, d), device=cache.device, dtype=torch.float32
            )
            self.maximum = torch.empty(
                partial, device=cache.device, dtype=torch.float32
            )
            self.expsum = torch.empty_like(self.maximum)
        if self.routing_mode == 1:
            rkey = (cache.device, self.max_queries, heads)
            if share_scratch:
                rscratch = _SHARED_ROUTE_SCRATCH.get(rkey)
                if rscratch is None:
                    rscratch = (
                        torch.zeros(
                            (self.max_queries, heads, 32),
                            device=cache.device,
                            dtype=torch.float32,
                        ),
                        torch.zeros(
                            (self.max_queries, heads),
                            device=cache.device,
                            dtype=torch.float32,
                        ),
                    )
                    _SHARED_ROUTE_SCRATCH[rkey] = rscratch
                self.route_lse_split, self.route_lse = rscratch
            else:
                self.route_lse_split = torch.zeros(
                    (self.max_queries, heads, 32),
                    device=cache.device,
                    dtype=torch.float32,
                )
                self.route_lse = torch.zeros(
                    (self.max_queries, heads),
                    device=cache.device,
                    dtype=torch.float32,
                )
        else:
            self.route_lse_split = None
            self.route_lse = None
        self._maint_common = dict(
            stride_page_b=self.page_k.stride(0),
            stride_page_h=self.page_k.stride(1),
            stride_coh_b=self.page_coh.stride(0),
            num_blocks=cache.shape[0],
            HEAD_DIM=d,
            BLOCK_SIZE=16,
            RMS_CLAMP=self.rms_clamp,
            num_warps=4,
        )
        self._maint_native = dict(
            stride_kv_b=cache.stride(0),
            stride_kv_h=cache.stride(1),
            stride_kv_s=cache.stride(2),
        )
        self._k_strides = self.k_view.stride()
        self._v_strides = self.v_view.stride()
        self._stride_lod_page_b = self.page_k.stride(0)
        self._stride_lod_page_h = self.page_k.stride(1)
        self._stride_lod_coh_b = self.page_coh.stride(0)

    def maintain(self, metadata, *, key_scale=1.0, value_scale=1.0):
        """Publish native writes using the reference's ordered/fused maintenance.

        The fused short-query launch reads only chunks older than the last two
        pages, avoiding cross-CTA dependencies on concurrently written summaries.
        Those delayed chunks remain inside the exact local window until ready.
        Long-query publication uses separate ordered page/chunk launches. Its
        grid uses configured capacity during capture, not the dummy length.
        Eager prefill uses the already-available host maximum to avoid launching
        empty CTAs across a large configured context for a short prompt.
        """
        cache = self.cache
        common = self._maint_common
        native = self._maint_native
        nr = metadata.seq_lens.numel()
        if metadata.max_query_len <= 16:
            _publish_tail_fused_kernel[(nr, 3, self.kv_heads)](
                cache,
                metadata.block_table,
                metadata.seq_lens,
                self.page_k,
                self.page_v,
                self.page_coh,
                self.chunk_k,
                self.chunk_v,
                self.chunk_coh,
                block_table_stride=metadata.block_table.stride(0),
                LEVELS=3,
                k_scale=key_scale,
                v_scale=value_scale,
                **native,
                **common,
            )
        else:
            slots = metadata.slot_mapping[: metadata.num_actual_tokens]
            if slots.numel():
                _publish_page_centroids_kernel[(slots.numel(), self.kv_heads)](
                    cache,
                    slots,
                    self.page_k,
                    self.page_v,
                    self.page_coh,
                    num_slot_tokens=slots.numel(),
                    k_scale=key_scale,
                    v_scale=value_scale,
                    **native,
                    **common,
                )
            bound = self.max_tokens
            if not torch.cuda.is_current_stream_capturing():
                bound = min(bound, getattr(metadata, "max_seq_len", bound))
            _publish_subchunks_kernel[
                (nr, max(1, triton.cdiv(bound, 64)), self.kv_heads)
            ](
                metadata.block_table,
                metadata.seq_lens,
                self.page_k,
                self.page_v,
                self.page_coh,
                self.chunk_k,
                self.chunk_v,
                self.chunk_coh,
                block_table_stride=metadata.block_table.stride(0),
                TAIL_ONLY=False,
                **common,
            )

    def attend(
        self,
        query,
        metadata,
        output,
        *,
        scale,
        key_scale,
        value_scale,
        output_block_scale=None,
        debug_route_mass=None,
    ):
        """Execute 2D prefill or bounded 3D decode, with device-side LoD gating.

        Host dispatch uses only query geometry, never current context length.
        Thus short-context captures can replay long contexts without exact-only
        specialization. Caller-owned output and preallocated partials avoid
        forward-time allocation. This entry point does not publish summaries.
        """
        n = metadata.num_actual_tokens
        if query.device != self.cache.device or output.device != self.cache.device:
            raise ValueError("Fast LoD inputs must share the bound cache device")
        if query.shape != (n, self.heads, self.dim) or n > self.max_queries:
            raise ValueError("Fast LoD query exceeds bound geometry")
        if query.dtype not in (torch.float16, torch.bfloat16) or query.stride(-1) != 1:
            raise ValueError(
                "Fast LoD requires native floating queries with contiguous dimensions"
            )
        if (
            not metadata.causal
            or metadata.mm_prefix_range_tensor is not None
            or getattr(metadata, "rswa_prefix_lens", None) is not None
            or getattr(metadata, "rswa_window", None) is not None
        ):
            raise NotImplementedError(
                "Fast LoD requires causal text-only global attention"
            )
        group_fp8 = output_block_scale is not None
        if group_fp8:
            if query.dtype != torch.bfloat16:
                raise ValueError("Fast LoD group FP8 output requires BF16 queries")
            if output.dtype == torch.float8_e4m3fnuz and torch.version.hip is None:
                raise ValueError("Fast LoD FNUZ output requires ROCm")
            if (
                self.dim % 128
                or output.dtype
                not in (
                    torch.float8_e4m3fn,
                    torch.float8_e4m3fnuz,
                )
                or output_block_scale.shape != (n, self.heads * self.dim // 128)
                or output_block_scale.dtype != torch.float32
                or output_block_scale.device != self.cache.device
                or not output_block_scale.is_contiguous()
            ):
                raise ValueError(
                    "Fast LoD requires contiguous FP32 group-128 output scales"
                )
        elif output.dtype != query.dtype:
            raise ValueError(
                "Fast LoD output dtype must match query without group scales"
            )
        if output.shape != query.shape or output.stride(-1) != 1:
            raise ValueError("Fast LoD output must match query geometry")
        fp8_info = torch.finfo(output.dtype) if group_fp8 else None
        k, v = self.k_view, self.v_view
        nr, hkv, ratio = metadata.seq_lens.numel(), self.kv_heads, self.ratio
        max_q = metadata.max_query_len
        use_3d = (
            n <= self.decode_capacity
            and max_q <= 16
            and nr <= self.decode_capacity
            and (max_q == 1 or n <= 256)
        )
        bm = max(16, triton.next_power_of_2(ratio))
        segments = self.segments if use_3d else 1
        if use_3d and max_q == 1 and n >= 32:
            max_seqlen_k = getattr(metadata, "max_seq_len", None)
            if (
                max_seqlen_k is not None
                and max_seqlen_k <= 8192
                and not torch.cuda.is_current_stream_capturing()
            ):
                segments = 32
        elif use_3d and max_q > 1:
            # Reference speculative schedule: wider query tiles and a bounded
            # segment count based on occupied KV-head/request CTAs, not context.
            if ratio <= 16:
                bm = 32
            total_seg_slots = self.decode_capacity * self.segments
            max_safe_segs = total_seg_slots // max(n, 1)
            est_seqs = max(1, n // 16)
            min_segs_floor = 16 if (hkv == 2 and n >= 256) else 32
            desired_segs = min(128, max(min_segs_floor, 128 // max(hkv * est_seqs, 1)))
            while desired_segs > max_safe_segs and desired_segs > 16:
                desired_segs //= 2
            if desired_segs in (16, 32, 64, 128) and desired_segs <= max_safe_segs:
                segments = desired_segs
            elif self.segments <= max_safe_segs:
                segments = self.segments
            else:
                use_3d = False
                bm = max(16, triton.next_power_of_2(ratio))
                segments = 1
        bq = bm // ratio
        blocks = n // bq + (0 if nr == 1 and n % bq == 0 else nr)
        minimum = 4 if use_3d and max_q > 1 and segments >= 64 else 16 if use_3d else 1
        exact_step = 8
        max_exact_segs = (
            10
            if (self.allow_2tier_mid and segments >= 16)
            else max(4, min(segments - 6, 24))
        )
        while (
            triton.cdiv(self.sink_tiles, exact_step)
            + triton.cdiv(self.local_tiles, exact_step)
        ) > max_exact_segs:
            exact_step *= 2
        sink_segs_3d = triton.cdiv(self.sink_tiles, exact_step)
        local_segs_3d = triton.cdiv(self.local_tiles, exact_step)
        exact_segs_3d = sink_segs_3d + local_segs_3d
        # Cap distant segments at 66 alongside configured exact segments, while
        # also covering non-LoD short-context 3D splits below min_active_tiles.
        max_cap_segs = max(
            76 if self.allow_2tier_mid else 0,
            exact_segs_3d + 66,
            triton.cdiv(self.min_active_tiles, minimum),
        )
        launch_segments = min(segments, max_cap_segs) if minimum == 4 else segments
        grid = (blocks, hkv, launch_segments) if use_3d else (blocks, hkv)
        ks0, ks1, ks2, ks3 = self._k_strides
        vs0, vs1, vs2, vs3 = self._v_strides
        lod_partition = dict(
            LOD_WINDOW_CHUNKS=self.window_chunks,
            LOD_SINK_TILES=self.sink_tiles,
            LOD_LOCAL_TILES=self.local_tiles,
            LOD_MIN_ACTIVE_TILES=self.min_active_tiles,
            LOD_EXACT_STEP=exact_step,
            LOD_SINK_SEGS=sink_segs_3d,
            LOD_EXACT_SEGS=exact_segs_3d,
            LOD_ALLOW_2TIER_MID=self.allow_2tier_mid,
        )
        threshold_kwargs = {}
        any_threshold = (
            (self.decode_routing_mode == 1)
            if use_3d or max_q <= 16
            else (self.decode_routing_mode == 1 or self.prefill_routing_mode == 1)
        )
        if any_threshold:
            # In eager mode (outside CUDA graph capture), metadata.max_seq_len is
            # the exact batch upper bound; when every sequence in the batch is <=
            # the adaptive cutoff, kernel_unified_attention masks route_lse out.
            capturing = torch.cuda.is_current_stream_capturing()
            max_seq_k = getattr(metadata, "max_seq_len", None)
            skip_route_lse = (
                (not capturing)
                and (max_seq_k is not None)
                and (max_seq_k <= self.adaptive_min_tiles * 16)
                and (debug_route_mass is None)
            )
            if not skip_route_lse and n > 0:
                q_ctas = max(1, blocks * hkv)
                target_splits = min(32, max(1, 512 // q_ctas))
                route_splits = 1 << (target_splits.bit_length() - 1)
                _compute_lod_route_lse_kernel[(blocks, hkv, route_splits)](
                    query_ptr=query,
                    block_tables_ptr=metadata.block_table,
                    seq_lens_ptr=metadata.seq_lens,
                    query_start_len_ptr=metadata.query_start_loc,
                    lod_page_k_ptr=self.page_k,
                    lod_chunk_k_ptr=self.chunk_k,
                    route_lse_split_ptr=self.route_lse_split,
                    scale=scale,
                    softcap=0.0,
                    active_route_splits=route_splits,
                    num_seqs=nr,
                    num_query_heads=self.heads,
                    num_queries_per_kv=ratio,
                    block_table_stride=metadata.block_table.stride(0),
                    query_stride_0=query.stride(0),
                    query_stride_1=query.stride(1),
                    stride_lod_page_b=self._stride_lod_page_b,
                    stride_lod_page_h=self._stride_lod_page_h,
                    BLOCK_Q=bq,
                    BLOCK_M=bm,
                    TILE_SIZE=16,
                    HEAD_SIZE=self.dim,
                    HEAD_SIZE_PADDED=self.dim,
                    USE_SOFTCAP=False,
                    IS_3D=use_3d,
                    NUM_SEGMENTS_PER_SEQ=segments,
                    LOD_LEVELS=3,
                    LOD_ADAPTIVE_MIN_TILES=self.adaptive_min_tiles,
                    LOD_NORM_ROUTE_Q=self.normalize_routing_query,
                    **lod_partition,
                    num_warps=4,
                )
                total_qh = n * self.heads
                _reduce_lod_route_lse_kernel[(triton.cdiv(total_qh, 64),)](
                    route_lse_split_ptr=self.route_lse_split,
                    route_lse_ptr=self.route_lse,
                    total_q_heads=total_qh,
                    active_route_splits=route_splits,
                    num_warps=2,
                )
            threshold_kwargs = dict(
                lod_route_lse_ptr=self.route_lse,
                log_region_threshold=self.log_region_threshold,
                prefill_log_region_threshold=self.prefill_log_region_threshold,
                page_thr_quarter=self.page_thr_quarter,
                prefill_page_thr_quarter=self.prefill_page_thr_quarter,
                debug_route_mass_ptr=debug_route_mass,
                LOD_ROUTING_MODE=1,
                LOD_PREFILL_ROUTING_MODE=self.prefill_routing_mode,
                LOD_DECODE_ROUTING_MODE=self.decode_routing_mode,
                LOD_PAGE_ROUTING_MODE=self.page_routing_mode,
                LOD_THRESHOLD_RULE=self.threshold_rule,
                LOD_ADAPTIVE_MIN_TILES=self.adaptive_min_tiles,
                LOD_NORM_ROUTE_Q=self.normalize_routing_query,
                DEBUG_ROUTE_MASS=debug_route_mass is not None,
            )
        kernel_unified_attention[grid](
            output_ptr=output,
            query_ptr=query,
            key_cache_ptr=k,
            value_cache_ptr=v,
            sink_ptr=None,
            block_tables_ptr=metadata.block_table,
            seq_lens_ptr=metadata.seq_lens,
            alibi_slopes_ptr=None,
            qq_bias_ptr=None,
            scale=scale,
            q_scale=None,
            k_scale=key_scale,
            v_scale=value_scale,
            out_scale=1.0,
            softcap=0.0,
            num_query_heads=self.heads,
            num_queries_per_kv=ratio,
            block_table_stride=metadata.block_table.stride(0),
            query_stride_0=query.stride(0),
            query_stride_1=query.stride(1),
            output_stride_0=output.stride(0),
            output_stride_1=output.stride(1),
            qq_bias_stride_0=0,
            BLOCK_SIZE=16,
            TILE_SIZE=16,
            HEAD_SIZE=self.dim,
            HEAD_SIZE_PADDED=self.dim,
            USE_ALIBI_SLOPES=False,
            USE_ALIBI_SQRT=False,
            USE_QQ_BIAS=False,
            USE_SOFTCAP=False,
            USE_SINKS=False,
            SLIDING_WINDOW=0,
            USE_CAUSAL=True,
            USE_PER_SEQ_CAUSAL=False,
            per_seq_causal_ptr=None,
            USE_MM_PREFIX=False,
            MAX_MM_RANGES=0,
            mm_prefix_range_ptr=None,
            rswa_prefix_lens_ptr=None,
            R_SWA_WINDOW=0,
            USE_R_SWA=False,
            stride_k_cache_0=ks0,
            stride_k_cache_1=ks1,
            stride_k_cache_2=ks2,
            stride_k_cache_3=ks3,
            stride_v_cache_0=vs0,
            stride_v_cache_1=vs1,
            stride_v_cache_2=vs2,
            stride_v_cache_3=vs3,
            query_start_len_ptr=metadata.query_start_loc,
            BLOCK_Q=bq,
            num_seqs=nr,
            BLOCK_M=bm,
            NUM_SEGMENTS_PER_SEQ=segments,
            USE_FP8=False,
            IS_3D=use_3d,
            segm_output_ptr=self.partial if use_3d else None,
            segm_max_ptr=self.maximum if use_3d else None,
            segm_expsum_ptr=self.expsum if use_3d else None,
            KV_QUANT_MODE=self.quant_mode,
            MIN_TILES_PER_SEGMENT=minimum,
            lod_page_k_ptr=self.page_k,
            lod_page_v_ptr=self.page_v,
            lod_page_coh_ptr=self.page_coh,
            lod_chunk_k_ptr=self.chunk_k,
            lod_chunk_v_ptr=self.chunk_v,
            lod_chunk_coh_ptr=self.chunk_coh,
            stride_lod_page_b=self._stride_lod_page_b,
            stride_lod_page_h=self._stride_lod_page_h,
            stride_lod_coh_b=self._stride_lod_coh_b,
            USE_LOD=True,
            LOD_LEVELS=3,
            LOD_INT4_LEAVES=False,
            LOD_TOP_CHUNKS=self.top_chunks,
            LOD_TOP_PAGES=self.top_pages,
            LOD_ROUTING_RMS=self.routing_rms,
            LOD_RESIDUAL_MODE=self.residual_mode,
            output_block_scale_ptr=output_block_scale if not use_3d else None,
            USE_PER_GROUP_FP8=group_fp8 and not use_3d,
            FP8_MIN=fp8_info.min if group_fp8 else -448.0,
            FP8_MAX=fp8_info.max if group_fp8 else 448.0,
            **lod_partition,
            **threshold_kwargs,
            num_warps=4,
        )
        if use_3d:
            reduce_segments[(n, self.heads)](
                output_ptr=output,
                segm_output_ptr=self.partial,
                segm_max_ptr=self.maximum,
                segm_expsum_ptr=self.expsum,
                seq_lens_ptr=metadata.seq_lens,
                num_seqs=nr,
                num_query_heads=self.heads,
                out_scale_inv=1.0,
                output_stride_0=output.stride(0),
                output_stride_1=output.stride(1),
                block_table_stride=metadata.block_table.stride(0),
                TILE_SIZE=16,
                HEAD_SIZE=self.dim,
                HEAD_SIZE_PADDED=self.dim,
                query_start_len_ptr=metadata.query_start_loc,
                BLOCK_Q=bq,
                NUM_SEGMENTS_PER_SEQ=segments,
                USE_FP8=False,
                FP8_MIN=fp8_info.min if group_fp8 else -448.0,
                FP8_MAX=fp8_info.max if group_fp8 else 448.0,
                output_block_scale_ptr=output_block_scale,
                USE_PER_GROUP_FP8=group_fp8,
                MIN_TILES_PER_SEGMENT=minimum,
                SLIDING_WINDOW=0,
                USE_SW_3D_WINDOW=False,
                USE_LOD=True,
                LOD_LEVELS=3,
                **lod_partition,
            )
        return output
