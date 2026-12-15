# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Block-indexed dense GQA summaries and exact/coarse softmax composition.

These are portable correctness primitives, not yet an integrated backend. The
caller supplies logical page selections per query head. Summary maintenance
uses parent physical block IDs; no secondary block table is introduced.
"""

import torch

from vllm.triton_utils import tl, triton

from .reservation import FullAttLoDReservation


@triton.jit
def _lod_full_scale(Scale, offset, head, valid, MODE: tl.constexpr):
    # A uniform return shape supports scalar, per-head and token/head scales.
    if MODE == 0:
        return tl.where(valid, 1.0, 0.0)
    elif MODE == 1:
        return tl.where(valid, tl.load(Scale), 0.0)
    elif MODE == 2:
        return tl.load(Scale + offset, mask=valid, other=0.0)
    else:
        return tl.where(valid, tl.load(Scale + head), 0.0)


@triton.jit(do_not_specialize=["NUM_SLOTS"])
def _lod_full_summarize(
    K,
    V,
    ValidTokens,
    MeanK,
    MeanV,
    RMS,
    Counts,
    KScale,
    VScale,
    KM: tl.constexpr,
    VM: tl.constexpr,
    B: tl.constexpr,
    P: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    DV: tl.constexpr,
    TD: tl.constexpr,
    TV: tl.constexpr,
    KB: tl.constexpr,
    KT: tl.constexpr,
    KH: tl.constexpr,
    KD: tl.constexpr,
    VB: tl.constexpr,
    VT: tl.constexpr,
    VH: tl.constexpr,
    VD: tl.constexpr,
    Slots,
    NUM_SLOTS,
    NUM_BLOCKS: tl.constexpr,
    INCREMENTAL: tl.constexpr,
):
    block = tl.program_id(0).to(tl.int64)
    page = tl.program_id(1)
    head = tl.program_id(2).to(tl.int64)
    if INCREMENTAL:
        # Each physical page's scheduler writes form one increasing run.
        # Only the final slot publishes, after all native KV writes completed.
        slot = tl.load(Slots + block).to(tl.int64)
        next_slot = tl.load(Slots + block + 1, mask=block + 1 < NUM_SLOTS, other=-1)
        if (slot < 0) | (slot >= NUM_BLOCKS * B):
            return
        if (next_slot >= 0) & (next_slot // P == slot // P):
            return
        block = slot // B
        page = (slot % B) // P
        count = slot % P + 1
    else:
        count = tl.minimum(
            P, tl.maximum(tl.minimum(tl.load(ValidTokens + block), B) - page * P, 0)
        )
    token = page * P + tl.arange(0, P)
    valid = tl.arange(0, P) < count
    dim = tl.arange(0, TD)
    vd = tl.arange(0, TV)
    k = tl.load(
        K + block * KB + token[:, None] * KT + head * KH + dim[None, :] * KD,
        mask=valid[:, None] & (dim[None, :] < D),
        other=0.0,
    ).to(tl.float32)
    v = tl.load(
        V + block * VB + token[:, None] * VT + head * VH + vd[None, :] * VD,
        mask=valid[:, None] & (vd[None, :] < DV),
        other=0.0,
    ).to(tl.float32)
    native_offset = (block * B + token) * H + head
    k *= _lod_full_scale(KScale, native_offset, head, valid, KM)[:, None]
    v *= _lod_full_scale(VScale, native_offset, head, valid, VM)[:, None]
    offset = (block * (B // P) + page) * H + head
    divisor = tl.maximum(count, 1)
    tl.store(MeanK + offset * D + dim, tl.sum(k, 0) / divisor, mask=dim < D)
    tl.store(MeanV + offset * DV + vd, tl.sum(v, 0) / divisor, mask=vd < DV)
    tl.store(RMS + offset, tl.sum(tl.sqrt(tl.sum(k * k, 1) / D), 0) / divisor)
    tl.store(Counts + offset, count)


@triton.jit
def _lod_full_attention(
    Q,
    K,
    V,
    MeanK,
    MeanV,
    RMS,
    Counts,
    Table,
    Requests,
    Lengths,
    Selected,
    Out,
    KScale,
    VScale,
    KM: tl.constexpr,
    VM: tl.constexpr,
    TABLE_ROWS,
    TABLE_COLS,
    NUM_BLOCKS,
    B: tl.constexpr,
    P: tl.constexpr,
    H: tl.constexpr,
    HQ: tl.constexpr,
    D: tl.constexpr,
    DV: tl.constexpr,
    TD: tl.constexpr,
    TV: tl.constexpr,
    SELECTED: tl.constexpr,
    TS: tl.constexpr,
    SCALE: tl.constexpr,
    RESIDUAL: tl.constexpr,
    SINK: tl.constexpr,
    LOCAL: tl.constexpr,
    MIN_ACTIVE: tl.constexpr,
    RMS_CLAMP: tl.constexpr,
    QB: tl.constexpr,
    QH: tl.constexpr,
    QD: tl.constexpr,
    KB: tl.constexpr,
    KT: tl.constexpr,
    KH: tl.constexpr,
    KD: tl.constexpr,
    VB: tl.constexpr,
    VT: tl.constexpr,
    VH: tl.constexpr,
    VD: tl.constexpr,
):
    query = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    kv_head = head // (HQ // H)
    dim = tl.arange(0, TD)
    vd = tl.arange(0, TV)
    token = tl.arange(0, P)
    choice = tl.arange(0, TS)
    selected = tl.load(
        Selected + (query * HQ + head) * SELECTED + choice,
        mask=choice < SELECTED,
        other=-1,
    )
    request = tl.load(Requests + query).to(tl.int64)
    length = tl.minimum(tl.maximum(tl.load(Lengths + query), 0), TABLE_COLS * B)
    if (request < 0) | (request >= TABLE_ROWS):
        length = 0
    q = tl.load(Q + query * QB + head * QH + dim * QD, mask=dim < D, other=0.0).to(
        tl.float32
    )
    maximum = float("-inf")
    denominator = 0.0
    accumulator = tl.full((TV,), 0.0, tl.float32)
    for page in range(tl.cdiv(length, P)):
        start = page * P
        physical = tl.load(Table + request * TABLE_COLS + start // B).to(tl.int64)
        if (physical >= 0) & (physical < NUM_BLOCKS):
            offset = (physical * (B // P) + (start % B) // P) * H + kv_head
            summary_count = tl.load(Counts + offset)
            exact = (
                (tl.sum((selected == page).to(tl.int32), 0) > 0)
                | (start < SINK)
                | (start + P > length - LOCAL)
                | (start + P > length)
                | (length < MIN_ACTIVE)
                | ((summary_count != P) & (RESIDUAL != "none"))
            )
            if exact:
                valid = start + token < length
                k = tl.load(
                    K
                    + physical * KB
                    + (start % B + token[:, None]) * KT
                    + kv_head * KH
                    + dim[None, :] * KD,
                    mask=valid[:, None] & (dim[None, :] < D),
                    other=0.0,
                ).to(tl.float32)
                v = tl.load(
                    V
                    + physical * VB
                    + (start % B + token[:, None]) * VT
                    + kv_head * VH
                    + vd[None, :] * VD,
                    mask=valid[:, None] & (vd[None, :] < DV),
                    other=0.0,
                ).to(tl.float32)
                native_offset = (physical * B + start % B + token) * H + kv_head
                k *= _lod_full_scale(KScale, native_offset, kv_head, valid, KM)[:, None]
                v *= _lod_full_scale(VScale, native_offset, kv_head, valid, VM)[:, None]
                scores = tl.where(
                    valid, tl.sum(k * q[None, :], 1) * SCALE, float("-inf")
                )
                next_max = tl.maximum(maximum, tl.max(scores, 0))
                old_scale = tl.exp(maximum - next_max)
                probability = tl.exp(scores - next_max)
                denominator = denominator * old_scale + tl.sum(probability, 0)
                accumulator = accumulator * old_scale + tl.sum(
                    probability[:, None] * v, 0
                )
                maximum = next_max
            elif RESIDUAL != "none":
                coarse_k = tl.load(
                    MeanK + offset * D + dim, mask=dim < D, other=0.0
                ).to(tl.float32)
                coarse_v = tl.load(
                    MeanV + offset * DV + vd, mask=vd < DV, other=0.0
                ).to(tl.float32)
                if RESIDUAL == "rms":
                    norm = tl.sqrt(tl.sum(coarse_k * coarse_k, 0) / D)
                    ratio = tl.load(RMS + offset) / tl.maximum(norm, 1.0e-30)
                    if RMS_CLAMP > 0:
                        ratio = tl.minimum(tl.maximum(ratio, 1.0), RMS_CLAMP)
                    coarse_k = coarse_k * ratio
                score = tl.sum(q * coarse_k, 0) * SCALE + tl.log(float(P))
                next_max = tl.maximum(maximum, score)
                old_scale = tl.exp(maximum - next_max)
                coarse_probability = tl.exp(score - next_max)
                denominator = denominator * old_scale + coarse_probability
                accumulator = accumulator * old_scale + coarse_probability * coarse_v
                maximum = next_max
    result = accumulator / tl.maximum(denominator, 1.0e-30)
    tl.store(Out + (query * HQ + head) * DV + vd, result, mask=vd < DV)


class FullAttLoDState:
    """Dense paged GQA exact/coarse composition with fixed-address side storage.

    Summary writes must follow native KV writes on the same stream. Call
    ``invalidate`` before any consumer sees recycled blocks, then rebuild.
    ``valid_tokens`` is per physical block. Only complete summary pages are
    consumed approximately; incomplete pages, selected pages and pages
    intersecting sink/local windows are exact.
    The latter may conservatively open a whole boundary page. Under residual
    'none', unselected distant pages are dropped regardless of summary validity.
    Metadata must identify valid resident cache blocks; invalid mappings are
    skipped for memory safety, not treated as meaningful attention inputs.

    Native K/V use logical [blocks, block_tokens, kv_heads, D] with arbitrary
    PyTorch strides, including packed K/V slices and HND/NHD views. Query views
    may also be strided. No contiguous cache/query copy is materialized.
    K and V may have independently sized value dimensions. Strides specialize
    kernels: warm each layout before capturing graphs. Native FP8 tensors
    accept explicit scalar, per-head or per-token/head dequantization scales.
    Packed codecs, model hooks and incremental dirty-block maintenance remain
    separate integration work. No speedup is claimed for this baseline kernel.
    """

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        page_size: int,
        kv_heads: int,
        key_dim: int,
        value_dim: int,
        queries: int,
        query_heads: int,
        selected_pages: int,
        device: torch.device,
        *,
        summary_dtype: torch.dtype = torch.bfloat16,
    ):
        self.reservation = FullAttLoDReservation(
            block_size,
            page_size,
            kv_heads,
            key_dim,
            value_dim,
            2 if summary_dtype == torch.bfloat16 else 4,
        )
        if any(
            type(x) is not int or x <= 0
            for x in (num_blocks, queries, query_heads, selected_pages)
        ):
            raise ValueError("LoD attention dimensions must be positive integers")
        if page_size & (page_size - 1) or query_heads % kv_heads:
            raise ValueError(
                "LoD attention requires power-of-two pages and divisible GQA heads"
            )
        if summary_dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("LoD summaries must be bf16 or fp32")
        if max(kv_heads, query_heads, block_size // page_size) > 65535:
            raise ValueError("LoD attention grid exceeds supported dimensions")
        if (
            page_size
            * max(1 << (key_dim - 1).bit_length(), 1 << (value_dim - 1).bit_length())
            > 65536
        ):
            raise ValueError("LoD attention page tile exceeds 65536 elements")
        self.num_blocks, self.queries, self.query_heads = (
            num_blocks,
            queries,
            query_heads,
        )
        if selected_pages > 65536:
            raise ValueError("LoD page selection tile exceeds 65536 elements")
        self.selected_pages = selected_pages
        shape = (num_blocks, block_size // page_size, kv_heads)
        self.mean_k = torch.empty((*shape, key_dim), device=device, dtype=summary_dtype)
        self.mean_v = torch.empty(
            (*shape, value_dim), device=device, dtype=summary_dtype
        )
        self.rms = torch.empty(shape, device=device, dtype=torch.float32)
        # Counts start invalid, so attention falls back to exact pages until rebuild.
        self.counts = torch.zeros(shape, device=device, dtype=torch.int32)
        self.output = torch.empty(
            (queries, query_heads, value_dim), device=device, dtype=torch.float32
        )

    def _validate_cache(self, keys: torch.Tensor, values: torch.Tensor) -> None:
        """Check native layout metadata without synchronizing device data."""
        r = self.reservation
        shape = (self.num_blocks, r.block_size, r.kv_heads)
        if keys.shape != (*shape, r.key_dim) or values.shape != (*shape, r.value_dim):
            raise ValueError("LoD full attention native cache geometry mismatch")
        if any(
            t.dtype
            not in (
                torch.float32,
                torch.float16,
                torch.bfloat16,
                torch.float8_e4m3fn,
                torch.float8_e4m3fnuz,
                torch.float8_e5m2,
                torch.float8_e5m2fnuz,
            )
            for t in (keys, values)
        ):
            raise ValueError("LoD full attention requires native floating-point caches")
        self._validate_device(keys, values, contiguous=False)

    def _validate_device(self, *tensors: torch.Tensor, contiguous: bool = True) -> None:
        """Validate device and (for metadata/scales) contiguous storage."""
        if not self.output.is_cuda or any(
            t.device != self.output.device or (contiguous and not t.is_contiguous())
            for t in tensors
        ):
            raise ValueError(
                "LoD full attention device or required contiguity mismatch"
            )
        if torch.accelerator.current_device_index() != self.output.device.index:
            raise ValueError("LoD full attention workspace GPU must be current")

    def _scale_mode(self, cache: torch.Tensor, scale: torch.Tensor | None) -> int:
        """Resolve scale layout from host metadata; never read scale values.

        FP8 caches require explicit dequantization scales. Supported FP32 scale
        layouts: one scalar, [kv_heads], or [blocks, block_tokens, kv_heads].
        Scales must be finite and positive, and must remain stable between
        summary maintenance and attention. Change them in-place before replay.
        """
        if scale is None:
            if cache.dtype not in (torch.float32, torch.float16, torch.bfloat16):
                raise ValueError("LoD FP8 caches require explicit scale tensors")
            return 0
        self._validate_device(scale)
        if scale.dtype != torch.float32:
            raise ValueError("LoD cache scales must be FP32")
        if scale.numel() == 1:
            return 1
        r = self.reservation
        if scale.shape == (self.num_blocks, r.block_size, r.kv_heads):
            return 2
        if scale.shape == (r.kv_heads,):
            return 3
        raise ValueError("LoD cache scale must be scalar, per-head or per-token/head")

    def invalidate(self) -> None:
        """Invalidate summaries before block recycling or cache replacement.

        This conservative graph-safe hook clears all counts without reallocating
        buffers. Mean/RMS consumers fall back to exact pages until rebuild.
        A later dirty-block implementation can invalidate only recycled blocks.
        """
        self.counts.zero_()

    def rebuild(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        valid_tokens: torch.Tensor,
        *,
        key_scale: torch.Tensor | None = None,
        value_scale: torch.Tensor | None = None,
        written_slots: torch.Tensor | None = None,
    ) -> None:
        """Publish physical summaries after native writes, without host reads.

        Without ``written_slots``, rebuild the pool using valid counts. With
        slots, update only written pages; valid_tokens is then unused. Each
        physical page's writes must form one contiguous, increasing slot run,
        as in a packed scheduler batch with exclusive writable pages. Negative
        graph-padding slots are allowed only between page runs or at the tail,
        never inside a page run. The final slot determines the visible
        prefix, including on block reuse or speculative rollback. Callers must
        list EVERY native write and rebuild after external cache imports or
        changes to dequantization scales. Unwritten pages remain unchanged.
        """
        self._validate_cache(keys, values)
        km = self._scale_mode(keys, key_scale)
        vm = self._scale_mode(values, value_scale)
        self._validate_device(valid_tokens)
        if valid_tokens.shape != (self.num_blocks,) or valid_tokens.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError(
                "LoD full attention requires per-block integer valid token counts"
            )
        r = self.reservation
        if written_slots is not None:
            self._validate_device(written_slots)
            if written_slots.ndim != 1 or written_slots.dtype not in (
                torch.int32,
                torch.int64,
            ):
                raise ValueError("LoD written slots must be a flat integer tensor")
            if written_slots.numel() == 0:
                return
        grid = (
            (self.num_blocks, r.block_size // r.page_size, r.kv_heads)
            if written_slots is None
            else (written_slots.numel(), 1, r.kv_heads)
        )
        _lod_full_summarize[grid](
            keys,
            values,
            valid_tokens,
            self.mean_k,
            self.mean_v,
            self.rms,
            self.counts,
            keys if key_scale is None else key_scale,
            values if value_scale is None else value_scale,
            km,
            vm,
            r.block_size,
            r.page_size,
            r.kv_heads,
            r.key_dim,
            r.value_dim,
            triton.next_power_of_2(r.key_dim),
            triton.next_power_of_2(r.value_dim),
            *keys.stride(),
            *values.stride(),
            valid_tokens if written_slots is None else written_slots,
            0 if written_slots is None else written_slots.numel(),
            self.num_blocks,
            written_slots is not None,
        )

    def attend(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        lengths: torch.Tensor,
        selected: torch.Tensor,
        *,
        scale: float,
        residual: str = "mean",
        sink_tokens: int = 0,
        local_tokens: int = 0,
        min_active_tokens: int = 0,
        rms_scale_max: float | None = None,
        key_scale: torch.Tensor | None = None,
        value_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return borrowed FP32 outputs; selections are logical page IDs (-1 pads)."""
        import math

        self._validate_cache(keys, values)
        km = self._scale_mode(keys, key_scale)
        vm = self._scale_mode(values, value_scale)
        self._validate_device(queries, contiguous=False)
        self._validate_device(block_table, requests, lengths, selected)
        r = self.reservation
        if queries.shape != (
            self.queries,
            self.query_heads,
            r.key_dim,
        ) or queries.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError("LoD full attention query geometry/dtype mismatch")
        if (
            block_table.ndim != 2
            or min(block_table.shape) <= 0
            or requests.shape != (self.queries,)
            or lengths.shape != (self.queries,)
            or selected.shape != (self.queries, self.query_heads, self.selected_pages)
            or any(
                t.dtype not in (torch.int32, torch.int64)
                for t in (block_table, requests, lengths, selected)
            )
        ):
            raise ValueError("LoD full attention metadata geometry/dtype mismatch")
        if residual not in ("mean", "rms", "none") or not math.isfinite(scale):
            raise ValueError(
                "LoD full attention requires finite scale and valid residual policy"
            )
        if any(
            type(x) is not int or x < 0
            for x in (sink_tokens, local_tokens, min_active_tokens)
        ):
            raise ValueError(
                "LoD full attention token bounds must be nonnegative integers"
            )
        if rms_scale_max is not None and (
            not math.isfinite(rms_scale_max) or rms_scale_max < 1
        ):
            raise ValueError("LoD full attention RMS clamp must be finite and >= 1")
        _lod_full_attention[(self.queries, self.query_heads)](
            queries,
            keys,
            values,
            self.mean_k,
            self.mean_v,
            self.rms,
            self.counts,
            block_table,
            requests,
            lengths,
            selected,
            self.output,
            keys if key_scale is None else key_scale,
            values if value_scale is None else value_scale,
            km,
            vm,
            *block_table.shape,
            self.num_blocks,
            r.block_size,
            r.page_size,
            r.kv_heads,
            self.query_heads,
            r.key_dim,
            r.value_dim,
            triton.next_power_of_2(r.key_dim),
            triton.next_power_of_2(r.value_dim),
            self.selected_pages,
            triton.next_power_of_2(self.selected_pages),
            scale,
            residual,
            sink_tokens,
            local_tokens,
            min_active_tokens,
            rms_scale_max or 0.0,
            *queries.stride(),
            *keys.stride(),
            *values.stride(),
        )
        return self.output
