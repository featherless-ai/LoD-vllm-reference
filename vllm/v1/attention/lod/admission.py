# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device-side centroid admission from logical statistics or dense native KV."""

import math

import torch

from vllm.triton_utils import tl, triton

from .codecs import LoDKVCodecRegistry
from .full_attn import _lod_full_scale
from .progress import LoDCentroidProgress
from .refine import LOD_INDEX_FLOAT_DTYPES, lod_index_scale_mode


@triton.jit(do_not_specialize=["R", "SOURCE_UNITS"])
def _lod_gather_admission(
    Sums,
    RMS,
    Counts,
    Lengths,
    Generations,
    OldGeneration,
    Coverage,
    Wanted,
    Ends,
    Available,
    OutSums,
    OutRMS,
    OutCounts,
    Targets,
    R,
    SOURCE_UNITS,
    N: tl.constexpr,
    D: tl.constexpr,
    TD: tl.constexpr,
    U: tl.constexpr,
    MAX: tl.constexpr,
    MIN_C: tl.constexpr,
    CAP: tl.constexpr,
    GROWTH: tl.constexpr,
    LOCAL_BATCH: tl.constexpr = False,
    REQUEST_HEADS: tl.constexpr = 1,
):
    row = tl.program_id(0).to(tl.int64)
    request = row // REQUEST_HEADS
    wanted = tl.load(Generations + request, mask=request < R, other=-1)
    length = tl.load(Lengths + request, mask=request < R, other=0).to(tl.int64)
    old = tl.load(OldGeneration + row)
    base = tl.where(wanted != old, 0, tl.load(Coverage + row)).to(tl.int64)
    next_end = base + N * U
    ready = (wanted >= 0) & (length >= 0) & (length <= MAX) & (next_end <= length)
    end = tl.where(ready, next_end, base)
    unit = tl.arange(0, N)
    if not LOCAL_BATCH:
        unit += base // U
    count = tl.load(
        Counts + row * SOURCE_UNITS + unit, mask=ready & (unit < SOURCE_UNITS), other=0
    )
    complete = tl.sum((count == U).to(tl.int32), 0) == N
    # A claimed available interval with holes/partial units is a transaction
    # error, not a partial merge. Prepare sees available=-1 and latches status 1.
    bad = (length < 0) | (length > MAX) | (ready & ~complete)
    tl.store(Wanted + row, wanted)
    tl.store(Ends + row, end)
    tl.store(Available + row, tl.where(bad, -1, length))
    dim = tl.arange(0, TD)
    values = tl.load(
        Sums + (row * SOURCE_UNITS + unit[:, None]) * D + dim[None, :],
        mask=ready & complete & (unit[:, None] < SOURCE_UNITS) & (dim[None, :] < D),
        other=0.0,
    )
    rms = tl.load(
        RMS + row * SOURCE_UNITS + unit,
        mask=ready & complete & (unit < SOURCE_UNITS),
        other=0.0,
    )
    tl.store(
        OutSums + (row * N + tl.arange(0, N)[:, None]) * D + dim[None, :],
        values,
        mask=dim[None, :] < D,
    )
    tl.store(OutRMS + row * N + tl.arange(0, N), rms)
    tl.store(
        OutCounts + row * N + tl.arange(0, N), tl.where(ready & complete, count, 0)
    )
    target = tl.ceil(GROWTH * tl.sqrt(tl.maximum(end, 0).to(tl.float32)))
    # Clamp in floating point before integer conversion, even for huge growth.
    tl.store(Targets + row, tl.minimum(CAP, tl.maximum(MIN_C, target)).to(tl.int32))


@triton.jit(do_not_specialize=["R", "BLOCKS", "COLS"])
def _lod_gather_native_units(
    Keys,
    Table,
    Lengths,
    Generations,
    OldGeneration,
    Coverage,
    Sums,
    RMS,
    Counts,
    R,
    BLOCKS,
    COLS,
    K0: tl.constexpr,
    K1: tl.constexpr,
    K2: tl.constexpr,
    T0: tl.constexpr,
    T1: tl.constexpr,
    B: tl.constexpr,
    N: tl.constexpr,
    U: tl.constexpr,
    D: tl.constexpr,
    TD: tl.constexpr,
    TT: tl.constexpr,
    MAX: tl.constexpr,
    NULL: tl.constexpr,
    Scale,
    SCALE_MODE: tl.constexpr,
    HEADS: tl.constexpr,
    KH: tl.constexpr,
    LOADER: tl.constexpr,
):
    # Each program stages only one admission unit. Loop over bounded token
    # tiles so large chunk units do not require an enormous register tile.
    row = tl.program_id(0).to(tl.int64)
    unit = tl.program_id(1).to(tl.int64)
    request, head = row // HEADS, row % HEADS
    wanted = tl.load(Generations + request, mask=request < R, other=-1)
    length = tl.load(Lengths + request, mask=request < R, other=0).to(tl.int64)
    old = tl.load(OldGeneration + row)
    base = tl.where(wanted != old, 0, tl.load(Coverage + row)).to(tl.int64)
    ready = (wanted >= 0) & (length >= 0) & (length <= MAX)
    ready &= (base + N * U <= length) & (base >= 0)
    # A short table cannot supply the claimed interval. Avoid walking an
    # arbitrarily large unit (also on inactive / not-yet-ready replay rows).
    ready &= base + N * U <= COLS.to(tl.int64) * B
    if LOADER is not None:
        # Normal progress always advances N*U from zero. Fail closed if a
        # restored/corrupted coverage violates the single-packet unit proof.
        ready &= base % U == 0
    dim = tl.arange(0, TD)
    if not ready:
        tl.store(Sums + (row * N + unit) * D + dim, 0.0, mask=dim < D)
        tl.store(RMS + row * N + unit, 0.0)
        tl.store(Counts + row * N + unit, 0)
        return
    sums = tl.full((TD,), 0, tl.float32)
    rms = tl.full((), 0, tl.float32)
    count = tl.full((), 0, tl.int32)
    for tile in range(tl.cdiv(U, TT)):
        # Counting tiles avoids overflowing an int32 token-loop induction
        # variable when a unit approaches the supported int32 token limit.
        offset = tile.to(tl.int64) * TT + tl.arange(0, TT)
        token = base + unit * U + offset
        logical = token // B
        physical = tl.load(
            Table + request * T0 + logical * T1,
            mask=ready & (offset < U) & (logical >= 0) & (logical < COLS),
            other=-1,
        ).to(tl.int64)
        valid = ready & (offset < U) & (physical >= 0) & (physical < BLOCKS)
        valid &= physical != NULL
        if LOADER is not None:
            # Each packed admission unit fits one physical codec packet. The
            # first lane identifies it, including when this unit uses multiple
            # bounded token tiles. Invalid mappings stay fully masked.
            physical_block = tl.sum(tl.where(tl.arange(0, TT) == 0, physical, 0), 0)
            value = LOADER(
                Keys, physical_block, token % B, dim, valid, dim < D, K0, K1, K2, D
            )
        else:
            value = tl.load(
                Keys
                + physical[:, None] * K0
                + (token % B)[:, None] * K1
                + head * KH
                + dim[None, :] * K2,
                mask=valid[:, None] & (dim[None, :] < D),
                other=0.0,
            ).to(tl.float32)
        # Scale indexing follows logical physical-block/token coordinates,
        # independently of the key view's element strides.
        scale = _lod_full_scale(
            Scale,
            (physical * B + token % B) * HEADS + head,
            head,
            valid,
            SCALE_MODE,
        )
        # Treat invalid scales as missing source tokens. Transaction preflight
        # then rejects the whole interval without host reads or partial merges.
        valid &= (scale > 0.0) & (scale < float("inf"))
        value = tl.where(valid[:, None], value * scale[:, None], 0.0)
        sums += tl.sum(value, 0)
        rms += tl.sum(tl.sqrt(tl.sum(value * value, 1) / D), 0)
        count += tl.sum(valid.to(tl.int32), 0)
    tl.store(Sums + (row * N + unit) * D + dim, sums, mask=dim < D)
    tl.store(RMS + row * N + unit, rms)
    tl.store(Counts + row * N + unit, count)


class LoDCentroidAdmission:
    """Stage at most one contiguous admission per request slot, entirely on GPU.

    The logical advance entry point takes raw FP32 key sums/RMS sums and int32
    counts indexed by logical unit, e.g. request-local LoDPageBuffers or
    LoDChunkBuffers (not rescaled representatives or physical-block arrays).
    advance_native instead gathers a bounded batch from the parent's block table
    and dense keys, reusing the same staging storage. Each unit must contain
    exactly progress.unit_tokens tokens. Incomplete final batches remain tail
    for the router; holes inside an advertised complete interval invalidate it.

    Generations must change on slot replacement, prefix replacement, truncation
    or changes to admitted keys/scales. Missing trailing slots become inactive.
    Call repeatedly to catch up a long prefix; no host reads or hidden catch-up
    loop occur here. All sources must remain stable through this call, on the
    hierarchy's current stream. This class does not own scheduler slot identity.
    Lengths bound the committed, immutable source prefix: do not include
    speculative tokens that may be replaced without a generation change.
    Negative or over-capacity lengths invalidate the row, rather than truncate.
    This adapter owns wanted_generation/ends/available; manually staged values
    are overwritten. Each call advances, including warmup/capture replays with
    live metadata; use inactive generations when warming a pristine state.
    Target growth uses FP32 sqrt, clamped to the hierarchy's reserved capacity.
    """

    def __init__(
        self, progress: LoDCentroidProgress, *, min_centroids: int, growth_factor: float
    ):
        h = progress.hierarchy
        if type(min_centroids) is not int or not 1 <= min_centroids <= h.capacity:
            raise ValueError("LoD admission minimum must fit centroid capacity")
        if (
            type(growth_factor) not in (int, float)
            or growth_factor <= 0
            or growth_factor > torch.finfo(torch.float32).max
            or not math.isfinite(growth_factor)
        ):
            raise ValueError("LoD admission growth must be finite and positive")
        self.progress = progress
        self.min_centroids, self.growth_factor = min_centroids, float(growth_factor)
        device = h.sums.device
        self.sums = torch.empty(
            (h.rows, h.units, h.head_dim), device=device, dtype=torch.float32
        )
        self.rms = torch.empty((h.rows, h.units), device=device, dtype=torch.float32)
        self.counts = torch.empty((h.rows, h.units), device=device, dtype=torch.int32)
        self.targets = torch.empty(h.rows, device=device, dtype=torch.int32)

    def advance(
        self,
        sums: torch.Tensor,
        rms: torch.Tensor,
        counts: torch.Tensor,
        lengths: torch.Tensor,
        generations: torch.Tensor,
    ) -> torch.Tensor:
        """Return borrowed assignments after staging and committing one interval."""
        p, h = self.progress, self.progress.hierarchy
        if (
            sums.ndim != 3
            or sums.shape[0] != h.rows
            or sums.shape[2] != h.head_dim
            or sums.shape[1] < p.max_units
            or rms.shape != sums.shape[:2]
            or counts.shape != rms.shape
            or sums.dtype != torch.float32
            or rms.dtype != torch.float32
            or counts.dtype != torch.int32
            or lengths.ndim != 1
            or lengths.shape[0] > h.rows
            or generations.shape != lengths.shape
            or lengths.dtype not in (torch.int32, torch.int64)
            or generations.dtype != torch.int64
        ):
            raise ValueError("LoD admission logical source/scheduler geometry mismatch")
        tensors = (sums, rms, counts, lengths, generations)
        if not sums.is_cuda or any(
            t.device != h.sums.device or not t.is_contiguous() for t in tensors
        ):
            raise ValueError("LoD admission requires contiguous tensors on one GPU")
        if torch.accelerator.current_device_index() != sums.device.index:
            raise ValueError("LoD admission workspace GPU must be current")
        return self._commit(sums, rms, counts, lengths, generations)

    def advance_native(
        self,
        keys: torch.Tensor,
        block_table: torch.Tensor,
        lengths: torch.Tensor,
        generations: torch.Tensor,
        *,
        null_block_id: int,
        key_scale: torch.Tensor | None = None,
        codec_name: str | None = None,
    ) -> torch.Tensor:
        """Gather the next batch directly from parent KV blocks.

        Keys are a possibly strided [physical_blocks, block_tokens, head_dim]
        view, or [physical_blocks, block_tokens, kv_heads, head_dim] for full
        attention. Full-attention progress rows are request-major then KV-head;
        row capacity must be divisible by kv_heads. Each head has an independent
        transaction. Parent lengths, epochs and block tables stay request-local:
        no repeated scheduler vectors or secondary block table are allocated.
        Full scales are scalar, [kv_heads], or [blocks, block_tokens, kv_heads],
        matching the full-attention cache contract. No full-context materialization
        or additional persistent storage is needed. Raw FP32 sums and token RMS
        sums preserve unit weighting.
        Invalid mappings, including an explicitly supplied null block, make the
        entire claimed interval fail preflight. The null-block policy is required:
        pass 0 for native pools reserving block 0, or -1 only for pools without a
        reserved null block. Inputs must not alias this admission chain's storage.
        Rank-three keys retain the indexer's FP32 scalar/per-token scale contract.
        FP8 requires a scale for either layout. Named rank-three packed codecs
        load tiles directly, with embedded scales and no dense materialization;
        admission units must fit within one logical codec block. Packed GQA is
        not supported. Nonpositive/nonfinite external scales invalidate the
        admission interval on device, using the missing-source transaction path.
        Producers must supply strictly positive scales even for zero-valued keys.
        This guard does not sanitize other consumers of an invalid parent cache.
        Changing scales affecting admitted keys requires a generation change or
        invalidation, even when the scale tensor keeps the same address. Changes
        to KV-head count/order likewise require invalidation or a fresh chain.
        All generation, immutable-prefix and stream contracts of advance apply.
        """
        p, h = self.progress, self.progress.hierarchy
        packed = keys.dtype == torch.uint8
        heads = keys.shape[2] if keys.ndim == 4 else 1
        if (
            keys.ndim not in (3, 4)
            or heads <= 0
            or h.rows % heads
            or keys.shape[0] <= 0
            or keys.shape[1] <= 0
            or (not packed and keys.shape[-1] != h.head_dim)
            or (not packed and keys.dtype not in LOD_INDEX_FLOAT_DTYPES)
            or (packed and keys.ndim != 3)
            or block_table.ndim != 2
            or block_table.dtype != torch.int32
            or lengths.ndim != 1
            or lengths.shape[0] * heads > h.rows
            or block_table.shape[0] < lengths.shape[0]
            or generations.shape != lengths.shape
            or lengths.dtype not in (torch.int32, torch.int64)
            or generations.dtype != torch.int64
            or type(null_block_id) is not int
            or not -1 <= null_block_id < keys.shape[0]
        ):
            raise ValueError(
                "LoD native admission dense source/scheduler geometry mismatch"
            )
        loader = None
        block, k0, k1, k2 = (
            keys.shape[1],
            keys.stride(0),
            keys.stride(1),
            keys.stride(-1),
        )
        if packed:
            codec, k0, k1, k2, block = LoDKVCodecRegistry.resolve(
                keys, h.head_dim, codec_name=codec_name
            )
            if key_scale is not None:
                raise ValueError("LoD packed codecs already apply their own scales")
            if block <= 0 or block % p.unit_tokens:
                raise ValueError(
                    "LoD packed admission units must fit within codec blocks"
                )
            loader, scale_mode = codec.triton_load_k_tile, 0
        elif codec_name is not None:
            raise ValueError("LoD direct admission codec requires packed bytes")
        elif keys.ndim == 3 or key_scale is None or key_scale.numel() == 1:
            scale_mode = lod_index_scale_mode(keys, key_scale)
        else:
            # Scale coordinates are logical, independent of K/V element strides.
            if (
                key_scale.device != keys.device
                or key_scale.dtype != torch.float32
                or not key_scale.is_contiguous()
            ):
                raise ValueError(
                    "LoD full admission scales must be contiguous FP32 "
                    "on the cache device"
                )
            if key_scale.shape == keys.shape[:3]:
                scale_mode = 2
            elif key_scale.shape == (heads,):
                scale_mode = 3
            else:
                raise ValueError(
                    "LoD full admission scale must be scalar, "
                    "per-head or per-token/head"
                )
        tensors = (keys, block_table, lengths, generations)
        if key_scale is not None:
            tensors += (key_scale,)
        if not keys.is_cuda or any(t.device != h.sums.device for t in tensors):
            raise ValueError("LoD native admission requires tensors on one GPU")
        if not lengths.is_contiguous() or not generations.is_contiguous():
            raise ValueError(
                "LoD native admission requires contiguous scheduler vectors"
            )
        if torch.accelerator.current_device_index() != keys.device.index:
            raise ValueError("LoD admission workspace GPU must be current")
        # Validate before the gather writes into owned buffers; _commit validates
        # again before publishing metadata. Both launches use the consumer stream.
        h.validate_inputs(
            self.sums, self.rms, self.counts, self.targets, p.active, p.reset
        )
        # Reject even disjoint views of owned storage: native gathering writes
        # staging in parallel, and later transaction kernels mutate chain state.
        owned = {
            t.untyped_storage().data_ptr()
            for owner in (self, p, h)
            for t in vars(owner).values()
            if isinstance(t, torch.Tensor)
        }
        if any(t.untyped_storage().data_ptr() in owned for t in tensors):
            raise ValueError("LoD native admission inputs must not alias owned storage")
        td = triton.next_power_of_2(h.head_dim)
        tt = min(128, triton.next_power_of_2(p.unit_tokens), max(1, 8192 // td))
        _lod_gather_native_units[(h.rows, h.units)](
            keys,
            block_table,
            lengths,
            generations,
            p.generation,
            p.coverage,
            self.sums,
            self.rms,
            self.counts,
            lengths.shape[0],
            keys.shape[0],
            block_table.shape[1],
            k0,
            k1,
            k2,
            *block_table.stride(),
            block,
            h.units,
            p.unit_tokens,
            h.head_dim,
            td,
            tt,
            p.max_tokens,
            null_block_id,
            keys if key_scale is None else key_scale,
            scale_mode,
            heads,
            keys.stride(2) if keys.ndim == 4 else 0,
            loader,
        )
        return self._commit(
            self.sums,
            self.rms,
            self.counts,
            lengths,
            generations,
            local_batch=True,
            request_heads=heads,
        )

    def _commit(
        self,
        sums,
        rms,
        counts,
        lengths,
        generations,
        *,
        local_batch=False,
        request_heads=1,
    ):
        """Shared transaction preflight, also checking native staged unit counts."""
        p, h = self.progress, self.progress.hierarchy
        # Validate owned staging before changing any transaction metadata.
        h.validate_inputs(
            self.sums, self.rms, self.counts, self.targets, p.active, p.reset
        )
        _lod_gather_admission[(h.rows,)](
            sums,
            rms,
            counts,
            lengths,
            generations,
            p.generation,
            p.coverage,
            p.wanted_generation,
            p.ends,
            p.available,
            self.sums,
            self.rms,
            self.counts,
            self.targets,
            lengths.shape[0],
            sums.shape[1],
            h.units,
            h.head_dim,
            triton.next_power_of_2(h.head_dim),
            p.unit_tokens,
            p.max_tokens,
            self.min_centroids,
            h.capacity,
            self.growth_factor,
            LOCAL_BATCH=local_batch,
            REQUEST_HEADS=request_heads,
        )
        return p.update(self.sums, self.rms, self.counts, self.targets)
