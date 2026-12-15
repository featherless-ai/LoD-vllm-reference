# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Weighted chunk reductions with independent page/chunk storage policies."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from vllm.triton_utils import tl, triton

from .pages import LoDPageBuffers

if TYPE_CHECKING:
    from .config import LoDGeometry


@triton.jit
def _lod_chunk_cache_key(
    Table,
    row,
    chunk,
    TS: tl.constexpr,
    TC: tl.constexpr,
    BLOCKS: tl.constexpr,
    B: tl.constexpr,
    C: tl.constexpr,
):
    # A large chunk's final physical block identifies its ordered prefix.
    logical_block = (chunk * C + C - 1) // B
    physical = tl.load(
        Table + row * TS + logical_block, mask=logical_block < TC, other=-1
    ).to(tl.int64)
    if C <= B:  # noqa: SIM108 - specialize the two physical cache layouts.
        key = physical * (B // C) + (chunk * C % B) // C
    else:
        key = physical
    return key, (physical >= 0) & (physical < BLOCKS)


@triton.jit
def _lod_claim_chunks(
    Table,
    Lengths,
    Owners,
    CHUNKS: tl.constexpr,
    MAX: tl.constexpr,
    TS: tl.constexpr,
    TC: tl.constexpr,
    BLOCKS: tl.constexpr,
    B: tl.constexpr,
    C: tl.constexpr,
):
    unit = tl.program_id(0).to(tl.int64)
    row, chunk = unit // CHUNKS, unit % CHUNKS
    length = tl.minimum(tl.maximum(tl.load(Lengths + row), 0), MAX)
    if (chunk + 1) * C <= length:
        key, valid = _lod_chunk_cache_key(Table, row, chunk, TS, TC, BLOCKS, B, C)
        if valid:
            # Shared prefixes can appear in several request rows. A single
            # deterministic owner writes each physical summary, avoiding races.
            tl.atomic_min(Owners + key, unit.to(tl.int32))


@triton.jit
def _lod_reduce_chunk_pages(
    Sums,
    RMS,
    Counts,
    Table,
    Lengths,
    Owners,
    OutSums,
    OutRMS,
    OutCounts,
    Representatives,
    CHUNKS: tl.constexpr,
    MAX: tl.constexpr,
    SOURCE_PAGES: tl.constexpr,
    PAGE_ROWS: tl.constexpr,
    TS: tl.constexpr,
    TC: tl.constexpr,
    BLOCKS: tl.constexpr,
    B: tl.constexpr,
    P: tl.constexpr,
    C: tl.constexpr,
    PC: tl.constexpr,
    D: tl.constexpr,
    TD: tl.constexpr,
    PHYSICAL_PAGES: tl.constexpr,
    PHYSICAL_CHUNKS: tl.constexpr,
    USE_RMS: tl.constexpr,
    CLAMP: tl.constexpr,
):
    unit = tl.program_id(0).to(tl.int64)
    row, chunk = unit // CHUNKS, unit % CHUNKS
    length = tl.minimum(tl.maximum(tl.load(Lengths + row), 0), MAX)
    if PHYSICAL_CHUNKS:
        if (chunk + 1) * C > length:
            return
        output, valid_output = _lod_chunk_cache_key(
            Table, row, chunk, TS, TC, BLOCKS, B, C
        )
        owner = tl.load(Owners + output, mask=valid_output, other=-1)
        if (~valid_output) | (owner != unit):
            return
    else:
        output = unit
    relative = tl.arange(0, PC)
    page = chunk * PC + relative
    token = page * P
    valid = token < length
    if PHYSICAL_PAGES:
        physical = tl.load(
            Table + row * TS + token // B, mask=valid & (token // B < TC), other=-1
        ).to(tl.int64)
        valid = valid & (physical >= 0) & (physical < PAGE_ROWS)
        source = physical * SOURCE_PAGES + (token % B) // P
    else:
        valid = valid & (page < SOURCE_PAGES)
        source = row * SOURCE_PAGES + page
    count = tl.load(Counts + source, mask=valid, other=0)
    # Never aggregate a physical summary that includes tokens future to this
    # query row. The caller must handle the excluded partial page exactly.
    valid = valid & (count > 0) & (count == tl.minimum(P, length - token))
    # A request-local count denotes a contiguous leading prefix, not an
    # arbitrary subset. Stop at the first absent/stale/future page; otherwise
    # exact tail fallback at start + count could double-count later pages.
    stops = (~(valid & (count == P))).to(tl.int32)
    valid = valid & (tl.cumsum(stops, 0) - stops == 0)
    count = tl.where(valid, count, 0)
    dim = tl.arange(0, TD)
    sums = tl.load(
        Sums + source[:, None] * D + dim[None, :],
        mask=valid[:, None] & (dim[None, :] < D),
        other=0.0,
    )
    norms = tl.load(RMS + source, mask=valid, other=0.0)
    total = tl.sum(count, 0)
    key_sum = tl.sum(sums, 0)
    rms_sum = tl.sum(norms, 0)
    if PHYSICAL_CHUNKS:
        # Only sealed, fully represented chunks are cacheable. Missing/stale
        # pages leave the output invalid instead of publishing partial state.
        complete = total == C
        total = tl.where(complete, total, 0)
        key_sum = tl.where(complete, key_sum, 0.0)
        rms_sum = tl.where(complete, rms_sum, 0.0)
    mean = key_sum / tl.maximum(total, 1)
    if USE_RMS:
        ratio = (rms_sum / tl.maximum(total, 1)) / tl.maximum(
            tl.sqrt(tl.sum(mean * mean, 0) / D), 1.0e-30
        )
        if CLAMP > 0:
            ratio = tl.minimum(tl.maximum(ratio, 1.0), CLAMP)
        mean *= ratio
    tl.store(OutSums + output * D + dim, key_sum, mask=dim < D)
    tl.store(OutRMS + output, rms_sum)
    tl.store(OutCounts + output, total)
    tl.store(Representatives + output * D + dim, mean, mask=dim < D)


class LoDChunkBuffers:
    """Fixed-address chunk statistics reduced from raw page sums/counts.

    Page and chunk policies are independent: all four rebuild/cache combinations
    are supported. Request-local outputs include partial chunks. Cached outputs
    publish only complete chunks and use physical parent-block storage. Chunks
    <= block_size are packed within each block; larger chunks use their final
    physical block as leader. No additional block table is created.

    Leader identity requires the parent's prefix-cache guarantee: sharing a
    physical leader implies the same ordered prefix. Shared requests must also
    have identical source statistics. The caller must rebuild/restore pages
    before reducing chunks and serialize producers/consumers on one stream.
    This baseline invalidates and rebuilds all chunk counts, not incremental
    dirty tracking or cross-request snapshot transfer.
    """

    def __init__(
        self,
        batch_size: int,
        max_tokens: int,
        head_dim: int,
        config: LoDGeometry,
        device: torch.device,
        *,
        num_blocks: int | None = None,
    ):
        if any(
            type(x) is not int or x <= 0 for x in (batch_size, max_tokens, head_dim)
        ):
            raise ValueError("LoD chunk dimensions must be positive integers")
        if not config.chunk_enabled:
            raise ValueError("LoD chunk buffers require an enabled chunk tier")
        if config.pages_per_chunk * (1 << (head_dim - 1).bit_length()) > 65536:
            raise ValueError("LoD chunk reduction tile exceeds 65536 elements")
        self.config = config
        self.batch_size, self.max_tokens, self.head_dim = (
            batch_size,
            max_tokens,
            head_dim,
        )
        self.chunks = (max_tokens + config.chunk_size - 1) // config.chunk_size
        if batch_size * self.chunks >= 2147483647:
            raise ValueError("LoD chunk admission grid exceeds int32 owner capacity")
        self.physical = config.chunk_cache_policy == "cache"
        if self.physical:
            if type(num_blocks) is not int or num_blocks <= 0:
                raise ValueError("LoD cached chunks require positive num_blocks")
            shape = (num_blocks, config.chunks_per_kernel_block)
        else:
            shape = (batch_size, self.chunks)
        self.key_sum = torch.empty(
            (*shape, head_dim), device=device, dtype=torch.float32
        )
        self.key_rms_sum = torch.empty(shape, device=device, dtype=torch.float32)
        self.count = torch.zeros(shape, device=device, dtype=torch.int32)
        self.representatives = torch.empty_like(
            self.key_sum,
            dtype=(torch.bfloat16 if config.summary_dtype == "bf16" else torch.float32),
        )
        self.owners = (
            torch.empty(shape, device=device, dtype=torch.int32)
            if self.physical
            else None
        )

    def rebuild_from_pages(
        self,
        pages: LoDPageBuffers,
        visible_lengths: torch.Tensor,
        *,
        block_table: torch.Tensor | None = None,
    ) -> LoDChunkBuffers:
        """Reduce all active request chunks without allocations or host reads.

        Physical chunk consumers must check count == chunk_size. Other entries
        are invalid (zero count), even when their vector storage is stale.
        Request-local counts cover a contiguous leading prefix of each chunk.
        The caller must handle the excluded tail exactly, starting at this
        count (which can be shorter than the visible portion after a missing
        page or a physical page that includes future tokens).
        """
        cfg = self.config
        rows = visible_lengths.numel()
        if (
            visible_lengths.shape != (rows,)
            or rows > self.batch_size
            or not visible_lengths.is_contiguous()
            or visible_lengths.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("LoD chunk lengths must match active request rows")
        if (
            pages.head_dim != self.head_dim
            or pages.config.page_size != cfg.page_size
            or pages.config.kernel_block_size != cfg.kernel_block_size
            or (
                not pages.physical
                and (pages.batch_size < rows or pages.max_tokens < self.max_tokens)
            )
        ):
            raise ValueError("LoD chunk source page geometry mismatch")
        tensors = [visible_lengths, pages.key_sum, pages.key_rms_sum, pages.count]
        needs_table = self.physical or pages.physical
        if needs_table:
            if (
                block_table is None
                or block_table.ndim != 2
                or block_table.shape[0] < rows
                or block_table.shape[1] * cfg.kernel_block_size < self.max_tokens
                or block_table.stride(1) != 1
                or block_table.dtype not in (torch.int32, torch.int64)
            ):
                raise ValueError(
                    "LoD cached tiers require the parent request block table"
                )
            tensors.append(block_table)
        if not self.key_sum.is_cuda or any(
            t.device != self.key_sum.device for t in tensors
        ):
            raise ValueError("LoD chunk inputs must share one GPU")
        if torch.accelerator.current_device_index() != self.key_sum.device.index:
            raise ValueError("LoD chunk workspace GPU must be current")
        if (
            self.physical
            and pages.physical
            and pages.count.shape[0] != self.count.shape[0]
        ):
            raise ValueError("LoD cached page/chunk physical capacities must match")
        table = block_table if needs_table else visible_lengths
        ts = block_table.stride(0) if needs_table else 0
        tc = block_table.shape[1] if needs_table else 0
        blocks = self.count.shape[0] if self.physical else pages.count.shape[0]
        self.count.zero_()
        if self.physical:
            self.owners.fill_(2147483647)
            if rows:
                _lod_claim_chunks[(rows * self.chunks,)](
                    table,
                    visible_lengths,
                    self.owners,
                    self.chunks,
                    self.max_tokens,
                    ts,
                    tc,
                    blocks,
                    cfg.kernel_block_size,
                    cfg.chunk_size,
                )
        if rows:
            _lod_reduce_chunk_pages[(rows * self.chunks,)](
                pages.key_sum,
                pages.key_rms_sum,
                pages.count,
                table,
                visible_lengths,
                self.count if self.owners is None else self.owners,
                self.key_sum,
                self.key_rms_sum,
                self.count,
                self.representatives,
                self.chunks,
                self.max_tokens,
                pages.count.shape[1],
                pages.count.shape[0],
                ts,
                tc,
                blocks,
                cfg.kernel_block_size,
                cfg.page_size,
                cfg.chunk_size,
                cfg.pages_per_chunk,
                self.head_dim,
                triton.next_power_of_2(self.head_dim),
                pages.physical,
                self.physical,
                cfg.key_scaling == "rms",
                cfg.rms_scale_max or 0.0,
            )
        return self
