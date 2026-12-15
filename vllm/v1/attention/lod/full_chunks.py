# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Physical full-attention chunk keys shared by GQA query heads."""

import torch

from vllm.triton_utils import tl, triton

from .chunks import _lod_chunk_cache_key, _lod_claim_chunks
from .full_attn import FullAttLoDState


@triton.jit(do_not_specialize=["N", "NR"])
def _lod_full_chunk_keys(
    Means,
    RMS,
    Counts,
    Table,
    Owners,
    Out,
    OutRMS,
    OutCounts,
    NC: tl.constexpr,
    COLS: tl.constexpr,
    NB: tl.constexpr,
    B: tl.constexpr,
    P: tl.constexpr,
    C: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    TD: tl.constexpr,
    REQUEST_LOCAL: tl.constexpr,
    SOURCE_PAGES: tl.constexpr,
    QueryStarts,
    Lengths,
    N,
    NR,
    INCREMENTAL: tl.constexpr,
):
    unit = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    row, chunk = unit // NC, unit % NC
    if INCREMENTAL:
        # As for page publication, each writable chunk has one request owner.
        # Select the last scheduled query in each logical chunk; retained
        # prefix chunks do not need either ownership scans or recomputation.
        lo, hi = 0, NR
        while lo < hi:
            mid = (lo + hi) // 2
            end = tl.load(QueryStarts + mid + 1)
            right = end <= unit
            lo = tl.where(right, mid + 1, lo)
            hi = tl.where(right, hi, mid)
        row = lo.to(tl.int64)
        if row >= NR:
            return
        begin = tl.load(QueryStarts + row)
        end = tl.load(QueryStarts + row + 1)
        length = tl.load(Lengths + row)
        if (begin < 0) | (begin > unit) | (end > N) | (length < end - begin):
            return
        position = length - (end - begin) + unit - begin
        chunk = position // C
        if ((unit + 1 < end) & ((position + 1) // C == chunk)) | (chunk >= NC):
            return
        # Incomplete chunks always use causal page reductions in the selector.
        if (chunk + 1) * C > length:
            return
    slot, mapped = _lod_chunk_cache_key(Table, row, chunk, COLS, COLS, NB, B, C)
    if INCREMENTAL:
        if ~mapped:
            return
        # A recycled chunk with missing page summaries must not retain a
        # previous owner's validity. Page maintenance precedes this launch.
        tl.store(OutCounts + slot * H + head, 0)
    else:
        owner = tl.load(Owners + slot, mask=mapped, other=-1)
        if (~mapped) | (owner != unit):
            return
    token = chunk * C + tl.arange(0, C // P) * P
    physical = tl.load(
        Table + row * COLS + token // B, mask=token // B < COLS, other=-1
    ).to(tl.int64)
    valid = (physical >= 0) & (physical < NB)
    if REQUEST_LOCAL:
        source = (row * SOURCE_PAGES + token // P) * H + head
        valid &= token // P < SOURCE_PAGES
    else:
        source = (physical * (B // P) + (token % B) // P) * H + head
    count = tl.load(Counts + source, mask=valid, other=0)
    valid &= count == P
    # Publish only whole chunks. Missing pages cannot be represented as a
    # contiguous prefix; the selector recomputes visible pages instead.
    if tl.sum(valid.to(tl.int32), 0) != C // P:
        return
    dim = tl.arange(0, TD)
    mean = tl.load(
        Means + source[:, None] * D + dim[None, :], mask=dim[None, :] < D, other=0.0
    ).to(tl.float32)
    rms = tl.load(RMS + source)
    dest = slot * H + head
    tl.store(Out + dest * D + dim, tl.sum(mean, 0) / (C // P), mask=dim < D)
    tl.store(OutRMS + dest, tl.sum(rms, 0) / (C // P))
    tl.store(OutCounts + dest, C)


class LoDChunkSource:
    """Borrow key-only page statistics without dummy K/V allocations.

    Request-local inputs use request rows and logical pages, but the resulting
    chunks still belong to parent physical blocks. Supply the native block-pool
    capacity separately in that case; it is not the number of request rows.

    The shared reducer flattens its inputs, so sparse [block, page, D] arrays
    already have the same indexing as full-attention arrays with one KV head.
    Keeping the original tensor objects also preserves storage ownership.
    """

    def __init__(
        self,
        means: torch.Tensor,
        rms: torch.Tensor,
        counts: torch.Tensor,
        block_size: int,
        page_size: int,
        *,
        num_blocks: int | None = None,
    ):
        if (
            type(block_size) is not int
            or type(page_size) is not int
            or block_size <= 0
            or page_size <= 0
            or block_size % page_size
            or means.ndim != 3
            or min(means.shape) <= 0
            or (num_blocks is None and means.shape[1] != block_size // page_size)
            or (
                num_blocks is not None
                and (type(num_blocks) is not int or num_blocks <= 0)
            )
            or rms.shape != means.shape[:2]
            or counts.shape != rms.shape
            or means.dtype not in (torch.float32, torch.bfloat16)
            or rms.dtype != torch.float32
            or counts.dtype != torch.int32
        ):
            raise ValueError("LoD key-only chunk source geometry/dtype mismatch")
        self.mean_k, self.rms, self.counts = means, rms, counts
        self.request_local = num_blocks is not None
        self.num_blocks = means.shape[0] if num_blocks is None else num_blocks
        self.key_dim = means.shape[-1]
        self.block_size, self.page_size, self.kv_heads = block_size, page_size, 1
        self._validate_device(means, rms, counts)

    @property
    def reservation(self) -> "LoDChunkSource":
        """Present key geometry to the reducer, without fictitious value storage."""
        return self

    def _validate_device(self, *tensors: torch.Tensor) -> None:
        if not self.mean_k.is_cuda or any(
            t.device != self.mean_k.device or not t.is_contiguous() for t in tensors
        ):
            raise ValueError("LoD chunk source requires contiguous tensors on one GPU")
        if torch.accelerator.current_device_index() != self.mean_k.device.index:
            raise ValueError("LoD chunk source GPU must be current")


class FullAttLoDChunkCache:
    """Complete chunk routing summaries, indexed by the parent's physical blocks.

    Small chunks occupy slots within a block; spanning chunks use their final
    physical block, whose prefix identity is guaranteed by the parent cache.
    One deterministic request owns writes to each shared slot. K representatives
    retain the configured summary dtype; RMS and token counts are FP32/int32.
    Values are unnecessary for routing (residual attention still consumes pages).
    Publish after page maintenance and before any query tiles. By default all
    entries are rebuilt; physical full-attention callers may supply query spans
    to update only written chunks under exclusive scheduler write ownership.
    """

    def __init__(
        self, state: FullAttLoDState | LoDChunkSource, max_tokens: int, chunk_size: int
    ):
        r = state.reservation
        if any(type(x) is not int or x <= 0 for x in (max_tokens, chunk_size)):
            raise ValueError("LoD chunk cache dimensions must be positive integers")
        if (
            chunk_size & (chunk_size - 1)
            or chunk_size % r.page_size
            or (chunk_size % r.block_size and r.block_size % chunk_size)
        ):
            raise ValueError("LoD cached chunks must align with pages/native blocks")
        if chunk_size // r.page_size * triton.next_power_of_2(r.key_dim) > 65536:
            raise ValueError("LoD chunk cache reduction tile exceeds 65536 elements")
        self.request_local = getattr(state, "request_local", False)
        if self.request_local and state.mean_k.shape[1] * r.page_size < max_tokens:
            raise ValueError("LoD chunk source does not cover configured context")
        self.state, self.max_tokens, self.chunk_size = state, max_tokens, chunk_size
        self.chunks = (max_tokens + chunk_size - 1) // chunk_size
        self.slots = max(1, r.block_size // chunk_size)
        shape = (state.num_blocks, self.slots, r.kv_heads)
        self.means = torch.empty(
            (*shape, r.key_dim), dtype=state.mean_k.dtype, device=state.mean_k.device
        )
        self.rms = torch.empty(shape, dtype=torch.float32, device=state.mean_k.device)
        self.counts = torch.zeros(shape, dtype=torch.int32, device=state.mean_k.device)
        self.owners = torch.empty(
            shape[:2], dtype=torch.int32, device=state.mean_k.device
        )

    def rebuild(
        self,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        *,
        query_start_loc: torch.Tensor | None = None,
        num_query_tokens: int = 0,
    ) -> None:
        """Publish complete chunks once per batch, without host lengths.

        Query starts opt into incremental publication for physical full-attention
        pages. Every native write must belong to the supplied query spans and
        writable chunks must have exclusive request ownership. Retained prefix
        summaries and scales must stay valid, as with incremental page updates.
        Omit starts after imported KV or scale changes to rebuild the full cache.
        Request-local sparse sources deliberately retain the original path.
        """
        s, r = self.state, self.state.reservation
        s._validate_device(block_table, seq_lens)
        if (
            block_table.ndim != 2
            or min(block_table.shape) <= 0
            or seq_lens.shape != (block_table.shape[0],)
            or any(
                t.dtype not in (torch.int32, torch.int64)
                for t in (block_table, seq_lens)
            )
            or block_table.shape[0] * self.chunks >= 2147483647
            or (self.request_local and block_table.shape[0] > s.mean_k.shape[0])
        ):
            raise ValueError("LoD chunk cache scheduler metadata mismatch")
        incremental = query_start_loc is not None
        if incremental:
            s._validate_device(query_start_loc)
            if (
                self.request_local
                or query_start_loc.shape != (block_table.shape[0] + 1,)
                or query_start_loc.dtype not in (torch.int32, torch.int64)
                or type(num_query_tokens) is not int
                or num_query_tokens < 0
            ):
                raise ValueError("LoD incremental chunks require physical query spans")
            if num_query_tokens == 0:
                return
            units = num_query_tokens
        else:
            self.owners.fill_(2147483647)
            self.counts.zero_()
            units = block_table.shape[0] * self.chunks
            _lod_claim_chunks[(units,)](
                block_table,
                seq_lens,
                self.owners,
                self.chunks,
                self.max_tokens,
                block_table.shape[1],
                block_table.shape[1],
                s.num_blocks,
                r.block_size,
                self.chunk_size,
            )
        _lod_full_chunk_keys[(units, r.kv_heads)](
            s.mean_k,
            s.rms,
            s.counts,
            block_table,
            self.owners,
            self.means,
            self.rms,
            self.counts,
            self.chunks,
            block_table.shape[1],
            s.num_blocks,
            r.block_size,
            r.page_size,
            self.chunk_size,
            r.kv_heads,
            r.key_dim,
            triton.next_power_of_2(r.key_dim),
            self.request_local,
            s.mean_k.shape[1],
            seq_lens if query_start_loc is None else query_start_loc,
            seq_lens,
            num_query_tokens,
            block_table.shape[0],
            incremental,
        )
