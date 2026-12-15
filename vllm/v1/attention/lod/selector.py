# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fixed-workspace hierarchical selection from physical page summaries."""

import math
from typing import TYPE_CHECKING

import torch

from vllm.triton_utils import tl, triton

from .full_attn import FullAttLoDState
from .sparse_selector import SparseAttLoDSelector

if TYPE_CHECKING:
    from .full_chunks import FullAttLoDChunkCache

__all__ = ["FullAttLoDSelector", "SparseAttLoDSelector"]


@triton.jit
def _lod_full_page_slot(
    page,
    active,
    request,
    length,
    kv_head,
    Table,
    Counts,
    ROWS,
    COLS,
    BLOCKS,
    B: tl.constexpr,
    P: tl.constexpr,
    H: tl.constexpr,
):
    """Summary offsets of logical pages and whether each is complete and visible."""
    token = page * P
    valid = (
        (request >= 0)
        & active
        & (request < ROWS)
        & (token // B < COLS)
        & (token + P <= length)
    )
    physical = tl.load(Table + request * COLS + token // B, mask=valid, other=0).to(
        tl.int64
    )
    valid = valid & (physical >= 0) & (physical < BLOCKS)
    offsets = (physical * (B // P) + (token % B) // P) * H + kv_head
    counts = tl.load(Counts + offsets, mask=valid, other=0)
    return offsets, valid & (counts == P)


@triton.jit
def _lod_select_full_pages(
    Q,
    MeanK,
    RMS,
    Counts,
    ChunkMeans,
    ChunkRMS,
    ChunkCounts,
    Table,
    Requests,
    Lengths,
    Out,
    ROWS,
    COLS,
    BLOCKS,
    B: tl.constexpr,
    P: tl.constexpr,
    H: tl.constexpr,
    HQ: tl.constexpr,
    D: tl.constexpr,
    TD: tl.constexpr,
    PPC: tl.constexpr,
    WC: tl.constexpr,
    KC: tl.constexpr,
    KP: tl.constexpr,
    WINDOWS: tl.constexpr,
    USE_RMS: tl.constexpr,
    CLAMP: tl.constexpr,
    CACHED_CHUNKS: tl.constexpr,
):
    window = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    query = row // HQ
    head = row % HQ
    kv_head = head // (HQ // H)
    request = tl.load(Requests + query).to(tl.int64)
    length = tl.maximum(tl.load(Lengths + query), 0)
    page_rel = tl.arange(0, WC * PPC)
    offsets, valid = _lod_full_page_slot(
        window * WC * PPC + page_rel,
        True,
        request,
        length,
        kv_head,
        Table,
        Counts,
        ROWS,
        COLS,
        BLOCKS,
        B,
        P,
        H,
    )
    # Reduce pages to chunks one page slot at a time: reshaping [WC * PPC, D]
    # key tiles to [WC, PPC, D] needs more than gfx942's 64 KB LDS at D=512.
    chunk = tl.arange(0, WC)
    chunk_counts = tl.zeros((WC,), dtype=tl.int32)
    chunk_rms_sum = tl.zeros((WC,), dtype=tl.float32)
    for p_sub in tl.static_range(PPC):
        sub_off, sub_val = _lod_full_page_slot(
            (window * WC + chunk) * PPC + p_sub,
            True,
            request,
            length,
            kv_head,
            Table,
            Counts,
            ROWS,
            COLS,
            BLOCKS,
            B,
            P,
            H,
        )
        chunk_counts += sub_val.to(tl.int32)
        chunk_rms_sum += tl.load(RMS + sub_off, mask=sub_val, other=0.0).to(tl.float32)

    cache_valid = tl.full((WC,), False, tl.int1)
    chunk_offset = tl.zeros((WC,), dtype=tl.int64)
    if CACHED_CHUNKS:
        # Resolve visibility using metadata before reading page vectors. Cached
        # complete chunks need page keys only if they win coarse routing.
        chunk_token = (window * WC + chunk) * (PPC * P)
        end = chunk_token + PPC * P
        cache_valid = (
            (request >= 0)
            & (request < ROWS)
            & (end <= length)
            & ((end - 1) // B < COLS)
            & (chunk_counts == PPC)
        )
        leader = tl.load(
            Table + request * COLS + (end - 1) // B, mask=cache_valid, other=-1
        ).to(tl.int64)
        cache_valid &= (leader >= 0) & (leader < BLOCKS)
        if PPC * P <= B:
            slot = leader * (B // (PPC * P)) + (chunk_token % B) // (PPC * P)
        else:
            slot = leader
        chunk_offset = slot * H + kv_head
        cached_count = tl.load(ChunkCounts + chunk_offset, mask=cache_valid, other=0)
        cache_valid &= cached_count == PPC * P

    chunk_rms = chunk_rms_sum / tl.maximum(chunk_counts, 1)
    if CACHED_CHUNKS:
        cached_rms = tl.load(ChunkRMS + chunk_offset, mask=cache_valid, other=0.0).to(
            tl.float32
        )
        chunk_rms = tl.where(cache_valid, cached_rms, chunk_rms)

    BD: tl.constexpr = 64 if TD >= 64 else TD
    chunk_dot = tl.zeros((WC,), dtype=tl.float32)
    chunk_sq = tl.zeros((WC,), dtype=tl.float32)
    need_fallback_c = (chunk_counts > 0) & (~cache_valid)
    for d0 in range(0, TD, BD):
        dim_b = d0 + tl.arange(0, BD)
        d_mask = dim_b < D
        q_b = tl.load(Q + row * D + dim_b, mask=d_mask, other=0.0).to(tl.float32)
        c_sum_b = tl.zeros((WC, BD), dtype=tl.float32)
        for p_sub in tl.static_range(PPC):
            sub_off, sub_val = _lod_full_page_slot(
                (window * WC + chunk) * PPC + p_sub,
                need_fallback_c,
                request,
                length,
                kv_head,
                Table,
                Counts,
                ROWS,
                COLS,
                BLOCKS,
                B,
                P,
                H,
            )
            c_sum_b += tl.load(
                MeanK + sub_off[:, None] * D + dim_b[None, :],
                mask=sub_val[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
        c_mean_b = c_sum_b / tl.maximum(chunk_counts[:, None], 1)
        c_mean_b = c_mean_b.to(MeanK.dtype.element_ty).to(tl.float32)
        if CACHED_CHUNKS:
            cached_mean_b = tl.load(
                ChunkMeans + chunk_offset[:, None] * D + dim_b[None, :],
                mask=cache_valid[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            c_mean_b = tl.where(cache_valid[:, None], cached_mean_b, c_mean_b)
        chunk_dot += tl.sum(c_mean_b * q_b[None, :], 1)
        chunk_sq += tl.sum(c_mean_b * c_mean_b, 1)

    if USE_RMS:
        ratio_c = chunk_rms / tl.maximum(tl.sqrt(chunk_sq / D), 1.0e-30)
        if CLAMP > 0:
            ratio_c = tl.minimum(tl.maximum(ratio_c, 1.0), CLAMP)
        chunk_scores = chunk_dot * ratio_c
    else:
        chunk_scores = chunk_dot
    chunk_scores = tl.where(
        (chunk_counts > 0) & (chunk_scores == chunk_scores), chunk_scores, float("-inf")
    )
    allowed = tl.full((WC * PPC,), False, tl.int1)
    page_chunk = page_rel // PPC
    for _ in range(KC):
        best = tl.max(chunk_scores, 0)
        winner = tl.min(tl.where(chunk_scores == best, chunk, 2147483647), 0)
        allowed = allowed | ((page_chunk == winner) & (best > float("-inf")))
        chunk_scores = tl.where(chunk == winner, float("-inf"), chunk_scores)

    active_page = valid & allowed
    rms = tl.load(RMS + offsets, mask=active_page, other=0.0).to(tl.float32)
    page_dot = tl.zeros((WC * PPC,), dtype=tl.float32)
    page_sq = tl.zeros((WC * PPC,), dtype=tl.float32)
    for d0 in range(0, TD, BD):
        dim_b = d0 + tl.arange(0, BD)
        d_mask = dim_b < D
        q_b = tl.load(Q + row * D + dim_b, mask=d_mask, other=0.0).to(tl.float32)
        p_mean_b = tl.load(
            MeanK + offsets[:, None] * D + dim_b[None, :],
            mask=active_page[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        page_dot += tl.sum(p_mean_b * q_b[None, :], 1)
        page_sq += tl.sum(p_mean_b * p_mean_b, 1)

    if USE_RMS:
        ratio = rms / tl.maximum(tl.sqrt(page_sq / D), 1.0e-30)
        if CLAMP > 0:
            ratio = tl.minimum(tl.maximum(ratio, 1.0), CLAMP)
        page_scores = page_dot * ratio
    else:
        page_scores = page_dot
    page_scores = tl.where(
        active_page & (page_scores == page_scores), page_scores, float("-inf")
    )
    for rank in range(KP):
        best_page = tl.max(page_scores, 0)
        winner_page = tl.min(
            tl.where(page_scores == best_page, page_rel, 2147483647), 0
        )
        result = tl.where(
            best_page > float("-inf"), window * WC * PPC + winner_page, -1
        )
        tl.store(Out + row * (WINDOWS * KP) + window * KP + rank, result)
        page_scores = tl.where(page_rel == winner_page, float("-inf"), page_scores)


class FullAttLoDSelector:
    """Chunk -> page top-k per nonoverlapping window, without host length reads.

    Uses the parent's physical block table and ``FullAttLoDState`` summaries.
    Chunk representatives are computed from page means and token RMS statistics.
    An optional physical chunk cache reuses complete, query-visible chunks;
    partial chunks always use the causal page reduction. No secondary table
    is introduced by either policy.
    Unbuilt/partial summary pages are not selectable (attention handles tails
    exactly). Only complete pages visible to each query contribute to routing.
    Lower logical IDs break ties. Padding outputs are -1.

    ``max_tokens`` sets fixed window/output capacity. The caller must provision
    state.selected_pages = ceil(max_tokens / (chunk_size * window_chunks)) *
    top_pages. Keys are shared by GQA groups, selections remain query-head local.
    """

    def __init__(
        self,
        state: FullAttLoDState,
        max_tokens: int,
        *,
        chunk_size: int,
        window_chunks: int,
        top_chunks: int,
        top_pages: int,
        key_scaling: str = "rms",
        rms_scale_max: float | None = None,
        chunk_cache: "FullAttLoDChunkCache | None" = None,
    ):
        if any(
            type(x) is not int or x <= 0
            for x in (max_tokens, chunk_size, window_chunks, top_chunks, top_pages)
        ):
            raise ValueError("LoD selector dimensions must be positive integers")
        page = state.reservation.page_size
        if chunk_size % page or (chunk_size // page) & ((chunk_size // page) - 1):
            raise ValueError("LoD selector requires power-of-two pages per chunk")
        if window_chunks & (window_chunks - 1) or top_chunks > window_chunks:
            raise ValueError(
                "LoD selector requires power-of-two windows and bounded chunk top-k"
            )
        if top_pages > top_chunks * (chunk_size // page):
            raise ValueError("LoD page top-k exceeds opened chunk capacity")
        if key_scaling not in ("rms", "mean"):
            raise ValueError("LoD selector scaling must be rms or mean")
        if rms_scale_max is not None and (
            not math.isfinite(rms_scale_max) or rms_scale_max < 1
        ):
            raise ValueError("LoD selector RMS clamp must be finite and >= 1")
        pages_per_window = window_chunks * (chunk_size // page)
        dim_tile = min(64, 1 << (state.reservation.key_dim - 1).bit_length())
        if pages_per_window * dim_tile > 65536:
            raise ValueError("LoD selector window tile exceeds 65536 elements")
        self.windows = (max_tokens + chunk_size * window_chunks - 1) // (
            chunk_size * window_chunks
        )
        if state.selected_pages != self.windows * top_pages:
            raise ValueError(
                "LoD state selection width does not match routing capacity"
            )
        if state.queries * state.query_heads > 65535:
            raise ValueError("LoD selector row grid exceeds 65535")
        if chunk_cache is not None and (
            chunk_cache.state is not state
            or chunk_cache.chunk_size != chunk_size
            or chunk_cache.max_tokens != max_tokens
        ):
            raise ValueError("LoD selector chunk cache geometry/state mismatch")
        self.chunk_cache = chunk_cache
        self.state = state
        self.max_tokens = max_tokens
        self.chunk_size = chunk_size
        self.window_chunks = window_chunks
        self.top_chunks = top_chunks
        self.top_pages = top_pages
        self.key_scaling = key_scaling
        self.clamp = rms_scale_max or 0.0
        self.selected = torch.empty(
            (state.queries, state.query_heads, state.selected_pages),
            device=state.output.device,
            dtype=torch.int32,
        )

    def select(
        self,
        queries: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Return borrowed page selections; rebuild summaries before selecting.

        The scheduler must keep lengths <= max_tokens. All window programs run
        at replay, even when capture used empty or short contexts.
        """
        s, r = self.state, self.state.reservation
        s._validate_device(queries, block_table, requests, lengths)
        if queries.shape != (
            s.queries,
            s.query_heads,
            r.key_dim,
        ) or queries.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError("LoD selector query geometry/dtype mismatch")
        if (
            block_table.ndim != 2
            or min(block_table.shape) <= 0
            or block_table.shape[1] * r.block_size < self.max_tokens
            or requests.shape != (s.queries,)
            or lengths.shape != (s.queries,)
            or any(
                t.dtype not in (torch.int32, torch.int64)
                for t in (block_table, requests, lengths)
            )
        ):
            raise ValueError("LoD selector metadata geometry/dtype mismatch")
        _lod_select_full_pages[(self.windows, s.queries * s.query_heads)](
            queries,
            s.mean_k,
            s.rms,
            s.counts,
            self.chunk_cache.means if self.chunk_cache is not None else s.mean_k,
            self.chunk_cache.rms if self.chunk_cache is not None else s.rms,
            self.chunk_cache.counts if self.chunk_cache is not None else s.counts,
            block_table,
            requests,
            lengths,
            self.selected,
            *block_table.shape,
            s.num_blocks,
            r.block_size,
            r.page_size,
            r.kv_heads,
            s.query_heads,
            r.key_dim,
            triton.next_power_of_2(r.key_dim),
            self.chunk_size // r.page_size,
            self.window_chunks,
            self.top_chunks,
            self.top_pages,
            self.windows,
            self.key_scaling == "rms",
            self.clamp,
            self.chunk_cache is not None,
        )
        return self.selected
