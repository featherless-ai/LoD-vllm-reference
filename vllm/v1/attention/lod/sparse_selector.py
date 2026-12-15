# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dense shared-index-key page routing followed by exact sparse refinement."""

import math

import torch

from vllm.triton_utils import tl, triton

from .codecs import LoDKVCodecRegistry
from .refine import (
    LOD_INDEX_FLOAT_DTYPES,
    SparseAttLoDRefiner,
    _lod_select_blocks,
    lod_index_scale_mode,
)
from .sparse_centroids import SparseAttLoDCentroidRouter
from .sparse_chunks import _lod_sparse_chunk_scores


@triton.jit
def _lod_sparse_coarse(
    Q,
    Means,
    RMS,
    Counts,
    Weights,
    Table,
    Requests,
    Lengths,
    Candidates,
    Scores,
    OpenChunks,
    CentroidAllowed,
    ROWS,
    COLS,
    NB,
    H: tl.constexpr,
    OH: tl.constexpr,
    D: tl.constexpr,
    TD: tl.constexpr,
    B: tl.constexpr,
    P: tl.constexpr,
    S: tl.constexpr,
    NP: tl.constexpr,
    CAP: tl.constexpr,
    WEIGHTED: tl.constexpr,
    USE_RMS: tl.constexpr,
    CLAMP: tl.constexpr,
    SINK: tl.constexpr,
    LOCAL: tl.constexpr,
    DIRECT: tl.constexpr,
    NATIVE_TILE: tl.constexpr,
    REQUEST_LOCAL: tl.constexpr,
    SUMMARY_PAGES: tl.constexpr,
    CHUNKED: tl.constexpr,
    C: tl.constexpr,
    KC: tl.constexpr,
    TKC: tl.constexpr,
    CENTROID: tl.constexpr,
):
    block = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    query, head = row // OH, row % OH
    request = tl.load(Requests + query).to(tl.int64)
    length = tl.maximum(tl.load(Lengths + query), 0)
    logical_page = block * S // P + tl.arange(0, NP)
    token = logical_page * P
    valid_block = (block * S < length) & (request >= 0) & (request < ROWS)
    blocks = tl.cdiv(length, S)
    partial = (length % P != 0) & ((block + 1) * S > (length // P) * P)
    required = (block < SINK) | (block >= tl.maximum(0, blocks - LOCAL)) | partial
    if CENTROID:
        allowed = tl.load(CentroidAllowed + row * CAP + block) != 0
        valid_block &= required | allowed
    if CHUNKED:
        rank = tl.arange(0, TKC)
        chunks = tl.load(OpenChunks + row * KC + rank, mask=rank < KC, other=-1).to(
            tl.int64
        )
        intersects = (
            (chunks >= 0)
            & (chunks * C < (block + 1) * S)
            & ((chunks + 1) * C > block * S)
        )
        valid_block &= required | (tl.sum(intersects.to(tl.int32), 0) > 0)
    if not valid_block:
        tl.store(Candidates + row * CAP + block, -1)
        tl.store(Scores + row * CAP + block, float("-inf"))
        return
    if required & (not DIRECT):
        tl.store(Candidates + row * CAP + block, block)
        tl.store(Scores + row * CAP + block, float("inf"))
        return
    if DIRECT:
        # Without exact refinement there is no later mapping validator. Check
        # every visible native block in this sparse block, including its tail.
        native = block * S // B + tl.arange(0, NATIVE_TILE)
        needed = native * B < tl.minimum((block + 1) * S, length)
        mapped = tl.load(
            Table + request * COLS + native,
            mask=valid_block & needed & (native < COLS),
            other=-1,
        )
        valid_block &= (
            tl.sum((needed & ((mapped < 0) | (mapped >= NB))).to(tl.int32), 0) == 0
        )
    valid = valid_block & (token // B < COLS) & (token + P <= length)
    physical = tl.load(Table + request * COLS + token // B, mask=valid, other=0).to(
        tl.int64
    )
    valid = valid & (physical >= 0) & (physical < NB)
    if REQUEST_LOCAL:
        valid = valid & (logical_page < SUMMARY_PAGES)
        offset = request * SUMMARY_PAGES + logical_page
    else:
        offset = physical * (B // P) + (token % B) // P
    count = tl.load(Counts + offset, mask=valid, other=0)
    valid = valid & (count == P)
    dim = tl.arange(0, TD)
    mean = tl.load(
        Means + offset[:, None] * D + dim[None, :],
        mask=valid[:, None] & (dim[None, :] < D),
        other=0.0,
    ).to(tl.float32)
    if USE_RMS:
        rms = tl.load(RMS + offset, mask=valid, other=0.0)
        ratio = rms / tl.maximum(tl.sqrt(tl.sum(mean * mean, 1) / D), 1.0e-30)
        if CLAMP > 0:
            ratio = tl.minimum(tl.maximum(ratio, 1.0), CLAMP)
        mean *= ratio[:, None]
    if WEIGHTED:
        scores = tl.full((NP,), 0.0, tl.float32)
        for h in range(H):
            q = tl.load(Q + (query * H + h) * D + dim, mask=dim < D, other=0.0).to(
                tl.float32
            )
            weight = tl.load(Weights + query * H + h).to(tl.float32)
            scores += tl.maximum(tl.sum(mean * q[None, :], 1), 0.0) * weight
    else:
        q = tl.load(Q + (query * H + head) * D + dim, mask=dim < D, other=0.0).to(
            tl.float32
        )
        scores = tl.sum(mean * q[None, :], 1)
    best = tl.max(tl.where(valid & (scores == scores), scores, float("-inf")), 0)
    # Mandatory blocks bypass coarse pruning, including incomplete page tails.
    best = tl.where(valid_block & required, float("inf"), best)
    tl.store(Candidates + row * CAP + block, tl.where(valid_block, block, -1))
    tl.store(Scores + row * CAP + block, tl.where(valid_block, best, float("-inf")))


@triton.jit
def _lod_compact_candidates(
    LogicalIDs,
    CoarseScores,
    Candidates,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
):
    # All candidates fit: preserve the eligible set without ranking the entire
    # context. Final refinement supplies scores and deterministic ID tie breaks.
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, TILE)
    ids = tl.load(LogicalIDs + row * WIDTH + col, mask=col < WIDTH, other=-1)
    scores = tl.load(
        CoarseScores + row * WIDTH + col, mask=col < WIDTH, other=float("-inf")
    )
    valid = (col < WIDTH) & (ids >= 0) & (scores > float("-inf"))
    valid_i32 = valid.to(tl.int32)
    rank = tl.cumsum(valid_i32, 0) - 1
    tl.store(Candidates + row * WIDTH + col, -1, mask=col < WIDTH)
    tl.debug_barrier()
    tl.store(
        Candidates + row * WIDTH + rank,
        ids,
        mask=valid & (rank >= 0) & (rank < WIDTH),
    )


class SparseAttLoDSelector:
    """Page routing with optional chunk pruning and sparse-block output.

    Summary inputs are contiguous physical-block-indexed arrays:
    means [blocks, block_size/page_size, D], RMS/counts [blocks, pages]. RMS is
    mean constituent token RMS. With summary_policy="rebuild", arrays instead
    use [request_capacity, ceil(max_tokens/page_size), ...].
    Means are not RMS-rescaled, but both means and
    RMS must be computed from dequantized keys using the supplied key_scale.
    Summaries must be rebuilt or
    restored for all complete visible pages before selecting; partial pages are
    forced into refinement rather than scored using potentially future content.

    This baseline returns logical sparse blocks [Q, H or 1, top_k]. Weighted
    mode aggregates ReLU scores across heads. Sink/local blocks are guaranteed
    when present in valid native KV and total mandatory count <= top_k. Their
    returned ranking is priority-first, then score; only IDs are public outputs.
    With refinement="none", selection reads only summaries and metadata, not
    native keys. Partial-page blocks are retained with mandatory priority; they
    cannot be scored using future-bearing summaries. Chunks use cached whole
    query-visible representatives or rebuild from visible complete pages, then
    open intersecting sparse blocks for token or page refinement. Page refinement
    never reads native keys during selection; summary maintenance still does.
    Mandatory windows/tails bypass
    chunk pruning. Both page storage policies can feed physical cached chunks.
    An optional externally maintained centroid router gates page candidates.
    Invalid or future-bearing centroid state falls back to this page baseline;
    centroid admission, model enablement and direct centroid emission remain
    separate work. Chunk pruning and centroid pruning are not combined.
    Chunk top-k is capped at the
    available chunk capacity. If chunks are smaller than sparse blocks, opening
    any intersecting chunk opens the whole output block for refinement. Global
    top-k uses a wide reduction tile; no long-context speedup is claimed here.
    Cached chunks must be maintained after native writes and before selection;
    neither page data nor block-table contents may change between those calls.
    An explicit codec_name enables direct packed loads for request-local pages;
    embedded scales replace parent scale tensors and no dense cache is allocated.
    """

    def __init__(
        self,
        queries: int,
        heads: int,
        head_dim: int,
        max_tokens: int,
        block_size: int,
        page_size: int,
        sparse_block_size: int,
        candidate_k: int,
        top_k: int,
        device: torch.device,
        *,
        weighted: bool = False,
        key_scaling: str = "rms",
        rms_scale_max: float | None = None,
        sink_blocks: int = 0,
        local_blocks: int = 0,
        refinement: str = "token",
        summary_policy: str = "cache",
        chunk_size: int | None = None,
        chunk_candidate_k: int = 64,
        chunk_cache_policy: str = "rebuild",
        centroid_router: SparseAttLoDCentroidRouter | None = None,
        codec_name: str | None = None,
    ):
        dims = (
            queries,
            heads,
            head_dim,
            max_tokens,
            block_size,
            page_size,
            sparse_block_size,
            candidate_k,
            top_k,
        )
        if any(type(x) is not int or x <= 0 for x in dims):
            raise ValueError("LoD sparse selector dimensions must be positive integers")
        if (
            page_size & (page_size - 1)
            or sparse_block_size & (sparse_block_size - 1)
            or block_size % page_size
        ):
            raise ValueError("LoD sparse selector requires aligned power-of-two units")
        if codec_name is not None:
            if not isinstance(codec_name, str) or not codec_name:
                raise ValueError("LoD direct codec name must be nonempty")
            # Direct packed tiles initially cover request-local page routing.
            # Other tiers must not silently fall back to full-cache decoding.
            if summary_policy != "rebuild" or chunk_size is not None:
                raise NotImplementedError(
                    "LoD direct codecs require request-local pages without chunks"
                )
        self.codec_name = codec_name
        if centroid_router is not None:
            c = centroid_router
            h = c.progress.hierarchy
            if chunk_size is not None or refinement not in ("token", "page"):
                raise ValueError(
                    "LoD centroid gate needs token/page refinement, no chunk pruning"
                )
            if (
                c.queries != queries
                or c.heads != heads
                or h.head_dim != head_dim
                or c.max_tokens != max_tokens
                or c.sparse_block_size != sparse_block_size
                or c.weighted_heads != weighted
                or c.progress.unit_tokens % page_size
                or h.use_rms != (key_scaling == "rms")
                or h.clamp != (rms_scale_max or 0.0)
            ):
                raise ValueError("LoD centroid gate geometry/scaling mismatch")
        self.centroid_router = centroid_router
        if chunk_size is None and centroid_router is None:
            if refinement not in ("token", "none"):
                raise ValueError(
                    "LoD one-tier selector supports token or none refinement"
                )
        elif chunk_size is not None and (
            type(chunk_size) is not int
            or chunk_size <= 0
            or chunk_size & (chunk_size - 1)
            or chunk_size % page_size
            or type(chunk_candidate_k) is not int
            or chunk_candidate_k <= 0
            or refinement not in ("token", "page")
        ):
            raise ValueError(
                "LoD chunks require aligned size, positive top-k "
                "and token/page refinement"
            )
        if refinement != "token" and max(block_size, sparse_block_size) % min(
            block_size, sparse_block_size
        ):
            raise ValueError("LoD direct blocks must align with native blocks")
        if any(type(x) is not int or x < 0 for x in (sink_blocks, local_blocks)):
            raise ValueError("LoD sparse selector windows must be nonnegative integers")
        capacity = (max_tokens + sparse_block_size - 1) // sparse_block_size
        tail_blocks = (page_size + sparse_block_size - 1) // sparse_block_size
        required = min(capacity, sink_blocks + local_blocks + tail_blocks)
        if not (top_k <= candidate_k <= capacity <= 65536) or candidate_k < required:
            raise ValueError(
                "LoD candidate capacity must cover routing and mandatory/tail blocks"
            )
        if refinement != "token" and top_k < min(
            capacity, sink_blocks + max(local_blocks, tail_blocks)
        ):
            raise ValueError(
                "LoD direct top-k must cover mandatory and partial-page blocks"
            )
        if summary_policy not in ("cache", "rebuild"):
            raise ValueError("LoD sparse summary policy must be cache or rebuild")
        if chunk_cache_policy not in ("cache", "rebuild"):
            raise ValueError("LoD sparse chunk policy must be cache or rebuild")
        if (
            chunk_size is not None
            and chunk_cache_policy == "cache"
            and chunk_size % block_size
            and block_size % chunk_size
        ):
            raise ValueError("LoD cached sparse chunks must align with native blocks")
        self.chunk_cache_policy = chunk_cache_policy
        self.chunk_cache = None
        self.summary_policy = summary_policy
        self.refinement = refinement
        if sink_blocks + local_blocks > top_k:
            raise ValueError("LoD final top-k must cover sink/local blocks")
        if key_scaling not in ("rms", "mean"):
            raise ValueError("LoD sparse selector scaling must be rms or mean")
        if rms_scale_max is not None and (
            not math.isfinite(rms_scale_max) or rms_scale_max < 1
        ):
            raise ValueError("LoD sparse selector RMS clamp must be finite and >= 1")
        np = max(1, sparse_block_size // page_size)
        if np * (1 << (head_dim - 1).bit_length()) > 65536:
            raise ValueError("LoD sparse selector summary tile exceeds 65536 elements")
        self.chunk_size = chunk_size
        self.chunk_capacity = triton.cdiv(max_tokens, chunk_size) if chunk_size else 0
        self.chunk_candidate_k = (
            min(chunk_candidate_k, self.chunk_capacity) if chunk_size else 0
        )
        if self.chunk_capacity > 65536 or (
            chunk_size
            and chunk_size // page_size * triton.next_power_of_2(head_dim) > 65536
        ):
            raise ValueError("LoD sparse chunk routing capacity/tile exceeds 65536")
        self.refiner = SparseAttLoDRefiner(
            queries,
            heads,
            candidate_k,
            top_k,
            sparse_block_size,
            device,
            weighted=weighted,
        )
        self.queries, self.heads, self.head_dim = queries, heads, head_dim
        self.block_size, self.page_size, self.sparse_size = (
            block_size,
            page_size,
            sparse_block_size,
        )
        self.capacity, self.candidate_k, self.max_tokens = (
            capacity,
            candidate_k,
            max_tokens,
        )
        self.weighted, self.key_scaling, self.clamp = (
            weighted,
            key_scaling,
            rms_scale_max or 0.0,
        )
        self.sink, self.local = sink_blocks, local_blocks
        shape = (queries, self.refiner.out_heads)
        self.logical_ids = torch.empty(
            (*shape, capacity), device=device, dtype=torch.int32
        )
        self.coarse_scores = torch.empty(
            (*shape, capacity), device=device, dtype=torch.float32
        )
        self.candidates = torch.empty(
            (*shape, candidate_k), device=device, dtype=torch.int32
        )
        self.candidate_scores = torch.empty(
            (*shape, candidate_k), device=device, dtype=torch.float32
        )
        # Only active chunk routing owns these fixed query-local workspaces.
        self.chunk_ids = self.chunk_scores = self.open_chunks = (
            self.open_chunk_scores
        ) = None
        if chunk_size is not None:
            self.chunk_ids = torch.empty(
                (*shape, self.chunk_capacity), device=device, dtype=torch.int32
            )
            self.chunk_scores = torch.empty_like(self.chunk_ids, dtype=torch.float32)
            self.open_chunks = torch.empty(
                (*shape, self.chunk_candidate_k), device=device, dtype=torch.int32
            )
            self.open_chunk_scores = torch.empty_like(
                self.open_chunks, dtype=torch.float32
            )

    def select(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        means: torch.Tensor,
        rms: torch.Tensor,
        counts: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        lengths: torch.Tensor,
        weights: torch.Tensor | None = None,
        *,
        key_scale: torch.Tensor | None = None,
        active_queries: int | None = None,
    ) -> torch.Tensor:
        """Return borrowed final IDs; scheduler guarantees lengths <= max_tokens.

        active_queries limits work to a capture-static prefix. Callers must not
        consume the untouched suffix of the output when using this bound.
        """
        if active_queries is not None and (
            type(active_queries) is not int or not 0 <= active_queries <= self.queries
        ):
            raise ValueError("LoD active_queries must fit query capacity")
        floats = (torch.float32, torch.float16, torch.bfloat16)
        if (
            keys.ndim != 3
            or (
                self.codec_name is None
                and (
                    keys.shape[1:] != (self.block_size, self.head_dim)
                    or keys.dtype not in LOD_INDEX_FLOAT_DTYPES
                )
            )
            or queries.shape != (self.queries, self.heads, self.head_dim)
            or queries.dtype not in floats
        ):
            raise ValueError("LoD sparse selector native key/query geometry mismatch")
        if self.codec_name is None:
            lod_index_scale_mode(keys, key_scale)
        else:
            if keys.dtype != torch.uint8 or key_scale is not None:
                raise ValueError(
                    "LoD direct codec requires packed bytes and embedded scales"
                )
            _, _, _, _, block = LoDKVCodecRegistry.resolve(
                keys, self.head_dim, self.block_size, codec_name=self.codec_name
            )
            if block != self.block_size or block % self.sparse_size:
                raise ValueError("LoD direct codec block geometry mismatch")
        if means.ndim != 3:
            raise ValueError("LoD sparse selector means must have three dimensions")
        expected = (
            (keys.shape[0], self.block_size // self.page_size)
            if self.summary_policy == "cache"
            else (means.shape[0], triton.cdiv(self.max_tokens, self.page_size))
        )
        if (
            self.summary_policy == "rebuild"
            and block_table.ndim == 2
            and expected[0] < block_table.shape[0]
        ):
            raise ValueError("LoD request-local summaries lack request capacity")
        if (
            means.shape != (*expected, self.head_dim)
            or means.dtype not in floats
            or rms.shape != expected
            or rms.dtype != torch.float32
            or counts.shape != expected
            or counts.dtype != torch.int32
        ):
            raise ValueError("LoD sparse selector summary geometry/dtype mismatch")
        if (
            block_table.ndim != 2
            or block_table.shape[0] <= 0
            or block_table.shape[1] * self.block_size < self.max_tokens
            or requests.shape != (self.queries,)
            or lengths.shape != (self.queries,)
            or any(
                t.dtype not in (torch.int32, torch.int64)
                for t in (block_table, requests, lengths)
            )
        ):
            raise ValueError("LoD sparse selector metadata mismatch")
        tensors = (queries, keys, means, rms, counts, block_table, requests, lengths)
        if self.weighted:
            if (
                weights is None
                or weights.shape != (self.queries, self.heads)
                or weights.dtype not in floats
            ):
                raise ValueError("LoD sparse selector requires per-query head weights")
            tensors += (weights,)
        elif weights is not None:
            raise ValueError("LoD unweighted selector does not accept weights")
        if not keys.is_cuda or any(
            t.device != self.coarse_scores.device
            or (
                not t.is_contiguous()
                and not (t is keys and self.codec_name is not None)
            )
            for t in tensors
        ):
            raise ValueError(
                "LoD sparse selector requires contiguous tensors on one GPU"
            )
        if torch.accelerator.current_device_index() != keys.device.index:
            raise ValueError("LoD sparse selector workspace GPU must be current")
        q_cnt = self.queries if active_queries is None else active_queries
        rows = q_cnt * self.refiner.out_heads
        if rows <= 0:
            return self.refiner.ids
        cache = self.chunk_cache
        if (
            self.chunk_size is not None
            and self.chunk_cache_policy == "cache"
            and (
                cache is None
                or cache.chunk_size != self.chunk_size
                or cache.max_tokens != self.max_tokens
                or cache.state.num_blocks != keys.shape[0]
                or cache.state.mean_k is not means
                or cache.state.rms is not rms
                or cache.state.counts is not counts
            )
        ):
            raise ValueError(
                "LoD cached sparse chunks require matching maintained page state"
            )
        if self.chunk_size is not None:
            _lod_sparse_chunk_scores[(self.chunk_capacity, rows)](
                queries,
                means,
                rms,
                counts,
                cache.means if cache is not None else means,
                cache.rms if cache is not None else rms,
                cache.counts if cache is not None else counts,
                queries if weights is None else weights,
                block_table,
                requests,
                lengths,
                self.chunk_ids,
                self.chunk_scores,
                *block_table.shape,
                keys.shape[0],
                self.heads,
                self.refiner.out_heads,
                self.head_dim,
                triton.next_power_of_2(self.head_dim),
                self.block_size,
                self.page_size,
                self.chunk_size,
                self.chunk_capacity,
                self.weighted,
                self.key_scaling == "rms",
                self.clamp,
                self.summary_policy == "rebuild",
                expected[1],
                cache is not None,
            )
            _lod_select_blocks[(rows,)](
                self.chunk_ids,
                self.chunk_scores,
                self.open_chunks,
                self.open_chunk_scores,
                self.chunk_capacity,
                self.chunk_candidate_k,
                triton.next_power_of_2(self.chunk_capacity),
            )
        centroid_allowed = self.candidates
        if self.centroid_router is not None:
            if block_table.shape[0] > self.centroid_router.progress.hierarchy.rows:
                raise ValueError("LoD centroid gate request capacity mismatch")
            centroid_allowed = self.centroid_router.route(
                queries, requests, lengths, weights, active_queries=q_cnt
            )
        _lod_sparse_coarse[(self.capacity, rows)](
            queries,
            means,
            rms,
            counts,
            queries if weights is None else weights,
            block_table,
            requests,
            lengths,
            self.logical_ids,
            self.coarse_scores,
            self.open_chunks if self.open_chunks is not None else self.candidates,
            centroid_allowed,
            *block_table.shape,
            keys.shape[0],
            self.heads,
            self.refiner.out_heads,
            self.head_dim,
            triton.next_power_of_2(self.head_dim),
            self.block_size,
            self.page_size,
            self.sparse_size,
            max(1, self.sparse_size // self.page_size),
            self.capacity,
            self.weighted,
            self.key_scaling == "rms",
            self.clamp,
            self.sink,
            self.local,
            self.refinement != "token",
            triton.next_power_of_2(triton.cdiv(self.sparse_size, self.block_size)),
            self.summary_policy == "rebuild",
            expected[1],
            self.chunk_size is not None,
            self.chunk_size or self.page_size,
            self.chunk_candidate_k or 1,
            triton.next_power_of_2(self.chunk_candidate_k or 1),
            self.centroid_router is not None,
        )
        if self.refinement != "token":
            _lod_select_blocks[(rows,)](
                self.logical_ids,
                self.coarse_scores,
                self.refiner.ids,
                self.refiner.values,
                self.capacity,
                self.refiner.top_k,
                triton.next_power_of_2(self.capacity),
            )
            return self.refiner.ids
        if self.candidate_k == self.capacity:
            _lod_compact_candidates[(rows,)](
                self.logical_ids,
                self.coarse_scores,
                self.candidates,
                self.capacity,
                triton.next_power_of_2(self.capacity),
            )
        else:
            _lod_select_blocks[(rows,)](
                self.logical_ids,
                self.coarse_scores,
                self.candidates,
                self.candidate_scores,
                self.capacity,
                self.candidate_k,
                triton.next_power_of_2(self.capacity),
            )
        self.refiner.score(
            queries,
            keys,
            block_table,
            requests,
            lengths,
            self.candidates,
            weights,
            key_scale=key_scale,
            codec_name=self.codec_name,
            active_queries=q_cnt,
        )
        _lod_select_blocks[(rows,)](
            self.candidates,
            self.refiner.scores,
            self.refiner.ids,
            self.refiner.values,
            self.candidate_k,
            self.refiner.top_k,
            triton.next_power_of_2(self.candidate_k),
            lengths,
            self.refiner.out_heads,
            self.sparse_size,
            self.sink,
            self.local,
            True,
        )
        return self.refiner.ids
