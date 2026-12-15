# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Causal centroid gating over transactionally published inverse postings."""

import math

import torch

from vllm.triton_utils import tl, triton

from .progress import LoDCentroidProgress
from .routing import _lod_topk


@triton.jit
def _lod_centroid_usable(
    Valid,
    Status,
    Generation,
    Wanted,
    Coverage,
    Available,
    Sizes,
    request,
    length,
    R: tl.constexpr,
):
    row = (request >= 0) & (request < R)
    generation = tl.load(Generation + request, mask=row, other=-1)
    wanted = tl.load(Wanted + request, mask=row, other=-2)
    coverage = tl.load(Coverage + request, mask=row, other=0)
    available = tl.load(Available + request, mask=row, other=0)
    size = tl.load(Sizes + request, mask=row, other=0)
    valid = tl.load(Valid + request, mask=row, other=0)
    status = tl.load(Status + request, mask=row, other=1)
    usable = (
        row
        & (generation >= 0)
        & (generation == wanted)
        & (valid != 0)
        & (status == 0)
        & (coverage > 0)
        & (coverage <= length)
        & (available >= coverage)
        & (size > 0)
    )
    return usable, coverage, size


@triton.jit
def _lod_score_centroids(
    Q,
    Weights,
    Requests,
    Lengths,
    Representatives,
    Counts,
    Sizes,
    Valid,
    Status,
    Generation,
    Wanted,
    Coverage,
    Available,
    Scores,
    scale,
    R: tl.constexpr,
    C: tl.constexpr,
    H: tl.constexpr,
    OH: tl.constexpr,
    D: tl.constexpr,
    TD: tl.constexpr,
    WEIGHTED: tl.constexpr,
    POP_WEIGHT: tl.constexpr = False,
    QUERY_NORM: tl.constexpr = False,
    REFINE_CAP: tl.constexpr = 0,
):
    centroid = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    query, head = row // OH, row % OH
    request = tl.load(Requests + query).to(tl.int64)
    length = tl.load(Lengths + query)
    usable, _, size = _lod_centroid_usable(
        Valid,
        Status,
        Generation,
        Wanted,
        Coverage,
        Available,
        Sizes,
        request,
        length,
        R,
    )
    valid = usable & (centroid < size)
    count = tl.load(Counts + request * C + centroid, mask=valid, other=0)
    valid &= count > 0
    if REFINE_CAP > 0:
        valid &= count <= REFINE_CAP
    dim = tl.arange(0, TD)
    key = tl.load(
        Representatives + (request * C + centroid) * D + dim,
        mask=valid & (dim < D),
        other=0.0,
    ).to(tl.float32)
    if WEIGHTED:
        score = tl.full((), 0.0, tl.float32)
        for h in range(H):
            q = tl.load(Q + (query * H + h) * D + dim, mask=dim < D, other=0.0).to(
                tl.float32
            )
            if QUERY_NORM:
                q_inv = tl.rsqrt(tl.maximum(tl.sum(q * q, 0) / D, 1.0e-12))
                q = q * q_inv
            weight = tl.load(Weights + query * H + h).to(tl.float32)
            score += tl.maximum(tl.sum(q * key, 0) * scale, 0.0) * weight
    else:
        q = tl.load(Q + (query * H + head) * D + dim, mask=dim < D, other=0.0).to(
            tl.float32
        )
        if QUERY_NORM:
            q_inv = tl.rsqrt(tl.maximum(tl.sum(q * q, 0) / D, 1.0e-12))
            q = q * q_inv
        score = tl.sum(q * key, 0) * scale
    if POP_WEIGHT:
        score = score + tl.log(tl.maximum(count.to(tl.float32), 1.0))
    tl.store(
        Scores + row * C + centroid,
        tl.where(valid & (score == score), score, float("-inf")),
    )


@triton.jit
def _lod_sparse_threshold_select(
    Scores,
    Counts,
    Sizes,
    Requests,
    OpenBits,
    IDs,
    Values,
    threshold,
    R: tl.constexpr,
    C: tl.constexpr,
    OH: tl.constexpr,
    WORDS: tl.constexpr,
    K: tl.constexpr,
    TILE: tl.constexpr,
    ENTRY_RULE: tl.constexpr = False,
    REFINE_CAP: tl.constexpr = 0,
):
    """Sort-free Appendix A.6 threshold selector for request-indexed centroids."""
    row = tl.program_id(0).to(tl.int64)
    query = row // OH
    request = tl.load(Requests + query).to(tl.int64)
    index = tl.arange(0, TILE)
    row_ok = (request >= 0) & (request < R)
    size = tl.load(Sizes + request, mask=row_ok, other=0)
    in_bounds = row_ok & (index < size) & (index < C)
    counts = tl.load(Counts + request * C + index, mask=in_bounds, other=0)
    scores = tl.load(Scores + row * C + index, mask=in_bounds, other=float("-inf"))
    valid = in_bounds & (counts > 0) & (scores > float("-inf")) & (scores == scores)
    scores = tl.where(valid, scores, float("-inf"))
    route_max = tl.max(scores, axis=0)
    route_safe = tl.where(route_max != float("-inf"), route_max, 0.0)
    proxy = tl.where(valid, tl.exp(scores - route_safe), 0.0)
    proxy_sum = tl.sum(proxy, axis=0)
    eligible = valid & ((REFINE_CAP == 0) | (counts <= REFINE_CAP))
    if ENTRY_RULE:
        total_entries = tl.sum(tl.where(valid, counts, 0).to(tl.float32), axis=0)
        denom = threshold * tl.sqrt(tl.maximum(total_entries, 1.0))
        opened = eligible & (proxy * denom > counts.to(tl.float32) * proxy_sum)
    else:
        live = tl.maximum(tl.sum(valid.to(tl.int32), axis=0), 1).to(tl.float32)
        cutoff = threshold * proxy_sum / live
        opened = eligible & (proxy > cutoff)

    bit_val = opened.to(tl.uint32) << (index % 32).to(tl.uint32)
    packed = tl.sum(tl.reshape(bit_val, (TILE // 32, 32)), axis=1).to(tl.uint32)
    word_off = tl.arange(0, TILE // 32)
    tl.store(OpenBits + row * WORDS + word_off, packed, mask=word_off < WORDS)

    total_open = tl.sum(opened.to(tl.int32), axis=0)
    tail_mask = (index >= total_open) & (index < K)
    tl.store(
        IDs + row * K + index, tl.full((TILE,), -1, dtype=tl.int32), mask=tail_mask
    )
    tl.store(
        Values + row * K + index,
        tl.full((TILE,), float("-inf"), dtype=tl.float32),
        mask=tail_mask,
    )
    rank = tl.cumsum(opened.to(tl.int32), axis=0) - 1
    write_mask = opened & (rank >= 0) & (rank < K)
    tl.store(IDs + row * K + rank, index.to(tl.int32), mask=write_mask)
    tl.store(Values + row * K + rank, scores, mask=write_mask)


@triton.jit
def _lod_centroid_membership(
    Requests,
    Lengths,
    Routes,
    OpenBits,
    Owners,
    Sizes,
    Valid,
    Status,
    Generation,
    Wanted,
    Coverage,
    Available,
    Allowed,
    R: tl.constexpr,
    OH: tl.constexpr,
    CAP: tl.constexpr,
    S: tl.constexpr,
    U: tl.constexpr,
    MAX_UNITS: tl.constexpr,
    K: tl.constexpr,
    TK: tl.constexpr,
    TU: tl.constexpr,
    WORDS: tl.constexpr = 1,
    USE_BITMASK: tl.constexpr = False,
):
    block = tl.program_id(0).to(tl.int64)
    row = tl.program_id(1).to(tl.int64)
    request = tl.load(Requests + row // OH).to(tl.int64)
    length = tl.load(Lengths + row // OH)
    usable, coverage, _ = _lod_centroid_usable(
        Valid,
        Status,
        Generation,
        Wanted,
        Coverage,
        Available,
        Sizes,
        request,
        length,
        R,
    )
    unit = block * S // U + tl.arange(0, TU)
    covered = (
        (unit * U < coverage)
        & (unit * U < (block + 1) * S)
        & ((unit + 1) * U > block * S)
        & (unit < MAX_UNITS)
    )
    if USE_BITMASK:
        # O(1) bitmask membership check (zero K-way scan) for threshold routing.
        # Still fall back to all-open if no centroid bit was set.
        w_idx = tl.arange(0, TK)
        any_open = (
            tl.sum(
                (
                    tl.load(OpenBits + row * WORDS + w_idx, mask=w_idx < WORDS, other=0)
                    != 0
                ).to(tl.int32),
                0,
            )
            > 0
        )
        usable &= any_open
        owner = tl.load(
            Owners + request * MAX_UNITS + unit, mask=usable & covered, other=-1
        )
        o_valid = usable & covered & (owner >= 0)
        safe_owner = tl.where(o_valid, owner, 0)
        word_idx = safe_owner >> 5
        bit_idx = safe_owner & 31
        word = tl.load(
            OpenBits + row * WORDS + word_idx,
            mask=o_valid & (word_idx < WORDS),
            other=0,
        )
        bit_set = ((word >> bit_idx.to(tl.uint32)) & 1) != 0
        member = tl.sum((o_valid & bit_set).to(tl.int32), 0) > 0
    else:
        rank = tl.arange(0, TK)
        routes = tl.load(Routes + row * K + rank, mask=rank < K, other=-1)
        # No usable scores (including all-NaN representatives) means fallback,
        # not an empty candidate set that silently drops the entire covered prefix.
        usable &= tl.sum((routes >= 0).to(tl.int32), 0) > 0
        owner = tl.load(
            Owners + request * MAX_UNITS + unit, mask=usable & covered, other=-1
        )
        matches = (
            (owner[:, None] >= 0)
            & (routes[None, :] >= 0)
            & (owner[:, None] == routes[None, :])
        )
        member = tl.sum(tl.sum(matches.to(tl.int32), 1), 0) > 0
    # Tail blocks are opened, not given mandatory priority. Native mapping,
    # visible-length and sink/local/partial-page rules remain the selector's job.
    tl.store(
        Allowed + row * CAP + block, (~usable) | member | ((block + 1) * S > coverage)
    )


class SparseAttLoDCentroidRouter:
    """Fixed-address candidate gate borrowing a LoDCentroidProgress transaction.

    Run after admission on the same stream. Request IDs must use the progress
    slot namespace. Generation changes are required when admitted native keys
    or their dequantization scales change. The returned mask only permits
    pruning: it does not validate native mappings or enforce mandatory windows.
    Fallback disables pruning; it never consumes invalid inverse postings.
    Every covered unit must have an owner published by the progress transaction.
    Do not share this mutable workspace between concurrent selectors/streams.
    Storage is query-local scores/routes plus one byte per candidate block.
    """

    def __init__(
        self,
        progress: LoDCentroidProgress,
        queries: int,
        heads: int,
        max_tokens: int,
        sparse_block_size: int,
        route_count: int,
        *,
        weighted_heads: bool = False,
        scale: float = 1.0,
        population_weight: bool = False,
        normalize_routing_query: bool = False,
        refinement_cap: int | None = None,
        routing_mode: str = "topk",
        threshold_rule: str = "entry",
        region_threshold: float = 64.0,
    ):
        h = progress.hierarchy
        if any(
            type(x) is not int or x <= 0
            for x in (queries, heads, max_tokens, sparse_block_size, route_count)
        ):
            raise ValueError(
                "LoD centroid routing dimensions must be positive integers"
            )
        if type(weighted_heads) is not bool or route_count > h.capacity:
            raise ValueError("LoD centroid routing head mode/route count mismatch")
        if max_tokens > progress.max_tokens or h.capacity > 65536:
            raise ValueError("LoD centroid routing exceeds progress/selection capacity")
        if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
            raise ValueError("LoD centroid routing scale must be finite and positive")
        if not isinstance(population_weight, bool) or not isinstance(
            normalize_routing_query, bool
        ):
            raise ValueError("LoD centroid routing boolean flags must be bool")
        if refinement_cap is not None and (
            type(refinement_cap) is not int or refinement_cap <= 0
        ):
            raise ValueError(
                "LoD centroid routing refinement_cap must be a positive int or None"
            )
        if routing_mode not in ("topk", "threshold"):
            raise ValueError("LoD centroid routing_mode must be 'topk' or 'threshold'")
        if threshold_rule not in ("region", "entry"):
            raise ValueError("LoD centroid threshold_rule must be 'region' or 'entry'")
        if (
            type(region_threshold) not in (int, float)
            or not math.isfinite(region_threshold)
            or region_threshold <= 0
        ):
            raise ValueError(
                "LoD centroid region_threshold must be a finite positive number"
            )
        self.progress, self.queries, self.heads = progress, queries, heads
        self.max_tokens, self.sparse_block_size = max_tokens, sparse_block_size
        self.weighted_heads = weighted_heads
        self.out_heads = 1 if weighted_heads else heads
        self.route_count = route_count
        self.scale = float(scale)
        self.population_weight = population_weight
        self.normalize_routing_query = normalize_routing_query
        self.refinement_cap = refinement_cap
        self.routing_mode = routing_mode
        self.threshold_rule = threshold_rule
        self.region_threshold = float(region_threshold)
        self.bit_words = (h.capacity + 31) // 32
        self.capacity = triton.cdiv(max_tokens, sparse_block_size)
        self.unit_tile = triton.next_power_of_2(
            triton.cdiv(sparse_block_size, progress.unit_tokens) + 1
        )
        if self.unit_tile * triton.next_power_of_2(route_count) > 65536:
            raise ValueError("LoD centroid membership tile exceeds 65536 elements")
        rows, device = queries * self.out_heads, h.sums.device
        if rows > 65535:
            raise ValueError("LoD centroid routing row grid exceeds 65535")
        self.scores = torch.empty(
            (rows, h.capacity), device=device, dtype=torch.float32
        )
        self.ids = torch.empty((rows, route_count), device=device, dtype=torch.int32)
        self.values = torch.empty_like(self.ids, dtype=torch.float32)
        self.open_bits = (
            torch.zeros((rows, self.bit_words), device=device, dtype=torch.uint32)
            if routing_mode == "threshold"
            else None
        )
        self.allowed = torch.empty(
            (rows, self.capacity), device=device, dtype=torch.uint8
        )

    def _score_and_select_routes(
        self,
        queries: torch.Tensor,
        requests: torch.Tensor,
        lengths: torch.Tensor,
        weights: torch.Tensor | None = None,
        *,
        active_queries: int | None = None,
    ) -> int:
        """Validate and score an active prefix without building a membership mask.

        Model routers can supply their own expansion without a discarded pass.
        The host-known bound is capture-static; inactive output rows are untouched.
        """
        if active_queries is not None and (
            type(active_queries) is not int or not 0 <= active_queries <= self.queries
        ):
            raise ValueError("LoD active_queries must fit query capacity")
        p, h = self.progress, self.progress.hierarchy
        if (
            queries.shape != (self.queries, self.heads, h.head_dim)
            or queries.dtype not in (torch.float16, torch.bfloat16, torch.float32)
            or any(
                t.shape != (self.queries,) or t.dtype not in (torch.int32, torch.int64)
                for t in (requests, lengths)
            )
            or (weights is not None) != self.weighted_heads
        ):
            raise ValueError("LoD centroid routing query/metadata mismatch")
        tensors = [queries, requests, lengths]
        if weights is not None:
            if weights.shape != (self.queries, self.heads) or weights.dtype not in (
                torch.float16,
                torch.bfloat16,
                torch.float32,
            ):
                raise ValueError(
                    "LoD centroid weights require query geometry and floating dtype"
                )
            tensors.append(weights)
        if not queries.is_cuda or any(
            t.device != h.sums.device or not t.is_contiguous() for t in tensors
        ):
            raise ValueError(
                "LoD centroid routing requires contiguous tensors on one GPU"
            )
        if torch.accelerator.current_device_index() != queries.device.index:
            raise ValueError("LoD centroid routing workspace GPU must be current")
        q_cnt = self.queries if active_queries is None else active_queries
        rows = q_cnt * self.out_heads
        if rows > 0:
            use_threshold = self.routing_mode == "threshold"
            score_cap = 0 if use_threshold else (self.refinement_cap or 0)
            # Under the paper's Appendix A.6 "region" rule, region weight is
            # n_r * exp(s_r), which adds +log(n_r) to the score. Under the "entry"
            # rule, per-token weight is exp(s_r) (unweighted by n_r), so we only
            # auto-enable population weighting for the "region" rule.
            pop_weight = self.population_weight or (
                use_threshold and self.threshold_rule == "region"
            )
            _lod_score_centroids[(h.capacity, rows)](
                queries,
                queries if weights is None else weights,
                requests,
                lengths,
                h.representatives,
                h.counts,
                h.lengths,
                p.valid,
                p.status,
                p.generation,
                p.wanted_generation,
                p.coverage,
                p.available,
                self.scores,
                self.scale,
                h.rows,
                h.capacity,
                self.heads,
                self.out_heads,
                h.head_dim,
                triton.next_power_of_2(h.head_dim),
                self.weighted_heads,
                pop_weight,
                self.normalize_routing_query,
                score_cap,
            )
            if use_threshold:
                _lod_sparse_threshold_select[(rows,)](
                    self.scores,
                    h.counts,
                    h.lengths,
                    requests,
                    self.open_bits,
                    self.ids,
                    self.values,
                    self.region_threshold,
                    h.rows,
                    h.capacity,
                    self.out_heads,
                    self.bit_words,
                    self.route_count,
                    max(32, triton.next_power_of_2(h.capacity)),
                    self.threshold_rule == "entry",
                    self.refinement_cap or 0,
                )
            else:
                _lod_topk[(rows,)](
                    self.scores,
                    self.ids,
                    self.values,
                    h.capacity,
                    self.route_count,
                    triton.next_power_of_2(h.capacity),
                )
        return rows

    def route(
        self,
        queries: torch.Tensor,
        requests: torch.Tensor,
        lengths: torch.Tensor,
        weights: torch.Tensor | None = None,
        *,
        active_queries: int | None = None,
    ) -> torch.Tensor:
        """Return a borrowed gate; metadata/state may change in-place on replay."""
        p, h = self.progress, self.progress.hierarchy
        rows = self._score_and_select_routes(
            queries, requests, lengths, weights, active_queries=active_queries
        )
        if rows > 0:
            use_bitmask = self.routing_mode == "threshold"
            tk = (
                max(2, triton.next_power_of_2(self.bit_words))
                if use_bitmask
                else triton.next_power_of_2(self.route_count)
            )
            _lod_centroid_membership[(self.capacity, rows)](
                requests,
                lengths,
                self.ids,
                self.open_bits if self.open_bits is not None else self.ids,
                p.unit_owners,
                h.lengths,
                p.valid,
                p.status,
                p.generation,
                p.wanted_generation,
                p.coverage,
                p.available,
                self.allowed,
                h.rows,
                self.out_heads,
                self.capacity,
                self.sparse_block_size,
                p.unit_tokens,
                p.max_units,
                self.route_count,
                tk,
                self.unit_tile,
                self.bit_words,
                use_bitmask,
            )
        return self.allowed
