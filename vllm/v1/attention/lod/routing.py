# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fixed-buffer routing primitives for pages, chunks, and centroids.

Inputs are already mean- or RMS-scaled representatives. Each query row has its
own summary row; callers map requests/heads to rows before invoking this module.
Counts mask empty summaries, while device-resident lengths bound valid IDs on
every replay. Outputs are logical summary IDs, NOT physical KV block IDs.
"""

import math

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _lod_score_summaries(
    Queries,
    Keys,
    Counts,
    Lengths,
    Scores,
    scale,
    Q_ROW: tl.constexpr,
    K_ROW: tl.constexpr,
    K_SUMMARY: tl.constexpr,
    C_ROW: tl.constexpr,
    CAP: tl.constexpr,
    D: tl.constexpr,
    TILE_D: tl.constexpr,
    POP_WEIGHT: tl.constexpr = False,
    QUERY_NORM: tl.constexpr = False,
    REFINE_CAP: tl.constexpr = 0,
):
    summary = tl.program_id(0).to(tl.int64)
    row = tl.program_id(1).to(tl.int64)
    dim = tl.arange(0, TILE_D)
    valid = summary < tl.minimum(tl.maximum(tl.load(Lengths + row), 0), CAP)
    count = tl.load(Counts + row * C_ROW + summary, mask=valid, other=0)
    valid = valid & (count > 0)
    if REFINE_CAP > 0:
        valid = valid & (count <= REFINE_CAP)
    query = tl.load(Queries + row * Q_ROW + dim, mask=dim < D, other=0).to(tl.float32)
    if QUERY_NORM:
        # Paper §3.2 Eq. 11: normalize query by per-head RMS for routing only.
        q_inv_rms = tl.rsqrt(tl.maximum(tl.sum(query * query, axis=0) / D, 1.0e-12))
        query = query * q_inv_rms
    key = tl.load(
        Keys + row * K_ROW + summary * K_SUMMARY + dim,
        mask=valid & (dim < D),
        other=0,
    ).to(tl.float32)
    score = tl.sum(query * key, axis=0) * scale
    if POP_WEIGHT:
        score = score + tl.log(tl.maximum(count.to(tl.float32), 1.0))
    # NaNs never win routing. Negative infinity is the invalid-entry sentinel.
    score = tl.where(valid & (score == score), score, float("-inf"))
    tl.store(Scores + row * CAP + summary, score)


@triton.jit
def _lod_threshold_select(
    Scores,
    Counts,
    Lengths,
    OpenBits,
    IDs,
    Values,
    threshold,
    C_ROW: tl.constexpr,
    CAP: tl.constexpr,
    WORDS: tl.constexpr,
    K: tl.constexpr,
    TILE: tl.constexpr,
    ENTRY_RULE: tl.constexpr = False,
    REFINE_CAP: tl.constexpr = 0,
):
    """Sort-free Appendix A.6 threshold selector (region or entry rule).

    Normalizes proxy softmax mass over all live nonempty regions (including
    regions exceeding REFINE_CAP), then opens eligible regions into both:
    - ``OpenBits``: uncapped spill-free uint32 bitmask (all opened regions).
    - ``IDs`` / ``Values``: prefix-sum-compacted first ``K`` opened regions in
      ascending logical index order (if >K open, ``OpenBits`` is authoritative).
    """
    row = tl.program_id(0).to(tl.int64)
    index = tl.arange(0, TILE)
    limit = tl.minimum(tl.maximum(tl.load(Lengths + row), 0), CAP)
    in_bounds = index < limit
    counts = tl.load(Counts + row * C_ROW + index, mask=in_bounds, other=0)
    scores = tl.load(Scores + row * CAP + index, mask=in_bounds, other=float("-inf"))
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

    # Pack opened decisions into spill-free uint32 bitmask (1 bit per summary).
    # TILE is guaranteed >= 32 and a power of two, so reshape is atomic-free.
    bit_val = opened.to(tl.uint32) << (index % 32).to(tl.uint32)
    packed = tl.sum(tl.reshape(bit_val, (TILE // 32, 32)), axis=1).to(tl.uint32)
    word_off = tl.arange(0, TILE // 32)
    tl.store(OpenBits + row * WORDS + word_off, packed, mask=word_off < WORDS)

    # Compact into fixed-width IDs/Values without racing: write opened slots
    # [0, total_open) and clear only the disjoint tail [total_open, K).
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
def _lod_topk(
    Scores,
    IDs,
    Values,
    CAP: tl.constexpr,
    K: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    index = tl.arange(0, TILE)
    scores = tl.load(Scores + row * CAP + index, mask=index < CAP, other=float("-inf"))
    # Repeated reduction avoids unstable sort tie breaking and writes directly
    # into the caller-owned output. Use tl.range to avoid unrolling large K.
    for rank in tl.range(0, K, num_stages=1):
        best = tl.max(scores, axis=0)
        winner = tl.min(
            tl.where((index < CAP) & (scores == best), index, 2147483647), axis=0
        )
        valid = best > float("-inf")
        tl.store(IDs + row * K + rank, tl.where(valid, winner, -1))
        tl.store(Values + row * K + rank, best)
        scores = tl.where(index == winner, float("-inf"), scores)


class LoDRoutingWorkspace:
    """Preallocated dot-product/top-k router shared by all summary tiers.

    Allocate before capture. ``route`` performs only metadata validation and
    launches kernels; lengths and counts may change in-place on graph replay.
    Ties select the lowest logical ID. Empty rows yield -1 IDs and -inf scores.
    Finite input vectors are required; NaN and -inf scores are excluded.
    The single-program top-k implementation currently bounds capacity to 65536;
    larger hierarchies need a tiled selection implementation before integration.
    This primitive does not implement sparse-indexer multihead ReLU aggregation;
    that aggregation belongs to the sparse selector rather than this router.
    """

    def __init__(
        self,
        rows: int,
        capacity: int,
        top_k: int,
        device: torch.device,
        *,
        scale: float = 1.0,
        population_weight: bool = False,
        normalize_routing_query: bool = False,
        refinement_cap: int | None = None,
        routing_mode: str = "topk",
        threshold_rule: str = "entry",
        region_threshold: float = 64.0,
    ):
        for name, value in (("rows", rows), ("capacity", capacity), ("top_k", top_k)):
            if type(value) is not int or value <= 0:
                raise ValueError(f"LoD routing {name} must be a positive integer")
        if capacity > 65536 or rows > 65535:
            raise ValueError(
                "LoD routing currently supports capacity <= 65536 and rows <= 65535"
            )
        if top_k > capacity:
            raise ValueError("LoD routing top_k must not exceed capacity")
        if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
            raise ValueError("LoD routing scale must be finite and positive")
        if not isinstance(population_weight, bool) or not isinstance(
            normalize_routing_query, bool
        ):
            raise ValueError("LoD routing boolean flags must be bool")
        if refinement_cap is not None and (
            type(refinement_cap) is not int or refinement_cap <= 0
        ):
            raise ValueError(
                "LoD routing refinement_cap must be a positive integer or None"
            )
        if routing_mode not in ("topk", "threshold"):
            raise ValueError("LoD routing_mode must be 'topk' or 'threshold'")
        if threshold_rule not in ("region", "entry"):
            raise ValueError("LoD threshold_rule must be 'region' or 'entry'")
        if (
            type(region_threshold) not in (int, float)
            or not math.isfinite(region_threshold)
            or region_threshold <= 0
        ):
            raise ValueError("LoD region_threshold must be a finite positive number")
        self.rows = rows
        self.capacity = capacity
        self.top_k = top_k
        self.scale = float(scale)
        self.population_weight = population_weight
        self.normalize_routing_query = normalize_routing_query
        self.refinement_cap = refinement_cap
        self.routing_mode = routing_mode
        self.threshold_rule = threshold_rule
        self.region_threshold = float(region_threshold)
        self.bit_words = (capacity + 31) // 32
        self.scores = torch.empty((rows, capacity), dtype=torch.float32, device=device)
        self.ids = torch.empty((rows, top_k), dtype=torch.int32, device=device)
        self.values = torch.empty((rows, top_k), dtype=torch.float32, device=device)
        self.open_bits = torch.zeros(
            (rows, self.bit_words), dtype=torch.uint32, device=device
        )

    def route(
        self,
        queries: torch.Tensor,
        representatives: torch.Tensor,
        counts: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return borrowed (IDs, scores), overwritten by the next invocation.

        Shapes: queries [rows, D], representatives [rows, capacity, D],
        counts [rows, capacity], lengths [rows]. Representatives must already
        include the configured key scaling. Only contiguous feature dimensions
        are required; row strides may include padding or broadcast (zero).
        """
        if queries.ndim != 2 or queries.shape[0] != self.rows or queries.shape[1] <= 0:
            raise ValueError("LoD routing query geometry mismatch")
        dim = queries.shape[1]
        if (
            representatives.shape != (self.rows, self.capacity, dim)
            or counts.shape != (self.rows, self.capacity)
            or lengths.shape != (self.rows,)
        ):
            raise ValueError("LoD routing summary geometry mismatch")
        if (
            queries.stride(-1) != 1
            or representatives.stride(-1) != 1
            or counts.stride(-1) != 1
            or not lengths.is_contiguous()
        ):
            raise ValueError(
                "LoD routing requires contiguous feature/metadata dimensions"
            )
        floats = (torch.float32, torch.float16, torch.bfloat16)
        integers = (torch.int32, torch.int64)
        if (
            queries.dtype not in floats
            or representatives.dtype not in floats
            or counts.dtype not in integers
            or lengths.dtype not in integers
        ):
            raise ValueError(
                "LoD routing requires floating summaries and integer metadata"
            )
        if not queries.is_cuda or any(
            tensor.device != self.scores.device
            for tensor in (queries, representatives, counts, lengths)
        ):
            raise ValueError("LoD routing tensors must share one GPU device")
        if torch.accelerator.current_device_index() != queries.device.index:
            raise ValueError("LoD routing requires the workspace GPU to be current")
        use_threshold = self.routing_mode == "threshold"
        # In threshold mode (Paper App. A.6), +log(count) is always included so
        # proxy softmax reflects regional mass, and capped regions remain in
        # Scores so they contribute to the softmax denominator before gating.
        score_cap = 0 if use_threshold else (self.refinement_cap or 0)
        pop_weight = self.population_weight or use_threshold
        _lod_score_summaries[(self.capacity, self.rows)](
            queries,
            representatives,
            counts,
            lengths,
            self.scores,
            self.scale,
            queries.stride(0),
            representatives.stride(0),
            representatives.stride(1),
            counts.stride(0),
            self.capacity,
            dim,
            triton.next_power_of_2(dim),
            pop_weight,
            self.normalize_routing_query,
            score_cap,
        )
        if use_threshold:
            _lod_threshold_select[(self.rows,)](
                self.scores,
                counts,
                lengths,
                self.open_bits,
                self.ids,
                self.values,
                self.region_threshold,
                counts.stride(0),
                self.capacity,
                self.bit_words,
                self.top_k,
                max(32, triton.next_power_of_2(self.capacity)),
                self.threshold_rule == "entry",
                self.refinement_cap or 0,
            )
        else:
            _lod_topk[(self.rows,)](
                self.scores,
                self.ids,
                self.values,
                self.capacity,
                self.top_k,
                triton.next_power_of_2(self.capacity),
            )
        return self.ids, self.values
