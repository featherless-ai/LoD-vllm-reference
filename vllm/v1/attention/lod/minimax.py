# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax's reference two-budget centroid expansion, without host reads."""

from vllm.triton_utils import tl, triton

from .sparse_centroids import SparseAttLoDCentroidRouter, _lod_centroid_usable


@triton.jit
def _minimax_route_budget(
    Allowed,
    Routes,
    Owners,
    Requests,
    Lengths,
    Generation,
    Wanted,
    Coverage,
    Available,
    Sizes,
    Valid,
    Status,
    R: tl.constexpr,
    CAP: tl.constexpr,
    HEADS: tl.constexpr,
    BLOCK: tl.constexpr,
    UNIT: tl.constexpr,
    MAX_UNITS: tl.constexpr,
    UNIT_TILE: tl.constexpr,
    BASE_ROUTES: tl.constexpr,
    EXPANDED_ROUTES: tl.constexpr,
    MINIMUM: tl.constexpr,
    SINK: tl.constexpr,
    LOCAL: tl.constexpr,
    ROUTE_TILE: tl.constexpr,
):
    """Try configured routes, then native top-k routes, then all visible blocks.

    Count mandatory windows and uncovered tails in both budgets, as the reference
    does. The borrowed mask temporarily holds two bits per block; a second pass
    publishes the chosen mask. One CTA owns each row, so no extra workspace or
    inter-CTA coordination is needed. Tile blocks to bound register pressure.
    """
    row = tl.program_id(0).to(tl.int64)
    query = row // HEADS
    request = tl.load(Requests + query).to(tl.int64)
    length = tl.maximum(tl.load(Lengths + query), 0)
    visible = tl.minimum(tl.cdiv(length, BLOCK), CAP)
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
    rank = tl.arange(0, ROUTE_TILE)
    routes = tl.load(
        Routes + row * EXPANDED_ROUTES + rank, mask=rank < EXPANDED_ROUTES, other=-1
    )
    usable &= tl.sum((routes >= 0).to(tl.int32), 0) > 0
    offsets = tl.arange(0, 256)
    if not usable:
        # Padded queries and unavailable history must not pay expansion work.
        for start in tl.range(0, CAP, 256, num_stages=1):
            block = start + offsets
            tl.store(Allowed + row * CAP + block, 1, mask=block < CAP)
        return
    initial_count = tl.full((), 0, tl.int32)
    expanded_count = tl.full((), 0, tl.int32)
    for start in tl.range(0, CAP, 256, num_stages=1):
        block = start + offsets
        unit = block[:, None] * BLOCK // UNIT + tl.arange(0, UNIT_TILE)[None, :]
        covered = (
            (unit * UNIT < coverage)
            & (unit * UNIT < (block[:, None] + 1) * BLOCK)
            & ((unit + 1) * UNIT > block[:, None] * BLOCK)
            & (unit < MAX_UNITS)
            & (block[:, None] < CAP)
        )
        owners = tl.load(
            Owners + request * MAX_UNITS + unit, mask=usable & covered, other=-1
        )
        forced = (block < SINK) | (block >= tl.maximum(0, visible - LOCAL))
        initial = forced | ((block + 1) * BLOCK > coverage)
        expanded = initial
        for k in range(EXPANDED_ROUTES):
            route = tl.load(Routes + row * EXPANDED_ROUTES + k)
            member = (
                tl.sum(((owners == route) & covered & (route >= 0)).to(tl.int32), 1) > 0
            )
            initial |= member & (k < BASE_ROUTES)
            expanded |= member
        live = (block < visible) & (block < CAP)
        initial_count += tl.sum((initial & live).to(tl.int32), 0)
        expanded_count += tl.sum((expanded & live).to(tl.int32), 0)
        flags = initial.to(tl.uint8) | (expanded.to(tl.uint8) << 1)
        tl.store(Allowed + row * CAP + block, flags, mask=block < CAP)
    tl.debug_barrier()
    needed = tl.minimum(MINIMUM, visible)
    use_expanded = initial_count < needed
    fallback = ~usable | (
        tl.where(use_expanded, expanded_count, initial_count) < needed
    )
    for start in tl.range(0, CAP, 256, num_stages=1):
        block = start + offsets
        flags = tl.load(Allowed + row * CAP + block, mask=block < CAP, other=0)
        chosen = tl.where(use_expanded, (flags & 2) != 0, (flags & 1) != 0)
        tl.store(Allowed + row * CAP + block, chosen | fallback, mask=block < CAP)


@triton.jit
def _minimax_threshold_budget(
    Allowed,
    OpenBits,
    Owners,
    Requests,
    Lengths,
    Generation,
    Wanted,
    Coverage,
    Available,
    Sizes,
    Valid,
    Status,
    R: tl.constexpr,
    CAP: tl.constexpr,
    HEADS: tl.constexpr,
    BLOCK: tl.constexpr,
    UNIT: tl.constexpr,
    MAX_UNITS: tl.constexpr,
    UNIT_TILE: tl.constexpr,
    MINIMUM: tl.constexpr,
    SINK: tl.constexpr,
    LOCAL: tl.constexpr,
    WORDS: tl.constexpr,
    WORDS_TILE: tl.constexpr,
):
    """O(1) uint32 bitmask budget gate for MiniMax threshold centroid routing.

    Replaces the K-way route scan with direct bit tests against OpenBits. If
    fewer than ``MINIMUM`` visible blocks open (or no centroid bit is set),
    falls back to opening all visible blocks to preserve recall safety.
    """
    row = tl.program_id(0).to(tl.int64)
    query = row // HEADS
    request = tl.load(Requests + query).to(tl.int64)
    length = tl.maximum(tl.load(Lengths + query), 0)
    visible = tl.minimum(tl.cdiv(length, BLOCK), CAP)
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
    w_idx = tl.arange(0, WORDS_TILE)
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
    offsets = tl.arange(0, 256)
    if not usable:
        for start in tl.range(0, CAP, 256, num_stages=1):
            block = start + offsets
            tl.store(Allowed + row * CAP + block, 1, mask=block < CAP)
        return
    open_count = tl.full((), 0, tl.int32)
    for start in tl.range(0, CAP, 256, num_stages=1):
        block = start + offsets
        unit = block[:, None] * BLOCK // UNIT + tl.arange(0, UNIT_TILE)[None, :]
        covered = (
            (unit * UNIT < coverage)
            & (unit * UNIT < (block[:, None] + 1) * BLOCK)
            & ((unit + 1) * UNIT > block[:, None] * BLOCK)
            & (unit < MAX_UNITS)
            & (block[:, None] < CAP)
        )
        owners = tl.load(
            Owners + request * MAX_UNITS + unit, mask=usable & covered, other=-1
        )
        o_valid = usable & covered & (owners >= 0)
        safe_owner = tl.where(o_valid, owners, 0)
        word_idx = safe_owner >> 5
        bit_idx = safe_owner & 31
        word = tl.load(
            OpenBits + row * WORDS + word_idx,
            mask=o_valid & (word_idx < WORDS),
            other=0,
        )
        bit_set = ((word >> bit_idx.to(tl.uint32)) & 1) != 0
        member = tl.sum((o_valid & bit_set).to(tl.int32), 1) > 0
        forced = (block < SINK) | (block >= tl.maximum(0, visible - LOCAL))
        chosen = forced | ((block + 1) * BLOCK > coverage) | member
        live = (block < visible) & (block < CAP)
        open_count += tl.sum((chosen & live).to(tl.int32), 0)
        tl.store(Allowed + row * CAP + block, chosen, mask=block < CAP)
    tl.debug_barrier()
    needed = tl.minimum(MINIMUM, visible)
    fallback = open_count < needed
    if fallback:
        for start in tl.range(0, CAP, 256, num_stages=1):
            block = start + offsets
            tl.store(
                Allowed + row * CAP + block,
                tl.full((256,), 1, tl.uint8),
                mask=block < CAP,
            )


class SparseAttLoDMiniMaxCentroidRouter(SparseAttLoDCentroidRouter):
    """Reference budget expansion using the parent's fixed score/route buffers.

    Reserve max(requested routes, native top-k), capped by centroid capacity.
    The smaller requested set remains authoritative when it already fills the
    budget. This matches the reference expansion policy, not a claim of complete
    model parity or speedup. Mutable masks retain the single-owner contract.
    Core safety rules still open partial blocks and unusable/empty routes,
    including edge cases where a zero-local-window reference mode would not.
    """

    def __init__(
        self,
        progress,
        queries,
        heads,
        max_tokens,
        sparse_block_size,
        route_count,
        *,
        minimum_blocks,
        sink_blocks=0,
        local_blocks=0,
        weighted_heads=False,
        scale=1.0,
        population_weight=False,
        normalize_routing_query=False,
        refinement_cap=None,
        routing_mode="topk",
        threshold_rule="entry",
        region_threshold=64.0,
    ):
        if (
            type(minimum_blocks) is not int
            or minimum_blocks <= 0
            or type(route_count) is not int
            or not 0 < route_count <= progress.hierarchy.capacity
            or any(type(x) is not int or x < 0 for x in (sink_blocks, local_blocks))
            or type(sparse_block_size) is not int
            or sparse_block_size <= 0
        ):
            raise ValueError("MiniMax LoD route budgets/windows are invalid")
        unit_tile = triton.next_power_of_2(
            triton.cdiv(sparse_block_size, progress.unit_tokens) + 1
        )
        if 256 * unit_tile > 65536:
            raise ValueError("MiniMax centroid owner tile exceeds 65536 elements")
        expanded = min(progress.hierarchy.capacity, max(route_count, minimum_blocks))
        super().__init__(
            progress,
            queries,
            heads,
            max_tokens,
            sparse_block_size,
            expanded,
            weighted_heads=weighted_heads,
            scale=scale,
            population_weight=population_weight,
            normalize_routing_query=normalize_routing_query,
            refinement_cap=refinement_cap,
            routing_mode=routing_mode,
            threshold_rule=threshold_rule,
            region_threshold=region_threshold,
        )
        self.base_routes, self.minimum_blocks = route_count, minimum_blocks
        self.sink, self.local = sink_blocks, local_blocks

    def route(
        self,
        queries,
        requests,
        lengths,
        weights=None,
        *,
        active_queries: int | None = None,
    ):
        # Parent validation/scoring/top-k stay shared. Compute the conditional
        # two-budget policy directly into the owned mask without running the
        # parent's all-expanded membership pass first.
        rows = self._score_and_select_routes(
            queries, requests, lengths, weights, active_queries=active_queries
        )
        p, h = self.progress, self.progress.hierarchy
        if rows > 0:
            if self.routing_mode == "threshold":
                _minimax_threshold_budget[(rows,)](
                    self.allowed,
                    self.open_bits,
                    p.unit_owners,
                    requests,
                    lengths,
                    p.generation,
                    p.wanted_generation,
                    p.coverage,
                    p.available,
                    h.lengths,
                    p.valid,
                    p.status,
                    h.rows,
                    self.capacity,
                    self.out_heads,
                    self.sparse_block_size,
                    p.unit_tokens,
                    p.unit_owners.shape[1],
                    self.unit_tile,
                    self.minimum_blocks,
                    self.sink,
                    self.local,
                    self.bit_words,
                    max(2, triton.next_power_of_2(self.bit_words)),
                )
            else:
                _minimax_route_budget[(rows,)](
                    self.allowed,
                    self.ids,
                    p.unit_owners,
                    requests,
                    lengths,
                    p.generation,
                    p.wanted_generation,
                    p.coverage,
                    p.available,
                    h.lengths,
                    p.valid,
                    p.status,
                    h.rows,
                    self.capacity,
                    self.out_heads,
                    self.sparse_block_size,
                    p.unit_tokens,
                    p.unit_owners.shape[1],
                    self.unit_tile,
                    self.base_routes,
                    self.route_count,
                    self.minimum_blocks,
                    self.sink,
                    self.local,
                    triton.next_power_of_2(self.route_count),
                )
        return self.allowed
