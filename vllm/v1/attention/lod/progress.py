# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exactly-once centroid admission and bounded logical-unit posting lists.

All metadata is device-resident. Publication follows prepare -> cluster ->
preflight -> commit on one stream. Errors invalidate the row until its scheduler
supplies a new generation; callers must gate routing on ``valid`` and fall back
or surface ``status`` outside capture. A failed row is never partially published.
"""

import torch

from vllm.triton_utils import tl, triton

from .centroids import LoDCentroidHierarchy


@triton.jit
def _lod_prepare_admission(
    Generation,
    Wanted,
    Coverage,
    Ends,
    Available,
    PendingReset,
    Reset,
    Active,
    Status,
    Valid,
    Lengths,
    BATCH_TOKENS: tl.constexpr,
    MAX_TOKENS: tl.constexpr,
):
    row = tl.program_id(0)
    wanted = tl.load(Wanted + row)
    if wanted < 0:
        tl.store(Active + row, 0)
        tl.store(Reset + row, 0)
        tl.store(Valid + row, 0)
        return
    changed = wanted != tl.load(Generation + row)
    coverage = tl.where(changed, 0, tl.load(Coverage + row))
    status = tl.where(changed, 0, tl.load(Status + row))
    pending = tl.where(changed, 1, tl.load(PendingReset + row))
    if changed:
        tl.store(Generation + row, wanted)
        tl.store(Coverage + row, 0)
        tl.store(Lengths + row, 0)
        tl.store(PendingReset + row, 1)
    end = tl.load(Ends + row)
    available = tl.load(Available + row)
    # Equal/older ends are no-ops: replaying a committed admission is idempotent.
    advance = end > coverage
    bad = (
        (end < 0)
        | (available < coverage)
        | (
            advance
            & (
                (end != coverage + BATCH_TOKENS)
                | (end > available)
                | (end > MAX_TOKENS)
            )
        )
    )
    status = status | tl.where(bad, 1, 0)
    tl.store(Status + row, status)
    tl.store(Active + row, (advance & (status == 0)).to(tl.int32))
    tl.store(Reset + row, pending)
    tl.store(Valid + row, ((coverage > 0) & (status == 0)).to(tl.int32))


@triton.jit
def _lod_preflight_postings(
    Assignments,
    Counts,
    Active,
    Reset,
    Status,
    N: tl.constexpr,
    C: tl.constexpr,
    MAX_POSTS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    centroid = tl.program_id(1)
    if tl.load(Active + row) == 0:
        return
    unit = tl.arange(0, N)
    assignments = tl.load(Assignments + row * N + unit)
    invalid = tl.sum(((assignments < 0) | (assignments >= C)).to(tl.int32), 0) > 0
    matched = tl.sum((assignments == centroid).to(tl.int32), 0)
    old = tl.load(Counts + row * C + centroid)
    old = tl.where(tl.load(Reset + row) != 0, 0, old)
    error = tl.where(old + matched > MAX_POSTS, 2, 0) | tl.where(invalid, 4, 0)
    if error != 0:
        tl.atomic_or(Status + row, error)


@triton.jit
def _lod_publish_postings(
    Assignments,
    Posts,
    UnitOwners,
    Counts,
    Active,
    Reset,
    Status,
    Coverage,
    Ends,
    Valid,
    PendingReset,
    N: tl.constexpr,
    C: tl.constexpr,
    MAX_POSTS: tl.constexpr,
    UNIT_TOKENS: tl.constexpr,
    MAX_UNITS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    centroid = tl.program_id(1)
    status = tl.load(Status + row)
    if status != 0:
        if centroid == 0:
            tl.store(Valid + row, 0)
        return
    if tl.load(Active + row) == 0:
        return
    unit = tl.arange(0, N)
    belongs = tl.load(Assignments + row * N + unit) == centroid
    old = tl.load(Counts + row * C + centroid)
    old = tl.where(tl.load(Reset + row) != 0, 0, old)
    rank = tl.cumsum(belongs.to(tl.int32), 0) - 1
    # Derive start from Ends, not Coverage: another CTA publishes Coverage.
    end = tl.load(Ends + row)
    logical_unit = end // UNIT_TOKENS - N + unit
    tl.store(
        Posts + (row * C + centroid) * MAX_POSTS + old + rank,
        logical_unit,
        mask=belongs,
    )
    # The inverse posting index shares the same transaction. Exactly one
    # centroid owns each admitted unit; failed rows return before any writes.
    tl.store(UnitOwners + row * MAX_UNITS + logical_unit, centroid, mask=belongs)
    tl.store(Counts + row * C + centroid, old + tl.sum(belongs.to(tl.int32), 0))
    if centroid == 0:
        tl.store(Coverage + row, end)
        tl.store(PendingReset + row, 0)
        tl.store(Valid + row, 1)


class LoDCentroidProgress:
    """Session-owned transaction metadata for one centroid hierarchy.

    Scheduler inputs ``wanted_generation``, ``ends`` and ``available`` are
    updated in-place before replay. Negative generation marks inactive slots.
    Generation must change on slot recycling, prefix replacement or truncation,
    including recomputation/preemption that reduces available below coverage.
    Each active update consumes exactly ``hierarchy.units * unit_tokens`` tokens.
    Input summary tensors must describe that interval, and cannot alias state.

    Posting IDs index logical input units (tokens/pages/chunks), never physical
    blocks. Consumers read only the first ``posting_counts`` entries for active
    centroids, and only when ``valid`` is set. Status bits: 1 invalid admission,
    2 posting overflow, 4 invalid assignment. Either status 2 or 4 may mutate centroid
    statistics but leaves coverage/postings uncommitted and invalidates the row;
    recovery requires a new generation and a rebuild, never continuing that row.

    ``unit_owners[row, logical_unit]`` is the inverse posting index for routing.
    Only units below coverage in a valid, matching generation may be read; the
    unused suffix is deliberately uninitialized and is not cleared on reset.
    Consumers must run after update on the same stream, never concurrently with
    publication. Snapshot restoration must restore or reconstruct this index.
    Its storage costs rows * (max_tokens // unit_tokens) * 4 bytes, which future
    session/profile reservations must include (especially for token-level inputs).
    """

    def __init__(
        self,
        hierarchy: LoDCentroidHierarchy,
        unit_tokens: int,
        max_tokens: int,
        max_posts: int,
    ):
        if any(
            type(x) is not int or x <= 0 for x in (unit_tokens, max_tokens, max_posts)
        ):
            raise ValueError("LoD admission capacities must be positive integers")
        if max_tokens % unit_tokens or max_tokens > 2147483647:
            raise ValueError("LoD admission capacity must be aligned and fit int32")
        if hierarchy.units * unit_tokens > max_tokens:
            raise ValueError("LoD admission batch exceeds token capacity")
        self.hierarchy = hierarchy
        self.unit_tokens = unit_tokens
        self.max_tokens = max_tokens
        self.max_posts = max_posts
        self.max_units = max_tokens // unit_tokens
        device = hierarchy.sums.device
        rows, cap = hierarchy.rows, hierarchy.capacity
        self.generation = torch.full((rows,), -1, device=device, dtype=torch.int64)
        self.wanted_generation = torch.full_like(self.generation, -1)
        self.coverage = torch.zeros(rows, device=device, dtype=torch.int32)
        self.ends = torch.zeros_like(self.coverage)
        self.available = torch.zeros_like(self.coverage)
        self.pending_reset = torch.ones_like(self.coverage)
        self.reset = torch.ones_like(self.coverage)
        self.active = torch.zeros_like(self.coverage)
        self.status = torch.zeros_like(self.coverage)
        self.valid = torch.zeros_like(self.coverage)
        self.postings = torch.empty(
            (rows, cap, max_posts), device=device, dtype=torch.int32
        )
        self.posting_counts = torch.zeros((rows, cap), device=device, dtype=torch.int32)
        self.unit_owners = torch.empty(
            (rows, self.max_units), device=device, dtype=torch.int32
        )

    def update(
        self,
        sums: torch.Tensor,
        rms: torch.Tensor,
        counts: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """Consume at most one new batch per row; return borrowed assignments.

        Execute on the hierarchy's current device/stream, with no concurrent
        writers. Routing after this call must consult ``valid`` on the device.
        Do not read status on the host in the decode path.
        """
        h = self.hierarchy
        # Validate before any state mutation, including prepare's generation
        # change. Hierarchy.update repeats validation but has no host sync.
        h.validate_inputs(sums, rms, counts, targets, self.active, self.reset)
        _lod_prepare_admission[(h.rows,)](
            self.generation,
            self.wanted_generation,
            self.coverage,
            self.ends,
            self.available,
            self.pending_reset,
            self.reset,
            self.active,
            self.status,
            self.valid,
            h.lengths,
            h.units * self.unit_tokens,
            self.max_tokens,
        )
        assignments = h.update(sums, rms, counts, targets, self.active, self.reset)
        _lod_preflight_postings[(h.rows, h.capacity)](
            assignments,
            self.posting_counts,
            self.active,
            self.reset,
            self.status,
            h.units,
            h.capacity,
            self.max_posts,
        )
        _lod_publish_postings[(h.rows, h.capacity)](
            assignments,
            self.postings,
            self.unit_owners,
            self.posting_counts,
            self.active,
            self.reset,
            self.status,
            self.coverage,
            self.ends,
            self.valid,
            self.pending_reset,
            h.units,
            h.capacity,
            self.max_posts,
            self.unit_tokens,
            self.max_units,
        )
        return assignments
