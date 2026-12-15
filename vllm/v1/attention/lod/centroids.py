# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Novelty-seeded centroid updates with fixed-address, graph-safe storage.

The input unit can be a token, page, or chunk: sums, RMS sums, and token
counts preserve weighting across these choices. Assignment uses frozen scores,
then a separate merge kernel updates each centroid without atomics. Scheduling,
exactly-once admission, and posting-list publication belong to the session.
"""

import math

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _lod_representative(
    Sums,
    RMS,
    Counts,
    offset,
    dim,
    D: tl.constexpr,
    USE_RMS: tl.constexpr,
    CLAMP: tl.constexpr,
):
    count = tl.load(Counts + offset)
    sums = tl.load(Sums + offset * D + dim, mask=dim < D, other=0)
    mean = sums / tl.maximum(count, 1)
    if USE_RMS:
        norm = tl.sqrt(tl.sum(mean * mean, 0) / D)
        rms = tl.load(RMS + offset) / tl.maximum(count, 1)
        scale = rms / tl.maximum(norm, 1.0e-30)
        if CLAMP > 0:
            scale = tl.minimum(tl.maximum(scale, 1.0), CLAMP)
        mean = mean * scale
    return tl.where(count > 0, mean, 0.0)


@triton.jit
def _lod_centroid_scores(
    InSums,
    InRMS,
    InCounts,
    Sums,
    RMS,
    Counts,
    Lengths,
    Reset,
    Active,
    Existing,
    Pair,
    Coherence,
    N: tl.constexpr,
    C: tl.constexpr,
    D: tl.constexpr,
    TD: tl.constexpr,
    USE_RMS: tl.constexpr,
    CLAMP: tl.constexpr,
    ASSIGN_MODE: tl.constexpr = 0,
):
    row = tl.program_id(0).to(tl.int64)
    incoming = tl.program_id(1)
    reference = tl.program_id(2)
    if tl.load(Active + row) == 0:
        return
    dim = tl.arange(0, TD)
    if ASSIGN_MODE == 0:
        a = _lod_representative(
            InSums, InRMS, InCounts, row * N + incoming, dim, D, USE_RMS, CLAMP
        )
    else:
        a_off = row * N + incoming
        a_cnt = tl.load(InCounts + a_off)
        a_mean = tl.load(
            InSums + a_off * D + dim, mask=dim < D, other=0.0
        ) / tl.maximum(a_cnt, 1)
        a_rms = tl.sqrt(tl.sum(a_mean * a_mean, 0) / D)
        a = tl.where(a_cnt > 0, a_mean / tl.maximum(a_rms, 1.0e-30), 0.0)
    old = tl.where(tl.load(Reset + row) != 0, 0, tl.load(Lengths + row))
    if reference < C:
        score = float("-inf")
        rho = 1.0
        if reference < old:
            if ASSIGN_MODE == 0:
                b = _lod_representative(
                    Sums, RMS, Counts, row * C + reference, dim, D, USE_RMS, CLAMP
                )
                score = tl.sum(a * b, 0)
            else:
                b_off = row * C + reference
                b_cnt = tl.load(Counts + b_off)
                b_mean = tl.load(
                    Sums + b_off * D + dim, mask=dim < D, other=0.0
                ) / tl.maximum(b_cnt, 1)
                b_rms = tl.sqrt(tl.sum(b_mean * b_mean, 0) / D)
                b = tl.where(b_cnt > 0, b_mean / tl.maximum(b_rms, 1.0e-30), 0.0)
                score = tl.sum(a * b, 0) / D
                if ASSIGN_MODE == 2:
                    # Paper §3.2 Eq. 10: rho_r = rms(k_bar_r) / mean_i(rms(k_i)).
                    mean_tok_rms = tl.load(RMS + b_off) / tl.maximum(b_cnt, 1)
                    rho = tl.minimum(
                        tl.maximum(b_rms / tl.maximum(mean_tok_rms, 1.0e-30), 0.0),
                        1.0,
                    )
        tl.store(Existing + (row * N + incoming) * C + reference, score)
        if (ASSIGN_MODE == 2) & (incoming == 0):
            tl.store(Coherence + row * C + reference, rho)
    else:
        if ASSIGN_MODE == 0:
            b = _lod_representative(
                InSums, InRMS, InCounts, row * N + reference - C, dim, D, USE_RMS, CLAMP
            )
            tl.store(Pair + (row * N + incoming) * N + reference - C, tl.sum(a * b, 0))
        else:
            b_off = row * N + reference - C
            b_cnt = tl.load(InCounts + b_off)
            b_mean = tl.load(
                InSums + b_off * D + dim, mask=dim < D, other=0.0
            ) / tl.maximum(b_cnt, 1)
            b_rms = tl.sqrt(tl.sum(b_mean * b_mean, 0) / D)
            b = tl.where(b_cnt > 0, b_mean / tl.maximum(b_rms, 1.0e-30), 0.0)
            tl.store(
                Pair + (row * N + incoming) * N + reference - C, tl.sum(a * b, 0) / D
            )


@triton.jit
def _lod_centroid_assign(
    Existing,
    Pair,
    Coherence,
    Lengths,
    Reset,
    Active,
    Targets,
    Assignments,
    NextLengths,
    N: tl.constexpr,
    C: tl.constexpr,
    TC: tl.constexpr,
    APPLY_COHERENCE: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    unit = tl.arange(0, N)
    old = tl.load(Lengths + row)
    if tl.load(Active + row) == 0:
        tl.store(Assignments + row * N + unit, -1)
        tl.store(NextLengths + row, old)
        return
    old = tl.where(tl.load(Reset + row) != 0, 0, old)
    # A nonempty admission always needs at least one centroid.
    target = tl.minimum(C, tl.maximum(1, tl.load(Targets + row)))
    append = tl.minimum(N, tl.maximum(target - old, 0))
    centroid = tl.arange(0, TC)
    scores = tl.load(
        Existing + (row * N + unit[:, None]) * C + centroid[None, :],
        mask=centroid[None, :] < old,
        other=float("-inf"),
    )
    # Novelty seeding uses directional similarity (Paper §3.1) before coherence.
    novelty = tl.where(old > 0, tl.max(scores, 1), 0.0)
    precedes = (novelty[None, :] < novelty[:, None]) | (
        (novelty[None, :] == novelty[:, None]) & (unit[None, :] < unit[:, None])
    )
    seed = tl.sum(precedes.to(tl.int32), 1) < append
    seed_id = old + tl.cumsum(seed.to(tl.int32), 0) - 1
    assign_scores = scores
    if APPLY_COHERENCE:
        coh = tl.load(
            Coherence + row * C + centroid,
            mask=centroid < old,
            other=1.0,
        )
        # Apply rho_r <= 1 only to positive cosines so low-coherence centroids
        # cannot gain an advantage when all cosine similarities are negative.
        weighted = tl.where(scores > 0.0, scores * coh[None, :], scores)
        assign_scores = tl.where(centroid[None, :] < old, weighted, float("-inf"))
    existing_best = tl.max(assign_scores, 1)
    existing_id = tl.min(
        tl.where(
            (assign_scores == existing_best[:, None]) & (centroid[None, :] < old),
            centroid[None, :],
            2147483647,
        ),
        1,
    )
    pair = tl.load(Pair + (row * N + unit[:, None]) * N + unit[None, :])
    pair = tl.where(seed[None, :], pair, float("-inf"))
    new_best = tl.max(pair, 1)
    new_id = tl.min(
        tl.where(
            seed[None, :] & (pair == new_best[:, None]), seed_id[None, :], 2147483647
        ),
        1,
    )
    winner = tl.where(existing_best >= new_best, existing_id, new_id)
    tl.store(Assignments + row * N + unit, tl.where(seed, seed_id, winner))
    tl.store(NextLengths + row, old + append)


@triton.jit
def _lod_centroid_merge(
    InSums,
    InRMS,
    InCounts,
    Assignments,
    Reset,
    Active,
    Sums,
    RMS,
    Counts,
    Representatives,
    N: tl.constexpr,
    C: tl.constexpr,
    D: tl.constexpr,
    TD: tl.constexpr,
    USE_RMS: tl.constexpr,
    CLAMP: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    centroid = tl.program_id(1)
    if tl.load(Active + row) == 0:
        return
    unit = tl.arange(0, N)
    dim = tl.arange(0, TD)
    belongs = tl.load(Assignments + row * N + unit) == centroid
    reset = tl.load(Reset + row) != 0
    if (tl.sum(belongs.to(tl.int32), 0) == 0) & ~reset:
        return
    values = tl.load(
        InSums + (row * N + unit[:, None]) * D + dim[None, :],
        mask=belongs[:, None] & (dim[None, :] < D),
        other=0.0,
    )
    norms = tl.load(InRMS + row * N + unit, mask=belongs, other=0.0)
    weights = tl.load(InCounts + row * N + unit, mask=belongs, other=0)
    offset = row * C + centroid
    old = tl.load(Sums + offset * D + dim, mask=(dim < D) & ~reset, other=0.0)
    old_rms = tl.load(RMS + offset, mask=~reset, other=0.0)
    old_count = tl.load(Counts + offset, mask=~reset, other=0)
    sums = old + tl.sum(values, 0)
    rms = old_rms + tl.sum(norms, 0)
    count = old_count + tl.sum(weights, 0)
    mean = sums / tl.maximum(count, 1)
    if USE_RMS:
        norm = tl.sqrt(tl.sum(mean * mean, 0) / D)
        scale = rms / tl.maximum(count, 1) / tl.maximum(norm, 1.0e-30)
        if CLAMP > 0:
            scale = tl.minimum(tl.maximum(scale, 1.0), CLAMP)
        mean = mean * scale
    tl.store(Sums + offset * D + dim, sums, mask=dim < D)
    tl.store(RMS + offset, rms)
    tl.store(Counts + offset, count)
    tl.store(Representatives + offset * D + dim, mean, mask=dim < D)


class LoDCentroidHierarchy:
    """Incremental clustering primitive, independent of model/cache layout.

    Allocate before capture and warm up with the same shapes. All update inputs
    must remain at stable addresses during replay. Active rows contain exactly
    ``units`` eligible, positive-count summaries with finite statistics. Targets
    are device-side desired centroid counts (clamped to [1, capacity]).

    Seeds are selected by frozen maximum inner-product similarity to existing
    centroids, not Euclidean distance or iterative farthest-point sampling.
    Empty-state ties seed the earliest units; selected seeds are numbered in
    chronological order. This preserves deterministic batched novelty semantics.

    The caller must admit each batch exactly once, in order; calling ``update``
    twice adds the batch twice. Reset clears an active row before admission;
    inactive rows remain untouched. Returned assignments are valid only until
    the next update and must be published by the caller before then.
    """

    def __init__(
        self,
        rows: int,
        units: int,
        capacity: int,
        head_dim: int,
        device: torch.device,
        *,
        key_scaling: str = "rms",
        summary_dtype: torch.dtype = torch.bfloat16,
        rms_scale_max: float | None = None,
        assignment_mode: str = "dot",
    ):
        if any(type(x) is not int or x <= 0 for x in (rows, units, capacity, head_dim)):
            raise ValueError("LoD centroid dimensions must be positive integers")
        if units & (units - 1):
            raise ValueError("LoD centroid admission width must be a power of two")
        if units + capacity > 65535:
            raise ValueError("LoD centroid score grid exceeds supported capacity")
        # These baseline kernels materialize admission-by-centroid and pairwise
        # tiles. Reject oversized tiles before allocation/JIT; a tiled variant
        # is required for larger admissions, not silent policy truncation.
        largest_tile = units * max(
            1 << (capacity - 1).bit_length(),
            units,
            1 << (head_dim - 1).bit_length(),
        )
        if largest_tile > 65536:
            raise ValueError("LoD centroid admission tile exceeds 65536 elements")
        if key_scaling not in ("rms", "mean"):
            raise ValueError("LoD centroid scaling must be rms or mean")
        if assignment_mode not in ("dot", "cosine", "coherence"):
            raise ValueError(
                "LoD centroid assignment_mode must be dot, cosine, or coherence"
            )
        if summary_dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("LoD centroid summaries must be bf16 or fp32")
        if rms_scale_max is not None and (
            not math.isfinite(rms_scale_max) or rms_scale_max < 1
        ):
            raise ValueError("LoD centroid RMS clamp must be finite and >= 1")
        self.rows, self.units, self.capacity, self.head_dim = (
            rows,
            units,
            capacity,
            head_dim,
        )
        self.use_rms = key_scaling == "rms"
        self.assignment_mode = assignment_mode
        self._assign_mode_id = {"dot": 0, "cosine": 1, "coherence": 2}[assignment_mode]
        self.clamp = rms_scale_max or 0.0
        self.sums = torch.zeros(
            (rows, capacity, head_dim), device=device, dtype=torch.float32
        )
        self.rms = torch.zeros((rows, capacity), device=device, dtype=torch.float32)
        self.counts = torch.zeros((rows, capacity), device=device, dtype=torch.int32)
        self.representatives = torch.zeros_like(self.sums, dtype=summary_dtype)
        self.lengths = torch.zeros(rows, device=device, dtype=torch.int32)
        self.next_lengths = torch.empty_like(self.lengths)
        self.assignments = torch.empty((rows, units), device=device, dtype=torch.int32)
        self.existing_scores = torch.empty(
            (rows, units, capacity), device=device, dtype=torch.float32
        )
        self.pair_scores = torch.empty(
            (rows, units, units), device=device, dtype=torch.float32
        )
        self.coherence = (
            torch.ones((rows, capacity), device=device, dtype=torch.float32)
            if assignment_mode == "coherence"
            else None
        )

    def validate_inputs(
        self,
        sums: torch.Tensor,
        rms: torch.Tensor,
        counts: torch.Tensor,
        targets: torch.Tensor,
        active: torch.Tensor,
        reset: torch.Tensor,
    ) -> None:
        """Validate host-visible tensor metadata before any state mutation."""
        r, n, d = self.rows, self.units, self.head_dim
        expected = (
            (sums, (r, n, d), torch.float32),
            (rms, (r, n), torch.float32),
            (counts, (r, n), torch.int32),
            (targets, (r,), torch.int32),
            (active, (r,), torch.int32),
            (reset, (r,), torch.int32),
        )
        if not sums.is_cuda or any(
            t.shape != shape
            or t.dtype != dtype
            or not t.is_contiguous()
            or t.device != self.sums.device
            for t, shape, dtype in expected
        ):
            raise ValueError("LoD centroid inputs must match geometry/dtype on one GPU")
        if torch.accelerator.current_device_index() != sums.device.index:
            raise ValueError("LoD centroid workspace GPU must be current")

    def update(
        self,
        sums: torch.Tensor,
        rms: torch.Tensor,
        counts: torch.Tensor,
        targets: torch.Tensor,
        active: torch.Tensor,
        reset: torch.Tensor,
    ) -> torch.Tensor:
        """Assign and merge one admission batch, without allocations or host reads."""
        self.validate_inputs(sums, rms, counts, targets, active, reset)
        r, n, c, d = self.rows, self.units, self.capacity, self.head_dim
        td = triton.next_power_of_2(d)
        _lod_centroid_scores[(r, n, c + n)](
            sums,
            rms,
            counts,
            self.sums,
            self.rms,
            self.counts,
            self.lengths,
            reset,
            active,
            self.existing_scores,
            self.pair_scores,
            self.coherence if self.coherence is not None else self.rms,
            n,
            c,
            d,
            td,
            self.use_rms,
            self.clamp,
            self._assign_mode_id,
        )
        _lod_centroid_assign[(r,)](
            self.existing_scores,
            self.pair_scores,
            self.coherence if self.coherence is not None else self.rms,
            self.lengths,
            reset,
            active,
            targets,
            self.assignments,
            self.next_lengths,
            n,
            c,
            triton.next_power_of_2(c),
            self._assign_mode_id == 2,
        )
        _lod_centroid_merge[(r, c)](
            sums,
            rms,
            counts,
            self.assignments,
            reset,
            active,
            self.sums,
            self.rms,
            self.counts,
            self.representatives,
            n,
            c,
            d,
            td,
            self.use_rms,
            self.clamp,
        )
        self.lengths.copy_(self.next_lengths)
        return self.assignments
