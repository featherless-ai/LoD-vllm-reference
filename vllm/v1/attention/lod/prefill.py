# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fixed-workspace ragged sparse prefill over parent scheduler metadata."""

import torch

from vllm.triton_utils import tl, triton

from .session import FullAttLoDSession, SparseAttLoDSession


@triton.jit
def _lod_visible_blocks(
    Table,
    Lengths,
    Valid,
    COLS: tl.constexpr,
    BLOCKS: tl.constexpr,
    B: tl.constexpr,
    MAX: tl.constexpr,
):
    unit = tl.program_id(0).to(tl.int64)
    row, block = unit // COLS, unit % COLS
    length = tl.load(Lengths + row)
    physical = tl.load(Table + unit).to(tl.int64)
    count = tl.minimum(B, tl.maximum(length - block * B, 0))
    valid = (length >= 0) & (length <= MAX) & (physical >= 0) & (physical < BLOCKS)
    # Prefix sharing may repeat physical IDs; their longest valid prefix wins.
    tl.atomic_max(Valid + physical, count, mask=valid & (count > 0))


@triton.jit(do_not_specialize=["OFFSET", "N", "NR"])
def _lod_pack_query_tile(
    Q,
    Weights,
    CU,
    SeqLengths,
    TileQ,
    TileWeights,
    Requests,
    Lengths,
    OFFSET,
    N,
    NR,
    H: tl.constexpr,
    D: tl.constexpr,
    HD: tl.constexpr,
    TH: tl.constexpr,
    MAX: tl.constexpr,
    WEIGHTED: tl.constexpr,
    QROW: tl.constexpr,
    QHEAD: tl.constexpr,
    QDIM: tl.constexpr,
):
    row = tl.program_id(0)
    token = OFFSET + row
    # Upper bound of query_start_loc, including zero-length request intervals.
    lo = 0
    hi = NR
    while lo < hi:
        mid = (lo + hi) // 2
        end = tl.load(CU + mid + 1)
        take_right = end <= token
        lo = tl.where(take_right, mid + 1, lo)
        hi = tl.where(take_right, hi, mid)
    request = lo.to(tl.int64)
    valid = (token < N) & (request < NR)
    start = tl.load(CU + request, mask=valid, other=0)
    end = tl.load(CU + request + 1, mask=valid, other=0)
    seq = tl.load(SeqLengths + request, mask=valid, other=0)
    valid &= (start >= 0) & (start <= token) & (token < end) & (end <= N)
    valid &= (seq >= end - start) & (seq <= MAX)
    # Full CUDA graphs pad query capacity independently of live token counts.
    # Trailing repeated starts are valid; binary search masks all padded rows.
    total = tl.load(CU + NR)
    valid &= (tl.load(CU) == 0) & (total >= 0) & (total <= N)
    visible = seq - (end - start) + token - start + 1
    tl.store(Requests + row, tl.where(valid, request, -1))
    tl.store(Lengths + row, tl.where(valid, visible, 0))
    dim = tl.arange(0, HD)
    q = tl.load(
        Q
        + token.to(tl.int64) * QROW
        + (dim.to(tl.int64) // D) * QHEAD
        + (dim.to(tl.int64) % D) * QDIM,
        mask=valid & (dim < H * D),
        other=0.0,
    )
    tl.store(TileQ + row.to(tl.int64) * H * D + dim, q, mask=dim < H * D)
    if WEIGHTED:
        head = tl.arange(0, TH)
        w = tl.load(
            Weights + token.to(tl.int64) * H + head, mask=valid & (head < H), other=0.0
        )
        tl.store(TileWeights + row.to(tl.int64) * H + head, w, mask=head < H)


class SparseAttLoDPrefill:
    """Ragged batch adapter using a fixed-size sparse session query tile.

    Inputs follow packed scheduler order: cumulative query starts [R+1], final
    sequence lengths [R], and the parent block table [R, columns]. The query at
    packed offset j in request r sees seq_len[r] - query_len[r] + j + 1 tokens.
    The scheduler must supply monotone cumulative starts and valid prefix-cache
    mappings; all native KV writes must precede this call on the same stream.

    Query shape and table shape are capture-static, while cumulative starts,
    sequence lengths, mappings, queries and weights may vary on replay. The
    final cumulative start may be below query capacity for graph padding. Summary
    maintenance runs once per batch. Token/direct routing uses only each tile's
    causal lengths, so full physical summaries cannot expose future tokens.
    Queries may be strided views. Outputs are borrowed and overwritten on the
    next invocation. Allocate and warm each query layout before graph capture.
    Invalid cumulative endpoints mask all rows instead of reading unsafe memory;
    scheduler metadata validation remains the caller's responsibility.
    This is a correctness baseline, not a fused
    long-context prefill implementation.
    """

    def __init__(
        self,
        session: SparseAttLoDSession,
        max_query_tokens: int,
        *,
        query_dtype: torch.dtype = torch.bfloat16,
    ):
        if type(max_query_tokens) is not int or max_query_tokens <= 0:
            raise ValueError("LoD prefill requires positive query capacity")
        if query_dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise ValueError("LoD prefill query dtype must be floating point")
        s = session.selector
        if triton.next_power_of_2(s.heads * s.head_dim) > 65536:
            raise ValueError("LoD prefill query packing tile exceeds 65536 elements")
        self.session = session
        self.capacity = max_query_tokens
        device = session.means.device
        self.queries = torch.empty(
            (s.queries, s.heads, s.head_dim), device=device, dtype=query_dtype
        )
        self.weights = (
            torch.empty((s.queries, s.heads), device=device, dtype=torch.float32)
            if s.weighted
            else None
        )
        self.requests = torch.empty(s.queries, device=device, dtype=torch.int32)
        self.lengths = torch.empty_like(self.requests)
        # Native request-local reductions use request lengths directly. Only
        # physical summaries or packed decoding need per-physical-block counts.
        self.valid_tokens = (
            torch.zeros(session.num_blocks, device=device, dtype=torch.int32)
            if session.pages is None or session.decoder is not None
            else None
        )
        self.output = torch.empty(
            (max_query_tokens, s.refiner.out_heads, s.refiner.top_k),
            device=device,
            dtype=torch.int32,
        )

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        block_table: torch.Tensor,
        query_start_loc: torch.Tensor,
        seq_lens: torch.Tensor,
        weights: torch.Tensor | None = None,
        *,
        committed_lengths: torch.Tensor | None = None,
        generations: torch.Tensor | None = None,
        admission_steps: int = 1,
    ) -> torch.Tensor:
        """Return [packed tokens, output heads, top_k] logical block IDs.

        Apply the explicit admission step budget once per batch, not per tile.
        Its value is fixed for a captured graph; lengths and epochs remain live.
        """
        self.session.validate_admission_steps(admission_steps)
        s = self.session.selector
        n = queries.shape[0] if queries.ndim else -1
        if (
            queries.shape != (n, s.heads, s.head_dim)
            or n > self.capacity
            or queries.dtype != self.queries.dtype
        ):
            raise ValueError("LoD prefill query shape/dtype exceeds workspace")
        nr = seq_lens.numel()
        if (
            seq_lens.shape != (nr,)
            or query_start_loc.shape != (nr + 1,)
            or block_table.ndim != 2
            or block_table.shape[0] != nr
            or nr == 0
            or block_table.shape[1] * s.block_size < s.max_tokens
        ):
            raise ValueError("LoD prefill scheduler metadata shape mismatch")
        if any(
            t.dtype not in (torch.int32, torch.int64)
            for t in (seq_lens, query_start_loc, block_table)
        ):
            raise ValueError("LoD prefill scheduler metadata must be integer")
        tensors = (seq_lens, query_start_loc, block_table)
        if s.weighted:
            if (
                weights is None
                or weights.shape != (n, s.heads)
                or weights.dtype not in (torch.float32, torch.bfloat16, torch.float16)
            ):
                raise ValueError("LoD weighted prefill requires packed head weights")
            tensors += (weights,)
        elif weights is not None:
            raise ValueError("LoD unweighted prefill does not accept weights")
        if queries.device != self.queries.device or any(
            t.device != self.queries.device or not t.is_contiguous() for t in tensors
        ):
            raise ValueError(
                "LoD prefill inputs must be contiguous on the workspace GPU"
            )
        if torch.accelerator.current_device_index() != self.queries.device.index:
            raise ValueError("LoD prefill workspace GPU must be current")
        if self.valid_tokens is not None:
            self.valid_tokens.zero_()
            _lod_visible_blocks[(nr * block_table.shape[1],)](
                block_table,
                seq_lens,
                self.valid_tokens,
                block_table.shape[1],
                self.session.num_blocks,
                s.block_size,
                s.max_tokens,
            )
        readable_keys = self.session.maintain(
            keys,
            self.valid_tokens,
            block_table=block_table,
            seq_lens=seq_lens,
            committed_lengths=committed_lengths,
            generations=generations,
            admission_steps=admission_steps,
        )
        for offset in range(0, n, s.queries):
            _lod_pack_query_tile[(s.queries,)](
                queries,
                queries if weights is None else weights,
                query_start_loc,
                seq_lens,
                self.queries,
                self.queries if self.weights is None else self.weights,
                self.requests,
                self.lengths,
                offset,
                n,
                nr,
                s.heads,
                s.head_dim,
                triton.next_power_of_2(s.heads * s.head_dim),
                triton.next_power_of_2(s.heads),
                s.max_tokens,
                s.weighted,
                *queries.stride(),
            )
            ids = s.select(
                self.queries,
                readable_keys,
                self.session.means,
                self.session.rms,
                self.session.counts,
                block_table,
                self.requests,
                self.lengths,
                self.weights,
                key_scale=self.session.key_scale,
                # Launch only rows consumed below, including single-token decode.
                active_queries=min(s.queries, n - offset),
            )
            count = min(s.queries, n - offset)
            self.output[offset : offset + count].copy_(ids[:count])
        # Drain the GPU command queue once per multi-tile long prefill layer
        # outside CUDA graph capture to prevent ROCm/HSA kernarg ring exhaustion
        # on deep chunked prefill while keeping decode and graph capture free of
        # host synchronization.
        if (
            n > nr
            and n >= max(256, 8 * s.queries)
            and not torch.cuda.is_current_stream_capturing()
        ):
            torch.accelerator.synchronize()
        return self.output[:n]


class FullAttLoDPrefill:
    """Causal full-attention tiles over packed scheduler query metadata.

    Uses the same device-side request/causal mapping as sparse prefill. Native
    K/V and queries can be strided views; only a bounded query tile is packed.
    Summaries are rebuilt once per batch, after native KV writes. Model-specific
    noncausal masks, ALiBi and logit soft-capping are not supported here.
    Default FP32 outputs are borrowed until the next call. Backends can set
    allocate_output=False and supply their existing output tensor. Allocate and warm
    each layout before capture; shapes are capture-static, metadata is not.
    Invalid cumulative endpoints mask every output row to zero; the caller is
    responsible for validating scheduler metadata outside the captured path.
    """

    def __init__(
        self,
        session: FullAttLoDSession,
        max_query_tokens: int,
        *,
        query_dtype: torch.dtype = torch.bfloat16,
        allocate_output: bool = True,
    ):
        if type(max_query_tokens) is not int or max_query_tokens <= 0:
            raise ValueError("LoD full prefill requires positive query capacity")
        if query_dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise ValueError("LoD full prefill requires floating query dtype")
        if type(allocate_output) is not bool:
            raise ValueError("LoD output allocation flag must be boolean")
        state = session.state
        r = state.reservation
        if triton.next_power_of_2(state.query_heads * r.key_dim) > 65536:
            raise ValueError(
                "LoD full prefill query packing tile exceeds 65536 elements"
            )
        self.session, self.capacity = session, max_query_tokens
        device = state.output.device
        self.queries = torch.empty(
            (state.queries, state.query_heads, r.key_dim),
            device=device,
            dtype=query_dtype,
        )
        self.requests = torch.empty(state.queries, device=device, dtype=torch.int32)
        self.lengths = torch.empty_like(self.requests)
        self.valid_tokens = torch.empty(
            state.num_blocks, device=device, dtype=torch.int32
        )
        # Engine backends should use their existing attention output instead
        # of reserving a full-batch output tensor on every transformer layer.
        self.output = (
            torch.empty(
                (max_query_tokens, state.query_heads, r.value_dim),
                device=device,
                dtype=torch.float32,
            )
            if allocate_output
            else None
        )

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        block_table: torch.Tensor,
        query_start_loc: torch.Tensor,
        seq_lens: torch.Tensor,
        *,
        output: torch.Tensor | None = None,
        written_slots: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run causal tiles into borrowed FP32 storage or a caller-owned output.

        Caller output must not alias input cache/query storage. FP16/BF16/FP32
        destinations are supported; copying each FP32 tile performs conversion.
        Optional slots select incremental page publication; callers must obey
        ``FullAttLoDState.rebuild``'s write-ownership and scale-stability contract.
        Omit slots after external KV imports to refresh all resident summaries.
        """
        state = self.session.state
        r = state.reservation
        n = queries.shape[0] if queries.ndim else -1
        if (
            queries.shape != (n, state.query_heads, r.key_dim)
            or n > self.capacity
            or queries.dtype != self.queries.dtype
        ):
            raise ValueError("LoD full prefill query shape/dtype exceeds workspace")
        nr = seq_lens.numel()
        if (
            seq_lens.shape != (nr,)
            or query_start_loc.shape != (nr + 1,)
            or block_table.ndim != 2
            or block_table.shape[0] != nr
            or nr == 0
            or block_table.shape[1] * r.block_size < self.session.selector.max_tokens
            or any(
                t.dtype not in (torch.int32, torch.int64)
                for t in (seq_lens, query_start_loc, block_table)
            )
        ):
            raise ValueError("LoD full prefill scheduler metadata mismatch")
        state._validate_device(queries, contiguous=False)
        state._validate_device(seq_lens, query_start_loc, block_table)
        if output is None:
            if self.output is None:
                raise ValueError("LoD full prefill requires caller-owned output")
            output = self.output[:n]
        if output.shape != (n, state.query_heads, r.value_dim) or output.dtype not in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
        ):
            raise ValueError("LoD full prefill output geometry/dtype mismatch")
        state._validate_device(output, contiguous=False)
        if written_slots is None:
            self.valid_tokens.zero_()
            _lod_visible_blocks[(nr * block_table.shape[1],)](
                block_table,
                seq_lens,
                self.valid_tokens,
                block_table.shape[1],
                state.num_blocks,
                r.block_size,
                self.session.selector.max_tokens,
            )
        self.session.maintain(
            keys,
            values,
            self.valid_tokens,
            block_table=block_table,
            seq_lens=seq_lens,
            written_slots=written_slots,
            query_start_loc=query_start_loc,
        )
        for offset in range(0, n, state.queries):
            _lod_pack_query_tile[(state.queries,)](
                queries,
                queries,
                query_start_loc,
                seq_lens,
                self.queries,
                self.queries,
                self.requests,
                self.lengths,
                offset,
                n,
                nr,
                state.query_heads,
                r.key_dim,
                triton.next_power_of_2(state.query_heads * r.key_dim),
                triton.next_power_of_2(state.query_heads),
                self.session.selector.max_tokens,
                False,
                *queries.stride(),
            )
            result = self.session.select_and_attend(
                self.queries, keys, values, block_table, self.requests, self.lengths
            )
            count = min(state.queries, n - offset)
            output[offset : offset + count].copy_(result[:count])
        return output
