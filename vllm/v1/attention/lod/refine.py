# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Causal exact-token refinement of logical sparse-block candidates.

This native-cache primitive supports independent query heads and weighted ReLU
aggregation across heads. Native FP8 accepts explicit scalar/per-token scales.
Named packed codecs load tiles directly, without a full decoded cache. Packed
sparse blocks must fit within one codec block; unsupported geometry fails closed.
"""

import torch

from vllm.triton_utils import tl, triton

from .codecs import LoDKVCodecRegistry

LOD_INDEX_FLOAT_DTYPES = (
    torch.float32,
    torch.float16,
    torch.bfloat16,
    torch.float8_e4m3fn,
    torch.float8_e4m3fnuz,
    torch.float8_e5m2,
    torch.float8_e5m2fnuz,
)


def lod_index_scale_mode(keys: torch.Tensor, scale: torch.Tensor | None) -> int:
    """Validate scale metadata; values must be finite/positive by caller contract.

    Shared index keys have no KV-head axis. Scales are FP32, either scalar or
    [physical blocks, block tokens] (a trailing singleton is also accepted).
    No scale values are read on the host, including during graph capture.
    """
    if scale is None:
        if keys.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError("LoD FP8 index cache requires an explicit scale tensor")
        return 0
    if (
        scale.device != keys.device
        or scale.dtype != torch.float32
        or not scale.is_contiguous()
    ):
        raise ValueError("LoD index scales must be contiguous FP32 on the cache device")
    if scale.numel() == 1:
        return 1
    if scale.shape in (keys.shape[:2], (*keys.shape[:2], 1)):
        return 2
    raise ValueError("LoD index scale must be scalar or per-token")


@triton.jit
def _lod_index_scale(Scale, offset, valid, MODE: tl.constexpr):
    if MODE == 0:
        return tl.where(valid, 1.0, 0.0)
    elif MODE == 1:
        return tl.where(valid, tl.load(Scale), 0.0)
    else:
        return tl.load(Scale + offset, mask=valid, other=0.0)


@triton.jit
def _lod_refine_dense(
    Q,
    K,
    Weights,
    Table,
    Requests,
    Lengths,
    Candidates,
    Scores,
    KScale,
    SCALE_MODE: tl.constexpr,
    QS,
    QH,
    KB: tl.constexpr,
    KT: tl.constexpr,
    TB,
    WS,
    HEADS: tl.constexpr,
    OUT_HEADS: tl.constexpr,
    WIDTH: tl.constexpr,
    D: tl.constexpr,
    TD: tl.constexpr,
    BLOCK: tl.constexpr,
    SPARSE: tl.constexpr,
    TABLE_ROWS,
    TABLE_COLS,
    NUM_BLOCKS,
    WEIGHTED: tl.constexpr,
    LOADER: tl.constexpr,
    KD: tl.constexpr,
):
    candidate = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    query = row // OUT_HEADS
    head = row % OUT_HEADS
    block = tl.load(Candidates + row * WIDTH + candidate).to(tl.int64)
    if block < 0:
        tl.store(Scores + row * WIDTH + candidate, float("-inf"))
        return
    length = tl.maximum(tl.load(Lengths + query), 0)
    request = tl.load(Requests + query).to(tl.int64)
    if (block * SPARSE >= length) | (request < 0) | (request >= TABLE_ROWS):
        tl.store(Scores + row * WIDTH + candidate, float("-inf"))
        return
    token = block * SPARSE + tl.arange(0, SPARSE)
    if (SPARSE <= BLOCK) and ((BLOCK % SPARSE) == 0):
        logical_blk = (block * SPARSE) // BLOCK
        if logical_blk >= TABLE_COLS:
            tl.store(Scores + row * WIDTH + candidate, float("-inf"))
            return
        physical_block = tl.load(Table + request * TB + logical_blk).to(tl.int64)
        if (physical_block < 0) | (physical_block >= NUM_BLOCKS):
            tl.store(Scores + row * WIDTH + candidate, float("-inf"))
            return
        valid = token < length
        physical = physical_block
    else:
        valid = (token < length) & (token // BLOCK < TABLE_COLS)
        physical = tl.load(
            Table + request * TB + token // BLOCK, mask=valid, other=0
        ).to(tl.int64)
        valid = valid & (physical >= 0) & (physical < NUM_BLOCKS)
    dim = tl.arange(0, TD)
    if LOADER is not None:
        # Host validation guarantees every token in this sparse block maps to
        # the same physical codec packet. Keep the public scalar-block loader
        # contract; masked/padded candidates never dereference the fallback 0.
        if (SPARSE <= BLOCK) and ((BLOCK % SPARSE) == 0):
            pkt_block = physical_block
        else:
            pkt_block = tl.sum(tl.where(tl.arange(0, SPARSE) == 0, physical, 0), 0)
        key = LOADER(K, pkt_block, token % BLOCK, dim, valid, dim < D, KB, KT, KD, D)
    else:
        if (SPARSE <= BLOCK) and ((BLOCK % SPARSE) == 0):
            key = tl.load(
                K + physical_block * KB + (token[:, None] % BLOCK) * KT + dim[None, :],
                mask=valid[:, None] & (dim[None, :] < D),
                other=0.0,
            ).to(tl.float32)
        else:
            key = tl.load(
                K
                + physical[:, None] * KB
                + (token[:, None] % BLOCK) * KT
                + dim[None, :],
                mask=valid[:, None] & (dim[None, :] < D),
                other=0.0,
            ).to(tl.float32)
    key *= _lod_index_scale(
        KScale, physical * BLOCK + token % BLOCK, valid, SCALE_MODE
    )[:, None]
    if WEIGHTED:
        scores = tl.full((SPARSE,), 0.0, tl.float32)
        for h in range(HEADS):
            q = tl.load(Q + query * QS + h * QH + dim, mask=dim < D, other=0.0).to(
                tl.float32
            )
            w = tl.load(Weights + query * WS + h).to(tl.float32)
            scores += tl.maximum(tl.sum(key * q[None, :], 1), 0.0) * w
    else:
        q = tl.load(Q + query * QS + head * QH + dim, mask=dim < D, other=0.0).to(
            tl.float32
        )
        scores = tl.sum(key * q[None, :], 1)
    scores = tl.where(valid & (scores == scores), scores, float("-inf"))
    tl.store(Scores + row * WIDTH + candidate, tl.max(scores, 0))


@triton.jit
def _lod_select_blocks(
    Candidates,
    Scores,
    IDs,
    Values,
    WIDTH: tl.constexpr,
    TOPK: tl.constexpr,
    TILE: tl.constexpr,
    Lengths=None,
    OH: tl.constexpr = 1,
    S: tl.constexpr = 1,
    SINK: tl.constexpr = 0,
    LOCAL: tl.constexpr = 0,
    APPLY_PRIORITY: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, TILE)
    ids = tl.load(Candidates + row * WIDTH + col, mask=col < WIDTH, other=-1)
    scores = tl.load(Scores + row * WIDTH + col, mask=col < WIDTH, other=float("-inf"))
    scores = tl.where(ids >= 0, scores, float("-inf"))
    if APPLY_PRIORITY:
        blocks = tl.cdiv(tl.maximum(tl.load(Lengths + row // OH), 0), S)
        required = (
            (ids >= 0) & (ids < blocks) & ((ids < SINK) | (ids >= blocks - LOCAL))
        )
        scores = tl.where(required & (scores > float("-inf")), float("inf"), scores)
    for rank in tl.range(0, TOPK, num_stages=1):
        best = tl.max(scores, 0)
        winner = tl.min(tl.where((ids >= 0) & (scores == best), ids, 2147483647), 0)
        valid = best > float("-inf")
        tl.store(IDs + row * TOPK + rank, tl.where(valid, winner, -1))
        tl.store(Values + row * TOPK + rank, best)
        # Remove every occurrence, not just one candidate slot.
        scores = tl.where(ids == winner, float("-inf"), scores)


class SparseAttLoDRefiner:
    """Preallocated refinement over native or explicitly named packed keys.

    Native keys: [physical blocks, block tokens, D]; packed geometry is resolved
    by its codec. Queries: [queries, heads, D].
    Candidates: [queries, output heads, width] logical sparse-block IDs.
    In weighted mode output heads is 1 and token scores are
    sum_h(weight_h * relu(query_h dot key)); otherwise each head is independent.
    Each block's score is its maximum causal token score. Ties prefer lower
    block IDs, duplicates are removed, and unused outputs contain -1/-inf.

    Required sink/local blocks must be inserted by the selector; this primitive
    does not impose priority on them. Allocate and warm up before graph capture.
    Only finite query/key/weight inputs are supported. The baseline top-k uses
    a single reduction tile; wide candidate sets require performance validation
    and may need tiled selection before production integration.
    """

    def __init__(
        self,
        queries: int,
        heads: int,
        width: int,
        top_k: int,
        sparse_block_size: int,
        device: torch.device,
        *,
        weighted: bool = False,
    ):
        if any(
            type(x) is not int or x <= 0
            for x in (queries, heads, width, top_k, sparse_block_size)
        ):
            raise ValueError("LoD refinement dimensions must be positive integers")
        if sparse_block_size & (sparse_block_size - 1):
            raise ValueError("LoD refinement sparse block size must be a power of two")
        if width > 65536 or top_k > width:
            raise ValueError("LoD refinement requires top_k <= width <= 65536")
        self.queries, self.heads, self.width, self.top_k = queries, heads, width, top_k
        self.sparse_block_size = sparse_block_size
        self.weighted = weighted
        self.out_heads = 1 if weighted else heads
        if queries * self.out_heads > 65535:
            raise ValueError("LoD refinement row grid exceeds 65535")
        self.scores = torch.empty(
            (queries, self.out_heads, width), device=device, dtype=torch.float32
        )
        self.ids = torch.empty(
            (queries, self.out_heads, top_k), device=device, dtype=torch.int32
        )
        self.values = torch.empty_like(self.ids, dtype=torch.float32)

    def score(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        visible_lengths: torch.Tensor,
        candidates: torch.Tensor,
        weights: torch.Tensor | None = None,
        *,
        key_scale: torch.Tensor | None = None,
        codec_name: str | None = None,
        active_queries: int | None = None,
    ) -> torch.Tensor:
        """Score the active prefix of borrowed storage; suffix rows stay untouched.

        active_queries is a host-known, capture-static bound, not a device read.
        Packed bytes require an explicit codec name.
        """
        if active_queries is not None and (
            type(active_queries) is not int or not 0 <= active_queries <= self.queries
        ):
            raise ValueError("LoD active_queries must fit query capacity")
        packed = keys.dtype == torch.uint8
        if (
            queries.ndim != 3
            or queries.shape[:2] != (self.queries, self.heads)
            or keys.ndim != 3
            or (not packed and keys.shape[2] != queries.shape[2])
            or min(keys.shape) <= 0
            or queries.stride(-1) != 1
            or keys.stride(-1) != 1
        ):
            raise ValueError("LoD refinement key/query geometry mismatch")
        d = queries.shape[2]
        if self.sparse_block_size * (1 << (d - 1).bit_length()) > 65536:
            raise ValueError("LoD refinement token tile exceeds 65536 elements")
        if (
            candidates.shape != self.scores.shape
            or not candidates.is_contiguous()
            or candidates.dtype != torch.int32
            or block_table.ndim != 2
            or block_table.stride(-1) != 1
            or min(block_table.shape) <= 0
            or requests.shape != (self.queries,)
            or visible_lengths.shape != (self.queries,)
        ):
            raise ValueError("LoD refinement metadata geometry mismatch")
        if any(
            t.dtype not in (torch.int32, torch.int64)
            for t in (block_table, requests, visible_lengths)
        ):
            raise ValueError("LoD refinement requires integer metadata")
        if not requests.is_contiguous() or not visible_lengths.is_contiguous():
            raise ValueError("LoD refinement requires contiguous per-query metadata")
        floats = (torch.float32, torch.float16, torch.bfloat16)
        if queries.dtype not in floats or (
            not packed and keys.dtype not in LOD_INDEX_FLOAT_DTYPES
        ):
            raise ValueError(
                "LoD refinement requires floating queries and native floating keys"
            )
        loader, kb, kt, kd, block = (
            None,
            keys.stride(0),
            keys.stride(1),
            keys.stride(2),
            keys.shape[1],
        )
        if packed:
            codec, kb, kt, kd, block = LoDKVCodecRegistry.resolve(
                keys, d, self.sparse_block_size, codec_name=codec_name
            )
            if key_scale is not None:
                raise ValueError("LoD packed codecs already apply their own scales")
            if block <= 0 or block % self.sparse_block_size:
                raise ValueError(
                    "LoD packed refinement needs sparse blocks within codec blocks"
                )
            loader, scale_mode = codec.triton_load_k_tile, 0
        else:
            if codec_name is not None:
                raise ValueError("LoD direct refinement codec requires packed bytes")
            scale_mode = lod_index_scale_mode(keys, key_scale)
        if self.weighted:
            if (
                weights is None
                or weights.shape != (self.queries, self.heads)
                or weights.dtype not in floats
                or weights.stride(-1) != 1
            ):
                raise ValueError(
                    "LoD weighted refinement requires [queries, heads] weights"
                )
        elif weights is not None:
            raise ValueError("LoD unweighted refinement does not accept weights")
        tensors = (queries, keys, block_table, requests, visible_lengths, candidates)
        if weights is not None:
            tensors += (weights,)
        if not queries.is_cuda or any(t.device != self.scores.device for t in tensors):
            raise ValueError("LoD refinement tensors must share one GPU")
        if torch.accelerator.current_device_index() != queries.device.index:
            raise ValueError("LoD refinement workspace GPU must be current")
        q_cnt = self.queries if active_queries is None else active_queries
        rows = q_cnt * self.out_heads
        if rows > 0:
            _lod_refine_dense[(self.width, rows)](
                queries,
                keys,
                queries if weights is None else weights,
                block_table,
                requests,
                visible_lengths,
                candidates,
                self.scores,
                keys if key_scale is None else key_scale,
                scale_mode,
                queries.stride(0),
                queries.stride(1),
                kb,
                kt,
                block_table.stride(0),
                0 if weights is None else weights.stride(0),
                self.heads,
                self.out_heads,
                self.width,
                d,
                triton.next_power_of_2(d),
                block,
                self.sparse_block_size,
                block_table.shape[0],
                block_table.shape[1],
                keys.shape[0],
                self.weighted,
                loader,
                kd,
            )
        return self.scores

    def refine(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        visible_lengths: torch.Tensor,
        candidates: torch.Tensor,
        weights: torch.Tensor | None = None,
        *,
        key_scale: torch.Tensor | None = None,
        codec_name: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score candidates and return borrowed top-k IDs and score buffers."""
        self.score(
            queries,
            keys,
            block_table,
            requests,
            visible_lengths,
            candidates,
            weights,
            key_scale=key_scale,
            codec_name=codec_name,
        )
        rows = self.queries * self.out_heads
        _lod_select_blocks[(rows,)](
            candidates,
            self.scores,
            self.ids,
            self.values,
            self.width,
            self.top_k,
            triton.next_power_of_2(self.width),
        )
        return self.ids, self.values
