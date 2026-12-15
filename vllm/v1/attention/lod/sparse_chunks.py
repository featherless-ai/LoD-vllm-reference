# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Query-local sparse chunk routing over causal page summaries."""

import torch

from vllm.triton_utils import tl, triton

from .full_chunks import FullAttLoDChunkCache, LoDChunkSource


class SparseAttLoDChunkCache(FullAttLoDChunkCache):
    """Reuse physical chunk ownership/reduction for one shared index-key head."""

    def __init__(
        self,
        means: torch.Tensor,
        rms: torch.Tensor,
        counts: torch.Tensor,
        block_size: int,
        page_size: int,
        max_tokens: int,
        chunk_size: int,
        *,
        num_blocks: int | None = None,
    ):
        # An explicit pool capacity distinguishes request-local source rows
        # from physical source rows, without allocating another block table.
        source = LoDChunkSource(
            means, rms, counts, block_size, page_size, num_blocks=num_blocks
        )
        super().__init__(source, max_tokens, chunk_size)


@triton.jit
def _lod_sparse_chunk_scores(
    Q,
    Means,
    RMS,
    Counts,
    ChunkMeans,
    ChunkRMS,
    ChunkCounts,
    Weights,
    Table,
    Requests,
    Lengths,
    IDs,
    Scores,
    ROWS,
    COLS,
    NB,
    H: tl.constexpr,
    OH: tl.constexpr,
    D: tl.constexpr,
    TD: tl.constexpr,
    B: tl.constexpr,
    P: tl.constexpr,
    C: tl.constexpr,
    CAP: tl.constexpr,
    WEIGHTED: tl.constexpr,
    USE_RMS: tl.constexpr,
    CLAMP: tl.constexpr,
    REQUEST_LOCAL: tl.constexpr,
    SUMMARY_PAGES: tl.constexpr,
    CACHED: tl.constexpr,
):
    chunk = tl.program_id(0).to(tl.int64)
    row = tl.program_id(1).to(tl.int64)
    query, head = row // OH, row % OH
    request = tl.load(Requests + query).to(tl.int64)
    length = tl.maximum(tl.load(Lengths + query), 0)
    page = chunk * (C // P) + tl.arange(0, C // P)
    token = page * P
    valid = (
        (request >= 0) & (request < ROWS) & (token + P <= length) & (token // B < COLS)
    )
    physical = tl.load(Table + request * COLS + token // B, mask=valid, other=-1).to(
        tl.int64
    )
    valid &= (physical >= 0) & (physical < NB)
    if REQUEST_LOCAL:
        source = request * SUMMARY_PAGES + page
        valid &= page < SUMMARY_PAGES
    else:
        source = physical * (B // P) + token % B // P
    count = tl.load(Counts + source, mask=valid, other=0)
    valid &= count == P
    dim = tl.arange(0, TD)
    pages = tl.sum(valid.to(tl.int32), 0)
    served = False
    slot = tl.full((), 0, tl.int64)
    if CACHED:
        end = (chunk + 1) * C
        eligible = (
            (request >= 0)
            & (request < ROWS)
            & (end <= length)
            & ((end - 1) // B < COLS)
            & (pages == C // P)
        )
        leader = tl.load(
            Table + request * COLS + (end - 1) // B, mask=eligible, other=-1
        ).to(tl.int64)
        eligible &= (leader >= 0) & (leader < NB)
        if C <= B:  # noqa: SIM108 - specialize physical cache layouts.
            slot = leader * (B // C) + (chunk * C % B) // C
        else:
            slot = leader
        served = tl.load(ChunkCounts + slot, mask=eligible, other=0) == C
    if served:
        mean = tl.load(ChunkMeans + slot * D + dim, mask=dim < D, other=0.0).to(
            tl.float32
        )
        avg_rms = tl.load(ChunkRMS + slot)
    else:
        # Partial or invalid cached chunks use only complete, visible pages.
        # The scalar branch avoids page-vector loads for a served cached chunk.
        means = tl.load(
            Means + source[:, None] * D + dim[None, :],
            mask=valid[:, None] & (dim[None, :] < D),
            other=0.0,
        ).to(tl.float32)
        rms = tl.load(RMS + source, mask=valid, other=0.0)
        mean = tl.sum(means, 0) / tl.maximum(pages, 1)
        mean = mean.to(Means.dtype.element_ty).to(tl.float32)
        avg_rms = tl.sum(rms, 0) / tl.maximum(pages, 1)
    if USE_RMS:
        ratio = avg_rms / tl.maximum(tl.sqrt(tl.sum(mean * mean, 0) / D), 1e-30)
        if CLAMP > 0:
            ratio = tl.minimum(tl.maximum(ratio, 1.0), CLAMP)
        mean *= ratio
    if WEIGHTED:
        score = tl.full((), 0.0, tl.float32)
        for h in range(H):
            q = tl.load(Q + (query * H + h) * D + dim, mask=dim < D, other=0.0).to(
                tl.float32
            )
            weight = tl.load(Weights + query * H + h).to(tl.float32)
            score += tl.maximum(tl.sum(mean * q, 0), 0.0) * weight
    else:
        q = tl.load(Q + (query * H + head) * D + dim, mask=dim < D, other=0.0).to(
            tl.float32
        )
        score = tl.sum(mean * q, 0)
    usable = (pages > 0) & (score == score)
    tl.store(IDs + row * CAP + chunk, tl.where(usable, chunk, -1))
    tl.store(Scores + row * CAP + chunk, tl.where(usable, score, float("-inf")))
