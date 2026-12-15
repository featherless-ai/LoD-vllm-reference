# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fast cached-page sparse LoD indexer (incremental update + fused MFMA kernels).

Designed for block-sparse lightning indexers using unmodified native KV caches
(`[num_blocks, block_size, head_dim]`) with `page_cache_policy="cache"`.

Key properties:
  - Fixed-address, CUDA-graph-safe and async-scheduling-safe (zero host syncs
    and zero dynamic allocations on the hot path).
  - Incremental page-summary maintenance driven directly by `slot_mapping`:
    only physical blocks written in the current step are updated (O(num_tokens)
    instead of O(num_blocks * block_size)).
  - Single-launch fused decode kernel (`_lod_sparse_fast_decode`) with optional
    inline token refinement (`refinement="token"`) or direct page-max selection
    (`refinement="none"`), reading `page_size`x fewer K vectors than exact scan.
  - Single-launch 2D MFMA `tl.dot` causal prefill kernel (`_lod_sparse_fast_prefill`)
    scoring `BM=64` queries against `BN=64` cached pages per tile on tensor cores.
"""

from __future__ import annotations

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _lod_sparse_fast_update_pages(
    Keys,
    SlotMapping,
    PageReps,
    NumTokens,
    KB: tl.constexpr,
    KT: tl.constexpr,
    KD: tl.constexpr,
    B: tl.constexpr,
    P: tl.constexpr,
    PPB: tl.constexpr,
    D: tl.constexpr,
    TD: tl.constexpr,
    USE_RMS: tl.constexpr,
    CLAMP: tl.constexpr,
):
    """Incrementally update RMS-rescaled page representatives for written slots.

    Launched with grid `(num_tokens,)` (or `(cdiv(num_tokens, P) + max_seqs,)`).
    For decode (`num_tokens <= max_seqs`), each CTA updates the 1 page containing
    its written slot. For prefill, only the last token of each page (or the
    final token in the batch) performs the reduction so each touched page is
    written at most once without races.
    """
    tok = tl.program_id(0)
    if tok >= NumTokens:
        return
    slot = tl.load(SlotMapping + tok).to(tl.int64)
    if slot < 0:
        return
    page_id = slot // P
    # Deduplicate within a contiguous prefill batch: only the last token in a
    # run that maps to `page_id` reduces and stores that page.
    if tok + 1 < NumTokens:
        next_slot = tl.load(SlotMapping + tok + 1).to(tl.int64)
        if next_slot >= 0 and (next_slot // P) == page_id:
            return

    phys_block = slot // B
    in_block = slot % B
    page_in_block = in_block // P
    valid_in_page = (in_block % P) + 1  # tokens [0 .. valid_in_page-1] in page

    dim = tl.arange(0, TD)
    d_mask = dim < D
    t_offs = tl.arange(0, P)
    t_mask = t_offs < valid_in_page
    page_base = phys_block * KB + (page_in_block * P) * KT

    # Vectorized load of all valid tokens in the page ([P, TD]) in one shot.
    k_mat = tl.load(
        Keys + page_base + t_offs[:, None] * KT + dim[None, :] * KD,
        mask=t_mask[:, None] & d_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    inv_n = 1.0 / tl.maximum(valid_in_page, 1).to(tl.float32)
    mean = tl.sum(k_mat, axis=0) * inv_n
    if USE_RMS:
        tok_rms = tl.where(t_mask, tl.sqrt(tl.sum(k_mat * k_mat, axis=1) / D), 0.0)
        rms = tl.sum(tok_rms, axis=0) * inv_n
        norm = tl.sqrt(tl.sum(mean * mean, axis=0) / D)
        scale = rms / tl.maximum(norm, 1.0e-30)
        if CLAMP > 0.0:
            scale = tl.minimum(tl.maximum(scale, 1.0), CLAMP)
        mean = mean * scale

    out_off = (phys_block * PPB + page_in_block) * D
    tl.store(PageReps + out_off + dim, mean.to(PageReps.dtype.element_ty), mask=d_mask)


@triton.jit
def _lod_sparse_fast_update_regions(
    PageReps,
    BlockTable,
    SeqLens,
    RegionReps,
    BT0,
    BT1,
    B: tl.constexpr,
    S: tl.constexpr,
    P: tl.constexpr,
    PPB: tl.constexpr,
    PPS: tl.constexpr,
    R_BLOCKS: tl.constexpr,
    MAX_REGIONS: tl.constexpr,
    D: tl.constexpr,
    TD: tl.constexpr,
):
    """Build/update Tier-2 region representatives (`R_BLOCKS` sparse blocks =
    `R_BLOCKS * S` tokens, e.g. 8 * 128 = 1024 tokens) by averaging cached
    Tier-1 `PageReps` with RMS rescaling.

    Grid: `(num_regions_to_update, num_reqs)`.
    During decode, only the single active tail region per request is updated
    (grid `(1, nd)` -> ~2 us!). During prefill, all touched regions are updated
    in parallel (`~15 us` for 16K tokens!).
    """
    reg_id = tl.program_id(0)
    req_id = tl.program_id(1)
    seq_len = tl.maximum(tl.load(SeqLens + req_id), 0)
    region_tokens: tl.constexpr = R_BLOCKS * S
    num_regions = tl.minimum(tl.cdiv(seq_len, region_tokens), MAX_REGIONS)
    if reg_id >= num_regions:
        return

    dim = tl.arange(0, TD)
    d_mask = dim < D
    s_per_b: tl.constexpr = B // S
    acc = tl.zeros((TD,), dtype=tl.float32)
    rms_sum = tl.full((), 0.0, dtype=tl.float32)
    cnt = tl.full((), 0, dtype=tl.int32)

    b_base = reg_id * R_BLOCKS
    for rb in range(R_BLOCKS):
        b_id = b_base + rb
        if b_id * S < seq_len:
            parent_l = b_id // s_per_b
            sub_b = b_id % s_per_b
            phys = tl.load(BlockTable + req_id * BT0 + parent_l * BT1).to(tl.int64)
            for pp in range(PPS):
                if b_id * S + pp * P < seq_len:
                    page_global = phys * PPB + (sub_b * PPS + pp)
                    p_vec = tl.load(
                        PageReps + page_global * D + dim, mask=d_mask, other=0.0
                    ).to(tl.float32)
                    acc += p_vec
                    rms_sum += tl.sqrt(tl.sum(p_vec * p_vec, axis=0) / D)
                    cnt += 1

    inv_n = 1.0 / tl.maximum(cnt, 1).to(tl.float32)
    mean = acc * inv_n
    norm = tl.sqrt(tl.sum(mean * mean, axis=0) / D)
    rms = rms_sum * inv_n
    scale = tl.minimum(tl.maximum(rms / tl.maximum(norm, 1.0e-30), 1.0), 2.5)
    rep = tl.where(cnt > 0, mean * scale, 0.0)
    out_off = (req_id * MAX_REGIONS + reg_id) * D
    tl.store(
        RegionReps + out_off + dim, rep.to(RegionReps.dtype.element_ty), mask=d_mask
    )


@triton.jit
def _lod_sparse_fast_update_tail_region(
    PageReps,
    BlockTable,
    SeqLens,
    RegionReps,
    BT0,
    BT1,
    B: tl.constexpr,
    S: tl.constexpr,
    P: tl.constexpr,
    PPB: tl.constexpr,
    PPS: tl.constexpr,
    R_BLOCKS: tl.constexpr,
    MAX_REGIONS: tl.constexpr,
    D: tl.constexpr,
    TD: tl.constexpr,
):
    """Update only the single active tail region per decode request (grid `(nd,)`)."""
    req_id = tl.program_id(0)
    seq_len = tl.maximum(tl.load(SeqLens + req_id), 0)
    if seq_len <= 0:
        return
    region_tokens: tl.constexpr = R_BLOCKS * S
    reg_id = tl.minimum((seq_len - 1) // region_tokens, MAX_REGIONS - 1)

    dim = tl.arange(0, TD)
    d_mask = dim < D
    s_per_b: tl.constexpr = B // S
    acc = tl.zeros((TD,), dtype=tl.float32)
    rms_sum = tl.full((), 0.0, dtype=tl.float32)
    cnt = tl.full((), 0, dtype=tl.int32)

    b_base = reg_id * R_BLOCKS
    for rb in range(R_BLOCKS):
        b_id = b_base + rb
        if b_id * S < seq_len:
            parent_l = b_id // s_per_b
            sub_b = b_id % s_per_b
            phys = tl.load(BlockTable + req_id * BT0 + parent_l * BT1).to(tl.int64)
            for pp in range(PPS):
                if b_id * S + pp * P < seq_len:
                    page_global = phys * PPB + (sub_b * PPS + pp)
                    p_vec = tl.load(
                        PageReps + page_global * D + dim, mask=d_mask, other=0.0
                    ).to(tl.float32)
                    acc += p_vec
                    rms_sum += tl.sqrt(tl.sum(p_vec * p_vec, axis=0) / D)
                    cnt += 1

    inv_n = 1.0 / tl.maximum(cnt, 1).to(tl.float32)
    mean = acc * inv_n
    norm = tl.sqrt(tl.sum(mean * mean, axis=0) / D)
    rms = rms_sum * inv_n
    scale = tl.minimum(tl.maximum(rms / tl.maximum(norm, 1.0e-30), 1.0), 2.5)
    rep = tl.where(cnt > 0, mean * scale, 0.0)
    out_off = (req_id * MAX_REGIONS + reg_id) * D
    tl.store(
        RegionReps + out_off + dim, rep.to(RegionReps.dtype.element_ty), mask=d_mask
    )


@triton.jit
def _lod_sparse_fast_threshold_regions_decode(
    Q,
    RegionReps,
    SeqLens,
    OpenRegionBits,
    Q0,
    Q1,
    Q2,
    H: tl.constexpr,
    D: tl.constexpr,
    TD: tl.constexpr,
    R_TOKENS: tl.constexpr,
    MAX_REGIONS: tl.constexpr,
    BIT_WORDS: tl.constexpr,
    SCALE: tl.constexpr,
    RULE: tl.constexpr,
    THRESHOLD: tl.constexpr,
    NORM_Q: tl.constexpr,
    TILE_R: tl.constexpr,
):
    """Appendix A.6 threshold routing over Tier-2 regions (1M = 1024 regions).

    Grid: `(nd * H,)`. Single CTA per `(query, head)` row scores all live regions
    (`<= 1024` regions at 1M context = `256 KB`!), computes exact LSE, applies
    the Appendix A.6 `region` or `entry` threshold rule, and writes a packed
    `uint32` bitmask `OpenRegionBits[row, bit_word]` (always forcing region 0
    and the tail region open for sink/local safety).
    """
    row = tl.program_id(0)
    q_idx = row // H
    h_idx = row % H
    seq_len = tl.maximum(tl.load(SeqLens + q_idx), 0)
    num_regions = tl.minimum(tl.cdiv(seq_len, R_TOKENS), MAX_REGIONS)

    dim = tl.arange(0, TD)
    d_mask = dim < D
    q_raw = tl.load(Q + q_idx * Q0 + h_idx * Q1 + dim * Q2, mask=d_mask, other=0.0).to(
        tl.float32
    )
    if NORM_Q:
        q_rms = tl.sqrt(tl.sum(q_raw * q_raw, axis=0) / D + 1.0e-12)
        q_raw = q_raw / q_rms
    q_vec = q_raw * SCALE

    # Pass 1: online max & sum_exp over all live regions in tiles of TILE_R=64
    r_offs_base = tl.arange(0, TILE_R)
    m_acc = tl.full((), float("-inf"), dtype=tl.float32)
    l_acc = tl.full((), 0.0, dtype=tl.float32)
    for r_start in range(0, num_regions, TILE_R):
        r_ids = r_start + r_offs_base
        r_valid = r_ids < num_regions
        r_mat = tl.load(
            RegionReps + (q_idx * MAX_REGIONS + r_ids[:, None]) * D + dim[None, :],
            mask=r_valid[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        sc = tl.sum(r_mat * q_vec[None, :], axis=1)
        sc = tl.where(r_valid, sc, float("-inf"))
        m_tile = tl.max(sc, axis=0)
        m_new = tl.maximum(m_acc, m_tile)
        l_acc = l_acc * tl.exp(
            tl.where(m_acc > float("-inf"), m_acc - m_new, float("-inf"))
        ) + tl.sum(tl.where(r_valid, tl.exp(sc - m_new), 0.0), axis=0)
        m_acc = m_new

    lse = m_acc + tl.log(tl.maximum(l_acc, 1.0e-30))
    # Match routing.py / LoDConfigBase threshold rules:
    # RULE == 0 ("region"): exp(s - lse) > c / N_regions
    # RULE == 1 ("entry"):  exp(s - lse) * b * sqrt(seq_len) > region_entries
    total_entries = tl.maximum(seq_len.to(tl.float32), 1.0)
    thr_safe = tl.maximum(THRESHOLD, 1.0e-30)
    reg_cutoff = lse + tl.log(thr_safe / tl.maximum(num_regions.to(tl.float32), 1.0))
    entry_denom = thr_safe * tl.sqrt(total_entries)

    # Pass 2: emit packed uint32 bitmask (32 regions per word)
    bit_offs = tl.arange(0, 32)
    for w in range(BIT_WORDS):
        r_ids = w * 32 + bit_offs
        r_valid = r_ids < num_regions
        r_mat = tl.load(
            RegionReps + (q_idx * MAX_REGIONS + r_ids[:, None]) * D + dim[None, :],
            mask=r_valid[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        sc = tl.sum(r_mat * q_vec[None, :], axis=1)
        if RULE == 0:
            cutoff = reg_cutoff
        else:
            r_cnt = tl.minimum(R_TOKENS, tl.maximum(seq_len - r_ids * R_TOKENS, 1)).to(
                tl.float32
            )
            cutoff = lse + tl.log(r_cnt / entry_denom)
        forced = (r_ids == 0) | (r_ids >= tl.maximum(0, num_regions - 1))
        is_open = r_valid & (forced | (sc > cutoff))
        word = tl.sum(
            tl.where(
                is_open,
                (1 << bit_offs).to(tl.uint32),
                tl.full((32,), 0, dtype=tl.uint32),
            ),
            axis=0,
        )
        tl.store(OpenRegionBits + row * BIT_WORDS + w, word)


@triton.jit
def _lod_sparse_fast_decode_splitk_stage1(
    Q,
    PageReps,
    BlockTable,
    SeqLens,
    SplitKeys,
    OpenRegionBits,
    Q0,
    Q1,
    Q2,
    BT0,
    BT1,
    H: tl.constexpr,
    D: tl.constexpr,
    TD: tl.constexpr,
    B: tl.constexpr,
    S: tl.constexpr,
    P: tl.constexpr,
    PPB: tl.constexpr,
    PPS: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    TOPK: tl.constexpr,
    SINK: tl.constexpr,
    LOCAL: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_TILE: tl.constexpr,
    USE_REGION_MASK: tl.constexpr = False,
    R_BLOCKS: tl.constexpr = 8,
    BIT_WORDS: tl.constexpr = 1,
):
    """Split-K Stage 1: `NUM_SPLITS` CTAs per `(query, head)` score disjoint
    block ranges in parallel and each emits its local top-`TOPK` packed uint64s.

    Grid: `(NUM_SPLITS, nd * H)`. At 128K with NUM_SPLITS=16, each CTA scores
    only 64 blocks (1 tile, zero loop!) across 64 concurrent CTAs.
    """
    split_id = tl.program_id(0)
    row = tl.program_id(1)
    q_idx = row // H
    h_idx = row % H

    seq_len = tl.maximum(tl.load(SeqLens + q_idx), 0)
    num_sblocks = tl.minimum(tl.cdiv(seq_len, S), MAX_BLOCKS)
    # Strided block assignment across splits for balanced load at any seq_len
    blocks_per_split = tl.cdiv(num_sblocks, NUM_SPLITS)
    split_start = split_id * blocks_per_split
    split_end = tl.minimum(split_start + blocks_per_split, num_sblocks)

    k_offs = tl.arange(0, TOPK)
    if split_start >= split_end:
        tl.store(
            SplitKeys + (row * NUM_SPLITS + split_id) * TOPK + k_offs,
            tl.zeros((TOPK,), dtype=tl.uint64),
        )
        return

    dim = tl.arange(0, TD)
    d_mask = dim < D
    q_vec = tl.load(Q + q_idx * Q0 + h_idx * Q1 + dim * Q2, mask=d_mask, other=0.0).to(
        tl.float32
    )

    s_per_b: tl.constexpr = B // S
    b_offs_base = tl.arange(0, BLOCK_TILE)
    top_keys = tl.zeros((TOPK,), dtype=tl.uint64)
    min_top_key = tl.full((), 0, dtype=tl.uint64)

    for b_start in range(split_start, split_end, BLOCK_TILE):
        b_offs = b_start + b_offs_base
        valid = b_offs < split_end
        required = valid & (
            (b_offs < SINK) | (b_offs >= tl.maximum(0, num_sblocks - LOCAL))
        )
        tile_any = tl.full((), True, dtype=tl.int1)
        if USE_REGION_MASK:
            reg_ids = b_offs // R_BLOCKS
            safe_r = tl.where(valid, reg_ids, 0)
            w_idx = safe_r >> 5
            b_idx = safe_r & 31
            r_word = tl.load(
                OpenRegionBits + row * BIT_WORDS + w_idx,
                mask=valid & (w_idx < BIT_WORDS),
                other=0,
            )
            r_open = ((r_word >> b_idx.to(tl.uint32)) & 1) != 0
            valid = valid & (required | r_open)
            tile_any = tl.sum(valid.to(tl.int32), axis=0) > 0
        if tile_any:
            parent_l = b_offs // s_per_b
            sub_b = b_offs % s_per_b
            phys = tl.load(
                BlockTable + q_idx * BT0 + parent_l * BT1,
                mask=valid,
                other=0,
            ).to(tl.int64)

            best = tl.full((BLOCK_TILE,), float("-inf"), dtype=tl.float32)
            for pp in range(PPS):
                page_global = phys * PPB + (sub_b * PPS + pp)
                p_valid = valid & (~required) & (b_offs * S + pp * P < seq_len)
                k_tile = tl.load(
                    PageReps + page_global[:, None] * D + dim[None, :],
                    mask=p_valid[:, None] & d_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                sc = tl.sum(k_tile * q_vec[None, :], axis=1)
                sc = tl.where(p_valid, sc, float("-inf"))
                best = tl.maximum(best, sc)

            best = tl.where(required, float("inf"), best)
            best = tl.where(valid, best, float("-inf"))

            bits = best.to(tl.uint32, bitcast=True)
            sign_mask = tl.where((bits & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000).to(
                tl.uint32
            )
            pack = ((bits ^ sign_mask).to(tl.uint64) << 32) | (
                (~b_offs).to(tl.uint32).to(tl.uint64)
            )
            pack = tl.where(valid, pack, tl.zeros((BLOCK_TILE,), dtype=tl.uint64))

            tile_max = tl.max(pack, axis=0)
            if tile_max > min_top_key:
                s_tile = tl.sort(pack, descending=True)
                s_2 = tl.reshape(s_tile, (BLOCK_TILE // TOPK, TOPK))
                best_tile = tl.max(
                    tl.where(
                        tl.arange(0, BLOCK_TILE // TOPK)[:, None] == 0,
                        s_2,
                        tl.zeros((BLOCK_TILE // TOPK, TOPK), dtype=tl.uint64),
                    ),
                    axis=0,
                )
                merged = tl.reshape(tl.join(top_keys, best_tile), (2 * TOPK,))
                m_sorted = tl.sort(merged, descending=True)
                m_2 = tl.reshape(m_sorted, (2, TOPK))
                top_keys = tl.max(
                    tl.where(
                        tl.arange(0, 2)[:, None] == 0,
                        m_2,
                        tl.zeros((2, TOPK), dtype=tl.uint64),
                    ),
                    axis=0,
                )
                min_top_key = tl.min(top_keys, axis=0)

    tl.store(SplitKeys + (row * NUM_SPLITS + split_id) * TOPK + k_offs, top_keys)


@triton.jit
def _lod_sparse_fast_decode_splitk_stage2(
    SplitKeys,
    SeqLens,
    OutTopk,
    OUT0,
    OUT1,
    OUT2,
    H: tl.constexpr,
    S: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    TOPK: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    ROCM_OUT: tl.constexpr,
):
    """Split-K Stage 2: Single-shot merge of `NUM_SPLITS * TOPK` (256) keys."""
    row = tl.program_id(0)
    q_idx = row // H
    h_idx = row % H
    seq_len = tl.maximum(tl.load(SeqLens + q_idx), 0)
    num_sblocks = tl.minimum(tl.cdiv(seq_len, S), MAX_BLOCKS)

    TOTAL: tl.constexpr = NUM_SPLITS * TOPK
    offs = tl.arange(0, TOTAL)
    keys = tl.load(SplitKeys + row * TOTAL + offs)
    sorted_keys = tl.sort(keys, descending=True)
    reshaped = tl.reshape(sorted_keys, (NUM_SPLITS, TOPK))
    top_keys = tl.max(
        tl.where(
            tl.arange(0, NUM_SPLITS)[:, None] == 0,
            reshaped,
            tl.zeros((NUM_SPLITS, TOPK), dtype=tl.uint64),
        ),
        axis=0,
    )
    out_ids = (~(top_keys & 0xFFFFFFFF).to(tl.uint32)).to(tl.int32)
    out_valid = (top_keys != 0) & (out_ids >= 0) & (out_ids < num_sblocks)
    out_ids = tl.where(out_valid, out_ids, -1)
    k_offs = tl.arange(0, TOPK)
    if ROCM_OUT:
        tl.store(OutTopk + h_idx * OUT0 + q_idx * OUT1 + k_offs * OUT2, out_ids)
    else:
        tl.store(OutTopk + q_idx * OUT0 + h_idx * OUT1 + k_offs * OUT2, out_ids)


@triton.jit
def _lod_sparse_fast_score_blocks_decode(
    Q,
    PageReps,
    BlockTable,
    SeqLens,
    BlockScores,
    BlockIds,
    Q0,
    Q1,
    Q2,
    BT0,
    BT1,
    H: tl.constexpr,
    D: tl.constexpr,
    TD: tl.constexpr,
    B: tl.constexpr,
    S: tl.constexpr,
    P: tl.constexpr,
    PPB: tl.constexpr,
    PPS: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    SINK: tl.constexpr,
    LOCAL: tl.constexpr,
    BLOCK_TILE: tl.constexpr,
):
    """Score sparse blocks for decode queries using cached page representatives.

    Grid: `(cdiv(MAX_BLOCKS, BLOCK_TILE), nd * H)`.
    Each CTA scores `BLOCK_TILE` sparse blocks (`BLOCK_TILE * PPS` cached pages)
    for one `(query, head)` row, reading `P`x less HBM than exact token scoring.
    """
    tile = tl.program_id(0)
    row = tl.program_id(1)
    q_idx = row // H
    h_idx = row % H

    seq_len = tl.maximum(tl.load(SeqLens + q_idx), 0)
    num_sblocks = tl.cdiv(seq_len, S)
    b_start = tile * BLOCK_TILE
    if b_start >= num_sblocks:
        # Still initialize unused slots for this tile to -inf / -1.
        b_offs = b_start + tl.arange(0, BLOCK_TILE)
        mask = b_offs < MAX_BLOCKS
        tl.store(BlockScores + row * MAX_BLOCKS + b_offs, float("-inf"), mask=mask)
        tl.store(BlockIds + row * MAX_BLOCKS + b_offs, -1, mask=mask)
        return

    dim = tl.arange(0, TD)
    d_mask = dim < D
    q_vec = tl.load(Q + q_idx * Q0 + h_idx * Q1 + dim * Q2, mask=d_mask, other=0.0).to(
        tl.float32
    )

    b_offs = b_start + tl.arange(0, BLOCK_TILE)
    valid = (b_offs < num_sblocks) & (b_offs < MAX_BLOCKS)
    required = valid & (
        (b_offs < SINK) | (b_offs >= tl.maximum(0, num_sblocks - LOCAL))
    )

    # Map sparse block -> parent physical KV block + page offset inside block.
    # Supports B >= S (e.g., B=128/256, S=128, P=64).
    s_per_b: tl.constexpr = B // S
    parent_logical = b_offs // s_per_b
    sub_block = b_offs % s_per_b
    phys = tl.load(
        BlockTable + q_idx * BT0 + parent_logical * BT1,
        mask=valid,
        other=0,
    ).to(tl.int64)

    best = tl.full((BLOCK_TILE,), float("-inf"), dtype=tl.float32)
    for pp in range(PPS):
        page_in_parent = sub_block * PPS + pp
        page_global = phys * PPB + page_in_parent
        page_tok_start = b_offs * S + pp * P
        p_valid = valid & (~required) & (page_tok_start < seq_len)
        k_tile = tl.load(
            PageReps + page_global[:, None] * D + dim[None, :],
            mask=p_valid[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        sc = tl.sum(k_tile * q_vec[None, :], axis=1)
        sc = tl.where(p_valid, sc, float("-inf"))
        best = tl.maximum(best, sc)

    best = tl.where(required, float("inf"), best)
    best = tl.where(valid, best, float("-inf"))
    out_mask = b_offs < MAX_BLOCKS
    tl.store(BlockScores + row * MAX_BLOCKS + b_offs, best, mask=out_mask)
    tl.store(
        BlockIds + row * MAX_BLOCKS + b_offs,
        tl.where(valid, b_offs, -1).to(tl.int32),
        mask=out_mask,
    )


@triton.jit
def _lod_sparse_fast_topk_and_refine(
    Q,
    Keys,
    BlockTable,
    SeqLens,
    BlockScores,
    OutTopk,
    Q0,
    Q1,
    Q2,
    KB: tl.constexpr,
    KT: tl.constexpr,
    KD: tl.constexpr,
    BT0,
    BT1,
    OUT0,
    OUT1,
    OUT2,
    H: tl.constexpr,
    D: tl.constexpr,
    TD: tl.constexpr,
    B: tl.constexpr,
    S: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    TOPK: tl.constexpr,
    CAND_K: tl.constexpr,
    REFINE: tl.constexpr,
    ROCM_OUT: tl.constexpr,
):
    """Select top-K blocks from BlockScores (with optional inline token refinement).

    Grid: `(nd * H,)`. Single CTA per `(query, head)` row.
    When `REFINE=False`: directly picks top-`TOPK` (16) blocks from `BlockScores`
    and writes straight to `OutTopk` (zero Stage-2 token reads).
    When `REFINE=True`: picks top-`CAND_K` (32) candidate blocks from `BlockScores`,
    scores their exact tokens in `Keys` inline, and writes final top-`TOPK` (16).
    """
    row = tl.program_id(0)
    q_idx = row // H
    h_idx = row % H
    seq_len = tl.maximum(tl.load(SeqLens + q_idx), 0)
    num_sblocks = tl.minimum(tl.cdiv(seq_len, S), MAX_BLOCKS)

    K_PICK: tl.constexpr = CAND_K if REFINE else TOPK
    # Single-pass streaming top-K: pack (IEEE-order-flipped float32 score, ~idx)
    # as uint64 so descending `tl.sort` preserves exact (score, block_id) pairs
    # with smaller block_id winning ties.
    TILE: tl.constexpr = 256
    offs = tl.arange(0, TILE)
    k_offs = tl.arange(0, K_PICK)
    top_keys = tl.full((K_PICK,), 0, dtype=tl.uint64)

    for start in range(0, MAX_BLOCKS, TILE):
        if start < num_sblocks:
            idx = start + offs
            valid = idx < num_sblocks
            sc = tl.load(
                BlockScores + row * MAX_BLOCKS + idx,
                mask=valid,
                other=float("-inf"),
            )
            bits = sc.to(tl.uint32, bitcast=True)
            sign_mask = tl.where((bits & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000).to(
                tl.uint32
            )
            ord_sc = bits ^ sign_mask
            # Invert idx so smaller block_id wins ties on descending sort
            pack = (ord_sc.to(tl.uint64) << 32) | ((~idx).to(tl.uint32).to(tl.uint64))
            pack = tl.where(valid, pack, tl.full((TILE,), 0, dtype=tl.uint64))
            # Sort tile descending and take top K_PICK
            sorted_tile = tl.sort(pack, descending=True)
            # Extract first K_PICK elements and merge with top_keys:
            # Since TILE=256 and K_PICK<=32, we can merge by running a 2*K_PICK sort!
            # Broadcast-gather first K_PICK from sorted_tile:
            # (Triton 3.x supports tl.split / slice via reshape)
            tile_top = tl.reshape(sorted_tile, (TILE // K_PICK, K_PICK))
            # Row 0 of reshaped (TILE // K_PICK, K_PICK) is the top K_PICK elements!
            best_tile = tl.max(
                tl.where(
                    (tl.arange(0, TILE // K_PICK)[:, None] == 0),
                    tile_top,
                    tl.full((TILE // K_PICK, K_PICK), 0, dtype=tl.uint64),
                ),
                axis=0,
            )
            merged = tl.join(top_keys, best_tile)  # [K_PICK, 2]
            merged_flat = tl.reshape(merged, (2 * K_PICK,))
            merged_sorted = tl.sort(merged_flat, descending=True)
            merged_2 = tl.reshape(merged_sorted, (2, K_PICK))
            top_keys = tl.max(
                tl.where(
                    (tl.arange(0, 2)[:, None] == 0),
                    merged_2,
                    tl.full((2, K_PICK), 0, dtype=tl.uint64),
                ),
                axis=0,
            )

    cand_ids = (~(top_keys & 0xFFFFFFFF).to(tl.uint32)).to(tl.int32)
    cand_valid = (top_keys != 0) & (cand_ids >= 0) & (cand_ids < num_sblocks)

    if not REFINE:
        out_ids = tl.where(cand_valid, cand_ids, -1)
        if ROCM_OUT:
            tl.store(OutTopk + h_idx * OUT0 + q_idx * OUT1 + k_offs * OUT2, out_ids)
        else:
            tl.store(OutTopk + q_idx * OUT0 + h_idx * OUT1 + k_offs * OUT2, out_ids)
        return

    # Inline Stage-2 token refinement over the `CAND_K` candidate blocks:
    dim = tl.arange(0, TD)
    d_mask = dim < D
    q_vec = tl.load(Q + q_idx * Q0 + h_idx * Q1 + dim * Q2, mask=d_mask, other=0.0).to(
        tl.float32
    )

    s_per_b: tl.constexpr = B // S
    # Score each of the CAND_K candidates (exact max dot over S tokens)
    # Keep mandatory (+inf) candidates at +inf.
    ref_keys = tl.full((K_PICK,), 0, dtype=tl.uint64)
    t_offs = tl.arange(0, 32)
    for c_i in range(K_PICK):
        c_mask = k_offs == c_i
        cid = tl.sum(tl.where(c_mask, cand_ids, 0), axis=0)
        ckey = tl.sum(
            tl.where(c_mask, top_keys, tl.full((K_PICK,), 0, dtype=tl.uint64)), axis=0
        )
        cvalid = (ckey != 0) & (cid >= 0) & (cid < num_sblocks)
        # Check if mandatory (+inf -> ord_sc == 0xFF800000)
        ord_hi = (ckey >> 32).to(tl.uint32)
        is_req = ord_hi == 0xFF800000
        if cvalid and (not is_req):
            parent_l = cid // s_per_b
            sub_b = cid % s_per_b
            phys = tl.load(BlockTable + q_idx * BT0 + parent_l * BT1).to(tl.int64)
            tok_base = sub_b * S
            b_max = tl.full((), float("-inf"), dtype=tl.float32)
            for t_start in range(0, S, 32):
                tt = t_start + t_offs
                g_tok = cid * S + tt
                t_valid = g_tok < seq_len
                k_blk = tl.load(
                    Keys
                    + phys * KB
                    + (tok_base + tt[:, None]) * KT
                    + dim[None, :] * KD,
                    mask=t_valid[:, None] & d_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                sc_t = tl.sum(k_blk * q_vec[None, :], axis=1)
                sc_t = tl.where(t_valid, sc_t, float("-inf"))
                b_max = tl.maximum(b_max, tl.max(sc_t, axis=0))
            bits = b_max.to(tl.uint32, bitcast=True)
            s_mask = tl.where((bits & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000).to(
                tl.uint32
            )
            new_key = ((bits ^ s_mask).to(tl.uint64) << 32) | (
                (~cid).to(tl.uint32).to(tl.uint64)
            )
            ref_keys = tl.where(c_mask, new_key, ref_keys)
        elif cvalid:
            ref_keys = tl.where(c_mask, ckey, ref_keys)

    ref_sorted = tl.sort(ref_keys, descending=True)
    # Extract top TOPK (16) from sorted K_PICK (32)
    ref_2 = tl.reshape(ref_sorted, (K_PICK // TOPK, TOPK))
    final_keys = tl.max(
        tl.where(
            (tl.arange(0, K_PICK // TOPK)[:, None] == 0),
            ref_2,
            tl.full((K_PICK // TOPK, TOPK), 0, dtype=tl.uint64),
        ),
        axis=0,
    )
    final_ids = (~(final_keys & 0xFFFFFFFF).to(tl.uint32)).to(tl.int32)
    final_valid = (final_keys != 0) & (final_ids >= 0) & (final_ids < num_sblocks)
    out_ids = tl.where(final_valid, final_ids, -1)
    t_idx = tl.arange(0, TOPK)
    if ROCM_OUT:
        tl.store(OutTopk + h_idx * OUT0 + q_idx * OUT1 + t_idx * OUT2, out_ids)
    else:
        tl.store(OutTopk + q_idx * OUT0 + h_idx * OUT1 + t_idx * OUT2, out_ids)


@triton.jit
def _lod_sparse_fast_prefill_mfma(
    Q,
    PageReps,
    BlockTable,
    QueryStartLoc,
    SeqLens,
    OutTopk,
    Q0,
    Q1,
    Q2,
    BT0,
    BT1,
    OUT0,
    OUT1,
    OUT2,
    H: tl.constexpr,
    D: tl.constexpr,
    TD: tl.constexpr,
    B: tl.constexpr,
    S: tl.constexpr,
    P: tl.constexpr,
    PPB: tl.constexpr,
    PPS: tl.constexpr,
    TOPK: tl.constexpr,
    SINK: tl.constexpr,
    LOCAL: tl.constexpr,
    BM: tl.constexpr,
    BN_BLOCKS: tl.constexpr,
    ROCM_OUT: tl.constexpr,
):
    """Per-request 2D MFMA `tl.dot` causal sparse-LoD prefill kernel.

    Grid: `(cdiv(max_query_len, BM), num_reqs, H)`.
    Each CTA owns `BM=32` queries strictly within a single request `req_id`,
    eliminating any cross-request block-table aliasing on mixed prefill batches.
    Streams `BN_BLOCKS=32` sparse blocks (`32 * PPS` cached pages) per tile via
    `tl.dot(q_tile, p_tile.T)` on tensor cores with exact per-page causal masking.
    """
    q_tile_id = tl.program_id(0)
    req_id = tl.program_id(1)
    h_idx = tl.program_id(2)

    req_start = tl.load(QueryStartLoc + req_id)
    req_end = tl.load(QueryStartLoc + req_id + 1)
    req_qlen = req_end - req_start
    local_offs = q_tile_id * BM + tl.arange(0, BM)
    q_valid = local_offs < req_qlen
    if q_tile_id * BM >= req_qlen:
        return

    q_offs = req_start + local_offs
    req_seq = tl.load(SeqLens + req_id)
    # Causal visible length for each query token in this request
    q_visible = tl.where(q_valid, req_seq - req_qlen + local_offs + 1, 0)
    q_num_sblocks = tl.cdiv(q_visible, S)
    max_sblocks = tl.max(q_num_sblocks, axis=0)

    dim = tl.arange(0, TD)
    d_mask = dim < D
    q_mat = tl.load(
        Q + q_offs[:, None] * Q0 + h_idx * Q1 + dim[None, :] * Q2,
        mask=q_valid[:, None] & d_mask[None, :],
        other=0.0,
    ).to(PageReps.dtype.element_ty)

    top_keys = tl.zeros((BM, TOPK), dtype=tl.uint64)
    b_tile_offs = tl.arange(0, BN_BLOCKS)
    s_per_b: tl.constexpr = B // S

    for b_start in range(0, max_sblocks, BN_BLOCKS):
        b_ids = b_start + b_tile_offs
        parent_l = b_ids // s_per_b
        sub_b = b_ids % s_per_b
        phys = tl.load(
            BlockTable + req_id * BT0 + parent_l * BT1,
            mask=b_ids < max_sblocks,
            other=0,
        ).to(tl.int64)

        b_scores = tl.full((BM, BN_BLOCKS), float("-inf"), dtype=tl.float32)
        for pp in range(PPS):
            page_global = phys * PPB + (sub_b * PPS + pp)
            p_mat = tl.load(
                PageReps + page_global[:, None] * D + dim[None, :],
                mask=(b_ids[:, None] < max_sblocks) & d_mask[None, :],
                other=0.0,
            )
            sc = tl.dot(q_mat, tl.trans(p_mat), out_dtype=tl.float32)
            # Exact per-page causal validity mask (prevents future/stale page
            # leakage in partially filled terminal sparse blocks).
            p_valid = (b_ids[None, :] * S + pp * P) < q_visible[:, None]
            sc = tl.where(p_valid, sc, float("-inf"))
            b_scores = tl.maximum(b_scores, sc)

        b_valid = q_valid[:, None] & (b_ids[None, :] < q_num_sblocks[:, None])
        b_req = b_valid & (
            (b_ids[None, :] < SINK)
            | (b_ids[None, :] >= tl.maximum(0, q_num_sblocks[:, None] - LOCAL))
        )
        b_scores = tl.where(b_req, float("inf"), b_scores)
        b_scores = tl.where(b_valid, b_scores, float("-inf"))

        bits = b_scores.to(tl.uint32, bitcast=True)
        sign_mask = tl.where((bits & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000).to(
            tl.uint32
        )
        pack = ((bits ^ sign_mask).to(tl.uint64) << 32) | (
            (~b_ids[None, :]).to(tl.uint32).to(tl.uint64)
        )
        pack = tl.where(b_valid, pack, tl.zeros((BM, BN_BLOCKS), dtype=tl.uint64))

        s_tile = tl.sort(pack, dim=1, descending=True)
        s_tile_2 = tl.reshape(s_tile, (BM, BN_BLOCKS // TOPK, TOPK))
        best_tile = tl.max(
            tl.where(
                tl.arange(0, BN_BLOCKS // TOPK)[None, :, None] == 0,
                s_tile_2,
                tl.zeros((BM, BN_BLOCKS // TOPK, TOPK), dtype=tl.uint64),
            ),
            axis=1,
        )
        merged = tl.reshape(tl.join(top_keys, best_tile), (BM, 2 * TOPK))
        m_sorted = tl.sort(merged, dim=1, descending=True)
        m_2 = tl.reshape(m_sorted, (BM, 2, TOPK))
        top_keys = tl.max(
            tl.where(
                tl.arange(0, 2)[None, :, None] == 0,
                m_2,
                tl.zeros((BM, 2, TOPK), dtype=tl.uint64),
            ),
            axis=1,
        )

    out_ids = (~(top_keys & 0xFFFFFFFF).to(tl.uint32)).to(tl.int32)
    out_valid = q_valid[:, None] & (top_keys != 0) & (out_ids < q_num_sblocks[:, None])
    out_ids = tl.where(out_valid, out_ids, -1)
    k_offs = tl.arange(0, TOPK)
    if ROCM_OUT:
        tl.store(
            OutTopk + h_idx * OUT0 + q_offs[:, None] * OUT1 + k_offs[None, :] * OUT2,
            out_ids,
            mask=q_valid[:, None],
        )
    else:
        tl.store(
            OutTopk + q_offs[:, None] * OUT0 + h_idx * OUT1 + k_offs[None, :] * OUT2,
            out_ids,
            mask=q_valid[:, None],
        )


@triton.jit
def _pack_score_and_id(scores, ids, valid):
    """Pack `(IEEE-ordered float32 score, ~block_id)` into sortable uint64."""
    sc = tl.where(scores == 0.0, 0.0, scores)
    bits = sc.to(tl.uint32, bitcast=True)
    sign_mask = tl.where((bits & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000).to(tl.uint32)
    ord_sc = bits ^ sign_mask
    pack = (ord_sc.to(tl.uint64) << 32) | ((~ids).to(tl.uint32).to(tl.uint64))
    return tl.where(valid, pack, tl.zeros(scores.shape, dtype=tl.uint64))


@triton.jit
def _lod_native_prefill_stage1_cands(
    Q,
    PageReps,
    BlockTable,
    QueryStartLoc,
    SeqLens,
    TileCands,
    Q0,
    Q1,
    Q2,
    BT0,
    BT1,
    H: tl.constexpr,
    D: tl.constexpr,
    TD: tl.constexpr,
    B: tl.constexpr,
    S: tl.constexpr,
    P: tl.constexpr,
    PPB: tl.constexpr,
    PPS: tl.constexpr,
    CAND_K: tl.constexpr,
    SINK: tl.constexpr,
    LOCAL: tl.constexpr,
    BM: tl.constexpr,
):
    """Stage 1 (Prefill): BF16 MFMA over cached PageReps -> `CAND_K` tile candidates."""
    q_tile_id = tl.program_id(0)
    req_id = tl.program_id(1)
    h_idx = tl.program_id(2)

    req_start = tl.load(QueryStartLoc + req_id)
    req_end = tl.load(QueryStartLoc + req_id + 1)
    req_qlen = req_end - req_start
    if q_tile_id * BM >= req_qlen:
        return

    anchor = req_start + q_tile_id * BM
    local_offs = q_tile_id * BM + tl.arange(0, BM)
    q_valid = local_offs < req_qlen
    q_offs = req_start + local_offs
    req_seq = tl.load(SeqLens + req_id)
    q_visible = tl.where(q_valid, req_seq - req_qlen + local_offs + 1, 0)
    q_sblocks = tl.cdiv(q_visible, S)
    max_sblocks = tl.max(q_sblocks, axis=0)

    c_offs = tl.arange(0, CAND_K)
    out_base = (anchor.to(tl.int64) * H + h_idx) * CAND_K
    if max_sblocks <= CAND_K:
        c_ids = tl.where(c_offs < max_sblocks, c_offs, -1).to(tl.int32)
        tl.store(TileCands + out_base + c_offs, c_ids)
        return

    min_sblocks = tl.min(tl.where(q_valid, q_sblocks, max_sblocks), axis=0)
    dim = tl.arange(0, TD)
    d_mask = dim < D
    q_f32 = tl.load(
        Q + q_offs[:, None] * Q0 + h_idx * Q1 + dim[None, :] * Q2,
        mask=q_valid[:, None] & d_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    q_inv_norm = tl.rsqrt(tl.sum(q_f32 * q_f32, axis=1) + 1.0e-12)
    q_norm = (q_f32 * q_inv_norm[:, None]).to(PageReps.dtype.element_ty)

    top_keys = tl.zeros((CAND_K,), dtype=tl.uint64)
    BN: tl.constexpr = 128 if CAND_K > 64 else 64
    CAND_INIT: tl.constexpr = 2 if SINK < 2 else SINK
    CAND_LOCAL: tl.constexpr = 2 if LOCAL < 2 else LOCAL
    b_tile_offs = tl.arange(0, BN)
    s_per_b: tl.constexpr = B // S

    for b_start in range(0, max_sblocks, BN):
        b_ids = b_start + b_tile_offs
        b_valid = b_ids < max_sblocks
        parent_l = b_ids // s_per_b
        sub_b = b_ids % s_per_b
        phys = tl.load(
            BlockTable + req_id * BT0 + parent_l * BT1,
            mask=b_valid,
            other=0,
        ).to(tl.int64)

        tile_sc = tl.full((BN,), float("-inf"), dtype=tl.float32)
        for pp in tl.static_range(0, PPS):
            page_global = phys * PPB + (sub_b * PPS + pp)
            p_mat = tl.load(
                PageReps + page_global[:, None] * D + dim[None, :],
                mask=b_valid[:, None] & d_mask[None, :],
                other=0.0,
            )
            sc = tl.dot(q_norm, tl.trans(p_mat), out_dtype=tl.float32)
            p_causal = (
                q_valid[:, None]
                & b_valid[None, :]
                & ((b_ids[None, :] * S + pp * P) < q_visible[:, None])
            )
            sc = tl.where(p_causal, sc, float("-inf"))
            tile_sc = tl.maximum(tile_sc, tl.max(sc, axis=0))

        is_req = b_valid & (
            (b_ids < CAND_INIT) | (b_ids >= tl.maximum(0, min_sblocks - CAND_LOCAL))
        )
        tile_sc = tl.where(
            is_req, float("inf"), tl.where(b_valid, tile_sc, float("-inf"))
        )
        pack = _pack_score_and_id(tile_sc, b_ids, b_valid & (tile_sc > float("-inf")))

        if CAND_K == BN:
            if b_start == 0:
                top_keys = pack
            else:
                merged = tl.reshape(tl.join(top_keys, pack), (2 * CAND_K,))
                m_sorted = tl.sort(merged, descending=True)
                m_2 = tl.reshape(m_sorted, (2, CAND_K))
                top_keys = tl.max(
                    tl.where(
                        tl.arange(0, 2)[:, None] == 0,
                        m_2,
                        tl.zeros((2, CAND_K), dtype=tl.uint64),
                    ),
                    axis=0,
                )
        else:
            s_tile = tl.sort(pack, descending=True)
            s_2 = tl.reshape(s_tile, (BN // CAND_K, CAND_K))
            best = tl.max(
                tl.where(
                    tl.arange(0, BN // CAND_K)[:, None] == 0,
                    s_2,
                    tl.zeros((BN // CAND_K, CAND_K), dtype=tl.uint64),
                ),
                axis=0,
            )
            merged = tl.reshape(tl.join(top_keys, best), (2 * CAND_K,))
            m_sorted = tl.sort(merged, descending=True)
            m_2 = tl.reshape(m_sorted, (2, CAND_K))
            top_keys = tl.max(
                tl.where(
                    tl.arange(0, 2)[:, None] == 0,
                    m_2,
                    tl.zeros((2, CAND_K), dtype=tl.uint64),
                ),
                axis=0,
            )

    c_ids = (~(top_keys & 0xFFFFFFFF).to(tl.uint32)).to(tl.int32)
    c_valid = (top_keys != 0) & (c_ids >= 0) & (c_ids < max_sblocks)
    tl.store(TileCands + out_base + c_offs, tl.where(c_valid, c_ids, -1))


@triton.jit
def _lod_native_prefill_stage2_score(
    Q,
    Keys,
    BlockTable,
    QueryStartLoc,
    SeqLens,
    TileCands,
    CandScores,
    Q0,
    Q1,
    Q2,
    KB,
    KT,
    KD,
    BT0,
    BT1,
    H: tl.constexpr,
    D: tl.constexpr,
    TD: tl.constexpr,
    B: tl.constexpr,
    S: tl.constexpr,
    TOPK: tl.constexpr,
    CAND_K: tl.constexpr,
    SINK: tl.constexpr,
    LOCAL: tl.constexpr,
    BM: tl.constexpr,
):
    """Stage 2 (Prefill): Parallel-CTA native BF16/FP8 MFMA exact token scoring."""
    q_tile_id = tl.program_id(0)
    cand_idx = tl.program_id(1)
    rh = tl.program_id(2)
    req_id = rh // H
    h_idx = rh % H

    req_start = tl.load(QueryStartLoc + req_id)
    req_end = tl.load(QueryStartLoc + req_id + 1)
    req_qlen = req_end - req_start
    if q_tile_id * BM >= req_qlen:
        return

    anchor = req_start + q_tile_id * BM
    local_offs = q_tile_id * BM + tl.arange(0, BM)
    q_valid = local_offs < req_qlen
    q_offs = req_start + local_offs
    out_ptrs = CandScores + (q_offs.to(tl.int64) * H + h_idx) * CAND_K + cand_idx

    cid = tl.load(TileCands + (anchor.to(tl.int64) * H + h_idx) * CAND_K + cand_idx)
    if cid < 0:
        tl.store(out_ptrs, float("-inf"), mask=q_valid)
        return

    req_seq = tl.load(SeqLens + req_id)
    q_visible = tl.where(q_valid, req_seq - req_qlen + local_offs + 1, 0)
    q_sblocks = tl.cdiv(q_visible, S)
    max_vis = tl.max(q_visible, axis=0)
    if cid * S >= max_vis:
        tl.store(out_ptrs, float("-inf"), mask=q_valid)
        return

    max_sblocks = tl.max(q_sblocks, axis=0)
    if max_sblocks <= TOPK:
        sc_short = tl.where(q_valid & (cid < q_sblocks), 0.0, float("-inf"))
        tl.store(out_ptrs, sc_short, mask=q_valid)
        return

    s_per_b: tl.constexpr = B // S
    parent_l = cid // s_per_b
    sub_b = cid % s_per_b
    phys = tl.load(BlockTable + req_id * BT0 + parent_l * BT1).to(tl.int64)
    tok_offs = sub_b * S + tl.arange(0, S)
    dim = tl.arange(0, TD)
    d_mask = dim < D

    q_t = tl.load(
        Q + q_offs[None, :] * Q0 + h_idx * Q1 + dim[:, None] * Q2,
        mask=q_valid[None, :] & d_mask[:, None],
        other=0.0,
    ).to(Keys.dtype.element_ty)
    k_blk = tl.load(
        Keys + phys * KB + tok_offs[:, None] * KT + dim[None, :] * KD,
        mask=d_mask[None, :],
        other=0.0,
    )
    kq = tl.dot(k_blk, q_t, out_dtype=tl.float32)

    tok_pos = cid * S + tl.arange(0, S)[:, None]
    cmask = (tok_pos < q_visible[None, :]) & q_valid[None, :]
    b_max = tl.max(tl.where(cmask, kq, float("-inf")), axis=0)

    q_b_valid = q_valid & (cid < q_sblocks)
    q_req = q_b_valid & ((cid < SINK) | (cid >= tl.maximum(0, q_sblocks - LOCAL)))
    b_max = tl.where(q_req, float("inf"), tl.where(q_b_valid, b_max, float("-inf")))
    tl.store(out_ptrs, b_max, mask=q_valid)


@triton.jit
def _lod_native_prefill_stage3_select(
    QueryStartLoc,
    SeqLens,
    TileCands,
    CandScores,
    OutTopk,
    OUT0,
    OUT1,
    OUT2,
    H: tl.constexpr,
    S: tl.constexpr,
    TOPK: tl.constexpr,
    CAND_K: tl.constexpr,
    BM: tl.constexpr,
    ROCM_OUT: tl.constexpr,
):
    """Stage 3 (Prefill): Select exact per-query top-`TOPK` refined blocks."""
    q_tile_id = tl.program_id(0)
    rh = tl.program_id(1)
    req_id = rh // H
    h_idx = rh % H

    req_start = tl.load(QueryStartLoc + req_id)
    req_end = tl.load(QueryStartLoc + req_id + 1)
    req_qlen = req_end - req_start
    if q_tile_id * BM >= req_qlen:
        return

    anchor = req_start + q_tile_id * BM
    local_offs = q_tile_id * BM + tl.arange(0, BM)
    q_valid = local_offs < req_qlen
    q_offs = req_start + local_offs
    req_seq = tl.load(SeqLens + req_id)
    q_visible = tl.where(q_valid, req_seq - req_qlen + local_offs + 1, 0)
    q_sblocks = tl.cdiv(q_visible, S)

    c_offs = tl.arange(0, CAND_K)
    c_ids = tl.load(TileCands + (anchor.to(tl.int64) * H + h_idx) * CAND_K + c_offs)
    sc = tl.load(
        CandScores
        + (q_offs[:, None].to(tl.int64) * H + h_idx) * CAND_K
        + c_offs[None, :],
        mask=q_valid[:, None],
        other=float("-inf"),
    )
    valid = (
        q_valid[:, None]
        & (c_ids[None, :] >= 0)
        & (c_ids[None, :] < q_sblocks[:, None])
        & (sc > float("-inf"))
    )
    ids_2d = tl.broadcast_to(c_ids[None, :], (BM, CAND_K))
    pack = _pack_score_and_id(sc, ids_2d, valid)
    s_pack = tl.sort(pack, dim=1, descending=True)
    s_2 = tl.reshape(s_pack, (BM, CAND_K // TOPK, TOPK))
    top_keys = tl.max(
        tl.where(
            tl.arange(0, CAND_K // TOPK)[None, :, None] == 0,
            s_2,
            tl.zeros((BM, CAND_K // TOPK, TOPK), dtype=tl.uint64),
        ),
        axis=1,
    )
    out_ids = (~(top_keys & 0xFFFFFFFF).to(tl.uint32)).to(tl.int32)
    out_valid = q_valid[:, None] & (top_keys != 0) & (out_ids < q_sblocks[:, None])
    out_ids = tl.where(out_valid, out_ids, -1)
    k_offs = tl.arange(0, TOPK)
    if ROCM_OUT:
        tl.store(
            OutTopk
            + h_idx * OUT0
            + q_offs[:, None].to(tl.int64) * OUT1
            + k_offs[None, :] * OUT2,
            out_ids,
            mask=q_valid[:, None],
        )
    else:
        tl.store(
            OutTopk
            + q_offs[:, None].to(tl.int64) * OUT0
            + h_idx * OUT1
            + k_offs[None, :] * OUT2,
            out_ids,
            mask=q_valid[:, None],
        )


@triton.jit
def _lod_native_decode_stage1_splitk(
    Q,
    PageReps,
    BlockTable,
    SeqLens,
    DecSplitKeys,
    DecCands,
    Q0,
    Q1,
    Q2,
    BT0,
    BT1,
    H: tl.constexpr,
    D: tl.constexpr,
    TD: tl.constexpr,
    B: tl.constexpr,
    S: tl.constexpr,
    P: tl.constexpr,
    PPB: tl.constexpr,
    PPS: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    CAND_K: tl.constexpr,
    SINK: tl.constexpr,
    LOCAL: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    DQL: tl.constexpr,
    Q_PAD: tl.constexpr,
    DIRECT_CAND_OUT: tl.constexpr = False,
):
    """Stage 1 (Decode): Request-batched BF16 MFMA Split-K over cached PageReps."""
    split_id = tl.program_id(0)
    rh = tl.program_id(1)
    req_idx = rh // H
    h_idx = rh % H

    req_seq = tl.maximum(tl.load(SeqLens + req_idx), 0)
    max_sblocks = tl.minimum(tl.cdiv(req_seq, S), MAX_BLOCKS)
    SPLIT_K: tl.constexpr = 64

    if max_sblocks <= CAND_K:
        CHUNK: tl.constexpr = CAND_K // NUM_SPLITS
        out_offs = split_id * CHUNK + tl.arange(0, CHUNK)
        c_ids = tl.where(out_offs < max_sblocks, out_offs, -1).to(tl.int32)
        tl.store(DecCands + rh.to(tl.int64) * CAND_K + out_offs, c_ids)
        return

    blocks_per_split = tl.cdiv(max_sblocks, NUM_SPLITS)
    split_start = split_id * blocks_per_split
    split_end = tl.minimum(split_start + blocks_per_split, max_sblocks)
    s_offs = tl.arange(0, SPLIT_K)
    split_out = (
        DecSplitKeys + (rh.to(tl.int64) * NUM_SPLITS + split_id) * SPLIT_K + s_offs
    )
    if split_start >= split_end:
        if DIRECT_CAND_OUT:
            tl.store(
                DecCands + rh.to(tl.int64) * CAND_K + split_id * SPLIT_K + s_offs,
                tl.full((SPLIT_K,), -1, dtype=tl.int32),
            )
        else:
            tl.store(split_out, tl.zeros((SPLIT_K,), dtype=tl.uint64))
        return

    min_seq = tl.maximum(req_seq - (DQL - 1), 0)
    min_sblocks = tl.minimum(tl.cdiv(min_seq, S), MAX_BLOCKS)
    CAND_INIT: tl.constexpr = 2 if SINK < 2 else SINK
    CAND_LOCAL: tl.constexpr = 2 if LOCAL < 2 else LOCAL

    q_local = tl.arange(0, Q_PAD)
    q_valid = q_local < DQL
    q_idx = req_idx * DQL + q_local
    q_seq = tl.where(q_valid, tl.maximum(req_seq - (DQL - 1) + q_local, 0), 0)
    dim = tl.arange(0, TD)
    d_mask = dim < D

    q_f32 = tl.load(
        Q + q_idx[:, None] * Q0 + h_idx * Q1 + dim[None, :] * Q2,
        mask=q_valid[:, None] & d_mask[None, :],
        other=0.0,
    ).to(tl.float32)
    q_inv_norm = tl.rsqrt(tl.sum(q_f32 * q_f32, axis=1) + 1.0e-12)
    q_norm = (q_f32 * q_inv_norm[:, None]).to(PageReps.dtype.element_ty)

    top_keys = tl.zeros((SPLIT_K,), dtype=tl.uint64)
    BN: tl.constexpr = 64
    b_tile_offs = tl.arange(0, BN)
    s_per_b: tl.constexpr = B // S

    for b_start in range(split_start, split_end, BN):
        b_ids = b_start + b_tile_offs
        b_valid = b_ids < split_end
        parent_l = b_ids // s_per_b
        sub_b = b_ids % s_per_b
        phys = tl.load(
            BlockTable + req_idx * BT0 + parent_l * BT1,
            mask=b_valid,
            other=0,
        ).to(tl.int64)

        tile_sc = tl.full((BN,), float("-inf"), dtype=tl.float32)
        for pp in tl.static_range(0, PPS):
            page_global = phys * PPB + (sub_b * PPS + pp)
            p_mat = tl.load(
                PageReps + page_global[:, None] * D + dim[None, :],
                mask=b_valid[:, None] & d_mask[None, :],
                other=0.0,
            )
            sc = tl.dot(q_norm, tl.trans(p_mat), out_dtype=tl.float32)
            p_causal = (
                q_valid[:, None]
                & b_valid[None, :]
                & ((b_ids[None, :] * S + pp * P) < q_seq[:, None])
            )
            sc = tl.where(p_causal, sc, float("-inf"))
            tile_sc = tl.maximum(tile_sc, tl.max(sc, axis=0))

        is_req = b_valid & (
            (b_ids < CAND_INIT) | (b_ids >= tl.maximum(0, min_sblocks - CAND_LOCAL))
        )
        tile_sc = tl.where(
            is_req, float("inf"), tl.where(b_valid, tile_sc, float("-inf"))
        )
        pack = _pack_score_and_id(tile_sc, b_ids, b_valid & (tile_sc > float("-inf")))

        if b_start == split_start:
            top_keys = pack
        else:
            merged = tl.reshape(tl.join(top_keys, pack), (2 * SPLIT_K,))
            m_sorted = tl.sort(merged, descending=True)
            m_2 = tl.reshape(m_sorted, (2, SPLIT_K))
            top_keys = tl.max(
                tl.where(
                    tl.arange(0, 2)[:, None] == 0,
                    m_2,
                    tl.zeros((2, SPLIT_K), dtype=tl.uint64),
                ),
                axis=0,
            )

    if DIRECT_CAND_OUT:
        c_ids = (~(top_keys & 0xFFFFFFFF).to(tl.uint32)).to(tl.int32)
        c_valid = (top_keys != 0) & (c_ids >= 0) & (c_ids < max_sblocks)
        tl.store(
            DecCands + rh.to(tl.int64) * CAND_K + split_id * SPLIT_K + s_offs,
            tl.where(c_valid, c_ids, -1),
        )
    else:
        tl.store(split_out, top_keys)


@triton.jit
def _lod_native_decode_stage1_reduce(
    DecSplitKeys,
    SeqLens,
    DecCands,
    H: tl.constexpr,
    S: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    CAND_K: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    """Merge `NUM_SPLITS * 64` split candidates into `CAND_K` block IDs."""
    rh = tl.program_id(0)
    req_idx = rh // H
    req_seq = tl.maximum(tl.load(SeqLens + req_idx), 0)
    max_sblocks = tl.minimum(tl.cdiv(req_seq, S), MAX_BLOCKS)
    if max_sblocks <= CAND_K:
        return

    SPLIT_K: tl.constexpr = 64
    TOTAL: tl.constexpr = NUM_SPLITS * SPLIT_K
    offs = tl.arange(0, TOTAL)
    keys = tl.load(DecSplitKeys + rh.to(tl.int64) * TOTAL + offs)
    if CAND_K == TOTAL:
        c_ids = (~(keys & 0xFFFFFFFF).to(tl.uint32)).to(tl.int32)
        c_valid = (keys != 0) & (c_ids >= 0) & (c_ids < max_sblocks)
        tl.store(
            DecCands + rh.to(tl.int64) * CAND_K + offs,
            tl.where(c_valid, c_ids, -1),
        )
    else:
        N_CHUNKS: tl.constexpr = TOTAL // CAND_K
        s_keys = tl.sort(keys, descending=True)
        s_2 = tl.reshape(s_keys, (N_CHUNKS, CAND_K))
        top_keys = tl.max(
            tl.where(
                tl.arange(0, N_CHUNKS)[:, None] == 0,
                s_2,
                tl.zeros((N_CHUNKS, CAND_K), dtype=tl.uint64),
            ),
            axis=0,
        )
        c_ids = (~(top_keys & 0xFFFFFFFF).to(tl.uint32)).to(tl.int32)
        c_valid = (top_keys != 0) & (c_ids >= 0) & (c_ids < max_sblocks)
        c_offs = tl.arange(0, CAND_K)
        tl.store(
            DecCands + rh.to(tl.int64) * CAND_K + c_offs,
            tl.where(c_valid, c_ids, -1),
        )


@triton.jit
def _lod_native_decode_stage2_score(
    Q,
    Keys,
    BlockTable,
    SeqLens,
    DecCands,
    DecCandScores,
    Q0,
    Q1,
    Q2,
    KB,
    KT,
    KD,
    BT0,
    BT1,
    H: tl.constexpr,
    D: tl.constexpr,
    TD: tl.constexpr,
    B: tl.constexpr,
    S: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    TOPK: tl.constexpr,
    CAND_K: tl.constexpr,
    SINK: tl.constexpr,
    LOCAL: tl.constexpr,
    DQL: tl.constexpr,
    Q_PAD: tl.constexpr,
):
    """Stage 2 (Decode): Parallel-CTA native BF16/FP8 MFMA exact token scoring."""
    cand_idx = tl.program_id(0)
    rh = tl.program_id(1)
    req_idx = rh // H
    h_idx = rh % H

    q_local = tl.arange(0, Q_PAD)
    q_valid = q_local < DQL
    q_idx = req_idx * DQL + q_local
    out_ptrs = DecCandScores + (q_idx.to(tl.int64) * H + h_idx) * CAND_K + cand_idx

    cid = tl.load(DecCands + rh.to(tl.int64) * CAND_K + cand_idx)
    if cid < 0:
        tl.store(out_ptrs, float("-inf"), mask=q_valid)
        return

    req_seq = tl.maximum(tl.load(SeqLens + req_idx), 0)
    q_seq = tl.where(q_valid, tl.maximum(req_seq - (DQL - 1) + q_local, 0), 0)
    q_sblocks = tl.minimum(tl.cdiv(q_seq, S), MAX_BLOCKS)
    if cid * S >= req_seq:
        tl.store(out_ptrs, float("-inf"), mask=q_valid)
        return

    max_sblocks = tl.minimum(tl.cdiv(req_seq, S), MAX_BLOCKS)
    if max_sblocks <= TOPK:
        sc_short = tl.where(q_valid & (cid < q_sblocks), 0.0, float("-inf"))
        tl.store(out_ptrs, sc_short, mask=q_valid)
        return

    s_per_b: tl.constexpr = B // S
    parent_l = cid // s_per_b
    sub_b = cid % s_per_b
    phys = tl.load(BlockTable + req_idx * BT0 + parent_l * BT1).to(tl.int64)
    tok_offs = sub_b * S + tl.arange(0, S)
    dim = tl.arange(0, TD)
    d_mask = dim < D

    q_t = tl.load(
        Q + q_idx[None, :] * Q0 + h_idx * Q1 + dim[:, None] * Q2,
        mask=q_valid[None, :] & d_mask[:, None],
        other=0.0,
    ).to(Keys.dtype.element_ty)
    k_blk = tl.load(
        Keys + phys * KB + tok_offs[:, None] * KT + dim[None, :] * KD,
        mask=d_mask[None, :],
        other=0.0,
    )
    kq = tl.dot(k_blk, q_t, out_dtype=tl.float32)

    tok_pos = cid * S + tl.arange(0, S)[:, None]
    cmask = (tok_pos < q_seq[None, :]) & q_valid[None, :]
    b_max = tl.max(tl.where(cmask, kq, float("-inf")), axis=0)

    q_b_valid = q_valid & (cid < q_sblocks)
    q_req = q_b_valid & ((cid < SINK) | (cid >= tl.maximum(0, q_sblocks - LOCAL)))
    b_max = tl.where(q_req, float("inf"), tl.where(q_b_valid, b_max, float("-inf")))
    tl.store(out_ptrs, b_max, mask=q_valid)


@triton.jit
def _lod_native_decode_stage3_select(
    SeqLens,
    DecCands,
    DecCandScores,
    OutTopk,
    OUT0,
    OUT1,
    OUT2,
    H: tl.constexpr,
    S: tl.constexpr,
    MAX_BLOCKS: tl.constexpr,
    TOPK: tl.constexpr,
    CAND_K: tl.constexpr,
    DQL: tl.constexpr,
    ROCM_OUT: tl.constexpr,
):
    """Stage 3 (Decode): Select exact per-`(q_idx, h_idx)` top-`TOPK` refined blocks."""
    row = tl.program_id(0)
    q_idx = row // H
    h_idx = row % H
    req_idx = q_idx // DQL
    rh = req_idx * H + h_idx

    req_seq = tl.maximum(tl.load(SeqLens + req_idx), 0)
    seq_len = tl.maximum(req_seq - (DQL - 1) + (q_idx % DQL), 0)
    num_sblocks = tl.minimum(tl.cdiv(seq_len, S), MAX_BLOCKS)

    c_offs = tl.arange(0, CAND_K)
    c_ids = tl.load(DecCands + rh.to(tl.int64) * CAND_K + c_offs)
    sc = tl.load(DecCandScores + row.to(tl.int64) * CAND_K + c_offs)
    valid = (c_ids >= 0) & (c_ids < num_sblocks) & (sc > float("-inf"))
    pack = _pack_score_and_id(sc, c_ids, valid)
    s_pack = tl.sort(pack, descending=True)
    s_2 = tl.reshape(s_pack, (CAND_K // TOPK, TOPK))
    top_keys = tl.max(
        tl.where(
            tl.arange(0, CAND_K // TOPK)[:, None] == 0,
            s_2,
            tl.zeros((CAND_K // TOPK, TOPK), dtype=tl.uint64),
        ),
        axis=0,
    )
    out_ids = (~(top_keys & 0xFFFFFFFF).to(tl.uint32)).to(tl.int32)
    out_valid = (top_keys != 0) & (out_ids >= 0) & (out_ids < num_sblocks)
    out_ids = tl.where(out_valid, out_ids, -1)
    k_offs = tl.arange(0, TOPK)
    if ROCM_OUT:
        tl.store(
            OutTopk + h_idx * OUT0 + q_idx.to(tl.int64) * OUT1 + k_offs * OUT2,
            out_ids,
        )
    else:
        tl.store(
            OutTopk + q_idx.to(tl.int64) * OUT0 + h_idx * OUT1 + k_offs * OUT2,
            out_ids,
        )


_SHARED_SPARSE_FAST_SCRATCH: dict[tuple[str, str, int, object], torch.Tensor] = {}


def _get_shared_sparse_fast_2d(
    device: torch.device,
    kind: str,
    rows: int,
    cols: int,
    dtype: torch.dtype,
    *,
    zero: bool = False,
) -> torch.Tensor:
    """Share intra-call workspaces across sequential layers on the same device."""
    key = (str(device), kind, int(cols), dtype)
    cur = _SHARED_SPARSE_FAST_SCRATCH.get(key)
    if cur is None or int(cur.shape[0]) < int(rows):
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"Cannot reallocate SparseAttLoDFast scratch {kind!r} "
                "during CUDA graph capture"
            )
        alloc_fn = torch.zeros if zero else torch.empty
        cur = alloc_fn((int(rows), int(cols)), device=device, dtype=dtype)
        _SHARED_SPARSE_FAST_SCRATCH[key] = cur
    return cur[:rows]


def clear_shared_sparse_fast_scratch() -> None:
    """Release shared intra-call decode/prefill workspaces on KV pool unbind."""
    _SHARED_SPARSE_FAST_SCRATCH.clear()


class SparseAttLoDFast:
    """Fixed-workspace, CUDA-graph-safe fast cached-page sparse LoD indexer."""

    def __init__(
        self,
        *,
        num_blocks: int,
        block_size: int,
        sparse_block_size: int,
        page_size: int,
        heads: int,
        head_dim: int,
        max_tokens: int,
        max_decode_seqs: int,
        max_decode_query_len: int = 1,
        max_prefill_tokens: int = 16384,
        top_k: int = 16,
        candidate_k: int = 32,
        sink_blocks: int = 1,
        local_blocks: int = 1,
        refinement: str = "none",
        key_scaling: str = "rms",
        rms_scale_max: float | None = None,
        routing_mode: str = "topk",
        prefill_routing_mode: str | None = None,
        decode_routing_mode: str | None = None,
        threshold_rule: str = "region",
        region_threshold: float = 4.0,
        normalize_routing_query: bool = False,
        region_blocks: int = 8,
        summary_dtype: torch.dtype = torch.bfloat16,
        device: torch.device,
    ) -> None:
        if (
            block_size % sparse_block_size
            or sparse_block_size % page_size
            or sparse_block_size % 32
        ):
            raise ValueError(
                "SparseAttLoDFast requires block_size % sparse_block_size == 0, "
                "sparse_block_size % page_size == 0, and sparse_block_size % 32 == 0"
            )
        if (
            top_k & (top_k - 1)
            or top_k > 32
            or candidate_k & (candidate_k - 1)
            or candidate_k < top_k
            or candidate_k > 512
        ):
            raise ValueError(
                "SparseAttLoDFast requires power-of-2 top_k <= 32 and "
                "top_k <= candidate_k <= 512"
            )
        self.max_decode_seqs = max(1, max_decode_seqs)
        self.max_decode_query_len = max(1, int(max_decode_query_len))
        self.max_prefill_tokens = max(32, int(max_prefill_tokens))
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.sparse_block_size = sparse_block_size
        self.page_size = page_size
        self.pages_per_block = block_size // page_size
        self.pages_per_sblock = sparse_block_size // page_size
        self.heads = heads
        self.head_dim = head_dim
        self.td = triton.next_power_of_2(head_dim)
        self.max_tokens = max_tokens
        self.max_sblocks = (max_tokens + sparse_block_size - 1) // sparse_block_size
        self.top_k = top_k
        self.candidate_k = candidate_k
        self.sink_blocks = sink_blocks
        self.local_blocks = local_blocks
        self.refinement = refinement
        self.use_rms = key_scaling == "rms"
        self.clamp = 0.0 if rms_scale_max is None else float(rms_scale_max)
        self.routing_mode = routing_mode
        self.prefill_routing_mode = (
            routing_mode if prefill_routing_mode is None else prefill_routing_mode
        )
        self.decode_routing_mode = (
            routing_mode if decode_routing_mode is None else decode_routing_mode
        )
        for name, val in (
            ("routing_mode", self.routing_mode),
            ("prefill_routing_mode", self.prefill_routing_mode),
            ("decode_routing_mode", self.decode_routing_mode),
        ):
            if val not in ("topk", "threshold"):
                raise ValueError(f"Unsupported SparseAttLoDFast {name}={val!r}")
        self.threshold_rule = threshold_rule
        self.region_threshold = float(region_threshold)
        self.normalize_routing_query = bool(normalize_routing_query)
        self.region_blocks = region_blocks
        self.region_tokens = region_blocks * sparse_block_size
        self.max_regions = (max_tokens + self.region_tokens - 1) // self.region_tokens
        self.bit_words = max(1, (self.max_regions + 31) // 32)
        self.prefill_use_threshold = self.prefill_routing_mode == "threshold"
        self.decode_use_threshold = self.decode_routing_mode == "threshold"
        self.use_threshold = self.prefill_use_threshold or self.decode_use_threshold
        self.use_parallel_mfma_refine = (
            self.refinement == "token"
            and not self.use_threshold
            and self.td >= 16
            and (self.sparse_block_size & (self.sparse_block_size - 1)) == 0
            and (self.candidate_k > 32 or self.max_decode_query_len > 1)
        )

        # Persistent physical-block page representative cache
        self.page_reps = torch.zeros(
            (num_blocks, self.pages_per_block, head_dim),
            device=device,
            dtype=summary_dtype,
        )
        # Shared intra-call decode/prefill scratch across sequential layers
        max_q_rows = self.max_decode_seqs * self.max_decode_query_len * heads
        max_req_h = self.max_decode_seqs * heads
        self.num_splits = 16
        self.split_keys = _get_shared_sparse_fast_2d(
            device,
            "split_keys",
            max_q_rows,
            self.num_splits * top_k,
            torch.uint64,
        )
        self.region_reps = (
            torch.zeros(
                (self.max_decode_seqs, self.max_regions, head_dim),
                device=device,
                dtype=summary_dtype,
            )
            if self.decode_use_threshold
            else None
        )
        self.open_region_bits = (
            _get_shared_sparse_fast_2d(
                device,
                "open_region_bits",
                max_q_rows,
                self.bit_words,
                torch.uint32,
                zero=True,
            )
            if self.decode_use_threshold
            else None
        )
        if self.use_parallel_mfma_refine:
            max_dec_cand_k = max(
                64, min(512, triton.next_power_of_2(max(candidate_k, top_k)))
            )
            max_pf_cand_k = max(
                64, min(128, triton.next_power_of_2(max(candidate_k, top_k)))
            )
            # Pre-allocate shared workspaces before any CUDA graph capture
            _get_shared_sparse_fast_2d(
                device, "native_dec_split", max_req_h, 8 * 64, torch.uint64
            )
            for ck in {64, 128, 256, max_dec_cand_k}:
                _get_shared_sparse_fast_2d(
                    device, "native_dec_cands", max_req_h, ck, torch.int32
                )
                _get_shared_sparse_fast_2d(
                    device, "native_dec_scores", max_q_rows, ck, torch.float32
                )
            pf_rows = self.max_prefill_tokens * heads
            _get_shared_sparse_fast_2d(
                device, "native_pf_cands", pf_rows, max_pf_cand_k, torch.int32
            )
            _get_shared_sparse_fast_2d(
                device, "native_pf_scores", pf_rows, max_pf_cand_k, torch.float32
            )
            self.decode_scores = None
            self.decode_ids = None
        elif self.refinement != "none":
            self.decode_scores = _get_shared_sparse_fast_2d(
                device,
                "decode_scores",
                max_q_rows,
                self.max_sblocks,
                torch.float32,
            )
            self.decode_ids = _get_shared_sparse_fast_2d(
                device,
                "decode_ids",
                max_q_rows,
                self.max_sblocks,
                torch.int32,
            )
        else:
            self.decode_scores = None
            self.decode_ids = None

    def update_pages(self, keys: torch.Tensor, slot_mapping: torch.Tensor) -> None:
        num_tokens = slot_mapping.numel()
        if num_tokens <= 0:
            return
        _lod_sparse_fast_update_pages[(num_tokens,)](
            keys,
            slot_mapping,
            self.page_reps,
            num_tokens,
            keys.stride(0),
            keys.stride(1),
            keys.stride(2),
            self.block_size,
            self.page_size,
            self.pages_per_block,
            self.head_dim,
            self.td,
            self.use_rms,
            self.clamp,
        )

    def update_regions(
        self,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        *,
        all_regions: bool = False,
    ) -> None:
        if not self.decode_use_threshold or self.region_reps is None:
            return
        nr = seq_lens.numel()
        if nr <= 0:
            return
        if all_regions:
            _lod_sparse_fast_update_regions[(self.max_regions, nr)](
                self.page_reps,
                block_table,
                seq_lens,
                self.region_reps,
                block_table.stride(0),
                block_table.stride(1),
                self.block_size,
                self.sparse_block_size,
                self.page_size,
                self.pages_per_block,
                self.pages_per_sblock,
                self.region_blocks,
                self.max_regions,
                self.head_dim,
                self.td,
            )
        else:
            _lod_sparse_fast_update_tail_region[(nr,)](
                self.page_reps,
                block_table,
                seq_lens,
                self.region_reps,
                block_table.stride(0),
                block_table.stride(1),
                self.block_size,
                self.sparse_block_size,
                self.page_size,
                self.pages_per_block,
                self.pages_per_sblock,
                self.region_blocks,
                self.max_regions,
                self.head_dim,
                self.td,
            )

    def decode(
        self,
        q: torch.Tensor,
        keys: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        out_topk: torch.Tensor,
        *,
        decode_query_len: int = 1,
        rocm_out: bool = True,
    ) -> None:
        nd = q.shape[0]
        if nd <= 0:
            return
        if keys is not None and keys.ndim == 4 and keys.shape[2] == 1:
            keys = keys.squeeze(2)
        dql = max(1, int(decode_query_len))
        num_reqs = seq_lens.shape[0]
        if (
            nd > num_reqs * dql
            or num_reqs > self.max_decode_seqs
            or dql > self.max_decode_query_len
        ):
            raise ValueError(
                f"SparseAttLoDFast.decode shape mismatch: nd={nd}, "
                f"num_reqs={num_reqs}, dql={dql}, "
                f"max_decode_seqs={self.max_decode_seqs}, "
                f"max_decode_query_len={self.max_decode_query_len}"
            )
        rows = nd * self.heads
        if self.use_parallel_mfma_refine and nd == num_reqs * dql:
            q_pad = max(16, triton.next_power_of_2(dql))
            eff_splits = 8
            base_k = max(
                64, min(512, triton.next_power_of_2(max(self.candidate_k, self.top_k)))
            )
            if num_reqs <= 4:
                cap_k = 512
            elif num_reqs <= 16:
                cap_k = 256
            else:
                cap_k = 128
            eff_cand_k = min(cap_k, base_k)
            rh_total = num_reqs * self.heads
            dec_split_keys = _get_shared_sparse_fast_2d(
                q.device, "native_dec_split", rh_total, eff_splits * 64, torch.uint64
            )
            dec_cands = _get_shared_sparse_fast_2d(
                q.device, "native_dec_cands", rh_total, eff_cand_k, torch.int32
            )
            dec_cand_scores = _get_shared_sparse_fast_2d(
                q.device, "native_dec_scores", rows, eff_cand_k, torch.float32
            )
            direct_cand_out = eff_cand_k == eff_splits * 64
            _lod_native_decode_stage1_splitk[(eff_splits, rh_total)](
                q,
                self.page_reps,
                block_table,
                seq_lens,
                dec_split_keys,
                dec_cands,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                block_table.stride(0),
                block_table.stride(1),
                self.heads,
                self.head_dim,
                self.td,
                self.block_size,
                self.sparse_block_size,
                self.page_size,
                self.pages_per_block,
                self.pages_per_sblock,
                self.max_sblocks,
                eff_cand_k,
                self.sink_blocks,
                self.local_blocks,
                eff_splits,
                dql,
                q_pad,
                direct_cand_out,
                num_stages=1,
            )
            if not direct_cand_out:
                _lod_native_decode_stage1_reduce[(rh_total,)](
                    dec_split_keys,
                    seq_lens,
                    dec_cands,
                    self.heads,
                    self.sparse_block_size,
                    self.max_sblocks,
                    eff_cand_k,
                    eff_splits,
                    num_warps=4,
                )
            _lod_native_decode_stage2_score[(eff_cand_k, rh_total)](
                q,
                keys,
                block_table,
                seq_lens,
                dec_cands,
                dec_cand_scores,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                keys.stride(0),
                keys.stride(1),
                keys.stride(2),
                block_table.stride(0),
                block_table.stride(1),
                self.heads,
                self.head_dim,
                self.td,
                self.block_size,
                self.sparse_block_size,
                self.max_sblocks,
                self.top_k,
                eff_cand_k,
                self.sink_blocks,
                self.local_blocks,
                dql,
                q_pad,
                num_warps=4,
            )
            _lod_native_decode_stage3_select[(rows,)](
                seq_lens,
                dec_cands,
                dec_cand_scores,
                out_topk,
                out_topk.stride(0),
                out_topk.stride(1),
                out_topk.stride(2),
                self.heads,
                self.sparse_block_size,
                self.max_sblocks,
                self.top_k,
                eff_cand_k,
                dql,
                rocm_out,
                num_warps=4,
            )
            return
        if self.refinement == "none":
            if self.decode_use_threshold:
                assert self.region_reps is not None
                assert self.open_region_bits is not None
                self.update_regions(
                    block_table[:num_reqs], seq_lens[:num_reqs], all_regions=True
                )
                _lod_sparse_fast_threshold_regions_decode[(rows,)](
                    q,
                    self.region_reps,
                    seq_lens,
                    self.open_region_bits,
                    q.stride(0),
                    q.stride(1),
                    q.stride(2),
                    self.heads,
                    self.head_dim,
                    self.td,
                    self.region_tokens,
                    self.max_regions,
                    self.bit_words,
                    1.0 / (self.head_dim**0.5),
                    0 if self.threshold_rule == "region" else 1,
                    self.region_threshold,
                    self.normalize_routing_query,
                    64,
                )
            _lod_sparse_fast_decode_splitk_stage1[(self.num_splits, rows)](
                q,
                self.page_reps,
                block_table,
                seq_lens,
                self.split_keys,
                self.open_region_bits if self.decode_use_threshold else self.split_keys,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                block_table.stride(0),
                block_table.stride(1),
                self.heads,
                self.head_dim,
                self.td,
                self.block_size,
                self.sparse_block_size,
                self.page_size,
                self.pages_per_block,
                self.pages_per_sblock,
                self.max_sblocks,
                self.top_k,
                self.sink_blocks,
                self.local_blocks,
                self.num_splits,
                64,
                self.decode_use_threshold,
                self.region_blocks,
                self.bit_words,
            )
            _lod_sparse_fast_decode_splitk_stage2[(rows,)](
                self.split_keys,
                seq_lens,
                out_topk,
                out_topk.stride(0),
                out_topk.stride(1),
                out_topk.stride(2),
                self.heads,
                self.sparse_block_size,
                self.max_sblocks,
                self.top_k,
                self.num_splits,
                rocm_out,
            )
            return
        block_tile = 64
        grid_x = triton.cdiv(self.max_sblocks, block_tile)
        _lod_sparse_fast_score_blocks_decode[(grid_x, rows)](
            q,
            self.page_reps,
            block_table,
            seq_lens,
            self.decode_scores,
            self.decode_ids,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            block_table.stride(0),
            block_table.stride(1),
            self.heads,
            self.head_dim,
            self.td,
            self.block_size,
            self.sparse_block_size,
            self.page_size,
            self.pages_per_block,
            self.pages_per_sblock,
            self.max_sblocks,
            self.sink_blocks,
            self.local_blocks,
            block_tile,
        )
        _lod_sparse_fast_topk_and_refine[(rows,)](
            q,
            keys,
            block_table,
            seq_lens,
            self.decode_scores,
            out_topk,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            keys.stride(0),
            keys.stride(1),
            keys.stride(2),
            block_table.stride(0),
            block_table.stride(1),
            out_topk.stride(0),
            out_topk.stride(1),
            out_topk.stride(2),
            self.heads,
            self.head_dim,
            self.td,
            self.block_size,
            self.sparse_block_size,
            self.max_sblocks,
            self.top_k,
            self.candidate_k,
            self.refinement == "token",
            rocm_out,
        )

    def prefill(
        self,
        q: torch.Tensor,
        block_table: torch.Tensor,
        query_start_loc: torch.Tensor,
        seq_lens: torch.Tensor,
        out_topk: torch.Tensor,
        *,
        keys: torch.Tensor | None = None,
        max_query_len: int | None = None,
        rocm_out: bool = True,
    ) -> None:
        np = q.shape[0]
        if np <= 0:
            return
        if keys is not None and keys.ndim == 4 and keys.shape[2] == 1:
            keys = keys.squeeze(2)
        num_reqs = seq_lens.numel()
        if self.decode_use_threshold:
            self.update_regions(block_table, seq_lens, all_regions=True)
        max_q = np if max_query_len is None else max_query_len
        bm = 32
        if self.use_parallel_mfma_refine and keys is not None:
            eff_cand_k = max(
                64, min(128, triton.next_power_of_2(max(self.candidate_k, self.top_k)))
            )
            pf_rows = np * self.heads
            tile_cands = _get_shared_sparse_fast_2d(
                q.device, "native_pf_cands", pf_rows, eff_cand_k, torch.int32
            )
            cand_scores = _get_shared_sparse_fast_2d(
                q.device, "native_pf_scores", pf_rows, eff_cand_k, torch.float32
            )
            nq_tiles = triton.cdiv(max_q, bm)
            _lod_native_prefill_stage1_cands[(nq_tiles, num_reqs, self.heads)](
                q,
                self.page_reps,
                block_table,
                query_start_loc,
                seq_lens,
                tile_cands,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                block_table.stride(0),
                block_table.stride(1),
                self.heads,
                self.head_dim,
                self.td,
                self.block_size,
                self.sparse_block_size,
                self.page_size,
                self.pages_per_block,
                self.pages_per_sblock,
                eff_cand_k,
                self.sink_blocks,
                self.local_blocks,
                bm,
                num_stages=1,
            )
            _lod_native_prefill_stage2_score[
                (nq_tiles, eff_cand_k, num_reqs * self.heads)
            ](
                q,
                keys,
                block_table,
                query_start_loc,
                seq_lens,
                tile_cands,
                cand_scores,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                keys.stride(0),
                keys.stride(1),
                keys.stride(2),
                block_table.stride(0),
                block_table.stride(1),
                self.heads,
                self.head_dim,
                self.td,
                self.block_size,
                self.sparse_block_size,
                self.top_k,
                eff_cand_k,
                self.sink_blocks,
                self.local_blocks,
                bm,
                num_warps=4,
            )
            _lod_native_prefill_stage3_select[(nq_tiles, num_reqs * self.heads)](
                query_start_loc,
                seq_lens,
                tile_cands,
                cand_scores,
                out_topk,
                out_topk.stride(0),
                out_topk.stride(1),
                out_topk.stride(2),
                self.heads,
                self.sparse_block_size,
                self.top_k,
                eff_cand_k,
                bm,
                rocm_out,
                num_warps=4,
            )
            return
        bn_blocks = 32
        _lod_sparse_fast_prefill_mfma[(triton.cdiv(max_q, bm), num_reqs, self.heads)](
            q,
            self.page_reps,
            block_table,
            query_start_loc,
            seq_lens,
            out_topk,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            block_table.stride(0),
            block_table.stride(1),
            out_topk.stride(0),
            out_topk.stride(1),
            out_topk.stride(2),
            self.heads,
            self.head_dim,
            self.td,
            self.block_size,
            self.sparse_block_size,
            self.page_size,
            self.pages_per_block,
            self.pages_per_sblock,
            self.top_k,
            self.sink_blocks,
            self.local_blocks,
            bm,
            bn_blocks,
            rocm_out,
        )
