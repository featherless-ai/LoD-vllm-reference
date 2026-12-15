# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Preserve the reference's separate compile-time and device-side branches.
# ruff: noqa: SIM102, SIM108
"""LoD-private super-tile kernels for hierarchical full attention.

The public wrapper in full_fast.py restricts this implementation to causal
global LoD with native or tensor-scaled FP8 KV. Generic short-context exact
branches support replaying short captures at long context lengths while native
non-LoD dispatch remains untouched.

Original attention authors: Burkhard Ringlein, Jan van Lunteren,
Chih-Chieh Yang and Thomas Parnell (IBM Research).
"""

from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.triton_attention_helpers import (
    apply_alibi_to_score,
    apply_softcap,
    cdiv_fn,
    compute_kv_seq_mask,
    compute_tile_loop_bounds,
    find_seq_idx,
    init_softmax_M,
    load_qq_bias_tile,
    resolve_seq_and_query_len,
    softmax_step,
    store_segm_reduce_scalars,
)


@triton.jit
def _cast_kv_tile(data, Q, tensor_scale, KV_QUANT_MODE: tl.constexpr):
    """Cast a loaded KV tile to Q's dtype, dequantizing if needed.

    Modes handled inside the core kernel:

    - ``KV_QUANT_MODE == 0`` (NONE) and ``2`` (INT8 per-token-head) and
      ``3`` (FP8 per-token-head): plain cast.  Per-token-head modes apply
      their scales separately on S/P inside the loop.
    - ``KV_QUANT_MODE == 1`` (FP8 per-tensor): dequantize using the
      tensor-wide scale, unless Q is also FP8 and the caller folds the scales
      into the attention score and output accumulator.
    """
    if KV_QUANT_MODE == 1:
        if Q.dtype.is_fp8():
            return data.to(Q.dtype)
        return (data.to(tl.float32) * tl.load(tensor_scale)).to(Q.dtype)
    return data.to(Q.dtype)


@triton.jit
def _lod_quantize_int4_leaf_k(
    K_tile, HEAD_SIZE_PADDED: tl.constexpr, TILE_SIZE: tl.constexpr
):
    """Group-32 symmetric INT4 quantization for distant leaf K [D, 16]."""
    NUM_G: tl.constexpr = HEAD_SIZE_PADDED // 32
    k_f = K_tile.to(tl.float32)
    k_3d = tl.reshape(k_f, [NUM_G, 32, TILE_SIZE])
    amax = tl.max(tl.abs(k_3d), axis=1)
    scale = tl.maximum(amax * (1.0 / 7.0), 1e-8)
    scaled = k_3d / scale[:, None, :]
    q_int = tl.math.floor(scaled + 0.5)
    q_int = tl.minimum(tl.maximum(q_int, -7.0), 7.0)
    deq = q_int * scale[:, None, :]
    return tl.reshape(deq, [HEAD_SIZE_PADDED, TILE_SIZE]).to(K_tile.dtype)


@triton.jit
def _lod_quantize_int4_leaf_v(
    V_tile, HEAD_SIZE_PADDED: tl.constexpr, TILE_SIZE: tl.constexpr
):
    """Group-32 symmetric INT4 quantization for distant leaf V [16, D]."""
    NUM_G: tl.constexpr = HEAD_SIZE_PADDED // 32
    v_f = V_tile.to(tl.float32)
    v_3d = tl.reshape(v_f, [TILE_SIZE, NUM_G, 32])
    amax = tl.max(tl.abs(v_3d), axis=2)
    scale = tl.maximum(amax * (1.0 / 7.0), 1e-8)
    scaled = v_3d / scale[:, :, None]
    q_int = tl.math.floor(scaled + 0.5)
    q_int = tl.minimum(tl.maximum(q_int, -7.0), 7.0)
    deq = q_int * scale[:, :, None]
    return tl.reshape(deq, [TILE_SIZE, HEAD_SIZE_PADDED]).to(V_tile.dtype)


@triton.jit
def _lod_exact_leaf_block_step(
    phys_blk,
    Q,
    M,
    L,
    acc,
    key_cache_ptr,
    value_cache_ptr,
    kv_head_idx,
    offs_d,
    offs_t,
    dim_mask,
    q_valid_mask,
    score_scale,
    softcap,
    stride_k_cache_0: tl.int64,
    stride_k_cache_1: tl.int64,
    stride_k_cache_2: tl.int64,
    stride_k_cache_3: tl.constexpr,
    stride_v_cache_0: tl.int64,
    stride_v_cache_1: tl.int64,
    stride_v_cache_2: tl.int64,
    stride_v_cache_3: tl.constexpr,
    k_scale,
    v_scale,
    KV_QUANT_MODE: tl.constexpr,
    HEAD_SIZE_PADDED: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    USE_SOFTCAP: tl.constexpr,
    LOD_INT4_LEAVES: tl.constexpr,
):
    """Attend to one opened 16-token leaf block in the distant LoD region."""
    kv_off = (
        phys_blk * stride_v_cache_0
        + kv_head_idx * stride_v_cache_2
        + offs_d[None, :] * stride_v_cache_3
        + offs_t[:, None] * stride_v_cache_1
    )
    # K and V may be separate views with distinct strides.
    k_off = (
        phys_blk * stride_k_cache_0
        + kv_head_idx * stride_k_cache_2
        + offs_d[None, :] * stride_k_cache_3
        + offs_t[:, None] * stride_k_cache_1
    )
    K_leaf_load = tl.load(key_cache_ptr + k_off, mask=dim_mask[None, :], other=0.0)
    V_leaf_load = tl.load(value_cache_ptr + kv_off, mask=dim_mask[None, :], other=0.0)
    K_leaf_row = _cast_kv_tile(K_leaf_load, Q, k_scale, KV_QUANT_MODE)
    V_leaf = _cast_kv_tile(V_leaf_load, Q, v_scale, KV_QUANT_MODE)
    if LOD_INT4_LEAVES:
        K_leaf_row = _lod_quantize_int4_leaf_v(K_leaf_row, HEAD_SIZE_PADDED, TILE_SIZE)
        V_leaf = _lod_quantize_int4_leaf_v(V_leaf, HEAD_SIZE_PADDED, TILE_SIZE)
    S_leaf = score_scale * tl.dot(Q, tl.trans(K_leaf_row))
    if USE_SOFTCAP:
        S_leaf = apply_softcap(S_leaf, softcap)
    S_leaf = tl.where(q_valid_mask, S_leaf, float("-inf"))
    M, L, P_leaf, alpha_leaf = softmax_step(S_leaf, M, L)
    acc = acc * alpha_leaf[:, None] + tl.dot(P_leaf.to(V_leaf.dtype), V_leaf)
    return M, L, acc


@triton.jit
def _lod_open_ranked_leaf(
    rank,
    chosen,
    offs_rank,
    Q,
    M,
    L,
    acc,
    key_cache_ptr,
    value_cache_ptr,
    kv_head_idx,
    offs_d,
    offs_t,
    dim_mask,
    q_valid_mask,
    score_scale,
    softcap,
    stride_k_cache_0: tl.int64,
    stride_k_cache_1: tl.int64,
    stride_k_cache_2: tl.int64,
    stride_k_cache_3: tl.constexpr,
    stride_v_cache_0: tl.int64,
    stride_v_cache_1: tl.int64,
    stride_v_cache_2: tl.int64,
    stride_v_cache_3: tl.constexpr,
    k_scale,
    v_scale,
    KV_QUANT_MODE: tl.constexpr,
    HEAD_SIZE_PADDED: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    USE_SOFTCAP: tl.constexpr,
    LOD_INT4_LEAVES: tl.constexpr,
):
    phys_leaf = tl.sum(tl.where(offs_rank == rank, chosen, 0), axis=0)
    if phys_leaf >= 0:
        M, L, acc = _lod_exact_leaf_block_step(
            phys_leaf,
            Q,
            M,
            L,
            acc,
            key_cache_ptr,
            value_cache_ptr,
            kv_head_idx,
            offs_d,
            offs_t,
            dim_mask,
            q_valid_mask,
            score_scale,
            softcap,
            stride_k_cache_0,
            stride_k_cache_1,
            stride_k_cache_2,
            stride_k_cache_3,
            stride_v_cache_0,
            stride_v_cache_1,
            stride_v_cache_2,
            stride_v_cache_3,
            k_scale,
            v_scale,
            KV_QUANT_MODE,
            HEAD_SIZE_PADDED,
            TILE_SIZE,
            USE_SOFTCAP,
            LOD_INT4_LEAVES,
        )
    return M, L, acc


@triton.jit
def _lod_open_ranked_leaves(
    chosen,
    offs_rank,
    Q,
    M,
    L,
    acc,
    key_cache_ptr,
    value_cache_ptr,
    kv_head_idx,
    offs_d,
    offs_t,
    dim_mask,
    q_valid_mask,
    score_scale,
    softcap,
    stride_k_cache_0: tl.int64,
    stride_k_cache_1: tl.int64,
    stride_k_cache_2: tl.int64,
    stride_k_cache_3: tl.constexpr,
    stride_v_cache_0: tl.int64,
    stride_v_cache_1: tl.int64,
    stride_v_cache_2: tl.int64,
    stride_v_cache_3: tl.constexpr,
    k_scale,
    v_scale,
    KV_QUANT_MODE: tl.constexpr,
    HEAD_SIZE_PADDED: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    USE_SOFTCAP: tl.constexpr,
    LOD_INT4_LEAVES: tl.constexpr,
    NUM_LEAVES: tl.constexpr,
):
    """Attend to the opened leaves stored in rank order in ``chosen`` (-1: none).

    Unrolling inlines one full exact-attention step per leaf, so large leaf
    budgets use a runtime loop to keep compile time bounded.
    """
    if NUM_LEAVES <= 8:
        for rank in tl.static_range(NUM_LEAVES):
            M, L, acc = _lod_open_ranked_leaf(
                rank,
                chosen,
                offs_rank,
                Q,
                M,
                L,
                acc,
                key_cache_ptr,
                value_cache_ptr,
                kv_head_idx,
                offs_d,
                offs_t,
                dim_mask,
                q_valid_mask,
                score_scale,
                softcap,
                stride_k_cache_0,
                stride_k_cache_1,
                stride_k_cache_2,
                stride_k_cache_3,
                stride_v_cache_0,
                stride_v_cache_1,
                stride_v_cache_2,
                stride_v_cache_3,
                k_scale,
                v_scale,
                KV_QUANT_MODE,
                HEAD_SIZE_PADDED,
                TILE_SIZE,
                USE_SOFTCAP,
                LOD_INT4_LEAVES,
            )
    else:
        for rank in range(NUM_LEAVES):
            M, L, acc = _lod_open_ranked_leaf(
                rank,
                chosen,
                offs_rank,
                Q,
                M,
                L,
                acc,
                key_cache_ptr,
                value_cache_ptr,
                kv_head_idx,
                offs_d,
                offs_t,
                dim_mask,
                q_valid_mask,
                score_scale,
                softcap,
                stride_k_cache_0,
                stride_k_cache_1,
                stride_k_cache_2,
                stride_k_cache_3,
                stride_v_cache_0,
                stride_v_cache_1,
                stride_v_cache_2,
                stride_v_cache_3,
                k_scale,
                v_scale,
                KV_QUANT_MODE,
                HEAD_SIZE_PADDED,
                TILE_SIZE,
                USE_SOFTCAP,
                LOD_INT4_LEAVES,
            )
    return M, L, acc


@triton.jit
def _load_q_td(
    query_ptr,
    q_block_local_len,
    query_stride_0: tl.int64,
    query_stride_1: tl.int64,
    cur_batch_in_all_start_index,
    q_block_local_idx,
    kv_head_idx,
    num_queries_per_kv: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    HEAD_SIZE_PADDED: tl.constexpr,
):
    """Load Q via a 2D tensor descriptor.

    Caller guarantees (via the wrapper's ``use_td_qo`` gate):
      * ``HEAD_SIZE == HEAD_SIZE_PADDED`` (head_size is a power of 2),
      * ``num_queries_per_kv`` is a power of 2,
      * the ``num_queries_per_kv`` heads of the current KV group are
        contiguous in memory (``query_stride_1 == HEAD_SIZE``, which is
        the default vLLM query layout).

    Under those preconditions the inner two axes are flattened into one
    row of size ``num_queries_per_kv * HEAD_SIZE`` with stride 1, which
    avoids the non-power-of-2 ``block_shape`` error from the Triton
    tensor-descriptor validator.  Returns (BLOCK_M, HEAD_SIZE_PADDED).
    """
    q_base = (
        query_ptr
        + (cur_batch_in_all_start_index + q_block_local_idx * BLOCK_Q) * query_stride_0
        + (kv_head_idx * num_queries_per_kv) * query_stride_1
    )
    q_desc = tl.make_tensor_descriptor(
        base=q_base,
        shape=(q_block_local_len, num_queries_per_kv * HEAD_SIZE),
        strides=(query_stride_0, 1),
        block_shape=(BLOCK_Q, num_queries_per_kv * HEAD_SIZE_PADDED),
    )
    return q_desc.load([0, 0]).reshape(BLOCK_M, HEAD_SIZE_PADDED)


@triton.jit
def _load_kv_tile_td(
    cache_ptr,
    physical_block_idx_scalar,
    kv_head_idx,
    offset_in_block,
    stride_cache_0: tl.int64,
    stride_cache_1: tl.int64,
    stride_cache_2: tl.int64,
    stride_cache_3: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    HEAD_SIZE_PADDED: tl.constexpr,
):
    """Load a KV cache tile via tensor descriptor.

    Returns shape (TILE_SIZE, HEAD_SIZE_PADDED). Caller transposes for K.
    Tensor descriptors zero-pad reads beyond the shape boundary, so
    ``HEAD_SIZE_PADDED > HEAD_SIZE`` is handled correctly.
    """
    base = (
        cache_ptr
        + physical_block_idx_scalar * stride_cache_0
        + kv_head_idx * stride_cache_2
    )
    desc = tl.make_tensor_descriptor(
        base=base,
        shape=(BLOCK_SIZE, HEAD_SIZE),
        strides=(stride_cache_1, stride_cache_3),
        block_shape=(TILE_SIZE, HEAD_SIZE_PADDED),
    )
    return desc.load([offset_in_block, 0])


@triton.jit
def _store_output_td(
    base_ptr,
    acc,
    q_block_local_len,
    stride_token: tl.int64,
    stride_head: tl.int64,
    num_queries_per_kv: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    HEAD_SIZE_PADDED: tl.constexpr,
):
    """Store an output tile via a tensor descriptor.

    The 2D and 3D epilogues differ only in ``base_ptr`` and the
    ``(stride_token, stride_head)`` pair: 2D writes directly to the
    flat output buffer, 3D writes to a single per-segment slice of
    ``segm_output_ptr``.  Descriptor shape / block_shape / reshape
    are the same in both modes, so share one helper.
    """
    acc = acc.to(base_ptr.dtype.element_ty)
    output_desc = tl.make_tensor_descriptor(
        base=base_ptr,
        shape=(q_block_local_len, num_queries_per_kv, HEAD_SIZE),
        strides=(stride_token, stride_head, 1),
        block_shape=(BLOCK_Q, num_queries_per_kv, HEAD_SIZE_PADDED),
    )
    output_desc.store(
        [0, 0, 0],
        acc.reshape(BLOCK_Q, num_queries_per_kv, HEAD_SIZE_PADDED),
    )


@triton.jit
def _lod_3d_partition(
    active_tiles,
    NUM_SEGMENTS_PER_SEQ: tl.constexpr,
    LOD_LEVELS: tl.constexpr,
    LOD_WINDOW_CHUNKS: tl.constexpr,
    LOD_SINK_TILES: tl.constexpr,
    LOD_LOCAL_TILES: tl.constexpr,
    LOD_EXACT_STEP: tl.constexpr,
    LOD_SINK_SEGS: tl.constexpr,
    LOD_EXACT_SEGS: tl.constexpr,
    LOD_ALLOW_2TIER_MID: tl.constexpr,
):
    """Split a long LoD sequence into exact sink/local and distant segments.

    kernel_unified_attention and reduce_segments must agree on this split, so
    both call this helper. Returns (exact_segs, exact_step, sink_segs,
    tiles_per_distant_segment, active_segments).
    """
    use_2tier_mid = (
        LOD_ALLOW_2TIER_MID & (NUM_SEGMENTS_PER_SEQ >= 64) & (active_tiles <= 976)
    )
    exact_segs = tl.where(use_2tier_mid, 20, LOD_EXACT_SEGS)
    exact_step = tl.where(use_2tier_mid, 4, LOD_EXACT_STEP)
    sink_segs = tl.where(use_2tier_mid, 4, LOD_SINK_SEGS)
    distant_tiles = active_tiles - (LOD_SINK_TILES + LOD_LOCAL_TILES)
    unit = tl.where(use_2tier_mid, 16, LOD_WINDOW_CHUNKS * 4 if LOD_LEVELS == 3 else 16)
    max_distant_segs = tl.where(
        use_2tier_mid,
        56 if NUM_SEGMENTS_PER_SEQ > 76 else (NUM_SEGMENTS_PER_SEQ - 20),
        66
        if NUM_SEGMENTS_PER_SEQ > LOD_EXACT_SEGS + 66
        else (NUM_SEGMENTS_PER_SEQ - LOD_EXACT_SEGS),
    )
    units_per_seg = tl.maximum(
        cdiv_fn(cdiv_fn(distant_tiles, unit), max_distant_segs), 1
    )
    tiles_per_seg = units_per_seg * unit
    active_segs = exact_segs + cdiv_fn(distant_tiles, tiles_per_seg)
    return exact_segs, exact_step, sink_segs, tiles_per_seg, active_segs


@triton.jit
def _lod_score_coarse_group(
    Q,
    blocks_16,
    slot_valid_16,
    lod_k_ptr,
    lod_coh_ptr,
    kv_head_idx,
    offs_d,
    dim_mask,
    q_valid_mask,
    score_scale,
    stride_lod_page_b: tl.int64,
    stride_lod_page_h: tl.int64,
    stride_lod_coh_b: tl.int64,
    ROUTING_RMS: tl.constexpr,
):
    off = (
        blocks_16[:, None] * stride_lod_page_b
        + kv_head_idx * stride_lod_page_h
        + offs_d[None, :]
    )
    K_row = tl.load(
        lod_k_ptr + off,
        mask=slot_valid_16[:, None] & dim_mask[None, :],
        other=0.0,
    ).to(Q.dtype)
    coh = tl.load(
        lod_coh_ptr + blocks_16 * stride_lod_coh_b + kv_head_idx,
        mask=slot_valid_16,
        other=1.0,
    )
    raw_S = score_scale * tl.dot(Q, tl.trans(K_row))
    route_val = (raw_S * coh[None, :]) if ROUTING_RMS else raw_S
    S_route = tl.where(
        q_valid_mask & slot_valid_16[None, :] & (route_val == route_val),
        route_val,
        float("-inf"),
    )
    return tl.max(S_route, axis=0), raw_S, coh, off


@triton.jit
def _lod_fold_coarse_group(
    raw_S,
    coh,
    off,
    unselected_16,
    lod_v_ptr,
    Q_dtype: tl.constexpr,
    M,
    L,
    acc,
    dim_mask,
    q_valid_mask,
    softcap,
    log_mass: tl.constexpr,
    USE_SOFTCAP: tl.constexpr,
    RESIDUAL_MODE: tl.constexpr,
    SKIP_IF_ALL_OPENED: tl.constexpr = False,
):
    if RESIDUAL_MODE != 0:
        if (not SKIP_IF_ALL_OPENED) or (
            tl.sum(unselected_16.to(tl.int32), axis=0) != 0
        ):
            S_res_in = (raw_S * coh[None, :]) if (RESIDUAL_MODE == 2) else raw_S
            S_base = apply_softcap(S_res_in, softcap) if USE_SOFTCAP else S_res_in
            S_mass = tl.where(
                q_valid_mask & unselected_16[None, :],
                S_base + log_mass,
                float("-inf"),
            )
            M, L, P_grp, alpha_grp = softmax_step(S_mass, M, L)
            acc = acc * alpha_grp[:, None]
            V_grp = tl.load(
                lod_v_ptr + off,
                mask=unselected_16[:, None] & dim_mask[None, :],
                other=0.0,
            ).to(Q_dtype)
            acc += tl.dot(P_grp.to(V_grp.dtype), V_grp)
    return M, L, acc


@triton.jit
def _lod_masked_softmax_step(S, M, L):
    """Online softmax update leaving (M, L) unchanged when S is all -inf."""
    row_max = tl.max(S, axis=1)
    has_active = row_max > float("-inf")
    m_cand = tl.maximum(M, row_max)
    safe_m = tl.where(m_cand > float("-inf"), m_cand, 0.0)
    P = tl.where(has_active[:, None], tl.exp(S - safe_m[:, None]), 0.0)
    l_j = tl.sum(P, axis=1)
    alpha = tl.where(has_active, tl.exp(M - safe_m), 1.0)
    M_new = tl.where(has_active, m_cand, M)
    L_new = L * alpha + l_j
    return M_new, L_new, P, alpha


@triton.jit
def _lod_route_lse_step(S, M, L):
    """Online log-sum-exp update leaving (M, L) unchanged when S is all -inf."""
    row_max = tl.max(S, axis=1)
    has_active = row_max > float("-inf")
    m_cand = tl.maximum(M, row_max)
    safe_m = tl.where(m_cand > float("-inf"), m_cand, 0.0)
    p = tl.where(has_active[:, None], tl.exp(S - safe_m[:, None]), 0.0)
    l_j = tl.sum(p, axis=1)
    alpha = tl.where(has_active, tl.exp(M - safe_m), 1.0)
    M_new = tl.where(has_active, m_cand, M)
    L_new = L * alpha + l_j
    return M_new, L_new


@triton.jit
def _lod_masked_leaf_block_step(
    phys_blk,
    Q,
    M,
    L,
    acc,
    key_cache_ptr,
    value_cache_ptr,
    kv_head_idx,
    offs_d,
    offs_t,
    dim_mask,
    row_valid_mask,
    score_scale,
    softcap,
    stride_k_cache_0: tl.int64,
    stride_k_cache_1: tl.int64,
    stride_k_cache_2: tl.int64,
    stride_k_cache_3: tl.constexpr,
    stride_v_cache_0: tl.int64,
    stride_v_cache_1: tl.int64,
    stride_v_cache_2: tl.int64,
    stride_v_cache_3: tl.constexpr,
    k_scale,
    v_scale,
    KV_QUANT_MODE: tl.constexpr,
    HEAD_SIZE_PADDED: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    USE_SOFTCAP: tl.constexpr,
    LOD_INT4_LEAVES: tl.constexpr,
):
    """Attend to one opened 16-token leaf block with per-row frontier masking."""
    kv_off = (
        phys_blk * stride_v_cache_0
        + kv_head_idx * stride_v_cache_2
        + offs_d[None, :] * stride_v_cache_3
        + offs_t[:, None] * stride_v_cache_1
    )
    k_off = (
        phys_blk * stride_k_cache_0
        + kv_head_idx * stride_k_cache_2
        + offs_d[None, :] * stride_k_cache_3
        + offs_t[:, None] * stride_k_cache_1
    )
    K_leaf_load = tl.load(key_cache_ptr + k_off, mask=dim_mask[None, :], other=0.0)
    V_leaf_load = tl.load(value_cache_ptr + kv_off, mask=dim_mask[None, :], other=0.0)
    K_leaf_row = _cast_kv_tile(K_leaf_load, Q, k_scale, KV_QUANT_MODE)
    V_leaf = _cast_kv_tile(V_leaf_load, Q, v_scale, KV_QUANT_MODE)
    if LOD_INT4_LEAVES:
        K_leaf_row = _lod_quantize_int4_leaf_v(K_leaf_row, HEAD_SIZE_PADDED, TILE_SIZE)
        V_leaf = _lod_quantize_int4_leaf_v(V_leaf, HEAD_SIZE_PADDED, TILE_SIZE)
    S_leaf = score_scale * tl.dot(Q, tl.trans(K_leaf_row))
    if USE_SOFTCAP:
        S_leaf = apply_softcap(S_leaf, softcap)
    S_leaf = tl.where(row_valid_mask, S_leaf, float("-inf"))
    M, L, P_leaf, alpha_leaf = _lod_masked_softmax_step(S_leaf, M, L)
    acc = acc * alpha_leaf[:, None] + tl.dot(P_leaf.to(V_leaf.dtype), V_leaf)
    return M, L, acc


@triton.jit
def _lod_fold_coarse_group_masked(
    raw_S,
    coh,
    off,
    row_unselected_mask,
    lod_v_ptr,
    Q_dtype: tl.constexpr,
    M,
    L,
    acc,
    dim_mask,
    softcap,
    log_mass: tl.constexpr,
    USE_SOFTCAP: tl.constexpr,
    RESIDUAL_MODE: tl.constexpr,
):
    """Per-row masked coarse residual fold preserving independent row frontiers."""
    if RESIDUAL_MODE != 0:
        any_col = tl.max(row_unselected_mask.to(tl.int32), axis=0) != 0
        if tl.sum(any_col.to(tl.int32), axis=0) != 0:
            S_res_in = (raw_S * coh[None, :]) if (RESIDUAL_MODE == 2) else raw_S
            S_base = apply_softcap(S_res_in, softcap) if USE_SOFTCAP else S_res_in
            S_mass = tl.where(row_unselected_mask, S_base + log_mass, float("-inf"))
            M, L, P_grp, alpha_grp = _lod_masked_softmax_step(S_mass, M, L)
            acc = acc * alpha_grp[:, None]
            V_grp = tl.load(
                lod_v_ptr + off,
                mask=any_col[:, None] & dim_mask[None, :],
                other=0.0,
            ).to(Q_dtype)
            acc += tl.dot(P_grp.to(V_grp.dtype), V_grp)
    return M, L, acc


@triton.jit
def _lod_tier1_threshold_step(
    row_open_u32,
    rem_union_init: tl.uint32,
    j,
    Q,
    inv_q_rms,
    page_thr_quarter,
    M,
    L,
    acc,
    block_tables_ptr,
    block_table_offset,
    lod_page_k_ptr,
    lod_page_v_ptr,
    lod_page_coh_ptr,
    key_cache_ptr,
    value_cache_ptr,
    kv_head_idx,
    offs_d,
    offs_t,
    dim_mask,
    q_valid_mask,
    score_scale,
    softcap,
    stride_lod_page_b: tl.int64,
    stride_lod_page_h: tl.int64,
    stride_lod_coh_b: tl.int64,
    stride_k_cache_0: tl.int64,
    stride_k_cache_1: tl.int64,
    stride_k_cache_2: tl.int64,
    stride_k_cache_3: tl.constexpr,
    stride_v_cache_0: tl.int64,
    stride_v_cache_1: tl.int64,
    stride_v_cache_2: tl.int64,
    stride_v_cache_3: tl.constexpr,
    k_scale,
    v_scale,
    KV_QUANT_MODE: tl.constexpr,
    HEAD_SIZE_PADDED: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    USE_SOFTCAP: tl.constexpr,
    LOD_INT4_LEAVES: tl.constexpr,
    LOD_NORM_ROUTE_Q: tl.constexpr,
    LOD_RESIDUAL_MODE: tl.constexpr,
):
    """Spill-free two-phase Tier-1 within-subchunk threshold scorer + leaf opener.

    Phase 1 scores opened 64-token subchunks in [16, D] batches (4 subchunks),
    normalizes page proxy weights locally within each 4-page subchunk per query row
    (Appendix A.6: p_{p|r}(m) > c_page / 4, always opening at least the top page per
    opened subchunk), folds unselected 16-token page summaries into rows that opened
    that subchunk, and packs per-row / union leaf frontiers into four uint32 words.
    Phase 2 executes after Tier-1 pointers are dead, sharing HBM KV leaf loads across
    the query group while masking each row to its own independent leaf frontier.
    """
    rem_u32 = rem_union_init
    zero32 = tl.full([], 0, dtype=tl.uint32)
    one32 = tl.full([], 1, dtype=tl.uint32)
    row_l0 = tl.zeros([Q.shape[0]], dtype=tl.uint32)
    row_l1 = tl.zeros([Q.shape[0]], dtype=tl.uint32)
    row_l2 = tl.zeros([Q.shape[0]], dtype=tl.uint32)
    row_l3 = tl.zeros([Q.shape[0]], dtype=tl.uint32)
    uni_l0 = zero32
    uni_l1 = zero32
    uni_l2 = zero32
    uni_l3 = zero32

    while rem_u32 != zero32:
        lsb0 = rem_u32 & (zero32 - rem_u32)
        rem_u32 = rem_u32 ^ lsb0
        in_hi0 = (lsb0 & 0xFFFF) == zero32
        w0 = tl.where(in_hi0, (lsb0 >> 16).to(tl.int32), (lsb0 & 0xFFFF).to(tl.int32))
        sub0 = tl.where(in_hi0, 16, 0) + (
            tl.where((w0 & 0xAAAA) != 0, 1, 0)
            | tl.where((w0 & 0xCCCC) != 0, 2, 0)
            | tl.where((w0 & 0xF0F0) != 0, 4, 0)
            | tl.where((w0 & 0xFF00) != 0, 8, 0)
        )

        v1 = rem_u32 != zero32
        lsb1 = rem_u32 & (zero32 - rem_u32)
        rem_u32 = tl.where(v1, rem_u32 ^ lsb1, rem_u32)
        in_hi1 = (lsb1 & 0xFFFF) == zero32
        w1 = tl.where(in_hi1, (lsb1 >> 16).to(tl.int32), (lsb1 & 0xFFFF).to(tl.int32))
        sub1 = tl.where(
            v1,
            tl.where(in_hi1, 16, 0)
            + (
                tl.where((w1 & 0xAAAA) != 0, 1, 0)
                | tl.where((w1 & 0xCCCC) != 0, 2, 0)
                | tl.where((w1 & 0xF0F0) != 0, 4, 0)
                | tl.where((w1 & 0xFF00) != 0, 8, 0)
            ),
            sub0,
        )

        v2 = rem_u32 != zero32
        lsb2 = rem_u32 & (zero32 - rem_u32)
        rem_u32 = tl.where(v2, rem_u32 ^ lsb2, rem_u32)
        in_hi2 = (lsb2 & 0xFFFF) == zero32
        w2 = tl.where(in_hi2, (lsb2 >> 16).to(tl.int32), (lsb2 & 0xFFFF).to(tl.int32))
        sub2 = tl.where(
            v2,
            tl.where(in_hi2, 16, 0)
            + (
                tl.where((w2 & 0xAAAA) != 0, 1, 0)
                | tl.where((w2 & 0xCCCC) != 0, 2, 0)
                | tl.where((w2 & 0xF0F0) != 0, 4, 0)
                | tl.where((w2 & 0xFF00) != 0, 8, 0)
            ),
            sub0,
        )

        v3 = rem_u32 != zero32
        lsb3 = rem_u32 & (zero32 - rem_u32)
        rem_u32 = tl.where(v3, rem_u32 ^ lsb3, rem_u32)
        in_hi3 = (lsb3 & 0xFFFF) == zero32
        w3 = tl.where(in_hi3, (lsb3 >> 16).to(tl.int32), (lsb3 & 0xFFFF).to(tl.int32))
        sub3 = tl.where(
            v3,
            tl.where(in_hi3, 16, 0)
            + (
                tl.where((w3 & 0xAAAA) != 0, 1, 0)
                | tl.where((w3 & 0xCCCC) != 0, 2, 0)
                | tl.where((w3 & 0xF0F0) != 0, 4, 0)
                | tl.where((w3 & 0xFF00) != 0, 8, 0)
            ),
            sub0,
        )

        offs_p16 = tl.arange(0, 16)
        sub_sel16 = offs_p16 >> 2
        chosen_subA = tl.where(
            sub_sel16 < 2,
            tl.where(sub_sel16 == 0, sub0, sub1),
            tl.where(sub_sel16 == 2, sub2, sub3),
        )
        a_valid = tl.where(
            sub_sel16 < 2,
            tl.where(sub_sel16 == 0, tl.full([], 1, dtype=tl.int1), v1),
            tl.where(sub_sel16 == 2, v2, v3),
        )
        logical_pA = j + chosen_subA * 4 + (offs_p16 & 3)
        page_blocksA = tl.load(
            block_tables_ptr + block_table_offset + logical_pA,
            mask=a_valid,
            other=0,
        ).to(tl.int64)
        p_offA = (
            page_blocksA[:, None] * stride_lod_page_b
            + kv_head_idx * stride_lod_page_h
            + offs_d[None, :]
        )
        K_pageA = tl.load(
            lod_page_k_ptr + p_offA,
            mask=a_valid[:, None] & dim_mask[None, :],
            other=0.0,
        ).to(Q.dtype)
        raw_S_pageA = score_scale * tl.dot(Q, tl.trans(K_pageA))

        route_rawA = (
            raw_S_pageA * inv_q_rms[:, None] if LOD_NORM_ROUTE_Q else raw_S_pageA
        )
        if USE_SOFTCAP:
            route_rawA = apply_softcap(route_rawA, softcap)

        row_has_sub = (
            row_open_u32[:, None] & (one32 << chosen_subA.to(tl.uint32))[None, :]
        ) != zero32
        row_p_valid = q_valid_mask & a_valid[None, :] & row_has_sub

        r_4x4 = tl.reshape(
            tl.where(row_p_valid, route_rawA, float("-inf")),
            [Q.shape[0], 4, 4],
        )
        m_sub = tl.max(r_4x4, axis=2)
        safe_m_sub = tl.where(m_sub > float("-inf"), m_sub, 0.0)
        w_4x4 = tl.where(
            r_4x4 > float("-inf"),
            tl.exp(r_4x4 - safe_m_sub[:, :, None]),
            0.0,
        )
        z_sub = tl.sum(w_4x4, axis=2)
        cut_4x4 = z_sub * page_thr_quarter
        top_p_in_sub = tl.argmax(r_4x4, axis=2)
        is_top_4x4 = tl.arange(0, 4)[None, None, :] == top_p_in_sub[:, :, None]
        open_p_row = row_p_valid & tl.reshape(
            (w_4x4 > cut_4x4[:, :, None]) | is_top_4x4,
            [Q.shape[0], 16],
        )
        unopen_p_row = row_p_valid & (~open_p_row)

        if LOD_RESIDUAL_MODE == 2:
            coh_pA = tl.load(
                lod_page_coh_ptr + page_blocksA * stride_lod_coh_b + kv_head_idx,
                mask=a_valid,
                other=1.0,
            )
        else:
            coh_pA = tl.zeros([16], dtype=tl.float32)

        M, L, acc = _lod_fold_coarse_group_masked(
            raw_S_pageA,
            coh_pA,
            p_offA,
            unopen_p_row,
            lod_page_v_ptr,
            Q.dtype,
            M,
            L,
            acc,
            dim_mask,
            softcap,
            2.772588722239781,
            USE_SOFTCAP,
            LOD_RESIDUAL_MODE,
        )

        row_bits16 = tl.sum(
            tl.where(open_p_row, (one32 << offs_p16.to(tl.uint32))[None, :], zero32),
            axis=1,
        )
        uni_bits16 = tl.sum(
            tl.where(
                tl.max(open_p_row.to(tl.int32), axis=0) != 0,
                one32 << offs_p16.to(tl.uint32),
                zero32,
            ),
            axis=0,
        )

        rm0 = row_bits16 & 15
        um0 = uni_bits16 & 15
        sh0 = ((sub0 & 7) * 4).to(tl.uint32)
        widx0 = sub0 >> 3
        row_l0 = tl.where(widx0 == 0, row_l0 | (rm0 << sh0), row_l0)
        row_l1 = tl.where(widx0 == 1, row_l1 | (rm0 << sh0), row_l1)
        row_l2 = tl.where(widx0 == 2, row_l2 | (rm0 << sh0), row_l2)
        row_l3 = tl.where(widx0 == 3, row_l3 | (rm0 << sh0), row_l3)
        uni_l0 = tl.where(widx0 == 0, uni_l0 | (um0 << sh0), uni_l0)
        uni_l1 = tl.where(widx0 == 1, uni_l1 | (um0 << sh0), uni_l1)
        uni_l2 = tl.where(widx0 == 2, uni_l2 | (um0 << sh0), uni_l2)
        uni_l3 = tl.where(widx0 == 3, uni_l3 | (um0 << sh0), uni_l3)

        rm1 = (row_bits16 >> 4) & 15
        um1 = (uni_bits16 >> 4) & 15
        sh1 = ((sub1 & 7) * 4).to(tl.uint32)
        widx1 = sub1 >> 3
        row_l0 = tl.where(v1 & (widx1 == 0), row_l0 | (rm1 << sh1), row_l0)
        row_l1 = tl.where(v1 & (widx1 == 1), row_l1 | (rm1 << sh1), row_l1)
        row_l2 = tl.where(v1 & (widx1 == 2), row_l2 | (rm1 << sh1), row_l2)
        row_l3 = tl.where(v1 & (widx1 == 3), row_l3 | (rm1 << sh1), row_l3)
        uni_l0 = tl.where(v1 & (widx1 == 0), uni_l0 | (um1 << sh1), uni_l0)
        uni_l1 = tl.where(v1 & (widx1 == 1), uni_l1 | (um1 << sh1), uni_l1)
        uni_l2 = tl.where(v1 & (widx1 == 2), uni_l2 | (um1 << sh1), uni_l2)
        uni_l3 = tl.where(v1 & (widx1 == 3), uni_l3 | (um1 << sh1), uni_l3)

        rm2 = (row_bits16 >> 8) & 15
        um2 = (uni_bits16 >> 8) & 15
        sh2 = ((sub2 & 7) * 4).to(tl.uint32)
        widx2 = sub2 >> 3
        row_l0 = tl.where(v2 & (widx2 == 0), row_l0 | (rm2 << sh2), row_l0)
        row_l1 = tl.where(v2 & (widx2 == 1), row_l1 | (rm2 << sh2), row_l1)
        row_l2 = tl.where(v2 & (widx2 == 2), row_l2 | (rm2 << sh2), row_l2)
        row_l3 = tl.where(v2 & (widx2 == 3), row_l3 | (rm2 << sh2), row_l3)
        uni_l0 = tl.where(v2 & (widx2 == 0), uni_l0 | (um2 << sh2), uni_l0)
        uni_l1 = tl.where(v2 & (widx2 == 1), uni_l1 | (um2 << sh2), uni_l1)
        uni_l2 = tl.where(v2 & (widx2 == 2), uni_l2 | (um2 << sh2), uni_l2)
        uni_l3 = tl.where(v2 & (widx2 == 3), uni_l3 | (um2 << sh2), uni_l3)

        rm3 = (row_bits16 >> 12) & 15
        um3 = (uni_bits16 >> 12) & 15
        sh3 = ((sub3 & 7) * 4).to(tl.uint32)
        widx3 = sub3 >> 3
        row_l0 = tl.where(v3 & (widx3 == 0), row_l0 | (rm3 << sh3), row_l0)
        row_l1 = tl.where(v3 & (widx3 == 1), row_l1 | (rm3 << sh3), row_l1)
        row_l2 = tl.where(v3 & (widx3 == 2), row_l2 | (rm3 << sh3), row_l2)
        row_l3 = tl.where(v3 & (widx3 == 3), row_l3 | (rm3 << sh3), row_l3)
        uni_l0 = tl.where(v3 & (widx3 == 0), uni_l0 | (um3 << sh3), uni_l0)
        uni_l1 = tl.where(v3 & (widx3 == 1), uni_l1 | (um3 << sh3), uni_l1)
        uni_l2 = tl.where(v3 & (widx3 == 2), uni_l2 | (um3 << sh3), uni_l2)
        uni_l3 = tl.where(v3 & (widx3 == 3), uni_l3 | (um3 << sh3), uni_l3)

    while (uni_l0 | uni_l1 | uni_l2 | uni_l3) != zero32:
        u01 = (uni_l0 | uni_l1) != zero32
        u0 = uni_l0 != zero32
        u2 = uni_l2 != zero32
        w_sel = tl.where(u01, tl.where(u0, 0, 1), tl.where(u2, 2, 3))
        w_val = tl.where(
            u01,
            tl.where(u0, uni_l0, uni_l1),
            tl.where(u2, uni_l2, uni_l3),
        )
        lsb32 = w_val & (zero32 - w_val)
        uni_l0 = tl.where(w_sel == 0, uni_l0 ^ lsb32, uni_l0)
        uni_l1 = tl.where(w_sel == 1, uni_l1 ^ lsb32, uni_l1)
        uni_l2 = tl.where(w_sel == 2, uni_l2 ^ lsb32, uni_l2)
        uni_l3 = tl.where(w_sel == 3, uni_l3 ^ lsb32, uni_l3)

        in_hi16 = (lsb32 & 0xFFFF) == zero32
        w16 = tl.where(
            in_hi16, (lsb32 >> 16).to(tl.int32), (lsb32 & 0xFFFF).to(tl.int32)
        )
        bit_in_32 = tl.where(in_hi16, 16, 0) + (
            tl.where((w16 & 0xAAAA) != 0, 1, 0)
            | tl.where((w16 & 0xCCCC) != 0, 2, 0)
            | tl.where((w16 & 0xF0F0) != 0, 4, 0)
            | tl.where((w16 & 0xFF00) != 0, 8, 0)
        )
        leaf_idx = w_sel * 32 + bit_in_32
        row_w = tl.where(
            u01,
            tl.where(u0, row_l0, row_l1),
            tl.where(u2, row_l2, row_l3),
        )
        row_has_leaf = (row_w & lsb32[None]) != zero32
        phys_leaf = tl.load(block_tables_ptr + block_table_offset + j + leaf_idx).to(
            tl.int64
        )
        M, L, acc = _lod_masked_leaf_block_step(
            phys_leaf,
            Q,
            M,
            L,
            acc,
            key_cache_ptr,
            value_cache_ptr,
            kv_head_idx,
            offs_d,
            offs_t,
            dim_mask,
            q_valid_mask & row_has_leaf[:, None],
            score_scale,
            softcap,
            stride_k_cache_0,
            stride_k_cache_1,
            stride_k_cache_2,
            stride_k_cache_3,
            stride_v_cache_0,
            stride_v_cache_1,
            stride_v_cache_2,
            stride_v_cache_3,
            k_scale,
            v_scale,
            KV_QUANT_MODE,
            HEAD_SIZE_PADDED,
            TILE_SIZE,
            USE_SOFTCAP,
            LOD_INT4_LEAVES,
        )

    return M, L, acc


@triton.jit
def kernel_unified_attention(
    # Output destination for the 2D path.  In 3D mode per-segment partials
    # go to the ``segm_*`` tensors (see bottom of signature) and
    # ``output_ptr`` is unused (callers may pass any non-null pointer).
    output_ptr,
    # Inputs
    query_ptr,
    key_cache_ptr,
    value_cache_ptr,
    sink_ptr,
    block_tables_ptr,
    seq_lens_ptr,
    alibi_slopes_ptr,
    qq_bias_ptr,
    # Scalars
    scale,
    q_scale,
    k_scale,
    v_scale,
    out_scale,
    softcap,
    num_query_heads: tl.constexpr,  # int
    num_queries_per_kv: tl.constexpr,  # int
    block_table_stride: tl.int64,  # int
    query_stride_0: tl.int64,  # int
    query_stride_1: tl.int64,  # int, should be equal to head_size
    output_stride_0: tl.int64,  # int
    output_stride_1: tl.int64,  # int, should be equal to head_size
    qq_bias_stride_0: tl.int64,  # int
    BLOCK_SIZE: tl.constexpr,  # int
    TILE_SIZE: tl.constexpr,  # int must be power of 2
    HEAD_SIZE: tl.constexpr,  # int
    HEAD_SIZE_PADDED: tl.constexpr,  # int, must be power of 2
    USE_ALIBI_SLOPES: tl.constexpr,  # bool
    USE_ALIBI_SQRT: tl.constexpr,  # bool
    USE_QQ_BIAS: tl.constexpr,  # bool
    USE_SOFTCAP: tl.constexpr,  # bool
    USE_SINKS: tl.constexpr,  # bool
    SLIDING_WINDOW: tl.constexpr,  # int
    USE_CAUSAL: tl.constexpr,  # bool
    USE_PER_SEQ_CAUSAL: tl.constexpr,  # bool
    per_seq_causal_ptr,  # [num_seqs] bool, or None
    USE_MM_PREFIX: tl.constexpr,  # bool
    MAX_MM_RANGES: tl.constexpr,  # int
    mm_prefix_range_ptr,
    rswa_prefix_lens_ptr,
    R_SWA_WINDOW: tl.constexpr,  # int
    USE_R_SWA: tl.constexpr,  # bool
    stride_k_cache_0: tl.int64,  # int
    stride_k_cache_1: tl.int64,  # int
    stride_k_cache_2: tl.int64,  # int
    stride_k_cache_3: tl.constexpr,  # int
    stride_v_cache_0: tl.int64,  # int
    stride_v_cache_1: tl.int64,  # int
    stride_v_cache_2: tl.int64,  # int
    stride_v_cache_3: tl.constexpr,  # int
    query_start_len_ptr,
    BLOCK_Q: tl.constexpr,
    num_seqs: tl.int32,
    BLOCK_M: tl.constexpr,
    NUM_SEGMENTS_PER_SEQ: tl.constexpr,
    USE_FP8: tl.constexpr,
    # Toggles 2D vs 3D layout.  The 2D path runs the full sequence in one
    # tile loop and writes to ``output_ptr``.  The 3D path scopes the loop
    # to ``[segm_idx, segm_idx+1) × tiles_per_segment`` and writes
    # per-segment partials, finalized by ``reduce_segments``.
    IS_3D: tl.constexpr,
    # Parameters below default to None so Triton can skip materialising them
    # on call sites where the corresponding constexpr branch is dead.
    # Credit: @quinnlp identified this as a perf regression source in
    # intel/intel-xpu-backend-for-triton#6758 (review comment r3204641104).
    # Per-segment outputs: used in 3D mode; unused in 2D (IS_3D=False).
    segm_output_ptr=None,
    segm_max_ptr=None,
    segm_expsum_ptr=None,
    # Per-(token, head) scale caches: used iff KV_QUANT_MODE in {2, 3}.
    k_scale_cache_ptr=None,
    v_scale_cache_ptr=None,
    # ``tl.int64`` cannot be combined with a ``None`` default — Triton's JIT
    # rejects ``Optional[tl.int64]`` / ``tl.int64 | None`` at trace time, and
    # plain ``tl.int64 = None`` raises ``TypeError: 'NoneType' object cannot
    # be interpreted as an integer`` when callers omit these arguments.
    # ``int | None`` is the only annotation that lets the wrapper pass
    # ``None`` here so Triton can skip materialising the strides when the
    # ``USE_PER_TOKEN_HEAD_SCALES`` branch is dead.
    stride_ks_blk: int | None = None,
    stride_ks_slot: int | None = None,
    stride_ks_head: int | None = None,
    stride_vs_blk: int | None = None,
    stride_vs_slot: int | None = None,
    stride_vs_head: int | None = None,
    # KV cache quantization mode handled inside this kernel via constexpr
    # branches: NONE (0), FP8_PER_TENSOR (1), INT8_PER_TOKEN_HEAD (2),
    # FP8_PER_TOKEN_HEAD (3). Sub-byte INT4 (4) uses its own
    # int4_per_token_head kernel, not this one.
    KV_QUANT_MODE: tl.constexpr = 0,
    FP8_MIN: tl.constexpr = -448.0,
    FP8_MAX: tl.constexpr = 448.0,
    # Chunked / block-local attention.  ``CHUNK_LOOKBACK >= 0`` enables
    # chunked masking (used by Gemma3 block-local layers); takes precedence
    # over ``SLIDING_WINDOW`` inside the helpers.  ``-1`` disables.
    CHUNK_LOOKBACK: tl.constexpr = -1,
    CHUNK_SIZE: tl.constexpr = -1,
    # Tensor-descriptor load/store for HW 2D block reads on Intel Xe2/Xe3.
    # ``USE_TD`` gates KV tile loads; ``USE_TD_QO`` separately gates Q/output
    # (see ``unified_attention`` wrapper for the gating rules).
    USE_TD: tl.constexpr = False,
    USE_TD_QO: tl.constexpr = False,
    Q_IS_FP8: tl.constexpr = False,
    # Gemma4: clamp mm_prefix bidirectional ranges by the sliding window
    # instead of letting them override it. Default False preserves the
    # original (causal AND SW) OR mm_prefix behavior for all other models.
    MM_PREFIX_CLAMP_SW: tl.constexpr = False,
    output_block_scale_ptr=None,
    USE_PER_GROUP_FP8: tl.constexpr = False,
    MIN_TILES_PER_SEGMENT: tl.constexpr = 1,
    lod_page_k_ptr=None,
    lod_page_v_ptr=None,
    lod_page_coh_ptr=None,
    lod_chunk_k_ptr=None,
    lod_chunk_v_ptr=None,
    lod_chunk_coh_ptr=None,
    stride_lod_page_b: int | None = None,
    stride_lod_page_h: int | None = None,
    stride_lod_coh_b: int | None = None,
    USE_LOD: tl.constexpr = False,
    LOD_LEVELS: tl.constexpr = 0,
    LOD_INT4_LEAVES: tl.constexpr = False,
    LOD_WINDOW_CHUNKS: tl.constexpr = 16,
    LOD_TOP_CHUNKS: tl.constexpr = 4,
    LOD_TOP_PAGES: tl.constexpr = 2,
    LOD_SINK_TILES: tl.constexpr = 16,
    LOD_LOCAL_TILES: tl.constexpr = 64,
    LOD_MIN_ACTIVE_TILES: tl.constexpr = 256,
    LOD_EXACT_STEP: tl.constexpr = 8,
    LOD_SINK_SEGS: tl.constexpr = 2,
    LOD_EXACT_SEGS: tl.constexpr = 10,
    LOD_ALLOW_2TIER_MID: tl.constexpr = True,
    LOD_ROUTING_RMS: tl.constexpr = True,
    LOD_RESIDUAL_MODE: tl.constexpr = 1,
    lod_route_lse_ptr=None,
    log_region_threshold=0.0,
    prefill_log_region_threshold=0.0,
    page_thr_quarter=0.125,
    prefill_page_thr_quarter=0.125,
    debug_route_mass_ptr=None,
    LOD_ROUTING_MODE: tl.constexpr = 0,
    LOD_PREFILL_ROUTING_MODE: tl.constexpr = 1,
    LOD_DECODE_ROUTING_MODE: tl.constexpr = 1,
    LOD_PAGE_ROUTING_MODE: tl.constexpr = 0,
    LOD_THRESHOLD_RULE: tl.constexpr = 1,
    LOD_ADAPTIVE_MIN_TILES: tl.constexpr = 256,
    LOD_NORM_ROUTE_Q: tl.constexpr = False,
    DEBUG_ROUTE_MASS: tl.constexpr = False,
):
    # Per-(token, head) scale caches: used iff KV_QUANT_MODE in {2, 3}.
    USE_PER_TOKEN_HEAD_SCALES: tl.constexpr = (KV_QUANT_MODE >= 2) and (
        KV_QUANT_MODE <= 3
    )
    USE_FP8_Q_DESCALE: tl.constexpr = KV_QUANT_MODE == 1 and Q_IS_FP8

    if USE_TD:
        tl.static_assert(
            BLOCK_SIZE % TILE_SIZE == 0,
            "USE_TD requires BLOCK_SIZE to be a multiple of TILE_SIZE",
        )
    if USE_LOD:
        tl.static_assert(
            LOD_TOP_CHUNKS <= LOD_WINDOW_CHUNKS and LOD_TOP_PAGES <= LOD_TOP_CHUNKS * 4,
            "LoD top-k exceeds window or opened chunk capacity",
        )

    q_block_global_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)
    segm_idx = tl.program_id(2) if IS_3D else 0

    (
        seq_idx,
        q_block_local_idx,
        cur_batch_in_all_start_index,
        cur_batch_query_len,
        seq_len,
    ) = resolve_seq_and_query_len(
        query_start_len_ptr, seq_lens_ptr, q_block_global_idx, num_seqs, BLOCK_Q
    )

    if q_block_local_idx * BLOCK_Q >= cur_batch_query_len:
        return

    USE_SW_3D_WINDOW: tl.constexpr = (
        IS_3D
        and (SLIDING_WINDOW > 0)
        and (not USE_R_SWA)
        and (not USE_MM_PREFIX)
        and (CHUNK_LOOKBACK <= -1)
        and (not USE_PER_SEQ_CAUSAL)
    )
    if IS_3D:
        total_seq_tiles = cdiv_fn(seq_len, TILE_SIZE)
        if USE_SW_3D_WINDOW:
            sw_base_tile = tl.maximum(
                0, (seq_len - cur_batch_query_len - SLIDING_WINDOW + 1) // TILE_SIZE
            )
        else:
            sw_base_tile = 0
        active_tiles = total_seq_tiles - sw_base_tile
        tiles_per_segment = tl.maximum(
            cdiv_fn(active_tiles, NUM_SEGMENTS_PER_SEQ), MIN_TILES_PER_SEGMENT
        )
        if (
            USE_LOD
            and NUM_SEGMENTS_PER_SEQ >= 16
            and active_tiles > LOD_MIN_ACTIVE_TILES
        ):
            (
                lod_exact_segs,
                lod_exact_step,
                lod_sink_segs,
                lod_tiles_per_seg,
                act_num_segments_3d,
            ) = _lod_3d_partition(
                active_tiles,
                NUM_SEGMENTS_PER_SEQ,
                LOD_LEVELS,
                LOD_WINDOW_CHUNKS,
                LOD_SINK_TILES,
                LOD_LOCAL_TILES,
                LOD_EXACT_STEP,
                LOD_SINK_SEGS,
                LOD_EXACT_SEGS,
                LOD_ALLOW_2TIER_MID,
            )
            if segm_idx >= act_num_segments_3d:
                return
        else:
            lod_exact_segs = LOD_EXACT_SEGS
            lod_exact_step = LOD_EXACT_STEP
            lod_sink_segs = LOD_SINK_SEGS
            lod_tiles_per_seg = tiles_per_segment
            if segm_idx * tiles_per_segment >= active_tiles:
                return
    else:
        total_seq_tiles = cdiv_fn(seq_len, TILE_SIZE)
        active_tiles = total_seq_tiles
        sw_base_tile = 0
        tiles_per_segment = 0
        lod_exact_segs = LOD_EXACT_SEGS
        lod_exact_step = LOD_EXACT_STEP
        lod_sink_segs = LOD_SINK_SEGS
        lod_tiles_per_seg = 0

    # Number of valid query rows in this block (used by TD descriptor
    # shapes, but always computed so the variable stays in scope).
    q_block_local_len = tl.minimum(
        BLOCK_Q, cur_batch_query_len - q_block_local_idx * BLOCK_Q
    )

    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_SIZE_PADDED)
    offs_t = tl.arange(0, TILE_SIZE)
    query_pos = q_block_local_idx * BLOCK_Q + offs_m // num_queries_per_kv

    query_offset_0 = cur_batch_in_all_start_index + query_pos
    query_offset_1 = kv_head_idx * num_queries_per_kv + offs_m % num_queries_per_kv
    query_offset = (
        query_offset_0[:, None] * query_stride_0
        + query_offset_1[:, None] * query_stride_1
        + offs_d[None, :]
    )

    dim_mask = tl.where(offs_d < HEAD_SIZE, 1, 0).to(tl.int1)
    query_mask_0 = tl.where(query_pos < cur_batch_query_len, 1, 0).to(tl.int1)
    query_mask_1 = tl.where(query_offset_1 < num_query_heads, 1, 0).to(tl.int1)

    # Q : (BLOCK_M, HEAD_SIZE_PADDED)
    if USE_TD_QO:
        Q = _load_q_td(
            query_ptr,
            q_block_local_len,
            query_stride_0,
            query_stride_1,
            cur_batch_in_all_start_index,
            q_block_local_idx,
            kv_head_idx,
            num_queries_per_kv,
            BLOCK_Q,
            BLOCK_M,
            HEAD_SIZE,
            HEAD_SIZE_PADDED,
        )
    else:
        Q = tl.load(
            query_ptr + query_offset,
            mask=dim_mask[None, :] & query_mask_0[:, None] & query_mask_1[:, None],
            other=0.0,
        )

    block_table_offset = seq_idx * block_table_stride

    M = init_softmax_M(
        sink_ptr, query_offset_1, query_mask_1, segm_idx, BLOCK_M, USE_SINKS, IS_3D
    )
    L = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
    # acc : (BLOCK_M, HEAD_SIZE_PADDED)
    acc = tl.zeros([BLOCK_M, HEAD_SIZE_PADDED], dtype=tl.float32)
    score_scale = scale
    value_scale = 1.0
    if USE_FP8_Q_DESCALE:
        score_scale = scale * tl.load(q_scale) * tl.load(k_scale)
        value_scale = tl.load(v_scale)

    context_len = seq_len - cur_batch_query_len

    if USE_ALIBI_SLOPES:
        alibi_slope = tl.load(
            alibi_slopes_ptr + query_offset_1, mask=query_mask_1, other=0.0
        )

    if USE_QQ_BIAS:
        qq_bias_row_ptrs = qq_bias_ptr + query_pos[:, None] * qq_bias_stride_0

    loop_lo, loop_hi, max_seq_prefix_len = compute_tile_loop_bounds(
        context_len,
        seq_len,
        cur_batch_query_len,
        q_block_local_idx,
        segm_idx,
        tiles_per_segment,
        TILE_SIZE,
        BLOCK_M,
        BLOCK_Q,
        num_queries_per_kv,
        SLIDING_WINDOW,
        USE_MM_PREFIX,
        IS_3D,
        USE_CAUSAL,
        USE_PER_SEQ_CAUSAL,
        CHUNK_LOOKBACK,
        CHUNK_SIZE,
        USE_R_SWA,
        MM_PREFIX_CLAMP_SW,
        MAX_MM_RANGES,
        mm_prefix_range_ptr,
        seq_idx,
    )

    if (
        USE_LOD
        and IS_3D
        and NUM_SEGMENTS_PER_SEQ >= 16
        and active_tiles > LOD_MIN_ACTIVE_TILES
    ):
        lod_local_start_seg = total_seq_tiles - LOD_LOCAL_TILES
        max_prefix_tile = cdiv_fn(max_seq_prefix_len, TILE_SIZE)
        if segm_idx < lod_sink_segs:
            loop_lo = tl.minimum(segm_idx * lod_exact_step, LOD_SINK_TILES)
            loop_hi = tl.minimum(loop_lo + lod_exact_step, LOD_SINK_TILES)
        elif segm_idx < lod_exact_segs:
            loop_lo = lod_local_start_seg + (segm_idx - lod_sink_segs) * lod_exact_step
            loop_hi = tl.minimum(loop_lo + lod_exact_step, total_seq_tiles)
        else:
            lod_idx = segm_idx - lod_exact_segs
            loop_lo = LOD_SINK_TILES + lod_idx * lod_tiles_per_seg
            loop_hi = tl.minimum(loop_lo + lod_tiles_per_seg, lod_local_start_seg)
        loop_hi = tl.minimum(loop_hi, max_prefix_tile)

    if IS_3D and not (USE_SINKS and segm_idx == 0):
        if loop_lo >= loop_hi:
            store_segm_reduce_scalars(
                segm_max_ptr,
                segm_expsum_ptr,
                query_offset_0,
                query_offset_1,
                segm_idx,
                M,
                tl.zeros([BLOCK_M], dtype=tl.float32),
                query_mask_0,
                query_mask_1,
                num_query_heads,
                NUM_SEGMENTS_PER_SEQ,
            )
            return

    # iterate through tiles (now limited to the sliding window range)
    if (
        USE_LOD
        and active_tiles > LOD_MIN_ACTIVE_TILES
        and ((not IS_3D) or (NUM_SEGMENTS_PER_SEQ < 16) or (segm_idx >= lod_exact_segs))
    ):
        LOD_SUPER_TILES: tl.constexpr = LOD_WINDOW_CHUNKS * 4
        LOD_SUPER_MASK: tl.constexpr = LOD_SUPER_TILES - 1
        LOD_MACRO_PAGES: tl.constexpr = LOD_TOP_PAGES if LOD_TOP_PAGES <= 16 else 16
        PAGE_GROUPS: tl.constexpr = (LOD_TOP_CHUNKS + 3) // 4
        total_q_tiles = cdiv_fn(max_seq_prefix_len, TILE_SIZE)
        lod_local_start = tl.where(
            total_q_tiles > LOD_MIN_ACTIVE_TILES,
            tl.maximum(LOD_SINK_TILES, total_q_tiles - LOD_LOCAL_TILES),
            0,  # No distant region: every short-prefix tile must remain exact.
        )
        q_valid_mask = query_mask_1[:, None] & query_mask_0[:, None]
        seq_is_prefill = (not IS_3D) and (cur_batch_query_len > 16)
        seq_mode_is_thr = tl.where(
            seq_is_prefill,
            LOD_PREFILL_ROUTING_MODE == 1,
            LOD_DECODE_ROUTING_MODE == 1,
        )
        seq_use_threshold = (
            (LOD_ROUTING_MODE == 1)
            and seq_mode_is_thr
            and (total_q_tiles > LOD_ADAPTIVE_MIN_TILES)
        )
        if LOD_ROUTING_MODE == 1:
            active_log_reg_thr = tl.where(
                seq_is_prefill, prefill_log_region_threshold, log_region_threshold
            )
            active_page_thr_q = tl.where(
                seq_is_prefill, prefill_page_thr_quarter, page_thr_quarter
            )
            row_valid_r = query_mask_0 & query_mask_1
            rlse_flat_off = tl.where(
                row_valid_r,
                query_offset_0.to(tl.int64) * num_query_heads + query_offset_1,
                0,
            )
            route_lse = tl.load(
                lod_route_lse_ptr + rlse_flat_off,
                mask=row_valid_r & seq_use_threshold,
                other=0.0,
            ).to(tl.float32)
            if LOD_NORM_ROUTE_Q:
                q_sq = tl.sum(
                    tl.where(
                        dim_mask[None, :], Q.to(tl.float32) * Q.to(tl.float32), 0.0
                    ),
                    axis=1,
                )
                inv_q_rms = tl.rsqrt(q_sq * (1.0 / HEAD_SIZE) + 1e-12)
            else:
                inv_q_rms = tl.zeros([BLOCK_M], dtype=tl.float32)
            use_3tier_part = LOD_LEVELS == 3
            if IS_3D and NUM_SEGMENTS_PER_SEQ >= 16:
                use_3tier_part = use_3tier_part & (lod_tiles_per_seg >= LOD_SUPER_TILES)
            distant_pages = tl.maximum(lod_local_start - LOD_SINK_TILES, 0)
            n_super_part = tl.where(use_3tier_part, distant_pages // LOD_SUPER_TILES, 0)
            rem_after_super = distant_pages - n_super_part * LOD_SUPER_TILES
            n_macro2t_part = rem_after_super // 16
            if LOD_THRESHOLD_RULE == 1:
                n_remote_tok_f = tl.maximum(
                    ((n_super_part * LOD_SUPER_TILES + n_macro2t_part * 16) * 16).to(
                        tl.float32
                    ),
                    64.0,
                )
                half_log_n_rem = 0.5 * tl.log(n_remote_tok_f)
                chunk_cut_log = 4.1588830833596715 - active_log_reg_thr - half_log_n_rem
                macro2t_cut_log = (
                    2.772588722239781 - active_log_reg_thr - half_log_n_rem
                )
            else:
                n_regions_f = tl.maximum(
                    (n_super_part * LOD_WINDOW_CHUNKS + n_macro2t_part * 16).to(
                        tl.float32
                    ),
                    1.0,
                )
                chunk_cut_log = active_log_reg_thr - tl.log(n_regions_f)
                macro2t_cut_log = chunk_cut_log
        j = loop_lo
        while j < loop_hi:
            if (
                LOD_LEVELS == 3
                and j >= LOD_SINK_TILES
                and ((j - LOD_SINK_TILES) & LOD_SUPER_MASK) == 0
                and (j + LOD_SUPER_TILES <= loop_hi)
                and (j + LOD_SUPER_TILES <= lod_local_start)
            ):
                # Configurable 3-Tier Super-Tile (WC in {8, 16, 32}):
                # Scored in 16-wide MFMA tiles to avoid [32, 512] VGPR spills.
                c_valid0 = offs_t < LOD_WINDOW_CHUNKS
                leaders0 = tl.load(
                    block_tables_ptr + block_table_offset + j + offs_t * 4 + 3,
                    mask=c_valid0,
                    other=0,
                ).to(tl.int64)
                c_max0, raw_S_c0, coh_c0, c_off0 = _lod_score_coarse_group(
                    Q,
                    leaders0,
                    c_valid0,
                    lod_chunk_k_ptr,
                    lod_chunk_coh_ptr,
                    kv_head_idx,
                    offs_d,
                    dim_mask,
                    q_valid_mask,
                    score_scale,
                    stride_lod_page_b,
                    stride_lod_page_h,
                    stride_lod_coh_b,
                    LOD_ROUTING_RMS,
                )
                if LOD_WINDOW_CHUNKS == 32:
                    c_valid1 = (offs_t + 16) < LOD_WINDOW_CHUNKS
                    leaders1 = tl.load(
                        block_tables_ptr
                        + block_table_offset
                        + j
                        + (offs_t + 16) * 4
                        + 3,
                        mask=c_valid1,
                        other=0,
                    ).to(tl.int64)
                    c_max1, raw_S_c1, coh_c1, c_off1 = _lod_score_coarse_group(
                        Q,
                        leaders1,
                        c_valid1,
                        lod_chunk_k_ptr,
                        lod_chunk_coh_ptr,
                        kv_head_idx,
                        offs_d,
                        dim_mask,
                        q_valid_mask,
                        score_scale,
                        stride_lod_page_b,
                        stride_lod_page_h,
                        stride_lod_coh_b,
                        LOD_ROUTING_RMS,
                    )

                if LOD_ROUTING_MODE == 1 and seq_use_threshold:
                    r_c0_in = (
                        raw_S_c0 * inv_q_rms[:, None] if LOD_NORM_ROUTE_Q else raw_S_c0
                    )
                    if USE_SOFTCAP:
                        r_c0_in = apply_softcap(r_c0_in, softcap)
                    r_c0 = tl.where(
                        q_valid_mask & c_valid0[None, :],
                        r_c0_in + 4.1588830833596715 - route_lse[:, None],
                        float("-inf"),
                    )
                    c_max0_thr = tl.max(r_c0, axis=0)
                    if LOD_WINDOW_CHUNKS == 32:
                        r_c1_in = (
                            raw_S_c1 * inv_q_rms[:, None]
                            if LOD_NORM_ROUTE_Q
                            else raw_S_c1
                        )
                        if USE_SOFTCAP:
                            r_c1_in = apply_softcap(r_c1_in, softcap)
                        r_c1 = tl.where(
                            q_valid_mask & c_valid1[None, :],
                            r_c1_in + 4.1588830833596715 - route_lse[:, None],
                            float("-inf"),
                        )
                        c_max1_thr = tl.max(r_c1, axis=0)
                        max_super_c = tl.maximum(
                            tl.max(c_max0_thr, axis=0), tl.max(c_max1_thr, axis=0)
                        )
                        if DEBUG_ROUTE_MASS:
                            mass_st = tl.sum(
                                tl.where(
                                    q_valid_mask & c_valid0[None, :], tl.exp(r_c0), 0.0
                                ),
                                axis=1,
                            ) + tl.sum(
                                tl.where(
                                    q_valid_mask & c_valid1[None, :], tl.exp(r_c1), 0.0
                                ),
                                axis=1,
                            )
                            tl.atomic_add(
                                debug_route_mass_ptr + rlse_flat_off,
                                mass_st,
                                mask=row_valid_r,
                            )
                    else:
                        max_super_c = tl.max(c_max0_thr, axis=0)
                        if DEBUG_ROUTE_MASS:
                            mass_st = tl.sum(
                                tl.where(
                                    q_valid_mask & c_valid0[None, :], tl.exp(r_c0), 0.0
                                ),
                                axis=1,
                            )
                            tl.atomic_add(
                                debug_route_mass_ptr + rlse_flat_off,
                                mass_st,
                                mask=row_valid_r,
                            )

                    if (max_super_c <= chunk_cut_log) | (max_super_c <= -1e30):
                        M, L, acc = _lod_fold_coarse_group(
                            raw_S_c0,
                            coh_c0,
                            c_off0,
                            c_valid0,
                            lod_chunk_v_ptr,
                            Q.dtype,
                            M,
                            L,
                            acc,
                            dim_mask,
                            q_valid_mask,
                            softcap,
                            4.1588830833596715,
                            USE_SOFTCAP,
                            LOD_RESIDUAL_MODE,
                        )
                        if LOD_WINDOW_CHUNKS == 32:
                            M, L, acc = _lod_fold_coarse_group(
                                raw_S_c1,
                                coh_c1,
                                c_off1,
                                c_valid1,
                                lod_chunk_v_ptr,
                                Q.dtype,
                                M,
                                L,
                                acc,
                                dim_mask,
                                q_valid_mask,
                                softcap,
                                4.1588830833596715,
                                USE_SOFTCAP,
                                LOD_RESIDUAL_MODE,
                            )
                        need_ranked_super = tl.full([], 0, dtype=tl.int1)
                    elif LOD_PAGE_ROUTING_MODE == 1:
                        row_open_c0 = (
                            q_valid_mask
                            & c_valid0[None, :]
                            & (r_c0 > chunk_cut_log)
                            & (r_c0 > -1e30)
                        )
                        any_open_c0 = (
                            c_valid0
                            & (c_max0_thr > chunk_cut_log)
                            & (c_max0_thr > -1e30)
                        )
                        M, L, acc = _lod_fold_coarse_group_masked(
                            raw_S_c0,
                            coh_c0,
                            c_off0,
                            q_valid_mask & c_valid0[None, :] & (~row_open_c0),
                            lod_chunk_v_ptr,
                            Q.dtype,
                            M,
                            L,
                            acc,
                            dim_mask,
                            softcap,
                            4.1588830833596715,
                            USE_SOFTCAP,
                            LOD_RESIDUAL_MODE,
                        )
                        sh_u32 = tl.full([], 1, dtype=tl.uint32) << offs_t.to(tl.uint32)
                        row_open_u32 = tl.sum(
                            tl.where(row_open_c0, sh_u32[None, :], 0), axis=1
                        )
                        rem_union_u32 = tl.sum(tl.where(any_open_c0, sh_u32, 0), axis=0)
                        if LOD_WINDOW_CHUNKS == 32:
                            row_open_c1 = (
                                q_valid_mask
                                & c_valid1[None, :]
                                & (r_c1 > chunk_cut_log)
                                & (r_c1 > -1e30)
                            )
                            any_open_c1 = (
                                c_valid1
                                & (c_max1_thr > chunk_cut_log)
                                & (c_max1_thr > -1e30)
                            )
                            M, L, acc = _lod_fold_coarse_group_masked(
                                raw_S_c1,
                                coh_c1,
                                c_off1,
                                q_valid_mask & c_valid1[None, :] & (~row_open_c1),
                                lod_chunk_v_ptr,
                                Q.dtype,
                                M,
                                L,
                                acc,
                                dim_mask,
                                softcap,
                                4.1588830833596715,
                                USE_SOFTCAP,
                                LOD_RESIDUAL_MODE,
                            )
                            sh_u32_hi = sh_u32 << 16
                            row_open_u32 = row_open_u32 | tl.sum(
                                tl.where(row_open_c1, sh_u32_hi[None, :], 0), axis=1
                            )
                            rem_union_u32 = rem_union_u32 | tl.sum(
                                tl.where(any_open_c1, sh_u32_hi, 0), axis=0
                            )
                        M, L, acc = _lod_tier1_threshold_step(
                            row_open_u32,
                            rem_union_u32,
                            j,
                            Q,
                            inv_q_rms,
                            active_page_thr_q,
                            M,
                            L,
                            acc,
                            block_tables_ptr,
                            block_table_offset,
                            lod_page_k_ptr,
                            lod_page_v_ptr,
                            lod_page_coh_ptr,
                            key_cache_ptr,
                            value_cache_ptr,
                            kv_head_idx,
                            offs_d,
                            offs_t,
                            dim_mask,
                            q_valid_mask,
                            score_scale,
                            softcap,
                            stride_lod_page_b,
                            stride_lod_page_h,
                            stride_lod_coh_b,
                            stride_k_cache_0,
                            stride_k_cache_1,
                            stride_k_cache_2,
                            stride_k_cache_3,
                            stride_v_cache_0,
                            stride_v_cache_1,
                            stride_v_cache_2,
                            stride_v_cache_3,
                            k_scale,
                            v_scale,
                            KV_QUANT_MODE,
                            HEAD_SIZE_PADDED,
                            TILE_SIZE,
                            USE_SOFTCAP,
                            LOD_INT4_LEAVES,
                            LOD_NORM_ROUTE_Q,
                            LOD_RESIDUAL_MODE,
                        )
                        need_ranked_super = tl.full([], 0, dtype=tl.int1)
                    else:
                        c_max0 = c_max0_thr
                        if LOD_WINDOW_CHUNKS == 32:
                            c_max1 = c_max1_thr
                        need_ranked_super = tl.full([], 1, dtype=tl.int1)
                else:
                    need_ranked_super = tl.full([], 1, dtype=tl.int1)

                if LOD_ROUTING_MODE == 0 or need_ranked_super:
                    if LOD_WINDOW_CHUNKS == 32:
                        offs_wc = tl.arange(0, 32)
                        c_scores = tl.trans(tl.join(c_max0, c_max1)).reshape(32)
                    else:
                        offs_wc = offs_t
                        c_scores = c_max0

                    chosen_c0 = tl.full([16], -1, dtype=tl.int32)
                    opened_c0 = tl.full([16], False, tl.int1)
                    if LOD_WINDOW_CHUNKS == 32:
                        opened_c1 = tl.full([16], False, tl.int1)
                    for c_rank in tl.static_range(LOD_TOP_CHUNKS):
                        best_c_val = tl.max(c_scores, axis=0)
                        if LOD_ROUTING_MODE == 1:
                            has_c = tl.where(
                                seq_use_threshold,
                                (best_c_val > chunk_cut_log) & (best_c_val > -1e30),
                                best_c_val > float("-inf"),
                            )
                        else:
                            has_c = best_c_val > float("-inf")
                        best_c = tl.argmax(c_scores, axis=0)
                        c_scores = tl.where(offs_wc == best_c, float("-inf"), c_scores)
                        chosen_c0 = tl.where(
                            (offs_t == c_rank) & has_c, best_c, chosen_c0
                        )
                        opened_c0 = opened_c0 | ((offs_t == best_c) & has_c)
                        if LOD_WINDOW_CHUNKS == 32:
                            opened_c1 = opened_c1 | (((offs_t + 16) == best_c) & has_c)

                    M, L, acc = _lod_fold_coarse_group(
                        raw_S_c0,
                        coh_c0,
                        c_off0,
                        c_valid0 & (~opened_c0),
                        lod_chunk_v_ptr,
                        Q.dtype,
                        M,
                        L,
                        acc,
                        dim_mask,
                        q_valid_mask,
                        softcap,
                        4.1588830833596715,
                        USE_SOFTCAP,
                        LOD_RESIDUAL_MODE,
                        LOD_ROUTING_MODE == 1,
                    )
                    if LOD_WINDOW_CHUNKS == 32:
                        M, L, acc = _lod_fold_coarse_group(
                            raw_S_c1,
                            coh_c1,
                            c_off1,
                            c_valid1 & (~opened_c1),
                            lod_chunk_v_ptr,
                            Q.dtype,
                            M,
                            L,
                            acc,
                            dim_mask,
                            q_valid_mask,
                            softcap,
                            4.1588830833596715,
                            USE_SOFTCAP,
                            LOD_RESIDUAL_MODE,
                            LOD_ROUTING_MODE == 1,
                        )

                    # Tier 2: Score pages inside the top-K chunks in 16-page MFMA passes
                    sub_in_grp = offs_t >> 2
                    page_in_sub = offs_t & 3
                    sub_idx0 = tl.sum(
                        tl.where(
                            offs_t[:, None] == sub_in_grp[None, :],
                            chosen_c0[:, None],
                            0,
                        ),
                        axis=0,
                    )
                    p_valid0 = (sub_in_grp < LOD_TOP_CHUNKS) & (sub_idx0 >= 0)
                    p_blocks0 = tl.load(
                        block_tables_ptr
                        + block_table_offset
                        + j
                        + sub_idx0 * 4
                        + page_in_sub,
                        mask=p_valid0,
                        other=0,
                    ).to(tl.int64)
                    p_max0, raw_S_p0, coh_p0, p_off0 = _lod_score_coarse_group(
                        Q,
                        p_blocks0,
                        p_valid0,
                        lod_page_k_ptr,
                        lod_page_coh_ptr,
                        kv_head_idx,
                        offs_d,
                        dim_mask,
                        q_valid_mask,
                        score_scale,
                        stride_lod_page_b,
                        stride_lod_page_h,
                        stride_lod_coh_b,
                        LOD_ROUTING_RMS,
                    )
                    if PAGE_GROUPS >= 2:
                        c_slot1 = 4 + sub_in_grp
                        sub_idx1 = tl.sum(
                            tl.where(
                                offs_t[:, None] == c_slot1[None, :],
                                chosen_c0[:, None],
                                0,
                            ),
                            axis=0,
                        )
                        p_valid1 = (c_slot1 < LOD_TOP_CHUNKS) & (sub_idx1 >= 0)
                        p_blocks1 = tl.load(
                            block_tables_ptr
                            + block_table_offset
                            + j
                            + sub_idx1 * 4
                            + page_in_sub,
                            mask=p_valid1,
                            other=0,
                        ).to(tl.int64)
                        p_max1, raw_S_p1, coh_p1, p_off1 = _lod_score_coarse_group(
                            Q,
                            p_blocks1,
                            p_valid1,
                            lod_page_k_ptr,
                            lod_page_coh_ptr,
                            kv_head_idx,
                            offs_d,
                            dim_mask,
                            q_valid_mask,
                            score_scale,
                            stride_lod_page_b,
                            stride_lod_page_h,
                            stride_lod_coh_b,
                            LOD_ROUTING_RMS,
                        )
                    if PAGE_GROUPS >= 3:
                        c_slot2 = 8 + sub_in_grp
                        sub_idx2 = tl.sum(
                            tl.where(
                                offs_t[:, None] == c_slot2[None, :],
                                chosen_c0[:, None],
                                0,
                            ),
                            axis=0,
                        )
                        p_valid2 = (c_slot2 < LOD_TOP_CHUNKS) & (sub_idx2 >= 0)
                        p_blocks2 = tl.load(
                            block_tables_ptr
                            + block_table_offset
                            + j
                            + sub_idx2 * 4
                            + page_in_sub,
                            mask=p_valid2,
                            other=0,
                        ).to(tl.int64)
                        p_max2, raw_S_p2, coh_p2, p_off2 = _lod_score_coarse_group(
                            Q,
                            p_blocks2,
                            p_valid2,
                            lod_page_k_ptr,
                            lod_page_coh_ptr,
                            kv_head_idx,
                            offs_d,
                            dim_mask,
                            q_valid_mask,
                            score_scale,
                            stride_lod_page_b,
                            stride_lod_page_h,
                            stride_lod_coh_b,
                            LOD_ROUTING_RMS,
                        )
                    if PAGE_GROUPS >= 4:
                        c_slot3 = 12 + sub_in_grp
                        sub_idx3 = tl.sum(
                            tl.where(
                                offs_t[:, None] == c_slot3[None, :],
                                chosen_c0[:, None],
                                0,
                            ),
                            axis=0,
                        )
                        p_valid3 = (c_slot3 < LOD_TOP_CHUNKS) & (sub_idx3 >= 0)
                        p_blocks3 = tl.load(
                            block_tables_ptr
                            + block_table_offset
                            + j
                            + sub_idx3 * 4
                            + page_in_sub,
                            mask=p_valid3,
                            other=0,
                        ).to(tl.int64)
                        p_max3, raw_S_p3, coh_p3, p_off3 = _lod_score_coarse_group(
                            Q,
                            p_blocks3,
                            p_valid3,
                            lod_page_k_ptr,
                            lod_page_coh_ptr,
                            kv_head_idx,
                            offs_d,
                            dim_mask,
                            q_valid_mask,
                            score_scale,
                            stride_lod_page_b,
                            stride_lod_page_h,
                            stride_lod_coh_b,
                            LOD_ROUTING_RMS,
                        )

                    if PAGE_GROUPS == 1:
                        offs_pg = offs_t
                        p_scores = p_max0
                        p_phys_all = p_blocks0
                    elif PAGE_GROUPS == 2:
                        offs_pg = tl.arange(0, 32)
                        p_scores = tl.trans(tl.join(p_max0, p_max1)).reshape(32)
                        p_phys_all = tl.trans(tl.join(p_blocks0, p_blocks1)).reshape(32)
                    else:
                        offs_pg = tl.arange(0, 64)
                        p_scores_lo = tl.trans(tl.join(p_max0, p_max1)).reshape(32)
                        p_phys_lo = tl.trans(tl.join(p_blocks0, p_blocks1)).reshape(32)
                        if PAGE_GROUPS == 3:
                            p_scores_hi = tl.trans(
                                tl.join(
                                    p_max2, tl.full([16], float("-inf"), tl.float32)
                                )
                            ).reshape(32)
                            p_phys_hi = tl.trans(
                                tl.join(p_blocks2, tl.zeros([16], tl.int64))
                            ).reshape(32)
                        else:
                            p_scores_hi = tl.trans(tl.join(p_max2, p_max3)).reshape(32)
                            p_phys_hi = tl.trans(tl.join(p_blocks2, p_blocks3)).reshape(
                                32
                            )
                        p_scores = tl.trans(tl.join(p_scores_lo, p_scores_hi)).reshape(
                            64
                        )
                        p_phys_all = tl.trans(tl.join(p_phys_lo, p_phys_hi)).reshape(64)

                    opened_pg = tl.full(offs_pg.shape, False, tl.int1)
                    chosen_phys = tl.full(offs_pg.shape, -1, tl.int64)
                    for p_rank in tl.static_range(LOD_TOP_PAGES):
                        best_p_val = tl.max(p_scores, axis=0)
                        has_p = best_p_val > float("-inf")
                        best_p = tl.argmax(p_scores, axis=0)
                        p_scores = tl.where(offs_pg == best_p, float("-inf"), p_scores)
                        opened_pg = opened_pg | ((offs_pg == best_p) & has_p)
                        phys_leaf = tl.sum(
                            tl.where(offs_pg == best_p, p_phys_all, 0), axis=0
                        )
                        chosen_phys = tl.where(
                            (offs_pg == p_rank) & has_p, phys_leaf, chosen_phys
                        )

                    unselected_pg = ~opened_pg
                    unselected_p0 = tl.sum(
                        tl.where(
                            offs_pg[:, None] == offs_t[None, :],
                            unselected_pg[:, None].to(tl.int32),
                            0,
                        ),
                        axis=0,
                    ).to(tl.int1)
                    M, L, acc = _lod_fold_coarse_group(
                        raw_S_p0,
                        coh_p0,
                        p_off0,
                        p_valid0 & unselected_p0,
                        lod_page_v_ptr,
                        Q.dtype,
                        M,
                        L,
                        acc,
                        dim_mask,
                        q_valid_mask,
                        softcap,
                        2.772588722239781,
                        USE_SOFTCAP,
                        LOD_RESIDUAL_MODE,
                        LOD_ROUTING_MODE == 1,
                    )
                    if PAGE_GROUPS >= 2:
                        unselected_p1 = tl.sum(
                            tl.where(
                                offs_pg[:, None] == (16 + offs_t)[None, :],
                                unselected_pg[:, None].to(tl.int32),
                                0,
                            ),
                            axis=0,
                        ).to(tl.int1)
                        M, L, acc = _lod_fold_coarse_group(
                            raw_S_p1,
                            coh_p1,
                            p_off1,
                            p_valid1 & unselected_p1,
                            lod_page_v_ptr,
                            Q.dtype,
                            M,
                            L,
                            acc,
                            dim_mask,
                            q_valid_mask,
                            softcap,
                            2.772588722239781,
                            USE_SOFTCAP,
                            LOD_RESIDUAL_MODE,
                            LOD_ROUTING_MODE == 1,
                        )
                    if PAGE_GROUPS >= 3:
                        unselected_p2 = tl.sum(
                            tl.where(
                                offs_pg[:, None] == (32 + offs_t)[None, :],
                                unselected_pg[:, None].to(tl.int32),
                                0,
                            ),
                            axis=0,
                        ).to(tl.int1)
                        M, L, acc = _lod_fold_coarse_group(
                            raw_S_p2,
                            coh_p2,
                            p_off2,
                            p_valid2 & unselected_p2,
                            lod_page_v_ptr,
                            Q.dtype,
                            M,
                            L,
                            acc,
                            dim_mask,
                            q_valid_mask,
                            softcap,
                            2.772588722239781,
                            USE_SOFTCAP,
                            LOD_RESIDUAL_MODE,
                            LOD_ROUTING_MODE == 1,
                        )
                    if PAGE_GROUPS >= 4:
                        unselected_p3 = tl.sum(
                            tl.where(
                                offs_pg[:, None] == (48 + offs_t)[None, :],
                                unselected_pg[:, None].to(tl.int32),
                                0,
                            ),
                            axis=0,
                        ).to(tl.int1)
                        M, L, acc = _lod_fold_coarse_group(
                            raw_S_p3,
                            coh_p3,
                            p_off3,
                            p_valid3 & unselected_p3,
                            lod_page_v_ptr,
                            Q.dtype,
                            M,
                            L,
                            acc,
                            dim_mask,
                            q_valid_mask,
                            softcap,
                            2.772588722239781,
                            USE_SOFTCAP,
                            LOD_RESIDUAL_MODE,
                            LOD_ROUTING_MODE == 1,
                        )

                    M, L, acc = _lod_open_ranked_leaves(
                        chosen_phys,
                        offs_pg,
                        Q,
                        M,
                        L,
                        acc,
                        key_cache_ptr,
                        value_cache_ptr,
                        kv_head_idx,
                        offs_d,
                        offs_t,
                        dim_mask,
                        q_valid_mask,
                        score_scale,
                        softcap,
                        stride_k_cache_0,
                        stride_k_cache_1,
                        stride_k_cache_2,
                        stride_k_cache_3,
                        stride_v_cache_0,
                        stride_v_cache_1,
                        stride_v_cache_2,
                        stride_v_cache_3,
                        k_scale,
                        v_scale,
                        KV_QUANT_MODE,
                        HEAD_SIZE_PADDED,
                        TILE_SIZE,
                        USE_SOFTCAP,
                        LOD_INT4_LEAVES,
                        LOD_TOP_PAGES,
                    )
                j += LOD_SUPER_TILES
            elif (
                j >= LOD_SINK_TILES
                and ((j - LOD_SINK_TILES) & 15) == 0
                and (j + 16 <= loop_hi)
                and (j + 16 <= lod_local_start)
            ):
                # 2-Tier 16-block Macro-Tile (256 tokens):
                page_blocks = tl.load(
                    block_tables_ptr + block_table_offset + j + offs_t
                ).to(tl.int64)
                p_valid_m = tl.full([16], True, tl.int1)
                p_route_max, raw_S_page, coh_page, p_off = _lod_score_coarse_group(
                    Q,
                    page_blocks,
                    p_valid_m,
                    lod_page_k_ptr,
                    lod_page_coh_ptr,
                    kv_head_idx,
                    offs_d,
                    dim_mask,
                    q_valid_mask,
                    score_scale,
                    stride_lod_page_b,
                    stride_lod_page_h,
                    stride_lod_coh_b,
                    LOD_ROUTING_RMS,
                )
                if LOD_ROUTING_MODE == 1 and seq_use_threshold:
                    r_pm_in = (
                        raw_S_page * inv_q_rms[:, None]
                        if LOD_NORM_ROUTE_Q
                        else raw_S_page
                    )
                    if USE_SOFTCAP:
                        r_pm_in = apply_softcap(r_pm_in, softcap)
                    r_pm = tl.where(
                        q_valid_mask,
                        r_pm_in + 2.772588722239781 - route_lse[:, None],
                        float("-inf"),
                    )
                    if DEBUG_ROUTE_MASS:
                        mass_m2 = tl.sum(
                            tl.where(q_valid_mask, tl.exp(r_pm), 0.0), axis=1
                        )
                        tl.atomic_add(
                            debug_route_mass_ptr + rlse_flat_off,
                            mass_m2,
                            mask=row_valid_r,
                        )
                    p_route_max_thr = tl.max(r_pm, axis=0)
                    if LOD_PAGE_ROUTING_MODE == 1:
                        row_open_m2 = (
                            q_valid_mask & (r_pm > macro2t_cut_log) & (r_pm > -1e30)
                        )
                        any_open_m2 = (p_route_max_thr > macro2t_cut_log) & (
                            p_route_max_thr > -1e30
                        )
                        M, L, acc = _lod_fold_coarse_group_masked(
                            raw_S_page,
                            coh_page,
                            p_off,
                            q_valid_mask & (~row_open_m2),
                            lod_page_v_ptr,
                            Q.dtype,
                            M,
                            L,
                            acc,
                            dim_mask,
                            softcap,
                            2.772588722239781,
                            USE_SOFTCAP,
                            LOD_RESIDUAL_MODE,
                        )
                        sh2t_u32 = tl.full([], 1, dtype=tl.uint32) << offs_t.to(
                            tl.uint32
                        )
                        row_bits_2t = tl.sum(
                            tl.where(row_open_m2, sh2t_u32[None, :], 0), axis=1
                        )
                        leaf_bits_2t = tl.sum(
                            tl.where(any_open_m2, sh2t_u32, 0), axis=0
                        )
                        zero32_2t = tl.full([], 0, dtype=tl.uint32)
                        while leaf_bits_2t != zero32_2t:
                            lsb_2t = leaf_bits_2t & (zero32_2t - leaf_bits_2t)
                            leaf_bits_2t = leaf_bits_2t ^ lsb_2t
                            w2t = lsb_2t.to(tl.int32)
                            leaf_lane_2t = (
                                tl.where((w2t & 0xAAAA) != 0, 1, 0)
                                | tl.where((w2t & 0xCCCC) != 0, 2, 0)
                                | tl.where((w2t & 0xF0F0) != 0, 4, 0)
                                | tl.where((w2t & 0xFF00) != 0, 8, 0)
                            )
                            row_has_2t = (row_bits_2t & lsb_2t[None]) != zero32_2t
                            phys_leaf_2t = tl.load(
                                block_tables_ptr + block_table_offset + j + leaf_lane_2t
                            ).to(tl.int64)
                            M, L, acc = _lod_masked_leaf_block_step(
                                phys_leaf_2t,
                                Q,
                                M,
                                L,
                                acc,
                                key_cache_ptr,
                                value_cache_ptr,
                                kv_head_idx,
                                offs_d,
                                offs_t,
                                dim_mask,
                                q_valid_mask & row_has_2t[:, None],
                                score_scale,
                                softcap,
                                stride_k_cache_0,
                                stride_k_cache_1,
                                stride_k_cache_2,
                                stride_k_cache_3,
                                stride_v_cache_0,
                                stride_v_cache_1,
                                stride_v_cache_2,
                                stride_v_cache_3,
                                k_scale,
                                v_scale,
                                KV_QUANT_MODE,
                                HEAD_SIZE_PADDED,
                                TILE_SIZE,
                                USE_SOFTCAP,
                                LOD_INT4_LEAVES,
                            )
                        need_ranked_m2 = tl.full([], 0, dtype=tl.int1)
                    else:
                        p_route_max = p_route_max_thr
                        need_ranked_m2 = tl.full([], 1, dtype=tl.int1)
                else:
                    need_ranked_m2 = tl.full([], 1, dtype=tl.int1)

                if LOD_ROUTING_MODE == 0 or need_ranked_m2:
                    is_opened_p = tl.full([16], False, tl.int1)
                    chosen_phys_m = tl.full([16], -1, tl.int64)
                    p_scores_m = p_route_max
                    for pm_rank in tl.static_range(LOD_MACRO_PAGES):
                        best_pm_val = tl.max(p_scores_m, axis=0)
                        if LOD_ROUTING_MODE == 1:
                            has_pm = tl.where(
                                seq_use_threshold,
                                (best_pm_val > macro2t_cut_log) & (best_pm_val > -1e30),
                                best_pm_val > float("-inf"),
                            )
                        else:
                            has_pm = best_pm_val > float("-inf")
                        best_pm = tl.argmax(p_scores_m, axis=0)
                        p_scores_m = tl.where(
                            offs_t == best_pm, float("-inf"), p_scores_m
                        )
                        is_opened_p = is_opened_p | ((offs_t == best_pm) & has_pm)
                        phys_leaf_m = tl.sum(
                            tl.where(offs_t == best_pm, page_blocks, 0), axis=0
                        )
                        chosen_phys_m = tl.where(
                            (offs_t == pm_rank) & has_pm, phys_leaf_m, chosen_phys_m
                        )
                    M, L, acc = _lod_fold_coarse_group(
                        raw_S_page,
                        coh_page,
                        p_off,
                        ~is_opened_p,
                        lod_page_v_ptr,
                        Q.dtype,
                        M,
                        L,
                        acc,
                        dim_mask,
                        q_valid_mask,
                        softcap,
                        2.772588722239781,
                        USE_SOFTCAP,
                        LOD_RESIDUAL_MODE,
                        LOD_ROUTING_MODE == 1,
                    )
                    M, L, acc = _lod_open_ranked_leaves(
                        chosen_phys_m,
                        offs_t,
                        Q,
                        M,
                        L,
                        acc,
                        key_cache_ptr,
                        value_cache_ptr,
                        kv_head_idx,
                        offs_d,
                        offs_t,
                        dim_mask,
                        q_valid_mask,
                        score_scale,
                        softcap,
                        stride_k_cache_0,
                        stride_k_cache_1,
                        stride_k_cache_2,
                        stride_k_cache_3,
                        stride_v_cache_0,
                        stride_v_cache_1,
                        stride_v_cache_2,
                        stride_v_cache_3,
                        k_scale,
                        v_scale,
                        KV_QUANT_MODE,
                        HEAD_SIZE_PADDED,
                        TILE_SIZE,
                        USE_SOFTCAP,
                        LOD_INT4_LEAVES,
                        LOD_MACRO_PAGES,
                    )
                j += 16
            else:
                seq_offset = j * TILE_SIZE + offs_t
                tile_mask = seq_offset < max_seq_prefix_len
                physical_block_idx = tl.load(
                    block_tables_ptr + block_table_offset + seq_offset // BLOCK_SIZE
                ).to(tl.int64)
                v_offset = (
                    physical_block_idx[:, None] * stride_v_cache_0
                    + kv_head_idx * stride_v_cache_2
                    + offs_d[None, :] * stride_v_cache_3
                    + (seq_offset % BLOCK_SIZE)[:, None] * stride_v_cache_1
                )
                k_offset = (
                    physical_block_idx[None, :] * stride_k_cache_0
                    + kv_head_idx * stride_k_cache_2
                    + offs_d[:, None] * stride_k_cache_3
                    + (seq_offset % BLOCK_SIZE)[None, :] * stride_k_cache_1
                )
                K_load = tl.load(
                    key_cache_ptr + k_offset,
                    mask=dim_mask[:, None] & tile_mask[None, :],
                    other=0.0,
                )
                V_load = tl.load(
                    value_cache_ptr + v_offset,
                    mask=dim_mask[None, :] & tile_mask[:, None],
                    other=0.0,
                )
                K = _cast_kv_tile(K_load, Q, k_scale, KV_QUANT_MODE)
                V = _cast_kv_tile(V_load, Q, v_scale, KV_QUANT_MODE)
                query_abs_pos = context_len + query_pos[:, None]
                seq_mask = compute_kv_seq_mask(
                    query_abs_pos,
                    seq_offset,
                    seq_idx,
                    seq_len,
                    mm_prefix_range_ptr,
                    SLIDING_WINDOW,
                    USE_MM_PREFIX,
                    MAX_MM_RANGES,
                    USE_CAUSAL,
                    USE_PER_SEQ_CAUSAL,
                    per_seq_causal_ptr,
                    rswa_prefix_lens_ptr,
                    R_SWA_WINDOW,
                    USE_R_SWA,
                    CHUNK_LOOKBACK,
                    CHUNK_SIZE,
                    MM_PREFIX_CLAMP_SW,
                )
                S = score_scale * tl.dot(Q, K)
                if USE_SOFTCAP:
                    S = apply_softcap(S, softcap)
                S = tl.where(q_valid_mask & seq_mask, S, float("-inf"))
                M, L, P, alpha = softmax_step(S, M, L)
                acc = acc * alpha[:, None] + tl.dot(P.to(V.dtype), V)
                j += 1
    else:
        for j in range(loop_lo, loop_hi):
            seq_offset = j * TILE_SIZE + offs_t
            tile_mask = seq_offset < max_seq_prefix_len

            physical_block_idx = tl.load(
                block_tables_ptr + block_table_offset + seq_offset // BLOCK_SIZE
            ).to(tl.int64)

            if USE_TD:
                # All TILE_SIZE slots within a single KV tile map to one
                # physical block (guaranteed by ``BLOCK_SIZE % TILE_SIZE == 0``
                # from the static_assert above), so load the block index as
                # a scalar instead of a broadcast reduction.
                offset_in_block = (j * TILE_SIZE) % BLOCK_SIZE
                physical_block_scalar = tl.load(
                    block_tables_ptr
                    + block_table_offset
                    + (j * TILE_SIZE) // BLOCK_SIZE
                ).to(tl.int64)
                # K : (HEAD_SIZE, TILE_SIZE)
                K_load = _load_kv_tile_td(
                    key_cache_ptr,
                    physical_block_scalar,
                    kv_head_idx,
                    offset_in_block,
                    stride_k_cache_0,
                    stride_k_cache_1,
                    stride_k_cache_2,
                    stride_k_cache_3,
                    BLOCK_SIZE,
                    TILE_SIZE,
                    HEAD_SIZE,
                    HEAD_SIZE_PADDED,
                ).T
                # V : (TILE_SIZE, HEAD_SIZE)
                V_load = _load_kv_tile_td(
                    value_cache_ptr,
                    physical_block_scalar,
                    kv_head_idx,
                    offset_in_block,
                    stride_v_cache_0,
                    stride_v_cache_1,
                    stride_v_cache_2,
                    stride_v_cache_3,
                    BLOCK_SIZE,
                    TILE_SIZE,
                    HEAD_SIZE,
                    HEAD_SIZE_PADDED,
                )
            else:
                v_offset = (
                    physical_block_idx[:, None] * stride_v_cache_0
                    + kv_head_idx * stride_v_cache_2
                    + offs_d[None, :] * stride_v_cache_3
                    + (seq_offset % BLOCK_SIZE)[:, None] * stride_v_cache_1
                )
                k_offset = (
                    physical_block_idx[None, :] * stride_k_cache_0
                    + kv_head_idx * stride_k_cache_2
                    + offs_d[:, None] * stride_k_cache_3
                    + (seq_offset % BLOCK_SIZE)[None, :] * stride_k_cache_1
                )
                # K : (HEAD_SIZE, TILE_SIZE)
                K_load = tl.load(
                    key_cache_ptr + k_offset,
                    mask=dim_mask[:, None] & tile_mask[None, :],
                    other=0.0,
                )
                # V : (TILE_SIZE, HEAD_SIZE)
                V_load = tl.load(
                    value_cache_ptr + v_offset,
                    mask=dim_mask[None, :] & tile_mask[:, None],
                    other=0.0,
                )
            K = _cast_kv_tile(K_load, Q, k_scale, KV_QUANT_MODE)
            V = _cast_kv_tile(V_load, Q, v_scale, KV_QUANT_MODE)

            # Per-(token, head) scales for INT8 / FP8 per-token-head modes.
            if USE_PER_TOKEN_HEAD_SCALES:
                scale_idx = (
                    physical_block_idx * stride_ks_blk
                    + (seq_offset % BLOCK_SIZE) * stride_ks_slot
                    + kv_head_idx * stride_ks_head
                )
                k_token_head_scales = tl.load(
                    k_scale_cache_ptr + scale_idx, mask=tile_mask, other=1.0
                )
                v_scale_idx = (
                    physical_block_idx * stride_vs_blk
                    + (seq_offset % BLOCK_SIZE) * stride_vs_slot
                    + kv_head_idx * stride_vs_head
                )
                v_token_head_scales = tl.load(
                    v_scale_cache_ptr + v_scale_idx, mask=tile_mask, other=1.0
                )

            query_abs_pos = context_len + query_pos[:, None]
            seq_mask = compute_kv_seq_mask(
                query_abs_pos,
                seq_offset,
                seq_idx,
                seq_len,
                mm_prefix_range_ptr,
                SLIDING_WINDOW,
                USE_MM_PREFIX,
                MAX_MM_RANGES,
                USE_CAUSAL,
                USE_PER_SEQ_CAUSAL,
                per_seq_causal_ptr,
                rswa_prefix_lens_ptr,
                R_SWA_WINDOW,
                USE_R_SWA,
                CHUNK_LOOKBACK,
                CHUNK_SIZE,
                MM_PREFIX_CLAMP_SW,
            )

            # S : (BLOCK_M, TILE_SIZE)
            S = tl.zeros(shape=(BLOCK_M, TILE_SIZE), dtype=tl.float32)
            if USE_PER_TOKEN_HEAD_SCALES:
                # Per-token-head quant: fuse softmax_scale with per-head k_scale
                # to avoid a separate BLOCK_M × TILE_SIZE multiply on S.
                S += tl.dot(Q, K) * (score_scale * k_token_head_scales[None, :])
            else:
                S += score_scale * tl.dot(Q, K)

            if USE_SOFTCAP:
                S = apply_softcap(S, softcap)

            S = tl.where(
                query_mask_1[:, None] & query_mask_0[:, None] & seq_mask,
                S,
                float("-inf"),
            )

            if USE_ALIBI_SLOPES:
                S = apply_alibi_to_score(
                    S, alibi_slope, seq_offset, context_len, query_pos, USE_ALIBI_SQRT
                )

            if USE_QQ_BIAS:
                S += load_qq_bias_tile(
                    qq_bias_row_ptrs, seq_offset, context_len, qq_bias_stride_0
                )

            M, L, P, alpha = softmax_step(S, M, L)
            acc = acc * alpha[:, None]

            if SLIDING_WINDOW:
                qpos_lo = q_block_local_idx * BLOCK_Q
                dist = context_len + qpos_lo - seq_offset[:, None]
                if USE_PER_SEQ_CAUSAL:
                    is_causal_seq = tl.load(per_seq_causal_ptr + seq_idx)
                    sw_mask_v = tl.where(
                        is_causal_seq,
                        dist < SLIDING_WINDOW,
                        (dist < SLIDING_WINDOW) & (dist > -SLIDING_WINDOW),
                    )
                elif USE_CAUSAL:
                    sw_mask_v = dist < SLIDING_WINDOW
                else:
                    sw_mask_v = (dist < SLIDING_WINDOW) & (dist > -SLIDING_WINDOW)
                V = tl.where(sw_mask_v, V, 0.0)
            if USE_PER_TOKEN_HEAD_SCALES:
                # Per-token-head quant: apply v_scale to P instead of V.
                P_v = (P * v_token_head_scales[None, :]).to(V.dtype)
                acc += tl.dot(P_v, V)
            else:
                acc += tl.dot(P.to(V.dtype), V)

    # ---- Epilogue ---------------------------------------------------------
    if IS_3D:
        if USE_FP8_Q_DESCALE:
            acc *= value_scale
        # Store per-segment partials; finalized by ``reduce_segments``.
        if USE_TD_QO:
            # 3D target: segm_output[token, head, segm_idx, :].  Advance
            # the base to the correct (token-start, head-start, segm)
            # slice; strides step between tokens / heads of the flattened
            # (T, H, SEGS, PAD) layout.
            segm_base = (
                segm_output_ptr
                + (cur_batch_in_all_start_index + q_block_local_idx * BLOCK_Q).to(
                    tl.int64
                )
                * (num_query_heads * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED)
                + (kv_head_idx * num_queries_per_kv)
                * (NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED)
                + segm_idx * HEAD_SIZE_PADDED
            )
            _store_output_td(
                segm_base,
                acc,
                q_block_local_len,
                num_query_heads * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED,
                NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED,
                num_queries_per_kv,
                BLOCK_Q,
                HEAD_SIZE,
                HEAD_SIZE_PADDED,
            )
        else:
            segm_output_offset = (
                query_offset_0[:, None].to(tl.int64)
                * (num_query_heads * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED)
                + query_offset_1[:, None] * (NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED)
                + segm_idx * HEAD_SIZE_PADDED
                + tl.arange(0, HEAD_SIZE_PADDED)[None, :]
            )
            tl.store(
                segm_output_ptr + segm_output_offset,
                acc,
                mask=dim_mask[None, :] & query_mask_0[:, None] & query_mask_1[:, None],
            )
        store_segm_reduce_scalars(
            segm_max_ptr,
            segm_expsum_ptr,
            query_offset_0,
            query_offset_1,
            segm_idx,
            M,
            tl.where(float("-inf") < M, L, 0.0) if LOD_ROUTING_MODE == 1 else L,
            query_mask_0,
            query_mask_1,
            num_query_heads,
            NUM_SEGMENTS_PER_SEQ,
        )
    else:
        acc = tl.where(L[:, None] == 0.0, 0.0, acc / L[:, None])
        if USE_FP8_Q_DESCALE:
            acc *= value_scale
        if USE_PER_GROUP_FP8:
            NUM_GROUPS_PER_HEAD: tl.constexpr = HEAD_SIZE_PADDED // 128
            acc_bf16 = acc.to(tl.bfloat16).to(tl.float32)
            acc_3d = tl.reshape(acc_bf16, [BLOCK_M, NUM_GROUPS_PER_HEAD, 128])
            absmax = tl.max(tl.abs(acc_3d), axis=2)
            scale_out = tl.maximum(absmax, 1e-10) / FP8_MAX
            q_3d = tl.clamp(acc_3d / scale_out[:, :, None], FP8_MIN, FP8_MAX).to(
                output_ptr.dtype.element_ty
            )
            acc = tl.reshape(q_3d, [BLOCK_M, HEAD_SIZE_PADDED])
            offs_g = tl.arange(0, NUM_GROUPS_PER_HEAD)
            scale_offset = (
                query_offset_0[:, None] * (num_query_heads * NUM_GROUPS_PER_HEAD)
                + query_offset_1[:, None] * NUM_GROUPS_PER_HEAD
                + offs_g[None, :]
            )
            tl.store(
                output_block_scale_ptr + scale_offset,
                scale_out,
                mask=query_mask_0[:, None] & query_mask_1[:, None],
            )
        elif USE_FP8:
            acc = acc * tl.load(out_scale)
            acc = tl.clamp(acc, FP8_MIN, FP8_MAX)
        if USE_TD_QO:
            # 2D target: flat output[token, head, :].  Strides come
            # straight from the caller (``output_stride_0`` per token,
            # ``output_stride_1`` per head).
            output_base = (
                output_ptr
                + (cur_batch_in_all_start_index + q_block_local_idx * BLOCK_Q)
                * output_stride_0
                + (kv_head_idx * num_queries_per_kv) * output_stride_1
            )
            _store_output_td(
                output_base,
                acc,
                q_block_local_len,
                output_stride_0,
                output_stride_1,
                num_queries_per_kv,
                BLOCK_Q,
                HEAD_SIZE,
                HEAD_SIZE_PADDED,
            )
        else:
            output_offset = (
                query_offset_0[:, None] * output_stride_0
                + query_offset_1[:, None] * output_stride_1
                + offs_d[None, :]
            )
            tl.store(
                output_ptr + output_offset,
                acc,
                mask=dim_mask[None, :] & query_mask_0[:, None] & query_mask_1[:, None],
            )


@triton.jit
def reduce_segments(
    output_ptr,  # [num_tokens, num_query_heads, head_size]
    segm_output_ptr,
    # [num_tokens, num_query_heads, max_num_segments, head_size]
    segm_max_ptr,  # [num_tokens, num_query_heads, max_num_segments]
    segm_expsum_ptr,  # [num_tokens, num_query_heads, max_num_segments]
    seq_lens_ptr,  # [num_seqs]
    num_seqs,  # int
    num_query_heads: tl.constexpr,  # int
    out_scale_inv,  # float32
    output_stride_0: tl.int64,  # int
    output_stride_1: tl.int64,  # int, should be equal to head_size
    block_table_stride: tl.int64,  # int
    TILE_SIZE: tl.constexpr,  # int
    HEAD_SIZE: tl.constexpr,  # int, must be power of 2
    HEAD_SIZE_PADDED: tl.constexpr,  # int, must be power of 2
    query_start_len_ptr,  # [num_seqs+1]
    BLOCK_Q: tl.constexpr,  # int
    NUM_SEGMENTS_PER_SEQ: tl.constexpr,  # int
    USE_FP8: tl.constexpr,  # bool
    FP8_MIN: tl.constexpr = -448.0,
    FP8_MAX: tl.constexpr = 448.0,
    output_block_scale_ptr=None,
    USE_PER_GROUP_FP8: tl.constexpr = False,
    MIN_TILES_PER_SEGMENT: tl.constexpr = 1,
    SLIDING_WINDOW: tl.constexpr = 0,
    USE_SW_3D_WINDOW: tl.constexpr = False,
    USE_LOD: tl.constexpr = False,
    LOD_LEVELS: tl.constexpr = 0,
    LOD_WINDOW_CHUNKS: tl.constexpr = 16,
    LOD_SINK_TILES: tl.constexpr = 16,
    LOD_LOCAL_TILES: tl.constexpr = 64,
    LOD_MIN_ACTIVE_TILES: tl.constexpr = 256,
    LOD_EXACT_STEP: tl.constexpr = 8,
    LOD_SINK_SEGS: tl.constexpr = 2,
    LOD_EXACT_SEGS: tl.constexpr = 10,
    LOD_ALLOW_2TIER_MID: tl.constexpr = True,
):
    query_token_idx = tl.program_id(0)
    query_head_idx = tl.program_id(1)

    seq_idx = find_seq_idx(
        query_start_len_ptr, query_token_idx, num_seqs, BLOCK_Q, False
    )

    # sequence len for this particular sequence
    seq_len = tl.load(seq_lens_ptr + seq_idx)

    # number of segments for this particular sequence
    num_segments = NUM_SEGMENTS_PER_SEQ
    total_seq_tiles = cdiv_fn(seq_len, TILE_SIZE)
    if USE_SW_3D_WINDOW and SLIDING_WINDOW > 0:
        cur_batch_query_len = tl.load(query_start_len_ptr + seq_idx + 1) - tl.load(
            query_start_len_ptr + seq_idx
        )
        sw_base_tile = tl.maximum(
            0, (seq_len - cur_batch_query_len - SLIDING_WINDOW + 1) // TILE_SIZE
        )
    else:
        sw_base_tile = 0
    active_tiles = total_seq_tiles - sw_base_tile
    if USE_LOD and NUM_SEGMENTS_PER_SEQ >= 16 and active_tiles > LOD_MIN_ACTIVE_TILES:
        _, _, _, _, act_num_segments = _lod_3d_partition(
            active_tiles,
            NUM_SEGMENTS_PER_SEQ,
            LOD_LEVELS,
            LOD_WINDOW_CHUNKS,
            LOD_SINK_TILES,
            LOD_LOCAL_TILES,
            LOD_EXACT_STEP,
            LOD_SINK_SEGS,
            LOD_EXACT_SEGS,
            LOD_ALLOW_2TIER_MID,
        )
    else:
        tiles_per_segment = tl.maximum(
            cdiv_fn(active_tiles, num_segments), MIN_TILES_PER_SEGMENT
        )
        act_num_segments = cdiv_fn(active_tiles, tiles_per_segment)
    segm_mask = tl.arange(0, NUM_SEGMENTS_PER_SEQ) < tl.full(
        [NUM_SEGMENTS_PER_SEQ], act_num_segments, dtype=tl.int32
    )
    dim_mask = tl.where(tl.arange(0, HEAD_SIZE_PADDED) < HEAD_SIZE, 1, 0).to(tl.int1)

    # load segment exp sums first so causally empty segments (expsum == 0)
    # do not pollute overall_max or produce exp(-inf - -inf) NaNs.
    segm_base_scalar = (
        query_token_idx.to(tl.int64) * (num_query_heads * NUM_SEGMENTS_PER_SEQ)
        + query_head_idx * NUM_SEGMENTS_PER_SEQ
    )
    segm_offset = segm_base_scalar + tl.arange(0, NUM_SEGMENTS_PER_SEQ)
    segm_expsum = tl.load(segm_expsum_ptr + segm_offset, mask=segm_mask, other=0.0)
    segm_max = tl.load(segm_max_ptr + segm_offset, mask=segm_mask, other=float("-inf"))
    valid_segm_mask = segm_mask & (segm_expsum > 0.0) & (segm_max > float("-inf"))
    segm_max = tl.where(valid_segm_mask, segm_max, float("-inf"))
    overall_max = tl.max(segm_max)
    overall_max = tl.where(overall_max > float("-inf"), overall_max, 0.0)

    segm_scale = tl.where(valid_segm_mask, tl.exp(segm_max - overall_max), 0.0)
    segm_expsum = segm_expsum * segm_scale
    overall_expsum = tl.sum(segm_expsum)

    if NUM_SEGMENTS_PER_SEQ <= 32:
        # load, rescale, and add segment attention outputs
        segm_output_offset = (
            query_token_idx.to(tl.int64)
            * (num_query_heads * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED)
            + query_head_idx * (NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED)
            + tl.arange(0, NUM_SEGMENTS_PER_SEQ)[:, None] * HEAD_SIZE_PADDED
            + tl.arange(0, HEAD_SIZE_PADDED)[None, :]
        )
        segm_output = tl.load(
            segm_output_ptr + segm_output_offset,
            mask=valid_segm_mask[:, None] & dim_mask[None, :],
            other=0.0,
        )
        segm_output *= segm_scale[:, None]
        acc_sum = tl.sum(segm_output, axis=0)
    else:
        acc_sum = tl.zeros([HEAD_SIZE_PADDED], dtype=tl.float32)
        segm_out_base = (
            segm_output_ptr
            + query_token_idx.to(tl.int64)
            * (num_query_heads * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED)
            + query_head_idx * (NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED)
        )
        offs_d = tl.arange(0, HEAD_SIZE_PADDED)
        for seg_start in range(0, act_num_segments, 32):
            seg_offs = seg_start + tl.arange(0, 32)
            chunk_mask = seg_offs < act_num_segments
            chunk_expsum = tl.load(
                segm_expsum_ptr + segm_base_scalar + seg_offs,
                mask=chunk_mask,
                other=0.0,
            )
            valid_chunk = chunk_mask & (chunk_expsum > 0.0)
            chunk_max = tl.load(
                segm_max_ptr + segm_base_scalar + seg_offs,
                mask=valid_chunk,
                other=float("-inf"),
            )
            chunk_scale = tl.where(valid_chunk, tl.exp(chunk_max - overall_max), 0.0)
            chunk_out = tl.load(
                segm_out_base + seg_offs[:, None] * HEAD_SIZE_PADDED + offs_d[None, :],
                mask=valid_chunk[:, None] & dim_mask[None, :],
                other=0.0,
            )
            acc_sum += tl.sum(chunk_out * chunk_scale[:, None], axis=0)

    # safely divide by overall_expsum, returning 0.0 if overall_expsum is 0
    acc = tl.where(overall_expsum == 0.0, 0.0, acc_sum / overall_expsum)

    if USE_PER_GROUP_FP8:
        NUM_GROUPS_PER_HEAD: tl.constexpr = HEAD_SIZE_PADDED // 128
        acc_bf16 = acc.to(tl.bfloat16).to(tl.float32)
        acc_2d = tl.reshape(acc_bf16, [NUM_GROUPS_PER_HEAD, 128])
        absmax = tl.max(tl.abs(acc_2d), axis=1)
        scale_out = tl.maximum(absmax, 1e-10) / FP8_MAX
        q_2d = tl.clamp(acc_2d / scale_out[:, None], FP8_MIN, FP8_MAX).to(
            output_ptr.dtype.element_ty
        )
        acc = tl.reshape(q_2d, [HEAD_SIZE_PADDED])
        scale_offset = (
            query_token_idx * (num_query_heads * NUM_GROUPS_PER_HEAD)
            + query_head_idx * NUM_GROUPS_PER_HEAD
            + tl.arange(0, NUM_GROUPS_PER_HEAD)
        )
        tl.store(output_block_scale_ptr + scale_offset, scale_out)
    elif USE_FP8:
        acc = acc * tl.load(out_scale_inv)
        acc = tl.clamp(acc, FP8_MIN, FP8_MAX)

    # write result
    output_offset = (
        query_token_idx * output_stride_0
        + query_head_idx * output_stride_1
        + tl.arange(0, HEAD_SIZE_PADDED)
    )
    tl.store(output_ptr + output_offset, acc, mask=dim_mask)


@triton.jit
def _publish_page_centroids_kernel(
    kv_cache_ptr,
    slot_mapping_ptr,
    page_k_ptr,
    page_v_ptr,
    page_coh_ptr,
    stride_kv_b: tl.int64,
    stride_kv_h: tl.int64,
    stride_kv_s: tl.int64,
    stride_page_b: tl.int64,
    stride_page_h: tl.int64,
    stride_coh_b: tl.int64,
    num_slot_tokens: tl.int32,
    num_blocks: tl.int32,
    HEAD_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    k_scale: tl.constexpr = 1.0,
    v_scale: tl.constexpr = 1.0,
    RMS_CLAMP: tl.constexpr = 2.5,
):
    """Maintain 16-token Tier-2 page centroids (`page_k_mean`, `page_v_mean`) and
    coherence routing scale (`page_coh`) indexed directly by physical `block_idx`
    in vLLM's `BlockPool`. One program per slot token; sub-chunk centroids are
    maintained by a separate, ordered launch of
    `_publish_subchunks_kernel`.
    """
    slot_group = tl.program_id(0).to(tl.int64)
    kv_head = tl.program_id(1).to(tl.int64)
    HALF_D: tl.constexpr = HEAD_DIM // 2
    offs_h = tl.arange(0, HALF_D)
    inv_d = 1.0 / HEAD_DIM

    # One program per token covers arbitrary request boundaries in a flattened
    # batch. Only the first token of each contiguous physical-block run writes.
    tok_start = slot_group
    if tok_start >= num_slot_tokens:
        return
    slot_val = tl.load(slot_mapping_ptr + tok_start).to(tl.int64)
    blk = slot_val // BLOCK_SIZE
    if slot_val < 0 or blk >= num_blocks:
        return
    previous_slot = tl.load(
        slot_mapping_ptr + tok_start - 1, mask=tok_start > 0, other=-1
    ).to(tl.int64)
    if previous_slot >= 0 and blk == previous_slot // BLOCK_SIZE:
        return

    offs_s = tl.arange(0, BLOCK_SIZE)
    inv_bs = 1.0 / BLOCK_SIZE

    kv_base = (
        kv_cache_ptr
        + blk * stride_kv_b
        + kv_head * stride_kv_h
        + offs_s[:, None] * stride_kv_s
    )
    page_base = blk * stride_page_b + kv_head * stride_page_h

    K0 = tl.load(kv_base + offs_h[None, :]).to(tl.float32) * k_scale
    K1 = tl.load(kv_base + HALF_D + offs_h[None, :]).to(tl.float32) * k_scale
    k_mean0 = tl.sum(K0, axis=0) * inv_bs
    k_mean1 = tl.sum(K1, axis=0) * inv_bs
    tok_sq = tl.sum(K0 * K0, axis=1) + tl.sum(K1 * K1, axis=1)
    tok_rms = tl.sqrt(tok_sq * inv_d + 1e-12)
    mean_rms = tl.sum(tok_rms, axis=0) * inv_bs
    cent_sq = tl.sum(k_mean0 * k_mean0, axis=0) + tl.sum(k_mean1 * k_mean1, axis=0)
    cent_rms = tl.sqrt(cent_sq * inv_d + 1e-12)
    coh = tl.maximum(mean_rms / cent_rms, 1.0)
    if RMS_CLAMP > 0:
        coh = tl.minimum(coh, RMS_CLAMP)
    tl.store(page_k_ptr + page_base + offs_h, k_mean0.to(tl.bfloat16))
    tl.store(page_k_ptr + page_base + HALF_D + offs_h, k_mean1.to(tl.bfloat16))
    tl.store(page_coh_ptr + blk * stride_coh_b + kv_head, coh)

    V0 = tl.load(kv_base + HEAD_DIM + offs_h[None, :]).to(tl.float32) * v_scale
    V1 = tl.load(kv_base + HEAD_DIM + HALF_D + offs_h[None, :]).to(tl.float32) * v_scale
    v_mean0 = tl.sum(V0, axis=0) * inv_bs
    v_mean1 = tl.sum(V1, axis=0) * inv_bs
    tl.store(page_v_ptr + page_base + offs_h, v_mean0.to(tl.bfloat16))
    tl.store(page_v_ptr + page_base + HALF_D + offs_h, v_mean1.to(tl.bfloat16))


@triton.jit
def _publish_subchunks_kernel(
    block_tables_ptr,
    seq_lens_ptr,
    page_k_ptr,
    page_v_ptr,
    page_coh_ptr,
    chunk_k_ptr,
    chunk_v_ptr,
    chunk_coh_ptr,
    block_table_stride: tl.int64,
    stride_page_b: tl.int64,
    stride_page_h: tl.int64,
    stride_coh_b: tl.int64,
    num_blocks: tl.int32,
    HEAD_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    TAIL_ONLY: tl.constexpr,
    RMS_CLAMP: tl.constexpr = 2.5,
):
    """Maintain 64-token (4-page) Tier-1 sub-chunk centroids (`chunk_k_mean`,
    `chunk_v_mean`, `chunk_coh`) keyed by the sub-chunk's last physical block
    `leader_blk = block_table[seq_idx, 4 * subchunk_idx + 3]`.
    """
    seq_idx = tl.program_id(0).to(tl.int64)
    rel_idx = tl.program_id(1).to(tl.int64)
    kv_head = tl.program_id(2).to(tl.int64)

    seq_len = tl.load(seq_lens_ptr + seq_idx).to(tl.int32)
    total_pages = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    total_subchunks = total_pages // 4
    if TAIL_ONLY:
        subchunk_idx = total_subchunks - 1 - rel_idx
    else:
        subchunk_idx = rel_idx
    if subchunk_idx < 0 or (subchunk_idx * 4 + 3) >= total_pages:
        return

    base_page = subchunk_idx * 4
    offs_4 = tl.arange(0, 4)
    offs_d = tl.arange(0, HEAD_DIM)
    phys_4 = tl.load(
        block_tables_ptr + seq_idx * block_table_stride + base_page + offs_4
    ).to(tl.int64)
    leader_blk = tl.load(
        # The final block identifies the entire cached four-block prefix;
        # the first block can be shared by requests with different suffixes.
        block_tables_ptr + seq_idx * block_table_stride + base_page + 3
    ).to(tl.int64)
    if leader_blk < 0 or leader_blk >= num_blocks:
        return

    p_off = phys_4[:, None] * stride_page_b + kv_head * stride_page_h + offs_d[None, :]
    k_4 = tl.load(page_k_ptr + p_off).to(tl.float32)
    v_4 = tl.load(page_v_ptr + p_off).to(tl.float32)
    coh_4 = tl.load(page_coh_ptr + phys_4 * stride_coh_b + kv_head).to(tl.float32)

    k_c = tl.sum(k_4, axis=0) * 0.25
    v_c = tl.sum(v_4, axis=0) * 0.25
    inv_d = 1.0 / HEAD_DIM
    p_rms = tl.sqrt(tl.sum(k_4 * k_4, axis=1) * inv_d + 1e-12) * coh_4
    mean_p_rms = tl.sum(p_rms, axis=0) * 0.25
    c_rms = tl.sqrt(tl.sum(k_c * k_c, axis=0) * inv_d + 1e-12)
    c_coh = tl.maximum(mean_p_rms / c_rms, 1.0)
    if RMS_CLAMP > 0:
        c_coh = tl.minimum(c_coh, RMS_CLAMP)

    c_off = leader_blk * stride_page_b + kv_head * stride_page_h + offs_d
    tl.store(chunk_k_ptr + c_off, k_c.to(tl.bfloat16))
    tl.store(chunk_v_ptr + c_off, v_c.to(tl.bfloat16))
    tl.store(chunk_coh_ptr + leader_blk * stride_coh_b + kv_head, c_coh)


@triton.jit
def _publish_tail_fused_kernel(
    kv_cache_ptr,
    block_tables_ptr,
    seq_lens_ptr,
    page_k_ptr,
    page_v_ptr,
    page_coh_ptr,
    chunk_k_ptr,
    chunk_v_ptr,
    chunk_coh_ptr,
    stride_kv_b: tl.int64,
    stride_kv_h: tl.int64,
    stride_kv_s: tl.int64,
    block_table_stride: tl.int64,
    stride_page_b: tl.int64,
    stride_page_h: tl.int64,
    stride_coh_b: tl.int64,
    num_blocks: tl.int32,
    HEAD_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    LEVELS: tl.constexpr,
    k_scale: tl.constexpr = 1.0,
    v_scale: tl.constexpr = 1.0,
    RMS_CLAMP: tl.constexpr = 2.5,
):
    """Single-launch decode/spec-verify tail centroid maintenance:
    - Uses `HALF_D = 256` vectorization across both page and subchunk branches
      to halve VGPR pressure.
    - Publishes tail pages and completed subchunks across all context lengths
      without short-context early returns.
    """
    seq_idx = tl.program_id(0).to(tl.int64)
    rel_idx = tl.program_id(1).to(tl.int64)
    kv_head = tl.program_id(2).to(tl.int64)

    seq_len = tl.load(seq_lens_ptr + seq_idx).to(tl.int32)
    total_pages = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    HALF_D: tl.constexpr = HEAD_DIM // 2
    offs_h = tl.arange(0, HALF_D)
    offs_s = tl.arange(0, BLOCK_SIZE)
    inv_d = 1.0 / HEAD_DIM
    inv_bs = 1.0 / BLOCK_SIZE

    if rel_idx < 2:
        page_idx = total_pages - 1 - rel_idx
        if page_idx < 0:
            return
        blk = tl.load(block_tables_ptr + seq_idx * block_table_stride + page_idx).to(
            tl.int64
        )
        if blk < 0 or blk >= num_blocks:
            return
        kv_base = (
            kv_cache_ptr
            + blk * stride_kv_b
            + kv_head * stride_kv_h
            + offs_s[:, None] * stride_kv_s
        )
        page_base = blk * stride_page_b + kv_head * stride_page_h
        K0 = tl.load(kv_base + offs_h[None, :]).to(tl.float32) * k_scale
        K1 = tl.load(kv_base + HALF_D + offs_h[None, :]).to(tl.float32) * k_scale
        k_mean0 = tl.sum(K0, axis=0) * inv_bs
        k_mean1 = tl.sum(K1, axis=0) * inv_bs
        tok_sq = tl.sum(K0 * K0, axis=1) + tl.sum(K1 * K1, axis=1)
        tok_rms = tl.sqrt(tok_sq * inv_d + 1e-12)
        mean_rms = tl.sum(tok_rms, axis=0) * inv_bs
        cent_sq = tl.sum(k_mean0 * k_mean0, axis=0) + tl.sum(k_mean1 * k_mean1, axis=0)
        cent_rms = tl.sqrt(cent_sq * inv_d + 1e-12)
        coh = tl.maximum(mean_rms / cent_rms, 1.0)
        if RMS_CLAMP > 0:
            coh = tl.minimum(coh, RMS_CLAMP)
        tl.store(page_k_ptr + page_base + offs_h, k_mean0.to(tl.bfloat16))
        tl.store(page_k_ptr + page_base + HALF_D + offs_h, k_mean1.to(tl.bfloat16))
        tl.store(page_coh_ptr + blk * stride_coh_b + kv_head, coh)

        V0 = tl.load(kv_base + HEAD_DIM + offs_h[None, :]).to(tl.float32) * v_scale
        V1 = (
            tl.load(kv_base + HEAD_DIM + HALF_D + offs_h[None, :]).to(tl.float32)
            * v_scale
        )
        v_mean0 = tl.sum(V0, axis=0) * inv_bs
        v_mean1 = tl.sum(V1, axis=0) * inv_bs
        tl.store(page_v_ptr + page_base + offs_h, v_mean0.to(tl.bfloat16))
        tl.store(page_v_ptr + page_base + HALF_D + offs_h, v_mean1.to(tl.bfloat16))
        return

    if LEVELS < 3:
        return
    safe_pages = total_pages - 2
    if safe_pages < 4:
        return
    safe_subchunks = safe_pages // 4
    subchunk_idx = safe_subchunks - 1 - (rel_idx - 2)
    if subchunk_idx < 0:
        return
    base_page = subchunk_idx * 4
    offs_4 = tl.arange(0, 4)
    phys_4 = tl.load(
        block_tables_ptr + seq_idx * block_table_stride + base_page + offs_4
    ).to(tl.int64)
    leader_blk = tl.load(
        block_tables_ptr + seq_idx * block_table_stride + base_page + 3
    ).to(tl.int64)
    if leader_blk < 0 or leader_blk >= num_blocks:
        return

    p_base = phys_4[:, None] * stride_page_b + kv_head * stride_page_h
    k_4_0 = tl.load(page_k_ptr + p_base + offs_h[None, :]).to(tl.float32)
    k_4_1 = tl.load(page_k_ptr + p_base + HALF_D + offs_h[None, :]).to(tl.float32)
    v_4_0 = tl.load(page_v_ptr + p_base + offs_h[None, :]).to(tl.float32)
    v_4_1 = tl.load(page_v_ptr + p_base + HALF_D + offs_h[None, :]).to(tl.float32)
    coh_4 = tl.load(page_coh_ptr + phys_4 * stride_coh_b + kv_head).to(tl.float32)

    k_c0 = tl.sum(k_4_0, axis=0) * 0.25
    k_c1 = tl.sum(k_4_1, axis=0) * 0.25
    v_c0 = tl.sum(v_4_0, axis=0) * 0.25
    v_c1 = tl.sum(v_4_1, axis=0) * 0.25
    p_sq = tl.sum(k_4_0 * k_4_0, axis=1) + tl.sum(k_4_1 * k_4_1, axis=1)
    p_rms = tl.sqrt(p_sq * inv_d + 1e-12) * coh_4
    mean_p_rms = tl.sum(p_rms, axis=0) * 0.25
    c_sq = tl.sum(k_c0 * k_c0, axis=0) + tl.sum(k_c1 * k_c1, axis=0)
    c_rms = tl.sqrt(c_sq * inv_d + 1e-12)
    c_coh = tl.maximum(mean_p_rms / c_rms, 1.0)
    if RMS_CLAMP > 0:
        c_coh = tl.minimum(c_coh, RMS_CLAMP)

    c_base = leader_blk * stride_page_b + kv_head * stride_page_h
    tl.store(chunk_k_ptr + c_base + offs_h, k_c0.to(tl.bfloat16))
    tl.store(chunk_k_ptr + c_base + HALF_D + offs_h, k_c1.to(tl.bfloat16))
    tl.store(chunk_v_ptr + c_base + offs_h, v_c0.to(tl.bfloat16))
    tl.store(chunk_v_ptr + c_base + HALF_D + offs_h, v_c1.to(tl.bfloat16))
    tl.store(chunk_coh_ptr + leader_blk * stride_coh_b + kv_head, c_coh)


@triton.jit
def _compute_lod_route_lse_kernel(
    query_ptr,
    block_tables_ptr,
    seq_lens_ptr,
    query_start_len_ptr,
    lod_page_k_ptr,
    lod_chunk_k_ptr,
    route_lse_split_ptr,
    scale,
    softcap,
    active_route_splits: tl.int32,
    num_seqs: tl.int32,
    num_query_heads: tl.constexpr,
    num_queries_per_kv: tl.constexpr,
    block_table_stride: tl.int64,
    query_stride_0: tl.int64,
    query_stride_1: tl.int64,
    stride_lod_page_b: tl.int64,
    stride_lod_page_h: tl.int64,
    BLOCK_Q: tl.constexpr,
    BLOCK_M: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    HEAD_SIZE_PADDED: tl.constexpr,
    USE_SOFTCAP: tl.constexpr,
    IS_3D: tl.constexpr,
    NUM_SEGMENTS_PER_SEQ: tl.constexpr,
    LOD_LEVELS: tl.constexpr,
    LOD_WINDOW_CHUNKS: tl.constexpr,
    LOD_SINK_TILES: tl.constexpr,
    LOD_LOCAL_TILES: tl.constexpr,
    LOD_MIN_ACTIVE_TILES: tl.constexpr,
    LOD_ADAPTIVE_MIN_TILES: tl.constexpr,
    LOD_EXACT_STEP: tl.constexpr,
    LOD_SINK_SEGS: tl.constexpr,
    LOD_EXACT_SEGS: tl.constexpr,
    LOD_ALLOW_2TIER_MID: tl.constexpr,
    LOD_NORM_ROUTE_Q: tl.constexpr,
    LOD_ROUTE_STRIDE: tl.constexpr = 32,
):
    """Compute split-K Tier-2 / Tier-1 coarse log-sum-exp `route_lse` per (q, head)
    using the exact same (q_block_global_idx, kv_head_idx) query-CTA partition as
    `kernel_unified_attention` so sum_r pi_r == 1.0 across all geometries."""
    q_block_global_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)
    split_idx = tl.program_id(2)

    (
        seq_idx,
        q_block_local_idx,
        cur_batch_in_all_start_index,
        cur_batch_query_len,
        seq_len,
    ) = resolve_seq_and_query_len(
        query_start_len_ptr, seq_lens_ptr, q_block_global_idx, num_seqs, BLOCK_Q
    )
    if q_block_local_idx * BLOCK_Q >= cur_batch_query_len:
        return

    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_SIZE_PADDED)
    offs_t = tl.arange(0, 16)
    query_pos = q_block_local_idx * BLOCK_Q + offs_m // num_queries_per_kv
    query_offset_0 = cur_batch_in_all_start_index + query_pos
    query_offset_1 = kv_head_idx * num_queries_per_kv + offs_m % num_queries_per_kv

    dim_mask = tl.where(offs_d < HEAD_SIZE, 1, 0).to(tl.int1)
    query_mask_0 = tl.where(query_pos < cur_batch_query_len, 1, 0).to(tl.int1)
    query_mask_1 = tl.where(query_offset_1 < num_query_heads, 1, 0).to(tl.int1)
    row_valid = query_mask_0 & query_mask_1
    q_valid_mask = row_valid[:, None]

    out_off = (
        query_offset_0.to(tl.int64) * (num_query_heads * LOD_ROUTE_STRIDE)
        + query_offset_1 * LOD_ROUTE_STRIDE
        + split_idx
    )

    context_len = seq_len - cur_batch_query_len
    max_seq_prefix_len = tl.minimum(
        context_len
        + q_block_local_idx * BLOCK_Q
        + (BLOCK_M - 1) // num_queries_per_kv
        + 1,
        seq_len,
    )
    total_q_tiles = cdiv_fn(max_seq_prefix_len, TILE_SIZE)
    if total_q_tiles <= LOD_ADAPTIVE_MIN_TILES:
        val_short = 0.0 if split_idx == 0 else float("-inf")
        tl.store(route_lse_split_ptr + out_off, val_short, mask=row_valid)
        return

    LOD_SUPER_TILES: tl.constexpr = LOD_WINDOW_CHUNKS * 4
    total_seq_tiles = cdiv_fn(seq_len, TILE_SIZE)
    lod_local_start = tl.maximum(LOD_SINK_TILES, total_q_tiles - LOD_LOCAL_TILES)
    use_3tier = LOD_LEVELS == 3
    if IS_3D and NUM_SEGMENTS_PER_SEQ >= 16:
        _p0, _p1, _p2, lod_tiles_per_seg_r, _p4 = _lod_3d_partition(
            total_seq_tiles,
            NUM_SEGMENTS_PER_SEQ,
            LOD_LEVELS,
            LOD_WINDOW_CHUNKS,
            LOD_SINK_TILES,
            LOD_LOCAL_TILES,
            LOD_EXACT_STEP,
            LOD_SINK_SEGS,
            LOD_EXACT_SEGS,
            LOD_ALLOW_2TIER_MID,
        )
        use_3tier = use_3tier & (lod_tiles_per_seg_r >= LOD_SUPER_TILES)

    distant_pages = tl.maximum(lod_local_start - LOD_SINK_TILES, 0)
    n_super = tl.where(use_3tier, distant_pages // LOD_SUPER_TILES, 0)
    super_end = LOD_SINK_TILES + n_super * LOD_SUPER_TILES
    n_chunks_3t = (super_end - LOD_SINK_TILES) // 4
    n_chunk_groups = cdiv_fn(n_chunks_3t, 16)
    n_macro2t = (lod_local_start - super_end) // 16

    query_offset = (
        query_offset_0[:, None] * query_stride_0
        + query_offset_1[:, None] * query_stride_1
        + offs_d[None, :]
    )
    Q = tl.load(
        query_ptr + query_offset,
        mask=dim_mask[None, :] & q_valid_mask,
        other=0.0,
    )
    if LOD_NORM_ROUTE_Q:
        q_sq = tl.sum(
            tl.where(dim_mask[None, :], Q.to(tl.float32) * Q.to(tl.float32), 0.0),
            axis=1,
        )
        inv_q_rms = tl.rsqrt(q_sq * (1.0 / HEAD_SIZE) + 1e-12)
    else:
        inv_q_rms = tl.zeros([BLOCK_M], dtype=tl.float32)

    block_table_offset = seq_idx * block_table_stride
    m_acc = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_acc = tl.zeros([BLOCK_M], dtype=tl.float32)

    if n_chunk_groups > 0:
        per_split = cdiv_fn(n_chunk_groups, active_route_splits)
        g_lo = split_idx * per_split
        g_hi = tl.minimum(g_lo + per_split, n_chunk_groups)
        for g_idx in range(g_lo, g_hi):
            c_idx = g_idx * 16 + offs_t
            c_valid = c_idx < n_chunks_3t
            leaders = tl.load(
                block_tables_ptr + block_table_offset + LOD_SINK_TILES + c_idx * 4 + 3,
                mask=c_valid,
                other=0,
            ).to(tl.int64)
            c_off = (
                leaders[:, None] * stride_lod_page_b
                + kv_head_idx * stride_lod_page_h
                + offs_d[None, :]
            )
            K_c = tl.load(
                lod_chunk_k_ptr + c_off,
                mask=c_valid[:, None] & dim_mask[None, :],
                other=0.0,
            ).to(Q.dtype)
            s_c = scale * tl.dot(Q, tl.trans(K_c))
            if LOD_NORM_ROUTE_Q:
                s_c = s_c * inv_q_rms[:, None]
            if USE_SOFTCAP:
                s_c = apply_softcap(s_c, softcap)
            s_c = tl.where(
                q_valid_mask & c_valid[None, :],
                s_c + 4.1588830833596715,
                float("-inf"),
            )
            m_acc, l_acc = _lod_route_lse_step(s_c, m_acc, l_acc)

    if n_macro2t > 0:
        per_split_m2 = cdiv_fn(n_macro2t, active_route_splits)
        m2_lo = split_idx * per_split_m2
        m2_hi = tl.minimum(m2_lo + per_split_m2, n_macro2t)
        for m2_idx in range(m2_lo, m2_hi):
            p_blocks = tl.load(
                block_tables_ptr + block_table_offset + super_end + m2_idx * 16 + offs_t
            ).to(tl.int64)
            p_off = (
                p_blocks[:, None] * stride_lod_page_b
                + kv_head_idx * stride_lod_page_h
                + offs_d[None, :]
            )
            K_p = tl.load(lod_page_k_ptr + p_off, mask=dim_mask[None, :], other=0.0).to(
                Q.dtype
            )
            s_p = scale * tl.dot(Q, tl.trans(K_p))
            if LOD_NORM_ROUTE_Q:
                s_p = s_p * inv_q_rms[:, None]
            if USE_SOFTCAP:
                s_p = apply_softcap(s_p, softcap)
            s_p = tl.where(q_valid_mask, s_p + 2.772588722239781, float("-inf"))
            m_acc, l_acc = _lod_route_lse_step(s_p, m_acc, l_acc)

    lse_out = tl.where(l_acc > 0.0, m_acc + tl.log(l_acc), float("-inf"))
    tl.store(route_lse_split_ptr + out_off, lse_out, mask=row_valid)


@triton.jit
def _reduce_lod_route_lse_kernel(
    route_lse_split_ptr,
    route_lse_ptr,
    total_q_heads: tl.int32,
    active_route_splits: tl.int32,
    LOD_ROUTE_STRIDE: tl.constexpr = 32,
    BLOCK_QH: tl.constexpr = 64,
):
    """Reduce split-K coarse log-sum-exp across `active_route_splits <= 32`."""
    qh_idx = tl.program_id(0) * BLOCK_QH + tl.arange(0, BLOCK_QH)
    qh_valid = qh_idx < total_q_heads
    offs_s = tl.arange(0, LOD_ROUTE_STRIDE)
    s_valid = qh_valid[:, None] & (offs_s[None, :] < active_route_splits)
    vals = tl.load(
        route_lse_split_ptr
        + qh_idx[:, None].to(tl.int64) * LOD_ROUTE_STRIDE
        + offs_s[None, :],
        mask=s_valid,
        other=float("-inf"),
    )
    m_max = tl.max(vals, axis=1)
    safe_m = tl.where(m_max > float("-inf"), m_max, 0.0)
    expsum = tl.sum(
        tl.where(vals > float("-inf"), tl.exp(vals - safe_m[:, None]), 0.0),
        axis=1,
    )
    lse = tl.where(expsum > 0.0, safe_m + tl.log(expsum), 0.0)
    tl.store(route_lse_ptr + qh_idx, lse, mask=qh_valid)
