# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for MiniMax M3.1 Flash independent attention pools support."""

from dataclasses import replace

import pytest
import torch

from tests.v1.core.test_independent_attention_pools import _make_config
from vllm.v1.core.attention_pools import get_groups, plan_cache
from vllm.v1.core.single_type_kv_cache_manager import (
    DFlashSlidingWindowManager,
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVQuantMode,
    MLAAttentionSpec,
    SparseCacheRole,
)


@pytest.mark.parametrize(
    "draft_dtype,draft_quant,draft_page_bytes",
    [
        (torch.uint8, KVQuantMode.FP8_PER_TENSOR, 65536),
        (torch.bfloat16, KVQuantMode.NONE, 131072),
    ],
)
def test_minimax31_flash_target_and_dspark_independent_pools(
    draft_dtype, draft_quant, draft_page_bytes
):
    """MiniMax M3.1 SWA + Sparse Main KV + Indexer + DSpark form 4 disjoint pools."""
    cfg = _make_config(speculative=True, max_model_len=32768, block_size=128)
    layer_configs = {
        "model.layers.0.self_attn.attn": SlidingWindowManager.layer_config(
            AttentionSpec(
                block_size=128,
                num_kv_heads=2,
                head_size=128,
                dtype=torch.uint8,
                kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
            ),
            sliding_window=2048,
        ),
        "model.layers.1.self_attn.attn": FullAttentionManager.layer_config(
            AttentionSpec(
                block_size=128,
                num_kv_heads=1,
                head_size=128,
                dtype=torch.uint8,
                kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
            )
        ),
        "model.layers.1.self_attn.indexer.index_cache": (
            FullAttentionManager.layer_config(
                MLAAttentionSpec(
                    block_size=128,
                    num_kv_heads=1,
                    head_size=128,
                    dtype=torch.float8_e4m3fn,
                    kv_quant_mode=KVQuantMode.NONE,
                    cache_role=SparseCacheRole.INDEXER,
                )
            )
        ),
        "drafter.layers.0.self_attn.attn": replace(
            DFlashSlidingWindowManager.layer_config(
                AttentionSpec(
                    block_size=128,
                    num_kv_heads=2,
                    head_size=128,
                    dtype=draft_dtype,
                    kv_quant_mode=draft_quant,
                ),
                sliding_window=2048,
                num_speculative_tokens=7,
                max_in_flight_steps=1,
                num_lookahead_tokens=7,
            ),
            is_draft=True,
        ),
    }
    groups = get_groups(cfg, layer_configs)
    assert len(groups) == 4
    assert [g.is_draft for g in groups] == [False, False, False, True]
    assert [g.page_size_bytes for g in groups] == [
        65536,
        32768,
        16384,
        draft_page_bytes,
    ]
    kv_cfg = plan_cache(cfg, groups, budget=128 * 1024 * 1024)
    assert kv_cfg.independent_attention_pools is True
    assert len(kv_cfg.kv_cache_tensors) == 4
    assert [kv_cfg.num_blocks_of(t) for t in kv_cfg.kv_cache_tensors] == [
        g.num_blocks for g in kv_cfg.kv_cache_groups
    ]
    assert kv_cfg.kv_cache_groups[1].num_blocks == kv_cfg.kv_cache_groups[2].num_blocks
    assert kv_cfg.kv_cache_groups[0].num_blocks < kv_cfg.kv_cache_groups[1].num_blocks
