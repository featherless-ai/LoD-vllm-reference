# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for Gemma 4 independent attention pools support."""

from dataclasses import replace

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
)


def test_gemma4_target_and_dspark_independent_pools():
    """Gemma 4 SWA (256) and Full (512) + DSpark form 4 disjoint pools."""
    cfg = _make_config(speculative=True, max_model_len=32768, block_size=128)
    layer_configs = {
        "model.layers.0.self_attn.attn": SlidingWindowManager.layer_config(
            AttentionSpec(
                block_size=128,
                num_kv_heads=2,
                head_size=256,
                dtype=torch.uint8,
                kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
            ),
            sliding_window=1024,
        ),
        "model.layers.5.self_attn.attn": FullAttentionManager.layer_config(
            AttentionSpec(
                block_size=128,
                num_kv_heads=1,
                head_size=512,
                dtype=torch.uint8,
                kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
            )
        ),
        "drafter.layers.0.self_attn.attn": replace(
            DFlashSlidingWindowManager.layer_config(
                AttentionSpec(
                    block_size=128,
                    num_kv_heads=2,
                    head_size=256,
                    dtype=torch.uint8,
                    kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
                ),
                sliding_window=1024,
                num_speculative_tokens=7,
                max_in_flight_steps=1,
                num_lookahead_tokens=0,
            ),
            is_draft=True,
        ),
        "drafter.layers.5.self_attn.attn": replace(
            FullAttentionManager.layer_config(
                AttentionSpec(
                    block_size=128,
                    num_kv_heads=1,
                    head_size=512,
                    dtype=torch.uint8,
                    kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
                )
            ),
            is_draft=True,
        ),
    }
    groups = get_groups(cfg, layer_configs)
    assert len(groups) == 4
    assert [g.is_draft for g in groups] == [False, False, True, True]
    kv_cfg = plan_cache(cfg, groups, budget=128 * 1024 * 1024)
    assert kv_cfg.independent_attention_pools is True
    assert len(kv_cfg.kv_cache_tensors) == 4
    assert [kv_cfg.num_blocks_of(t) for t in kv_cfg.kv_cache_tensors] == [
        g.num_blocks for g in kv_cfg.kv_cache_groups
    ]
    assert kv_cfg.kv_cache_groups[0].num_blocks < kv_cfg.kv_cache_groups[1].num_blocks
    assert kv_cfg.kv_cache_groups[2].num_blocks < kv_cfg.kv_cache_groups[3].num_blocks
