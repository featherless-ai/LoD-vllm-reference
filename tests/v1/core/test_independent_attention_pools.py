# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the model-agnostic independent attention pools framework."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from vllm.v1.core.attention_pools import (
    AttentionBlockPools,
    demands,
    get_groups,
    plan_cache,
    profiling_cache,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    DFlashSlidingWindowManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVQuantMode,
    MambaSpec,
    MLAAttentionSpec,
)


def _make_config(
    *,
    block_size: int = 128,
    max_model_len: int = 8192,
    max_in_flight_tokens: int = 512,
    num_lookahead_tokens: int = 0,
    speculative: bool = False,
    swa_ratio_pct: int = 0,
    num_gpu_blocks_override: int | None = None,
):
    spec_cfg = None
    if speculative:
        spec_cfg = SimpleNamespace(
            method="dspark",
            num_speculative_tokens=7,
            model="draft",
            revision=None,
            code_revision=None,
            draft_model_config=None,
        )
    return SimpleNamespace(
        cache_config=SimpleNamespace(
            enable_independent_attention_pools=True,
            independent_pool_swa_ratio_pct=swa_ratio_pct,
            enable_mamba_shared_prefix_checkpoint=False,
            user_specified_block_size=True,
            block_size=block_size,
            kv_cache_layout="LBHNC",
            num_gpu_blocks_override=num_gpu_blocks_override,
            kv_offloading_size=None,
            prefix_cache_retention_interval=0,
            cache_dtype="fp8",
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2,
            data_parallel_size=1,
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
        scheduler_config=SimpleNamespace(
            disable_hybrid_kv_cache_manager=False,
            watermark=0.0,
        ),
        model_config=SimpleNamespace(
            max_model_len=max_model_len,
            original_max_model_len=max_model_len,
        ),
        observability_config=SimpleNamespace(kv_cache_metrics=False),
        offload_config=None,
        kv_transfer_config=None,
        speculative_config=spec_cfg,
        num_lookahead_tokens=num_lookahead_tokens,
        max_in_flight_tokens=max_in_flight_tokens,
    )


def test_non_speculative_heterogeneous_groups_and_planning():
    """Target-only heterogeneous specs form disjoint unpadded pools."""
    cfg = _make_config(speculative=False, max_model_len=8192, block_size=128)
    layer_configs = {
        "layers.0.swa": SlidingWindowManager.layer_config(
            AttentionSpec(
                block_size=128,
                num_kv_heads=2,
                head_size=128,
                dtype=torch.uint8,
                kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
            ),
            sliding_window=2048,
        ),
        "layers.1.sparse": FullAttentionManager.layer_config(
            AttentionSpec(
                block_size=128,
                num_kv_heads=1,
                head_size=128,
                dtype=torch.uint8,
                kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
            )
        ),
        "layers.1.indexer": FullAttentionManager.layer_config(
            MLAAttentionSpec(
                block_size=128,
                num_kv_heads=1,
                head_size=128,
                dtype=torch.float8_e4m3fn,
                kv_quant_mode=KVQuantMode.NONE,
            )
        ),
    }
    groups = get_groups(cfg, layer_configs)
    assert len(groups) == 3
    assert all(not g.is_draft for g in groups)
    assert [g.page_size_bytes for g in groups] == [
        65536,
        32768,
        16384,
    ]

    kv_cfg = plan_cache(cfg, groups, budget=64 * 1024 * 1024)
    assert kv_cfg.independent_attention_pools is True
    assert kv_cfg.needs_kv_cache_zeroing is False
    assert kv_cfg.block_pool_ids == (1, 2, 3)
    assert [kv_cfg.num_blocks_of(t) for t in kv_cfg.kv_cache_tensors] == [
        g.num_blocks for g in kv_cfg.kv_cache_groups
    ]
    # SWA demand at 8192 is smaller than full-context 8192 demand
    assert kv_cfg.kv_cache_groups[0].num_blocks < kv_cfg.kv_cache_groups[1].num_blocks
    assert kv_cfg.kv_cache_groups[1].num_blocks == kv_cfg.kv_cache_groups[2].num_blocks


def test_swa_pool_ratio_pct_scales_to_one_to_one():
    """Setting independent_pool_swa_ratio_pct=100 sizes SWA 1:1 with full attention."""
    cfg = _make_config(
        speculative=False,
        max_model_len=32768,
        block_size=128,
        swa_ratio_pct=100,
    )
    layer_configs = {
        "layers.0.swa": SlidingWindowManager.layer_config(
            AttentionSpec(
                block_size=128,
                num_kv_heads=2,
                head_size=128,
                dtype=torch.uint8,
                kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
            ),
            sliding_window=2048,
        ),
        "layers.1.full": FullAttentionManager.layer_config(
            AttentionSpec(
                block_size=128,
                num_kv_heads=1,
                head_size=128,
                dtype=torch.uint8,
                kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
            )
        ),
    }
    groups = get_groups(cfg, layer_configs)
    req_demands = demands(cfg, groups)
    assert req_demands[0] == req_demands[1]


def test_speculative_groups_and_block_pools_dispatch():
    """Annotated draft groups stay isolated from target groups and route free/touch."""
    cfg = _make_config(speculative=True, max_model_len=4096, block_size=128)
    layer_configs = {
        "target.0": FullAttentionManager.layer_config(
            AttentionSpec(
                block_size=128,
                num_kv_heads=1,
                head_size=128,
                dtype=torch.uint8,
                kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
            )
        ),
        "draft.0": replace(
            DFlashSlidingWindowManager.layer_config(
                AttentionSpec(
                    block_size=128,
                    num_kv_heads=1,
                    head_size=128,
                    dtype=torch.bfloat16,
                    kv_quant_mode=KVQuantMode.NONE,
                ),
                sliding_window=512,
                num_speculative_tokens=7,
                max_in_flight_steps=1,
                num_lookahead_tokens=7,
            ),
            is_draft=True,
        ),
    }
    groups = get_groups(cfg, layer_configs)
    assert {g.is_draft for g in groups} == {False, True}
    kv_cfg = plan_cache(cfg, groups, budget=32 * 1024 * 1024)
    pools = AttentionBlockPools(kv_cfg, enable_caching=True, hash_block_size=128)
    assert len(pools.pools) == 2
    assert pools.pools[0].null_block is pools.pools[1].null_block

    b0 = pools.pools[0].get_new_blocks(1)[0]
    b1 = pools.pools[1].get_new_blocks(1)[0]
    assert b0.block_id == b1.block_id == 1
    assert b0 is not b1
    pools.touch([b0, b1])
    assert b0.ref_cnt == 2 and b1.ref_cnt == 2
    pools.free_blocks([b0, b1])
    pools.free_blocks([b0, b1])
    assert b0.ref_cnt == 0 and b1.ref_cnt == 0


def test_mamba_and_attention_hybrid_pools():
    """MambaSpec and AttentionSpec form independent unpadded pools."""
    cfg = _make_config(speculative=False, max_model_len=8192, block_size=128)
    layer_configs = {
        "layers.0.linear": MambaManager.layer_config(
            MambaSpec(
                shapes=((16, 128, 128), (4, 128)),
                dtypes=(torch.bfloat16, torch.bfloat16),
                block_size=128,
            ),
            enable_prefix_caching=True,
        ),
        "layers.1.full": FullAttentionManager.layer_config(
            AttentionSpec(
                block_size=128,
                num_kv_heads=2,
                head_size=128,
                dtype=torch.bfloat16,
                kv_quant_mode=KVQuantMode.NONE,
            )
        ),
    }
    groups = get_groups(cfg, layer_configs)
    assert len(groups) == 2
    kv_cfg = plan_cache(cfg, groups, budget=64 * 1024 * 1024)
    assert kv_cfg.needs_kv_cache_zeroing is False
    # Prefix-cached Mamba needs only 2 state blocks per request vs 64 full-attn blocks
    assert kv_cfg.kv_cache_groups[0].num_blocks < kv_cfg.kv_cache_groups[1].num_blocks


def test_profiling_cache_requires_positive_block_count():
    cfg = _make_config(
        speculative=False,
        max_model_len=4096,
        block_size=128,
        num_gpu_blocks_override=None,
    )
    layer_configs = {
        "layers.0": FullAttentionManager.layer_config(
            AttentionSpec(
                block_size=128,
                num_kv_heads=1,
                head_size=128,
                dtype=torch.bfloat16,
                kv_quant_mode=KVQuantMode.NONE,
            )
        )
    }
    groups = get_groups(cfg, layer_configs)
    with pytest.raises(ValueError, match="positive block count"):
        profiling_cache(cfg, groups)
    prof_cfg = profiling_cache(cfg, groups, num_blocks=4)
    assert prof_cfg.kv_cache_groups[0].num_blocks == 4


def test_rejects_fine_grained_prefix_match_unit_and_mamba_kv_transfer():
    cfg_pmu = _make_config(speculative=False, max_model_len=4096, block_size=128)
    cfg_pmu.cache_config.prefix_match_unit = 32
    layer_configs = {
        "layers.0": MambaManager.layer_config(
            MambaSpec(
                shapes=((16, 128, 128), (4, 128)),
                dtypes=(torch.bfloat16, torch.bfloat16),
                block_size=128,
            ),
            enable_prefix_caching=True,
        )
    }
    with pytest.raises(ValueError, match="prefix_match_unit"):
        get_groups(cfg_pmu, layer_configs)

    cfg_xfer = _make_config(speculative=False, max_model_len=4096, block_size=128)
    cfg_xfer.kv_transfer_config = SimpleNamespace(
        kv_connector="MooncakeStoreConnector",
        kv_connector_extra_config={},
    )
    with pytest.raises(ValueError, match="external KV transfer with Mamba"):
        get_groups(cfg_xfer, layer_configs)
