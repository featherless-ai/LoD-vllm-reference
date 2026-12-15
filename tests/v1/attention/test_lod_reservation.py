# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU planner checks for LoD side budgets under independent attention pools."""

import pickle
from types import SimpleNamespace

import pytest
import torch

from vllm.v1.attention.lod.reservation import LoDReservation
from vllm.v1.core.kv_cache_planning import (
    get_global_kv_cache_groups,
    get_kv_cache_configs,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVQuantMode,
    MLAAttentionSpec,
)


def config(*, iap=True, override=None, max_model_len=128):
    cache = SimpleNamespace(
        enable_independent_attention_pools=iap,
        independent_pool_swa_ratio_pct=0,
        enable_mamba_shared_prefix_checkpoint=False,
        user_specified_block_size=True,
        block_size=128,
        num_gpu_blocks_override=override,
        kv_cache_layout="LBHNC",
        kv_offloading_size=None,
        prefix_cache_retention_interval=None,
        enable_prefix_caching=False,
        cache_dtype="auto",
        calculate_kv_scales=False,
        sliding_window=None,
    )
    return SimpleNamespace(
        cache_config=cache,
        scheduler_config=SimpleNamespace(
            disable_hybrid_kv_cache_manager=False,
            watermark=0.0,
            max_num_seqs=4,
            max_num_batched_tokens=512,
        ),
        model_config=SimpleNamespace(
            max_model_len=max_model_len,
            original_max_model_len=max_model_len,
            supports_kv_cache_grouping=False,
            dtype=torch.bfloat16,
            is_hybrid=False,
            use_mla=False,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            data_parallel_size=1,
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            enable_dbo=False,
        ),
        observability_config=SimpleNamespace(kv_cache_metrics=False),
        offload_config=None,
        speculative_config=None,
        kv_transfer_config=None,
        attention_config=SimpleNamespace(hisparse_config=None),
        compilation_config=SimpleNamespace(
            pass_config=SimpleNamespace(enable_sp=False)
        ),
        num_lookahead_tokens=0,
        num_reprefillable_tokens=0,
        max_in_flight_tokens=max_model_len,
    )


def layer_cfg(reservation=None):
    return FullAttentionManager.layer_config(
        AttentionSpec(
            block_size=128,
            num_kv_heads=1,
            head_size=4,
            dtype=torch.bfloat16,
            kv_quant_mode=KVQuantMode.NONE,
            lod_reservation=reservation,
        )
    )


def _plan(vllm_cfg, inputs, available):
    global_groups = get_global_kv_cache_groups(vllm_cfg, inputs)
    return get_kv_cache_configs(vllm_cfg, inputs, available, global_groups)


def test_reservation_requires_independent_attention_pools():
    with pytest.raises(
        ValueError, match="requires --enable-independent-attention-pools"
    ):
        _plan(config(iap=False), [{"a": layer_cfg(LoDReservation(1000, 64))}], [100000])


def test_reservation_spec_transport_and_group_identity():
    base = layer_cfg()
    side = layer_cfg(LoDReservation(1000, 64))
    assert base == side and hash(base) == hash(side)
    assert base.spec == side.spec and hash(base.spec) == hash(side.spec)
    assert base.spec.page_size_bytes == side.spec.page_size_bytes == 2048
    assert (
        pickle.loads(pickle.dumps(side.spec)).lod_reservation
        == side.spec.lod_reservation
    )
    inputs = [{"a": base, "b": side}]
    available = [50000]
    planned = _plan(config(), inputs, available)[0]
    assert planned.independent_attention_pools is True
    assert planned.num_blocks == (50000 - 1000) // (4096 + 64)
    assert len(planned.kv_cache_groups) == 1
    assert len(planned.kv_cache_groups[0].layer_names) == 2
    assert all(
        s.lod_reservation is None
        for s in planned.kv_cache_groups[0].kv_cache_specs.values()
    )
    assert inputs[0]["b"].spec.lod_reservation == LoDReservation(1000, 64)
    assert available == [50000]  # No input mutation.
    assert sum(t.size for t in planned.kv_cache_tensors) == planned.num_blocks * 4096


def test_reservation_asymmetric_workers():
    inputs = [
        {"a": layer_cfg(LoDReservation(1000, 64))},
        {"a": layer_cfg(LoDReservation(2000, 32))},
    ]
    cfg = config()
    cfg.parallel_config.tensor_parallel_size = 2
    planned = _plan(cfg, inputs, [50000, 20000])
    expected_1 = (20000 - 2000) // (2048 + 32)
    assert [p.num_blocks for p in planned] == [expected_1, expected_1]
    for p, available, side in zip(
        planned, [50000, 20000], [LoDReservation(1000, 64), LoDReservation(2000, 32)]
    ):
        assert (
            p.num_blocks * (2048 + side.bytes_per_block) + side.fixed_bytes <= available
        )


def test_reservation_exhaustion():
    inputs = [{"a": layer_cfg(LoDReservation(1000, 64))}]
    with pytest.raises(ValueError, match="Insufficient memory"):
        _plan(config(), inputs, [4000])


def test_reservation_multi_pool_independent_scaling():
    # Key-only MLA's smaller page remains unpadded in its own pool under IAP.
    index = FullAttentionManager.layer_config(
        MLAAttentionSpec(
            block_size=128,
            num_kv_heads=1,
            head_size=4,
            dtype=torch.bfloat16,
            kv_quant_mode=KVQuantMode.NONE,
            lod_reservation=LoDReservation(1000, 32, 128),
        )
    )
    window = SlidingWindowManager.layer_config(
        AttentionSpec(
            block_size=128,
            num_kv_heads=1,
            head_size=8,
            dtype=torch.bfloat16,
            kv_quant_mode=KVQuantMode.NONE,
        ),
        sliding_window=128,
    )
    planned = _plan(
        config(max_model_len=1024),
        [{"index": index, "window": window}],
        [200000],
    )[0]
    group = next(g for g in planned.kv_cache_groups if "index" in g.layer_names)
    assert group.block_size == 128
    assert group.kv_cache_specs["index"].lod_reservation is None
    assert planned.independent_attention_pools is True


@pytest.mark.parametrize(
    "kwargs", [{"fixed_bytes": -1}, {"bytes_per_block": True}, {"fixed_bytes": 1.5}]
)
def test_reservation_validation(kwargs):
    with pytest.raises(ValueError):
        LoDReservation(**kwargs)
