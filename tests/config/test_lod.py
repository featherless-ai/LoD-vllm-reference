# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LoD config schema, orthogonality, hashing and layer eligibility contracts."""

import pytest
from pydantic import TypeAdapter, ValidationError

from vllm.config import AttentionConfig, FullAttLoDConfig, SparseAttLoDConfig
from vllm.config.utils import hash_config


def test_nested_json_and_hashes():
    adapter = TypeAdapter(AttentionConfig)
    config = adapter.validate_json(
        '{"sparse_lod":{"enabled":true,"layers":[2,5]},"full_attn_lod":{"enabled":true,"residual_key_scaling":"none"}}'
    )
    assert isinstance(config.sparse_lod, SparseAttLoDConfig)
    assert isinstance(config.full_attn_lod, FullAttLoDConfig)
    assert config.sparse_lod.layers == [2, 5]
    assert config.full_attn_lod.residual_key_scaling == "none"
    assert adapter.validate_json(adapter.dump_json(config)) == config
    assert hash_config(AttentionConfig()) != hash_config(config)
    assert hash_config(SparseAttLoDConfig()) != hash_config(
        SparseAttLoDConfig(candidate_k=16)
    )
    first, second = AttentionConfig(), AttentionConfig()
    first.sparse_lod.enabled = True
    assert not second.sparse_lod.enabled
    with pytest.raises(ValidationError) as error:
        adapter.validate_json('{"sparse_lod":{"candidate_k":0}}')
    assert error.value.errors()[0]["loc"] == ("sparse_lod", "candidate_k")


@pytest.mark.parametrize("config_type", [SparseAttLoDConfig, FullAttLoDConfig])
@pytest.mark.parametrize(
    "kwargs",
    [
        {"rms_scale_max": True},
        {"centroid_growth_factor": True},
        {"centroid_assignment_mode": "euclidean"},
        {"routing_population_weight": 1},
        {"centroid_refinement_cap": 0},
        {"centroid_refinement_cap": True},
        {"layers": "regex:"},
        {"layers": "glob:"},
        {"layers": (1, 2)},
        {"route_count": 0},
        {"centroid_min_count": -1},
        {"centroid_growth_factor": float("nan")},
        {"centroid_growth_factor": 0.0},
        {"rms_scale_max": float("inf")},
        {"rms_scale_max": 0.5},
        {"page_size": True},
        {"page_size": 2.5},
        {"chunk_size": "128"},
        {"page_size": 3},
        {"exclude_first_k_layers": -1},
        {"layers": [True]},
        {"layers": [-1]},
        {"layers": [2.5]},
        {"layers": ""},
        {"layers": "regex:["},
        {"page_cache_policy": "regenerate"},
        {"refinement": "direct"},
        {"refinement": "page", "page_enabled": False},
        {"centroid_enabled": True, "centroid_update_tokens": 1},
        {
            "enabled": True,
            "page_enabled": False,
            "chunk_enabled": False,
            "centroid_enabled": False,
        },
    ],
)
def test_invalid_common_fields(config_type, kwargs):
    with pytest.raises((ValidationError, ValueError)):
        config_type(**kwargs)


def test_layer_filter_boundaries():
    config = SparseAttLoDConfig(
        enabled=True,
        layers=[0, 2, 5, 7],
        exclude_first_k_layers=2,
        exclude_last_k_layers=2,
    )
    assert [
        i
        for i in range(8)
        if config.is_layer_enabled(f"model.layers.{i}.attn", total_layers=8)
    ] == [2, 5]
    with pytest.raises(ValueError, match="total_layers"):
        config.is_layer_enabled("model.layers.2.attn")
    with pytest.raises(ValueError, match="layer index"):
        config.is_layer_enabled("unknown", total_layers=8)
    assert not config.is_layer_enabled("unknown", layer_idx=-1, total_layers=8)
    assert not config.is_layer_enabled("unknown", layer_idx=8, total_layers=8)
    with pytest.raises(ValueError, match="layer index"):
        config.is_layer_enabled("model.tp.3.attn", total_layers=8)
    assert config.is_layer_enabled("model.tp.3.attn", layer_idx=2, total_layers=8)


@pytest.mark.parametrize(
    "pattern", ["glob:*.layers.2.*", r"regex:\.layers\.2\.", "*.layers.2.*"]
)
def test_layer_patterns(pattern):
    config = FullAttLoDConfig(enabled=True, layers=pattern)
    assert config.is_layer_enabled("model.layers.2.attn")
    assert not config.is_layer_enabled("model.layers.12.attn")


def test_independent_policies_and_defaults():
    for page in ("cache", "rebuild"):
        for chunk in ("cache", "rebuild"):
            for centroid in ("cache", "rebuild"):
                config = SparseAttLoDConfig(
                    page_cache_policy=page,
                    chunk_cache_policy=chunk,
                    centroid_cache_policy=centroid,
                )
                assert (
                    config.page_cache_policy,
                    config.chunk_cache_policy,
                    config.centroid_cache_policy,
                ) == (page, chunk, centroid)
    sparse, full = SparseAttLoDConfig(), FullAttLoDConfig()
    assert sparse.page_size == 64 and sparse.resolved_route_count() == 8
    assert full.page_size == 16 and full.resolved_route_count() == 4
    assert not sparse.enabled and not full.enabled
    assert full.rms_scale_max == 2.5 and sparse.rms_scale_max is None
    with pytest.raises(ValueError):
        FullAttLoDConfig(top_pages=17)
    with pytest.raises(ValueError):
        SparseAttLoDConfig(candidate_k=True)


def test_full_attn_lod_threshold_config_and_binding_reservation():
    import torch

    from vllm.v1.attention.lod.binding import FullAttLoDBinding

    adapter = TypeAdapter(AttentionConfig)
    cfg = adapter.validate_json(
        '{"full_attn_lod":{"enabled":true,"routing_mode":"threshold",'
        '"threshold_rule":"entry","region_threshold":64.0,'
        '"prefill_region_threshold":128.0,"page_routing_mode":"threshold",'
        '"page_threshold":0.5,"prefill_page_threshold":0.5,'
        '"adaptive_min_active_tokens":17536,"normalize_routing_query":false}}'
    )
    lod = cfg.full_attn_lod
    assert lod.routing_mode == "threshold"
    assert lod.threshold_rule == "entry"
    assert lod.region_threshold == 64.0
    assert lod.prefill_region_threshold == 128.0
    assert lod.page_routing_mode == "threshold"
    assert lod.page_threshold == 0.5
    assert lod.adaptive_min_active_tokens == 17536
    assert adapter.validate_json(adapter.dump_json(cfg)) == cfg
    assert hash_config(FullAttLoDConfig()) != hash_config(lod)
    assert hash_config(
        FullAttLoDConfig(routing_mode="threshold", threshold_rule="entry")
    ) != hash_config(
        FullAttLoDConfig(routing_mode="threshold", threshold_rule="region")
    )

    for bad_kwargs in (
        {"routing_mode": "invalid"},
        {"page_routing_mode": "invalid"},
        {"threshold_rule": "linear"},
        {"region_threshold": 0.0},
        {"region_threshold": -1.0},
        {"region_threshold": float("nan")},
        {"region_threshold": True},
        {"prefill_region_threshold": 0.0},
        {"page_threshold": 0.0},
        {"page_threshold": 4.5},
        {"page_threshold": float("inf")},
        {"prefill_page_threshold": -0.5},
        {"prefill_page_threshold": 4.5},
        {"adaptive_min_active_tokens": 2048},  # < min_active_tokens (4096)
        {"adaptive_min_active_tokens": 4100},  # not 16-aligned
        {"adaptive_min_active_tokens": True},
        {"normalize_routing_query": 1},
    ):
        with pytest.raises((ValidationError, ValueError)):
            FullAttLoDConfig(**bad_kwargs)

    # Zero-byte reservation delta on default topk, explicit route-LSE budget
    # on threshold
    b_topk = FullAttLoDBinding(
        FullAttLoDConfig(enabled=True),
        max_tokens=65536,
        max_queries=16384,
        heads=4,
        kv_heads=1,
        head_dim=512,
        query_dtype=torch.bfloat16,
        scale=512**-0.5,
        incremental=True,
        share_fast_scratch=True,
        reserve_fast_scratch=True,
    )
    b_thr = FullAttLoDBinding(
        lod,
        max_tokens=65536,
        max_queries=16384,
        heads=4,
        kv_heads=1,
        head_dim=512,
        query_dtype=torch.bfloat16,
        scale=512**-0.5,
        incremental=True,
        share_fast_scratch=True,
        reserve_fast_scratch=True,
    )
    b_thr_shared = FullAttLoDBinding(
        lod,
        max_tokens=65536,
        max_queries=16384,
        heads=4,
        kv_heads=1,
        head_dim=512,
        query_dtype=torch.bfloat16,
        scale=512**-0.5,
        incremental=True,
        share_fast_scratch=True,
        reserve_fast_scratch=False,
    )
    assert b_topk.supports_fast and b_thr.supports_fast
    r_topk = b_topk.reservation(16)
    r_thr = b_thr.reservation(16)
    r_thr_shared = b_thr_shared.reservation(16)
    assert r_thr.bytes_per_block == r_topk.bytes_per_block
    assert r_thr.fixed_bytes == r_topk.fixed_bytes + 16384 * 4 * 33 * 4
    assert r_thr_shared.fixed_bytes == 0

    for bad_binding_kwargs in (
        dict(head_dim=256),
        dict(incremental=False),
        dict(query_dtype=torch.float32),
    ):
        kw = dict(
            max_tokens=65536,
            max_queries=16384,
            heads=4,
            kv_heads=1,
            head_dim=512,
            query_dtype=torch.bfloat16,
            scale=512**-0.5,
            incremental=True,
            share_fast_scratch=True,
            reserve_fast_scratch=True,
        )
        kw.update(bad_binding_kwargs)
        with pytest.raises(NotImplementedError):
            FullAttLoDBinding(lod, **kw)


def test_phase_specific_routing_mode_overrides():
    import torch

    from vllm.v1.attention.lod.binding import FullAttLoDBinding
    from vllm.v1.attention.lod.config import LoDGeometry

    # Default: prefill/decode inherit routing_mode
    full_default = FullAttLoDConfig(enabled=True, routing_mode="topk")
    assert full_default.prefill_routing_mode is None
    assert full_default.decode_routing_mode is None
    assert full_default.resolved_prefill_routing_mode() == "topk"
    assert full_default.resolved_decode_routing_mode() == "topk"
    assert not full_default.uses_threshold

    # Mixed: threshold prefill + topk decode (both Full and Sparse configs)
    full_mixed = FullAttLoDConfig(
        enabled=True,
        routing_mode="topk",
        prefill_routing_mode="threshold",
        decode_routing_mode="topk",
        threshold_rule="region",
        region_threshold=16.0,
    )
    assert full_mixed.resolved_prefill_routing_mode() == "threshold"
    assert full_mixed.resolved_decode_routing_mode() == "topk"
    assert full_mixed.uses_threshold

    sparse_mixed = SparseAttLoDConfig(
        enabled=True,
        routing_mode="topk",
        prefill_routing_mode="threshold",
        decode_routing_mode="topk",
    )
    assert sparse_mixed.resolved_prefill_routing_mode() == "threshold"
    assert sparse_mixed.resolved_decode_routing_mode() == "topk"
    assert sparse_mixed.uses_threshold

    # Geometry forwarding + binding reservation requires threshold scratch
    geo_full = LoDGeometry.from_full_attn_config(full_mixed)
    assert geo_full.prefill_routing_mode == "threshold"
    assert geo_full.decode_routing_mode == "topk"
    assert geo_full.uses_threshold

    geo_adaptive = LoDGeometry.from_full_attn_config(
        FullAttLoDConfig(enabled=True, adaptive_min_active_tokens=8192)
    )
    assert geo_adaptive.min_active_tokens == 4096
    assert geo_adaptive.adaptive_min_active_tokens == 8192

    geo_sparse = LoDGeometry.from_sparse_config(sparse_mixed)
    assert geo_sparse.prefill_routing_mode == "threshold"
    assert geo_sparse.decode_routing_mode == "topk"
    assert geo_sparse.uses_threshold

    b_topk = FullAttLoDBinding(
        full_default,
        max_tokens=65536,
        max_queries=16384,
        heads=4,
        kv_heads=1,
        head_dim=512,
        query_dtype=torch.bfloat16,
        scale=512**-0.5,
        incremental=True,
        share_fast_scratch=True,
        reserve_fast_scratch=True,
    )
    b_mixed = FullAttLoDBinding(
        full_mixed,
        max_tokens=65536,
        max_queries=16384,
        heads=4,
        kv_heads=1,
        head_dim=512,
        query_dtype=torch.bfloat16,
        scale=512**-0.5,
        incremental=True,
        share_fast_scratch=True,
        reserve_fast_scratch=True,
    )
    assert b_mixed.supports_fast
    assert (
        b_mixed.reservation(16).fixed_bytes
        == b_topk.reservation(16).fixed_bytes + 16384 * 4 * 33 * 4
    )

    # Unsupported non-fast binding fails closed when either phase uses threshold
    with pytest.raises(NotImplementedError):
        FullAttLoDBinding(
            full_mixed,
            max_tokens=65536,
            max_queries=16384,
            heads=4,
            kv_heads=1,
            head_dim=256,
            query_dtype=torch.bfloat16,
            scale=256**-0.5,
            incremental=True,
            share_fast_scratch=True,
            reserve_fast_scratch=True,
        )

    # Invalid override values rejected
    with pytest.raises((ValueError, Exception)):
        FullAttLoDConfig(enabled=True, prefill_routing_mode="invalid")
    with pytest.raises((ValueError, Exception)):
        SparseAttLoDConfig(enabled=True, decode_routing_mode="invalid")
