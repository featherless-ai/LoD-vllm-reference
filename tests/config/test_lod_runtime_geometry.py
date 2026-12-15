# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runtime LoD geometry must preserve active tiers and parent block addressing."""

import pytest

from vllm.config.attention import FullAttLoDConfig, SparseAttLoDConfig
from vllm.v1.attention.lod.config import LoDGeometry


def test_default_geometry():
    sparse = LoDGeometry.from_sparse_config(SparseAttLoDConfig())
    assert sparse.pages_per_kernel_block == 2
    assert sparse.pages_per_allocation_block == 4
    assert sparse.kernel_blocks_per_allocation_block == 2
    assert not sparse.has_values
    full = LoDGeometry.from_full_attn_config(FullAttLoDConfig())
    assert full.page_size == 16 and full.chunk_size == 64
    assert full.kernel_blocks_per_chunk == 4 and full.has_values


@pytest.mark.parametrize(
    "page,chunk,unit",
    [(False, False, 1), (True, False, 16), (True, True, 64), (False, True, 64)],
)
def test_centroid_source_units(page, chunk, unit):
    cfg = SparseAttLoDConfig(
        page_enabled=page,
        page_size=16,
        chunk_enabled=chunk,
        chunk_size=64,
        centroid_enabled=True,
    )
    geometry = LoDGeometry.from_sparse_config(cfg)
    assert geometry.centroid_unit_size == unit
    assert geometry.units_per_centroid_update == 128 // unit
    if not chunk:
        assert geometry.chunk_size == geometry.page_size
    assert geometry.target_centroids(unit - 1) == 0
    assert geometry.target_centroids(unit) == 1
    assert geometry.target_centroids(128) == 128 // unit
    if not page:
        assert geometry.page_size == 1  # Tier 0 tokens, not parent blocks.


@pytest.mark.parametrize("allocation,kernel", [(16, 128), (192, 128)])
def test_parent_blocks_are_not_silently_resized(allocation, kernel):
    with pytest.raises(ValueError, match="allocation_block_size"):
        LoDGeometry.from_sparse_config(
            SparseAttLoDConfig(),
            allocation_block_size=allocation,
            kernel_block_size=kernel,
        )


def test_chunk_alignment():
    # Page size divides 96, but a 64-token chunk neither packs within nor spans it.
    cfg = SparseAttLoDConfig(page_size=16, chunk_enabled=True, chunk_size=64)
    with pytest.raises(ValueError, match="whole blocks"):
        LoDGeometry.from_sparse_config(
            cfg, allocation_block_size=192, kernel_block_size=96
        )
    cfg = SparseAttLoDConfig(page_size=64, chunk_enabled=True, chunk_size=256)
    geometry = LoDGeometry.from_sparse_config(cfg)
    assert geometry.chunk_size == 256
    assert geometry.kernel_blocks_per_chunk == 2
    cached = SparseAttLoDConfig(
        page_size=64, chunk_enabled=True, chunk_size=256, chunk_cache_policy="cache"
    )
    with pytest.raises(ValueError, match="allocation blocks"):
        LoDGeometry.from_sparse_config(
            cached, allocation_block_size=384, kernel_block_size=128
        )
    with pytest.raises(ValueError, match="page_size"):
        LoDGeometry.from_full_attn_config(FullAttLoDConfig(page_size=32))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"centroid_growth_factor": float("nan")},
        {"centroid_growth_factor": float("inf")},
        {"rms_scale_max": float("nan")},
        {"rms_scale_max": True},
        {"page_enabled": False},
        {"chunk_enabled": False, "chunk_size": 128},
        {"page_enabled": False, "page_size": 1, "chunk_size": 1, "refinement": "page"},
        {"centroid_enabled": 1},
        {"page_size": 3},
    ],
)
def test_invalid_runtime_geometry(kwargs):
    with pytest.raises(ValueError):
        LoDGeometry(**kwargs)
