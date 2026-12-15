# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check the CPU reservation against independently enumerated owned GPU tensors."""

import pytest
import torch

from vllm.v1.attention.lod.admission import LoDCentroidAdmission
from vllm.v1.attention.lod.centroids import LoDCentroidHierarchy
from vllm.v1.attention.lod.progress import LoDCentroidProgress
from vllm.v1.attention.lod.reservation import LoDReservation
from vllm.v1.attention.lod.sparse_centroids import SparseAttLoDCentroidRouter

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")


@pytest.mark.parametrize("summary_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("unit_tokens", [1, 2, 4])
@pytest.mark.parametrize("sparse_block_size", [2, 4])
def test_centroid_chain_owned_bytes(
    summary_dtype, weighted, unit_tokens, sparse_block_size
):
    h = LoDCentroidHierarchy(
        2, 2, 3, 3, torch.device("cuda"), summary_dtype=summary_dtype
    )
    p = LoDCentroidProgress(h, unit_tokens, 24, 5)
    admission = LoDCentroidAdmission(p, min_centroids=1, growth_factor=1.0)
    router = SparseAttLoDCentroidRouter(
        p, 4, 2, 24, sparse_block_size, 2, weighted_heads=weighted
    )
    seen = set()

    def owned(obj):
        if id(obj) in seen:
            return 0
        seen.add(id(obj))
        if isinstance(obj, torch.Tensor):
            return obj.numel() * obj.element_size()
        if type(obj).__module__.startswith("vllm.v1.attention.lod."):
            return sum(owned(value) for value in vars(obj).values())
        return 0

    actual = owned(admission) + owned(router)
    reserved = LoDReservation.sparse_centroids(
        request_capacity=2,
        admission_units=2,
        centroid_capacity=3,
        head_dim=3,
        summary_bytes=summary_dtype.itemsize,
        unit_tokens=unit_tokens,
        max_tokens=24,
        max_posts=5,
        query_tile=4,
        heads=2,
        sparse_block_size=sparse_block_size,
        route_count=2,
        weighted_heads=weighted,
    )
    assert reserved.fixed_bytes == actual
    assert reserved.bytes_per_block == 0
    # Advancing/routing must not attach additional lazily allocated tensors.
    device = h.sums.device
    admission.advance(
        torch.full((2, p.max_units, 3), float(unit_tokens), device=device),
        torch.full((2, p.max_units), float(unit_tokens), device=device),
        torch.full((2, p.max_units), unit_tokens, device=device, dtype=torch.int32),
        torch.full((2,), 2 * unit_tokens, device=device, dtype=torch.int32),
        torch.zeros(2, device=device, dtype=torch.int64),
    )
    router.route(
        torch.ones(4, 2, 3, device=device),
        torch.zeros(4, device=device, dtype=torch.int32),
        torch.full((4,), 2 * unit_tokens, device=device, dtype=torch.int32),
        torch.ones(4, 2, device=device) if weighted else None,
    )
    seen.clear()
    assert owned(admission) + owned(router) == actual
