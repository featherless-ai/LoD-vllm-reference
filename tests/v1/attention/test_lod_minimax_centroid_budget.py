# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reference route expansion, mandatory-window accounting and graph replay."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


def _router(owners, block, minimum, local=0):
    from vllm.v1.attention.lod.centroids import LoDCentroidHierarchy
    from vllm.v1.attention.lod.minimax import SparseAttLoDMiniMaxCentroidRouter
    from vllm.v1.attention.lod.progress import LoDCentroidProgress

    device = torch.device("cuda")
    h = LoDCentroidHierarchy(1, 1, 4, 4, device, key_scaling="mean")
    p = LoDCentroidProgress(h, 1, len(owners), len(owners))
    ownership = torch.tensor(owners, device=device, dtype=torch.int32)
    counts = torch.bincount(ownership.long(), minlength=4).to(torch.int32)
    h.counts[0].copy_(counts)
    h.sums[0].copy_(torch.eye(4, device=device) * counts[:, None])
    h.representatives[0].copy_(torch.eye(4, device=device))
    h.lengths.fill_(4)
    p.generation.fill_(17)
    p.wanted_generation.fill_(17)
    p.coverage.fill_(len(owners))
    p.available.fill_(len(owners))
    p.valid.fill_(1)
    p.status.zero_()
    p.unit_owners[0].copy_(ownership)
    router = SparseAttLoDMiniMaxCentroidRouter(
        p, 1, 1, len(owners), block, 1, minimum_blocks=minimum, local_blocks=local
    )
    q = torch.tensor([[[4.0, 3.0, 2.0, 1.0]]], device=device)
    requests = torch.zeros(1, device=device, dtype=torch.int32)
    lengths = torch.tensor([len(owners)], device=device, dtype=torch.int32)
    return router, q, requests, lengths


@pytest.mark.parametrize(
    "block,minimum,local,owners,expected",
    [
        (1, 2, 0, [0, 1, 2, 3, 0, 1, 2, 3], [1, 0, 0, 0, 1, 0, 0, 0]),
        (1, 3, 0, [0, 1, 2, 3, 0, 1, 2, 3], [1, 1, 1, 0, 1, 1, 1, 0]),
        (1, 3, 1, [0, 1, 2, 3, 0, 1, 2, 3], [1, 0, 0, 0, 1, 0, 0, 1]),
        # Distinct routed pages share native blocks: even the expanded set cannot
        # fill three native blocks, so the reference falls back to all four.
        (2, 3, 0, [0, 1, 2, 3, 3, 3, 3, 3], [1, 1, 1, 1]),
    ],
)
def test_minimax_two_budget_replay(block, minimum, local, owners, expected):
    router, q, requests, lengths = _router(owners, block, minimum, local)
    router.route(q, requests, lengths)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        allowed = router.route(q, requests, lengths)
    graph.replay()
    torch.testing.assert_close(
        allowed.cpu()[0], torch.tensor(expected, dtype=torch.uint8)
    )
    if block == 2:
        q.copy_(torch.tensor([[[1.0, 2.0, 3.0, 4.0]]], device="cuda"))
        graph.replay()
        torch.testing.assert_close(
            allowed.cpu()[0], torch.tensor([0, 1, 1, 1], dtype=torch.uint8)
        )
        q.copy_(torch.tensor([[[4.0, 3.0, 2.0, 1.0]]], device="cuda"))
        router.progress.coverage.fill_(4)
        graph.replay()
        torch.testing.assert_close(
            allowed.cpu()[0], torch.tensor([1, 0, 1, 1], dtype=torch.uint8)
        )
    router.progress.wanted_generation.fill_(18)
    graph.replay()
    assert (allowed == 1).all()  # stale generation always falls back


def test_minimax_budget_counts_across_tiles():
    router, q, requests, lengths = _router([i % 4 for i in range(1024)], 1, 200)
    allowed = router.route(q, requests, lengths)
    expected = (torch.arange(1024) % 4 == 0).to(torch.uint8)
    # 256 original-route blocks already fill the global budget. A per-tile
    # count of only64 must not spuriously choose all four expanded routes.
    torch.testing.assert_close(allowed.cpu()[0], expected)


def test_minimax_partial_block_safety():
    router, q, requests, lengths = _router([0, 0, 1, 1, 2, 2, 3, 3], 2, 2)
    lengths.fill_(7)
    router.progress.coverage.fill_(7)
    router.progress.available.fill_(7)
    router.progress.hierarchy.counts[0, 3] = 1
    router.progress.hierarchy.sums[0, 3] *= 0.5
    # Core's mandatory partial block survives even with no local window. This
    # intentionally remains safer than the reference's fully-covered edge case.
    allowed = router.route(q, requests, lengths)
    torch.testing.assert_close(
        allowed.cpu()[0], torch.tensor([1, 0, 0, 1], dtype=torch.uint8)
    )


def test_minimax_empty_routes_are_conservative():
    router, q, requests, lengths = _router([0, 0, 1, 1, 2, 2, 3, 3], 2, 2, local=2)
    router.progress.hierarchy.counts.zero_()
    assert (router.route(q, requests, lengths) == 1).all()


def test_minimax_owner_tile_bound():
    with pytest.raises(ValueError, match="owner tile exceeds 65536"):
        _router([0, 1, 2, 3, 0, 1, 2, 3], 512, 3)


def test_minimax_expanded_route_reservation():
    from vllm.v1.attention.lod.admission import LoDCentroidAdmission
    from vllm.v1.attention.lod.reservation import LoDReservation

    router, q, requests, lengths = _router([0, 1, 2, 3, 0, 1, 2, 3], 1, 3)
    admission = LoDCentroidAdmission(
        router.progress, min_centroids=1, growth_factor=1.0
    )
    assert router.base_routes == 1 and router.route_count == 3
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

    reserved = LoDReservation.sparse_centroids(
        request_capacity=1,
        admission_units=1,
        centroid_capacity=4,
        head_dim=4,
        summary_bytes=2,
        unit_tokens=1,
        max_tokens=8,
        max_posts=8,
        query_tile=1,
        heads=1,
        sparse_block_size=1,
        route_count=3,
    )
    assert owned(admission) + owned(router) == reserved.fixed_bytes
    router.route(q, requests, lengths)
    seen.clear()
    assert owned(admission) + owned(router) == reserved.fixed_bytes


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_minimax_threshold_bitmask_routing_and_reservation():
    """Verify O(1) uint32 bitmask threshold routing, fallback, and byte budget."""
    from vllm.v1.attention.lod.admission import LoDCentroidAdmission
    from vllm.v1.attention.lod.centroids import LoDCentroidHierarchy
    from vllm.v1.attention.lod.minimax import SparseAttLoDMiniMaxCentroidRouter
    from vllm.v1.attention.lod.progress import LoDCentroidProgress
    from vllm.v1.attention.lod.reservation import LoDReservation

    device = torch.device("cuda")
    hier = LoDCentroidHierarchy(
        1, 1, 4, 4, device, key_scaling="mean", assignment_mode="coherence"
    )
    prog = LoDCentroidProgress(hier, 1, 8, 8)
    adm = LoDCentroidAdmission(prog, min_centroids=4, growth_factor=1.0)
    router = SparseAttLoDMiniMaxCentroidRouter(
        prog,
        1,
        1,
        8,
        1,
        1,
        minimum_blocks=2,
        scale=1.0,
        routing_mode="threshold",
        threshold_rule="region",
        region_threshold=2.0,
    )
    # Exact reservation accounting with coherence=True and threshold=True
    seen = set()

    def owned(obj):
        if id(obj) in seen:
            return 0
        seen.add(id(obj))
        if isinstance(obj, torch.Tensor):
            return obj.numel() * obj.element_size()
        if type(obj).__module__.startswith("vllm.v1.attention.lod."):
            return sum(owned(v) for v in vars(obj).values())
        return 0

    reserved = LoDReservation.sparse_centroids(
        request_capacity=1,
        admission_units=1,
        centroid_capacity=4,
        head_dim=4,
        summary_bytes=2,
        unit_tokens=1,
        max_tokens=8,
        max_posts=8,
        query_tile=1,
        heads=1,
        sparse_block_size=1,
        route_count=2,
        coherence=True,
        threshold=True,
    )
    assert owned(adm) + owned(router) == reserved.fixed_bytes

    # Populate 4 distinct orthogonal centroids covering 8 blocks (2 blocks each)
    eye = torch.eye(4, device=device, dtype=torch.float32)
    keys = torch.cat([eye, eye], dim=0).unsqueeze(1)  # [8, 1, 4]
    table = torch.arange(8, device=device, dtype=torch.int32).unsqueeze(0)
    lengths = torch.tensor([8], device=device, dtype=torch.int32)
    gens = torch.ones(1, device=device, dtype=torch.int64)
    for _ in range(8):
        adm.advance_native(keys, table, lengths, gens, null_block_id=-1)

    # Strong query aligned with centroid 0 -> opens blocks 0 and 4 (2 >= minimum_blocks)
    q = torch.tensor([[[8.0, 0.0, 0.0, 0.0]]], device=device)
    req = torch.zeros(1, device=device, dtype=torch.int32)
    allowed = router.route(q, req, lengths)[0].cpu().tolist()
    assert allowed == [1, 0, 0, 0, 1, 0, 0, 0]

    # Uniform zero query -> 0 centroids exceed c=2.0 -> falls back to all-open
    q_zero = torch.zeros_like(q)
    allowed_fb = router.route(q_zero, req, lengths)[0].cpu().tolist()
    assert allowed_fb == [1] * 8
