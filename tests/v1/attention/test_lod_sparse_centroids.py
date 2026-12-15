# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Centroid pruning, causal fallback and native sparse refinement fixtures."""

import pytest
import torch

from vllm.v1.attention.lod.centroids import LoDCentroidHierarchy
from vllm.v1.attention.lod.progress import LoDCentroidProgress
from vllm.v1.attention.lod.session import SparseAttLoDSession
from vllm.v1.attention.lod.sparse_centroids import SparseAttLoDCentroidRouter
from vllm.v1.attention.lod.sparse_selector import SparseAttLoDSelector

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")


def state(unit=2):
    """Published two-centroid state: alternating units of orthogonal keys."""
    device = torch.device("cuda")
    h = LoDCentroidHierarchy(2, 2, 3, 2, device, key_scaling="mean")
    p = LoDCentroidProgress(h, unit, 16, 16)
    h.representatives.copy_(
        torch.tensor([[[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]], device=device).expand(
            2, -1, -1
        )
    )
    h.counts.copy_(torch.tensor([[4, 4, 0]], device=device).expand(2, -1))
    h.lengths.fill_(2)
    p.generation.fill_(5)
    p.wanted_generation.fill_(5)
    p.coverage.fill_(8)
    p.available.fill_(16)
    p.valid.fill_(1)
    p.unit_owners.fill_(-99)
    p.unit_owners[:, : 8 // unit] = torch.arange(8 // unit, device=device) % 2
    return p


def test_admission_to_router_graph_overflow_and_recovery():
    """Capture inactive state, then publish, overflow and recycle on replay."""
    device = torch.device("cuda")
    h = LoDCentroidHierarchy(1, 2, 2, 2, device, key_scaling="mean")
    p = LoDCentroidProgress(h, 2, 16, 2)
    router = SparseAttLoDCentroidRouter(p, 1, 2, 16, 2, 1)
    sums = torch.eye(2, device=device)[None] * 2
    rms = torch.full((1, 2), 2**0.5, device=device)
    counts = torch.full((1, 2), 2, device=device, dtype=torch.int32)
    targets = torch.full((1,), 2, device=device, dtype=torch.int32)
    q = torch.eye(2, device=device)[None]
    requests = torch.zeros(1, device=device, dtype=torch.int32)
    lengths = torch.tensor([12], device=device, dtype=torch.int32)

    def forward():
        p.update(sums, rms, counts, targets)
        return router.route(q, requests, lengths)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        forward()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = forward()
    p.wanted_generation.fill_(0)
    p.available.fill_(16)
    p.ends.fill_(4)
    graph.replay()
    assert result[:, :2].tolist() == [[1, 0], [0, 1]]
    p.ends.fill_(8)
    graph.replay()
    assert result[:, :4].tolist() == [[1, 0, 1, 0], [0, 1, 0, 1]]
    p.ends.fill_(12)
    graph.replay()
    assert p.status.item() == 2 and result.eq(1).all().item()
    p.wanted_generation.fill_(1)
    p.ends.fill_(4)
    sums.copy_(sums.flip(1))
    graph.replay()
    assert p.status.item() == 0
    assert result[:, :2].tolist() == [[0, 1], [1, 0]]


@pytest.mark.parametrize("unit", [1, 2, 4])
@pytest.mark.parametrize("block", [1, 2, 4])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("routes", [1, 3])
def test_centroid_membership_oracle(unit, block, weighted, routes):
    p = state(unit)
    router = SparseAttLoDCentroidRouter(
        p, 4, 2, 16, block, routes, weighted_heads=weighted
    )
    device = p.coverage.device
    q = torch.eye(2, device=device)[None].repeat(4, 1, 1)
    requests = torch.tensor([-1, 0, 1, 0], device=device, dtype=torch.int32)
    lengths = torch.tensor([8, 4, 12, 16], device=device, dtype=torch.int32)
    weights = (
        torch.tensor([[-1.0, 2.0]], device=device).expand(4, -1).contiguous()
        if weighted
        else None
    )
    actual = router.route(q, requests, lengths, weights).cpu()
    expected = torch.ones_like(actual)
    for query in (2, 3):
        for head in range(router.out_heads):
            chosen = {0, 1} if routes > 1 else {1 if weighted else head}
            for b in range(router.capacity):
                overlap = range(b * block // unit, ((b + 1) * block + unit - 1) // unit)
                expected[query * router.out_heads + head, b] = (
                    b + 1
                ) * block > 8 or any(u % 2 in chosen for u in overlap)
    torch.testing.assert_close(actual, expected)
    if routes == 3:
        assert router.ids[2 * router.out_heads :, 2].eq(-1).all().item()


@pytest.mark.parametrize(
    "failure",
    [
        "invalid",
        "status1",
        "status2",
        "status4",
        "generation",
        "inactive",
        "future",
        "empty",
        "counts",
        "nan",
        "unavailable",
    ],
)
def test_centroid_fallback_replay(failure):
    p = state()
    router = SparseAttLoDCentroidRouter(p, 1, 2, 16, 2, 1)
    device = p.coverage.device
    q = torch.eye(2, device=device)[None]
    req = torch.zeros(1, device=device, dtype=torch.int32)
    lengths = torch.tensor([8], device=device, dtype=torch.int32)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        router.route(q, req, lengths)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        mask = router.route(q, req, lengths)
    assert not mask[:, :4].all().item()
    if failure == "invalid":
        p.valid.zero_()
    elif failure.startswith("status"):
        p.status.fill_(int(failure[-1]))
    elif failure == "generation":
        p.wanted_generation.add_(1)
    elif failure == "inactive":
        p.wanted_generation.fill_(-1)
    elif failure == "future":
        lengths.fill_(4)
    elif failure == "empty":
        p.hierarchy.lengths.zero_()
    elif failure == "counts":
        p.hierarchy.counts.zero_()
    elif failure == "nan":
        p.hierarchy.representatives.fill_(float("nan"))
    else:
        p.available.fill_(4)
    graph.replay()
    assert mask.eq(1).all().item()


@pytest.mark.parametrize(
    "options",
    [
        {"queries": 0},
        {"queries": 65536},
        {"max_tokens": 32},
        {"route_count": 0},
        {"route_count": 4},
        {"weighted_heads": "yes"},
    ],
)
def test_centroid_router_rejects_invalid_geometry(options):
    args = dict(queries=1, heads=2, max_tokens=16, sparse_block_size=2, route_count=1)
    args.update(options)
    with pytest.raises(ValueError):
        SparseAttLoDCentroidRouter(state(), **args)


@pytest.mark.parametrize(
    "options",
    [
        {"chunk_size": 4},
        {"refinement": "none"},
        {"key_scaling": "rms"},
        {"heads": 1},
        {"weighted": True},
        {"rms_scale_max": 2.5},
    ],
)
def test_centroid_selector_rejects_incompatible_gate(options):
    p = state()
    router = SparseAttLoDCentroidRouter(p, 1, 2, 16, 2, 1)
    args = dict(
        queries=1,
        heads=2,
        head_dim=2,
        max_tokens=16,
        block_size=4,
        page_size=2,
        sparse_block_size=2,
        candidate_k=8,
        top_k=2,
        device=p.coverage.device,
        key_scaling="mean",
        centroid_router=router,
    )
    args.update(options)
    with pytest.raises(ValueError, match="centroid gate"):
        SparseAttLoDSelector(**args)


@pytest.mark.parametrize("refinement", ["token", "page"])
@pytest.mark.parametrize("sink", [0, 1])
def test_centroid_selector_refinement_and_fallback(refinement, sink):
    p = state()
    device = p.coverage.device
    router = SparseAttLoDCentroidRouter(p, 4, 2, 16, 2, 1)
    selector = SparseAttLoDSelector(
        4,
        2,
        2,
        16,
        4,
        2,
        2,
        8,
        2,
        device,
        key_scaling="mean",
        refinement=refinement,
        sink_blocks=sink,
        centroid_router=router,
    )
    session = SparseAttLoDSession(selector, 4, summary_dtype=torch.float32)
    logical = torch.tensor(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [10.0, 1.0],
            [-10.0, 1.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
        ]
        + [[2.0, 2.0]] * 8,
        device=device,
    )
    keys = logical.reshape(4, 4, 2)
    q = torch.eye(2, device=device)[None].repeat(4, 1, 1)
    table = torch.arange(4, device=device, dtype=torch.int32)[None].repeat(2, 1)
    requests = torch.tensor([0, 0, 1, -1], device=device, dtype=torch.int32)
    lengths = torch.tensor([4, 8, 9, 12], device=device, dtype=torch.int32)
    valid = torch.full((4,), 4, device=device, dtype=torch.int32)
    actual = session.forward_decode(q, keys, table, requests, lengths, valid).cpu()
    expected = torch.full_like(actual, -1)
    for query, length in enumerate([4, 8, 9]):
        for head in range(2):
            ranking = []
            for b in range((length + 1) // 2):
                required = b < sink or 2 * b + 2 > length
                if length >= 8 and b < 4 and b % 2 != head and not required:
                    continue
                scores = logical[2 * b : min(2 * b + 2, length), head].cpu()
                score = (
                    scores.max().item()
                    if refinement == "token"
                    else scores.mean().item()
                )
                if b < sink or (refinement == "page" and 2 * b + 2 > length):
                    score = float("inf")
                ranking.append((score, b))
            ids = [b for _, b in sorted(ranking, key=lambda x: (-x[0], x[1]))[:2]]
            expected[query, head, : len(ids)] = torch.tensor(ids)
    torch.testing.assert_close(actual, expected)
    # Invalid transaction must produce precisely the page baseline, not stale pruning.
    p.status.fill_(2)
    fallback = session.forward_decode(q, keys, table, requests, lengths, valid).clone()
    selector.centroid_router = None
    baseline = session.forward_decode(q, keys, table, requests, lengths, valid)
    torch.testing.assert_close(fallback, baseline)
