# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device scheduling/gathering against manually staged admission transactions."""

import math

import pytest
import torch

from vllm.v1.attention.lod.admission import LoDCentroidAdmission
from vllm.v1.attention.lod.centroids import LoDCentroidHierarchy
from vllm.v1.attention.lod.progress import LoDCentroidProgress

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")


def make():
    h = LoDCentroidHierarchy(2, 2, 4, 3, torch.device("cuda"), key_scaling="mean")
    return LoDCentroidProgress(h, 2, 16, 16)


def test_admission_matches_manually_staged_transactions():
    p, ref = make(), make()
    admission = LoDCentroidAdmission(p, min_centroids=1, growth_factor=2.0)
    device = p.coverage.device
    torch.manual_seed(6)
    sums = torch.randn(2, 8, 3, device=device)
    rms = sums.square().mean(-1).sqrt()
    counts = torch.full((2, 8), 2, device=device, dtype=torch.int32)
    for step, (lens, gens) in enumerate(
        [
            ([0, 4], [0, 0]),
            ([4, 8], [0, 0]),
            ([8, 8], [0, 0]),
            ([12, 6], [0, 1]),
            ([12, 6], [0, 1]),
            ([16, 6], [0, 1]),
            ([16, 6], [1, 1]),
        ]
    ):
        if step == 5:
            counts[0, 6] = 1  # A hole inside the next advertised complete batch.
        staged = torch.zeros(2, 2, 3, device=device)
        staged_rms = torch.zeros(2, 2, device=device)
        staged_count = torch.zeros(2, 2, device=device, dtype=torch.int32)
        targets = torch.empty(2, device=device, dtype=torch.int32)
        for row in range(2):
            base = (
                ref.coverage[row].item()
                if ref.generation[row].item() == gens[row]
                else 0
            )
            ready = base + 4 <= lens[row]
            end = base + 4 if ready else base
            start = base // 2
            complete = ready and counts[row, start : start + 2].eq(2).all().item()
            ref.wanted_generation[row] = gens[row]
            ref.ends[row] = end
            ref.available[row] = -1 if ready and not complete else lens[row]
            targets[row] = min(4, max(1, math.ceil(2 * math.sqrt(end))))
            if complete:
                staged[row] = sums[row, start : start + 2]
                staged_rms[row] = rms[row, start : start + 2]
                staged_count[row] = counts[row, start : start + 2]
        ref.update(staged, staged_rms, staged_count, targets)
        admission.advance(
            sums,
            rms,
            counts,
            torch.tensor(lens, device=device, dtype=torch.int32),
            torch.tensor(gens, device=device, dtype=torch.int64),
        )
        for name in ("coverage", "status", "valid", "generation", "posting_counts"):
            torch.testing.assert_close(getattr(p, name), getattr(ref, name))
        for name in ("sums", "rms", "counts", "lengths", "representatives"):
            torch.testing.assert_close(
                getattr(p.hierarchy, name), getattr(ref.hierarchy, name)
            )
        for row in range(2):
            n = p.coverage[row].item() // 2
            torch.testing.assert_close(p.unit_owners[row, :n], ref.unit_owners[row, :n])


def test_page_admission_graph_and_padded_slots():
    from vllm.v1.attention.lod.config import LoDGeometry
    from vllm.v1.attention.lod.pages import LoDPageBuffers

    p = make()
    a = LoDCentroidAdmission(p, min_centroids=1, growth_factor=1e30)
    device = p.coverage.device
    cfg = LoDGeometry(
        allocation_block_size=4,
        kernel_block_size=4,
        page_size=2,
        chunk_size=2,
        page_cache_policy="rebuild",
        key_scaling="mean",
        summary_dtype="fp32",
    )
    pages = LoDPageBuffers(2, 16, 3, cfg, device)
    keys = torch.arange(48, device=device, dtype=torch.float32).reshape(4, 4, 3)
    table = torch.tensor([[2, 0, 3, 1]], device=device, dtype=torch.int32)
    lengths = torch.zeros(1, device=device, dtype=torch.int32)
    generations = torch.full((1,), -1, device=device, dtype=torch.int64)

    def forward():
        pages.rebuild(keys, table, lengths)
        a.advance(pages.key_sum, pages.key_rms_sum, pages.count, lengths, generations)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        forward()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        forward()
    generations.fill_(0)
    lengths.fill_(3)
    graph.replay()
    assert p.coverage.tolist() == [0, 0]  # Partial batch remains an uncovered tail.
    lengths.fill_(8)
    graph.replay()
    assert p.coverage.tolist() == [4, 0]
    assert a.targets.tolist() == [4, 1]  # Clamp huge growth before int conversion.
    torch.testing.assert_close(p.hierarchy.sums[0].sum(0), keys[2].sum(0))
    graph.replay()
    assert p.coverage.tolist() == [8, 0]
    torch.testing.assert_close(p.hierarchy.sums[0].sum(0), keys[[2, 0]].sum((0, 1)))
    lengths.fill_(2)  # Truncating without a new generation must fail closed.
    graph.replay()
    assert p.status.tolist() == [1, 0] and p.valid.tolist() == [0, 0]
    generations.fill_(1)
    graph.replay()
    assert p.coverage.tolist() == [0, 0] and p.status.tolist() == [0, 0]


@pytest.mark.parametrize("length,count", [(-1, 2), (17, 2), (4, 1), (4, 3)])
def test_invalid_available_prefix_fails_before_clustering(length, count):
    p = make()
    a = LoDCentroidAdmission(p, min_centroids=1, growth_factor=1.0)
    device = p.coverage.device
    # Wider source storage and int64 lengths are supported.
    a.advance(
        torch.ones(2, 10, 3, device=device),
        torch.ones(2, 10, device=device),
        torch.full((2, 10), count, device=device, dtype=torch.int32),
        torch.tensor([length], device=device, dtype=torch.int64),
        torch.zeros(1, device=device, dtype=torch.int64),
    )
    assert p.status.tolist() == [1, 0]
    assert p.coverage.tolist() == [0, 0]
    assert p.hierarchy.counts.sum().item() == 0


@pytest.mark.parametrize(
    "bad",
    ["source_width", "source_dtype", "strides", "too_many_rows", "generation_dtype"],
)
def test_admission_metadata_rejection_preserves_state(bad):
    p = make()
    a = LoDCentroidAdmission(p, min_centroids=1, growth_factor=1.0)
    device = p.coverage.device
    sums = torch.ones(2, 8, 3, device=device)
    rms = torch.ones(2, 8, device=device)
    counts = torch.full((2, 8), 2, device=device, dtype=torch.int32)
    lengths = torch.full((2,), 8, device=device, dtype=torch.int32)
    generations = torch.zeros(2, device=device, dtype=torch.int64)
    if bad == "source_width":
        sums = sums[:, :7].contiguous()
    elif bad == "source_dtype":
        sums = sums.double()
    elif bad == "strides":
        sums = torch.ones(2, 8, 6, device=device)[..., ::2]
    elif bad == "too_many_rows":
        lengths = torch.zeros(3, device=device, dtype=torch.int32)
        generations = torch.zeros(3, device=device, dtype=torch.int64)
    else:
        generations = generations.int()
    with pytest.raises(ValueError):
        a.advance(sums, rms, counts, lengths, generations)
    assert p.generation.tolist() == [-1, -1]
    assert p.coverage.tolist() == [0, 0]


def test_wider_sources_and_empty_active_batch():
    p = make()
    a = LoDCentroidAdmission(p, min_centroids=1, growth_factor=1.0)
    device = p.coverage.device
    sums = torch.arange(60, device=device, dtype=torch.float32).reshape(2, 10, 3)
    rms = torch.ones(2, 10, device=device)
    counts = torch.full((2, 10), 2, device=device, dtype=torch.int32)
    a.advance(
        sums,
        rms,
        counts,
        torch.full((2,), 4, device=device, dtype=torch.int64),
        torch.zeros(2, device=device, dtype=torch.int64),
    )
    torch.testing.assert_close(a.sums, sums[:, :2])
    assert p.coverage.tolist() == [4, 4]
    a.advance(
        sums,
        rms,
        counts,
        torch.empty(0, device=device, dtype=torch.int64),
        torch.empty(0, device=device, dtype=torch.int64),
    )
    assert p.valid.tolist() == [0, 0]
    assert p.coverage.tolist() == [4, 4]


@pytest.mark.parametrize("minimum", [0, 5, True])
def test_admission_minimum_validation(minimum):
    with pytest.raises(ValueError):
        LoDCentroidAdmission(make(), min_centroids=minimum, growth_factor=1.0)


@pytest.mark.parametrize("growth", [0, -1, float("nan"), float("inf"), True, 10**500])
def test_admission_growth_validation(growth):
    with pytest.raises(ValueError):
        LoDCentroidAdmission(make(), min_centroids=1, growth_factor=growth)
