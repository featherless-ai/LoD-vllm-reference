# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exactly-once admission, slot recycling, and fail-closed overflow tests."""

import pytest
import torch

from vllm.v1.attention.lod.centroids import LoDCentroidHierarchy
from vllm.v1.attention.lod.progress import LoDCentroidProgress

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


def test_progress_graph_replay_and_recycle():
    """Capture inactive slots; replay new, repeated, advanced and recycled slots."""
    device = torch.device("cuda")
    hierarchy = LoDCentroidHierarchy(2, 2, 3, 4, device)
    progress = LoDCentroidProgress(hierarchy, unit_tokens=2, max_tokens=32, max_posts=8)
    sums = torch.ones(2, 2, 4, device=device) * 2
    rms = torch.ones(2, 2, device=device) * 2
    counts = torch.full((2, 2), 2, device=device, dtype=torch.int32)
    targets = torch.ones(2, device=device, dtype=torch.int32)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        progress.update(sums, rms, counts, targets)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        progress.update(sums, rms, counts, targets)
    progress.wanted_generation.fill_(10)
    progress.available.fill_(32)
    progress.ends.fill_(4)
    graph.replay()
    assert progress.valid.tolist() == [1, 1]
    assert progress.coverage.tolist() == [4, 4]
    assert hierarchy.counts[:, 0].tolist() == [4, 4]
    assert progress.postings[:, 0, :2].tolist() == [[0, 1], [0, 1]]
    assert progress.unit_owners[:, :2].tolist() == [[0, 0], [0, 0]]
    graph.replay()
    assert hierarchy.counts[:, 0].tolist() == [4, 4]
    assert progress.posting_counts[:, 0].tolist() == [2, 2]
    progress.ends.fill_(8)
    graph.replay()
    assert hierarchy.counts[:, 0].tolist() == [8, 8]
    assert progress.postings[:, 0, :4].tolist() == [[0, 1, 2, 3], [0, 1, 2, 3]]
    assert progress.unit_owners[:, :4].tolist() == [[0] * 4, [0] * 4]
    # Slot 0 is inactive; slot 1 changes identity before a complete batch exists.
    progress.wanted_generation.copy_(torch.tensor([-1, 11], device=device))
    progress.ends[1] = 0
    graph.replay()
    assert progress.valid.tolist() == [0, 0]
    assert hierarchy.lengths.tolist() == [1, 0]
    progress.ends[1] = 4
    graph.replay()
    assert progress.valid.tolist() == [0, 1]
    assert hierarchy.counts[1].tolist() == [4, 0, 0]
    assert progress.posting_counts[1].tolist() == [2, 0, 0]
    assert progress.status.tolist() == [0, 0]


def test_posting_overflow_invalidates_and_latches():
    """No partial publication, no continued mutation, and explicit recovery."""
    device = torch.device("cuda")
    hierarchy = LoDCentroidHierarchy(1, 2, 2, 3, device)
    progress = LoDCentroidProgress(hierarchy, 1, 32, 3)
    sums = torch.ones(1, 2, 3, device=device)
    rms = torch.ones(1, 2, device=device)
    counts = torch.ones(1, 2, device=device, dtype=torch.int32)
    targets = torch.ones(1, device=device, dtype=torch.int32)
    progress.wanted_generation.fill_(0)
    progress.available.fill_(32)
    progress.ends.fill_(2)
    progress.update(sums, rms, counts, targets)
    before = progress.postings[:, :, :2].clone()
    owners = progress.unit_owners.clone()
    progress.ends.fill_(4)
    progress.update(sums, rms, counts, targets)
    assert progress.status.item() == 2
    assert progress.valid.item() == 0
    assert progress.coverage.item() == 2
    assert progress.posting_counts[0, 0].item() == 2
    torch.testing.assert_close(progress.postings[:, :, :2], before)
    torch.testing.assert_close(progress.unit_owners, owners)
    invalid_sums = hierarchy.sums.clone()
    progress.update(sums, rms, counts, targets)
    torch.testing.assert_close(hierarchy.sums, invalid_sums)
    assert progress.status.item() == 2
    progress.wanted_generation.fill_(1)
    progress.ends.fill_(2)
    progress.update(sums, rms, counts, targets)
    assert progress.status.item() == 0
    assert progress.valid.item() == 1
    assert hierarchy.counts[0, 0].item() == 2


@pytest.mark.parametrize("end,available", [(4, 32), (2, 1), (-1, 32), (34, 40)])
def test_invalid_admission(end, available):
    """Gaps, unavailable input and invalid ranges fail before clustering."""
    device = torch.device("cuda")
    hierarchy = LoDCentroidHierarchy(1, 2, 2, 3, device)
    progress = LoDCentroidProgress(hierarchy, 1, 32, 8)
    sums = torch.ones(1, 2, 3, device=device)
    rms = torch.ones(1, 2, device=device)
    counts = torch.ones(1, 2, device=device, dtype=torch.int32)
    targets = torch.ones(1, device=device, dtype=torch.int32)
    progress.wanted_generation.fill_(0)
    progress.ends.fill_(end)
    progress.available.fill_(available)
    progress.unit_owners.fill_(-7)
    progress.update(sums, rms, counts, targets)
    assert progress.status.item() == 1
    assert progress.valid.item() == 0
    assert hierarchy.counts.sum().item() == 0
    assert progress.unit_owners.eq(-7).all().item()


def test_invalid_assignment_preserves_inverse_index(monkeypatch):
    """Fault injection verifies fail-closed publication after statistics mutate."""
    device = torch.device("cuda")
    h = LoDCentroidHierarchy(1, 2, 2, 3, device)
    p = LoDCentroidProgress(h, 1, 32, 8)
    p.unit_owners.fill_(-7)
    p.wanted_generation.fill_(0)
    p.ends.fill_(2)
    p.available.fill_(32)
    original = h.update

    def corrupt(*args):
        assignments = original(*args)
        assignments.fill_(-1)
        return assignments

    monkeypatch.setattr(h, "update", corrupt)
    p.update(
        torch.ones(1, 2, 3, device=device),
        torch.ones(1, 2, device=device),
        torch.ones(1, 2, device=device, dtype=torch.int32),
        torch.ones(1, device=device, dtype=torch.int32),
    )
    assert p.status.item() == 4 and p.valid.item() == 0
    assert p.coverage.item() == 0
    assert p.unit_owners.eq(-7).all().item()


def test_inverse_postings_match_all_centroids_and_recycled_prefix():
    """Independent inverse construction checks publication across centroid CTAs."""
    device = torch.device("cuda")
    torch.manual_seed(151)
    h = LoDCentroidHierarchy(2, 4, 4, 8, device)
    p = LoDCentroidProgress(h, 2, 128, 64)
    p.unit_owners.fill_(-7)
    p.wanted_generation.fill_(9)
    p.available.fill_(128)
    counts = torch.full((2, 4), 2, device=device, dtype=torch.int32)
    targets = torch.full((2,), 4, device=device, dtype=torch.int32)

    def check():
        for row in range(2):
            units = p.coverage[row].item() // 2
            assert p.posting_counts[row].sum().item() == units
            inverse = torch.full((units,), -1, dtype=torch.int32)
            for centroid in range(4):
                n = p.posting_counts[row, centroid].item()
                ids = p.postings[row, centroid, :n].cpu().long()
                assert inverse[ids].eq(-1).all().item()
                inverse[ids] = centroid
            assert inverse.ge(0).all().item()
            torch.testing.assert_close(p.unit_owners[row, :units].cpu(), inverse)

    for end in range(8, 81, 8):
        sums = torch.randn(2, 4, 8, device=device) * 2
        rms = sums.square().mean(-1).sqrt()
        p.ends.fill_(end)
        p.update(sums, rms, counts, targets)
        assert p.valid.tolist() == [1, 1]
        check()
    stale = p.unit_owners[0, 4:].clone()
    p.wanted_generation[0] = 10
    p.ends[0] = 8
    p.ends[1] = 88
    p.update(sums, rms, counts, targets)
    check()
    torch.testing.assert_close(p.unit_owners[0, 4:], stale)


def test_validation_preserves_state_and_overflow_is_row_local():
    """Bad Python inputs cannot mutate state; GPU errors isolate affected rows."""
    device = torch.device("cuda")
    hierarchy = LoDCentroidHierarchy(2, 2, 2, 3, device)
    progress = LoDCentroidProgress(hierarchy, 1, 32, 2)
    sums = torch.ones(2, 2, 3, device=device)
    rms = torch.ones(2, 2, device=device)
    counts = torch.ones(2, 2, device=device, dtype=torch.int32)
    targets = torch.ones(2, device=device, dtype=torch.int32)
    progress.wanted_generation.fill_(0)
    progress.ends.fill_(2)
    progress.available.fill_(32)
    with pytest.raises(ValueError):
        progress.update(sums.double(), rms, counts, targets)
    assert progress.generation.tolist() == [-1, -1]
    assert progress.coverage.tolist() == [0, 0]
    assert hierarchy.lengths.tolist() == [0, 0]
    progress.update(sums, rms, counts, targets)
    progress.ends.fill_(4)
    progress.wanted_generation[1] = 1
    progress.ends[1] = 2
    progress.update(sums, rms, counts, targets)
    assert progress.status.tolist() == [2, 0]
    assert progress.valid.tolist() == [0, 1]
    assert progress.coverage.tolist() == [2, 2]
    # A deactivated slot may resume the same identity without merging again.
    progress.wanted_generation[1] = -1
    progress.update(sums, rms, counts, targets)
    progress.wanted_generation[1] = 1
    progress.ends[1] = 0
    progress.update(sums, rms, counts, targets)
    assert progress.valid.tolist() == [0, 1]
    assert hierarchy.counts[1, 0].item() == 2
