# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Admission/maintenance/routing composition; not installed-model evidence."""

import pytest
import torch

from vllm.v1.attention.lod.admission import LoDCentroidAdmission
from vllm.v1.attention.lod.centroids import LoDCentroidHierarchy
from vllm.v1.attention.lod.prefill import SparseAttLoDPrefill
from vllm.v1.attention.lod.progress import LoDCentroidProgress
from vllm.v1.attention.lod.session import SparseAttLoDSession
from vllm.v1.attention.lod.sparse_centroids import SparseAttLoDCentroidRouter
from vllm.v1.attention.lod.sparse_selector import SparseAttLoDSelector

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")


def make(
    policy="cache", refinement="token", weighted=False, automatic=True, key_scale=None
):
    device = torch.device("cuda")
    h = LoDCentroidHierarchy(2, 2, 4, 3, device, key_scaling="mean")
    p = LoDCentroidProgress(h, 2, 16, 8)
    a = LoDCentroidAdmission(p, min_centroids=1, growth_factor=1.0)
    r = SparseAttLoDCentroidRouter(p, 2, 2, 16, 2, 1, weighted_heads=weighted)
    s = SparseAttLoDSelector(
        queries=2,
        heads=2,
        head_dim=3,
        max_tokens=16,
        block_size=4,
        page_size=2,
        sparse_block_size=2,
        candidate_k=8,
        top_k=2,
        device=device,
        key_scaling="mean",
        centroid_router=r,
        weighted=weighted,
        summary_policy=policy,
        refinement=refinement,
    )
    session = SparseAttLoDSession(
        s,
        4,
        request_capacity=2,
        centroid_admission=a if automatic else None,
        centroid_null_block_id=0 if automatic else None,
        key_scale=key_scale,
    )
    return session, a


def inputs():
    torch.manual_seed(72)
    return (
        torch.randn(2, 2, 3, device="cuda"),
        torch.randn(4, 4, 3, device="cuda"),
        torch.tensor([[1, 2, 0, 0], [2, 3, 0, 0]], device="cuda", dtype=torch.int32),
        torch.tensor([0, 1], device="cuda", dtype=torch.int32),
        torch.tensor([5, 7], device="cuda", dtype=torch.int32),
        torch.tensor([0, 4, 4, 4], device="cuda", dtype=torch.int32),
    )


@pytest.mark.parametrize("policy", ["cache", "rebuild"])
@pytest.mark.parametrize("refinement", ["token", "page"])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("steps", [1, 4])
def test_session_matches_explicit_composition_on_graph(
    policy, refinement, weighted, steps
):
    session, a = make(policy, refinement, weighted)
    reference, manual = make(policy, refinement, weighted, automatic=False)
    args = inputs()
    weights = torch.ones(2, 2, device="cuda") if weighted else None
    final = torch.full((2,), 8, device="cuda", dtype=torch.int32)
    committed = torch.full_like(final, 4)
    generations = torch.full((2,), -1, device="cuda", dtype=torch.int64)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = session.forward_decode(
            *args,
            weights,
            request_seq_lens=final,
            committed_lengths=committed,
            generations=generations,
            admission_steps=steps,
        )
    for length, epoch in ((4, 0), (8, 0), (3, 0), (8, 1)):
        committed.fill_(length)
        generations.fill_(epoch)
        graph.replay()
        for _ in range(steps):
            manual.advance_native(
                args[1], args[2], committed, generations, null_block_id=0
            )
        expected = reference.forward_decode(*args, weights, request_seq_lens=final)
        torch.testing.assert_close(actual, expected)
        for name in ("coverage", "valid", "status"):
            torch.testing.assert_close(
                getattr(a.progress, name), getattr(manual.progress, name)
            )
    a.progress.status.fill_(2)  # recovery must also clear a latched overflow
    session.invalidate_centroids()
    assert (a.progress.valid == 0).all()
    graph.replay()  # same scheduler epoch, but invalidation reconstructs from zero
    assert a.progress.coverage.tolist() == [min(4 * steps, 8)] * 2
    assert (a.progress.status == 0).all()


@pytest.mark.parametrize("policy", ["cache", "rebuild"])
def test_prefill_admits_once_and_requires_explicit_metadata(policy):
    session, a = make(policy)
    adapter = SparseAttLoDPrefill(session, 8, query_dtype=torch.float32)
    _, keys, table, _, _, _ = inputs()
    queries = torch.randn(8, 2, 3, device="cuda")
    starts = torch.tensor([0, 4, 8], device="cuda", dtype=torch.int32)
    final = torch.full((2,), 8, device="cuda", dtype=torch.int32)
    gen = torch.zeros(2, device="cuda", dtype=torch.int64)
    with pytest.raises(ValueError, match="committed-prefix"):
        adapter.forward(queries, keys, table, starts, final)
    assert (a.progress.coverage == 0).all()
    result = adapter.forward(
        queries, keys, table, starts, final, committed_lengths=final, generations=gen
    )
    assert result.shape == (8, 2, 2)
    # Four query tiles must not cause four admissions.
    assert a.progress.coverage.tolist() == [4, 4]
    if policy == "rebuild":
        session.bind_request_local_blocks(4)
        assert (a.progress.valid == 0).all()
        assert (a.progress.generation == -1).all()


@pytest.mark.parametrize("steps", [0, -1, True, 5])
def test_invalid_step_budget_cannot_advance(steps):
    session, a = make()
    with pytest.raises(ValueError, match="step budget"):
        session.forward_decode(*inputs(), admission_steps=steps)
    assert (a.progress.wanted_generation == -1).all()
    assert (a.progress.coverage == 0).all()


def test_prefill_catchup_budget_applies_once(monkeypatch):
    session, a = make()
    adapter = SparseAttLoDPrefill(session, 8, query_dtype=torch.float32)
    _, keys, table, _, _, _ = inputs()
    count = []
    original = a.advance_native

    def advance(*args, **kwargs):
        count.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(a, "advance_native", advance)
    final = torch.full((2,), 8, device="cuda", dtype=torch.int32)
    adapter.forward(
        torch.randn(8, 2, 3, device="cuda"),
        keys,
        table,
        torch.tensor([0, 4, 8], device="cuda", dtype=torch.int32),
        final,
        committed_lengths=final,
        generations=torch.zeros(2, device="cuda", dtype=torch.int64),
        admission_steps=2,
    )
    assert len(count) == 2  # not 2 * number of packed query tiles
    assert a.progress.coverage.tolist() == [8, 8]


@pytest.mark.parametrize("policy", ["cache", "rebuild"])
def test_prefill_captured_catchup_at_capacity(policy):
    session, a = make(policy)
    reference, manual = make(policy, automatic=False)
    adapter = SparseAttLoDPrefill(session, 8, query_dtype=torch.float32)
    oracle = SparseAttLoDPrefill(reference, 8, query_dtype=torch.float32)
    _, keys, table, _, _, _ = inputs()
    queries = torch.randn(8, 2, 3, device="cuda")
    starts = torch.tensor([0, 4, 8], device="cuda", dtype=torch.int32)
    final = torch.full((2,), 8, device="cuda", dtype=torch.int32)
    committed = torch.full_like(final, 4)
    gen = torch.full((2,), -1, device="cuda", dtype=torch.int64)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = adapter.forward(
            queries,
            keys,
            table,
            starts,
            final,
            committed_lengths=committed,
            generations=gen,
            admission_steps=4,
        )
    for length, epoch in ((4, 0), (8, 0), (0, 1), (8, 2)):
        committed.fill_(length)
        gen.fill_(epoch)
        graph.replay()
        for _ in range(4):
            manual.advance_native(keys, table, committed, gen, null_block_id=0)
        expected = oracle.forward(queries, keys, table, starts, final)
        torch.testing.assert_close(actual, expected)
        assert a.progress.coverage.tolist() == [length, length]


def test_prefill_rejects_budget_before_scratch_mutation():
    session, a = make()
    adapter = SparseAttLoDPrefill(session, 8, query_dtype=torch.float32)
    _, keys, table, _, _, _ = inputs()
    adapter.valid_tokens.fill_(77)
    with pytest.raises(ValueError, match="step budget"):
        adapter.forward(
            torch.randn(8, 2, 3, device="cuda"),
            keys,
            table,
            torch.tensor([0, 4, 8], device="cuda", dtype=torch.int32),
            torch.full((2,), 8, device="cuda", dtype=torch.int32),
            admission_steps=0,
        )
    assert (adapter.valid_tokens == 77).all()
    assert (a.progress.coverage == 0).all()
    external, _ = make(automatic=False)
    with pytest.raises(ValueError, match="step budget requires"):
        external.forward_decode(*inputs(), admission_steps=2)


@pytest.mark.parametrize("policy", ["cache", "rebuild"])
@pytest.mark.parametrize("per_token", [False, True])
def test_scaled_fp8_centroid_session_graph_matches_decoded(policy, per_token):
    if torch.version.hip is None and torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("native FP8 requires CUDA capability >= 8.9")
    dtype = torch.float8_e4m3fnuz if torch.version.hip else torch.float8_e4m3fn
    scale = torch.full((4, 4) if per_token else (), 0.7, device="cuda")
    session, a = make(policy, key_scale=scale)
    reference, manual = make(policy)
    args = list(inputs())
    args[1] = args[1].to(dtype)
    final = torch.full((2,), 8, device="cuda", dtype=torch.int32)
    committed = torch.full_like(final, 4)
    gen = torch.full((2,), -1, device="cuda", dtype=torch.int64)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = session.forward_decode(
            *args, request_seq_lens=final, committed_lengths=committed, generations=gen
        )
    for epoch in (0, 1):
        scale.mul_(1.25)
        gen.fill_(epoch)
        graph.replay()
        decoded_args = list(args)
        decoded_args[1] = args[1].float() * (scale[:, :, None] if per_token else scale)
        expected = reference.forward_decode(
            *decoded_args,
            request_seq_lens=final,
            committed_lengths=committed,
            generations=gen,
        )
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            a.progress.hierarchy.sums, manual.progress.hierarchy.sums
        )
        assert a.progress.coverage.tolist() == [4, 4]


def test_bad_summary_metadata_cannot_advance_centroid_state():
    session, a = make("rebuild")
    args = inputs()
    committed = torch.full((2,), 4, device="cuda", dtype=torch.int32)
    gens = torch.zeros(2, device="cuda", dtype=torch.int64)
    for final in (None, torch.ones(3, device="cuda", dtype=torch.int32)):
        with pytest.raises(ValueError):
            session.forward_decode(
                *args,
                request_seq_lens=final,
                committed_lengths=committed,
                generations=gens,
            )
        assert (a.progress.coverage == 0).all()
        assert (a.progress.wanted_generation == -1).all()


def test_session_rejects_mismatched_admission_and_unowned_metadata():
    session, a = make()
    _, other = make()
    with pytest.raises(ValueError, match="admission/router"):
        SparseAttLoDSession(
            session.selector, 4, centroid_admission=other, centroid_null_block_id=0
        )
    with pytest.raises(ValueError, match="null policy requires"):
        SparseAttLoDSession(session.selector, 4, centroid_null_block_id=0)
    external, _ = make(automatic=False)
    args = inputs()
    with pytest.raises(ValueError, match="requires session admission"):
        external.forward_decode(
            *args, generations=torch.zeros(2, device="cuda", dtype=torch.int64)
        )
    assert (a.progress.coverage == 0).all()
