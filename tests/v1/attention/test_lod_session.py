# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Composed dense session causality and graph replay regression tests."""

import pytest
import torch

from vllm.v1.attention.lod.full_attn import FullAttLoDState
from vllm.v1.attention.lod.selector import FullAttLoDSelector
from vllm.v1.attention.lod.session import FullAttLoDSession, SparseAttLoDSession
from vllm.v1.attention.lod.sparse_selector import SparseAttLoDSelector

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


def test_session_causal_prefill_and_replay():
    """Future KV cannot affect earlier queries, even via routing summaries."""
    torch.manual_seed(27)
    device = torch.device("cuda")
    state = FullAttLoDState(
        4, 4, 2, 1, 7, 5, 3, 2, 2, device, summary_dtype=torch.float32
    )
    selector = FullAttLoDSelector(
        state, 16, chunk_size=4, window_chunks=2, top_chunks=1, top_pages=1
    )
    session = FullAttLoDSession(state, selector, scale=0.3, residual="mean")
    keys = torch.randn(4, 4, 1, 7, device=device)
    values = torch.randn(4, 4, 1, 5, device=device)
    q = torch.randn(3, 2, 7, device=device)
    table = torch.tensor([[0, 1, 2, 3]], device=device, dtype=torch.int32)
    requests = torch.zeros(3, device=device, dtype=torch.int32)
    lengths = torch.tensor([3, 5, 11], device=device, dtype=torch.int32)
    valid = torch.full((4,), 4, device=device, dtype=torch.int32)
    before = session.forward_prefill(
        q, keys, values, table, requests, lengths, valid
    ).clone()
    # Position 5 is future for the first two queries. Position 4 shares its
    # summary page with position 5, so this checks the partial-page safeguard.
    keys.view(16, 7)[5:] += 100
    values.view(16, 5)[5:] -= 100
    after = session.forward_prefill(q, keys, values, table, requests, lengths, valid)
    torch.testing.assert_close(after[:2], before[:2])
    expected = after.clone()
    lengths.zero_()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        session.forward_decode(q, keys, values, table, requests, lengths, valid)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        session.forward_decode(q, keys, values, table, requests, lengths, valid)
    lengths.copy_(torch.tensor([3, 5, 11], device=device, dtype=torch.int32))
    graph.replay()
    torch.testing.assert_close(state.output, expected)
    # Reusing physical storage is safe: the captured maintenance precedes all
    # consumers, and no stale V summary survives this cache replacement.
    values.fill_(7)
    graph.replay()
    torch.testing.assert_close(state.output, torch.full_like(state.output, 7))


@pytest.mark.parametrize(
    "options",
    [
        {"residual": "bad"},
        {"scale": float("nan")},
        {"local_tokens": -1},
        {"rms_scale_max": 0.5},
    ],
)
def test_session_rejects_bad_options_before_capture(options):
    """Static settings fail at construction, not inside a captured pipeline."""
    state = FullAttLoDState(1, 2, 2, 1, 1, 1, 1, 1, 1, torch.device("cuda"))
    selector = FullAttLoDSelector(
        state, 2, chunk_size=2, window_chunks=1, top_chunks=1, top_pages=1
    )
    kwargs = {"scale": 1.0, **options}
    with pytest.raises(ValueError):
        FullAttLoDSession(state, selector, **kwargs)


@pytest.mark.parametrize("weighted", [False, True])
def test_sparse_session_graph_and_recycled_blocks(weighted):
    """Sparse summary maintenance and selection replay with fresh KV contents."""
    device = torch.device("cuda")
    selector = SparseAttLoDSelector(
        1, 1, 1, 8, 4, 2, 2, 2, 1, device, weighted=weighted, key_scaling="mean"
    )
    session = SparseAttLoDSession(selector, 2)
    keys = torch.arange(8.0, device=device).reshape(2, 4, 1)
    q = torch.ones(1, 1, 1, device=device)
    table = torch.tensor([[0, 1]], device=device, dtype=torch.int32)
    requests = torch.zeros(1, device=device, dtype=torch.int32)
    lengths = torch.zeros_like(requests)
    valid = torch.full((2,), 4, device=device, dtype=torch.int32)
    weights = torch.ones(1, 1, device=device) if weighted else None
    args = (q, keys, table, requests, lengths, valid, weights)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        session.forward_decode(*args)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        session.forward_decode(*args)
    lengths.fill_(8)
    graph.replay()
    assert selector.refiner.ids.tolist() == [[[3]]]
    keys[0, :2] = 100
    graph.replay()
    assert selector.refiner.ids.tolist() == [[[0]]]
    torch.testing.assert_close(session.means.float(), keys.reshape(2, 2, 2, 1).mean(2))
    # Future changes cannot alter a partial-page query.
    lengths.fill_(3)
    before = session.forward_prefill(*args).clone()
    keys.view(-1)[3:] = 10000
    after = session.forward_prefill(*args)
    torch.testing.assert_close(after, before)


def test_fp8_session_scale_replay():
    """Replay reads updated scale values for both summaries and exact leaves."""
    if torch.version.hip is None and torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("native FP8 requires CUDA capability >= 8.9")
    torch.manual_seed(29)
    device = torch.device("cuda")
    state = FullAttLoDState(
        2, 4, 2, 1, 3, 2, 1, 1, 1, device, summary_dtype=torch.float32
    )
    selector = FullAttLoDSelector(
        state, 8, chunk_size=4, window_chunks=2, top_chunks=1, top_pages=1
    )
    ks = torch.ones(2, 4, 1, device=device)
    vs = torch.ones((), device=device)
    session = FullAttLoDSession(
        state, selector, scale=0.5, key_scale=ks, value_scale=vs
    )
    k = torch.randn(2, 4, 1, 3, device=device).to(torch.float8_e4m3fn)
    v = torch.randn(2, 4, 1, 2, device=device).to(torch.bfloat16)
    q = torch.randn(1, 1, 3, device=device)
    table = torch.tensor([[1, 0]], device=device, dtype=torch.int32)
    requests = torch.zeros(1, device=device, dtype=torch.int32)
    lengths = torch.tensor([7], device=device, dtype=torch.int32)
    valid = torch.tensor([3, 4], device=device, dtype=torch.int32)
    args = (q, k, v, table, requests, lengths, valid)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        session.forward_decode(*args)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        session.forward_decode(*args)
    ks.copy_(torch.rand_like(ks) + 1)
    vs.fill_(3)
    graph.replay()
    actual = state.output.clone()
    reference_state = FullAttLoDState(
        2, 4, 2, 1, 3, 2, 1, 1, 1, device, summary_dtype=torch.float32
    )
    reference_selector = FullAttLoDSelector(
        reference_state, 8, chunk_size=4, window_chunks=2, top_chunks=1, top_pages=1
    )
    reference = FullAttLoDSession(reference_state, reference_selector, scale=0.5)
    expected = reference.forward_decode(
        q, k.float() * ks.unsqueeze(-1), v.float() * vs, table, requests, lengths, valid
    )
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
