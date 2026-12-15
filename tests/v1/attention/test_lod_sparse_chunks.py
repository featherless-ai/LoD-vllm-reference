# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Independent chunk/page/token routing oracle for shared sparse index keys."""

import math

import pytest
import torch

from vllm.v1.attention.lod.session import SparseAttLoDSession
from vllm.v1.attention.lod.sparse_selector import SparseAttLoDSelector

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


@pytest.mark.parametrize("chunk_size", [2, 8])
@pytest.mark.parametrize("sparse_size", [2, 4])
@pytest.mark.parametrize("refinement", ["token", "page"])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize(
    "policy,chunk_policy",
    [
        ("cache", "cache"),
        ("cache", "rebuild"),
        ("rebuild", "rebuild"),
        ("rebuild", "cache"),
    ],
)
@pytest.mark.parametrize("scaling", ["mean", "rms"])
@pytest.mark.parametrize("summary_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("chunk_k", [1, 3])
def test_sparse_chunks_oracle_and_replay(
    chunk_size,
    sparse_size,
    refinement,
    weighted,
    policy,
    scaling,
    summary_dtype,
    chunk_k,
    chunk_policy,
):
    torch.manual_seed(103)
    device = torch.device("cuda")
    selector = SparseAttLoDSelector(
        2,
        2,
        3,
        16,
        4,
        2,
        sparse_size,
        4,
        2,
        device,
        weighted=weighted,
        key_scaling=scaling,
        rms_scale_max=2.5,
        local_blocks=1,
        refinement=refinement,
        summary_policy=policy,
        chunk_size=chunk_size,
        chunk_candidate_k=chunk_k,
        chunk_cache_policy=chunk_policy,
    )
    assert selector.chunk_candidate_k == min(chunk_k, math.ceil(16 / chunk_size))
    session = SparseAttLoDSession(
        selector,
        4,
        summary_dtype=summary_dtype,
        request_capacity=2 if policy == "rebuild" else None,
    )
    keys = torch.randn(4, 4, 3, device=device)
    q = torch.randn(2, 2, 3, device=device)
    weights = (
        torch.tensor([[0.6, -0.2], [0.4, 0.8]], device=device) if weighted else None
    )
    table = torch.tensor([[2, 0, 3, 1], [2, 0, 1, 3]], device=device, dtype=torch.int32)
    # Cache complete chunks beyond an earlier query's causal prefix. Selection
    # must still rebuild partial visible chunks, rather than consuming future K.
    seq = torch.tensor([16, 11], device=device, dtype=torch.int32)
    valid = torch.full((4,), 4, device=device, dtype=torch.int32)
    requests = torch.tensor([0, 1], device=device, dtype=torch.int32)
    lengths = torch.tensor([13, 7], device=device, dtype=torch.int32)

    def forward():
        return session.forward_prefill(
            q, keys, table, requests, lengths, valid, weights, request_seq_lens=seq
        )

    def oracle():
        k, queries, tab = keys.cpu(), q.cpu(), table.cpu()
        w = weights.cpu() if weighted else None
        result = torch.full((2, 1 if weighted else 2, 2), -1, dtype=torch.int32)
        for row, (request, length) in enumerate(
            zip(requests.tolist(), lengths.tolist())
        ):
            if request < 0 or length <= 0:
                continue
            logical = k[tab[request]].reshape(16, 3)
            nblocks = math.ceil(length / sparse_size)
            for head in range(result.shape[1]):

                def score(vector, row=row, head=head):
                    dots = queries[row] @ vector
                    return (
                        (dots.relu() * w[row]).sum() if weighted else dots[head]
                    ).item()

                def representative(tokens, chunk=False):
                    if chunk:
                        pages = (
                            tokens.reshape(-1, 2, 3).mean(1).to(summary_dtype).float()
                        )
                        mean = pages.mean(0).to(summary_dtype).float()
                    else:
                        mean = tokens.mean(0).to(summary_dtype).float()
                    if scaling == "rms":
                        ratio = tokens.square().mean(
                            -1
                        ).sqrt().mean() / mean.square().mean().sqrt().clamp_min(1e-30)
                        mean = mean * ratio.clamp(1.0, 2.5)
                    return mean

                chunks = []
                for start in range(0, length, chunk_size):
                    end = min(start + chunk_size, length - length % 2)
                    if end > start:
                        chunks.append(
                            (
                                score(representative(logical[start:end], chunk=True)),
                                start // chunk_size,
                            )
                        )
                winners = [
                    chunk
                    for _, chunk in sorted(chunks, key=lambda x: (-x[0], x[1]))[
                        :chunk_k
                    ]
                ]
                coarse = []
                for block in range(nblocks):
                    start, end = block * sparse_size, (block + 1) * sparse_size
                    required = block == nblocks - 1
                    opened = any(
                        winner * chunk_size < end and (winner + 1) * chunk_size > start
                        for winner in winners
                    )
                    if not (required or opened):
                        continue
                    page_scores = [
                        score(representative(logical[t : t + 2]))
                        for t in range(start, min(end, length - length % 2), 2)
                    ]
                    coarse_score = (
                        float("inf")
                        if required
                        else max(page_scores, default=-float("inf"))
                    )
                    if coarse_score > -float("inf"):
                        coarse.append((coarse_score, block))
                if refinement == "page":
                    ranked = sorted(coarse, key=lambda x: (-x[0], x[1]))
                else:
                    candidates = sorted(coarse, key=lambda x: (-x[0], x[1]))[:4]
                    exact = []
                    for _, block in candidates:
                        scores = [
                            score(logical[t])
                            for t in range(
                                block * sparse_size,
                                min((block + 1) * sparse_size, length),
                            )
                        ]
                        exact.append(
                            (
                                float("inf") if block == nblocks - 1 else max(scores),
                                block,
                            )
                        )
                    ranked = sorted(exact, key=lambda x: (-x[0], x[1]))
                for rank, (_, block) in enumerate(ranked[:2]):
                    result[row, head, rank] = block
        return result

    result = forward()
    torch.testing.assert_close(result.cpu(), oracle())
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        forward()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = forward()
    requests.copy_(torch.tensor([1, 0], device=device, dtype=torch.int32))
    lengths.copy_(torch.tensor([5, 3], device=device, dtype=torch.int32))
    q.neg_()
    graph.replay()
    torch.testing.assert_close(result.cpu(), oracle())
    requests[0] = -1
    lengths[0] = 0
    graph.replay()
    torch.testing.assert_close(result.cpu(), oracle())
    if refinement == "page":
        # Selection must not touch native key values once summaries are ready.
        expected = result.clone()
        keys.fill_(float("nan"))
        actual = selector.select(
            q,
            keys,
            session.means,
            session.rms,
            session.counts,
            table,
            requests,
            lengths,
            weights,
        )
        torch.testing.assert_close(actual, expected)


def test_chunk_pruning_preserves_sink_and_multi_block_partial_page():
    device = torch.device("cuda")
    selector = SparseAttLoDSelector(
        1,
        1,
        2,
        16,
        4,
        4,
        1,
        8,
        5,
        device,
        key_scaling="mean",
        sink_blocks=1,
        refinement="page",
        chunk_size=8,
        chunk_candidate_k=1,
    )
    session = SparseAttLoDSession(selector, 4, summary_dtype=torch.float32)
    keys = torch.zeros(4, 4, 2, device=device)
    keys[2:].fill_(2.0)
    q = torch.ones(1, 1, 2, device=device)
    table = torch.arange(4, device=device, dtype=torch.int32).view(1, 4)
    request = torch.zeros(1, device=device, dtype=torch.int32)
    length = torch.tensor([15], device=device, dtype=torch.int32)
    valid = torch.full((4,), 4, device=device, dtype=torch.int32)

    def forward():
        return session.forward_decode(q, keys, table, request, length, valid)

    result = forward()
    assert result.tolist() == [[[0, 12, 13, 14, 8]]]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        forward()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = forward()
    length.fill_(11)
    graph.replay()
    assert result.tolist() == [[[0, 8, 9, 10, 1]]]
    table[0, 0] = -1
    graph.replay()
    assert result.tolist() == [[[8, 9, 10, 4, 5]]]


def test_cached_sparse_chunks_require_request_metadata():
    device = torch.device("cuda")
    selector = SparseAttLoDSelector(
        1, 1, 2, 8, 4, 2, 2, 4, 2, device, chunk_size=4, chunk_cache_policy="cache"
    )
    session = SparseAttLoDSession(selector, 2)
    with pytest.raises(ValueError, match="per-request metadata"):
        session.maintain(
            torch.zeros(2, 4, 2, device=device),
            torch.full((2,), 4, device=device, dtype=torch.int32),
        )


def test_request_local_cached_chunks_deferred_binding_and_bounds():
    device = torch.device("cuda")
    selector = SparseAttLoDSelector(
        1,
        1,
        2,
        16,
        4,
        2,
        2,
        4,
        2,
        device,
        chunk_size=8,
        chunk_cache_policy="cache",
        summary_policy="rebuild",
    )
    session = SparseAttLoDSession(
        selector,
        1,
        request_capacity=2,
        summary_dtype=torch.float32,
        defer_chunk_cache=True,
    )
    pointers = [x.data_ptr() for x in (session.means, session.rms, session.counts)]
    assert selector.chunk_cache is None
    keys = torch.randn(4, 4, 2, device=device)
    with pytest.raises(ValueError, match="must be bound"):
        session.maintain(keys, None)
    session.bind_request_local_blocks(4)
    assert pointers == [
        x.data_ptr() for x in (session.means, session.rms, session.counts)
    ]
    cache = selector.chunk_cache
    session.bind_request_local_blocks(4)
    assert selector.chunk_cache is cache  # Same-capacity rebind has no peak duplicate.
    with pytest.raises(ValueError, match="scheduler metadata"):
        cache.rebuild(
            torch.zeros(3, 4, device=device, dtype=torch.int32),
            torch.zeros(3, device=device, dtype=torch.int32),
        )
    table = torch.tensor([[2, 0, 3, 1], [2, 0, 1, 3]], device=device, dtype=torch.int32)
    seq = torch.tensor([16, 8], device=device, dtype=torch.int32)
    session.maintain(keys, None, block_table=table, seq_lens=seq)
    torch.testing.assert_close(cache.means[0, 0, 0], keys[[2, 0]].mean((0, 1)))
    torch.testing.assert_close(cache.means[1, 0, 0], keys[[3, 1]].mean((0, 1)))
    # Owner election must read the current request slot after slot permutation.
    table.copy_(table.flip(0))
    seq.copy_(seq.flip(0))
    session.maintain(keys, None, block_table=table, seq_lens=seq)
    torch.testing.assert_close(cache.means[1, 0, 0], keys[[3, 1]].mean((0, 1)))
    seq.zero_()
    session.maintain(keys, None, block_table=table, seq_lens=seq)
    assert cache.counts.eq(0).all().item()
    with pytest.raises(ValueError, match="positive capacity"):
        session.bind_request_local_blocks(0)
    assert session.num_blocks == 4 and selector.chunk_cache is cache


def test_cached_sparse_chunks_fp8_scale_replay():
    if torch.version.hip is None and torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("native FP8 requires CUDA capability >= 8.9")
    device = torch.device("cuda")
    torch.manual_seed(130)

    def make(policy, scale=None):
        selector = SparseAttLoDSelector(
            1,
            1,
            3,
            8,
            4,
            2,
            2,
            4,
            2,
            device,
            key_scaling="mean",
            chunk_size=4,
            chunk_candidate_k=1,
            chunk_cache_policy=policy,
        )
        return SparseAttLoDSession(
            selector, 2, summary_dtype=torch.float32, key_scale=scale
        )

    scale = torch.rand(2, 4, device=device) + 0.5
    cached, dense = make("cache", scale), make("rebuild")
    keys = torch.randn(2, 4, 3, device=device).to(torch.float8_e4m3fn)
    q = torch.randn(1, 1, 3, device=device)
    table = torch.tensor([[0, 1]], device=device, dtype=torch.int32)
    requests = torch.zeros(1, device=device, dtype=torch.int32)
    lengths = torch.tensor([7], device=device, dtype=torch.int32)
    seq = torch.tensor([8], device=device, dtype=torch.int32)
    valid = torch.full((2,), 4, device=device, dtype=torch.int32)

    def forward():
        return cached.forward_decode(
            q, keys, table, requests, lengths, valid, request_seq_lens=seq
        )

    def check(result):
        dequant = keys.float() * scale[..., None]
        expected = dense.forward_decode(q, dequant, table, requests, lengths, valid)
        torch.testing.assert_close(result, expected)
        torch.testing.assert_close(
            cached.selector.chunk_cache.means[:, 0, 0], dequant.mean(1)
        )

    check(forward())
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        forward()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = forward()
    scale[0].mul_(3.0)
    q.neg_()
    lengths.fill_(8)
    graph.replay()
    check(result)


def test_sparse_chunk_ties_and_padding():
    device = torch.device("cuda")
    selector = SparseAttLoDSelector(
        1,
        1,
        2,
        16,
        4,
        2,
        2,
        4,
        2,
        device,
        key_scaling="mean",
        refinement="page",
        chunk_size=2,
        chunk_candidate_k=3,
    )
    session = SparseAttLoDSession(selector, 4, summary_dtype=torch.float32)
    keys = torch.zeros(4, 4, 2, device=device)
    query = torch.ones(1, 1, 2, device=device)
    table = torch.arange(4, device=device, dtype=torch.int32).view(1, 4)
    request = torch.zeros(1, device=device, dtype=torch.int32)
    lengths = torch.tensor([16], device=device, dtype=torch.int32)
    valid = torch.full((4,), 4, device=device, dtype=torch.int32)
    result = session.forward_decode(query, keys, table, request, lengths, valid)
    assert selector.open_chunks.tolist() == [[[0, 1, 2]]]
    assert result.tolist() == [[[0, 1]]]
    lengths.fill_(2)
    session.forward_decode(query, keys, table, request, lengths, valid)
    assert selector.open_chunks.tolist() == [[[0, -1, -1]]]


@pytest.mark.parametrize(
    "options,max_tokens",
    [
        ({"chunk_size": True}, 16),
        ({"chunk_size": 0}, 16),
        ({"chunk_size": 3}, 16),
        ({"chunk_size": 1}, 16),
        ({"chunk_candidate_k": 0}, 16),
        ({"chunk_candidate_k": True}, 16),
        ({"refinement": "none"}, 16),
        ({"chunk_size": None, "refinement": "page"}, 16),
        ({"chunk_size": 2}, 131073),
        ({"chunk_size": 131072}, 16),
        ({"chunk_cache_policy": "invalid"}, 16),
    ],
)
def test_sparse_chunk_validation(options, max_tokens):
    kwargs = dict(chunk_size=4, chunk_candidate_k=1, refinement="token")
    kwargs.update(options)
    with pytest.raises(ValueError):
        SparseAttLoDSelector(
            1, 1, 3, max_tokens, 4, 2, 4, 4, 2, torch.device("cuda"), **kwargs
        )
