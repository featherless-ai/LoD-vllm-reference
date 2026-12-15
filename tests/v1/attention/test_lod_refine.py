# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Causal dense-cache refinement oracle and replay tests."""

import pytest
import torch

from vllm.v1.attention.lod.refine import SparseAttLoDRefiner

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("sparse", [2, 8])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_refinement_oracle(weighted, sparse, dtype):
    """Sparse blocks can share or span physical blocks; tails are query causal."""
    torch.manual_seed(43)
    device = torch.device("cuda")
    q = torch.randn(2, 3, 7, device=device, dtype=dtype)
    keys = torch.randn(5, 4, 7, device=device, dtype=dtype)
    table = torch.tensor([[3, 0, 4, 1], [2, 4, 0, 3]], device=device, dtype=torch.int32)
    requests = torch.tensor([1, 0], device=device, dtype=torch.int32)
    lengths = torch.tensor([11, 5], device=device, dtype=torch.int32)
    heads = 1 if weighted else 3
    candidates = torch.tensor(
        [2, 0, -1, 1, 0, 100], device=device, dtype=torch.int32
    ).repeat(2, heads, 1)
    weights = torch.randn(2, 3, device=device, dtype=dtype) if weighted else None
    refiner = SparseAttLoDRefiner(2, 3, 6, 4, sparse, device, weighted=weighted)
    ids, values = refiner.refine(q, keys, table, requests, lengths, candidates, weights)
    qc, kc, tc = q.float().cpu(), keys.float().cpu(), table.cpu()
    expected_ids = torch.full((2, heads, 4), -1, dtype=torch.int32)
    expected_values = torch.full((2, heads, 4), float("-inf"))
    for query, (request, length) in enumerate(zip(requests.tolist(), lengths.tolist())):
        tokens = torch.stack([kc[tc[request, t // 4], t % 4] for t in range(length)])
        logits = qc[query] @ tokens.T
        if weighted:
            logits = (logits.relu() * weights[query].float().cpu()[:, None]).sum(
                0, keepdim=True
            )
        for head in range(heads):
            scored = []
            for block in (0, 1, 2):
                start, end = block * sparse, min((block + 1) * sparse, length)
                if start < end:
                    scored.append((logits[head, start:end].max().item(), block))
            scored.sort(key=lambda pair: (-pair[0], pair[1]))
            for rank, (score, block) in enumerate(scored):
                expected_ids[query, head, rank] = block
                expected_values[query, head, rank] = score
    torch.testing.assert_close(ids.cpu(), expected_ids)
    torch.testing.assert_close(values.cpu(), expected_values, atol=1e-5, rtol=1e-5)


def test_refinement_replay():
    """Device-side lengths/request mapping/candidates change after empty capture."""
    device = torch.device("cuda")
    refiner = SparseAttLoDRefiner(1, 1, 4, 3, 2, device)
    q = torch.ones(1, 1, 3, device=device)
    keys = torch.ones(2, 4, 3, device=device)
    table = torch.tensor([[1, 0]], device=device, dtype=torch.int32)
    requests = torch.zeros(1, device=device, dtype=torch.int32)
    lengths = torch.zeros_like(requests)
    candidates = torch.tensor([[[2, 0, 1, 0]]], device=device, dtype=torch.int32)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        refiner.refine(q, keys, table, requests, lengths, candidates)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        refiner.refine(q, keys, table, requests, lengths, candidates)
    lengths.fill_(8)
    graph.replay()
    assert refiner.ids.tolist() == [[[0, 1, 2]]]
    requests.fill_(-1)
    graph.replay()
    assert refiner.ids.tolist() == [[[-1, -1, -1]]]
    requests.zero_()
    candidates.copy_(torch.tensor([[[3, 3, -1, 2]]], device=device, dtype=torch.int32))
    graph.replay()
    assert refiner.ids.tolist() == [[[2, 3, -1]]]


def test_refinement_invalid_metadata_and_strides():
    """Invalid mappings are masked; padded key/query/table rows are supported."""
    device = torch.device("cuda")
    refiner = SparseAttLoDRefiner(2, 1, 4, 4, 2, device)
    q = torch.ones(4, 1, 6, device=device)[::2, :, :3]
    keys = torch.ones(4, 4, 6, device=device)[::2, :, :3]
    table = torch.tensor(
        [[0, -1, 99, 1, 0], [1, 0, 0, 0, 0]], device=device, dtype=torch.int64
    )[:, :4]
    requests = torch.tensor([0, 99], device=device, dtype=torch.int64)
    lengths = torch.full((2,), 100, device=device, dtype=torch.int64)
    candidates = torch.tensor(
        [[[0, 2, 4, 8]], [[0, 1, 2, 3]]], device=device, dtype=torch.int32
    )
    ids, values = refiner.refine(q, keys, table, requests, lengths, candidates)
    assert ids.tolist() == [[[0, -1, -1, -1]], [[-1, -1, -1, -1]]]
    assert values[0, 0, 0].item() == 3
