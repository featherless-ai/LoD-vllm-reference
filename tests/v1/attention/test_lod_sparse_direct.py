# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Direct sparse routing has no exact-key refinement, including during replay."""

import pytest
import torch

from vllm.v1.attention.lod.session import SparseAttLoDSession
from vllm.v1.attention.lod.sparse_selector import SparseAttLoDSelector

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


def no_refinement(*args, **kwargs):
    raise AssertionError("direct selection must not call token refinement")


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("page,sparse", [(2, 1), (2, 2), (2, 8), (4, 2)])
def test_direct_summary_oracle(weighted, page, sparse):
    torch.manual_seed(611)
    device = torch.device("cuda")
    cap = 16 // sparse
    topk = min(4, cap)
    selector = SparseAttLoDSelector(
        2,
        2,
        3,
        16,
        4,
        page,
        sparse,
        cap,
        topk,
        device,
        weighted=weighted,
        key_scaling="mean",
        sink_blocks=1,
        local_blocks=1,
        refinement="none",
    )
    selector.refiner.score = no_refinement
    session = SparseAttLoDSession(selector, 4, summary_dtype=torch.float32)
    keys = torch.randn(4, 4, 3, device=device)
    q = torch.randn(2, 2, 3, device=device)
    weights = torch.randn(2, 2, device=device) if weighted else None
    table = torch.tensor([[2, 0, 3, 1]], device=device, dtype=torch.int32)
    requests = torch.zeros(2, device=device, dtype=torch.int32)
    lengths = torch.tensor([15, 7], device=device, dtype=torch.int32)
    valid = torch.full((4,), 4, device=device, dtype=torch.int32)
    result = session.forward_prefill(
        q, keys, table, requests, lengths, valid, weights
    ).clone()
    logical = keys[table[0]].reshape(16 // page, page, 3).mean(1).cpu()
    expected = torch.full_like(result, -1, device="cpu")
    for row, length in enumerate(lengths.tolist()):
        logits = q[row].cpu() @ logical.T
        if weighted:
            logits = (logits.relu() * weights[row].cpu()[:, None]).sum(0, keepdim=True)
        blocks = (length + sparse - 1) // sparse
        for head in range(logits.shape[0]):
            scored = []
            for block in range(blocks):
                required = (
                    block == 0
                    or block == blocks - 1
                    or (length % page and (block + 1) * sparse > length // page * page)
                )
                first = block * sparse // page
                ids = [
                    p
                    for p in range(first, first + max(1, sparse // page))
                    if (p + 1) * page <= length
                ]
                score = (
                    float("inf")
                    if required
                    else max(
                        (logits[head, p].item() for p in ids), default=float("-inf")
                    )
                )
                if score > float("-inf"):
                    scored.append((score, block))
            scored.sort(key=lambda pair: (-pair[0], pair[1]))
            for rank, (_, block) in enumerate(scored[:topk]):
                expected[row, head, rank] = block
    torch.testing.assert_close(result.cpu(), expected)
    # Once summaries exist, poisoning native keys cannot affect direct routing.
    keys.fill_(float("nan"))
    direct = selector.select(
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
    torch.testing.assert_close(direct, result)


def test_direct_session_graph_and_invalid_native_mapping():
    device = torch.device("cuda")
    selector = SparseAttLoDSelector(
        1, 1, 1, 16, 4, 2, 8, 2, 2, device, key_scaling="mean", refinement="none"
    )
    selector.refiner.score = no_refinement
    session = SparseAttLoDSession(selector, 4, summary_dtype=torch.float32)
    keys = torch.arange(16.0, device=device).reshape(4, 4, 1)
    q = torch.ones(1, 1, 1, device=device)
    table = torch.tensor([[0, 1, 2, 3]], device=device, dtype=torch.int32)
    requests = torch.zeros(1, device=device, dtype=torch.int32)
    lengths = torch.zeros_like(requests)
    valid = torch.full((4,), 4, device=device, dtype=torch.int32)
    args = (q, keys, table, requests, lengths, valid)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        session.forward_decode(*args)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = session.forward_decode(*args)
    lengths.fill_(15)
    graph.replay()
    assert result.tolist() == [[[1, 0]]]
    # The second sparse block spans two native blocks; either invalid mapping
    # must reject it even though its incomplete summary normally has priority.
    table[0, 3] = -1
    graph.replay()
    assert result.tolist() == [[[0, -1]]]
    table[0, 1] = 99
    graph.replay()
    assert result.tolist() == [[[-1, -1]]]


@pytest.mark.parametrize("sparse", [1, 2, 4])
def test_direct_invalid_mapping_within_native_block(sparse):
    device = torch.device("cuda")
    capacity = 8 // sparse
    selector = SparseAttLoDSelector(
        1,
        1,
        1,
        8,
        4,
        2,
        sparse,
        capacity,
        capacity,
        device,
        key_scaling="mean",
        refinement="none",
    )
    session = SparseAttLoDSession(selector, 2)
    keys = torch.arange(8.0, device=device).reshape(2, 4, 1)
    q = torch.ones(1, 1, 1, device=device)
    table = torch.tensor([[-1, 1]], device=device, dtype=torch.int32)
    requests = torch.zeros(1, device=device, dtype=torch.int32)
    lengths = torch.tensor([7], device=device, dtype=torch.int32)
    valid = torch.full((2,), 4, device=device, dtype=torch.int32)
    args = (q, keys, table, requests, lengths, valid)
    result = session.forward_decode(*args)
    ids = [x for x in result.flatten().tolist() if x >= 0]
    assert sorted(ids) == list(range(4 // sparse, (7 + sparse - 1) // sparse))
    table[0, 1] = 99
    assert session.forward_decode(*args).eq(-1).all().item()


def test_direct_constructor_bounds():
    device = torch.device("cuda")
    with pytest.raises(ValueError, match="align with native"):
        SparseAttLoDSelector(1, 1, 1, 24, 12, 4, 8, 3, 3, device, refinement="none")
    with pytest.raises(ValueError, match="direct top-k"):
        SparseAttLoDSelector(1, 1, 1, 8, 4, 4, 1, 8, 3, device, refinement="none")
