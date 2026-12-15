# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Two-tier GQA routing oracles and empty-to-long graph replay."""

import pytest
import torch

from vllm.v1.attention.lod.full_attn import FullAttLoDState
from vllm.v1.attention.lod.selector import FullAttLoDSelector

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


@pytest.mark.parametrize("scaling", ["mean", "rms"])
@pytest.mark.parametrize("chunk_size", [2, 4, 8])
def test_hierarchical_selection_oracle(scaling, chunk_size):
    """Verify chunks and pages, including incomplete windows and head grouping."""
    torch.manual_seed(32)
    device = torch.device("cuda")
    windows = 32 // (4 * chunk_size)
    ppc = chunk_size // 2
    state = FullAttLoDState(
        8, 4, 2, 2, 7, 5, 3, 4, windows * 2, device, summary_dtype=torch.float32
    )
    selector = FullAttLoDSelector(
        state,
        32,
        chunk_size=chunk_size,
        window_chunks=4,
        top_chunks=2,
        top_pages=2,
        key_scaling=scaling,
        rms_scale_max=2.5,
    )
    keys = torch.randn(8, 4, 2, 7, device=device)
    values = torch.randn(8, 4, 2, 5, device=device)
    q = torch.randn(3, 4, 7, device=device)
    table = torch.tensor(
        [[3, 7, 0, 5, 2, 6, 1, 4], [7, 2, 6, 0, 5, 1, 4, 3]],
        device=device,
        dtype=torch.int32,
    )
    requests = torch.tensor([0, 1, 0], device=device, dtype=torch.int32)
    lengths = torch.tensor([31, 18, 0], device=device, dtype=torch.int32)
    state.rebuild(keys, values, torch.full((8,), 4, device=device, dtype=torch.int32))
    result = selector.select(q, table, requests, lengths)
    kc, qc, tc = keys.cpu(), q.cpu(), table.cpu()
    expected = torch.full((3, 4, windows * 2), -1, dtype=torch.int32)

    def representative(tokens):
        mean = tokens.mean(0)
        if scaling == "rms":
            ratio = tokens.square().mean(
                -1
            ).sqrt().mean() / mean.square().mean().sqrt().clamp_min(1e-30)
            mean = mean * ratio.clamp(1, 2.5)
        return mean

    for row, (request, length) in enumerate(zip(requests.tolist(), lengths.tolist())):
        for head in range(4):
            for window in range(windows):
                chunk_scores, page_scores = [], {}
                for chunk in range(window * 4, (window + 1) * 4):
                    pieces = []
                    for page in range(chunk * ppc, (chunk + 1) * ppc):
                        start = page * 2
                        if start + 2 <= length:
                            tokens = kc[
                                tc[request, start // 4],
                                start % 4 : start % 4 + 2,
                                head // 2,
                            ]
                            pieces.append(tokens)
                            page_scores[page] = (
                                representative(tokens) @ qc[row, head]
                            ).item()
                    if pieces:
                        chunk_scores.append(
                            (
                                (
                                    representative(torch.cat(pieces)) @ qc[row, head]
                                ).item(),
                                chunk,
                            )
                        )
                chunk_scores.sort(key=lambda pair: (-pair[0], pair[1]))
                winners = {chunk for _, chunk in chunk_scores[:2]}
                pages = sorted(
                    (
                        (score, page)
                        for page, score in page_scores.items()
                        if page // ppc in winners
                    ),
                    key=lambda pair: (-pair[0], pair[1]),
                )
                for rank, (_, page) in enumerate(pages[:2]):
                    expected[row, head, window * 2 + rank] = page
    torch.testing.assert_close(result.cpu(), expected)
    # Selection outputs feed attention directly without reshaping or allocation.
    output = state.attend(q, keys, values, table, requests, lengths, result, scale=0.3)
    assert torch.isfinite(output).all()


def test_selection_graph_replay():
    """Replay must route every window, not the context length seen at capture."""
    device = torch.device("cuda")
    state = FullAttLoDState(8, 4, 2, 1, 1, 1, 1, 1, 2, device)
    selector = FullAttLoDSelector(
        state,
        32,
        chunk_size=4,
        window_chunks=4,
        top_chunks=1,
        top_pages=1,
        key_scaling="mean",
    )
    keys = torch.arange(32.0, device=device).reshape(8, 4, 1, 1)
    state.rebuild(keys, keys, torch.full((8,), 4, device=device, dtype=torch.int32))
    q = torch.ones(1, 1, 1, device=device)
    table = torch.arange(8, device=device, dtype=torch.int32).reshape(1, 8)
    requests = torch.zeros(1, device=device, dtype=torch.int32)
    lengths = torch.zeros_like(requests)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        selector.select(q, table, requests, lengths)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        selector.select(q, table, requests, lengths)
    lengths.fill_(32)
    graph.replay()
    assert selector.selected.tolist() == [[[7, 15]]]
    q.fill_(-1)
    graph.replay()
    assert selector.selected.tolist() == [[[0, 8]]]
    lengths.zero_()
    graph.replay()
    assert selector.selected.tolist() == [[[-1, -1]]]
    lengths.fill_(32)
    q.fill_(1)
    keys.zero_()
    state.rebuild(keys, keys, torch.full((8,), 4, device=device, dtype=torch.int32))
    graph.replay()
    assert selector.selected.tolist() == [[[0, 8]]]  # Equal-score ties.
    state.invalidate()
    graph.replay()
    assert selector.selected.tolist() == [[[-1, -1]]]
    state.rebuild(keys, keys, torch.full((8,), 4, device=device, dtype=torch.int32))
    table.fill_(-1)
    graph.replay()
    assert selector.selected.tolist() == [[[-1, -1]]]
