# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sparse selection composition: exact oracle, windows and causal graph replay."""

import pytest
import torch

from vllm.v1.attention.lod.full_attn import FullAttLoDState
from vllm.v1.attention.lod.sparse_selector import SparseAttLoDSelector

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("page,sparse", [(2, 1), (2, 2), (2, 8), (4, 2)])
def test_sparse_all_candidates_oracle(weighted, page, sparse):
    """Full candidate budget equals exact scoring with mandatory windows."""
    torch.manual_seed(73)
    device = torch.device("cuda")
    cap = 16 // sparse
    topk = min(3, cap)
    selector = SparseAttLoDSelector(
        2,
        2,
        7,
        16,
        4,
        page,
        sparse,
        cap,
        topk,
        device,
        weighted=weighted,
        sink_blocks=1,
        local_blocks=1,
    )
    state = FullAttLoDState(
        4, 4, page, 1, 7, 7, 2, 2, 1, device, summary_dtype=torch.float32
    )
    keys = torch.randn(4, 4, 7, device=device)
    q = torch.randn(2, 2, 7, device=device)
    weights = torch.randn(2, 2, device=device) if weighted else None
    table = torch.tensor([[2, 0, 3, 1]], device=device, dtype=torch.int32)
    requests = torch.zeros(2, device=device, dtype=torch.int32)
    lengths = torch.tensor([15, 7], device=device, dtype=torch.int32)
    state.rebuild(
        keys.unsqueeze(2),
        keys.unsqueeze(2),
        torch.full((4,), 4, device=device, dtype=torch.int32),
    )
    result = selector.select(
        q,
        keys,
        state.mean_k.squeeze(2),
        state.rms.squeeze(2),
        state.counts.squeeze(2),
        table,
        requests,
        lengths,
        weights,
    )
    logical = keys[table[0]].reshape(16, 7).cpu()
    expected = torch.full_like(result, -1, device="cpu")
    for row, length in enumerate(lengths.tolist()):
        logits = q[row].cpu() @ logical[:length].T
        if weighted:
            logits = (logits.relu() * weights[row].cpu()[:, None]).sum(0, keepdim=True)
        blocks = (length + sparse - 1) // sparse
        for head in range(logits.shape[0]):
            scored = [
                (
                    int(block == 0 or block == blocks - 1),
                    logits[head, block * sparse : min((block + 1) * sparse, length)]
                    .max()
                    .item(),
                    block,
                )
                for block in range(blocks)
            ]
            # Mandatory block scores tie at +inf, ordered by logical ID.
            scored.sort(key=lambda x: (-x[0], 0 if x[0] else -x[1], x[2]))
            for rank, (_, _, block) in enumerate(scored[:topk]):
                expected[row, head, rank] = block
    torch.testing.assert_close(result.cpu(), expected)


def test_sparse_pruned_causal_graph():
    """Pruned routing ignores future members of an incomplete summary page."""
    device = torch.device("cuda")
    selector = SparseAttLoDSelector(
        1, 1, 1, 8, 4, 4, 2, 2, 1, device, key_scaling="mean"
    )
    state = FullAttLoDState(2, 4, 4, 1, 1, 1, 1, 1, 1, device)
    keys = torch.tensor(
        [1.0, 2.0, 3.0, 4.0, 9.0, 0.0, 0.0, 0.0], device=device
    ).reshape(2, 4, 1)
    q = torch.ones(1, 1, 1, device=device)
    table = torch.tensor([[0, 1]], device=device, dtype=torch.int32)
    requests = torch.zeros(1, device=device, dtype=torch.int32)
    lengths = torch.zeros_like(requests)
    valid = torch.full((2,), 4, device=device, dtype=torch.int32)
    state.rebuild(keys.unsqueeze(2), keys.unsqueeze(2), valid)
    args = (
        q,
        keys,
        state.mean_k.squeeze(2),
        state.rms.squeeze(2),
        state.counts.squeeze(2),
        table,
        requests,
        lengths,
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        selector.select(*args)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        selector.select(*args)
    lengths.fill_(5)
    graph.replay()
    assert selector.refiner.ids.tolist() == [[[2]]]
    assert selector.refiner.values.item() == 9.0
    keys.view(-1)[5:] = -10000
    state.rebuild(keys.unsqueeze(2), keys.unsqueeze(2), valid)
    graph.replay()
    assert selector.refiner.ids.tolist() == [[[2]]]
    lengths.zero_()
    graph.replay()
    assert selector.refiner.ids.tolist() == [[[-1]]]


@pytest.mark.parametrize("weighted", [False, True])
def test_pruned_mandatory_and_weighted_routing(weighted):
    """Coarse pruning retains both mandatory blocks and the scored winner."""
    device = torch.device("cuda")
    selector = SparseAttLoDSelector(
        1,
        2,
        1,
        16,
        4,
        2,
        2,
        3,
        2,
        device,
        weighted=weighted,
        key_scaling="mean",
        sink_blocks=1,
        local_blocks=1,
    )
    keys = (
        torch.arange(8.0, 0.0, -1, device=device).repeat_interleave(2).reshape(4, 4, 1)
    )
    means = keys.reshape(4, 2, 2, 1).mean(2)
    rms = means.squeeze(-1).abs()
    counts = torch.full((4, 2), 2, device=device, dtype=torch.int32)
    q = torch.tensor([[[1.0], [-1.0]]], device=device)
    weights = torch.tensor([[-1.0, 2.0]], device=device) if weighted else None
    table = torch.arange(4, device=device, dtype=torch.int32).reshape(1, 4)
    requests = torch.zeros(1, device=device, dtype=torch.int32)
    lengths = torch.full((1,), 16, device=device, dtype=torch.int32)
    result = selector.select(
        q, keys, means, rms, counts, table, requests, lengths, weights
    )
    assert selector.candidates.tolist() == (
        [[[0, 7, 6]]] if weighted else [[[0, 7, 1], [0, 7, 6]]]
    )
    assert result.tolist() == ([[[0, 7]]] if weighted else [[[0, 7], [0, 7]]])
