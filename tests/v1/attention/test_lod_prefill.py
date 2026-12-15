# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ragged scheduler packing, cached prefixes, padding and replay-variable splits."""

import pytest
import torch

from vllm.v1.attention.lod.prefill import SparseAttLoDPrefill
from vllm.v1.attention.lod.session import SparseAttLoDSession
from vllm.v1.attention.lod.sparse_selector import SparseAttLoDSelector

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("refinement", ["token", "none"])
@pytest.mark.parametrize("policy", ["cache", "rebuild"])
def test_ragged_prefill_graph(weighted, refinement, policy):
    torch.manual_seed(884)
    device = torch.device("cuda")

    def session(tile, policy="cache"):
        selector = SparseAttLoDSelector(
            tile,
            2,
            3,
            8,
            4,
            2,
            2,
            4,
            2,
            device,
            weighted=weighted,
            key_scaling="mean",
            refinement=refinement,
            summary_policy=policy,
        )
        return SparseAttLoDSession(
            selector, 4, summary_dtype=torch.float32, request_capacity=3
        )

    tiled = SparseAttLoDPrefill(session(2, policy), 5, query_dtype=torch.float32)
    reference = session(5)
    keys = torch.randn(4, 4, 3, device=device)
    queries = torch.randn(5, 2, 3, device=device)
    weights = torch.randn(5, 2, device=device) if weighted else None
    table = torch.tensor([[2, 0], [0, 3], [1, 3]], device=device, dtype=torch.int32)
    cu = torch.tensor([0, 3, 3, 5], device=device, dtype=torch.int32)
    seq = torch.tensor([7, 0, 6], device=device, dtype=torch.int32)
    args = (queries, keys, table, cu, seq, weights)
    result = tiled.forward(*args)
    expected = reference.forward_prefill(
        queries,
        keys,
        table,
        torch.tensor([0, 0, 0, 2, 2], device=device, dtype=torch.int32),
        torch.tensor([5, 6, 7, 5, 6], device=device, dtype=torch.int32),
        torch.tensor([3, 4, 4, 2], device=device, dtype=torch.int32),
        weights,
    )
    torch.testing.assert_close(result, expected)
    assert tiled.requests.tolist() == [2, -1]  # Last tile's padding is inactive.
    if policy == "rebuild":
        direct = session(5, "rebuild")
        direct_args = (
            queries,
            keys,
            table,
            torch.tensor([0, 0, 0, 2, 2], device=device, dtype=torch.int32),
            torch.tensor([5, 6, 7, 5, 6], device=device, dtype=torch.int32),
            torch.tensor([3, 4, 4, 2], device=device, dtype=torch.int32),
            weights,
        )
        torch.testing.assert_close(
            direct.forward_decode(*direct_args, request_seq_lens=seq), expected
        )
        with pytest.raises(ValueError, match="needs request metadata"):
            direct.forward_decode(*direct_args)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        tiled.forward(*args)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = tiled.forward(*args)
    # Different request boundaries and contexts with the same capture shapes.
    cu.copy_(torch.tensor([0, 1, 2, 5], device=device, dtype=torch.int32))
    seq.copy_(torch.tensor([2, 3, 7], device=device, dtype=torch.int32))
    graph.replay()
    expected = reference.forward_prefill(
        queries,
        keys,
        table,
        torch.tensor([0, 1, 2, 2, 2], device=device, dtype=torch.int32),
        torch.tensor([2, 3, 5, 6, 7], device=device, dtype=torch.int32),
        torch.tensor([3, 4, 2, 3], device=device, dtype=torch.int32),
        weights,
    )
    torch.testing.assert_close(result, expected)
    # Malformed cumulative endpoint is rejected on device, never a host read.
    cu[-1] = 6
    graph.replay()
    assert result.eq(-1).all().item()


@pytest.mark.parametrize("refinement", ["token", "none"])
@pytest.mark.parametrize("policy", ["cache", "rebuild"])
def test_packed_prefill_with_int64_metadata(refinement, policy):
    if torch.version.hip is None and torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("native FP8 requires CUDA capability >= 8.9")
    device = torch.device("cuda")

    def adapter(codec=None):
        selector = SparseAttLoDSelector(
            2,
            1,
            128,
            4,
            4,
            2,
            1,
            4,
            2,
            device,
            key_scaling="mean",
            refinement=refinement,
            summary_policy=policy,
        )
        session = SparseAttLoDSession(
            selector,
            1,
            summary_dtype=torch.float32,
            codec_name=codec,
            request_capacity=1,
        )
        return SparseAttLoDPrefill(session, 3, query_dtype=torch.float32)

    packed_adapter = adapter("dsa_fp8_132b_e4m3fn")
    dense_adapter = adapter()
    payload = (
        (torch.arange(512.0, device=device) % 13)
        .reshape(1, 4, 128)
        .to(torch.float8_e4m3fn)
    )
    scales = torch.tensor([[1.0, 2.0, 3.0, 4.0]], device=device)
    packed = torch.cat(
        (
            payload.view(torch.uint8).reshape(1, -1),
            scales.view(torch.uint8).reshape(1, -1),
        ),
        1,
    ).reshape(1, 4, 132)
    dense = payload.float() * scales[:, :, None]
    q = torch.ones(3, 1, 128, device=device)
    table = torch.zeros(1, 1, device=device, dtype=torch.int64)
    cu = torch.tensor([0, 3], device=device, dtype=torch.int64)
    seq = torch.tensor([4], device=device, dtype=torch.int64)
    actual = packed_adapter.forward(q, packed, table, cu, seq)
    expected = dense_adapter.forward(q, dense, table, cu, seq)
    torch.testing.assert_close(actual, expected)
    cu.zero_()
    seq.zero_()
    assert packed_adapter.forward(q[:0], packed, table, cu, seq).shape == (0, 1, 2)


def test_sparse_strided_fp16_query_tiles():
    device = torch.device("cuda")
    selector = SparseAttLoDSelector(2, 2, 3, 8, 4, 2, 2, 4, 2, device)
    adapter = SparseAttLoDPrefill(
        SparseAttLoDSession(selector, 2), 5, query_dtype=torch.float16
    )
    q = torch.randn(2, 5, 3, device=device, dtype=torch.float16).transpose(0, 1)
    keys = torch.randn(2, 4, 3, device=device)
    table = torch.tensor([[0, 1]], device=device, dtype=torch.int32)
    cu = torch.tensor([0, 5], device=device, dtype=torch.int32)
    seq = torch.tensor([7], device=device, dtype=torch.int32)
    actual = adapter.forward(q, keys, table, cu, seq).clone()
    expected = adapter.forward(q.contiguous(), keys, table, cu, seq)
    torch.testing.assert_close(actual, expected)
    cu[-1] = 3
    padded = adapter.forward(q, keys, table, cu, seq).clone()
    expected = adapter.forward(q[:3].contiguous(), keys, table, cu, seq)
    torch.testing.assert_close(padded[:3], expected)
    assert padded[3:].eq(-1).all().item()
