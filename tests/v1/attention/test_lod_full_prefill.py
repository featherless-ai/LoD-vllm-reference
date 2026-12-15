# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Causal ragged full-attention scheduling with native packed caches."""

import pytest
import torch

from vllm.v1.attention.lod.full_attn import FullAttLoDState
from vllm.v1.attention.lod.prefill import FullAttLoDPrefill
from vllm.v1.attention.lod.selector import FullAttLoDSelector
from vllm.v1.attention.lod.session import FullAttLoDSession

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


@pytest.mark.parametrize("residual", ["mean", "rms", "none"])
@pytest.mark.parametrize("top_pages", [1, 4])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("query_dtype", [torch.float32, torch.float16])
def test_full_ragged_prefill_and_replay(residual, top_pages, dtype, query_dtype):
    if (
        dtype == torch.float8_e4m3fn
        and torch.version.hip is None
        and torch.cuda.get_device_capability() < (8, 9)
    ):
        pytest.skip("native FP8 requires CUDA capability >= 8.9")
    torch.manual_seed(247)
    device = torch.device("cuda")
    scales = (
        dict(
            key_scale=torch.tensor([0.5, 1.5], device=device),
            value_scale=torch.tensor(0.3, device=device),
        )
        if dtype == torch.float8_e4m3fn
        else {}
    )

    def session(tile):
        state = FullAttLoDState(
            4, 4, 2, 2, 5, 3, tile, 4, top_pages, device, summary_dtype=torch.float32
        )
        selector = FullAttLoDSelector(
            state, 8, chunk_size=4, window_chunks=2, top_chunks=2, top_pages=top_pages
        )
        return FullAttLoDSession(
            state, selector, scale=0.4, residual=residual, **scales
        )

    tiled = FullAttLoDPrefill(session(2), 5, query_dtype=query_dtype)
    reference = session(5)
    packed = torch.randn(4, 2, 4, 8, device=device).to(dtype)
    keys = packed[..., :5].transpose(1, 2)
    values = packed[..., 5:].transpose(1, 2)
    q = torch.randn(4, 5, 5, device=device, dtype=query_dtype).transpose(0, 1)
    table = torch.tensor([[2, 0], [0, 3], [1, 3]], device=device, dtype=torch.int32)
    cu = torch.tensor([0, 3, 3, 5], device=device, dtype=torch.int32)
    seq = torch.tensor([7, 0, 6], device=device, dtype=torch.int32)
    args = (q, keys, values, table, cu, seq)
    result = tiled.forward(*args)
    requests = torch.tensor([0, 0, 0, 2, 2], device=device, dtype=torch.int32)
    lengths = torch.tensor([5, 6, 7, 5, 6], device=device, dtype=torch.int32)
    expected = reference.forward_prefill(
        q.contiguous(),
        keys,
        values,
        table,
        requests,
        lengths,
        torch.tensor([3, 4, 4, 2], device=device, dtype=torch.int32),
    )
    torch.testing.assert_close(result, expected)
    if top_pages == 4:
        k = keys.float()
        v = values.float()
        if scales:
            k *= scales["key_scale"][None, None, :, None]
            v *= scales["value_scale"]
        for row, (request, length) in enumerate(
            zip(requests.tolist(), lengths.tolist())
        ):
            logical_k = k[table[request]].reshape(8, 2, 5)[:length].cpu()
            logical_v = v[table[request]].reshape(8, 2, 3)[:length].cpu()
            for head in range(4):
                logits = logical_k[:, head // 2] @ q[row, head].float().cpu() * 0.4
                oracle = logits.softmax(0) @ logical_v[:, head // 2]
                torch.testing.assert_close(
                    result[row, head].cpu(), oracle, atol=1e-6, rtol=1e-5
                )
    assert tiled.requests.tolist() == [2, -1]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        tiled.forward(*args)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = tiled.forward(*args)
    cu.copy_(torch.tensor([0, 1, 2, 5], device=device, dtype=torch.int32))
    seq.copy_(torch.tensor([2, 3, 7], device=device, dtype=torch.int32))
    q.neg_()
    graph.replay()
    expected = reference.forward_prefill(
        q.contiguous(),
        keys,
        values,
        table,
        torch.tensor([0, 1, 2, 2, 2], device=device, dtype=torch.int32),
        torch.tensor([2, 3, 5, 6, 7], device=device, dtype=torch.int32),
        torch.tensor([3, 4, 2, 3], device=device, dtype=torch.int32),
    )
    torch.testing.assert_close(result, expected)
    cu[-1] = 6
    graph.replay()
    assert result.eq(0).all().item()
    cu.zero_()
    assert tiled.forward(q[:0], keys, values, table, cu, seq).shape == (0, 4, 3)


@pytest.mark.parametrize("output_dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("strided", [False, True])
def test_full_prefill_caller_output(output_dtype, strided):
    device = torch.device("cuda")
    state = FullAttLoDState(
        2, 4, 2, 1, 2, 2, 2, 1, 4, device, summary_dtype=torch.float32
    )
    selector = FullAttLoDSelector(
        state, 8, chunk_size=4, window_chunks=2, top_chunks=2, top_pages=4
    )
    session = FullAttLoDSession(state, selector, scale=0.5)
    owned = FullAttLoDPrefill(session, 3, query_dtype=torch.float32)
    borrowed = FullAttLoDPrefill(
        session, 3, query_dtype=torch.float32, allocate_output=False
    )
    assert borrowed.output is None
    keys = torch.randn(2, 4, 1, 2, device=device)
    values = torch.randn_like(keys)
    queries = torch.randn(3, 1, 2, device=device)
    table = torch.tensor([[0, 1]], device=device, dtype=torch.int32)
    cu = torch.tensor([0, 3], device=device, dtype=torch.int32)
    seq = torch.tensor([7], device=device, dtype=torch.int32)
    args = (queries, keys, values, table, cu, seq)
    expected = owned.forward(*args).to(output_dtype)
    output = torch.empty(3, 1, 4 if strided else 2, device=device, dtype=output_dtype)
    if strided:
        output = output[..., ::2]
    assert borrowed.forward(*args, output=output) is output
    torch.testing.assert_close(output, expected)
    allocated = torch.accelerator.memory_allocated(device)
    borrowed.forward(*args, output=output)
    assert torch.accelerator.memory_allocated(device) == allocated
    with pytest.raises(ValueError, match="output geometry/dtype"):
        borrowed.forward(*args, output=output[:2])
    with pytest.raises(ValueError, match="caller-owned output"):
        borrowed.forward(*args)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        borrowed.forward(*args, output=output)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        borrowed.forward(*args, output=output)
    queries.neg_()
    graph.replay()
    expected = owned.forward(*args).to(output_dtype)
    torch.testing.assert_close(output, expected)
    cu.zero_()
    assert borrowed.forward(
        queries[:0], keys, values, table, cu, seq, output=output[:0]
    ).shape == (0, 1, 2)
