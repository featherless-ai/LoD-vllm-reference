# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Full-attention native packed/view layouts without cache materialization."""

import pytest
import torch

from vllm.v1.attention.lod.full_attn import FullAttLoDState

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


def views(layout, dtype):
    # Prefix/suffix padding and K/V slicing test nonzero storage offsets too.
    shape = (5, 4, 2, 11) if layout == "nhd" else (5, 2, 4, 11)
    packed = torch.randn(shape, device="cuda").to(dtype)[1:]
    if layout == "hnd":
        packed = packed.transpose(1, 2)
    if layout in ("nhd", "hnd"):
        return packed[..., 1:6], packed[..., 6:9]
    keys = torch.randn(4, 4, 2, 10, device="cuda").to(dtype)[..., ::2]
    values = torch.randn(4, 4, 2, 9, device="cuda").to(dtype)[..., ::3]
    return keys, values


@pytest.mark.parametrize("layout", ["nhd", "hnd", "dim_stride"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("residual", ["mean", "rms", "none"])
def test_native_views_match_dense(layout, dtype, residual):
    if (
        dtype == torch.float8_e4m3fn
        and torch.version.hip is None
        and torch.cuda.get_device_capability() < (8, 9)
    ):
        pytest.skip("native FP8 requires CUDA capability >= 8.9")
    torch.manual_seed(992)
    device = torch.device("cuda")
    keys, values = views(layout, dtype)
    assert not keys.is_contiguous() and not values.is_contiguous()
    q = torch.randn(3, 4, 10, device=device, dtype=torch.bfloat16)[..., ::2]
    state = FullAttLoDState(
        4, 4, 2, 2, 5, 3, 3, 4, 2, device, summary_dtype=torch.float32
    )
    dense = FullAttLoDState(
        4, 4, 2, 2, 5, 3, 3, 4, 2, device, summary_dtype=torch.float32
    )
    table = torch.tensor([[2, 0, 3, 1], [1, 3, 0, 2]], device=device, dtype=torch.int32)
    requests = torch.tensor([0, 1, -1], device=device, dtype=torch.int32)
    lengths = torch.tensor([15, 7, 4], device=device, dtype=torch.int32)
    selected = (
        torch.tensor([0, 3], device=device, dtype=torch.int32)
        .expand(3, 4, 2)
        .contiguous()
    )
    valid = torch.full((4,), 4, device=device, dtype=torch.int32)
    scales = (
        dict(
            key_scale=torch.tensor([0.5, 1.5], device=device),
            value_scale=torch.tensor([0.7, 1.2], device=device),
        )
        if dtype == torch.float8_e4m3fn
        else {}
    )
    state.rebuild(keys, values, valid, **scales)
    dense.rebuild(keys.contiguous(), values.contiguous(), valid, **scales)
    torch.testing.assert_close(state.mean_k, dense.mean_k)
    torch.testing.assert_close(state.mean_v, dense.mean_v)
    torch.testing.assert_close(state.rms, dense.rms)
    kwargs = dict(
        scale=0.4,
        residual=residual,
        sink_tokens=1,
        local_tokens=1,
        rms_scale_max=2.5,
        **scales,
    )
    result = state.attend(q, keys, values, table, requests, lengths, selected, **kwargs)
    expected = dense.attend(
        q.contiguous(),
        keys.contiguous(),
        values.contiguous(),
        table,
        requests,
        lengths,
        selected,
        **kwargs,
    )
    torch.testing.assert_close(result, expected)


def test_packed_native_views_graph_replay():
    device = torch.device("cuda")
    keys, values = views("hnd", torch.float32)
    q = torch.randn(1, 4, 10, device=device)[..., ::2]
    state = FullAttLoDState(
        4, 4, 2, 2, 5, 3, 1, 4, 8, device, summary_dtype=torch.float32
    )
    table = torch.tensor([[2, 0, 3, 1]], device=device, dtype=torch.int32)
    requests = torch.zeros(1, device=device, dtype=torch.int32)
    lengths = torch.zeros(1, device=device, dtype=torch.int32)
    selected = (
        torch.arange(8, device=device, dtype=torch.int32).expand(1, 4, 8).contiguous()
    )
    valid = torch.full((4,), 4, device=device, dtype=torch.int32)

    def run():
        state.rebuild(keys, values, valid)
        return state.attend(
            q, keys, values, table, requests, lengths, selected, scale=0.4
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = run()
    lengths.fill_(15)
    keys.add_(0.25)
    values.mul_(0.5)
    q.neg_()
    graph.replay()
    logical_k = keys[table[0]].reshape(16, 2, 5)[:15].cpu()
    logical_v = values[table[0]].reshape(16, 2, 3)[:15].cpu()
    for head in range(4):
        scores = logical_k[:, head // 2] @ q[0, head].cpu() * 0.4
        expected = scores.softmax(0) @ logical_v[:, head // 2]
        torch.testing.assert_close(
            result[0, head].cpu(), expected, atol=1e-6, rtol=1e-5
        )


@pytest.mark.parametrize("scale_mode", ["scalar", "token"])
def test_strided_fp8_logical_scales_and_metadata_checks(scale_mode):
    if torch.version.hip is None and torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("native FP8 requires CUDA capability >= 8.9")
    device = torch.device("cuda")
    keys, values = views("hnd", torch.float8_e4m3fn)
    # Head-major queries exercise independent row and head strides.
    q = torch.randn(4, 3, 5, device=device).transpose(0, 1)
    state = FullAttLoDState(
        4, 4, 2, 2, 5, 3, 3, 4, 2, device, summary_dtype=torch.float32
    )
    dense = FullAttLoDState(
        4, 4, 2, 2, 5, 3, 3, 4, 2, device, summary_dtype=torch.float32
    )
    shape = () if scale_mode == "scalar" else (4, 4, 2)
    scales = dict(
        key_scale=torch.rand(shape, device=device) + 0.5,
        value_scale=torch.rand(shape, device=device) + 0.5,
    )
    valid = torch.full((4,), 4, device=device, dtype=torch.int32)
    state.rebuild(keys, values, valid, **scales)
    dense.rebuild(keys.contiguous(), values.contiguous(), valid, **scales)
    torch.testing.assert_close(state.mean_k, dense.mean_k)
    torch.testing.assert_close(state.mean_v, dense.mean_v)
    table = torch.tensor([[2, 0, 3, 1]], device=device, dtype=torch.int32)
    requests = torch.zeros(3, device=device, dtype=torch.int32)
    lengths = torch.tensor([15, 7, 3], device=device, dtype=torch.int32)
    selected = (
        torch.tensor([0, 3], device=device, dtype=torch.int32)
        .expand(3, 4, 2)
        .contiguous()
    )
    actual = state.attend(
        q, keys, values, table, requests, lengths, selected, scale=0.4, **scales
    )
    expected = dense.attend(
        q.contiguous(),
        keys.contiguous(),
        values.contiguous(),
        table,
        requests,
        lengths,
        selected,
        scale=0.4,
        **scales,
    )
    torch.testing.assert_close(actual, expected)
    bad_table = torch.zeros(1, 8, device=device, dtype=torch.int32)[:, ::2]
    with pytest.raises(ValueError, match="contiguity"):
        state.attend(
            q, keys, values, bad_table, requests, lengths, selected, scale=0.4, **scales
        )
    bad_scale = torch.ones(4, 4, 4, device=device)[..., ::2]
    with pytest.raises(ValueError, match="contiguity"):
        state.rebuild(
            keys, values, valid, key_scale=bad_scale, value_scale=scales["value_scale"]
        )
