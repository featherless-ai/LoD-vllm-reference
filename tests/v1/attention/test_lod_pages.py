# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Page storage policies, summary precision and replay-variable lengths."""

import pytest
import torch

from vllm.v1.attention.lod.config import LoDGeometry
from vllm.v1.attention.lod.pages import LoDPageBuffers

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


@pytest.mark.parametrize("policy", ["cache", "rebuild"])
@pytest.mark.parametrize("scaling", ["mean", "rms"])
@pytest.mark.parametrize("dtype", ["bf16", "fp32"])
def test_page_statistics(policy, scaling, dtype):
    torch.manual_seed(44)
    device = torch.device("cuda")
    geometry = LoDGeometry(
        allocation_block_size=4,
        kernel_block_size=4,
        page_size=2,
        chunk_size=2,
        page_cache_policy=policy,
        summary_dtype=dtype,
        key_scaling=scaling,
        rms_scale_max=2.5,
    )
    pages = LoDPageBuffers(2, 9, 3, geometry, device, num_blocks=3)
    keys = torch.randn(3, 4, 3, device=device)
    table = torch.tensor([[2, 0, 1], [1, 2, 0]], device=device, dtype=torch.int32)
    if policy == "cache":
        lengths = torch.tensor([4, 3, 0], device=device, dtype=torch.int32)
        pages.rebuild_physical(keys, lengths)
        logical = keys.cpu()
    else:
        lengths = torch.tensor([9, 3], device=device, dtype=torch.int32)
        pages.rebuild(keys, table, lengths)
        logical = keys[table].reshape(2, 12, 3).cpu()
    for row, length in enumerate(lengths.tolist()):
        for page in range(pages.count.shape[1]):
            values = logical[row, page * 2 : min(page * 2 + 2, length)]
            count = max(0, min(2, length - page * 2))
            sums = values.sum(0) if count else torch.zeros(3)
            rms = values.square().mean(-1).sqrt().sum() if count else torch.tensor(0.0)
            mean = sums / max(1, count)
            if scaling == "rms":
                ratio = (rms / max(1, count)) / mean.square().mean().sqrt().clamp_min(
                    1e-30
                )
                mean *= ratio.clamp(1, 2.5)
            assert pages.count[row, page].item() == count
            torch.testing.assert_close(pages.key_sum[row, page].cpu(), sums)
            torch.testing.assert_close(pages.key_rms_sum[row, page].cpu(), rms)
            torch.testing.assert_close(
                pages.representatives[row, page].cpu(),
                mean.to(pages.representatives.dtype),
            )


def test_request_page_append_and_graph():
    device = torch.device("cuda")
    geometry = LoDGeometry(
        allocation_block_size=4,
        kernel_block_size=4,
        page_size=2,
        chunk_size=2,
        summary_dtype="fp32",
        key_scaling="mean",
    )
    pages = LoDPageBuffers(1, 8, 3, geometry, device)
    keys = torch.arange(24.0, device=device).reshape(2, 4, 3)
    table = torch.tensor([[0, 1]], device=device, dtype=torch.int32)
    lengths = torch.tensor([3], device=device, dtype=torch.int32)
    previous = torch.tensor([3], device=device, dtype=torch.int32)
    pages.rebuild(keys, table, lengths)
    before = pages.key_sum[:, 0].clone()
    lengths.fill_(5)
    keys[0, 3] += 100
    pages.rebuild(keys, table, lengths, previous)
    torch.testing.assert_close(pages.key_sum[:, 0], before)
    torch.testing.assert_close(pages.key_sum[0, 1], keys[0, 2:].sum(0))
    assert pages.count.tolist() == [[2, 2, 1, 0]]
    lengths.zero_()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        pages.rebuild(keys, table, lengths)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        pages.rebuild(keys, table, lengths)
    lengths.fill_(8)
    graph.replay()
    torch.testing.assert_close(pages.key_sum[0], keys.reshape(4, 2, 3).sum(1))
    lengths.zero_()
    graph.replay()
    assert pages.count.tolist() == [[0, 0, 0, 0]]


def test_native_scaled_pages():
    if torch.version.hip is None and torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("native FP8 requires CUDA capability >= 8.9")
    device = torch.device("cuda")
    geometry = LoDGeometry(
        allocation_block_size=4,
        kernel_block_size=4,
        page_size=2,
        chunk_size=2,
        page_cache_policy="cache",
        summary_dtype="fp32",
        key_scaling="mean",
    )
    pages = LoDPageBuffers(1, 4, 3, geometry, device, num_blocks=1)
    keys = torch.arange(12.0, device=device).reshape(1, 4, 3).to(torch.float8_e4m3fn)
    scale = torch.tensor([[1.0, 2.0, 3.0, 4.0]], device=device)
    valid = torch.tensor([3], device=device, dtype=torch.int32)
    pages.rebuild_physical(keys, valid, key_scale=scale)
    expected = keys.float() * scale[:, :, None]
    torch.testing.assert_close(pages.key_sum[0, 0], expected[0, :2].sum(0))
    torch.testing.assert_close(pages.key_sum[0, 1], expected[0, 2])


def test_packed_pages_and_invalid_mapping():
    if torch.version.hip is None and torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("native FP8 requires CUDA capability >= 8.9")
    device = torch.device("cuda")
    geometry = LoDGeometry(
        allocation_block_size=4,
        kernel_block_size=4,
        page_size=2,
        chunk_size=2,
        summary_dtype="fp32",
        key_scaling="mean",
    )
    pages = LoDPageBuffers(
        1, 4, 128, geometry, device, codec_name="dsa_fp8_132b_e4m3fn"
    )
    payload = (
        (torch.arange(512, device=device).float() % 13)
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
    lengths = torch.tensor([3], device=device, dtype=torch.int64)
    table = torch.zeros(1, 1, device=device, dtype=torch.int64)
    pages.rebuild(packed, table, lengths)
    dequant = payload.float() * scales[:, :, None]
    torch.testing.assert_close(pages.key_sum[0, 0], dequant[0, :2].sum(0))
    torch.testing.assert_close(pages.key_sum[0, 1], dequant[0, 2])
    with pytest.raises(ValueError, match="own scales"):
        pages.rebuild(packed, table, lengths, key_scale=scales)
    table.fill_(-1)
    pages.rebuild(packed, table, lengths)
    torch.testing.assert_close(pages.count, torch.zeros_like(pages.count))
    torch.testing.assert_close(
        pages.representatives, torch.zeros_like(pages.representatives)
    )


def test_page_append_graph_and_truncation():
    device = torch.device("cuda")
    geometry = LoDGeometry(
        allocation_block_size=4,
        kernel_block_size=4,
        page_size=2,
        chunk_size=2,
        summary_dtype="fp32",
        key_scaling="mean",
    )
    pages = LoDPageBuffers(1, 8, 3, geometry, device)
    keys = torch.arange(24.0, device=device).reshape(2, 4, 3)
    table = torch.tensor([[0, 1]], device=device, dtype=torch.int32)
    lengths = torch.tensor([3], device=device, dtype=torch.int32)
    previous = torch.tensor([3], device=device, dtype=torch.int32)
    pages.rebuild(keys, table, lengths)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        pages.rebuild(keys, table, lengths, previous)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        pages.rebuild(keys, table, lengths, previous)
    lengths.fill_(8)
    graph.replay()
    torch.testing.assert_close(pages.representatives[0], keys.reshape(4, 2, 3).mean(1))
    expected_rms = keys.square().mean(-1).sqrt().reshape(4, 2).sum(1)
    torch.testing.assert_close(pages.key_rms_sum[0], expected_rms)
    previous.fill_(8)
    lengths.fill_(1)
    graph.replay()
    assert pages.count.tolist() == [[1, 0, 0, 0]]
    torch.testing.assert_close(
        pages.key_sum[0, 1:], torch.zeros_like(pages.key_sum[0, 1:])
    )
