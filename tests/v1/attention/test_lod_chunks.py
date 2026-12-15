# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Independent page/chunk cache policies, leader indexing and graph replay."""

import pytest
import torch

from vllm.v1.attention.lod.chunks import LoDChunkBuffers
from vllm.v1.attention.lod.config import LoDGeometry
from vllm.v1.attention.lod.pages import LoDPageBuffers

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


@pytest.mark.parametrize("page_policy", ["cache", "rebuild"])
@pytest.mark.parametrize("chunk_policy", ["cache", "rebuild"])
@pytest.mark.parametrize("chunk_size", [2, 4, 8])
@pytest.mark.parametrize("scaling", ["mean", "rms"])
@pytest.mark.parametrize("dtype", ["fp32", "bf16"])
def test_chunk_policy_oracle(page_policy, chunk_policy, chunk_size, scaling, dtype):
    torch.manual_seed(25)
    device = torch.device("cuda")
    cfg = LoDGeometry(
        allocation_block_size=4,
        kernel_block_size=4,
        page_size=2,
        chunk_enabled=True,
        chunk_size=chunk_size,
        page_cache_policy=page_policy,
        chunk_cache_policy=chunk_policy,
        key_scaling=scaling,
        summary_dtype=dtype,
        rms_scale_max=2.5,
    )
    pages = LoDPageBuffers(2, 16, 3, cfg, device, num_blocks=4)
    chunks = LoDChunkBuffers(2, 16, 3, cfg, device, num_blocks=4)
    keys = torch.randn(4, 4, 3, device=device)
    table = torch.tensor([[2, 0, 3, 1], [2, 0, 3, 1]], device=device, dtype=torch.int32)
    lengths = torch.tensor([16, 10], device=device, dtype=torch.int32)
    if page_policy == "cache":
        pages.rebuild_physical(
            keys, torch.full((4,), 4, device=device, dtype=torch.int32)
        )
    else:
        pages.rebuild(keys, table, lengths)
    chunks.rebuild_from_pages(pages, lengths, block_table=table)
    logical = keys[table[0]].reshape(16, 3).cpu()
    for row, length in enumerate(lengths.tolist()):
        for chunk in range(16 // chunk_size):
            start = chunk * chunk_size
            count = max(0, min(chunk_size, length - start))
            if chunk_policy == "cache":
                # Partial chunks cannot consume a shared prefix's complete entry.
                if count != chunk_size:
                    continue
                leader = table[row, (start + chunk_size - 1) // 4].item()
                slot = start % 4 // chunk_size if chunk_size <= 4 else 0
                index = (leader, slot)
            else:
                index = (row, chunk)
            values = logical[start : start + count]
            sums = values.sum(0) if count else torch.zeros(3)
            rms = values.square().mean(-1).sqrt().sum() if count else torch.tensor(0.0)
            mean = sums / max(1, count)
            if scaling == "rms":
                ratio = (rms / max(1, count)) / mean.square().mean().sqrt().clamp_min(
                    1e-30
                )
                mean *= ratio.clamp(1, 2.5)
            assert chunks.count[index].item() == count
            torch.testing.assert_close(
                chunks.key_sum[index].cpu(), sums, atol=1e-6, rtol=1e-5
            )
            torch.testing.assert_close(chunks.key_rms_sum[index].cpu(), rms)
            torch.testing.assert_close(
                chunks.representatives[index].cpu(),
                mean.to(chunks.representatives.dtype),
                atol=0.02 if dtype == "bf16" else 1e-6,
                rtol=0.01 if dtype == "bf16" else 1e-5,
            )


def test_chunk_leader_graph_and_stale_invalidation():
    device = torch.device("cuda")
    cfg = LoDGeometry(
        allocation_block_size=4,
        kernel_block_size=4,
        page_size=2,
        chunk_enabled=True,
        chunk_size=8,
        page_cache_policy="cache",
        chunk_cache_policy="cache",
        key_scaling="mean",
        summary_dtype="fp32",
    )
    pages = LoDPageBuffers(2, 16, 3, cfg, device, num_blocks=4)
    chunks = LoDChunkBuffers(2, 16, 3, cfg, device, num_blocks=4)
    keys = torch.arange(48.0, device=device).reshape(4, 4, 3)
    valid = torch.full((4,), 4, device=device, dtype=torch.int32)
    table = torch.tensor([[2, 0, 3, 1], [2, 0, 3, 1]], device=device, dtype=torch.int32)
    lengths = torch.zeros(2, device=device, dtype=torch.int32)
    pages.rebuild_physical(keys, valid)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        chunks.rebuild_from_pages(pages, lengths, block_table=table)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        chunks.rebuild_from_pages(pages, lengths, block_table=table)
    lengths.fill_(16)
    graph.replay()
    assert chunks.count[:, 0].tolist() == [8, 8, 0, 0]
    logical = keys[table[0]].reshape(2, 8, 3).sum(1)
    torch.testing.assert_close(chunks.key_sum[:2, 0], logical)
    assert chunks.owners[:2, 0].tolist() == [0, 1]
    lengths.fill_(8)
    graph.replay()
    assert chunks.count[:, 0].tolist() == [8, 0, 0, 0]
    # Missing source page invalidates the whole cached chunk, not a partial sum.
    pages.count[2, 0] = 0
    graph.replay()
    assert chunks.count.sum().item() == 0


def test_chunk_prefix_stops_before_future_or_missing_pages():
    device = torch.device("cuda")
    cfg = LoDGeometry(
        allocation_block_size=8,
        kernel_block_size=4,
        page_size=2,
        chunk_enabled=True,
        chunk_size=8,
        page_cache_policy="cache",
        chunk_cache_policy="rebuild",
        key_scaling="mean",
        summary_dtype="fp32",
    )
    pages = LoDPageBuffers(2, 16, 3, cfg, device, num_blocks=4)
    chunks = LoDChunkBuffers(2, 16, 3, cfg, device)
    keys = torch.arange(48.0, device=device).reshape(4, 4, 3)
    table = torch.tensor([[2, 0, 3, 1]], device=device, dtype=torch.int64)
    lengths = torch.tensor([9], device=device, dtype=torch.int64)
    pages.rebuild_physical(keys, torch.full((4,), 4, device=device, dtype=torch.int32))
    chunks.rebuild_from_pages(pages, lengths, block_table=table)
    # Physical page at token 8 contains future token 9, so it is excluded.
    assert chunks.count.tolist() == [[8, 0], [0, 0]]
    pages.count[2, 1] = 0
    chunks.rebuild_from_pages(pages, lengths, block_table=table)
    # Do not sum pages later than this hole or misrepresent count as a prefix.
    assert chunks.count.tolist() == [[2, 0], [0, 0]]
    torch.testing.assert_close(chunks.key_sum[0, 0], keys[2, :2].sum(0))


def test_shared_prefix_divergent_chunk_leaders():
    device = torch.device("cuda")
    cfg = LoDGeometry(
        allocation_block_size=4,
        kernel_block_size=4,
        page_size=2,
        chunk_enabled=True,
        chunk_size=8,
        page_cache_policy="cache",
        chunk_cache_policy="cache",
        key_scaling="mean",
        summary_dtype="fp32",
    )
    pages = LoDPageBuffers(2, 16, 3, cfg, device, num_blocks=6)
    chunks = LoDChunkBuffers(2, 16, 3, cfg, device, num_blocks=6)
    keys = torch.arange(72.0, device=device).reshape(6, 4, 3)
    table = torch.tensor([[2, 0, 3, 1], [2, 0, 5, 4]], device=device, dtype=torch.int32)
    lengths = torch.full((2,), 16, device=device, dtype=torch.int32)
    pages.rebuild_physical(keys, torch.full((6,), 4, device=device, dtype=torch.int32))
    chunks.rebuild_from_pages(pages, lengths, block_table=table)
    assert chunks.count[:, 0].tolist() == [8, 8, 0, 0, 8, 0]
    assert chunks.owners[[0, 1, 4], 0].tolist() == [0, 1, 3]
    torch.testing.assert_close(chunks.key_sum[0, 0], keys[[2, 0]].sum((0, 1)))
    torch.testing.assert_close(chunks.key_sum[1, 0], keys[[3, 1]].sum((0, 1)))
    torch.testing.assert_close(chunks.key_sum[4, 0], keys[[5, 4]].sum((0, 1)))
