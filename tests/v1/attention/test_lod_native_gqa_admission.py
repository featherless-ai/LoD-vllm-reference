# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Head-local centroid transactions borrowing unexpanded parent metadata."""

import pytest
import torch

from vllm.v1.attention.lod.admission import LoDCentroidAdmission
from vllm.v1.attention.lod.centroids import LoDCentroidHierarchy
from vllm.v1.attention.lod.progress import LoDCentroidProgress

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


def chain(heads):
    """Three request slots, including one inactive slot, each owning KV heads."""
    h = LoDCentroidHierarchy(
        3 * heads, 2, 4, 3, torch.device("cuda"), summary_dtype=torch.float32
    )
    return LoDCentroidAdmission(
        LoDCentroidProgress(h, 3, 24, 8), min_centroids=2, growth_factor=1.0
    )


@pytest.mark.parametrize("heads", [1, 3])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, "fp8"])
@pytest.mark.parametrize("mode", ["none", "scalar", "head", "token_head"])
def test_gqa_native_graph_matches_separate_head_transactions(heads, dtype, mode):
    missing_scale = dtype == "fp8" and mode == "none"
    if dtype == "fp8":
        if torch.version.hip is None and torch.cuda.get_device_capability() < (8, 9):
            pytest.skip("native FP8 requires CUDA capability >= 8.9")
        dtype = torch.float8_e4m3fnuz if torch.version.hip else torch.float8_e4m3fn
    torch.manual_seed(197)
    # Native full-attention layout: split K from interleaved K/V, then transpose.
    native = torch.randn(5, heads, 4, 6, device="cuda").to(dtype)
    keys = native[..., :3].transpose(1, 2)
    if mode == "none":
        scale = None
    elif mode == "scalar":
        scale = torch.tensor(0.7, device="cuda")
    elif mode == "head":
        scale = torch.rand(heads, device="cuda") + 0.2
    else:
        scale = torch.rand(5, 4, heads, device="cuda") + 0.2
    actual = chain(heads)
    refs = [chain(1) for _ in range(heads)]
    # Strided parent table, with units crossing physical block boundaries.
    table = torch.tensor(
        [[3, 0, 1, 0, 4, 0], [2, 0, 4, 0, 1, 0]], device="cuda", dtype=torch.int32
    )[:, ::2]
    lengths = torch.tensor([6, 12], device="cuda", dtype=torch.int32)
    generations = torch.full((2,), -1, device="cuda", dtype=torch.int64)
    if missing_scale:
        with pytest.raises(ValueError, match="explicit scale"):
            actual.advance_native(keys, table, lengths, generations, null_block_id=0)
        assert (actual.progress.wanted_generation == -1).all()
        return
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual.advance_native(
            keys, table, lengths, generations, null_block_id=0, key_scale=scale
        )
    for epoch in (0, 1):
        if epoch:
            keys.copy_((keys.float() * 0.5).to(dtype))
            table.copy_(table.flip(1))
            if scale is not None:
                scale.mul_(1.25)
        generations.copy_(torch.tensor([epoch, 4 + epoch], device="cuda"))
        decoded = keys.float()
        if mode == "scalar":
            decoded = decoded * scale
        elif mode == "head":
            decoded = decoded * scale[None, None, :, None]
        elif mode == "token_head":
            decoded = decoded * scale[..., None]
        for _ in range(2):
            graph.replay()
            for head, ref in enumerate(refs):
                ref.advance_native(
                    decoded[:, :, head, :], table, lengths, generations, null_block_id=0
                )
        p = actual.progress
        for head, ref in enumerate(refs):
            for name in ("sums", "rms", "counts", "lengths", "representatives"):
                value = getattr(p.hierarchy, name)
                value = value.reshape(3, heads, *value.shape[1:])[:, head]
                torch.testing.assert_close(
                    value, getattr(ref.progress.hierarchy, name), rtol=1e-4, atol=1e-4
                )
            for name in (
                "generation",
                "wanted_generation",
                "coverage",
                "status",
                "valid",
            ):
                torch.testing.assert_close(
                    getattr(p, name).reshape(3, heads)[:, head],
                    getattr(ref.progress, name),
                )
            for request, units in ((0, 2), (1, 4)):
                torch.testing.assert_close(
                    p.unit_owners[request * heads + head, :units],
                    ref.progress.unit_owners[request, :units],
                )
        assert p.coverage.reshape(3, heads)[:, 0].tolist() == [6, 12, 0]


def test_gqa_bad_head_scale_isolated_and_epoch_recovery():
    a = chain(3)
    keys = torch.ones(3, 4, 3, 3, device="cuda")
    table = torch.tensor([[1, 2]], device="cuda", dtype=torch.int32)
    lengths = torch.tensor([6], device="cuda", dtype=torch.int32)
    gen = torch.tensor([-1], device="cuda", dtype=torch.int64)
    scale = torch.tensor([1.0, float("nan"), 2.0], device="cuda")
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        a.advance_native(keys, table, lengths, gen, null_block_id=0, key_scale=scale)
    gen.fill_(0)
    graph.replay()
    assert a.progress.status[:3].tolist() == [0, 1, 0]
    assert a.progress.coverage[:3].tolist() == [6, 0, 6]
    scale[1] = 1.0
    graph.replay()
    assert a.progress.status[:3].tolist() == [0, 1, 0]  # failure stays latched
    gen.fill_(1)
    graph.replay()
    assert a.progress.status[:3].tolist() == [0, 0, 0]
    assert a.progress.coverage[:3].tolist() == [6, 6, 6]


def test_gqa_geometry_and_scale_validation_before_mutation():
    a = chain(1)  # three rows cannot represent whole requests with two KV heads
    keys = torch.ones(3, 4, 2, 3, device="cuda")
    table = torch.tensor([[1, 2]], device="cuda", dtype=torch.int32)
    lengths = torch.tensor([6], device="cuda", dtype=torch.int32)
    gen = torch.zeros(1, device="cuda", dtype=torch.int64)
    with pytest.raises(ValueError, match="geometry"):
        a.advance_native(keys, table, lengths, gen, null_block_id=0)
    assert (a.progress.wanted_generation == -1).all()
    a = chain(2)
    for scale in (
        torch.ones(3, 4, device="cuda"),
        torch.ones(2, device="cpu"),
        torch.ones(4, device="cuda")[::2],
    ):
        with pytest.raises(ValueError, match="scale|alias"):
            a.advance_native(
                keys, table, lengths, gen, null_block_id=0, key_scale=scale
            )
    assert a.rms[0].shape == (2,)
    with pytest.raises(ValueError, match="alias"):
        a.advance_native(keys, table, lengths, gen, null_block_id=0, key_scale=a.rms[0])
    assert (a.progress.wanted_generation == -1).all()
    with pytest.raises(ValueError, match="geometry"):
        a.advance_native(
            keys, table.expand(4, 2), lengths.expand(4), gen.expand(4), null_block_id=0
        )
    assert (a.progress.coverage == 0).all()


@pytest.mark.parametrize("bad_block", [-1, 0, 3, 2147483647])
def test_gqa_mapping_failure_all_heads_and_graph_recovery(bad_block):
    a = chain(3)
    keys = torch.ones(3, 4, 3, 3, device="cuda")
    scale = torch.ones(3, 4, 3, device="cuda")
    table = torch.tensor([[1, 2], [bad_block, 2]], device="cuda", dtype=torch.int32)
    lengths = torch.full((2,), 6, device="cuda", dtype=torch.int32)
    gen = torch.full((2,), -1, device="cuda", dtype=torch.int64)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        a.advance_native(keys, table, lengths, gen, null_block_id=0, key_scale=scale)
    gen.fill_(0)
    graph.replay()
    assert a.progress.status.reshape(3, 3).tolist() == [[0] * 3, [1] * 3, [0] * 3]
    assert a.progress.coverage.reshape(3, 3).tolist() == [[6] * 3, [0] * 3, [0] * 3]
    assert (a.progress.hierarchy.counts[3:6] == 0).all()
    table[1, 0] = 1
    gen.fill_(1)
    graph.replay()
    assert (a.progress.status == 0).all()
    assert a.progress.coverage.reshape(3, 3).tolist() == [[6] * 3, [6] * 3, [0] * 3]


def test_gqa_broadcast_readonly_parent_table():
    a = chain(3)
    keys = torch.ones(3, 4, 3, 3, device="cuda")
    table = torch.tensor([[1, 2]], device="cuda", dtype=torch.int32).expand(2, 2)
    lengths = torch.full((2,), 6, device="cuda", dtype=torch.int32)
    gen = torch.tensor([5, 7], device="cuda", dtype=torch.int64)
    a.advance_native(keys, table, lengths, gen, null_block_id=0)
    assert a.progress.generation.reshape(3, 3).tolist() == [[5] * 3, [7] * 3, [-1] * 3]
    assert a.progress.coverage.reshape(3, 3).tolist() == [[6] * 3, [6] * 3, [0] * 3]
