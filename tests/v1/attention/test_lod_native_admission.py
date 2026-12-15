# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded native gathering against independent logical raw-moment sources."""

import pytest
import torch

from vllm.v1.attention.lod.admission import LoDCentroidAdmission
from vllm.v1.attention.lod.centroids import LoDCentroidHierarchy
from vllm.v1.attention.lod.progress import LoDCentroidProgress

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")


def _require_fp8(dtype):
    # Match the existing sparse FP8 suite's hardware qualification envelope.
    if torch.version.hip is None:
        if dtype in (torch.float8_e4m3fnuz, torch.float8_e5m2fnuz):
            pytest.skip("FNUZ FP8 requires ROCm")
        if torch.cuda.get_device_capability() < (8, 9):
            pytest.skip("native FP8 requires CUDA capability >= 8.9")


def chain(rows, unit, dim):
    h = LoDCentroidHierarchy(rows, 2, 4, dim, torch.device("cuda"))
    p = LoDCentroidProgress(h, unit, 8 * unit, 8)
    return LoDCentroidAdmission(p, min_centroids=1, growth_factor=0.5)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("unit", [3, 4, 129])
@pytest.mark.parametrize("strided", [False, True])
def test_native_matches_logical_moments(dtype, unit, strided):
    torch.manual_seed(19)
    a, ref = chain(3, unit, 5), chain(3, unit, 5)
    cols = (8 * unit + 7) // 8
    keys = torch.randn(cols + 1, 5, 8, device="cuda", dtype=dtype).transpose(1, 2)
    if not strided:
        keys = keys.contiguous()
    storage = torch.zeros(2, cols * 2, device="cuda", dtype=torch.int32)
    table = storage[:, ::2]
    table[0] = torch.arange(1, cols + 1, device="cuda")
    table[1] = table[0].flip(0)
    if not strided:
        table = table.contiguous()
    logical = keys[table.long()].reshape(2, -1, 5)[:, : 8 * unit].float()
    units = logical.reshape(2, 8, unit, 5)
    sums = torch.zeros(3, 8, 5, device="cuda")
    rms = torch.zeros(3, 8, device="cuda")
    sums[:2] = units.sum(2)
    rms[:2] = units.square().mean(-1).sqrt().sum(2)
    counts = torch.full((3, 8), unit, device="cuda", dtype=torch.int32)
    gens = torch.tensor([7, 11], device="cuda", dtype=torch.int64)
    for end in (2 * unit, 4 * unit, 7 * unit, 8 * unit):
        lengths = torch.full((2,), end, device="cuda", dtype=torch.int32)
        a.advance_native(keys, table, lengths, gens, null_block_id=0)
        ref.advance(sums, rms, counts, lengths, gens)
        for name in ("sums", "rms", "counts", "lengths", "assignments"):
            torch.testing.assert_close(
                getattr(a.progress.hierarchy, name),
                getattr(ref.progress.hierarchy, name),
                rtol=1e-4,
                atol=1e-4,
            )
        for name in ("coverage", "status", "valid", "generation", "posting_counts"):
            torch.testing.assert_close(
                getattr(a.progress, name), getattr(ref.progress, name)
            )
    torch.testing.assert_close(a.progress.unit_owners[:2], ref.progress.unit_owners[:2])
    assert a.progress.coverage.tolist() == [8 * unit, 8 * unit, 0]


@pytest.mark.parametrize("bad_block", [-1, 0, 3])
def test_native_graph_transaction_failure_and_recovery(bad_block):
    a = chain(1, 2, 3)
    keys = torch.randn(3, 4, 3, device="cuda", dtype=torch.bfloat16)
    table = torch.tensor([[1, 2]], device="cuda", dtype=torch.int32)
    lengths = torch.tensor([8], device="cuda", dtype=torch.int32)
    gens = torch.tensor([-1], device="cuda", dtype=torch.int64)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        a.advance_native(keys, table, lengths, gens, null_block_id=0)
    gens.fill_(1)
    graph.replay()
    assert a.progress.coverage.item() == 4
    before = a.progress.hierarchy.sums.clone()
    table[0, 1] = bad_block
    graph.replay()
    assert a.progress.status.item() == 1
    assert a.progress.valid.item() == 0
    assert a.progress.coverage.item() == 4
    torch.testing.assert_close(a.progress.hierarchy.sums, before)
    table[0, 1] = 2
    graph.replay()  # an error stays latched until a new generation
    assert a.progress.status.item() == 1
    gens.fill_(2)
    graph.replay()
    assert a.progress.status.item() == 0
    assert a.progress.coverage.item() == 4
    graph.replay()
    assert a.progress.coverage.item() == 8
    # A new generation rebuilds from changed native contents/mapping in-place.
    keys.mul_(0.5)
    table[0, 0] = 2
    gens.fill_(3)
    graph.replay()
    assert a.progress.coverage.item() == 4
    torch.testing.assert_close(
        a.progress.hierarchy.sums[0].sum(0), keys[2].float().sum(0)
    )


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float8_e4m3fn,
        torch.float8_e4m3fnuz,
        torch.float8_e5m2,
        torch.float8_e5m2fnuz,
    ],
)
@pytest.mark.parametrize("per_token", [False, True])
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("unit", [2, 3])
def test_native_fp8_scaled_moments_and_live_scale_replay(
    dtype, per_token, strided, unit
):
    _require_fp8(dtype)
    torch.manual_seed(91)
    a, ref = chain(1, unit, 3), chain(1, unit, 3)
    keys = torch.randn(3, 3, 4, device="cuda").to(dtype).transpose(1, 2)
    if not strided:
        keys = keys.contiguous()
    scale = (
        torch.rand(3, 4, 1, device="cuda") + 0.2
        if per_token
        else torch.tensor(0.7, device="cuda")
    )
    table = torch.tensor([[2, 1]], device="cuda", dtype=torch.int32)
    lengths = torch.tensor([8], device="cuda", dtype=torch.int32)
    generations = torch.tensor([-1], device="cuda", dtype=torch.int64)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        a.advance_native(
            keys, table, lengths, generations, null_block_id=0, key_scale=scale
        )
    for epoch in (0, 1):
        if epoch:
            scale.mul_(1.5)  # changed interpretation requires an epoch change
        generations.fill_(epoch)
        decoded = keys.float() * scale
        # Broadcasting a scalar and [blocks,tokens,1] uses the same logical
        # scale coordinates, even when native key element strides differ.
        for _ in range(2):
            graph.replay()
            ref.advance_native(decoded, table, lengths, generations, null_block_id=0)
        for name in ("sums", "rms", "counts", "lengths", "representatives"):
            torch.testing.assert_close(
                getattr(a.progress.hierarchy, name),
                getattr(ref.progress.hierarchy, name),
                rtol=1e-4,
                atol=1e-4,
            )
        covered = (8 // (2 * unit)) * (2 * unit)
        torch.testing.assert_close(
            a.progress.unit_owners[:, : covered // unit],
            ref.progress.unit_owners[:, : covered // unit],
        )
        assert a.progress.coverage.item() == covered


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
@pytest.mark.parametrize("per_token", [False, True])
def test_native_bad_scale_fails_transaction_on_graph(bad, per_token):
    _require_fp8(torch.float8_e4m3fn)
    a = chain(1, 2, 3)
    keys = torch.ones(3, 4, 3, device="cuda").to(torch.float8_e4m3fn)
    table = torch.tensor([[1, 2]], device="cuda", dtype=torch.int32)
    lengths = torch.tensor([4], device="cuda", dtype=torch.int32)
    gen = torch.tensor([-1], device="cuda", dtype=torch.int64)
    scale = torch.ones((3, 4) if per_token else (), device="cuda")
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        a.advance_native(keys, table, lengths, gen, null_block_id=0, key_scale=scale)
    if per_token:
        scale[1, 1] = bad  # a single bad token rejects the entire interval
    else:
        scale.fill_(bad)
    gen.fill_(0)
    graph.replay()
    assert a.progress.status.item() == 1
    assert a.progress.valid.item() == 0
    assert a.progress.coverage.item() == 0
    assert (a.progress.hierarchy.counts == 0).all()
    scale.fill_(1.0)
    gen.fill_(1)
    graph.replay()
    assert a.progress.status.item() == 0
    assert a.progress.coverage.item() == 4


def test_native_fp8_requires_valid_scale_before_mutation():
    a = chain(1, 2, 3)
    _require_fp8(torch.float8_e4m3fn)
    keys = torch.ones(3, 4, 3, device="cuda").to(torch.float8_e4m3fn)
    table = torch.tensor([[1, 2]], device="cuda", dtype=torch.int32)
    lengths = torch.tensor([4], device="cuda", dtype=torch.int32)
    gen = torch.zeros(1, device="cuda", dtype=torch.int64)
    for scale in (
        None,
        torch.ones(2, device="cuda"),
        torch.ones((), device="cpu"),
        torch.ones((), device="cuda", dtype=torch.bfloat16),
    ):
        with pytest.raises(ValueError, match="scale"):
            a.advance_native(
                keys, table, lengths, gen, null_block_id=0, key_scale=scale
            )
    with pytest.raises(ValueError, match="alias"):
        a.advance_native(
            keys, table, lengths, gen, null_block_id=0, key_scale=a.rms[0, 0]
        )
    with pytest.raises(ValueError, match="contiguous"):
        a.advance_native(
            keys,
            table,
            lengths,
            gen,
            null_block_id=0,
            key_scale=torch.ones(3, 8, device="cuda")[:, ::2],
        )
    assert a.progress.wanted_generation.item() == -1
    assert a.progress.coverage.item() == 0


def test_native_short_table_rejects_huge_claim_without_scanning_unit():
    # Valid hierarchy geometry, but the parent table cannot cover this prefix.
    # An inactive/invalid unit must not execute billions of masked token loads.
    unit = 2**31 - 1
    h = LoDCentroidHierarchy(1, 1, 1, 1, torch.device("cuda"))
    p = LoDCentroidProgress(h, unit, unit, 1)
    a = LoDCentroidAdmission(p, min_centroids=1, growth_factor=1.0)
    a.advance_native(
        torch.ones(1, 1, 1, device="cuda"),
        torch.zeros(1, 1, device="cuda", dtype=torch.int32),
        torch.tensor([unit], device="cuda", dtype=torch.int64),
        torch.zeros(1, device="cuda", dtype=torch.int64),
        null_block_id=-1,
    )
    assert p.status.item() == 1
    assert p.coverage.item() == 0


def test_native_rejects_unsupported_source_without_metadata_mutation():
    a = chain(1, 2, 3)
    keys = torch.ones(2, 4, 3, device="cuda")
    table = torch.tensor([[0, 1]], device="cuda", dtype=torch.int32)
    lengths = torch.tensor([4], device="cuda", dtype=torch.int32)
    gens = torch.tensor([0], device="cuda", dtype=torch.int64)
    for bad in (keys.to(torch.int8), keys[:, :, :2], keys.cpu()):
        with pytest.raises(ValueError):
            a.advance_native(bad, table, lengths, gens, null_block_id=-1)
    with pytest.raises(ValueError):
        a.advance_native(keys, table, lengths, gens, null_block_id=2)
    assert a.progress.wanted_generation.item() == -1
    assert a.progress.coverage.item() == 0
    # Explicitly opt into a generic pool where block zero is ordinary storage.
    a.advance_native(keys, table, lengths, gens, null_block_id=-1)
    assert a.progress.coverage.item() == 4


def test_native_rejects_owned_storage_aliases():
    a = chain(1, 2, 3)
    keys = torch.ones(2, 4, 3, device="cuda")
    table = torch.zeros(1, 2, device="cuda", dtype=torch.int32)
    lengths = torch.tensor([4], device="cuda", dtype=torch.int32)
    gens = torch.zeros(1, device="cuda", dtype=torch.int64)
    cases = [
        (a.sums, table, lengths, gens),
        (keys, a.counts, lengths, gens),
        (keys, table, a.progress.available, gens),
        (keys, table, lengths, a.progress.wanted_generation),
        (a.progress.hierarchy.sums, table, lengths, gens),
    ]
    for args in cases:
        with pytest.raises(ValueError, match="must not alias"):
            a.advance_native(*args, null_block_id=-1)
    assert a.progress.wanted_generation.item() == -1
    assert a.progress.coverage.item() == 0


def test_native_missing_unit_isolated_to_its_request():
    a = chain(2, 2, 3)
    keys = torch.ones(3, 2, 3, device="cuda")
    # One valid unit followed by one missing unit in row zero; row one is valid.
    table = torch.tensor([[1, -1], [1, 2]], device="cuda", dtype=torch.int32)
    a.advance_native(
        keys,
        table,
        torch.tensor([4, 4], device="cuda", dtype=torch.int32),
        torch.zeros(2, device="cuda", dtype=torch.int64),
        null_block_id=0,
    )
    assert a.progress.status.tolist() == [1, 0]
    assert a.progress.coverage.tolist() == [0, 4]
    assert a.progress.valid.tolist() == [0, 1]
