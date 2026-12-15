# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scale-aware sparse summaries, coarse routing and exact refinement."""

import pytest
import torch

from vllm.v1.attention.lod.session import SparseAttLoDSession
from vllm.v1.attention.lod.sparse_selector import SparseAttLoDSelector

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


def _require_fp8(dtype):
    if torch.version.hip is None:
        if dtype in (torch.float8_e4m3fnuz, torch.float8_e5m2fnuz):
            pytest.skip("FNUZ FP8 requires ROCm")
        if torch.cuda.get_device_capability() < (8, 9):
            pytest.skip("native FP8 requires CUDA capability >= 8.9")


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float8_e4m3fn,
        torch.float8_e4m3fnuz,
        torch.float8_e5m2,
        torch.float8_e5m2fnuz,
    ],
)
@pytest.mark.parametrize("per_token", [False, True, "singleton"])
@pytest.mark.parametrize("weighted", [False, True])
def test_sparse_fp8_dequantized_reference(dtype, per_token, weighted):
    """Pruned routing and refined scores agree with an explicit FP32 cache."""
    _require_fp8(dtype)
    torch.manual_seed(82)
    device = torch.device("cuda")
    keys = torch.randn(4, 4, 7, device=device).to(dtype)
    scales = torch.rand((4, 4) if per_token else (), device=device) + 0.25
    dequant = keys.float() * (scales.unsqueeze(-1) if per_token else scales)
    if per_token == "singleton":
        scales = scales.unsqueeze(-1)
    q = torch.randn(2, 2, 7, device=device)
    weights = torch.randn(2, 2, device=device) if weighted else None
    table = torch.tensor([[2, 0, 3, 1]], device=device, dtype=torch.int32)
    requests = torch.zeros(2, device=device, dtype=torch.int32)
    lengths = torch.tensor([15, 7], device=device, dtype=torch.int32)
    valid = torch.full((4,), 4, device=device, dtype=torch.int32)
    valid[1] = 3  # Last physical block in the permuted request is partial.
    actual_selector = SparseAttLoDSelector(
        2, 2, 7, 16, 4, 2, 2, 4, 2, device, weighted=weighted
    )
    ref_selector = SparseAttLoDSelector(
        2, 2, 7, 16, 4, 2, 2, 4, 2, device, weighted=weighted
    )
    actual = SparseAttLoDSession(
        actual_selector, 4, summary_dtype=torch.float32, key_scale=scales
    )
    reference = SparseAttLoDSession(ref_selector, 4, summary_dtype=torch.float32)
    ids = actual.forward_decode(q, keys, table, requests, lengths, valid, weights)
    ref_ids = reference.forward_decode(
        q, dequant, table, requests, lengths, valid, weights
    )
    torch.testing.assert_close(ids, ref_ids)
    torch.testing.assert_close(actual.means, reference.means)
    torch.testing.assert_close(actual.rms, reference.rms)
    torch.testing.assert_close(
        actual_selector.coarse_scores, ref_selector.coarse_scores
    )
    torch.testing.assert_close(
        actual_selector.refiner.values, ref_selector.refiner.values
    )
    with pytest.raises(ValueError, match="explicit scale"):
        reference.forward_decode(q, keys, table, requests, lengths, valid, weights)


@pytest.mark.parametrize("scalar", [False, True])
def test_sparse_scale_graph_replay(scalar):
    """Updated per-token scales change both coarse winners and exact scores."""
    _require_fp8(torch.float8_e4m3fn)
    device = torch.device("cuda")
    selector = SparseAttLoDSelector(
        1, 1, 1, 8, 4, 2, 2, 2, 1, device, key_scaling="mean"
    )
    scales = torch.ones(() if scalar else (2, 4), device=device)
    session = SparseAttLoDSession(
        selector, 2, summary_dtype=torch.float32, key_scale=scales
    )
    keys = (
        torch.arange(1.0, 9.0, device=device).reshape(2, 4, 1).to(torch.float8_e4m3fn)
    )
    q = torch.ones(1, 1, 1, device=device)
    table = torch.tensor([[0, 1]], device=device, dtype=torch.int32)
    requests = torch.zeros(1, device=device, dtype=torch.int32)
    lengths = torch.full((1,), 8, device=device, dtype=torch.int32)
    valid = torch.full((2,), 4, device=device, dtype=torch.int32)
    args = (q, keys, table, requests, lengths, valid)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        session.forward_decode(*args)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        session.forward_decode(*args)
    graph.replay()
    assert selector.refiner.ids.item() == 3
    assert selector.refiner.values.item() == 8
    if scalar:
        scales.fill_(100)
    else:
        scales[0, :2] = 100
    graph.replay()
    assert selector.refiner.ids.item() == (3 if scalar else 0)
    assert selector.refiner.values.item() == (800 if scalar else 200)
    assert session.means[0, 0].item() == 150


@pytest.mark.parametrize("layout", ["dtype", "shape", "strided"])
def test_sparse_invalid_scale_metadata(layout):
    """Reject scale layouts before summary kernels launch."""
    _require_fp8(torch.float8_e4m3fn)
    device = torch.device("cuda")
    selector = SparseAttLoDSelector(1, 1, 1, 8, 4, 2, 2, 2, 1, device)
    scales = {
        "dtype": torch.ones((), device=device, dtype=torch.float16),
        "shape": torch.ones(3, device=device),
        "strided": torch.ones(2, 8, device=device)[:, ::2],
    }[layout]
    session = SparseAttLoDSession(selector, 2, key_scale=scales)
    with pytest.raises(ValueError, match="scale"):
        session.forward_decode(
            torch.ones(1, 1, 1, device=device),
            torch.ones(2, 4, 1, device=device).to(torch.float8_e4m3fn),
            torch.tensor([[0, 1]], device=device, dtype=torch.int32),
            torch.zeros(1, device=device, dtype=torch.int32),
            torch.ones(1, device=device, dtype=torch.int32),
            torch.ones(2, device=device, dtype=torch.int32),
        )
