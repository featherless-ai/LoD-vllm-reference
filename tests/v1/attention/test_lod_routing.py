# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routing oracle and graph-replay tests; run on CUDA or ROCm."""

import pytest
import torch

from vllm.v1.attention.lod.routing import LoDRoutingWorkspace


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_routing_matches_oracle(dtype):
    """Exercise non-power-of-two dimensions, padding, empty rows, and ties."""
    device = torch.device("cuda")
    torch.manual_seed(7)
    queries = torch.randn(3, 19, device=device, dtype=dtype)
    keys = torch.randn(3, 13, 19, device=device, dtype=dtype)
    keys[0, 1] = keys[0, 0]
    counts = torch.ones(3, 13, device=device, dtype=torch.int32)
    counts[1, 2] = 0
    lengths = torch.tensor([13, 7, 0], device=device, dtype=torch.int32)
    workspace = LoDRoutingWorkspace(3, 13, 9, device)
    ids, values = workspace.route(queries, keys, counts, lengths)
    scores = (queries.float()[:, None, :] * keys.float()).sum(-1)
    valid = (torch.arange(13, device=device)[None, :] < lengths[:, None]) & (counts > 0)
    scores.masked_fill_(~valid, float("-inf"))
    expected_ids = torch.argsort(scores, descending=True, stable=True)[:, :9]
    expected_values = scores.gather(1, expected_ids)
    expected_ids.masked_fill_(expected_values == float("-inf"), -1)
    torch.testing.assert_close(ids.long(), expected_ids)
    torch.testing.assert_close(values, expected_values, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_routing_graph_replay():
    """Capture empty rows, then replay long lengths without changing addresses."""
    device = torch.device("cuda")
    workspace = LoDRoutingWorkspace(1, 8, 3, device)
    queries = torch.ones(1, 4, device=device)
    keys = torch.ones(1, 8, 4, device=device)
    counts = torch.ones(1, 8, device=device, dtype=torch.int32)
    lengths = torch.zeros(1, device=device, dtype=torch.int32)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        workspace.route(queries, keys, counts, lengths)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        workspace.route(queries, keys, counts, lengths)
    lengths.fill_(8)
    graph.replay()
    torch.testing.assert_close(
        workspace.ids, torch.tensor([[0, 1, 2]], device=device, dtype=torch.int32)
    )
    lengths.zero_()
    graph.replay()
    assert (workspace.ids == -1).all()


@pytest.mark.parametrize("shape", [(0, 8, 2), (1, 0, 2), (1, 8, 0), (1, 2, 3)])
def test_invalid_capacity(shape):
    """Reject invalid capacities before any workspace allocation."""
    with pytest.raises(ValueError):
        LoDRoutingWorkspace(*shape, device=torch.device("cpu"))


@pytest.mark.parametrize("rule", ["region", "entry"])
@pytest.mark.parametrize("normalize_q", [False, True])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_routing_threshold_and_cap_matches_oracle(rule, normalize_q):
    """Verify Appendix A.6 region/entry threshold, query norm, +log(n), and cap."""
    device = torch.device("cuda")
    torch.manual_seed(42)
    rows, cap, dim, top_k = 3, 40, 16, 16
    scale = 1.0 / (dim**0.5)
    threshold = 2.0 if rule == "region" else 4.0
    refine_cap = 1024

    queries = (
        torch.randn(rows, dim, device=device)
        * torch.tensor([1.0, 5.0, 0.2], device=device)[:, None]
    )
    keys = torch.randn(rows, cap, dim, device=device)
    counts = torch.randint(1, 64, (rows, cap), device=device, dtype=torch.int32)
    # Mark one high-scoring region above refinement_cap to verify it stays in
    # the softmax denominator while being excluded from opening.
    counts[0, 3] = 2048
    keys[0, 3] = queries[0] * 3.0
    counts[1, 5] = 0
    lengths = torch.tensor([40, 25, 0], device=device, dtype=torch.int32)

    ws = LoDRoutingWorkspace(
        rows,
        cap,
        top_k,
        device,
        scale=scale,
        population_weight=True,
        normalize_routing_query=normalize_q,
        refinement_cap=refine_cap,
        routing_mode="threshold",
        threshold_rule=rule,
        region_threshold=threshold,
    )
    ids, _ = ws.route(queries, keys, counts, lengths)

    # Exact float64 oracle
    q64 = queries.double()
    if normalize_q:
        q64 = q64 / q64.square().mean(-1, keepdim=True).clamp(min=1e-12).sqrt()
    k64 = keys.double()
    c64 = counts.double()
    valid = (torch.arange(cap, device=device)[None, :] < lengths[:, None]) & (
        counts > 0
    )
    scores = (q64[:, None, :] * k64).sum(-1) * scale + c64.clamp(min=1.0).log()
    scores = scores.masked_fill(~valid, float("-inf"))
    row_max = scores.max(dim=-1, keepdim=True).values
    safe_max = torch.where(torch.isfinite(row_max), row_max, torch.zeros_like(row_max))
    proxy = torch.where(valid, (scores - safe_max).exp(), torch.zeros_like(scores))
    proxy_sum = proxy.sum(dim=-1, keepdim=True)
    eligible = valid & (counts <= refine_cap)
    if rule == "region":
        live = valid.sum(dim=-1, keepdim=True).clamp(min=1).double()
        expected_open = eligible & (proxy > threshold * proxy_sum / live)
    else:
        total_entries = torch.where(valid, c64, torch.zeros_like(c64)).sum(
            dim=-1, keepdim=True
        )
        expected_open = eligible & (
            proxy * (threshold * total_entries.clamp(min=1.0).sqrt()) > c64 * proxy_sum
        )

    # Verify bitmask exact match (and region 3 on row 0 is NOT opened)
    assert not expected_open[0, 3].item()
    bits = ws.open_bits.cpu().numpy()
    for r in range(rows):
        for c_idx in range(cap):
            got = bool((int(bits[r, c_idx // 32]) >> (c_idx % 32)) & 1)
            assert got == bool(expected_open[r, c_idx].item()), (
                f"Mismatch at row={r}, idx={c_idx}: got={got}"
            )
        exp_ids = torch.nonzero(expected_open[r], as_tuple=False).flatten()[:top_k]
        got_ids = ids[r][ids[r] >= 0]
        torch.testing.assert_close(got_ids.long(), exp_ids.long())
