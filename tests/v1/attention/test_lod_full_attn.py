# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dense GQA exact/coarse softmax oracle and graph replay tests."""

import pytest
import torch

from vllm.v1.attention.lod.full_attn import FullAttLoDReservation, FullAttLoDState


def test_reservation():
    """Storage accounting includes both summaries and scalar metadata."""
    reservation = FullAttLoDReservation(16, 4, 2, 7, 5)
    assert reservation.bytes_per_block == 4 * 2 * ((7 + 5) * 2 + 8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize("residual", ["mean", "rms", "none"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("native_dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_full_attn_oracle(residual, dtype, native_dtype):
    """Compare exact leaves and log-cardinality residuals against a CPU oracle."""
    torch.manual_seed(23)
    device = torch.device("cuda")
    state = FullAttLoDState(4, 4, 2, 2, 7, 5, 2, 4, 2, device, summary_dtype=dtype)
    keys = torch.randn(4, 4, 2, 7, device=device, dtype=native_dtype)
    values = torch.randn(4, 4, 2, 5, device=device, dtype=native_dtype)
    queries = torch.randn(2, 4, 7, device=device, dtype=native_dtype)
    valid = torch.full((4,), 4, device=device, dtype=torch.int32)
    table = torch.tensor([[3, 1, 0], [2, 0, 1]], device=device, dtype=torch.int32)
    requests = torch.tensor([0, 1], device=device, dtype=torch.int32)
    lengths = torch.tensor([11, 7], device=device, dtype=torch.int32)
    selected = torch.tensor(
        [[0, -1], [1, 1], [2, -1], [3, 2]], device=device, dtype=torch.int32
    ).repeat(2, 1, 1)
    state.rebuild(keys, values, valid)
    output = state.attend(
        queries,
        keys,
        values,
        table,
        requests,
        lengths,
        selected,
        scale=0.3,
        residual=residual,
        sink_tokens=1,
        rms_scale_max=2.5,
    )
    q, k, v, bt = (
        queries.float().cpu(),
        keys.float().cpu(),
        values.float().cpu(),
        table.cpu(),
    )
    selected_cpu = selected.cpu()
    expected = torch.empty_like(output, device="cpu")
    for row, length in enumerate(lengths.tolist()):
        for head in range(4):
            logits, vectors = [], []
            for start in range(0, length, 2):
                physical = bt[row, start // 4]
                kk = k[
                    physical, start % 4 : start % 4 + min(2, length - start), head // 2
                ]
                vv = v[
                    physical, start % 4 : start % 4 + min(2, length - start), head // 2
                ]
                if (
                    start // 2 in selected_cpu[row, head].tolist()
                    or start == 0
                    or start + 2 > length
                ):
                    logits.extend((kk @ q[row, head] * 0.3).unbind())
                    vectors.extend(vv.unbind())
                elif residual != "none":
                    km = kk.mean(0).to(dtype).float()
                    vm = vv.mean(0).to(dtype).float()
                    if residual == "rms":
                        ratio = kk.square().mean(
                            -1
                        ).sqrt().mean() / km.square().mean().sqrt().clamp_min(1e-30)
                        km *= ratio.clamp(1, 2.5)
                    logits.append(km @ q[row, head] * 0.3 + torch.tensor(2.0).log())
                    vectors.append(vm)
            expected[row, head] = (
                torch.stack(logits).softmax(0)[:, None] * torch.stack(vectors)
            ).sum(0)
    torch.testing.assert_close(output.cpu(), expected, atol=2e-5, rtol=2e-5)
    allocated = sum(
        t.numel() * t.element_size()
        for t in (state.mean_k, state.mean_v, state.rms, state.counts)
    )
    assert allocated == state.num_blocks * state.reservation.bytes_per_block


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_full_attn_graph_and_exact_fallback():
    """Capture empty context then replay full context with exact all-page selection."""
    device = torch.device("cuda")
    state = FullAttLoDState(2, 4, 2, 1, 3, 5, 1, 2, 4, device)
    keys = torch.randn(2, 4, 1, 3, device=device)
    values = torch.randn(2, 4, 1, 5, device=device)
    q = torch.randn(1, 2, 3, device=device)
    table = torch.tensor([[1, 0]], device=device, dtype=torch.int32)
    requests = torch.zeros(1, device=device, dtype=torch.int32)
    lengths = torch.zeros_like(requests)
    selected = torch.arange(4, device=device, dtype=torch.int32).repeat(1, 2, 1)
    # Deliberately leave summaries unbuilt: counts=0 guarantees exact fallback.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        state.attend(q, keys, values, table, requests, lengths, selected, scale=0.5)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        state.attend(q, keys, values, table, requests, lengths, selected, scale=0.5)
    lengths.fill_(8)
    graph.replay()
    k = keys[table[0]].reshape(8, 3)
    v = values[table[0]].reshape(8, 5)
    expected = (q[0] @ k.T * 0.5).softmax(-1) @ v
    torch.testing.assert_close(state.output[0], expected, atol=1e-5, rtol=1e-5)
    lengths.zero_()
    graph.replay()
    torch.testing.assert_close(state.output, torch.zeros_like(state.output))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_coarse_rebuild_replay_and_policy_boundaries():
    """Replay rebuild and coarse mass; hard-drop does not depend on summaries."""
    device = torch.device("cuda")
    state = FullAttLoDState(
        2, 4, 2, 1, 3, 1, 1, 1, 1, device, summary_dtype=torch.float32
    )
    k = torch.zeros(2, 4, 1, 3, device=device)
    v = torch.arange(8.0, device=device).reshape(2, 4, 1, 1)
    q = torch.zeros(1, 1, 3, device=device)
    table = torch.tensor([[0, 1]], device=device, dtype=torch.int32)
    requests = torch.zeros(1, device=device, dtype=torch.int32)
    lengths = torch.full((1,), 8, device=device, dtype=torch.int32)
    valid = torch.full((2,), 4, device=device, dtype=torch.int32)
    selected = torch.full((1, 1, 1), -1, device=device, dtype=torch.int32)
    # Hard-drop must be independent of whether summary maintenance has run.
    out = state.attend(
        q, k, v, table, requests, lengths, selected, scale=1.0, residual="none"
    )
    assert out.item() == 0
    out = state.attend(
        q,
        k,
        v,
        table,
        requests,
        lengths,
        selected,
        scale=1.0,
        residual="none",
        local_tokens=1,
    )
    assert out.item() == 6.5  # Conservatively exact whole trailing page.
    out = state.attend(
        q,
        k,
        v,
        table,
        requests,
        lengths,
        selected,
        scale=1.0,
        residual="none",
        min_active_tokens=9,
    )
    assert out.item() == 3.5
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        state.rebuild(k, v, valid)
        state.attend(q, k, v, table, requests, lengths, selected, scale=1.0)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        state.rebuild(k, v, valid)
        state.attend(q, k, v, table, requests, lengths, selected, scale=1.0)
    v.add_(10)
    graph.replay()
    assert state.output.item() == 13.5
    state.invalidate()
    assert state.counts.sum().item() == 0
    state.attend(q, k, v, table, requests, lengths, selected, scale=1.0)
    assert state.output.item() == 13.5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize(
    "dtype",
    [
        torch.float8_e4m3fn,
        torch.float8_e4m3fnuz,
        torch.float8_e5m2,
        torch.float8_e5m2fnuz,
    ],
)
@pytest.mark.parametrize("layout", ["scalar", "head", "token_head"])
def test_full_attn_fp8_scales(dtype, layout):
    """Native FP8 paths equal explicit dequantization for summaries and leaves."""
    if torch.version.hip is None:
        if dtype in (torch.float8_e4m3fnuz, torch.float8_e5m2fnuz):
            pytest.skip("FNUZ FP8 requires ROCm")
        if torch.cuda.get_device_capability() < (8, 9):
            pytest.skip("native FP8 requires CUDA capability >= 8.9")
    torch.manual_seed(62)
    device = torch.device("cuda")
    shapes = {"scalar": (), "head": (2,), "token_head": (3, 4, 2)}
    ks = torch.rand(shapes[layout], device=device) + 0.5
    vs = torch.rand(shapes[layout], device=device) + 0.5
    k = torch.randn(3, 4, 2, 7, device=device).to(dtype)
    v = torch.randn(3, 4, 2, 5, device=device).to(dtype)
    q = torch.randn(2, 4, 7, device=device)
    k_dequant = k.float() * (ks if ks.ndim == 0 else ks.unsqueeze(-1))
    v_dequant = v.float() * (vs if vs.ndim == 0 else vs.unsqueeze(-1))
    state = FullAttLoDState(
        3, 4, 2, 2, 7, 5, 2, 4, 1, device, summary_dtype=torch.float32
    )
    reference = FullAttLoDState(
        3, 4, 2, 2, 7, 5, 2, 4, 1, device, summary_dtype=torch.float32
    )
    valid = torch.full((3,), 4, device=device, dtype=torch.int32)
    state.rebuild(k, v, valid, key_scale=ks, value_scale=vs)
    reference.rebuild(k_dequant, v_dequant, valid)
    torch.testing.assert_close(state.mean_k, reference.mean_k)
    torch.testing.assert_close(state.mean_v, reference.mean_v)
    torch.testing.assert_close(state.rms, reference.rms)
    table = torch.tensor([[2, 0, 1]], device=device, dtype=torch.int32)
    requests = torch.zeros(2, device=device, dtype=torch.int32)
    lengths = torch.tensor([11, 7], device=device, dtype=torch.int32)
    selected = torch.ones(2, 4, 1, device=device, dtype=torch.int32)
    actual = state.attend(
        q,
        k,
        v,
        table,
        requests,
        lengths,
        selected,
        scale=0.3,
        residual="rms",
        key_scale=ks,
        value_scale=vs,
    )
    expected = reference.attend(
        q,
        k_dequant,
        v_dequant,
        table,
        requests,
        lengths,
        selected,
        scale=0.3,
        residual="rms",
    )
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    with pytest.raises(ValueError, match="explicit scale"):
        state.rebuild(k, v, valid)
