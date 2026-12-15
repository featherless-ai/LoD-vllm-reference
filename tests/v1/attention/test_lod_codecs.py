# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Storage-layout fixtures for packed index-cache decoding.

The 132-byte fixture follows csrc/libtorch_stable/cache_kernels.cu's
indexer_k_quant_and_cache_kernel: all key payloads, then FP32 token scales.
The 68-byte fixture is token-interleaved MXFP4 payload plus four UE8M0 bytes.
"""

import pytest
import torch

from vllm.v1.attention.lod.codecs import LoDKVCodecRegistry
from vllm.v1.attention.lod.decode import LoDKVDecodeWorkspace
from vllm.v1.attention.lod.session import SparseAttLoDSession
from vllm.v1.attention.lod.sparse_selector import SparseAttLoDSelector


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize("block", [7, 64])
@pytest.mark.parametrize("fnuz", [False, True])
def test_block_planar_fp8(block, fnuz):
    if torch.version.hip is None and (
        fnuz or torch.cuda.get_device_capability() < (8, 9)
    ):
        pytest.skip("requested native FP8 encoding unavailable")
    torch.manual_seed(41)
    device = torch.device("cuda")
    dtype = torch.float8_e4m3fnuz if fnuz else torch.float8_e4m3fn
    payload = torch.randn(2, block, 128, device=device).to(dtype)
    scale = torch.exp2(
        torch.arange(2 * block, device=device).float().reshape(2, block) % 5 - 2
    )
    packed = torch.cat(
        (
            payload.view(torch.uint8).reshape(2, -1),
            scale.view(torch.uint8).reshape(2, -1),
        ),
        1,
    ).reshape(2, block, 132)
    name = "dsa_fp8_132b_e4m3fnuz" if fnuz else "dsa_fp8_132b_e4m3fn"
    workspace = LoDKVDecodeWorkspace(2, block, 128, device, codec_name=name)
    valid = torch.tensor([block, block - 2], device=device, dtype=torch.int32)
    output = workspace.decode(packed, valid)
    expected = payload.float() * scale[:, :, None]
    expected[1, block - 2 :] = 0
    torch.testing.assert_close(output, expected)
    with pytest.raises(ValueError, match="explicit codec"):
        LoDKVCodecRegistry.resolve(packed, 128)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_mxfp4_fixture_and_graph():
    device = torch.device("cuda")
    nibbles = (torch.arange(2 * 7 * 128, device=device).reshape(2, 7, 128) % 16).byte()
    packed = nibbles[:, :, ::2] | (nibbles[:, :, 1::2] << 4)
    scales = (torch.arange(2 * 7 * 4, device=device).reshape(2, 7, 4) % 5 + 125).byte()
    cache = torch.cat((packed, scales), -1).contiguous()
    magnitudes = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=device)
    expected = magnitudes[(nibbles & 7).long()] * torch.where(
        (nibbles & 8) != 0, -1.0, 1.0
    )
    expected *= torch.exp2(scales.float() - 127).repeat_interleave(32, -1)
    valid = torch.full((2,), 7, device=device, dtype=torch.int32)
    workspace = LoDKVDecodeWorkspace(2, 7, 128, device, codec_name="dsa_mxfp4_68b")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        workspace.decode(cache, valid)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        workspace.decode(cache, valid)
    graph.replay()
    torch.testing.assert_close(workspace.output, expected)
    valid.zero_()
    graph.replay()
    torch.testing.assert_close(workspace.output, torch.zeros_like(expected))
    valid.fill_(7)
    cache[:, :, 64] = 255
    graph.replay()
    assert torch.isnan(workspace.output[:, :, :32]).all()
    torch.testing.assert_close(workspace.output[:, :, 32:], expected[:, :, 32:])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_codec_resolved_logical_geometry(monkeypatch):
    """An external codec may expose a non-token-major allocation view."""
    from vllm.v1.attention.lod.codecs import LoDKVCodec, _lod_default_load_k_tile

    monkeypatch.setattr(LoDKVCodecRegistry, "_codecs", list(LoDKVCodecRegistry._codecs))
    LoDKVCodecRegistry.register(
        LoDKVCodec(
            name="test_transposed",
            triton_load_k_tile=_lod_default_load_k_tile,
            matches=lambda k, d: k.ndim == 3 and k.shape[1] == d,
            resolve_geometry=lambda k, d, b: (
                k.stride(0),
                k.stride(2),
                k.stride(1),
                k.shape[2],
            ),
        )
    )
    keys = torch.randn(2, 128, 7, device="cuda")
    valid = torch.tensor([7, 3], device="cuda", dtype=torch.int32)
    ws = LoDKVDecodeWorkspace(
        2, 7, 128, torch.device("cuda"), codec_name="test_transposed"
    )
    expected = keys.transpose(1, 2).contiguous()
    expected[1, 3:] = 0
    torch.testing.assert_close(ws.decode(keys, valid), expected)
    wrong = LoDKVDecodeWorkspace(
        2, 6, 128, torch.device("cuda"), codec_name="test_transposed"
    )
    with pytest.raises(ValueError, match="block size differs"):
        wrong.decode(keys, valid)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize("weighted", [False, True])
def test_direct_packed_refinement(weighted):
    """Named bytes must score like decoded keys, without a decoded workspace."""
    from vllm.v1.attention.lod.refine import SparseAttLoDRefiner

    device = torch.device("cuda")
    torch.manual_seed(137)
    payload = torch.randn(3, 128, 128, device=device).to(torch.float8_e4m3fnuz)
    scale = torch.exp2(torch.arange(384, device=device).reshape(3, 128).float() % 5 - 2)
    keys = torch.cat(
        (
            payload.view(torch.uint8).reshape(3, -1),
            scale.view(torch.uint8).reshape(3, -1),
        ),
        1,
    ).reshape(3, 128, 132)
    dense = payload.float() * scale[..., None]
    q = torch.randn(2, 2, 128, device=device, dtype=torch.bfloat16)
    table = torch.tensor([[2, 1], [1, 2]], device=device, dtype=torch.int32)
    requests = torch.tensor([0, 1], device=device, dtype=torch.int32)
    lengths = torch.tensor([129, 193], device=device, dtype=torch.int32)
    candidates = torch.tensor([0, 1, 2, -1], device=device, dtype=torch.int32).repeat(
        2, 1 if weighted else 2, 1
    )
    weights = (
        torch.tensor([[0.2, 0.8], [0.5, 1.0]], device=device) if weighted else None
    )
    packed = SparseAttLoDRefiner(2, 2, 4, 2, 128, device, weighted=weighted)
    native = SparseAttLoDRefiner(2, 2, 4, 2, 128, device, weighted=weighted)
    args = (table, requests, lengths, candidates, weights)
    name = "dsa_fp8_132b_e4m3fnuz"
    packed.refine(q, keys, *args, codec_name=name)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        packed.refine(q, keys, *args, codec_name=name)
    for count in (193, 1):
        lengths[1] = count
        q.neg_()
        graph.replay()
        ids, values = native.refine(q, dense, *args)
        torch.testing.assert_close(packed.ids, ids)
        # Direct loads can induce a different FP32 reduction layout (observed
        # difference: one ULP). IDs must match; scores allow rounding error.
        torch.testing.assert_close(packed.values, values, rtol=1e-6, atol=1e-6)
        # Independent high-precision causal oracle, not just path-to-path parity.
        oracle_ids = torch.full_like(ids.cpu(), -1)
        oracle_values = torch.full(values.shape, -float("inf"), dtype=torch.float64)
        for qi, length in enumerate(lengths.tolist()):
            visible = dense[table[qi].long()].reshape(-1, 128)[:length].cpu().double()
            token_scores = q[qi].cpu().double() @ visible.T
            if weighted:
                token_scores = (
                    token_scores.relu() * weights[qi].cpu().double()[:, None]
                ).sum(0, keepdim=True)
            for head in range(token_scores.shape[0]):
                ranked = [
                    (token_scores[head, begin : begin + 128].max().item(), begin // 128)
                    for begin in range(0, length, 128)
                ]
                ranked.sort(key=lambda pair: (-pair[0], pair[1]))
                for rank, (value, block_id) in enumerate(ranked[:2]):
                    oracle_ids[qi, head, rank] = block_id
                    oracle_values[qi, head, rank] = value
        torch.testing.assert_close(packed.ids.cpu(), oracle_ids)
        torch.testing.assert_close(
            packed.values.cpu().double(), oracle_values, rtol=1e-6, atol=1e-6
        )
    packed.scores.fill_(123)
    with pytest.raises(ValueError, match="explicit codec"):
        packed.score(q, keys, *args)
    with pytest.raises(ValueError, match="own scales"):
        packed.score(q, keys, *args, codec_name=name, key_scale=scale)
    assert (packed.scores == 123).all()
    crossing = SparseAttLoDRefiner(2, 2, 4, 2, 256, device, weighted=weighted)
    with pytest.raises(ValueError, match="within codec blocks"):
        crossing.score(q, keys, *args, codec_name=name)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_direct_packed_admission_graph():
    """Packed admission borrows native tables and preserves epoch transactions."""
    from vllm.v1.attention.lod.admission import LoDCentroidAdmission
    from vllm.v1.attention.lod.centroids import LoDCentroidHierarchy
    from vllm.v1.attention.lod.progress import LoDCentroidProgress

    device = torch.device("cuda")
    torch.manual_seed(138)
    payload = torch.randn(3, 128, 128, device=device).to(torch.float8_e4m3fn)
    scale = torch.exp2(torch.arange(384, device=device).reshape(3, 128).float() % 5 - 2)
    keys = torch.cat(
        (
            payload.view(torch.uint8).reshape(3, -1),
            scale.view(torch.uint8).reshape(3, -1),
        ),
        1,
    ).reshape(3, 128, 132)
    dense = payload.float() * scale[..., None]

    def admission():
        hierarchy = LoDCentroidHierarchy(1, 2, 4, 128, device)
        progress = LoDCentroidProgress(hierarchy, 64, 256, 4)
        return LoDCentroidAdmission(progress, min_centroids=2, growth_factor=1.0)

    packed, reference = admission(), admission()
    table = torch.tensor([[2, 1]], device=device, dtype=torch.int32)
    lengths = torch.tensor([256], device=device, dtype=torch.int32)
    epochs = torch.tensor([-1], device=device, dtype=torch.int64)
    args = (table, lengths, epochs)
    name = "dsa_fp8_132b_e4m3fn"
    packed.advance_native(keys, *args, null_block_id=0, codec_name=name)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(2):
            packed.advance_native(keys, *args, null_block_id=0, codec_name=name)
    for epoch, length in [(11, 256), (11, 256), (12, 128)]:
        epochs.fill_(epoch)
        lengths.fill_(length)
        graph.replay()
        for _ in range(2):
            reference.advance_native(dense, *args, null_block_id=0)
        a, b = packed.progress, reference.progress
        for attr in ("coverage", "generation", "valid", "status", "unit_owners"):
            torch.testing.assert_close(getattr(a, attr), getattr(b, attr))
        for attr in ("sums", "rms", "counts"):
            torch.testing.assert_close(
                getattr(a.hierarchy, attr),
                getattr(b.hierarchy, attr),
                rtol=1e-5,
                atol=1e-5,
            )
    epochs.fill_(13)
    table[0, 0] = 0  # a claimed committed interval mapped to the reserved block
    graph.replay()
    assert packed.progress.status.item() != 0
    assert packed.progress.coverage.item() == 0
    assert packed.progress.valid.item() == 0
    # A malformed restored coverage must not make one unit span two packets
    # while the direct loader is using its first physical block as a scalar.
    table[0, 0] = 2
    epochs.fill_(14)
    lengths.fill_(256)
    packed.progress.generation.fill_(14)
    packed.progress.coverage.fill_(1)
    packed.progress.status.zero_()
    graph.replay()
    assert packed.progress.status.item() != 0
    assert packed.progress.coverage.item() == 1
    with pytest.raises(ValueError, match="own scales"):
        packed.advance_native(
            keys, *args, null_block_id=0, codec_name=name, key_scale=scale
        )
    with pytest.raises(ValueError, match="explicit codec"):
        packed.advance_native(keys, *args, null_block_id=0)

    from vllm.v1.attention.lod.sparse_centroids import SparseAttLoDCentroidRouter

    def session(codec):
        a = admission()
        gate = SparseAttLoDCentroidRouter(a.progress, 2, 1, 256, 128, 1)
        selector = SparseAttLoDSelector(
            2,
            1,
            128,
            256,
            128,
            64,
            128,
            2,
            1,
            device,
            summary_policy="rebuild",
            centroid_router=gate,
            codec_name=codec,
        )
        return SparseAttLoDSession(
            selector,
            3,
            request_capacity=1,
            centroid_admission=a,
            centroid_null_block_id=0,
        )

    direct_session, dense_session = session(name), session(None)
    q = torch.randn(2, 1, 128, device=device)
    requests = torch.zeros(2, device=device, dtype=torch.int32)
    visible = torch.full((2,), 256, device=device, dtype=torch.int32)
    options = dict(
        request_seq_lens=lengths,
        committed_lengths=lengths,
        generations=epochs,
        admission_steps=2,
    )
    actual = direct_session.forward_decode(
        q, keys, table, requests, visible, None, **options
    )
    expected = dense_session.forward_decode(
        q, dense, table, requests, visible, None, **options
    )
    torch.testing.assert_close(actual, expected)
    assert direct_session.decoder is None
    # Fully covered input must actually prune, not merely pass through a
    # fallback that would conceal a broken codec/admission connection.
    assert (direct_session.selector.centroid_router.allowed.sum(-1) == 1).all()


def test_direct_codec_scope_guards():
    """Unsupported modes fail before any workspace allocation."""
    args = (1, 1, 128, 256, 128, 64, 128, 2, 1, torch.device("cpu"))
    with pytest.raises(NotImplementedError, match="request-local pages"):
        SparseAttLoDSelector(*args, codec_name="example")
    with pytest.raises(NotImplementedError, match="without chunks"):
        SparseAttLoDSelector(
            *args, summary_policy="rebuild", chunk_size=128, codec_name="example"
        )
    with pytest.raises(ValueError, match="nonempty"):
        SparseAttLoDSelector(*args, summary_policy="rebuild", codec_name="")


def test_packed_codec_resolution_checks():
    """Packed layout selection must reject ambiguous encodings and odd strides."""
    raw = torch.empty((1, 7, 132), dtype=torch.uint8)
    with pytest.raises(ValueError, match="Unknown LoD codec"):
        LoDKVCodecRegistry.resolve(raw, 128, codec_name="misspelled")
    # Singleton dimensions are ignored by torch's contiguity predicate.
    odd = raw.as_strided(raw.shape, (1, 132, 1))
    assert odd.is_contiguous()
    with pytest.raises(ValueError, match="canonical block stride"):
        LoDKVCodecRegistry.resolve(odd, 128, codec_name="dsa_fp8_132b_e4m3fn")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize("direct", [False, True])
def test_packed_sparse_session_reference(direct):
    """Block-planar packed input composes with summary routing and refinement."""
    if torch.version.hip is None and torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("native FP8 requires CUDA capability >= 8.9")
    torch.manual_seed(19)
    device = torch.device("cuda")
    payload = torch.randn(2, 4, 128, device=device).to(torch.float8_e4m3fn)
    scales = torch.rand(2, 4, device=device) + 0.5
    packed = torch.cat(
        (
            payload.view(torch.uint8).reshape(2, -1),
            scales.view(torch.uint8).reshape(2, -1),
        ),
        1,
    ).reshape(2, 4, 132)
    dequantized = payload.float() * scales[:, :, None]
    name = "dsa_fp8_132b_e4m3fn"
    policy = "rebuild" if direct else "cache"
    selector = SparseAttLoDSelector(
        1,
        1,
        128,
        8,
        4,
        2,
        2,
        2,
        1,
        device,
        summary_policy=policy,
        codec_name=name if direct else None,
    )
    reference_selector = SparseAttLoDSelector(
        1, 1, 128, 8, 4, 2, 2, 2, 1, device, summary_policy=policy
    )
    session = SparseAttLoDSession(
        selector,
        2,
        summary_dtype=torch.float32,
        codec_name=None if direct else name,
        request_capacity=1,
    )
    reference = SparseAttLoDSession(
        reference_selector, 2, summary_dtype=torch.float32, request_capacity=1
    )
    assert (session.decoder is None) == direct
    q = torch.randn(1, 1, 128, device=device)
    table = torch.tensor([[1, 0]], device=device, dtype=torch.int32)
    requests = torch.zeros(1, device=device, dtype=torch.int32)
    lengths = torch.tensor([7], device=device, dtype=torch.int32)
    valid = torch.tensor([3, 4], device=device, dtype=torch.int32)
    kwargs = dict(request_seq_lens=lengths) if direct else {}
    actual = session.forward_decode(
        q, packed, table, requests, lengths, valid, **kwargs
    )
    expected = reference.forward_decode(
        q, dequantized, table, requests, lengths, valid, **kwargs
    )
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(session.means, reference.means)
    torch.testing.assert_close(
        selector.refiner.values, reference_selector.refiner.values
    )
