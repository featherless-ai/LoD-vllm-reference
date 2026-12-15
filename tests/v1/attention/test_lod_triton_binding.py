# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise real Attention lifecycle and Triton forward without compiled KV writes."""

from types import SimpleNamespace

import pytest
import torch

from vllm.config.attention import FullAttLoDConfig
from vllm.model_executor.layers.attention.attention import Attention
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl
from vllm.v1.attention.lod.binding import FullAttLoDBinding

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


def binding(chunk_policy="rebuild", **options):
    config = FullAttLoDConfig(
        enabled=True,
        page_size=4,
        chunk_size=8,
        chunk_cache_policy=chunk_policy,
        window_chunks=4,
        top_chunks=4,
        top_pages=8,
        sink_tokens=0,
        local_tokens=0,
        min_active_tokens=0,
        **options,
    )
    return FullAttLoDBinding(
        config,
        max_tokens=32,
        max_queries=8,
        heads=4,
        kv_heads=2,
        head_dim=16,
        query_dtype=torch.float32,
        scale=0.25,
    )


@pytest.mark.parametrize("fp8", [False, True])
@pytest.mark.parametrize("layout", ["hnd", "nhd"])
@pytest.mark.parametrize("chunk_policy", ["cache", "rebuild"])
@pytest.mark.parametrize("incremental", [False, True])
def test_triton_lod_lifecycle_and_forward(
    fp8, layout, chunk_policy, incremental, monkeypatch
):
    if (
        fp8
        and torch.version.hip is None
        and torch.cuda.get_device_capability() < (8, 9)
    ):
        pytest.skip("native FP8 requires CUDA capability >= 8.9")
    device = torch.device("cuda")
    torch.manual_seed(912)
    layer = Attention.__new__(Attention)
    torch.nn.Module.__init__(layer)
    layer.full_attn_lod = binding(chunk_policy)
    layer.kv_cache_dtype = "fp8" if fp8 else "auto"
    layer.attn_type = AttentionType.DECODER
    layer.sliding_window = None
    layer.num_kv_heads, layer.head_size, layer.head_size_v = 2, 16, 16
    layer.kv_cache_torch_dtype = torch.uint8 if fp8 else torch.bfloat16
    layer._k_scale = torch.tensor(0.5, device=device)
    layer._v_scale = torch.tensor(1.25, device=device)
    impl = TritonAttentionImpl.__new__(TritonAttentionImpl)
    impl.attn_type, impl.fp8_dtype = AttentionType.DECODER, torch.float8_e4m3fn
    layer.impl = impl
    layer.is_draft_layer = False
    cfg = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=16, skip_page_size_padded=None),
        speculative_config=None,
    )
    spec = layer.get_kv_cache_config(cfg).spec
    assert spec.lod_reservation is not None
    cache = torch.randn(4, 2, 16, 32, device=device)
    if layout == "nhd":
        cache = cache.transpose(1, 2).contiguous().transpose(1, 2)
    cache = cache.to(torch.float8_e4m3fn if fp8 else torch.bfloat16)
    raw = cache.view(torch.uint8) if fp8 else cache
    layer.bind_kv_cache(raw)
    lod = layer.full_attn_lod
    state, adapter = lod.prefill.session.state, lod.prefill
    tensors = [
        state.mean_k,
        state.mean_v,
        state.rms,
        state.counts,
        state.output,
        adapter.session.selector.selected,
        adapter.queries,
        adapter.requests,
        adapter.lengths,
        adapter.valid_tokens,
    ]
    chunks = adapter.session.selector.chunk_cache
    extra_reserved = 0
    if chunks is not None:
        tensors += [chunks.means, chunks.rms, chunks.counts, chunks.owners]
        extra_reserved = 4 * (16 // 4 - chunks.slots) * (2 * (16 * 2 + 8) + 4)
    actual_bytes = sum(t.numel() * t.element_size() for t in tensors)
    budget = spec.lod_reservation
    assert (
        budget.fixed_bytes + 4 * budget.bytes_per_block - actual_bytes
        == 4 * (16 // 4 - 1) * 4 + extra_reserved
    )
    assert adapter.output is None
    assert lod.keys.untyped_storage().data_ptr() == raw.untyped_storage().data_ptr()
    q = torch.randn(8, 4, 32, device=device)[..., :16]
    output = torch.full((8, 4, 16), 17.0, device=device)
    metadata = SimpleNamespace(
        use_cascade=False,
        causal=True,
        num_actual_tokens=5,
        mm_prefix_range_tensor=None,
        block_table=torch.tensor(
            [[2, 0], [0, 3], [1, 3]], device=device, dtype=torch.int32
        ),
        query_start_loc=torch.tensor([0, 3, 3, 5], device=device, dtype=torch.int32),
        seq_lens=torch.tensor([19, 0, 21], device=device, dtype=torch.int32),
        slot_mapping=torch.tensor([0, 1, 2, 51, 52], device=device, dtype=torch.int64),
    )

    def unexpected_native(**kwargs):
        raise AssertionError("LoD must not fall through to native attention")

    monkeypatch.setattr(
        "vllm.v1.attention.backends.triton_attn.unified_attention", unexpected_native
    )

    def forward():
        return impl.forward(layer, q, None, None, raw, metadata, output)

    assert forward() is output
    # Seed the resident prefix once, then exercise slot-driven backend dispatch
    # without treating pre-existing random native pages as newly written KV.
    lod.incremental = incremental
    assert forward() is output
    keys = lod.keys.float() * (0.5 if fp8 else 1)
    values = lod.values.float() * (1.25 if fp8 else 1)
    for row, (req, length) in enumerate(zip([0, 0, 0, 2, 2], [17, 18, 19, 20, 21])):
        k = keys[metadata.block_table[req]].reshape(32, 2, 16)[:length].cpu()
        v = values[metadata.block_table[req]].reshape(32, 2, 16)[:length].cpu()
        for head in range(4):
            logits = k[:, head // 2] @ q[row, head].cpu() * 0.25
            expected = logits.softmax(0) @ v[:, head // 2]
            torch.testing.assert_close(
                output[row, head].cpu(), expected, atol=1e-6, rtol=1e-5
            )
    assert output[5:].eq(17).all().item()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        forward()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        forward()
    metadata.query_start_loc.copy_(
        torch.tensor([0, 1, 1, 3], device=device, dtype=torch.int32)
    )
    metadata.seq_lens.copy_(torch.tensor([2, 3, 7], device=device, dtype=torch.int32))
    q.neg_()
    graph.replay()
    replay = output.clone()
    assert replay[3:5].eq(0).all().item()
    assert replay[:3].abs().sum().item() > 0
    forward()
    torch.testing.assert_close(output, replay)
    with pytest.raises(NotImplementedError, match="quantized output"):
        impl.forward(
            layer, q, None, None, raw, metadata, output, output_scale=layer._k_scale
        )
    metadata.mm_prefix_range_tensor = torch.zeros(1, device=device, dtype=torch.int32)
    with pytest.raises(NotImplementedError, match="text-only"):
        forward()
    metadata.mm_prefix_range_tensor = None
    metadata.rswa_window = 16
    with pytest.raises(NotImplementedError, match="window masks"):
        forward()
    metadata.rswa_window = None
    metadata.causal = False
    with pytest.raises(NotImplementedError, match="causal"):
        forward()
    assert impl.forward(layer, q, None, None, raw, None, output).eq(0).all().item()
    from vllm.v1.worker.utils import clear_layer_kv_caches

    clear_layer_kv_caches([layer])
    assert lod.cache is lod.keys is lod.values is lod.prefill is None
    assert layer.kv_cache.numel() == 0
    with pytest.raises(ValueError, match="must be bound"):
        forward()
    layer._full_attn_lod_model_config = SimpleNamespace(max_model_len=16)
    layer.bind_kv_cache(raw)
    assert lod.prefill.session.selector.max_tokens == 16
    previous = lod.prefill
    with pytest.raises(ValueError, match="reserved capacity"):
        lod.bind(raw, max_tokens=33)
    assert lod.prefill is previous
    layer._full_attn_lod_model_config.max_model_len = 33
    with pytest.raises(ValueError, match="reserved capacity"):
        layer.bind_kv_cache(raw.clone())
    assert layer.kv_cache is raw and lod.prefill is previous
    clear_layer_kv_caches([layer])


@pytest.mark.parametrize(
    "mode",
    [
        "enabled",
        "disabled",
        "excluded",
        "sliding",
        "dcp",
        "pcp",
        "softcap",
        "alibi",
        "chunk_cache",
        "mm_text",
        "connector",
        "backend",
        "no_iap",
        "draft",
    ],
)
def test_attention_constructor_lod_guards(mode, monkeypatch):
    import vllm.model_executor.layers.attention.attention as attention_module
    import vllm.v1.attention.backends.triton_attn as triton_module

    lod = binding().config
    if mode == "disabled":
        lod.enabled = False
    if mode == "excluded":
        lod.exclude_first_k_layers = 3
    if mode == "chunk_cache":
        lod.chunk_cache_policy = "cache"
    model_cfg = SimpleNamespace(
        max_model_len=32,
        is_mm_prefix_lm=mode == "mm_text",
        hf_text_config=SimpleNamespace(num_hidden_layers=4),
    )
    config = SimpleNamespace(
        attention_config=SimpleNamespace(
            full_attn_lod=lod,
            use_non_causal=(mode == "draft"),
            batch_invariance_is_enabled=lambda: False,
        ),
        cache_config=SimpleNamespace(
            enable_independent_attention_pools=(mode != "no_iap")
        ),
        kv_transfer_config=object() if mode == "connector" else None,
        model_config=model_cfg,
        speculative_config=(
            SimpleNamespace(draft_model_config=model_cfg) if mode == "draft" else None
        ),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=2 if mode == "dcp" else 1,
            prefill_context_parallel_size=2 if mode == "pcp" else 1,
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    platform = SimpleNamespace(
        is_cuda=lambda: True,
        is_rocm=lambda: False,
        is_xpu=lambda: False,
        get_device_capability=lambda: None,
        get_device_name=lambda: "fixture",
        has_device_capability=lambda cap: True,
        fp8_dtype=lambda: torch.float8_e4m3fn,
        opaque_attention_op=lambda: False,
    )
    monkeypatch.setattr(attention_module, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(attention_module, "current_platform", platform)
    monkeypatch.setattr(triton_module, "current_platform", platform)
    monkeypatch.setattr(attention_module, "_init_kv_cache_quant", lambda *args: None)
    monkeypatch.setattr(
        attention_module, "kv_cache_dtype_str_to_dtype", lambda *args: torch.uint8
    )
    monkeypatch.setattr(attention_module, "QuantFP8", lambda **kwargs: object())
    backend = triton_module.TritonAttentionBackend
    if mode == "backend":

        class LoDTestBackend(backend):
            @classmethod
            def get_name(cls):
                return "FLASH_ATTN"

        backend = LoDTestBackend

    def construct():
        return Attention(
            4,
            32,
            0.25,
            2,
            prefix="model.layers.2.self_attn.attn",
            attn_backend=backend,
            cache_config=SimpleNamespace(
                cache_dtype="fp8",
                sliding_window=None,
                kv_cache_dtype_skip_layers=None,
                enable_prefix_caching=False,
            ),
            per_layer_sliding_window=16 if mode == "sliding" else None,
            alibi_slopes=[1.0] * 4 if mode == "alibi" else None,
            logits_soft_cap=1.0 if mode == "softcap" else None,
        )

    if mode == "no_iap":
        with pytest.raises(
            ValueError, match="requires --enable-independent-attention-pools"
        ):
            construct()
    elif mode in ("dcp", "pcp", "softcap", "alibi", "backend", "mm_text"):
        with pytest.raises(NotImplementedError):
            construct()
    else:
        layer = construct()
        enabled = mode in ("enabled", "chunk_cache", "connector")
        assert (layer.full_attn_lod is not None) == enabled
        if enabled:
            assert layer.full_attn_lod.incremental == (mode != "connector")
        assert layer.impl.supports_quant_query_input == (not enabled)
        assert (layer.query_quant is None) == enabled
        assert layer.impl.fused_output_quant_supported(
            triton_module.kFp8StaticTensorSym
        ) == (not enabled)


def test_full_binding_rejects_unsupported_policies():
    with pytest.raises(NotImplementedError, match="cached pages"):
        binding(page_cache_policy="rebuild")
    assert binding(reserve_kv_memory=False).reservation(16) is None
    with pytest.raises(ValueError, match="align"):
        binding("cache").reservation(12)
    for invalid in (0, -4, True):
        with pytest.raises(ValueError, match="positive"):
            binding().reservation(invalid)
    with pytest.raises(ValueError, match="divide"):
        binding().reservation(3)
