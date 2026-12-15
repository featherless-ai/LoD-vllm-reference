# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pool teardown must not retain separately reserved sparse LoD allocations."""

import weakref
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")


@pytest.mark.parametrize("pages", ["cache", "rebuild"])
@pytest.mark.parametrize("chunks", ["cache", "rebuild"])
@pytest.mark.parametrize("profiling", [False, True])
def test_sparse_pool_release_and_rebind(monkeypatch, pages, chunks, profiling):
    from vllm.models.minimax_m3.common import indexer
    from vllm.v1.worker.gpu.cudagraph_utils import _teardown_profiling_state
    from vllm.v1.worker.utils import clear_layer_kv_caches

    context = {}
    compilation = SimpleNamespace(static_forward_context=context)
    monkeypatch.setattr(
        indexer,
        "get_current_vllm_config",
        lambda: SimpleNamespace(compilation_config=compilation),
    )
    layer = indexer.MiniMaxM3IndexerCache(2, "layer.index")
    layer.lod_options = (
        dict(
            queries=2,
            heads=1,
            head_dim=2,
            max_tokens=8,
            page_size=2,
            sparse_block_size=2,
            candidate_k=4,
            top_k=2,
            summary_policy=pages,
            chunk_size=4,
            chunk_cache_policy=chunks,
        ),
        4,
        torch.float32,
        torch.bfloat16,
        2,
    )
    device = torch.device("cuda")
    if pages == "rebuild":
        layer.initialize_lod(4, 1, device, defer_chunk_cache=True)
    profiled = layer.lod_prefill

    def profiled_pointers():
        if profiled is None:
            return None
        session = profiled.session
        return [
            t.data_ptr()
            for t in (
                session.means,
                session.rms,
                session.counts,
                session.pages.key_sum,
                session.pages.key_rms_sum,
            )
        ]

    pointers = profiled_pointers()
    raw = torch.zeros(2, 1, 4, 2, device=device, dtype=torch.bfloat16)
    layer.bind_kv_cache(raw)
    native = weakref.ref(layer.kv_cache)
    physical = None
    if chunks == "cache":
        physical = weakref.ref(layer.lod_prefill.session.selector.chunk_cache.means)
    elif pages == "cache":
        physical = weakref.ref(layer.lod_prefill.session.means)
    runner = SimpleNamespace(
        kv_caches=[layer.kv_cache],
        attn_groups=[],
        kv_cache_config=object(),
        cache_config=SimpleNamespace(num_gpu_blocks=2),
        compilation_config=compilation,
        model_state=SimpleNamespace(supports_mm_inputs=False),
        lora_config=None,
        maybe_remove_all_loras=lambda *_: None,
    )
    if profiling:
        _teardown_profiling_state(runner)
        assert runner.kv_caches == [] and not hasattr(runner, "kv_cache_config")
    else:
        runner.kv_caches.clear()
        clear_layer_kv_caches([layer])
    assert native() is None
    assert physical is None or physical() is None
    assert layer.kv_cache.numel() == 0
    assert layer.lod_prefill is profiled
    assert profiled_pointers() == pointers
    if profiled is not None:
        assert profiled.session.selector.chunk_cache is None
    # Idempotent cleanup and same-capacity binding must recreate released state.
    clear_layer_kv_caches([layer])
    layer.bind_kv_cache(raw)
    if pages == "rebuild":
        assert layer.lod_prefill is profiled
        assert profiled_pointers() == pointers
    else:
        assert layer.lod_prefill is not None
        assert layer.lod_prefill.session.means.shape == (2, 2, 2)
    assert physical is None or physical() is None
    if chunks == "cache":
        assert layer.lod_prefill.session.selector.chunk_cache is not None
    clear_layer_kv_caches([layer])
