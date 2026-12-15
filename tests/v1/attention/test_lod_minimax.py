# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax hook wiring with real indexer methods and a small scheduler fixture."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from vllm.config.attention import SparseAttLoDConfig

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


def tensor_bytes(root):
    """Count each owned LoD tensor once, matching logical planner byte units."""
    seen = set()

    def visit(obj):
        if id(obj) in seen:
            return 0
        seen.add(id(obj))
        if isinstance(obj, torch.Tensor):
            return obj.numel() * obj.element_size()
        if type(obj).__module__.startswith("vllm.v1.attention.lod."):
            return sum(visit(value) for value in vars(obj).values())
        return 0

    return visit(root)


@pytest.mark.parametrize("rocm_layout", [False, True])
@pytest.mark.parametrize("policy", ["cache", "rebuild"])
@pytest.mark.parametrize(
    "routing,chunk_k,chunk_policy",
    [
        ("page_only", 8, "rebuild"),
        ("centroid_token", 8, "rebuild"),
        ("centroid_page", 8, "rebuild"),
        ("chunk_token", 8, "rebuild"),
        ("chunk_page", 8, "rebuild"),
        ("chunk_token", 1, "rebuild"),
        ("chunk_page", 1, "rebuild"),
        ("chunk_token", 1, "cache"),
        ("chunk_page", 1, "cache"),
    ],
)
def test_minimax_lod_bind_and_mixed_batch(
    monkeypatch, rocm_layout, policy, routing, chunk_k, chunk_policy
):
    from vllm.models.minimax_m3.common import indexer as module

    # Exercise both public output layouts independently of runner discovery.
    monkeypatch.setattr(
        module, "current_platform", SimpleNamespace(is_rocm=lambda: rocm_layout)
    )
    cfg = SimpleNamespace(
        attention_config=SimpleNamespace(
            sparse_lod=SparseAttLoDConfig(
                enabled=True,
                page_size=2,
                page_cache_policy=policy,
                candidate_k=8,
                key_scaling="mean",
                summary_dtype="fp32",
                chunk_enabled=routing.startswith("chunk"),
                centroid_enabled=routing.startswith("centroid"),
                centroid_cache_policy="rebuild",
                centroid_update_tokens=2,
                centroid_min_count=2,
                centroid_growth_factor=1.0,
                route_count=1,
                chunk_size=4,
                chunk_candidate_k=chunk_k,
                chunk_cache_policy=chunk_policy,
                refinement="page"
                if routing.endswith("page") and routing != "page_only"
                else "token",
            )
        ),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(num_hidden_layers=4),
            max_model_len=16,
            dtype=torch.bfloat16,
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8, max_num_seqs=4),
        cache_config=SimpleNamespace(
            block_size=4, enable_independent_attention_pools=True
        ),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    monkeypatch.setattr(module, "get_current_vllm_config", lambda: cfg)
    torch.manual_seed(221)
    device = torch.device("cuda")
    shape = (2, 8, 2) if module.current_platform.is_rocm() else (8, 2, 2)
    output = torch.full(shape, -17, device=device, dtype=torch.int32)
    options = dict(
        num_kv_heads=2,
        scale=1.0,
        topk_blocks=2,
        sparse_block_size=2,
        num_index_heads=2,
        index_head_dim=3,
        prefix="model.layers.1.indexer",
        topk_indices_buffer=output,
    )
    impl = module.MiniMaxM3IndexerTritonImpl(**options)
    if routing.startswith("centroid"):
        # The context supports eight intervals, but hot-path work is capped.
        assert impl.index_cache.lod_admission_steps == 4
    initialized = impl.index_cache.lod_prefill
    if policy == "rebuild":
        assert initialized is not None
        assert initialized.valid_tokens is None
        assert initialized.session.means.is_cuda
        assert initialized.session.selector.chunk_cache is None
    else:
        assert initialized is None
    keys = torch.randn(3, 1, 4, 3, device=device, dtype=torch.bfloat16)
    profiled_bytes = tensor_bytes(initialized) if initialized is not None else 0
    before_bind = torch.accelerator.memory_allocated(device)
    impl.index_cache.bind_kv_cache(keys)
    if policy == "rebuild":
        if chunk_policy != "cache":
            assert torch.accelerator.memory_allocated(device) == before_bind
        assert impl.index_cache.lod_prefill is initialized
    session = impl.index_cache.lod_prefill.session
    reservation = impl.index_cache.get_kv_cache_config(cfg).spec.lod_reservation
    if policy == "cache":
        assert (
            reservation.fixed_bytes + 3 * reservation.bytes_per_block
            == tensor_bytes(impl.index_cache.lod_prefill)
        )
    elif chunk_policy == "cache":
        assert reservation.fixed_bytes == 0
        assert profiled_bytes + 3 * reservation.bytes_per_block == tensor_bytes(
            impl.index_cache.lod_prefill
        )
    else:
        assert reservation is None  # Already-profiled bytes must not be charged twice.
    assert session.means.shape[:2] == ((4, 8) if policy == "rebuild" else (3, 2))
    table = torch.tensor(
        [[0, 0, 0, 0], [1, 2, 0, 0], [0, 0, 0, 0]], device=device, dtype=torch.int32
    )
    cu = torch.tensor([0, 1, 5, 5], device=device, dtype=torch.int32)
    seq = torch.tensor([4, 7, 0], device=device, dtype=torch.int32)
    md = module.MiniMaxM3IndexerMetadata(
        seq_lens=seq,
        max_seq_len=7,
        slot_mapping=torch.zeros(5, device=device, dtype=torch.int64),
        num_actual_tokens=5,
        num_decodes=1,
        num_decode_tokens=1,
        num_prefills=1,
        num_prefill_tokens=4,
        lod_query_start_loc=cu,
        lod_block_table=table,
        lod_generations=torch.zeros(3, device=device, dtype=torch.int64),
        lod_committed_lens=torch.tensor([3, 3, 0], device=device, dtype=torch.int32),
    )
    monkeypatch.setattr(
        module,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={impl.index_cache.prefix: md}),
    )
    q = torch.randn(5, 2, 3, device=device, dtype=torch.bfloat16)
    decode, prefill = impl(q)
    assert decode.shape == (2, 1, 2) and prefill.shape == (2, 4, 2)
    actual = torch.cat((decode, prefill), 1).transpose(0, 1).cpu()
    expected = torch.full_like(actual, -1)
    for token, (request, length) in enumerate([(0, 4), (1, 4), (1, 5), (1, 6), (1, 7)]):
        logical = keys.squeeze(1)[table[request]].reshape(-1, 3)[:length].float().cpu()
        scores = q[token].float().cpu() @ logical.T
        for head in range(2):
            opened = set()
            if routing.startswith("chunk"):
                coarse = []
                for start in range(0, length, 4):
                    end = min(start + 4, length - length % 2)
                    if end > start:
                        mean = logical[start:end].mean(0)
                        coarse.append(
                            ((q[token, head].float().cpu() @ mean).item(), start // 4)
                        )
                opened = {
                    chunk
                    for _, chunk in sorted(coarse, key=lambda x: (-x[0], x[1]))[
                        :chunk_k
                    ]
                }
            ranking = []
            for start in range(0, length, 2):
                if (
                    routing.startswith("chunk")
                    and start // 4 not in opened
                    and start + 2 <= length
                ):
                    continue
                part = scores[head, start : min(start + 2, length)]
                if routing.endswith("page") and routing != "page_only":
                    score = float("inf") if start + 2 > length else part.mean().item()
                else:
                    score = part.max().item()
                ranking.append((score, start // 2))
            ranking.sort(key=lambda x: (-x[0], x[1]))
            selected = [x[1] for x in ranking[:2]]
            expected[token, head, : len(selected)] = torch.tensor(selected)
    torch.testing.assert_close(actual, expected)
    unused = output[:, 5:] if rocm_layout else output[5:]
    assert unused.eq(-17).all().item()
    if routing.startswith("centroid"):
        gen = md.lod_generations
        md.lod_generations = None
        with pytest.raises(RuntimeError, match="runner epochs"):
            impl(q)
        md.lod_generations = gen
        committed = md.lod_committed_lens
        md.lod_committed_lens = None
        with pytest.raises(RuntimeError, match="committed-prefix"):
            impl(q)
        md.lod_committed_lens = committed
        session.selector.centroid_router.allowed.fill_(1)
        # Parent immutable prefix is 8-4=4, spanning two admission intervals.
        seq[1] = 8
        md.lod_committed_lens[1] = 4
        gen.fill_(1)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        impl(q)
    torch.cuda.current_stream().wait_stream(stream)
    if routing.startswith("centroid"):
        assert session.centroid_admission.progress.coverage[1].item() == 4
        allowed = session.selector.centroid_router.allowed[2:10]
        assert (allowed[:, :2] == 0).any()  # routing actually prunes covered pages
        chosen = output[:, 1:5].permute(1, 0, 2) if rocm_layout else output[1:5]
        chosen = chosen.reshape(8, 2).long()
        assert ((chosen < 0) | allowed.gather(1, chosen.clamp_min(0)).bool()).all()
        old_sums = session.centroid_admission.progress.hierarchy.sums.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        impl(q)
    q.neg_()
    if routing.startswith("centroid"):
        keys[1:].mul_(2)
        md.lod_generations.fill_(2)
    graph.replay()
    if routing.startswith("centroid"):
        p = session.centroid_admission.progress
        assert p.coverage[1].item() == 4
        torch.testing.assert_close(p.hierarchy.sums[1], old_sums[1] * 2)
    replayed = output.clone()
    impl(q)
    torch.testing.assert_close(replayed, output)
    previous = impl.index_cache.lod_prefill
    impl.index_cache.bind_kv_cache(keys.clone())
    if policy == "rebuild":
        assert impl.index_cache.lod_prefill is previous
        with pytest.raises(ValueError, match="profiled geometry"):
            impl.index_cache.bind_kv_cache(keys[:, :, :2])
    else:
        assert impl.index_cache.lod_prefill is not previous
    if routing.startswith("centroid"):
        rebound = impl.index_cache.lod_prefill
        p = rebound.session.centroid_admission.progress
        assert (p.generation == -1).all()
        assert (p.valid == 0).all()
        impl(q)
        assert p.coverage[1].item() == 4
        if policy == "rebuild":
            before_generation = p.generation.clone()
            before_sums = p.hierarchy.sums.clone()
            with pytest.raises(ValueError, match="profiled geometry"):
                impl.index_cache.bind_kv_cache(keys[:, :, :2])
            assert impl.index_cache.lod_prefill is rebound
            torch.testing.assert_close(p.generation, before_generation)
            torch.testing.assert_close(p.hierarchy.sums, before_sums)
        impl.index_cache.unbind_lod_cache()
        assert (p.generation == -1).all()
        assert (p.valid == 0).all()
        impl.index_cache.bind_kv_cache(keys)
        impl(q)
        assert (
            impl.index_cache.lod_prefill.session.centroid_admission.progress.coverage[
                1
            ].item()
            == 4
        )


def test_minimax_sparse_decode_borrowed_outputs():
    from vllm.models.minimax_m3.amd.ops.sparse_pa import (
        PAGES_PER_SPARSE_BLOCK,
        SPARSE_BLOCK_SIZE,
        minimax_m3_build_sparse_block_table_decode,
    )

    device = torch.device("cuda")
    ids = torch.tensor([[[0, 1], [1, -1]]], device=device, dtype=torch.int32)
    table = torch.tensor([[7, 3]], device=device, dtype=torch.int32)
    seq = torch.tensor([SPARSE_BLOCK_SIZE + 52], device=device, dtype=torch.int32)
    out = (
        torch.empty(2, 2 * PAGES_PER_SPARSE_BLOCK, device=device, dtype=torch.int32),
        torch.empty(2, device=device, dtype=torch.int32),
    )
    expected = minimax_m3_build_sparse_block_table_decode(ids, table, seq, 2)
    actual = minimax_m3_build_sparse_block_table_decode(ids, table, seq, 2, out=out)
    assert actual[0] is out[0] and actual[1] is out[1]
    torch.testing.assert_close(actual[0], expected[0])
    torch.testing.assert_close(actual[1], expected[1])
    assert actual[1].tolist() == [SPARSE_BLOCK_SIZE + 51, 52]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        minimax_m3_build_sparse_block_table_decode(ids, table, seq, 2, out=out)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        minimax_m3_build_sparse_block_table_decode(ids, table, seq, 2, out=out)
    seq.sub_(1)
    graph.replay()
    assert out[1].tolist() == [SPARSE_BLOCK_SIZE + 50, 51]


def test_minimax_lod_decode_sparse_table_hook(monkeypatch):
    from vllm.models.minimax_m3.amd.ops.sparse_pa import (
        PAGES_PER_SPARSE_BLOCK,
        SPARSE_BLOCK_SIZE,
    )
    from vllm.models.minimax_m3.common import indexer as module

    block = SPARSE_BLOCK_SIZE
    device = torch.device("cuda")
    cfg = SimpleNamespace(
        attention_config=SimpleNamespace(
            sparse_lod=SparseAttLoDConfig(
                enabled=True,
                page_size=block // 2,
                page_cache_policy="cache",
                candidate_k=2,
            )
        ),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(num_hidden_layers=4),
            max_model_len=2 * block,
            dtype=torch.bfloat16,
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=2),
        cache_config=SimpleNamespace(enable_independent_attention_pools=True),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    monkeypatch.setattr(module, "get_current_vllm_config", lambda: cfg)
    monkeypatch.setattr(
        module, "current_platform", SimpleNamespace(is_rocm=lambda: True)
    )
    output = torch.empty(1, 2, 2, device=device, dtype=torch.int32)
    impl = module.MiniMaxM3IndexerTritonImpl(
        num_kv_heads=1,
        scale=1.0,
        topk_blocks=2,
        sparse_block_size=block,
        num_index_heads=1,
        index_head_dim=1,
        prefix="model.layers.1.indexer",
        topk_indices_buffer=output,
    )
    keys = torch.ones(2, 1, block, 1, device=device, dtype=torch.bfloat16)
    keys[1] *= 2
    impl.index_cache.bind_kv_cache(keys)
    table = torch.tensor([[0, 1]], device=device, dtype=torch.int32)
    seq = torch.tensor([block + 52], device=device, dtype=torch.int32)
    md = module.MiniMaxM3IndexerMetadata(
        seq_lens=seq,
        max_seq_len=block + 52,
        slot_mapping=torch.zeros(2, device=device, dtype=torch.int64),
        num_actual_tokens=2,
        num_decodes=1,
        num_decode_tokens=2,
        num_prefills=0,
        num_prefill_tokens=0,
        lod_block_table=table,
        lod_query_start_loc=torch.tensor([0, 2], device=device, dtype=torch.int32),
        decode=module.MiniMaxM3IndexerDecodeMetadata(
            seq_lens=seq,
            block_table=table,
            max_seq_len=block + 52,
            decode_query_len=2,
            max_decode_query_len=2,
        ),
    )
    monkeypatch.setattr(
        module,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={impl.index_cache.prefix: md}),
    )
    attention_table = torch.tensor([[7, 3]], device=device, dtype=torch.int32)
    out = torch.empty(2, 2 * PAGES_PER_SPARSE_BLOCK, device=device, dtype=torch.int32)
    contexts = torch.empty(2, device=device, dtype=torch.int32)
    decode, prefill = impl(
        torch.ones(2, 1, 1, device=device, dtype=torch.bfloat16),
        attention_block_table=attention_table,
        sparse_block_table_out=out,
        sparse_context_lens_out=contexts,
        block_page_stride=PAGES_PER_SPARSE_BLOCK,
    )
    assert prefill is None and decode.shape == (1, 2, 2)
    assert contexts.tolist() == [block + 51, block + 52]
    expected = torch.cat(
        (
            torch.arange(PAGES_PER_SPARSE_BLOCK) + 7 * PAGES_PER_SPARSE_BLOCK,
            torch.arange(PAGES_PER_SPARSE_BLOCK) + 3 * PAGES_PER_SPARSE_BLOCK,
        )
    ).int()
    torch.testing.assert_close(out.cpu(), expected.expand(2, -1))


@pytest.mark.parametrize(
    "mode,match",
    [
        ("ubatch", "ubatching"),
        ("page_ubatch", "ubatching"),
        ("chunk_ubatch", "ubatching"),
        ("snapshot", "centroids require"),
        ("interval", "aligned kernel"),
        ("no_iap", "requires --enable-independent-attention-pools"),
    ],
)
def test_minimax_centroid_capability_preflight(monkeypatch, mode, match):
    from vllm.models.minimax_m3.common import indexer as module

    cfg = SimpleNamespace(
        attention_config=SimpleNamespace(
            sparse_lod=SparseAttLoDConfig(
                enabled=True,
                centroid_enabled=mode not in ("page_ubatch", "chunk_ubatch"),
                chunk_enabled=mode == "chunk_ubatch",
                page_size=2,
                centroid_cache_policy="cache" if mode == "snapshot" else "rebuild",
                centroid_update_tokens=32 if mode == "interval" else 2,
                centroid_min_count=2,
                route_count=1,
            )
        ),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(num_hidden_layers=4),
            max_model_len=16,
            dtype=torch.bfloat16,
        ),
        parallel_config=SimpleNamespace(use_ubatching="ubatch" in mode),
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=8),
        cache_config=SimpleNamespace(
            block_size=4, enable_independent_attention_pools=(mode != "no_iap")
        ),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    monkeypatch.setattr(module, "get_current_vllm_config", lambda: cfg)

    def unexpected_allocation(*args, **kwargs):
        pytest.fail("unsupported geometry must fail before LoD allocation")

    monkeypatch.setattr(
        module.MiniMaxM3IndexerCache, "initialize_lod", unexpected_allocation
    )
    with pytest.raises((ValueError, NotImplementedError), match=match):
        module.MiniMaxM3IndexerTritonImpl(
            num_kv_heads=1,
            scale=1.0,
            topk_blocks=2,
            sparse_block_size=2,
            num_index_heads=1,
            index_head_dim=3,
            prefix="model.layers.1.indexer",
            topk_indices_buffer=torch.empty(1, 8, 2, device="cuda", dtype=torch.int32),
        )


def test_minimax_lod_layer_gating_and_rejection(monkeypatch):
    from vllm.models.minimax_m3.common import indexer as module

    cfg = SimpleNamespace(
        attention_config=SimpleNamespace(
            sparse_lod=SparseAttLoDConfig(
                enabled=True,
                exclude_first_k_layers=1,
                centroid_enabled=True,
                chunk_enabled=True,
                chunk_cache_policy="cache",
            )
        ),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(num_hidden_layers=4)
        ),
        cache_config=SimpleNamespace(enable_independent_attention_pools=True),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    monkeypatch.setattr(module, "get_current_vllm_config", lambda: cfg)
    args = dict(
        num_kv_heads=1,
        scale=1.0,
        topk_blocks=2,
        sparse_block_size=128,
        num_index_heads=1,
        index_head_dim=128,
    )
    excluded = module.MiniMaxM3IndexerTritonImpl(
        prefix="model.layers.0.indexer", **args
    )
    assert excluded.index_cache.lod_options is None
    # Unsupported tiers must never be silently ignored on eligible layers.
    with pytest.raises(NotImplementedError, match="centroids require"):
        module.MiniMaxM3IndexerTritonImpl(prefix="model.layers.1.indexer", **args)


@pytest.mark.parametrize("chunk_size", [64, 256])
def test_profiled_pages_reserve_only_split_physical_chunks(chunk_size):
    from vllm.v1.attention.lod.prefill import SparseAttLoDPrefill
    from vllm.v1.attention.lod.reservation import LoDReservation
    from vllm.v1.attention.lod.session import SparseAttLoDSession
    from vllm.v1.attention.lod.sparse_selector import SparseAttLoDSelector

    selector = SparseAttLoDSelector(
        2,
        2,
        3,
        512,
        128,
        64,
        128,
        4,
        2,
        torch.device("cuda"),
        chunk_size=chunk_size,
        chunk_candidate_k=3,
        chunk_cache_policy="cache",
        summary_policy="rebuild",
    )
    session = SparseAttLoDSession(
        selector,
        1,
        request_capacity=2,
        summary_dtype=torch.bfloat16,
        defer_chunk_cache=True,
    )
    adapter = SparseAttLoDPrefill(session, 5, query_dtype=torch.float32)
    profiled = tensor_bytes(adapter)
    session.bind_request_local_blocks(4)
    reservation = LoDReservation.sparse_cached_chunks(
        allocation_block_size=256,
        kernel_block_size=128,
        chunk_size=chunk_size,
        head_dim=3,
        summary_bytes=2,
    )
    assert reservation.fixed_bytes == 0
    assert profiled + 2 * reservation.bytes_per_block == tensor_bytes(adapter)


@pytest.mark.parametrize("chunk_size", [None, 64, 256])
def test_cached_reservation_split_kernel_blocks(chunk_size):
    from vllm.v1.attention.lod.prefill import SparseAttLoDPrefill
    from vllm.v1.attention.lod.reservation import LoDReservation
    from vllm.v1.attention.lod.session import SparseAttLoDSession
    from vllm.v1.attention.lod.sparse_selector import SparseAttLoDSelector

    device = torch.device("cuda")
    selector = SparseAttLoDSelector(
        2,
        2,
        3,
        512,
        128,
        64,
        128,
        4,
        2,
        device,
        chunk_size=chunk_size,
        chunk_candidate_k=3,
        chunk_cache_policy="cache",
    )
    session = SparseAttLoDSession(selector, 4, summary_dtype=torch.bfloat16)
    adapter = SparseAttLoDPrefill(session, 5, query_dtype=torch.float32)
    reservation = LoDReservation.sparse_cached_pages(
        query_tile=2,
        heads=2,
        head_dim=3,
        max_tokens=512,
        sparse_block_size=128,
        candidate_k=4,
        top_k=2,
        max_query_tokens=5,
        allocation_block_size=256,
        kernel_block_size=128,
        page_size=64,
        summary_bytes=2,
        query_bytes=4,
        chunk_size=chunk_size,
        chunk_candidate_k=3,
        chunk_cache_policy="cache",
    )
    assert reservation.allocation_block_size == 256
    # Two allocation blocks become four kernel blocks, including validity counts.
    assert reservation.fixed_bytes + 2 * reservation.bytes_per_block == tensor_bytes(
        adapter
    )


def test_sparse_fast_reservation_and_cross_request_threshold_isolation(monkeypatch):
    """SparseAttLoDFast matches its exact reservation, disables on connectors,
    rejects unsupported threshold modes, and isolates decode regions per row."""
    from vllm.config import SparseAttLoDConfig
    from vllm.models.minimax_m3.common import indexer as module
    from vllm.v1.attention.lod.sparse_fast import SparseAttLoDFast

    device = torch.device("cuda")

    def make_cfg(lod_cfg, *, kv_transfer=None, max_seqs=64):
        return SimpleNamespace(
            attention_config=SimpleNamespace(
                sparse_lod=lod_cfg,
                minimax_m3_indexer_cp=False,
            ),
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(num_hidden_layers=4),
                max_model_len=4096,
                dtype=torch.bfloat16,
            ),
            scheduler_config=SimpleNamespace(
                max_num_batched_tokens=256,
                max_num_seqs=max_seqs,
            ),
            cache_config=SimpleNamespace(
                block_size=128,
                enable_independent_attention_pools=True,
            ),
            compilation_config=SimpleNamespace(static_forward_context={}),
            speculative_config=None,
            kv_transfer_config=kv_transfer,
        )

    # 1. Non-centroid threshold prefill or token refinement fails closed
    for bad_lod in (
        SparseAttLoDConfig(
            enabled=True,
            page_cache_policy="cache",
            refinement="none",
            routing_mode="threshold",
        ),
        SparseAttLoDConfig(
            enabled=True,
            page_cache_policy="cache",
            refinement="token",
            prefill_routing_mode="topk",
            decode_routing_mode="threshold",
        ),
    ):
        cfg_bad = make_cfg(bad_lod)
        monkeypatch.setattr(module, "get_current_vllm_config", lambda c=cfg_bad: c)
        monkeypatch.setattr(
            module, "get_current_vllm_config_or_none", lambda c=cfg_bad: c
        )
        buf = torch.full((1, 256, 4), -1, device=device, dtype=torch.int32)
        with pytest.raises(NotImplementedError):
            module.MiniMaxM3IndexerTritonImpl(
                num_kv_heads=1,
                scale=128**-0.5,
                topk_blocks=4,
                sparse_block_size=128,
                num_index_heads=1,
                index_head_dim=128,
                prefix="model.layers.1.self_attn.attn",
                topk_indices_buffer=buf,
            )

    # 2. Valid fast decode-threshold config matches exact tensor byte reservation
    lod_ok = SparseAttLoDConfig(
        enabled=True,
        page_size=64,
        page_cache_policy="cache",
        refinement="none",
        candidate_k=16,
        prefill_routing_mode="topk",
        decode_routing_mode="threshold",
        threshold_rule="region",
        region_threshold=0.5,
    )
    cfg_ok = make_cfg(lod_ok, max_seqs=64)
    monkeypatch.setattr(module, "get_current_vllm_config", lambda: cfg_ok)
    monkeypatch.setattr(module, "get_current_vllm_config_or_none", lambda: cfg_ok)
    buf = torch.full((1, 256, 4), -1, device=device, dtype=torch.int32)
    impl = module.MiniMaxM3IndexerTritonImpl(
        num_kv_heads=1,
        scale=128**-0.5,
        topk_blocks=4,
        sparse_block_size=128,
        num_index_heads=1,
        index_head_dim=128,
        prefix="model.layers.1.self_attn.attn",
        topk_indices_buffer=buf,
    )
    raw = torch.zeros(64, 1, 128, 128, device=device, dtype=torch.bfloat16)
    impl.index_cache.bind_kv_cache(raw)
    assert isinstance(impl.index_cache.lod_fast, SparseAttLoDFast)
    res = impl.index_cache.get_kv_cache_config(cfg_ok).spec.lod_reservation
    assert res.fixed_bytes + 64 * res.bytes_per_block == tensor_bytes(
        impl.index_cache.lod_fast
    )

    # 3. KV connector disables SparseAttLoDFast so imported blocks are rebuilt
    cfg_conn = make_cfg(
        replace(lod_ok, decode_routing_mode="topk"), kv_transfer=object()
    )
    monkeypatch.setattr(module, "get_current_vllm_config", lambda: cfg_conn)
    monkeypatch.setattr(module, "get_current_vllm_config_or_none", lambda: cfg_conn)
    impl_conn = module.MiniMaxM3IndexerTritonImpl(
        num_kv_heads=1,
        scale=128**-0.5,
        topk_blocks=4,
        sparse_block_size=128,
        num_index_heads=1,
        index_head_dim=128,
        prefix="model.layers.2.self_attn.attn",
        topk_indices_buffer=buf,
    )
    impl_conn.index_cache.bind_kv_cache(raw)
    assert impl_conn.index_cache.lod_fast is None
    assert impl_conn.index_cache.lod_prefill is not None

    # 4. Cross-request decode isolation under batch reordering and prefill interleave
    fast = impl.index_cache.lod_fast
    keys = raw.squeeze(1)
    # Request A owns blocks 1..24 (3 regions = 3072 tokens), needle in block 10
    # Request B owns blocks 25..48, distractor in region 1 (block 34)
    keys.zero_()
    keys[10, :, :8] = 6.0
    keys[34, :, 8:16] = 12.0
    slots = torch.arange(1 * 128, 49 * 128, device=device, dtype=torch.int64)
    fast.update_pages(keys, slots)

    bt_a = torch.arange(1, 25, device=device, dtype=torch.int32).unsqueeze(0)
    bt_b = torch.arange(25, 49, device=device, dtype=torch.int32).unsqueeze(0)
    sl_1 = torch.tensor([3072], device=device, dtype=torch.int32)
    q_a = torch.zeros(1, 1, 128, device=device, dtype=torch.bfloat16)
    q_a[0, 0, :8] = 4.0

    out_solo = torch.full((1, 1, 4), -1, device=device, dtype=torch.int32)
    fast.decode(q_a, keys, bt_a, sl_1, out_solo, rocm_out=False)

    # Run B at row 0 first, then A at row 0: B's regions must not leak into A!
    q_b = torch.zeros(1, 1, 128, device=device, dtype=torch.bfloat16)
    q_b[0, 0, 8:16] = 4.0
    out_b = torch.full((1, 1, 4), -1, device=device, dtype=torch.int32)
    fast.decode(q_b, keys, bt_b, sl_1, out_b, rocm_out=False)

    out_after_b = torch.full((1, 1, 4), -1, device=device, dtype=torch.int32)
    fast.decode(q_a, keys, bt_a, sl_1, out_after_b, rocm_out=False)
    assert torch.equal(out_after_b, out_solo)
    assert 9 in out_after_b[0, 0].tolist()  # block index 9 -> physical block 10
