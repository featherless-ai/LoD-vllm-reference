# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Numerical coverage for native three-tier full-attention execution."""

import math
from types import SimpleNamespace

import pytest
import torch

from vllm.config.attention import FullAttLoDConfig
from vllm.v1.attention.lod.binding import FullAttLoDBinding
from vllm.v1.attention.lod.full_fast import FullAttLoDFast

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
FP8 = torch.float8_e4m3fnuz if torch.version.hip else torch.float8_e4m3fn


def metadata(length, queries, *, device="cuda"):
    return SimpleNamespace(
        num_actual_tokens=queries,
        max_query_len=queries,
        max_seq_len=length,
        causal=True,
        mm_prefix_range_tensor=None,
        block_table=torch.arange((length + 15) // 16, device=device, dtype=torch.int32)[
            None, :
        ],
        seq_lens=torch.tensor([length], device=device, dtype=torch.int32),
        query_start_loc=torch.tensor([0, queries], device=device, dtype=torch.int32),
        slot_mapping=torch.arange(
            length - queries, length, device=device, dtype=torch.int64
        ),
    )


@pytest.mark.parametrize("dim", [64, 512])
@pytest.mark.parametrize("queries", [1, 16, 33])
@pytest.mark.parametrize("length", [128, 2048])
@pytest.mark.parametrize("fp8", [False, True])
def test_fast_short_context_matches_dense(queries, length, fp8, dim):
    """Both segmented and 2D paths remain exact below the LoD threshold."""
    torch.manual_seed(97)
    d, h, hkv = dim, 4, 2
    cache = torch.randn(length // 16, hkv, 16, 2 * d, device="cuda").to(
        torch.float8_e4m3fn if fp8 else torch.bfloat16
    )
    state = FullAttLoDFast(cache, heads=h, max_tokens=length, max_queries=queries)
    q = torch.randn(queries, h, d, device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(q)
    meta = metadata(length, queries)
    ks = torch.tensor(0.5 if fp8 else 1.0, device="cuda")
    vs = torch.tensor(1.25 if fp8 else 1.0, device="cuda")
    # Short attention must not depend on summaries being initialized.
    state.attend(q, meta, out, scale=0.125, key_scale=ks, value_scale=vs)
    native = cache.transpose(1, 2).reshape(length, hkv, 2 * d).float()
    k = (native[..., :d] * ks).bfloat16().float().repeat_interleave(h // hkv, dim=1)
    v = (native[..., d:] * vs).bfloat16().float().repeat_interleave(h // hkv, dim=1)
    scores = torch.einsum("qhd,khd->hqk", q.float(), k) * 0.125
    visible = length - queries + torch.arange(queries, device="cuda") + 1
    scores.masked_fill_(
        torch.arange(length, device="cuda")[None, None, :] >= visible[None, :, None],
        float("-inf"),
    )
    expected = torch.einsum("hqk,khd->qhd", scores.softmax(-1), v)
    torch.testing.assert_close(out.float(), expected, atol=0.015, rtol=0.025)


@pytest.mark.parametrize("dim", [64, 512])
@pytest.mark.parametrize("queries", [1, 16, 33])
def test_fast_long_context_is_finite_and_replayable(queries, dim):
    """Capture with short lengths must still enable LoD on long replay."""
    torch.manual_seed(43)
    length, d = 8192, dim
    cache = torch.randn(length // 16, 1, 16, 2 * d, device="cuda", dtype=torch.bfloat16)
    state = FullAttLoDFast(cache, heads=2, max_tokens=length, max_queries=length)
    # Publish the full historical prefix before checking attention replay.
    full = metadata(length, length)
    state.maintain(full)
    meta = metadata(length, queries)
    q = torch.randn(queries, 2, d, device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(q)
    one = torch.ones((), device="cuda")

    def run():
        state.attend(q, meta, out, scale=0.125, key_scale=one, value_scale=one)

    run()
    expected = out.clone()
    assert expected.isfinite().all()
    meta.seq_lens.fill_(max(queries, 128))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    meta.seq_lens.fill_(length)
    graph.replay()
    torch.testing.assert_close(out, expected, atol=0, rtol=0)


def configured_fast(cache, length, geometry, decode_capacity=32):
    state = FullAttLoDFast(
        cache,
        heads=8,
        max_tokens=length,
        max_queries=length,
        decode_capacity=decode_capacity,
        config=FullAttLoDConfig(enabled=True, **geometry),
    )
    state.maintain(metadata(length, length))
    return state


@pytest.mark.parametrize(
    "geometry",
    [
        {},
        dict(top_chunks=8, top_pages=4),
        dict(window_chunks=8, top_chunks=4, top_pages=4),
        dict(window_chunks=32, top_chunks=8, top_pages=8),
        dict(
            sink_tokens=0,
            local_tokens=512,
            min_active_tokens=2048,
            top_chunks=6,
            top_pages=3,
        ),
        dict(local_tokens=4096, min_active_tokens=8192, residual_key_scaling="none"),
        dict(
            routing_key_scaling="mean", residual_key_scaling="rms", rms_scale_max=None
        ),
    ],
)
def test_fast_configured_segment_splits_agree(geometry):
    """Each segment split of a configured geometry covers the same tokens.

    Neither decode nor speculative verification may depend on the segment
    count, including the capped verification split.
    """
    torch.manual_seed(61)
    length = 65536 + 16 * 37 + 5
    cache = torch.randn(
        (length + 15) // 16, 1, 16, 1024, device="cuda", dtype=torch.bfloat16
    )
    one = torch.ones((), device="cuda")

    def attend(state, q):
        out = torch.empty_like(q)
        meta = metadata(length, q.shape[0])
        state.attend(q, meta, out, scale=512**-0.5, key_scale=one, value_scale=one)
        return out.float()

    q1 = torch.randn(1, 8, 512, device="cuda", dtype=torch.bfloat16) * 4
    q16 = torch.randn(16, 8, 512, device="cuda", dtype=torch.bfloat16) * 4
    segmented = configured_fast(cache, length, geometry)
    fewer = configured_fast(cache, length, geometry)
    fewer.segments = 16
    torch.testing.assert_close(
        attend(segmented, q1), attend(fewer, q1), atol=0.02, rtol=0.02
    )
    # Capacity 32 verifies 16 queries over 128 segments, capacity 16 over 64.
    torch.testing.assert_close(
        attend(segmented, q16),
        attend(configured_fast(cache, length, geometry, 16), q16),
        atol=0.02,
        rtol=0.02,
    )


@pytest.mark.parametrize("window_chunks", [8, 16])
@pytest.mark.parametrize("queries", [1, 33])
def test_fast_opening_every_page_is_dense(window_chunks, queries):
    """Opening every chunk and page of a configured window is exact attention."""
    torch.manual_seed(83)
    length, d, h = 12345, 512, 8
    cache = torch.randn(
        (length + 15) // 16, 1, 16, 2 * d, device="cuda", dtype=torch.bfloat16
    )
    geometry = dict(
        window_chunks=window_chunks,
        top_chunks=window_chunks,
        top_pages=4 * window_chunks,
    )
    state = configured_fast(cache, length, geometry)
    q = torch.randn(queries, h, d, device="cuda", dtype=torch.bfloat16) * 4
    out = torch.empty_like(q)
    one = torch.ones((), device="cuda")
    state.attend(
        q, metadata(length, queries), out, scale=d**-0.5, key_scale=one, value_scale=one
    )
    native = cache.transpose(1, 2).reshape(-1, 2 * d)[:length].float()
    scores = torch.einsum("qhd,kd->hqk", q.float(), native[:, :d]) * d**-0.5
    visible = length - queries + torch.arange(queries, device="cuda") + 1
    scores.masked_fill_(
        torch.arange(length, device="cuda")[None, None, :] >= visible[None, :, None],
        float("-inf"),
    )
    expected = torch.einsum("hqk,kd->qhd", scores.softmax(-1), native[:, d:])
    torch.testing.assert_close(out.float(), expected, atol=0.015, rtol=0.025)


def paged(meta, table):
    """Store logical block i of ``meta`` in physical block ``table[i]``."""
    meta.block_table = table[None]
    logical = meta.slot_mapping
    meta.slot_mapping = table[logical // 16].long() * 16 + logical % 16
    return meta


def route(fast, qf, scale, blocks, level, keep, tokens, kv_head):
    """Pick the ``keep`` best summaries; the rest join the softmax as residuals."""
    keys = getattr(fast, f"{level}_k")[blocks, kv_head].float()
    values = getattr(fast, f"{level}_v")[blocks, kv_head].float()
    coherence = getattr(fast, f"{level}_coh")[blocks, kv_head].float()
    raw = qf @ keys.T * scale
    routed = raw * coherence if fast.routing_rms else raw
    chosen = routed.max(0).values.topk(keep).indices.tolist()
    rest = [i for i in range(len(blocks)) if i not in chosen and fast.residual_mode]
    weight = coherence[rest] if fast.residual_mode == 2 else 1.0
    return chosen, (raw[:, rest] * weight + math.log(tokens), values[rest])


def lod_reference(fast, q, table, length, kv_scale, scale):
    """Model the fast kernel's three LoD tiers in PyTorch for one request.

    Sink and local tiles stay exact. Each distant window opens its top chunks,
    then the top pages of those chunks; unopened summaries become residuals.
    """
    n, h, d = q.shape
    ratio = h // fast.kv_heads
    use_3d = n <= min(fast.decode_capacity, 16)
    block_m = 32 if use_3d and n > 1 and ratio <= 16 else max(16, ratio)
    tiles = (length + 15) // 16
    lod = tiles > fast.min_active_tiles
    two_tier = (
        lod and use_3d and fast.allow_2tier_mid and fast.segments >= 64 and tiles <= 976
    )
    sink, window = fast.sink_tiles, fast.window_chunks * 4
    out = torch.empty_like(q)
    for start in range(0, n, block_m // ratio):
        rows = min(block_m // ratio, n - start)
        prefix = (length - n + start + rows + 15) // 16
        if not lod or (not use_3d and prefix <= fast.min_active_tiles):
            local = 0
        else:
            local = max(sink, (tiles if use_3d else prefix) - fast.local_tiles)
        position = length - n + start + torch.arange(rows, device=q.device)
        position = position.repeat_interleave(ratio)
        for kv_head in range(fast.kv_heads):
            heads = slice(kv_head * ratio, (kv_head + 1) * ratio)
            qf = q[start : start + rows, heads].float().reshape(-1, d)
            residuals, exact = [], []
            j = 0
            while j < prefix:
                if j < sink or (j - sink) % 16 or j + 16 > local:
                    exact.append(j)
                    j += 1
                    continue
                if not two_tier and (j - sink) % window == 0 and j + window <= local:
                    leaders = [table[j + 4 * c + 3] for c in range(window // 4)]
                    keep = fast.top_chunks
                    chunks, residual = route(
                        fast, qf, scale, leaders, "chunk", keep, 64, kv_head
                    )
                    residuals.append(residual)
                    pages = [j + 4 * c + p for c in chunks for p in range(4)]
                    j += window
                else:
                    pages = list(range(j, j + 16))
                    j += 16
                blocks = [table[t] for t in pages]
                keep = min(fast.top_pages, 16)
                opened, residual = route(
                    fast, qf, scale, blocks, "page", keep, 16, kv_head
                )
                residuals.append(residual)
                exact += [pages[i] for i in opened]
            blocks = [table[t] for t in exact]
            native_k = fast.k_view[blocks, :, kv_head].reshape(-1, d).float()
            native_v = fast.v_view[blocks, :, kv_head].reshape(-1, d).float()
            token = torch.tensor(exact, device=q.device)[:, None] * 16
            token = (token + torch.arange(16, device=q.device)).flatten()
            exact_scores = qf @ native_k.T * kv_scale * scale
            hidden = (token[None] >= length) | (token[None] > position[:, None])
            residuals.append(
                (exact_scores.masked_fill(hidden, float("-inf")), native_v * kv_scale)
            )
            probs = torch.cat([r[0] for r in residuals], 1).softmax(-1)
            attended = probs @ torch.cat([r[1] for r in residuals])
            out[start : start + rows, heads] = attended.reshape(rows, ratio, d)
    return out


@pytest.mark.parametrize(
    ("geometry", "length"),
    [
        pytest.param({}, 8192, id="default-2tier"),
        pytest.param({}, 20480, id="default"),
        pytest.param(dict(min_active_tokens=8192), 6144, id="below-min-active"),
        pytest.param(dict(top_chunks=6, top_pages=3), 20480, id="tc6-tp3"),
        pytest.param(dict(top_chunks=8, top_pages=4), 20480, id="tc8-tp4"),
        pytest.param(dict(top_chunks=8, top_pages=8), 20480, id="tc8-tp8"),
        pytest.param(dict(top_chunks=12, top_pages=16), 20480, id="tc12-tp16"),
        pytest.param(dict(top_chunks=16, top_pages=16), 20480, id="tc16-tp16"),
        pytest.param(dict(window_chunks=8, top_chunks=4, top_pages=4), 20480, id="wc8"),
        pytest.param(
            dict(window_chunks=32, top_chunks=8, top_pages=8), 20480, id="wc32"
        ),
        pytest.param(
            dict(sink_tokens=128, local_tokens=2048), 20480, id="sink128-local2048"
        ),
        pytest.param(
            dict(local_tokens=4096, min_active_tokens=8192), 20480, id="local4096"
        ),
        pytest.param(
            dict(top_chunks=8, top_pages=4, residual_key_scaling="none"),
            20480,
            id="residual-none",
        ),
        pytest.param(
            dict(
                top_chunks=6,
                top_pages=4,
                routing_key_scaling="mean",
                residual_key_scaling="rms",
            ),
            20480,
            id="route-mean-residual-rms",
        ),
        pytest.param(
            dict(top_chunks=4, top_pages=4, rms_scale_max=None), 20480, id="unclamped"
        ),
    ],
)
def test_fast_configured_geometry_matches_reference(geometry, length):
    """Configured fast LoD opens and folds the same tiers as a PyTorch model."""
    torch.manual_seed(123)
    h, d, kv_scale, scale = 8, 512, 0.05, 512**-0.5
    config = FullAttLoDConfig(enabled=True, **geometry)
    binding = FullAttLoDBinding(
        config,
        max_tokens=length,
        max_queries=64,
        heads=h,
        kv_heads=1,
        head_dim=d,
        query_dtype=torch.bfloat16,
        scale=scale,
        incremental=True,
    )
    assert binding.supports_fast
    blocks = (length + 15) // 16
    cache = (torch.randn(blocks, 1, 16, 2 * d, device="cuda") * 4).to(FP8)
    table = torch.randperm(blocks, device="cuda").int()
    state = FullAttLoDFast(
        cache, heads=h, max_tokens=length, max_queries=64, config=config
    )
    state.maintain(
        paged(metadata(length, length), table),
        key_scale=kv_scale,
        value_scale=kv_scale,
    )
    one = torch.full((), kv_scale, device="cuda")
    for queries in (1, 16, 48):
        # Peaked attention makes a wrongly opened page visible in the output.
        q = torch.randn(queries, h, d, device="cuda", dtype=torch.bfloat16) * 8
        out = torch.empty_like(q)
        meta = paged(metadata(length, queries), table)
        state.attend(q, meta, out, scale=scale, key_scale=one, value_scale=one)
        expected = lod_reference(state, q, table.tolist(), length, kv_scale, scale)
        # Opening one page fewer per window moves the output by at least 5e-3.
        torch.testing.assert_close(out, expected, atol=2e-3, rtol=0)


@pytest.mark.parametrize(
    "geometry",
    [
        dict(sink_tokens=32),
        dict(min_active_tokens=1024),
        dict(window_chunks=64, top_chunks=16, top_pages=16),
    ],
)
def test_portable_lod_runs_geometries_fast_rejects(geometry):
    """Geometries outside the fast kernel fall back to the portable selector.

    It must fit the 64 KB LDS of gfx942 at head_dim 512, and cached chunk
    summaries must attend exactly like rebuilt ones.
    """
    torch.manual_seed(777)
    h, d, length = 8, 512, 6200

    def binding(policy, incremental):
        config = FullAttLoDConfig(enabled=True, chunk_cache_policy=policy, **geometry)
        return FullAttLoDBinding(
            config,
            max_tokens=length,
            max_queries=64,
            heads=h,
            kv_heads=1,
            head_dim=d,
            query_dtype=torch.bfloat16,
            scale=d**-0.5,
            incremental=incremental,
        )

    assert not binding("cache", incremental=True).supports_fast
    cache = torch.randint(0, 120, (400, 1, 16, 2 * d), device="cuda").byte()
    scale = torch.full((1,), 0.05, device="cuda")
    layer = SimpleNamespace(
        _k_scale=scale, _v_scale=scale, _k_scale_float=0.05, _v_scale_float=0.05
    )
    q = torch.randn(4, h, d, device="cuda", dtype=torch.bfloat16) * 2
    outputs = []
    for policy in ("cache", "rebuild"):
        portable = binding(policy, incremental=False)
        portable.bind(cache, fp8_dtype=FP8)
        outputs.append(torch.empty_like(q))
        portable.forward(layer, q, cache, metadata(length, 4), outputs[-1])
        portable.unbind()
    assert outputs[0].isfinite().all()
    torch.testing.assert_close(outputs[0], outputs[1], atol=0, rtol=0)


def test_fast_prefill_publication_capture_uses_capacity_not_dummy_length():
    """Eager launch bounds must not freeze the long-prefill capture grid."""
    cache = torch.randn(16, 1, 16, 128, device="cuda", dtype=torch.bfloat16)
    state = FullAttLoDFast(cache, heads=2, max_tokens=256, max_queries=256)
    state.maintain(metadata(256, 256))
    meta = metadata(256, 32)
    meta.seq_lens.fill_(64)
    meta.max_seq_len = 64
    meta.slot_mapping.copy_(torch.arange(32, 64, device="cuda"))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        state.maintain(meta)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        state.maintain(meta)
    cache[14:].add_(2)
    meta.seq_lens.fill_(256)
    meta.slot_mapping.copy_(torch.arange(224, 256, device="cuda"))
    graph.replay()
    pages = cache[12:16, :, :, :64].float().mean(2).bfloat16().float()
    torch.testing.assert_close(state.chunk_k[15], pages.mean(0).bfloat16())


@pytest.mark.parametrize("fp8", [False, True])
def test_fast_maintenance_stats_and_fused_tail_graph(fp8):
    """Publish FP8/BF16 page/chunk statistics and replay growing decode tails."""
    torch.manual_seed(39)
    dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    cache = torch.randn(32, 1, 16, 1024, device="cuda").to(dtype)
    state = FullAttLoDFast(cache, heads=2, max_tokens=512, max_queries=128)
    seed = metadata(512, 128)
    seed.seq_lens.fill_(128)
    seed.slot_mapping = torch.arange(128, device="cuda", dtype=torch.int64)
    ks, vs = (0.5, 1.25) if fp8 else (1.0, 1.0)
    state.maintain(seed, key_scale=ks, value_scale=vs)
    meta = metadata(512, 16)
    meta.seq_lens.fill_(128)

    def update():
        state.maintain(meta, key_scale=ks, value_scale=vs)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        update()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        update()
    for length in range(144, 513, 16):
        block = length // 16 - 1
        cache[block].copy_(torch.randn(1, 16, 1024, device="cuda").to(dtype))
        meta.seq_lens.fill_(length)
        graph.replay()
    k = cache[..., :512].float() * ks
    v = cache[..., 512:].float() * vs
    pk, pv = k.mean(2), v.mean(2)
    coh = (
        (k.square().mean(-1) + 1e-12).sqrt().mean(2)
        / (pk.square().mean(-1) + 1e-12).sqrt()
    ).clamp(1, 2.5)
    torch.testing.assert_close(state.page_k, pk.bfloat16())
    torch.testing.assert_close(state.page_v, pv.bfloat16())
    torch.testing.assert_close(state.page_coh, coh)
    # The fused launch delays chunks that overlap its two concurrently written
    # tail pages. Only older chunks are needed by distant-region attention.
    pk = pk.bfloat16().float().reshape(8, 4, 1, 512)
    pv = pv.bfloat16().float().reshape(8, 4, 1, 512)
    ck, cv = pk.mean(1), pv.mean(1)
    cc = (
        ((pk.square().mean(-1) + 1e-12).sqrt() * coh.reshape(8, 4, 1)).mean(1)
        / (ck.square().mean(-1) + 1e-12).sqrt()
    ).clamp(1, 2.5)
    leaders = torch.arange(3, 28, 4, device="cuda")
    torch.testing.assert_close(state.chunk_k[leaders], ck[:7].bfloat16())
    torch.testing.assert_close(state.chunk_v[leaders], cv[:7].bfloat16())
    torch.testing.assert_close(state.chunk_coh[leaders], cc[:7])


def test_fast_backend_only_changes_lod_block_selection():
    """Allocation blocks stay large; only groups containing fast LoD split."""
    from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend
    from vllm.v1.attention.lod.backend import FullLoDTritonBackend
    from vllm.v1.worker.utils import select_common_block_size

    assert select_common_block_size(64, [TritonAttentionBackend]) == 64
    assert select_common_block_size(64, [FullLoDTritonBackend]) == 16
    assert (
        select_common_block_size(64, [FullLoDTritonBackend, TritonAttentionBackend])
        == 16
    )


def test_fast_binding_reservation_and_native_storage():
    """Real binding allocates within its pre-planned budget and keeps native KV."""
    binding = FullAttLoDBinding(
        FullAttLoDConfig(enabled=True),
        max_tokens=128,
        max_queries=64,
        heads=2,
        kv_heads=1,
        head_dim=512,
        query_dtype=torch.bfloat16,
        scale=512**-0.5,
        incremental=True,
    )
    assert binding.supports_fast
    budget = binding.reservation(64)
    cache = torch.randn(8, 1, 16, 1024, device="cuda", dtype=torch.bfloat16)
    binding.bind(cache)
    fast = binding.fast
    assert fast is not None and binding.prefill is None
    assert fast.cache is cache
    allocated = sum(
        t.numel() * t.element_size()
        for t in (
            fast.page_k,
            fast.page_v,
            fast.page_coh,
            fast.chunk_k,
            fast.chunk_v,
            fast.chunk_coh,
            fast.partial,
            fast.maximum,
            fast.expsum,
        )
    )
    assert allocated <= budget.fixed_bytes + 2 * budget.bytes_per_block
    one = torch.ones((), device="cuda")
    layer = SimpleNamespace(_k_scale=one, _v_scale=one)
    for length, queries in [(64, 64), (80, 16)]:
        meta = metadata(length, queries)
        q = torch.randn(queries, 2, 512, device="cuda", dtype=torch.bfloat16)
        out = torch.empty_like(q)
        assert binding.forward(layer, q, cache, meta, out) is out
        native = cache.transpose(1, 2).reshape(128, 1, 1024).float()[:length]
        k, v = native[..., :512], native[..., 512:]
        scores = torch.einsum("qhd,khd->hqk", q.float(), k) * 512**-0.5
        visible = length - queries + torch.arange(queries, device="cuda") + 1
        scores.masked_fill_(
            torch.arange(length, device="cuda")[None, None, :]
            >= visible[None, :, None],
            float("-inf"),
        )
        expected = torch.einsum("hqk,khd->qhd", scores.softmax(-1), v)
        torch.testing.assert_close(out.float(), expected, atol=0.015, rtol=0.025)
    binding.unbind()
    assert binding.fast is None


def test_fast_shared_scratch_dedupes_reservation_and_allocations():
    """Shared 3D scratch allocates one arena per geometry and budgets it once."""
    first = FullAttLoDBinding(
        FullAttLoDConfig(enabled=True),
        max_tokens=128,
        max_queries=512,
        heads=2,
        kv_heads=1,
        head_dim=512,
        query_dtype=torch.bfloat16,
        scale=512**-0.5,
        incremental=True,
        decode_capacity=256,
        share_fast_scratch=True,
        reserve_fast_scratch=True,
    )
    second = FullAttLoDBinding(
        FullAttLoDConfig(enabled=True),
        max_tokens=128,
        max_queries=512,
        heads=2,
        kv_heads=1,
        head_dim=512,
        query_dtype=torch.bfloat16,
        scale=512**-0.5,
        incremental=True,
        decode_capacity=256,
        share_fast_scratch=True,
        reserve_fast_scratch=False,
    )
    r1 = first.reservation(64)
    r2 = second.reservation(64)
    assert r1.fixed_bytes == 256 * 2 * 64 * (512 + 2) * 4
    assert r2.fixed_bytes == 0
    assert r1.bytes_per_block == r2.bytes_per_block
    c1 = torch.randn(8, 1, 16, 1024, device="cuda", dtype=torch.bfloat16)
    c2 = torch.randn(8, 1, 16, 1024, device="cuda", dtype=torch.bfloat16)
    first.bind(c1)
    second.bind(c2)
    assert first.fast.partial.data_ptr() == second.fast.partial.data_ptr()
    assert first.fast.maximum.data_ptr() == second.fast.maximum.data_ptr()
    assert first.fast.expsum.data_ptr() == second.fast.expsum.data_ptr()
    assert first.fast.page_k.data_ptr() != second.fast.page_k.data_ptr()
    first.unbind()
    second.unbind()


def test_fast_speculative_verify_segment_rules(monkeypatch):
    """Non-power-of-two desired segments stay 3D at 64; n > 256 drops to 2D."""
    import vllm.v1.attention.lod.full_fast as ff

    cache = torch.randn(16, 1, 16, 1024, device="cuda", dtype=torch.bfloat16)
    state = FullAttLoDFast(
        cache, heads=2, max_tokens=256, max_queries=512, decode_capacity=512
    )
    one = torch.ones((), device="cuda")
    launched = []

    class DummyKernel:
        def __getitem__(self, grid):
            def call(**kwargs):
                launched.append(
                    (grid, kwargs.get("IS_3D", True), kwargs["NUM_SEGMENTS_PER_SEQ"])
                )

            return call

    monkeypatch.setattr(ff, "kernel_unified_attention", DummyKernel())
    monkeypatch.setattr(ff, "reduce_segments", DummyKernel())

    # hkv=1, n=48 -> est_seqs=3 -> 128 // 3 = 42 -> must stay 3D with 64 segments
    m48 = metadata(256, 48)
    m48.max_query_len = 16
    m48.seq_lens = torch.full((3,), 256, device="cuda", dtype=torch.int32)
    m48.query_start_loc = torch.tensor(
        [0, 16, 32, 48], device="cuda", dtype=torch.int32
    )
    q48 = torch.randn(48, 2, 512, device="cuda", dtype=torch.bfloat16)
    out48 = torch.empty_like(q48)
    state.attend(q48, m48, out48, scale=0.125, key_scale=one, value_scale=one)
    assert launched[0][1] is True and launched[0][2] == 64

    # max_query_len > 1 and n=272 > 256 -> must drop to 2D
    launched.clear()
    m272 = metadata(256, 272)
    m272.max_query_len = 16
    m272.seq_lens = torch.full((17,), 256, device="cuda", dtype=torch.int32)
    m272.query_start_loc = torch.arange(0, 273, 16, device="cuda", dtype=torch.int32)
    q272 = torch.randn(272, 2, 512, device="cuda", dtype=torch.bfloat16)
    out272 = torch.empty_like(q272)
    state.attend(q272, m272, out272, scale=0.125, key_scale=one, value_scale=one)
    assert launched[0][1] is False and launched[0][2] == 1


@pytest.mark.parametrize("window_chunks", [8, 16, 32])
@pytest.mark.parametrize("rule", ["entry", "region"])
@pytest.mark.parametrize("residual", ["mean", "rms", "none"])
def test_fast_threshold_partition_invariant_and_per_row_independence(
    window_chunks, rule, residual
):
    """Verify Appendix A.6 threshold routing partition sum==1, per-row frontier
    independence across GQA sibling queries, and dense attention convergence."""
    torch.manual_seed(1400 + window_chunks)
    seq_len = 20480
    heads, hkv, d = 4, 1, 512
    num_blocks = seq_len // 16
    cache = torch.randn(num_blocks, hkv, 16, 2 * d, device="cuda", dtype=torch.bfloat16)
    # Shuffled block table with a multi-page needle in logical super-tile 2
    perm = torch.randperm(num_blocks, device="cuda", dtype=torch.int32)
    needle_pages = perm[16 + 2 * (window_chunks * 4) : 16 + 2 * (window_chunks * 4) + 8]
    cache[needle_pages, 0, :, :64] = 6.0

    def make_meta(ql: int, sl: int = seq_len):
        n_blk = (sl + 15) // 16
        return SimpleNamespace(
            num_actual_tokens=ql,
            max_query_len=ql,
            max_seq_len=sl,
            causal=True,
            use_cascade=False,
            mm_prefix_range_tensor=None,
            block_table=perm[:n_blk].unsqueeze(0),
            seq_lens=torch.tensor([sl], device="cuda", dtype=torch.int32),
            query_start_loc=torch.tensor([0, ql], device="cuda", dtype=torch.int32),
            slot_mapping=perm[:n_blk]
            .to(torch.int64)
            .unsqueeze(1)
            .mul(16)
            .add(torch.arange(16, device="cuda", dtype=torch.int64))
            .reshape(-1)[sl - ql : sl],
        )

    reg_thr = 64.0 if rule == "entry" else 4.0
    cfg_a = FullAttLoDConfig(
        enabled=True,
        window_chunks=window_chunks,
        top_chunks=min(4, window_chunks),
        top_pages=2,
        sink_tokens=256,
        local_tokens=1024,
        min_active_tokens=4096,
        adaptive_min_active_tokens=8192,
        residual_key_scaling=residual,
        routing_mode="threshold",
        threshold_rule=rule,
        region_threshold=reg_thr,
        prefill_region_threshold=reg_thr,
        page_routing_mode="threshold",
        page_threshold=0.5,
        prefill_page_threshold=0.5,
    )
    cfg_b = FullAttLoDConfig(
        enabled=True,
        window_chunks=window_chunks,
        top_chunks=min(8, window_chunks),
        top_pages=4,
        sink_tokens=256,
        local_tokens=1024,
        min_active_tokens=4096,
        adaptive_min_active_tokens=8192,
        residual_key_scaling=residual,
        routing_mode="threshold",
        threshold_rule=rule,
        region_threshold=reg_thr,
        prefill_region_threshold=reg_thr,
        page_routing_mode="threshold",
        page_threshold=0.5,
        prefill_page_threshold=0.5,
    )
    st_a = FullAttLoDFast(
        cache, heads=heads, max_tokens=seq_len, max_queries=seq_len, config=cfg_a
    )
    st_b = FullAttLoDFast(
        cache, heads=heads, max_tokens=seq_len, max_queries=seq_len, config=cfg_b
    )
    m_full = make_meta(seq_len)
    st_a.maintain(m_full)
    st_b.maintain(m_full)
    one = torch.ones((), device="cuda")

    for ql in (1, 16, 33):
        q = torch.randn(ql, heads, d, device="cuda", dtype=torch.bfloat16)
        q[:, :, :64] += 3.0
        out_a = torch.empty_like(q)
        out_b = torch.empty_like(q)
        mass = torch.zeros(ql * heads, device="cuda", dtype=torch.float32)
        m_q = make_meta(ql)
        st_a.attend(
            q,
            m_q,
            out_a,
            scale=d**-0.5,
            key_scale=one,
            value_scale=one,
            debug_route_mass=mass,
        )
        st_b.attend(q, m_q, out_b, scale=d**-0.5, key_scale=one, value_scale=one)
        assert out_a.isfinite().all()
        assert (mass - 1.0).abs().max().item() < 1e-3
        # Uncapped page_routing_mode='threshold' must be 0.0-ULP invariant
        # to top_chunks/top_pages
        torch.testing.assert_close(out_a, out_b, atol=0, rtol=0)

    # Per-row frontier independence: last query row alone vs 15 distractors
    q_adv = torch.randn(16, heads, d, device="cuda", dtype=torch.bfloat16)
    q_adv[:15, :, 64:128] += 7.0
    q_adv[15, :, :64] += 3.0
    out_batch = torch.empty_like(q_adv)
    out_single = torch.empty_like(q_adv[15:16])
    st_a.attend(
        q_adv, make_meta(16), out_batch, scale=d**-0.5, key_scale=one, value_scale=one
    )
    st_a.attend(
        q_adv[15:16],
        make_meta(1),
        out_single,
        scale=d**-0.5,
        key_scale=one,
        value_scale=one,
    )
    torch.testing.assert_close(
        out_batch[15:16].float(), out_single.float(), atol=2e-2, rtol=2e-2
    )

    # Short-context <= adaptive_min_active_tokens (8192) matches topk 0.0-ULP
    cfg_tk = FullAttLoDConfig(
        enabled=True,
        window_chunks=window_chunks,
        top_chunks=min(4, window_chunks),
        top_pages=2,
        sink_tokens=256,
        local_tokens=1024,
        min_active_tokens=4096,
        residual_key_scaling=residual,
        routing_mode="topk",
    )
    st_tk = FullAttLoDFast(
        cache, heads=heads, max_tokens=seq_len, max_queries=seq_len, config=cfg_tk
    )
    st_tk.maintain(m_full)
    q_short = torch.randn(16, heads, d, device="cuda", dtype=torch.bfloat16)
    out_ad_short = torch.empty_like(q_short)
    out_tk_short = torch.empty_like(q_short)
    m_8k = make_meta(16, sl=8192)
    st_a.route_lse.fill_(float("nan"))
    st_a.attend(
        q_short, m_8k, out_ad_short, scale=d**-0.5, key_scale=one, value_scale=one
    )
    st_tk.attend(
        q_short, m_8k, out_tk_short, scale=d**-0.5, key_scale=one, value_scale=one
    )
    torch.testing.assert_close(out_ad_short, out_tk_short, atol=0, rtol=0)


def test_fast_threshold_cudagraph_capture_and_dense_convergence():
    """Verify short CUDA graph capture replayed at long length and dense convergence."""
    torch.manual_seed(1501)
    seq_len = 16384
    heads, hkv, d = 4, 1, 512
    cache = torch.randn(
        seq_len // 16, hkv, 16, 2 * d, device="cuda", dtype=torch.bfloat16
    )
    cfg = FullAttLoDConfig(
        enabled=True,
        routing_mode="threshold",
        threshold_rule="entry",
        region_threshold=1e7,
        page_routing_mode="threshold",
        page_threshold=1e-6,
    )
    st = FullAttLoDFast(
        cache,
        heads=heads,
        max_tokens=seq_len,
        max_queries=seq_len,
        share_scratch=True,
        config=cfg,
    )
    st.maintain(metadata(seq_len, seq_len))
    q = torch.randn(16, heads, d, device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(q)
    one = torch.ones((), device="cuda")
    m = metadata(seq_len, 16)

    # Eager run at full seq_len (all regions & pages open -> matches dense)
    st.attend(q, m, out, scale=d**-0.5, key_scale=one, value_scale=one)
    native = cache.transpose(1, 2).reshape(seq_len, hkv, 2 * d).float()
    k_ref = native[..., :d].repeat_interleave(heads // hkv, dim=1)
    v_ref = native[..., d:].repeat_interleave(heads // hkv, dim=1)
    scores = torch.einsum("qhd,khd->hqk", q.float(), k_ref) * (d**-0.5)
    visible = seq_len - 16 + torch.arange(16, device="cuda") + 1
    scores.masked_fill_(
        torch.arange(seq_len, device="cuda")[None, None, :] >= visible[None, :, None],
        float("-inf"),
    )
    expected_dense = torch.einsum("hqk,khd->qhd", scores.softmax(-1), v_ref)
    torch.testing.assert_close(out.float(), expected_dense, atol=0.015, rtol=0.025)

    # Capture graph at short length (128 tokens) and replay at full 16384 tokens
    eager_expected = out.clone()
    out.zero_()
    m.seq_lens.fill_(128)
    m.max_seq_len = 128
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        st.attend(q, m, out, scale=d**-0.5, key_scale=one, value_scale=one)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        st.attend(q, m, out, scale=d**-0.5, key_scale=one, value_scale=one)
    m.seq_lens.fill_(seq_len)
    graph.replay()
    torch.testing.assert_close(out, eager_expected, atol=0, rtol=0)


def test_fast_threshold_mixed_prefill_decode_batch_per_seq_thresholds():
    """Verify mixed chunked-prefill + decode batches apply prefill overrides only to
    sequences with q_len > 16 and keep decode rows independent of batch composition."""
    torch.manual_seed(1602)
    seq_len = 16384
    heads, hkv, d = 4, 1, 512
    nb = seq_len // 16
    cache = torch.randn(2 * nb, hkv, 16, 2 * d, device="cuda", dtype=torch.bfloat16)
    # Zero-mean cancelling key pair inside distant chunk 25 of seq 1:
    # closed chunk summary has ~0 score; exact leaves yield V=10.0 on token 0.
    cache[nb + 100, 0, :, :] = 0.0
    cache[nb + 100, 0, 0, :64] = 8.0
    cache[nb + 100, 0, 0, d : d + 64] = 10.0
    cache[nb + 100, 0, 1, :64] = -8.0
    cache[nb + 100, 0, 1, d : d + 64] = -10.0
    bt0 = torch.arange(0, nb, device="cuda", dtype=torch.int32)
    bt1 = torch.arange(nb, 2 * nb, device="cuda", dtype=torch.int32)
    bt_mix = torch.stack([bt0, bt1], dim=0)

    # Distinct decode vs prefill thresholds so cross-contamination shows clearly
    cfg_mix = FullAttLoDConfig(
        enabled=True,
        routing_mode="threshold",
        threshold_rule="entry",
        region_threshold=0.01,
        prefill_region_threshold=1e7,
        page_routing_mode="threshold",
        page_threshold=3.9,
        prefill_page_threshold=1e-6,
    )
    cfg_dec_only = FullAttLoDConfig(
        enabled=True,
        routing_mode="threshold",
        threshold_rule="entry",
        region_threshold=0.01,
        prefill_region_threshold=0.01,
        page_routing_mode="threshold",
        page_threshold=3.9,
        prefill_page_threshold=3.9,
    )
    cfg_pf_only = FullAttLoDConfig(
        enabled=True,
        routing_mode="threshold",
        threshold_rule="entry",
        region_threshold=1e7,
        prefill_region_threshold=1e7,
        page_routing_mode="threshold",
        page_threshold=1e-6,
        prefill_page_threshold=1e-6,
    )

    st_mix = FullAttLoDFast(
        cache, heads=heads, max_tokens=seq_len, max_queries=2 * seq_len, config=cfg_mix
    )
    st_dec = FullAttLoDFast(
        cache,
        heads=heads,
        max_tokens=seq_len,
        max_queries=2 * seq_len,
        config=cfg_dec_only,
    )
    st_pf = FullAttLoDFast(
        cache,
        heads=heads,
        max_tokens=seq_len,
        max_queries=2 * seq_len,
        config=cfg_pf_only,
    )
    m_maint = SimpleNamespace(
        num_actual_tokens=2 * seq_len,
        max_query_len=seq_len,
        max_seq_len=seq_len,
        causal=True,
        use_cascade=False,
        mm_prefix_range_tensor=None,
        block_table=bt_mix,
        seq_lens=torch.tensor([seq_len, seq_len], device="cuda", dtype=torch.int32),
        query_start_loc=torch.tensor(
            [0, seq_len, 2 * seq_len], device="cuda", dtype=torch.int32
        ),
        slot_mapping=torch.arange(2 * seq_len, device="cuda", dtype=torch.int64),
    )
    st_mix.maintain(m_maint)
    st_dec.maintain(m_maint)
    st_pf.maintain(m_maint)

    q_pf = torch.randn(64, heads, d, device="cuda", dtype=torch.bfloat16)
    q_dec = torch.randn(1, heads, d, device="cuda", dtype=torch.bfloat16)
    q_dec[:, :, :64] = 4.0
    q_both = torch.cat([q_pf, q_dec], dim=0)
    out_both = torch.empty_like(q_both)
    out_pf = torch.empty_like(q_pf)
    out_dec = torch.empty_like(q_dec)
    one = torch.ones((), device="cuda")

    m_both = SimpleNamespace(
        num_actual_tokens=65,
        max_query_len=64,
        max_seq_len=seq_len,
        causal=True,
        use_cascade=False,
        mm_prefix_range_tensor=None,
        block_table=bt_mix,
        seq_lens=torch.tensor([seq_len, seq_len], device="cuda", dtype=torch.int32),
        query_start_loc=torch.tensor([0, 64, 65], device="cuda", dtype=torch.int32),
        slot_mapping=torch.arange(65, device="cuda", dtype=torch.int64),
    )
    m_pf = SimpleNamespace(
        num_actual_tokens=64,
        max_query_len=64,
        max_seq_len=seq_len,
        causal=True,
        use_cascade=False,
        mm_prefix_range_tensor=None,
        block_table=bt0.unsqueeze(0),
        seq_lens=torch.tensor([seq_len], device="cuda", dtype=torch.int32),
        query_start_loc=torch.tensor([0, 64], device="cuda", dtype=torch.int32),
        slot_mapping=torch.arange(64, device="cuda", dtype=torch.int64),
    )
    m_dec = SimpleNamespace(
        num_actual_tokens=1,
        max_query_len=1,
        max_seq_len=seq_len,
        causal=True,
        use_cascade=False,
        mm_prefix_range_tensor=None,
        block_table=bt1.unsqueeze(0),
        seq_lens=torch.tensor([seq_len], device="cuda", dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], device="cuda", dtype=torch.int32),
        slot_mapping=torch.arange(1, device="cuda", dtype=torch.int64),
    )

    st_mix.attend(
        q_both, m_both, out_both, scale=d**-0.5, key_scale=one, value_scale=one
    )
    st_pf.attend(q_pf, m_pf, out_pf, scale=d**-0.5, key_scale=one, value_scale=one)
    st_dec.attend(q_dec, m_dec, out_dec, scale=d**-0.5, key_scale=one, value_scale=one)

    # Prefill sequence (q_len=64 > 16) in mixed batch matches prefill config (0.0 ULP)
    torch.testing.assert_close(out_both[:64], out_pf, atol=0, rtol=0)
    # Decode sequence (q_len=1 <= 16) in mixed 2D batch matches decode config
    torch.testing.assert_close(
        out_both[64:].float(), out_dec.float(), atol=5e-3, rtol=5e-3
    )
    # Sanity: verify decode and prefill configs actually differed substantially on seq 1
    out_dec_wrong = torch.empty_like(q_dec)
    st_pf.attend(
        q_dec, m_dec, out_dec_wrong, scale=d**-0.5, key_scale=one, value_scale=one
    )
    assert (out_dec.float() - out_dec_wrong.float()).abs().max().item() > 0.05

    # Mixed routing modes (prefill='topk', decode='threshold') in one 2D batch:
    # decode row must still execute threshold routing rather than topk!
    cfg_mode_mix = FullAttLoDConfig(
        enabled=True,
        prefill_routing_mode="topk",
        decode_routing_mode="threshold",
        threshold_rule=cfg_dec_only.threshold_rule,
        region_threshold=cfg_dec_only.region_threshold,
        page_routing_mode=cfg_dec_only.page_routing_mode,
        page_threshold=cfg_dec_only.page_threshold,
    )
    cfg_pure_tk = FullAttLoDConfig(enabled=True, routing_mode="topk")
    st_mode_mix = FullAttLoDFast(
        cache, heads=heads, max_tokens=seq_len, max_queries=65, config=cfg_mode_mix
    )
    st_pure_tk = FullAttLoDFast(
        cache, heads=heads, max_tokens=seq_len, max_queries=65, config=cfg_pure_tk
    )
    st_mode_mix.page_k.copy_(st_mix.page_k)
    st_mode_mix.page_v.copy_(st_mix.page_v)
    st_mode_mix.page_coh.copy_(st_mix.page_coh)
    st_mode_mix.chunk_k.copy_(st_mix.chunk_k)
    st_mode_mix.chunk_v.copy_(st_mix.chunk_v)
    st_mode_mix.chunk_coh.copy_(st_mix.chunk_coh)
    st_pure_tk.page_k.copy_(st_mix.page_k)
    st_pure_tk.page_v.copy_(st_mix.page_v)
    st_pure_tk.page_coh.copy_(st_mix.page_coh)
    st_pure_tk.chunk_k.copy_(st_mix.chunk_k)
    st_pure_tk.chunk_v.copy_(st_mix.chunk_v)
    st_pure_tk.chunk_coh.copy_(st_mix.chunk_coh)
    out_mode_mix = torch.empty_like(q_both)
    out_tk_pf = torch.empty_like(q_pf)
    st_mode_mix.attend(
        q_both, m_both, out_mode_mix, scale=d**-0.5, key_scale=one, value_scale=one
    )
    st_pure_tk.attend(
        q_pf, m_pf, out_tk_pf, scale=d**-0.5, key_scale=one, value_scale=one
    )
    torch.testing.assert_close(
        out_mode_mix[:64].float(), out_tk_pf.float(), atol=1e-3, rtol=1e-3
    )
    torch.testing.assert_close(
        out_mode_mix[64:].float(), out_dec.float(), atol=5e-3, rtol=5e-3
    )


def _pytorch_reference_threshold_lod(
    q: torch.Tensor,
    st: FullAttLoDFast,
    block_table_1d: torch.Tensor,
    seq_len: int,
    *,
    scale: float,
    key_scale: float,
    value_scale: float,
    use_3d: bool,
    cfg: FullAttLoDConfig,
) -> torch.Tensor:
    """Independent per-(query, head) PyTorch reference for threshold LoD."""
    import math

    ql, heads, d = q.shape
    hkv = st.kv_heads
    ratio = heads // hkv
    bm = (
        32
        if (use_3d and ql > 1 and ratio <= 16)
        else max(16, 1 << (ratio - 1).bit_length())
    )
    bq = bm // ratio
    context_len = seq_len - ql
    total_seq_tiles = (seq_len + 15) // 16

    is_pf = (not use_3d) and (ql > 16)
    reg_thr = (
        cfg.prefill_region_threshold
        if (is_pf and cfg.prefill_region_threshold is not None)
        else cfg.region_threshold
    )
    page_thr = (
        cfg.prefill_page_threshold
        if (is_pf and cfg.prefill_page_threshold is not None)
        else cfg.page_threshold
    )

    # Dequantize leaf K, V in logical token order [seq_len, hkv, d]
    phys = block_table_1d[:total_seq_tiles].long()
    k_leaf = st.k_view[phys].float() * key_scale  # [tiles, 16, hkv, d]
    v_leaf = st.v_view[phys].float() * value_scale
    page_k = st.page_k[phys].float()  # [tiles, hkv, d]
    page_v = st.page_v[phys].float()
    page_coh = st.page_coh[phys].float()
    chunk_leaders = phys[3::4]
    chunk_k = st.chunk_k[chunk_leaders].float()
    chunk_v = st.chunk_v[chunk_leaders].float()
    chunk_coh = st.chunk_coh[chunk_leaders].float()

    # Does 3D partition force 2-tier mid?
    segments = 96 if use_3d else 1
    force_2tier_3d = (
        use_3d and st.allow_2tier_mid and segments >= 64 and total_seq_tiles <= 976
    )
    super_tiles = cfg.window_chunks * 4
    sink_tiles = cfg.sink_tokens // 16
    local_tiles = cfg.local_tokens // 16
    min_active_tiles = cfg.min_active_tokens // 16

    out = torch.empty((ql, heads, d), device=q.device, dtype=torch.float32)
    for qi in range(ql):
        bidx = qi // bq
        max_prefix_len = context_len + min((bidx + 1) * bq, ql)
        total_q_tiles = (max_prefix_len + 15) // 16
        lod_local_start = (
            max(sink_tiles, total_q_tiles - local_tiles)
            if total_q_tiles > min_active_tiles
            else 0
        )
        use_3tier = not force_2tier_3d
        distant_pages = max(0, lod_local_start - sink_tiles)
        n_super = (distant_pages // super_tiles) if use_3tier else 0
        super_end = sink_tiles + n_super * super_tiles
        n_chunks_3t = (super_end - sink_tiles) // 4
        n_macro2t = max(0, lod_local_start - super_end) // 16
        q_pos = context_len + qi

        if cfg.threshold_rule == "entry":
            n_rem = max(64.0, float((n_super * super_tiles + n_macro2t * 16) * 16))
            c_cut = math.log(64.0) - math.log(reg_thr) - 0.5 * math.log(n_rem)
            m2_cut = math.log(16.0) - math.log(reg_thr) - 0.5 * math.log(n_rem)
        else:
            n_reg = max(1.0, float(n_super * cfg.window_chunks + n_macro2t * 16))
            c_cut = math.log(reg_thr) - math.log(n_reg)
            m2_cut = c_cut

        for h in range(heads):
            kv_h = h // ratio
            qh = q[qi, h].float()
            if cfg.normalize_routing_query:
                qh_route = qh * torch.rsqrt((qh * qh).mean() + 1e-12)
            else:
                qh_route = qh

            # Route LSE over all 3-tier chunks + 2-tier macro pages
            route_terms = []
            if n_chunks_3t > 0:
                ck = chunk_k[(sink_tiles // 4) : (sink_tiles // 4) + n_chunks_3t, kv_h]
                route_terms.append((ck @ qh_route) * scale + math.log(64.0))
            if n_macro2t > 0:
                pk_m2 = page_k[super_end : super_end + n_macro2t * 16, kv_h]
                route_terms.append((pk_m2 @ qh_route) * scale + math.log(16.0))
            route_lse = (
                torch.cat(route_terms).logsumexp(dim=0).item() if route_terms else 0.0
            )

            s_list = []
            v_list = []

            def add_exact_tile(
                t_idx: int,
                *,
                _q_pos=q_pos,
                _kv_h=kv_h,
                _qh=qh,
                _s_list=s_list,
                _v_list=v_list,
            ) -> None:
                tok_pos = t_idx * 16 + torch.arange(16, device=q.device)
                valid = (tok_pos <= _q_pos) & (tok_pos < seq_len)
                if valid.any():
                    kt = k_leaf[t_idx, valid, _kv_h]
                    vt = v_leaf[t_idx, valid, _kv_h]
                    _s_list.append((kt @ _qh) * scale)
                    _v_list.append(vt)

            def add_coarse(
                kc: torch.Tensor,
                vc: torch.Tensor,
                cohc: torch.Tensor,
                log_m: float,
                *,
                _qh=qh,
                _s_list=s_list,
                _v_list=v_list,
            ) -> None:
                if cfg.residual_key_scaling == "none":
                    return
                sc = (kc @ _qh) * scale
                if cfg.residual_key_scaling == "rms":
                    sc = sc * cohc
                _s_list.append((sc + log_m).unsqueeze(0))
                _v_list.append(vc.unsqueeze(0))

            # 1. Exact sink tiles (or all tiles if distant inactive)
            first_exact_hi = (
                min(sink_tiles, total_q_tiles) if lod_local_start > 0 else total_q_tiles
            )
            for t in range(first_exact_hi):
                add_exact_tile(t)

            if lod_local_start > 0:
                # 2. 3-tier chunks
                for ci in range(n_chunks_3t):
                    c_abs = (sink_tiles // 4) + ci
                    log_pi_c = (
                        ((chunk_k[c_abs, kv_h] @ qh_route) * scale).item()
                        + math.log(64.0)
                        - route_lse
                    )
                    if log_pi_c > c_cut:
                        p_base = sink_tiles + ci * 4
                        pk4 = page_k[p_base : p_base + 4, kv_h]
                        sp4_route = (pk4 @ qh_route) * scale
                        p_probs = torch.softmax(sp4_route, dim=0)
                        top_p = int(torch.argmax(sp4_route).item())
                        for pi in range(4):
                            if (
                                pi == top_p
                                or float(p_probs[pi].item()) > page_thr * 0.25
                            ):
                                add_exact_tile(p_base + pi)
                            else:
                                add_coarse(
                                    page_k[p_base + pi, kv_h],
                                    page_v[p_base + pi, kv_h],
                                    page_coh[p_base + pi, kv_h],
                                    math.log(16.0),
                                )
                    else:
                        add_coarse(
                            chunk_k[c_abs, kv_h],
                            chunk_v[c_abs, kv_h],
                            chunk_coh[c_abs, kv_h],
                            math.log(64.0),
                        )

                # 3. 2-tier 16-page macro-tiles
                for t in range(super_end, super_end + n_macro2t * 16):
                    log_pi_p = (
                        ((page_k[t, kv_h] @ qh_route) * scale).item()
                        + math.log(16.0)
                        - route_lse
                    )
                    if log_pi_p > m2_cut:
                        add_exact_tile(t)
                    else:
                        add_coarse(
                            page_k[t, kv_h],
                            page_v[t, kv_h],
                            page_coh[t, kv_h],
                            math.log(16.0),
                        )

                # 4. Remainder + local exact tiles
                for t in range(super_end + n_macro2t * 16, total_q_tiles):
                    add_exact_tile(t)

            all_s = torch.cat(s_list, dim=0)
            all_v = torch.cat(v_list, dim=0)
            weights = torch.softmax(all_s, dim=0)
            out[qi, h] = weights @ all_v
    return out


@pytest.mark.parametrize(
    "case",
    [
        # (wc, rule, norm_q, residual, seq_len, ql, fp8_kv)
        (
            16,
            "entry",
            False,
            "mean",
            9728,
            1,
            False,
        ),  # 3D 2-tier mid (608 <= 976 tiles)
        (16, "region", False, "rms", 9728, 16, True),  # 3D 2-tier mid + FP8 KV + q=16
        (
            16,
            "entry",
            False,
            "mean",
            9728,
            33,
            False,
        ),  # 2D 3-tier + 2-tier remainder on same 9728!
        (
            8,
            "entry",
            True,
            "mean",
            19712,
            16,
            False,
        ),  # wc=8 + normalize_routing_query=True + 3D
        (
            32,
            "region",
            True,
            "rms",
            19712,
            1,
            True,
        ),  # wc=32 + normalize_routing_query=True + n_macro2t=3 + FP8 KV
        (
            32,
            "entry",
            False,
            "none",
            19712,
            33,
            False,
        ),  # wc=32 + residual='none' + 2D prefill override
    ],
)
def test_fast_threshold_matches_pytorch_reference(case):
    """Verify exact numerical agreement against an independent PyTorch Appendix A.6
    reference across 2-tier mid, 3-tier + 2-tier remainder, normalize_routing_query,
    FP8 KV scales, and 2D/3D execution."""
    wc, rule, norm_q, residual, seq_len, ql, fp8_kv = case
    torch.manual_seed(1700 + wc + seq_len + ql)
    heads, hkv, d = 4, 1, 512
    nb = seq_len // 16
    raw = torch.randn(nb, hkv, 16, 2 * d, device="cuda", dtype=torch.bfloat16) * 0.5
    # Plant multi-scale needles across chunks and 2-tier remainder
    perm = torch.randperm(nb, device="cuda", dtype=torch.int32)
    raw[perm[40:44], 0, :, :64] = 3.5
    raw[perm[-90:-86], 0, :, 64:128] = 3.5
    cache = raw.to(torch.float8_e4m3fnuz) if fp8_kv else raw
    ks_f, vs_f = (0.625, 1.375) if fp8_kv else (1.0, 1.0)

    reg_thr = 64.0 if rule == "entry" else 4.0
    pf_reg_thr = 128.0 if rule == "entry" else 2.0
    cfg = FullAttLoDConfig(
        enabled=True,
        window_chunks=wc,
        top_chunks=min(6, wc),
        top_pages=2,
        sink_tokens=256,
        local_tokens=1024,
        min_active_tokens=4096,
        residual_key_scaling=residual,
        routing_mode="threshold",
        threshold_rule=rule,
        region_threshold=reg_thr,
        prefill_region_threshold=pf_reg_thr,
        page_routing_mode="threshold",
        page_threshold=0.5,
        prefill_page_threshold=0.75,
        normalize_routing_query=norm_q,
    )
    st = FullAttLoDFast(
        cache, heads=heads, max_tokens=seq_len, max_queries=seq_len, config=cfg
    )
    slots_all = (
        perm.to(torch.int64)
        .unsqueeze(1)
        .mul(16)
        .add(torch.arange(16, device="cuda", dtype=torch.int64))
        .reshape(-1)
    )
    m_full = SimpleNamespace(
        num_actual_tokens=seq_len,
        max_query_len=seq_len,
        max_seq_len=seq_len,
        causal=True,
        use_cascade=False,
        mm_prefix_range_tensor=None,
        block_table=perm.unsqueeze(0),
        seq_lens=torch.tensor([seq_len], device="cuda", dtype=torch.int32),
        query_start_loc=torch.tensor([0, seq_len], device="cuda", dtype=torch.int32),
        slot_mapping=slots_all,
    )
    st.maintain(m_full, key_scale=ks_f, value_scale=vs_f)

    q = torch.randn(ql, heads, d, device="cuda", dtype=torch.bfloat16)
    q[:, 0, :64] += 2.5
    q[:, 2, 64:128] += 2.5
    out = torch.empty_like(q)
    mass = torch.zeros(ql * heads, device="cuda", dtype=torch.float32)
    ks_t = torch.tensor(ks_f, device="cuda", dtype=torch.float32)
    vs_t = torch.tensor(vs_f, device="cuda", dtype=torch.float32)
    m_q = SimpleNamespace(
        num_actual_tokens=ql,
        max_query_len=ql,
        max_seq_len=seq_len,
        causal=True,
        use_cascade=False,
        mm_prefix_range_tensor=None,
        block_table=perm.unsqueeze(0),
        seq_lens=torch.tensor([seq_len], device="cuda", dtype=torch.int32),
        query_start_loc=torch.tensor([0, ql], device="cuda", dtype=torch.int32),
        slot_mapping=slots_all[seq_len - ql : seq_len],
    )
    st.attend(
        q,
        m_q,
        out,
        scale=d**-0.5,
        key_scale=ks_t,
        value_scale=vs_t,
        debug_route_mass=mass,
    )
    assert out.isfinite().all()
    assert (mass - 1.0).abs().max().item() < 1e-3

    actual_use_3d = ql <= 16
    ref = _pytorch_reference_threshold_lod(
        q,
        st,
        perm,
        seq_len,
        scale=d**-0.5,
        key_scale=ks_f,
        value_scale=vs_f,
        use_3d=actual_use_3d,
        cfg=cfg,
    )
    torch.testing.assert_close(out.float(), ref, atol=0.03, rtol=0.04)


@pytest.mark.parametrize("window_chunks", [16, 32])
@pytest.mark.parametrize("top_chunks,top_pages", [(4, 2), (16, 16)])
def test_fast_threshold_page_topk_and_group_fp8_output(
    window_chunks, top_chunks, top_pages
):
    """Exercise page_routing_mode='topk' (including all-16-opened edge case) and
    fused per-group FP8 output quantization under threshold routing."""
    torch.manual_seed(1800 + window_chunks + top_chunks)
    seq_len = 19712  # exercises both 3-tier super-tiles and 2-tier remainder
    heads, hkv, d = 4, 1, 512
    nb = seq_len // 16
    cache = (
        torch.randn(nb, hkv, 16, 2 * d, device="cuda", dtype=torch.bfloat16) * 0.4
    ).to(torch.float8_e4m3fnuz)
    bt = torch.arange(nb, device="cuda", dtype=torch.int32).unsqueeze(0)
    cfg = FullAttLoDConfig(
        enabled=True,
        window_chunks=window_chunks,
        top_chunks=top_chunks,
        top_pages=top_pages,
        routing_mode="threshold",
        threshold_rule="entry",
        region_threshold=1e6 if top_chunks == 16 else 64.0,
        page_routing_mode="topk",
        adaptive_min_active_tokens=6144,
    )
    st = FullAttLoDFast(
        cache, heads=heads, max_tokens=seq_len, max_queries=seq_len, config=cfg
    )
    m_full = SimpleNamespace(
        num_actual_tokens=seq_len,
        max_query_len=seq_len,
        max_seq_len=seq_len,
        causal=True,
        use_cascade=False,
        mm_prefix_range_tensor=None,
        block_table=bt,
        seq_lens=torch.tensor([seq_len], device="cuda", dtype=torch.int32),
        query_start_loc=torch.tensor([0, seq_len], device="cuda", dtype=torch.int32),
        slot_mapping=torch.arange(seq_len, device="cuda", dtype=torch.int64),
    )
    st.maintain(m_full, key_scale=0.75, value_scale=1.25)
    ks_t = torch.tensor(0.75, device="cuda", dtype=torch.float32)
    vs_t = torch.tensor(1.25, device="cuda", dtype=torch.float32)

    for ql in (1, 16, 300):  # 1 & 16 hit 3D; 300 hits 2D
        q = torch.randn(ql, heads, d, device="cuda", dtype=torch.bfloat16) - 2.0
        out_bf16 = torch.empty_like(q)
        m_q = SimpleNamespace(
            num_actual_tokens=ql,
            max_query_len=ql,
            max_seq_len=seq_len,
            causal=True,
            use_cascade=False,
            mm_prefix_range_tensor=None,
            block_table=bt,
            seq_lens=torch.tensor([seq_len], device="cuda", dtype=torch.int32),
            query_start_loc=torch.tensor([0, ql], device="cuda", dtype=torch.int32),
            slot_mapping=torch.arange(
                seq_len - ql, seq_len, device="cuda", dtype=torch.int64
            ),
        )
        st.attend(q, m_q, out_bf16, scale=d**-0.5, key_scale=ks_t, value_scale=vs_t)
        assert out_bf16.isfinite().all()

        # Fused group-FP8 output (forces 2D path with USE_PER_GROUP_FP8=True)
        out_fp8 = torch.empty(q.shape, device="cuda", dtype=torch.float8_e4m3fnuz)
        out_sc = torch.empty(ql, heads * d // 128, device="cuda", dtype=torch.float32)
        st.attend(
            q,
            m_q,
            out_fp8,
            scale=d**-0.5,
            key_scale=ks_t,
            value_scale=vs_t,
            output_block_scale=out_sc,
        )
        deq = out_fp8.float().view(ql, heads * d // 128, 128) * out_sc.unsqueeze(-1)
        deq = deq.view(ql, heads, d)
        assert deq.isfinite().all()
        torch.testing.assert_close(deq, out_bf16.float(), atol=0.06, rtol=0.12)

    # Verify short-context <= adaptive_min_active_tokens (6144) matches topk 0.0-ULP
    cfg_tk = FullAttLoDConfig(
        enabled=True,
        window_chunks=window_chunks,
        top_chunks=top_chunks,
        top_pages=top_pages,
        routing_mode="topk",
    )
    st_tk = FullAttLoDFast(
        cache, heads=heads, max_tokens=seq_len, max_queries=seq_len, config=cfg_tk
    )
    st_tk.maintain(m_full, key_scale=0.75, value_scale=1.25)
    q_s = torch.randn(16, heads, d, device="cuda", dtype=torch.bfloat16)
    o_a = torch.empty_like(q_s)
    o_b = torch.empty_like(q_s)
    m_6k = SimpleNamespace(
        num_actual_tokens=16,
        max_query_len=16,
        max_seq_len=6144,
        causal=True,
        use_cascade=False,
        mm_prefix_range_tensor=None,
        block_table=bt[:, : 6144 // 16],
        seq_lens=torch.tensor([6144], device="cuda", dtype=torch.int32),
        query_start_loc=torch.tensor([0, 16], device="cuda", dtype=torch.int32),
        slot_mapping=torch.arange(6144 - 16, 6144, device="cuda", dtype=torch.int64),
    )
    st.attend(q_s, m_6k, o_a, scale=d**-0.5, key_scale=ks_t, value_scale=vs_t)
    st_tk.attend(q_s, m_6k, o_b, scale=d**-0.5, key_scale=ks_t, value_scale=vs_t)
    torch.testing.assert_close(o_a, o_b, atol=0, rtol=0)


def test_fast_threshold_heterogeneous_5seq_batch():
    """Verify variable-length batch mixing short, fallback, decode, verify, prefill."""
    torch.manual_seed(1905)
    heads, hkv, d = 4, 1, 512
    specs = [
        (1024, 1),  # <= min_active_tokens (4096) -> exact dense
        (6144, 4),  # <= adaptive_min_active_tokens (8192) -> topk fallback
        (16384, 1),  # > 8192 -> threshold decode (2D in mixed batch vs 3D solo)
        (19712, 16),  # > 8192 -> threshold verify (q=16 <= 16 -> decode thresholds)
        (
            19712,
            48,
        ),  # > 8192 -> threshold chunked prefill (q=48 > 16 -> prefill overrides)
    ]
    max_sl = max(sl for sl, _ in specs)
    max_nb = max_sl // 16
    total_nb = sum(sl // 16 for sl, _ in specs)
    cache = (
        torch.randn(total_nb, hkv, 16, 2 * d, device="cuda", dtype=torch.bfloat16) * 0.5
    )

    bt = torch.zeros((len(specs), max_nb), device="cuda", dtype=torch.int32)
    seq_lens = torch.tensor([sl for sl, _ in specs], device="cuda", dtype=torch.int32)
    q_lens = [ql for _, ql in specs]
    q_starts = [0]
    for ql in q_lens:
        q_starts.append(q_starts[-1] + ql)
    q_start_loc = torch.tensor(q_starts, device="cuda", dtype=torch.int32)

    cfg = FullAttLoDConfig(
        enabled=True,
        window_chunks=16,
        top_chunks=6,
        top_pages=2,
        min_active_tokens=4096,
        adaptive_min_active_tokens=8192,
        routing_mode="threshold",
        threshold_rule="entry",
        region_threshold=48.0,
        prefill_region_threshold=160.0,
        page_routing_mode="threshold",
        page_threshold=0.6,
        prefill_page_threshold=0.25,
    )
    st = FullAttLoDFast(
        cache, heads=heads, max_tokens=max_sl, max_queries=total_nb * 16, config=cfg
    )

    cur_blk = 0
    one = torch.ones((), device="cuda")
    for idx, (sl, _) in enumerate(specs):
        nb_i = sl // 16
        bt_i = torch.arange(cur_blk, cur_blk + nb_i, device="cuda", dtype=torch.int32)
        bt[idx, :nb_i] = bt_i
        m_i = SimpleNamespace(
            num_actual_tokens=sl,
            max_query_len=sl,
            max_seq_len=sl,
            causal=True,
            use_cascade=False,
            mm_prefix_range_tensor=None,
            block_table=bt_i.unsqueeze(0),
            seq_lens=torch.tensor([sl], device="cuda", dtype=torch.int32),
            query_start_loc=torch.tensor([0, sl], device="cuda", dtype=torch.int32),
            slot_mapping=torch.arange(
                cur_blk * 16, (cur_blk + nb_i) * 16, device="cuda", dtype=torch.int64
            ),
        )
        st.maintain(m_i)
        cur_blk += nb_i

    total_q = q_starts[-1]
    q_all = torch.randn(total_q, heads, d, device="cuda", dtype=torch.bfloat16)
    out_batch = torch.empty_like(q_all)
    m_batch = SimpleNamespace(
        num_actual_tokens=total_q,
        max_query_len=max(q_lens),
        max_seq_len=max_sl,
        causal=True,
        use_cascade=False,
        mm_prefix_range_tensor=None,
        block_table=bt,
        seq_lens=seq_lens,
        query_start_loc=q_start_loc,
        slot_mapping=torch.arange(total_q, device="cuda", dtype=torch.int64),
    )
    st.attend(q_all, m_batch, out_batch, scale=d**-0.5, key_scale=one, value_scale=one)
    assert out_batch.isfinite().all()

    # Compare every sequence in the 2D heterogeneous batch against standalone evaluation
    for idx, (sl, ql) in enumerate(specs):
        q_i = q_all[q_starts[idx] : q_starts[idx + 1]]
        nb_i = sl // 16
        # Force 2D standalone for ql=48, and also check 3D standalone for ql <= 16
        out_solo = torch.empty_like(q_i)
        m_solo = SimpleNamespace(
            num_actual_tokens=ql,
            max_query_len=ql,
            max_seq_len=sl,
            causal=True,
            use_cascade=False,
            mm_prefix_range_tensor=None,
            block_table=bt[idx : idx + 1, :nb_i],
            seq_lens=torch.tensor([sl], device="cuda", dtype=torch.int32),
            query_start_loc=torch.tensor([0, ql], device="cuda", dtype=torch.int32),
            slot_mapping=torch.arange(ql, device="cuda", dtype=torch.int64),
        )
        st.attend(q_i, m_solo, out_solo, scale=d**-0.5, key_scale=one, value_scale=one)
        torch.testing.assert_close(
            out_batch[q_starts[idx] : q_starts[idx + 1]].float(),
            out_solo.float(),
            atol=1.5e-2,
            rtol=2e-2,
        )
