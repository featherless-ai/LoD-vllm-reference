# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Slot-driven physical summary publication, including reuse and graph replay."""

import pytest
import torch

from vllm.v1.attention.lod.full_attn import FullAttLoDState
from vllm.v1.attention.lod.full_chunks import FullAttLoDChunkCache
from vllm.v1.attention.lod.prefill import FullAttLoDPrefill
from vllm.v1.attention.lod.selector import FullAttLoDSelector
from vllm.v1.attention.lod.session import FullAttLoDSession

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


@pytest.mark.parametrize("block_size", [16, 64])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("layout", ["nhd", "hnd"])
def test_written_pages_match_rebuild(block_size, dtype, layout):
    """Only touched pages change; rejected speculative tails can be overwritten."""
    torch.manual_seed(37)
    device = torch.device("cuda")
    shape = (5, block_size, 2, 64) if layout == "nhd" else (5, 2, block_size, 64)
    native = torch.randn(shape, device=device).to(dtype)
    if layout == "hnd":
        native = native.transpose(1, 2)
    keys, values = native[..., :32], native[..., 32:]
    state = FullAttLoDState(5, block_size, 16, 2, 32, 32, 1, 2, 1, device)
    reference = FullAttLoDState(5, block_size, 16, 2, 32, 32, 1, 2, 1, device)
    valid = torch.full((5,), block_size, dtype=torch.int32, device=device)
    scales = dict(
        key_scale=torch.tensor([0.5, 1.5], device=device),
        value_scale=torch.tensor([0.75, 1.25], device=device),
    )
    state.rebuild(keys, values, valid, **scales)
    saved = [t.clone() for t in (state.mean_k, state.mean_v, state.rms, state.counts)]
    # Recycle block 3 to a shorter prefix, then rollback/overwrite its tail,
    # then complete the page. Other native pages change as a sentinel: they
    # must NOT get recomputed by incremental maintenance.
    for length in (11, 3, 16):
        native.copy_(torch.randn(native.shape, device=device).to(dtype))
        valid[3] = length
        slots = torch.tensor(
            [-1, *range(3 * block_size, 3 * block_size + length), -1, 5 * block_size],
            device=device,
            dtype=torch.int64,
        )
        state.rebuild(keys, values, valid, written_slots=slots, **scales)
        reference.rebuild(keys, values, valid, **scales)
        for actual, expected, old in zip(
            (state.mean_k, state.mean_v, state.rms, state.counts),
            (reference.mean_k, reference.mean_v, reference.rms, reference.counts),
            saved,
        ):
            torch.testing.assert_close(actual[3, 0], expected[3, 0])
            mask = torch.ones(actual.shape[:2], dtype=torch.bool, device=device)
            mask[3, 0] = False
            torch.testing.assert_close(actual[mask], old[mask])


@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("cached_chunks", [False, True])
def test_incremental_prefill_crosses_pages_and_blocks(slot_dtype, cached_chunks):
    """Ragged API matches rebuild after a cross-block speculative rollback."""
    device = torch.device("cuda")
    torch.manual_seed(71)

    def make_adapter():
        state = FullAttLoDState(8, 16, 16, 1, 32, 32, 16, 2, 2, device)
        chunks = FullAttLoDChunkCache(state, 128, 32) if cached_chunks else None
        selector = FullAttLoDSelector(
            state,
            128,
            chunk_size=32,
            window_chunks=4,
            top_chunks=2,
            top_pages=2,
            chunk_cache=chunks,
        )
        session = FullAttLoDSession(state, selector, scale=0.2, residual="rms")
        return FullAttLoDPrefill(session, 80)

    incremental, reference = make_adapter(), make_adapter()
    keys = torch.randn(8, 16, 1, 32, device=device, dtype=torch.bfloat16)
    values = torch.randn_like(keys)
    table = torch.tensor([[4, 1, 6, 2, 7, 0, 5, 3]], device=device, dtype=torch.int32)
    # Initial prefill, appended speculative span, rollback across a page,
    # and another append. Each publishes exactly the native writes this step.
    for start, end in [(0, 47), (47, 75), (60, 70), (70, 96)]:
        logical = torch.arange(start, end, device=device)
        slots = (table[0, logical // 16] * 16 + logical % 16).to(slot_dtype)
        keys.view(128, 1, 32)[slots.long()] = torch.randn(
            end - start, 1, 32, device=device, dtype=torch.bfloat16
        )
        q = torch.randn(end - start, 2, 32, device=device, dtype=torch.bfloat16)
        cu = torch.tensor([0, end - start], device=device, dtype=torch.int32)
        seq = torch.tensor([end], device=device, dtype=torch.int32)
        args = (q, keys, values, table, cu, seq)
        actual = incremental.forward(*args, written_slots=slots).clone()
        expected = reference.forward(*args)
        torch.testing.assert_close(actual, expected)
        # The scalar/session API must forward the same slot contract too.
        session = incremental.session
        queries = torch.randn(16, 2, 32, device=device, dtype=torch.bfloat16)
        requests = torch.zeros(16, device=device, dtype=torch.int32)
        lengths = torch.full((16,), end, device=device, dtype=torch.int32)
        got = session.forward_decode(
            queries,
            keys,
            values,
            table,
            requests,
            lengths,
            incremental.valid_tokens,
            request_seq_lens=seq,
            written_slots=slots,
        ).clone()
        want = reference.session.select_and_attend(
            queries,
            keys,
            values,
            table,
            requests,
            lengths,
        )
        torch.testing.assert_close(got, want)


@pytest.mark.parametrize("block_size,chunk_size", [(16, 32), (64, 16)])
def test_incremental_chunks_shared_prefix_and_graph(block_size, chunk_size):
    """Graph replay follows live ragged rows and preserves shared prefix chunks."""
    device = torch.device("cuda")
    b = block_size
    state = FullAttLoDState(10, b, 16, 1, 32, 32, 1, 1, 1, device)
    cache = FullAttLoDChunkCache(state, 4 * b, chunk_size)
    reference = FullAttLoDChunkCache(state, 4 * b, chunk_size)
    keys = torch.randn(10, b, 1, 32, device=device, dtype=torch.bfloat16)
    values = torch.randn_like(keys)
    valid = torch.full((10,), b, device=device, dtype=torch.int32)
    table = torch.tensor(
        [[0, 1, 2, 3], [0, 1, 4, 5], [6, 7, 8, 9]], device=device, dtype=torch.int32
    )
    seq = torch.tensor([2 * b, 2 * b, 0], device=device, dtype=torch.int32)
    starts = torch.zeros(4, device=device, dtype=torch.int32)
    state.rebuild(keys, values, valid)
    cache.rebuild(table, seq)

    def update():
        cache.rebuild(table, seq, query_start_loc=starts, num_query_tokens=4 * b)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        update()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        update()
    for cu, lengths, changed in [
        ([0, 2 * b, 2 * b, 4 * b], [4 * b, 2 * b, 2 * b], [2, 3, 6, 7]),
        ([0, 0, 2 * b, 4 * b], [4 * b, 4 * b, 4 * b], [4, 5, 8, 9]),
    ]:
        keys[changed] = torch.randn(
            len(changed), b, 1, 32, device=device, dtype=torch.bfloat16
        )
        state.rebuild(keys, values, valid)
        starts.copy_(torch.tensor(cu, device=device, dtype=torch.int32))
        seq.copy_(torch.tensor(lengths, device=device, dtype=torch.int32))
        graph.replay()
        reference.rebuild(table, seq)
        mask = reference.counts > 0
        torch.testing.assert_close(cache.counts[mask], reference.counts[mask])
        torch.testing.assert_close(cache.means[mask], reference.means[mask])
        torch.testing.assert_close(cache.rms[mask], reference.rms[mask])
    # A recycled complete chunk whose page summary is missing must invalidate
    # its old cached representative, rather than silently retaining old data.
    state.counts[9].zero_()
    graph.replay()
    reference.rebuild(table, seq)
    torch.testing.assert_close(cache.counts, reference.counts)


def test_slot_graph_replay_uses_live_metadata():
    """A graph captured on padding can publish a different physical page later."""
    device = torch.device("cuda")
    keys = torch.randn(4, 16, 1, 32, device=device)
    values = torch.randn_like(keys)
    state = FullAttLoDState(4, 16, 16, 1, 32, 32, 1, 1, 1, device)
    valid = torch.full((4,), 16, dtype=torch.int32, device=device)
    slots = torch.full((16,), -1, dtype=torch.int64, device=device)
    # Compile before capture on a separate stream, as required by Torch.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        state.rebuild(keys, values, valid, written_slots=slots)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        state.rebuild(keys, values, valid, written_slots=slots)
    slots.copy_(torch.arange(32, 48, device=device))
    graph.replay()
    torch.testing.assert_close(state.mean_k[2, 0, 0], keys[2, :, 0].mean(0).bfloat16())
    assert state.counts[:, 0, 0].tolist() == [0, 0, 16, 0]
