# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Independent CPU oracles for physical GQA chunks and causal cached routing."""

import pytest
import torch

from vllm.v1.attention.lod.full_attn import FullAttLoDState
from vllm.v1.attention.lod.full_chunks import FullAttLoDChunkCache
from vllm.v1.attention.lod.selector import FullAttLoDSelector
from vllm.v1.attention.lod.session import FullAttLoDSession

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


@pytest.mark.parametrize("chunk_size", [2, 4, 8, 16])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("scaling", ["mean", "rms"])
def test_full_cached_chunks_and_causal_selection(chunk_size, dtype, scaling):
    torch.manual_seed(381)
    device = torch.device("cuda")
    windows = (16 + 2 * chunk_size - 1) // (2 * chunk_size)
    state = FullAttLoDState(
        8, 4, 2, 2, 3, 3, 2, 4, windows, device, summary_dtype=dtype
    )
    chunks = FullAttLoDChunkCache(state, 16, chunk_size)
    selector = FullAttLoDSelector(
        state,
        16,
        chunk_size=chunk_size,
        window_chunks=2,
        top_chunks=1,
        top_pages=1,
        key_scaling=scaling,
        rms_scale_max=2.5,
        chunk_cache=chunks,
    )
    rebuilt = FullAttLoDSelector(
        state,
        16,
        chunk_size=chunk_size,
        window_chunks=2,
        top_chunks=1,
        top_pages=1,
        key_scaling=scaling,
        rms_scale_max=2.5,
    )
    table = torch.tensor(
        [[4, 0, 6, 2], [4, 0, 6, 2], [5, 1, 7, 3]], device=device, dtype=torch.int32
    )
    seq = torch.tensor([16, 16, 15], device=device, dtype=torch.int32)
    valid = torch.tensor([4, 4, 4, 3, 4, 4, 4, 4], device=device, dtype=torch.int32)
    keys = torch.randn(8, 4, 2, 3, device=device)
    values = torch.randn_like(keys)
    q = torch.randn(2, 4, 3, device=device)
    requests = torch.tensor([0, 2], device=device, dtype=torch.int32)
    lengths = torch.tensor([11, 15], device=device, dtype=torch.int32)

    session = FullAttLoDSession(state, selector, scale=0.5)
    with pytest.raises(ValueError, match="per-request"):
        session.forward_decode(q, keys, values, table, requests, lengths, valid)

    def forward():
        session.maintain(keys, values, valid, block_table=table, seq_lens=seq)
        return selector.select(q, table, requests, lengths)

    def check_cache():
        means, rms, counts = state.mean_k.cpu(), state.rms.cpu(), state.counts.cpu()
        tab = table.cpu()
        expected_count = torch.zeros_like(chunks.counts, device="cpu")
        expected_mean = torch.zeros_like(chunks.means, device="cpu")
        expected_rms = torch.zeros_like(chunks.rms, device="cpu")
        for row, length in enumerate(seq.tolist()):
            for start in range(0, length - chunk_size + 1, chunk_size):
                leader = tab[row, (start + chunk_size - 1) // 4].item()
                slot = (start % 4) // chunk_size if chunk_size <= 4 else 0
                for h in range(2):
                    locations = [
                        (tab[row, t // 4].item(), (t % 4) // 2, h)
                        for t in range(start, start + chunk_size, 2)
                    ]
                    if any(counts[loc].item() != 2 for loc in locations):
                        continue
                    expected_count[leader, slot, h] = chunk_size
                    expected_mean[leader, slot, h] = (
                        torch.stack([means[loc].float() for loc in locations])
                        .mean(0)
                        .to(dtype)
                    )
                    expected_rms[leader, slot, h] = torch.stack(
                        [rms[loc] for loc in locations]
                    ).mean()
        torch.testing.assert_close(chunks.counts.cpu(), expected_count)
        mask = expected_count > 0
        torch.testing.assert_close(chunks.means.cpu()[mask], expected_mean[mask])
        torch.testing.assert_close(chunks.rms.cpu()[mask], expected_rms[mask])

    def check_selection(actual):
        tab = table.cpu()
        means, rms, counts = (
            state.mean_k.float().cpu(),
            state.rms.cpu(),
            state.counts.cpu(),
        )
        cm, cr, cc = chunks.means.float().cpu(), chunks.rms.cpu(), chunks.counts.cpu()
        expected = torch.full((2, 4, windows), -1, dtype=torch.int32)

        def score(key, key_rms, query):
            if scaling == "rms":
                ratio = (key_rms / key.square().mean().sqrt().clamp_min(1e-30)).clamp(
                    1.0, 2.5
                )
                key = key * ratio
            return (key @ query).item()

        for row, (request, length) in enumerate(
            zip(requests.tolist(), lengths.tolist())
        ):
            for head in range(4):
                h, query = head // 2, q[row, head].cpu()
                for window in range(windows):
                    candidates = []
                    for chunk in range(window * 2, window * 2 + 2):
                        start, end = chunk * chunk_size, (chunk + 1) * chunk_size
                        pages = []
                        for t in range(start, min(end, length - length % 2), 2):
                            if t // 4 < tab.shape[1]:
                                loc = (tab[request, t // 4].item(), t % 4 // 2, h)
                                if counts[loc] == 2:
                                    pages.append((t // 2, loc))
                        if not pages:
                            continue
                        mean = torch.stack([means[loc] for _, loc in pages]).mean(0)
                        mean = mean.to(dtype).float()
                        avg_rms = torch.stack([rms[loc] for _, loc in pages]).mean()
                        if end <= length:
                            leader = tab[request, (end - 1) // 4].item()
                            slot = start % 4 // chunk_size if chunk_size <= 4 else 0
                            if cc[leader, slot, h] == chunk_size:
                                mean, avg_rms = cm[leader, slot, h], cr[leader, slot, h]
                        candidates.append((score(mean, avg_rms, query), chunk, pages))
                    if candidates:
                        _, _, pages = sorted(candidates, key=lambda x: (-x[0], x[1]))[0]
                        ranked = [
                            (score(means[loc], rms[loc], query), page)
                            for page, loc in pages
                        ]
                        expected[row, head, window] = sorted(
                            ranked, key=lambda x: (-x[0], x[1])
                        )[0][1]
        torch.testing.assert_close(actual.cpu(), expected)
        torch.testing.assert_close(actual, rebuilt.select(q, table, requests, lengths))

    result = forward()
    check_cache()
    check_selection(result)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        forward()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = forward()
    seq[-1] = 8
    lengths[-1] = 7
    valid[3] = valid[7] = 0
    keys.neg_()
    graph.replay()
    check_cache()
    check_selection(result)
    # A missing source page invalidates its chunk only for the affected KV head.
    state.counts[4, 0, 0] = 0
    chunks.rebuild(table, seq)
    check_cache()
    check_selection(selector.select(q, table, requests, lengths))
