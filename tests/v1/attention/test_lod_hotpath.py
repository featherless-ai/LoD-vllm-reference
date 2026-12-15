# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression checks for bounded query work and fused page RMS output."""

import pytest
import torch

from vllm.v1.attention.lod.config import LoDGeometry
from vllm.v1.attention.lod.pages import LoDPageBuffers
from vllm.v1.attention.lod.sparse_selector import SparseAttLoDSelector

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


def test_fused_mean_rms_empty_and_truncated_pages():
    """A new output must initialize empty pages and clear previously live ones."""
    device = torch.device("cuda")
    pages = LoDPageBuffers(
        1,
        8,
        3,
        LoDGeometry(
            allocation_block_size=4,
            kernel_block_size=4,
            page_size=2,
            chunk_size=2,
            key_scaling="mean",
        ),
        device,
    )
    keys = torch.arange(24.0, device=device).reshape(2, 4, 3)
    table = torch.tensor([[0, 1]], device=device, dtype=torch.int32)
    lengths = torch.tensor([5], device=device, dtype=torch.int32)
    output = torch.full_like(pages.key_rms_sum, 77)
    for length in (5, 0, 8, 3):
        lengths.fill_(length)
        pages.rebuild(keys, table, lengths, mean_rms_out=output)
        expected = pages.key_rms_sum / pages.count.clamp_min(1)
        torch.testing.assert_close(output, expected)
        empty = (length + 1) // 2
        assert pages.count[:, empty:].eq(0).all()
        assert pages.key_sum[:, empty:].eq(0).all()
        assert pages.representatives[:, empty:].eq(0).all()
    with pytest.raises(ValueError, match="mean RMS output"):
        pages.rebuild(keys, table, lengths, mean_rms_out=output[:, :1])


@pytest.mark.parametrize("active", [-1, 3, True, 1.5])
def test_active_query_bound_rejected_before_launch(active):
    """Host bounds must not allow out-of-workspace launches or bool coercion."""
    selector = SparseAttLoDSelector(2, 1, 3, 8, 4, 2, 2, 4, 2, torch.device("cuda"))
    with pytest.raises(ValueError, match="active_queries"):
        selector.select(*([None] * 8), active_queries=active)
    with pytest.raises(ValueError, match="active_queries"):
        selector.refiner.score(*([None] * 6), active_queries=active)


def test_all_candidate_compaction_active_prefix():
    """Full-budget compaction preserves exact winners and untouched suffix rows."""
    device = torch.device("cuda")
    selector = SparseAttLoDSelector(
        2, 1, 3, 8, 4, 2, 2, 4, 2, device, key_scaling="mean", local_blocks=1
    )
    keys = torch.arange(24.0, device=device).reshape(2, 4, 3)
    q = torch.ones(2, 1, 3, device=device)
    means = keys.reshape(2, 2, 2, 3).mean(2)
    rms = torch.ones(2, 2, device=device)
    counts = torch.full((2, 2), 2, device=device, dtype=torch.int32)
    table = torch.tensor([[0, 1]], device=device, dtype=torch.int32)
    req = torch.zeros(2, device=device, dtype=torch.int32)
    lengths = torch.tensor([7, 4], device=device, dtype=torch.int32)
    args = (q, keys, means, rms, counts, table, req, lengths)
    # Monotonically increasing token scores: local block first, then the
    # largest remaining block. Row 1 also exercises invalid candidate padding.
    expected = torch.tensor([[[3, 2]], [[1, 0]]], device=device, dtype=torch.int32)
    torch.testing.assert_close(selector.select(*args), expected)
    selector.refiner.ids.fill_(77)
    actual = selector.select(*args, active_queries=1)
    torch.testing.assert_close(actual[:1], expected[:1])
    assert actual[1].eq(77).all()
