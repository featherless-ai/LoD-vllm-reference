# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sparse consumers must not dereference LoD padding inside visible top-k."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("leading_padding", [False, True])
def test_sparse_consumer_ignores_negative_blocks(decode, leading_padding):
    from vllm.models.minimax_m3.common.ops.sparse_attn import (
        minimax_m3_sparse_attn,
        minimax_m3_sparse_attn_decode,
    )

    torch.manual_seed(97)
    q = torch.randn(1, 2, 128, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(9, 1, 128, 256, device="cuda", dtype=torch.bfloat16)
    table = torch.arange(1, 9, device="cuda", dtype=torch.int32)[None]
    seq = torch.tensor([1024], device="cuda", dtype=torch.int32)
    selected = torch.full((1, 1, 16), -1, device="cuda", dtype=torch.int32)
    selected[0, 0, 1 if leading_padding else 0] = 0
    selected[0, 0, 3 if leading_padding else 1] = 5
    out = torch.empty_like(q)
    if decode:
        minimax_m3_sparse_attn_decode(q, kv, selected, table, seq, 1, 0.1, out, 1)
    else:
        cu = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
        prefix = seq - 1
        minimax_m3_sparse_attn(q, kv, selected, table, cu, seq, prefix, 1, 1, 0.1, out)
    # Two real blocks, not min(visible_blocks, topk)=8. Also exercises empty
    # split-K chunks and an invalid first item (no finite softmax state yet).
    data = kv[[1, 6], 0].float().reshape(256, 256)
    expected = torch.softmax(q[0].float() @ data[:, :128].T * 0.1, -1) @ data[:, 128:]
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out[0].float(), expected, atol=0.015, rtol=0.025)
