# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""V2 slot epochs, GPU committed-prefix gathering and metadata propagation."""

import itertools
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch


def test_v2_epoch_lifecycle(monkeypatch):
    from vllm.v1.worker.gpu import states

    monkeypatch.setattr(states, "_lod_generation_counter", itertools.count(100))

    def state():
        # Exercise actual lifecycle methods without native UVA construction.
        s = states.RequestState.__new__(states.RequestState)
        s.free_indices = [0, 1]
        s.req_id_to_index, s.index_to_req_id = {}, {}
        s.lod_generations = Mock()
        s.max_seq_len = np.zeros(2, dtype=np.int32)
        s.prompt_len = SimpleNamespace(np=np.zeros(2, dtype=np.int32))
        s.prefill_len = SimpleNamespace(np=np.zeros(2, dtype=np.int32))
        s.num_computed_prefill_tokens = np.zeros(2, dtype=np.int32)
        s.num_computed_tokens_np = np.zeros(2, dtype=np.int32)
        s.total_len, s.all_token_ids, s.num_computed_tokens = Mock(), Mock(), Mock()
        s.draft_tokens = torch.zeros(2, 0)
        s.num_speculative_steps = 0
        return s

    a = state()
    a.add_request("a", 1, [1], 0, 4)
    a.lod_generations.stage_write_elem.assert_called_with(1, 100)
    a.remove_request("a")
    a.add_request("a", 1, [1], 0, 4)  # resume/streaming re-admission
    # Downstream may defer freeing a slot until in-flight GPU work completes.
    # Re-admission must renew its identity regardless of the chosen slot.
    a.lod_generations.stage_write_elem.assert_called_with(a.req_id_to_index["a"], 101)
    b = state()
    b.add_request("b", 1, [2], 0, 4)  # recreated state must not reuse epoch zero
    b.lod_generations.stage_write_elem.assert_called_with(1, 102)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_v2_lod_metadata_graph_replay():
    from vllm.v1.worker.gpu.attn_utils import build_attn_metadata
    from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers

    device = torch.device("cuda")
    disabled = InputBuffers(4, 8, device)
    assert disabled.lod_generations is None and disabled.lod_committed_lens is None
    b = InputBuffers(4, 8, device, enable_lod_generations=True)
    epochs = torch.tensor([10, 20, 30, 40], device=device, dtype=torch.int64)
    mapping = torch.tensor([2, 0], device=device, dtype=torch.int64)
    b.seq_lens.copy_(torch.tensor([15, 9, 123, 321], device=device))
    b.query_start_loc.copy_(torch.tensor([0, 3, 5, 5, 5], device=device))
    b.prepare_lod_metadata(epochs, mapping)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        b.prepare_lod_metadata(epochs, mapping)
    graph.replay()
    assert b.lod_generations.tolist() == [30, 10, -1, -1]
    assert b.lod_committed_lens.tolist() == [12, 7, 0, 0]
    ptr = b.lod_generations.data_ptr()
    epochs[2] = 31
    mapping.copy_(torch.tensor([0, 2], device=device))
    b.seq_lens[:2].copy_(torch.tensor([7, 20], device=device))
    b.query_start_loc[:3].copy_(torch.tensor([0, 1, 5], device=device))
    graph.replay()
    assert b.lod_generations.tolist() == [10, 31, -1, -1]
    assert b.lod_committed_lens.tolist() == [6, 16, 0, 0]
    assert b.lod_generations.data_ptr() == ptr
    builder = SimpleNamespace(
        supports_update_block_table=False,
        build=lambda **kw: kw["common_attn_metadata"],
    )
    group = SimpleNamespace(
        layer_names=["index"],
        metadata_builders=[builder],
        get_metadata_builder=lambda _: builder,
        build_metadata=lambda common, ubatch_idx, **kw: common,
    )
    md = build_attn_metadata(
        [[group]],
        2,
        5,
        b.query_start_loc[:3],
        torch.tensor([0, 1, 5]),
        4,
        b.seq_lens,
        20,
        [torch.zeros(2, 4, device=device, dtype=torch.int32)],
        torch.zeros(1, 5, device=device, dtype=torch.int64),
        SimpleNamespace(kv_cache_groups=[None]),
        seq_lens_cpu_upper_bound=torch.tensor([999, 888]),
        lod_generations=b.lod_generations,
        lod_committed_lens=b.lod_committed_lens,
    )["index"]
    assert md.lod_generations.data_ptr() == ptr
    assert md.lod_generations.shape == (2,)
    assert md.lod_committed_lens.tolist() == [6, 16]  # not CPU upper bounds
    dummy = InputBatch.make_dummy(2, 5, b)
    assert (dummy.lod_generations == -1).all()
    assert (dummy.lod_committed_lens == 0).all()
