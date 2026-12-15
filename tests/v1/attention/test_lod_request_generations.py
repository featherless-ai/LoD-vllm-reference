# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real MRV2 RequestState/InputBuffers/ubatch generation lifecycle tests."""

import numpy as np
import pytest
import torch

from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.worker.gpu import states
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.ubatch_utils import _slice_input_batch
from vllm.v1.worker.ubatch_utils import UBatchSlice

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")


def make_state_and_buffers(enabled=True):
    import vllm._custom_ops  # noqa: F401

    device = torch.device("cuda")
    req_state = states.RequestState(
        max_num_reqs=4,
        max_model_len=16,
        max_num_batched_tokens=16,
        num_speculative_steps=0,
        vocab_size=32,
        device=device,
        enable_lod_generations=enabled,
    )
    buffers = InputBuffers(
        max_num_reqs=4,
        max_num_tokens=16,
        device=device,
        enable_lod_generations=enabled,
    )
    return req_state, buffers


def test_real_batch_generation_lifecycle():
    req_state, buffers = make_state_and_buffers(True)
    for name in ("a", "b", "c"):
        req_state.add_request(name, 2, [1, 2], 0, 8)
    req_state.apply_staged_writes()

    device = torch.device("cuda")
    slots = [req_state.req_id_to_index[n] for n in ("a", "b", "c")]
    mapping = torch.tensor(slots, device=device, dtype=torch.int64)
    buffers.seq_lens[:3].copy_(torch.tensor([6, 4, 9], device=device))
    buffers.query_start_loc[:4].copy_(torch.tensor([0, 2, 3, 5], device=device))
    buffers.prepare_lod_metadata(req_state.lod_generations.gpu, mapping)

    initial = buffers.lod_generations.clone()
    pointer = buffers.lod_generations.data_ptr()
    assert initial[:3].unique().numel() == 3
    assert initial[3].item() == -1
    assert buffers.lod_committed_lens.tolist() == [4, 3, 7, 0]

    # Reordered batch rows map each request's persistent slot epoch accurately.
    reordered = torch.tensor([slots[1], slots[0], slots[2]], device=device)
    buffers.prepare_lod_metadata(req_state.lod_generations.gpu, reordered)
    assert buffers.lod_generations[:3].tolist() == [
        initial[1].item(),
        initial[0].item(),
        initial[2].item(),
    ]

    # Removing and re-admitting the same request ID renews its generation epoch.
    req_state.remove_request("b")
    req_state.add_request("b", 2, [1, 2], 0, 8)
    req_state.apply_staged_writes()
    new_slots = torch.tensor(
        [req_state.req_id_to_index[n] for n in ("a", "b", "c")],
        device=device,
        dtype=torch.int64,
    )
    buffers.prepare_lod_metadata(req_state.lod_generations.gpu, new_slots)
    assert buffers.lod_generations[1].item() > initial[:3].max().item()
    assert buffers.lod_generations[0].item() == initial[0].item()
    assert buffers.lod_generations[2].item() == initial[2].item()

    # Dummy/capture batches fill inactive epochs without changing buffer addresses.
    dummy = InputBatch.make_dummy(2, 4, buffers)
    assert (dummy.lod_generations == -1).all()
    assert (dummy.lod_committed_lens == 0).all()
    assert buffers.lod_generations.data_ptr() == pointer


def test_disabled_and_missing_epochs_validation():
    req_state, buffers = make_state_and_buffers(False)
    assert req_state.lod_generations is None
    assert buffers.lod_generations is None
    assert buffers.lod_committed_lens is None
    buffers.prepare_lod_metadata(None, torch.zeros(1, device="cuda", dtype=torch.int64))

    _, enabled_buffers = make_state_and_buffers(True)
    with pytest.raises(ValueError, match="requires request-slot epochs"):
        enabled_buffers.prepare_lod_metadata(
            None, torch.zeros(1, device="cuda", dtype=torch.int64)
        )


def test_parent_committed_boundary_survives_query_splitting():
    device = torch.device("cuda")
    starts = torch.tensor([0, 4, 5, 5], dtype=torch.int32)
    lengths = torch.tensor([12, 5, 0], dtype=torch.int32)
    md = CommonAttentionMetadata(
        query_start_loc=starts.to(device),
        query_start_loc_cpu=starts,
        seq_lens=lengths.to(device),
        num_reqs=3,
        num_actual_tokens=5,
        max_query_len=4,
        max_seq_len=12,
        block_table_tensor=torch.ones(3, 1, device=device, dtype=torch.int32),
        slot_mapping=torch.arange(5, device=device),
        seq_lens_cpu_upper_bound=lengths,
        lod_generations=torch.tensor([11, 22, -1], device=device),
    )
    md.lod_committed_lens = md.compute_num_computed_tokens()
    unpadded = md.unpadded(5, 2)
    assert unpadded.lod_generations.tolist() == [11, 22]
    assert unpadded.lod_committed_lens.tolist() == [8, 4]

    # Exercise MRV2 _slice_input_batch to verify microbatches retain parent
    # pre-query committed boundaries rather than treating split queries as committed.
    _, buffers = make_state_and_buffers(True)
    parent = InputBatch.make_dummy(2, 5, buffers)
    parent.req_ids = ["r0", "r1"]
    parent.num_reqs = 2
    parent.num_reqs_after_padding = 2
    parent.num_tokens = 5
    parent.num_tokens_after_padding = 5
    parent.num_scheduled_tokens = np.array([4, 1], dtype=np.int32)
    parent.query_start_loc_np = np.array([0, 4, 5], dtype=np.int32)
    parent.query_start_loc = torch.tensor([0, 4, 5], device=device, dtype=torch.int32)
    parent.seq_lens = torch.tensor([12, 5], device=device, dtype=torch.int32)
    parent.seq_lens_cpu_upper_bound = torch.tensor([12, 5], dtype=torch.int32)
    parent.lod_generations = torch.tensor([11, 22], device=device, dtype=torch.int64)
    parent.lod_committed_lens = torch.tensor([8, 4], device=device, dtype=torch.int32)

    qsl_buf1 = torch.empty(4, device=device, dtype=torch.int32)
    sl_buf1 = torch.empty(4, device=device, dtype=torch.int32)
    qsl_buf2 = torch.empty(4, device=device, dtype=torch.int32)
    sl_buf2 = torch.empty(4, device=device, dtype=torch.int32)

    ub1 = _slice_input_batch(
        parent, UBatchSlice(slice(0, 1), slice(0, 2)), qsl_buf1, sl_buf1
    )
    ub2 = _slice_input_batch(
        parent, UBatchSlice(slice(0, 2), slice(2, 5)), qsl_buf2, sl_buf2
    )
    assert ub1.lod_generations.tolist() == [11]
    assert ub1.lod_committed_lens.tolist() == [8]
    assert ub2.lod_generations.tolist() == [11, 22]
    assert ub2.lod_committed_lens.tolist() == [8, 4]


def test_generation_overflow_does_not_publish(monkeypatch):
    req_state, _ = make_state_and_buffers(True)
    monkeypatch.setattr(states, "_lod_generation_counter", iter([2**63 - 1, 2**63]))
    req_state.add_request("a", 1, [1], 0, 4)
    req_state.apply_staged_writes()
    slot_a = req_state.req_id_to_index["a"]
    assert req_state.lod_generations.gpu[slot_a].item() == 2**63 - 1
    with pytest.raises(OverflowError):
        req_state.add_request("b", 1, [2], 0, 4)
    assert "b" not in req_state.req_id_to_index
