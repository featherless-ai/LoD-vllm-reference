# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Weighted centroid admission and graph replay regression tests."""

import pytest
import torch

from vllm.v1.attention.lod.centroids import LoDCentroidHierarchy


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize("scaling", ["mean", "rms"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_weighted_centroid_updates(scaling, dtype):
    """Variable unit sizes must preserve raw token sums, not means of means."""
    device = torch.device("cuda")
    state = LoDCentroidHierarchy(
        1, 2, 4, 3, device, key_scaling=scaling, summary_dtype=dtype
    )
    sums = torch.tensor([[[2.0, 0.0, 0.0], [0.0, 4.0, 0.0]]], device=device)
    counts = torch.tensor([[2, 4]], device=device, dtype=torch.int32)
    rms = counts.float() / (3**0.5)
    targets = torch.tensor([1], device=device, dtype=torch.int32)
    active = torch.ones_like(targets)
    reset = torch.ones_like(targets)
    state.update(sums, rms, counts, targets, active, reset)
    torch.testing.assert_close(state.assignments, torch.zeros_like(counts))
    torch.testing.assert_close(
        state.counts[0], torch.tensor([6, 0, 0, 0], device=device, dtype=torch.int32)
    )
    expected_sum = sums.sum(1)[0]
    torch.testing.assert_close(state.sums[0, 0], expected_sum)
    representative = expected_sum / 6
    if scaling == "rms":
        representative *= (rms.sum() / 6) / representative.square().mean().sqrt()
    torch.testing.assert_close(state.representatives[0, 0], representative.to(dtype))
    # Captured inactive admission must become active on replay, without reset.
    reset.zero_()
    active.zero_()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        state.update(sums, rms, counts, targets, active, reset)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        state.update(sums, rms, counts, targets, active, reset)
    active.fill_(1)
    graph.replay()
    torch.testing.assert_close(state.sums[0, 0], expected_sum * 2)
    assert state.counts[0, 0].item() == 12
    # Reusing a slot must replace, not accumulate, its previous request.
    reset.fill_(1)
    targets.fill_(2)
    graph.replay()
    torch.testing.assert_close(
        state.assignments, torch.tensor([[0, 1]], device=device, dtype=torch.int32)
    )
    torch.testing.assert_close(state.sums[0, :2], sums[0])
    torch.testing.assert_close(state.counts[0, :2], counts[0])
    assert state.lengths.item() == 2


@pytest.mark.parametrize("units,capacity", [(3, 4), (0, 4), (2, 0), (2, 65535)])
def test_invalid_centroid_geometry(units, capacity):
    """Validate dimensions before allocating tensors."""
    with pytest.raises(ValueError):
        LoDCentroidHierarchy(1, units, capacity, 3, torch.device("cpu"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
@pytest.mark.parametrize("scaling,clamp", [("mean", None), ("rms", None), ("rms", 1.5)])
def test_centroid_multistep_oracle(scaling, clamp):
    """Independent chronological oracle covers novelty, capacity and mixed rows."""
    torch.manual_seed(42)
    rows, units, cap, dim = 3, 4, 5, 7
    state = LoDCentroidHierarchy(
        rows,
        units,
        cap,
        dim,
        torch.device("cuda"),
        key_scaling=scaling,
        summary_dtype=torch.float32,
        rms_scale_max=clamp,
    )
    saved_sums = torch.zeros(rows, cap, dim)
    saved_rms = torch.zeros(rows, cap)
    saved_counts = torch.zeros(rows, cap, dtype=torch.int32)
    lengths = [0] * rows

    def representative(sums, rms, counts):
        mean = sums / counts.clamp_min(1)[..., None]
        if scaling == "rms":
            ratio = (rms / counts.clamp_min(1)) / mean.square().mean(
                -1
            ).sqrt().clamp_min(1e-30)
            if clamp is not None:
                ratio = ratio.clamp(1, clamp)
            mean = mean * ratio[..., None]
        return mean

    for step in range(5):
        tokens = torch.randn(rows, units, 3, dim)
        sums = tokens.sum(2)
        rms = tokens.square().mean(-1).sqrt().sum(2)
        counts = torch.full((rows, units), 3, dtype=torch.int32)
        targets = [2, 3, 1] if step == 0 else [5, 99, -1]
        active = [1, int(step != 2), 1]
        reset = [int(step == 4), int(step == 2), 0]
        expected = torch.full((rows, units), -1, dtype=torch.int32)
        incoming = representative(sums, rms, counts)
        for row in range(rows):
            if not active[row]:
                continue
            if reset[row]:
                lengths[row] = 0
                saved_sums[row].zero_()
                saved_rms[row].zero_()
                saved_counts[row].zero_()
            old = lengths[row]
            prior = representative(
                saved_sums[row, :old], saved_rms[row, :old], saved_counts[row, :old]
            )
            scores = incoming[row] @ prior.T
            novelty = scores.max(1).values.tolist() if old else [0.0] * units
            append = min(units, max(0, min(cap, max(1, targets[row])) - old))
            seeds = sorted(sorted(range(units), key=lambda i: (novelty[i], i))[:append])
            choices = torch.cat((prior, incoming[row, seeds]), 0)
            assignment = (incoming[row] @ choices.T).argmax(1)
            for idx, seed in enumerate(seeds):
                assignment[seed] = old + idx
            expected[row] = assignment.int()
            for unit in range(units):
                destination = assignment[unit]
                saved_sums[row, destination] += sums[row, unit]
                saved_rms[row, destination] += rms[row, unit]
                saved_counts[row, destination] += counts[row, unit]
            lengths[row] = old + append
        state.update(
            sums.cuda(),
            rms.cuda(),
            counts.cuda(),
            torch.tensor(targets, dtype=torch.int32, device="cuda"),
            torch.tensor(active, dtype=torch.int32, device="cuda"),
            torch.tensor(reset, dtype=torch.int32, device="cuda"),
        )
        torch.testing.assert_close(state.assignments.cpu(), expected)
        torch.testing.assert_close(state.sums.cpu(), saved_sums)
        torch.testing.assert_close(state.rms.cpu(), saved_rms)
        torch.testing.assert_close(state.counts.cpu(), saved_counts)
        torch.testing.assert_close(
            state.lengths.cpu(), torch.tensor(lengths, dtype=torch.int32)
        )
        torch.testing.assert_close(
            state.representatives.cpu(),
            representative(saved_sums, saved_rms, saved_counts),
            atol=1e-6,
            rtol=1e-5,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_centroid_cosine_assignment_scale_invariant():
    """Paper §3.2 directional cosine assignment is invariant to positive key scaling."""
    torch.manual_seed(17)
    rows, units, cap, dim = 2, 4, 6, 16
    s1 = LoDCentroidHierarchy(
        rows, units, cap, dim, torch.device("cuda"), assignment_mode="cosine"
    )
    s2 = LoDCentroidHierarchy(
        rows, units, cap, dim, torch.device("cuda"), assignment_mode="cosine"
    )
    # Uniform positive scaling across all steps is 100% invariant even across merges.
    for step in range(3):
        tokens = torch.randn(rows, units, 2, dim)
        for state, mult in ((s1, 1.0), (s2, 10.0)):
            t = tokens * mult
            sums = t.sum(2).cuda()
            rms = t.square().mean(-1).sqrt().sum(2).cuda()
            counts = torch.full((rows, units), 2, dtype=torch.int32, device="cuda")
            targets = torch.full(
                (rows,), 2 + step * 2, dtype=torch.int32, device="cuda"
            )
            active = torch.ones(rows, dtype=torch.int32, device="cuda")
            reset = torch.zeros(rows, dtype=torch.int32, device="cuda")
            state.update(sums, rms, counts, targets, active, reset)
        torch.testing.assert_close(s1.assignments.cpu(), s2.assignments.cpu())
        torch.testing.assert_close(s1.lengths.cpu(), s2.lengths.cpu())

    # On a single admission step (before sums merge), arbitrary per-unit scaling
    # also produces identical directional cosine assignments.
    s3 = LoDCentroidHierarchy(
        rows, units, cap, dim, torch.device("cuda"), assignment_mode="cosine"
    )
    s4 = LoDCentroidHierarchy(
        rows, units, cap, dim, torch.device("cuda"), assignment_mode="cosine"
    )
    tokens = torch.randn(rows, units, 2, dim)
    per_unit = torch.tensor([1.0, 7.5, 0.2, 13.0]).view(1, units, 1, 1)
    for state, mult in ((s3, 1.0), (s4, per_unit)):
        t = tokens * mult
        state.update(
            t.sum(2).cuda(),
            t.square().mean(-1).sqrt().sum(2).cuda(),
            torch.full((rows, units), 2, dtype=torch.int32, device="cuda"),
            torch.full((rows,), 2, dtype=torch.int32, device="cuda"),
            torch.ones(rows, dtype=torch.int32, device="cuda"),
            torch.zeros(rows, dtype=torch.int32, device="cuda"),
        )
    torch.testing.assert_close(s3.assignments.cpu(), s4.assignments.cpu())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")
def test_centroid_coherence_assignment_matches_oracle():
    """Paper §3.2 Eq. 10 coherence-aware assignment matches float64 reference."""
    torch.manual_seed(23)
    rows, units, cap, dim = 2, 4, 6, 16
    state = LoDCentroidHierarchy(
        rows, units, cap, dim, torch.device("cuda"), assignment_mode="coherence"
    )
    saved_sums = torch.zeros(rows, cap, dim, dtype=torch.float64)
    saved_rms = torch.zeros(rows, cap, dtype=torch.float64)
    saved_counts = torch.zeros(rows, cap, dtype=torch.int32)
    lengths = [0] * rows

    def unit_vec(s, c):
        m = s / c.clamp(min=1)[..., None]
        n = m.square().mean(-1, keepdim=True).sqrt().clamp(min=1e-30)
        return m / n

    for step in range(3):
        tokens = torch.randn(rows, units, 3, dim)
        sums = tokens.sum(2)
        rms = tokens.square().mean(-1).sqrt().sum(2)
        counts = torch.full((rows, units), 3, dtype=torch.int32)
        targets = [2, 2] if step == 0 else [4, 5]
        expected = torch.full((rows, units), -1, dtype=torch.int32)
        for row in range(rows):
            old = lengths[row]
            a_u = unit_vec(sums[row].double(), counts[row])
            if old > 0:
                b_m = (
                    saved_sums[row, :old]
                    / saved_counts[row, :old].clamp(min=1)[:, None]
                )
                b_rms = b_m.square().mean(-1).sqrt()
                b_u = b_m / b_rms.clamp(min=1e-30)[:, None]
                cos_exist = (a_u @ b_u.T) / dim
                mean_tok_rms = saved_rms[row, :old] / saved_counts[row, :old].clamp(
                    min=1
                )
                rho = (b_rms / mean_tok_rms.clamp(min=1e-30)).clamp(0.0, 1.0)
                novelty = cos_exist.max(1).values.tolist()
                assign_exist = torch.where(
                    cos_exist > 0.0, cos_exist * rho[None, :], cos_exist
                )
            else:
                novelty = [0.0] * units
                assign_exist = torch.empty((units, 0), dtype=torch.float64)
            append = min(units, max(0, min(cap, max(1, targets[row])) - old))
            seeds = sorted(sorted(range(units), key=lambda i: (novelty[i], i))[:append])
            pair_cos = (
                (a_u @ a_u[seeds].T) / dim
                if append > 0
                else torch.empty((units, 0), dtype=torch.float64)
            )
            combined = torch.cat((assign_exist, pair_cos), dim=1)
            assignment = combined.argmax(1)
            for idx, seed in enumerate(seeds):
                assignment[seed] = old + idx
            expected[row] = assignment.int()
            for u in range(units):
                dst = int(assignment[u])
                saved_sums[row, dst] += sums[row, u].double()
                saved_rms[row, dst] += rms[row, u].double()
                saved_counts[row, dst] += counts[row, u]
            lengths[row] = old + append
        state.update(
            sums.cuda(),
            rms.cuda(),
            counts.cuda(),
            torch.tensor(targets, dtype=torch.int32, device="cuda"),
            torch.ones(rows, dtype=torch.int32, device="cuda"),
            torch.zeros(rows, dtype=torch.int32, device="cuda"),
        )
        torch.testing.assert_close(state.assignments.cpu(), expected)
        torch.testing.assert_close(
            state.lengths.cpu(), torch.tensor(lengths, dtype=torch.int32)
        )
