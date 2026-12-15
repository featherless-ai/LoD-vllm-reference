# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only centroid-chain byte accounting and kernel-limit validation."""

import pytest

from vllm.v1.attention.lod.reservation import LoDReservation


def dimensions():
    return dict(
        request_capacity=2,
        admission_units=2,
        centroid_capacity=3,
        head_dim=3,
        summary_bytes=2,
        unit_tokens=2,
        max_tokens=16,
        max_posts=5,
        query_tile=4,
        heads=2,
        sparse_block_size=2,
        route_count=2,
    )


@pytest.mark.parametrize(
    "weighted,summary_bytes,expected",
    [(False, 2, 948), (True, 2, 804), (False, 4, 984), (True, 4, 840)],
)
def test_centroid_exact_budget(weighted, summary_bytes, expected):
    args = dimensions()
    args.update(weighted_heads=weighted, summary_bytes=summary_bytes)
    reservation = LoDReservation.sparse_centroids(**args)
    assert reservation.fixed_bytes == expected
    assert reservation.bytes_per_block == 0
    assert reservation.allocation_block_size is None
    assert reservation.native_budget(expected + 32, 16) == 32
    with pytest.raises(ValueError, match="cannot cover fixed"):
        reservation.native_budget(expected - 1, 16)


@pytest.mark.parametrize(
    "change",
    [
        {"request_capacity": 0},
        {"heads": True},
        {"admission_units": 3},
        {"summary_bytes": 1},
        {"summary_bytes": True},
        {"weighted_heads": 1},
        {"route_count": 4},
        {"max_tokens": 15},
        {"max_tokens": 2},
        {"max_tokens": 2147483648},
        {"centroid_capacity": 65535},
        {"head_dim": 65536},
        {"query_tile": 65536},
        {"sparse_block_size": 131072},
    ],
)
def test_centroid_budget_rejects_unsupported_geometry(change):
    args = dimensions()
    args.update(change)
    with pytest.raises(ValueError):
        LoDReservation.sparse_centroids(**args)
