# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Public metadata imports must not require LoD GPU kernels."""

import pickle
import subprocess
import sys

import pytest

from vllm.v1.attention import lod


def test_lod_public_metadata_is_lazy():
    # A separate interpreter avoids GPU modules imported by other test files
    # masking an eager-import regression at this CPU-facing entry point.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from vllm.v1.attention import lod
assert lod.FullAttLoDConfig().page_size == 16
assert lod.SparseAttLoDConfig().enabled is False
assert lod.LoDConfigBase is not None
assert lod.LoDGeometry is not None
assert lod.LoDReservation().fixed_bytes == 0
assert lod.FullAttLoDReservation(16, 4, 2, 8, 8).bytes_per_block == 320
prefix = 'vllm.v1.attention.lod.'
assert {name for name in sys.modules if name.startswith(prefix)} <= {
    prefix + 'config', prefix + 'reservation'}
""",
        ],
        check=True,
        timeout=60,
    )


def test_lod_public_discovery_and_serialization():
    assert set(lod.__all__) <= set(dir(lod))
    assert all(
        name.startswith(("LoD", "SparseAttLoD", "FullAttLoD")) for name in lod.__all__
    )
    with pytest.raises(AttributeError, match="has no attribute"):
        _ = lod.not_a_lod_hook
    budget = lod.FullAttLoDReservation(16, 4, 2, 8, 8)
    assert pickle.loads(pickle.dumps(budget)) == budget
