# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ensure every published hook resolves to its canonical implementation."""

from importlib import import_module

import pytest
import torch

from vllm.v1.attention import lod


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="GPU hook imports require Triton"
)
def test_lod_public_hooks():
    for name in lod.__all__:
        value = getattr(lod, name)
        module = import_module(lod._EXPORTS[name], lod.__name__)
        assert value is getattr(module, name)
        assert getattr(lod, name) is value
    # Preserve callers importing the original full-attention budget location.
    from vllm.v1.attention.lod.full_attn import FullAttLoDReservation

    assert FullAttLoDReservation is lod.FullAttLoDReservation
