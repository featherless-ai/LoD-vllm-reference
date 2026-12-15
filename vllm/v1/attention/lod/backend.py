# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LoD-only native block geometry, leaving the ordinary Triton backend unchanged."""

from vllm.v1.attention.backend import MultipleOf
from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend


class FullLoDTritonBackend(TritonAttentionBackend):
    """Ask the existing virtual-block splitter for 16-token kernel blocks.

    Parent allocation/prefix-cache blocks keep their existing size. Distinct
    backend identity splits metadata groups where needed; native Triton cache
    layout, implementation and KV write operations remain inherited unchanged.
    Only layers using the reference-compatible LoD policy select this class.
    """

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        return [16]
