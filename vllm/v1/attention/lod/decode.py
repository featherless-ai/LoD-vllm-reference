# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fixed-buffer codec decoding for layout qualification and baseline adapters.

This materializes FP32 keys and is not a performance path. Optimized consumers
should pass the registry's Triton loader directly to their fused kernels.
"""

import torch

from vllm.triton_utils import tl, triton

from .codecs import LoDKVCodecRegistry


@triton.jit
def _lod_decode(
    K,
    Valid,
    Out,
    KB: tl.constexpr,
    KT: tl.constexpr,
    KD: tl.constexpr,
    B: tl.constexpr,
    D: tl.constexpr,
    TD: tl.constexpr,
    LOAD: tl.constexpr,
):
    physical = tl.program_id(0).to(tl.int64)
    token = tl.program_id(1) * 32 + tl.arange(0, 32)
    dim = tl.arange(0, TD)
    valid = (token < B) & (token < tl.load(Valid + physical))
    keys = LOAD(K, physical, token, dim, valid, dim < D, KB, KT, KD, D)
    tl.store(
        Out + (physical * B + token[:, None]) * D + dim[None, :],
        keys,
        mask=(token[:, None] < B) & (dim[None, :] < D),
    )


class LoDKVDecodeWorkspace:
    """Allocate once; decode packed blocks into borrowed FP32 keys on replay."""

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        head_dim: int,
        device: torch.device,
        *,
        codec_name: str,
    ):
        if any(
            type(x) is not int or x <= 0 for x in (num_blocks, block_size, head_dim)
        ):
            raise ValueError("LoD decode dimensions must be positive integers")
        if block_size > 32 * 65535 or 32 * (1 << (head_dim - 1).bit_length()) > 65536:
            raise ValueError("LoD decode geometry exceeds kernel limits")
        self.num_blocks, self.block_size, self.head_dim = (
            num_blocks,
            block_size,
            head_dim,
        )
        self.codec_name = codec_name
        self.output = torch.empty(
            (num_blocks, block_size, head_dim), device=device, dtype=torch.float32
        )

    def decode(self, keys: torch.Tensor, valid_tokens: torch.Tensor) -> torch.Tensor:
        """Decode valid tokens, zeroing invalid rows without host reads.

        Raw allocation bytes must follow the named codec layout exactly. A shape
        alone does not identify FP8 encoding or packed-cache byte organization.
        """
        if (
            keys.ndim != 3
            # Packed allocation dimensions need not be logical token dimensions.
            # The named codec resolves and validates the block size below.
            or keys.shape[0] != self.num_blocks
            or valid_tokens.shape != (self.num_blocks,)
            or valid_tokens.dtype not in (torch.int32, torch.int64)
            or not valid_tokens.is_contiguous()
        ):
            raise ValueError("LoD decode input geometry mismatch")
        if not keys.is_cuda or any(
            t.device != self.output.device for t in (keys, valid_tokens)
        ):
            raise ValueError("LoD decode inputs must share the workspace GPU")
        if torch.accelerator.current_device_index() != keys.device.index:
            raise ValueError("LoD decode workspace GPU must be current")
        codec, kb, kt, kd, block = LoDKVCodecRegistry.resolve(
            keys,
            self.head_dim,
            self.block_size,
            codec_name=self.codec_name,
        )
        if block != self.block_size:
            raise ValueError("LoD decoded block size differs from workspace")
        _lod_decode[(self.num_blocks, triton.cdiv(self.block_size, 32))](
            keys,
            valid_tokens,
            self.output,
            kb,
            kt,
            kd,
            block,
            self.head_dim,
            triton.next_power_of_2(self.head_dim),
            codec.triton_load_k_tile,
        )
        return self.output
