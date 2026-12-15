# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pluggable index-key tile loaders for LoD Triton kernels.

Supported storage layouts (native floating caches still need external scales):
- Dense floating-point: BF16, FP16, FP32, FP8 (E4M3FN, E4M3FNUZ, E5M2)
- DeepSeek DSA FP8+Scale (132B per token: 128 FP8 bytes + 4B FP32 scale)
- DeepSeek DSA MXFP4+UE8M0 (68B per token: 64 packed FP4 bytes + 4B UE8M0 scale)

External / downstream distributions can register additional packed codecs via
`LoDKVCodecRegistry.register(...)` without modifying core-lod modules.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _lod_default_load_k_tile(
    K,
    physical_blk,
    tok_off,
    dim_off,
    tok_valid,
    dim_valid,
    stride_kb: tl.constexpr,
    stride_kt: tl.constexpr,
    stride_kd: tl.constexpr,
    D: tl.constexpr,
):
    """Standard dense 3D [blocks, block_tokens, head_dim] loader -> fp32 [T, TILE_D]."""
    mask = tok_valid[:, None] & dim_valid[None, :]
    return tl.load(
        K
        + physical_blk * stride_kb
        + tok_off[:, None] * stride_kt
        + dim_off[None, :] * stride_kd,
        mask=mask,
        other=0.0,
    ).to(tl.float32)


_TRITON_FP8_E4NV = getattr(tl, "float8e4nv", getattr(tl, "float8e4b8", None))


@triton.jit
def _lod_dsa_fp8_132b_load_k_tile(
    K,
    physical_blk,
    tok_off,
    dim_off,
    tok_valid,
    dim_valid,
    stride_kb: tl.constexpr,
    stride_kt: tl.constexpr,
    stride_kd: tl.constexpr,
    D: tl.constexpr,
    FP8: tl.constexpr = _TRITON_FP8_E4NV,
):
    """DSA block-planar payload then FP32 scales; UE8M0 rounds scale values.

    Upstream cache_kernels.cu:indexer_k_quant_and_cache_kernel stores payload
    at block_base + token*128 and scales at block_base + BLOCK*128 + token*4.
    The nominal 132-byte shape is an allocation view, NOT token interleaving.
    The resolver requires contiguous storage, so BLOCK = stride_kb // 132.
    """
    mask = tok_valid[:, None] & dim_valid[None, :]
    base = K + physical_blk * stride_kb + tok_off[:, None] * D
    raw_u8 = tl.load(
        base + dim_off[None, :] * stride_kd,
        mask=mask,
        other=0,
    ).to(tl.uint8)
    val_fp8 = raw_u8.to(FP8, bitcast=True).to(tl.float32)
    scale_base = (
        K + physical_blk * stride_kb + (stride_kb // 132) * D + tok_off[:, None] * 4
    )
    b0 = tl.load(scale_base + 0, mask=tok_valid[:, None], other=0).to(tl.uint32)
    b1 = tl.load(scale_base + 1, mask=tok_valid[:, None], other=0).to(tl.uint32)
    b2 = tl.load(scale_base + 2, mask=tok_valid[:, None], other=0).to(tl.uint32)
    b3 = tl.load(scale_base + 3, mask=tok_valid[:, None], other=0).to(tl.uint32)
    scale_u32 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
    scale_f32 = scale_u32.to(tl.float32, bitcast=True)
    return tl.where(mask, val_fp8 * scale_f32, 0.0)


@triton.jit
def _lod_dsa_fp8_132b_fnuz_load_k_tile(
    K,
    physical_blk,
    tok_off,
    dim_off,
    tok_valid,
    dim_valid,
    stride_kb: tl.constexpr,
    stride_kt: tl.constexpr,
    stride_kd: tl.constexpr,
    D: tl.constexpr,
):
    """Explicit FNUZ variant; raw bytes do not identify their FP8 encoding."""
    return _lod_dsa_fp8_132b_load_k_tile(
        K,
        physical_blk,
        tok_off,
        dim_off,
        tok_valid,
        dim_valid,
        stride_kb,
        stride_kt,
        stride_kd,
        D,
        tl.float8e4b8,
    )


@triton.jit
def _lod_dsa_mxfp4_68b_load_k_tile(
    K,
    physical_blk,
    tok_off,
    dim_off,
    tok_valid,
    dim_valid,
    stride_kb: tl.constexpr,
    stride_kt: tl.constexpr,
    stride_kd: tl.constexpr,
    D: tl.constexpr,
):
    """Token-interleaved 68-byte MXFP4 payload and four UE8M0 scales."""
    mask = tok_valid[:, None] & dim_valid[None, :]
    base = K + physical_blk * stride_kb + tok_off[:, None] * stride_kt
    byte_idx = dim_off // 2
    is_hi = (dim_off & 1) != 0
    packed = tl.load(
        base + byte_idx[None, :],
        mask=mask,
        other=0,
    ).to(tl.uint8)
    nib = tl.where(is_hi[None, :], (packed >> 4) & 0x0F, packed & 0x0F)
    mag = nib & 0x07
    sgn = (nib & 0x08) != 0
    v = tl.where(
        mag == 0,
        0.0,
        tl.where(
            mag == 1,
            0.5,
            tl.where(
                mag == 2,
                1.0,
                tl.where(
                    mag == 3,
                    1.5,
                    tl.where(
                        mag == 4,
                        2.0,
                        tl.where(mag == 5, 3.0, tl.where(mag == 6, 4.0, 6.0)),
                    ),
                ),
            ),
        ),
    )
    v = tl.where(sgn & (mag != 0), -v, v)
    grp = dim_off // 32
    ue8m0 = tl.load(
        base + (D // 2) + grp[None, :],
        mask=mask,
        other=127,
    ).to(tl.int32)
    scale = tl.where(
        ue8m0 == 255, float("nan"), tl.math.exp2((ue8m0 - 127).to(tl.float32))
    )
    return tl.where(mask, v * scale, 0.0)


@dataclass(frozen=True)
class LoDKVCodec:
    """Descriptor for a dense or packed KV/Index cache layout."""

    name: str
    matches: Callable[[torch.Tensor, int], bool]
    resolve_geometry: Callable[[torch.Tensor, int, int], tuple[int, int, int, int]]
    triton_load_k_tile: Any


class LoDKVCodecRegistry:
    """Map block-major KV/index tensors to explicit Triton loader codecs.

    Axis zero always counts physical blocks. A codec may reinterpret the other
    allocation axes, but must resolve the actual logical tokens per block.
    """

    _codecs: list[LoDKVCodec] = []

    @classmethod
    def register(cls, codec: LoDKVCodec, *, prepend: bool = True) -> None:
        cls._codecs = [c for c in cls._codecs if c.name != codec.name]
        if prepend:
            cls._codecs.insert(0, codec)
        else:
            cls._codecs.append(codec)

    @classmethod
    def resolve(
        cls,
        keys: torch.Tensor,
        head_dim: int,
        default_block_size: int = 128,
        *,
        codec_name: str | None = None,
    ) -> tuple[LoDKVCodec, int, int, int, int]:
        """Return (codec, stride_kb, stride_kt, stride_kd, kernel_block_size)."""
        if codec_name is not None and not any(
            c.name == codec_name for c in cls._codecs
        ):
            raise ValueError(f"Unknown LoD codec: {codec_name!r}")
        if keys.dtype == torch.uint8 and codec_name is None:
            raise ValueError("LoD packed caches require an explicit codec name")
        for codec in cls._codecs:
            if codec_name is not None and codec.name != codec_name:
                continue
            if codec.matches(keys, head_dim):
                s_kb, s_kt, s_kd, k_blk = codec.resolve_geometry(
                    keys, head_dim, default_block_size
                )
                return codec, s_kb, s_kt, s_kd, k_blk
        raise ValueError(
            f"Unsupported KV/Index cache tensor for LoD: shape={tuple(keys.shape)}, "
            f"dtype={keys.dtype}, head_dim={head_dim}"
        )


def _matches_dense_kv(keys: torch.Tensor, head_dim: int) -> bool:
    return (
        keys.ndim == 3
        and keys.shape[2] == head_dim
        and keys.dtype
        in (
            torch.float32,
            torch.float16,
            torch.bfloat16,
            torch.float8_e4m3fn,
            torch.float8_e4m3fnuz,
            torch.float8_e5m2,
            torch.float8_e5m2fnuz,
        )
    )


def _resolve_dense_kv(
    keys: torch.Tensor, head_dim: int, default_block_size: int
) -> tuple[int, int, int, int]:
    return keys.stride(0), keys.stride(1), keys.stride(2), int(keys.shape[1])


def _matches_dsa_fp8_132b(keys: torch.Tensor, head_dim: int) -> bool:
    return (
        keys.dtype == torch.uint8
        and keys.ndim == 3
        and head_dim == 128
        and keys.shape[2] == 132
    )


def _resolve_dsa_fp8_132b(
    keys: torch.Tensor, head_dim: int, default_block_size: int
) -> tuple[int, int, int, int]:
    if not keys.is_contiguous() or keys.stride(0) != keys.shape[1] * 132:
        raise ValueError("LoD DSA block-planar cache requires canonical block stride")
    return keys.stride(0), keys.stride(1), keys.stride(2), int(keys.shape[1])


def _matches_dsa_mxfp4_68b(keys: torch.Tensor, head_dim: int) -> bool:
    return (
        keys.dtype == torch.uint8
        and keys.ndim == 3
        and head_dim == 128
        and keys.shape[2] == 68
    )


def _resolve_dsa_mxfp4_68b(
    keys: torch.Tensor, head_dim: int, default_block_size: int
) -> tuple[int, int, int, int]:
    if not keys.is_contiguous():
        raise ValueError("LoD MXFP4 token records require contiguous allocation")
    return keys.stride(0), keys.stride(1), keys.stride(2), int(keys.shape[1])


LoDKVCodecRegistry.register(
    LoDKVCodec(
        name="dense",
        matches=_matches_dense_kv,
        resolve_geometry=_resolve_dense_kv,
        triton_load_k_tile=_lod_default_load_k_tile,
    ),
    prepend=False,
)
LoDKVCodecRegistry.register(
    LoDKVCodec(
        name="dsa_fp8_132b_e4m3fn",
        matches=_matches_dsa_fp8_132b,
        resolve_geometry=_resolve_dsa_fp8_132b,
        triton_load_k_tile=_lod_dsa_fp8_132b_load_k_tile,
    ),
    prepend=False,
)
LoDKVCodecRegistry.register(
    LoDKVCodec(
        name="dsa_fp8_132b_e4m3fnuz",
        matches=_matches_dsa_fp8_132b,
        resolve_geometry=_resolve_dsa_fp8_132b,
        triton_load_k_tile=_lod_dsa_fp8_132b_fnuz_load_k_tile,
    ),
    prepend=False,
)
LoDKVCodecRegistry.register(
    LoDKVCodec(
        name="dsa_mxfp4_68b",
        matches=_matches_dsa_mxfp4_68b,
        resolve_geometry=_resolve_dsa_mxfp4_68b,
        triton_load_k_tile=_lod_dsa_mxfp4_68b_load_k_tile,
    ),
    prepend=False,
)
