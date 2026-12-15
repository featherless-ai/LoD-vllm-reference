# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Page statistics in request-local or parent-physical-block-indexed storage."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from vllm.triton_utils import tl, triton

from .codecs import LoDKVCodecRegistry
from .refine import _lod_index_scale, lod_index_scale_mode

if TYPE_CHECKING:
    from .config import LoDGeometry


@triton.jit
def _lod_page_statistics(
    K,
    Table,
    Lengths,
    Previous,
    KeyScale,
    Sums,
    RMS,
    Counts,
    Representatives,
    MeanRMS,
    KB: tl.constexpr,
    KT: tl.constexpr,
    KD: tl.constexpr,
    TABLE_STRIDE: tl.constexpr,
    TABLE_COLS: tl.constexpr,
    BLOCKS: tl.constexpr,
    D: tl.constexpr,
    TD: tl.constexpr,
    B: tl.constexpr,
    P: tl.constexpr,
    PAGES: tl.constexpr,
    MAX_TOKENS: tl.constexpr,
    PHYSICAL: tl.constexpr,
    APPEND: tl.constexpr,
    SCALE_MODE: tl.constexpr,
    USE_RMS: tl.constexpr,
    CLAMP: tl.constexpr,
    LOAD: tl.constexpr,
    WRITE_MEAN_RMS: tl.constexpr = False,
):
    program = tl.program_id(0).to(tl.int64)
    row = program // PAGES
    page = program % PAGES
    start = page * P
    length = tl.minimum(tl.maximum(tl.load(Lengths + row), 0), MAX_TOKENS)
    if APPEND:  # noqa: SIM102 - compile out previous-length reads when disabled.
        # Revisit the incomplete boundary and clear tails even on truncation.
        if page < tl.minimum(tl.maximum(tl.load(Previous + row), 0), length) // P:
            return
    count = tl.minimum(P, tl.maximum(length - start, 0))
    if PHYSICAL:
        physical = row
    else:
        physical = tl.load(
            Table + row * TABLE_STRIDE + start // B,
            mask=(count > 0) & (start // B < TABLE_COLS),
            other=-1,
        ).to(tl.int64)
        count = tl.where((physical >= 0) & (physical < BLOCKS), count, 0)
    out = row * PAGES + page
    dim = tl.arange(0, TD)
    if count <= 0:
        # The optional output may be newly supplied even for an empty page.
        if WRITE_MEAN_RMS:
            tl.store(MeanRMS + out, 0.0)
        if tl.load(Counts + out) != 0:
            tl.store(Sums + out * D + dim, 0.0, mask=dim < D)
            tl.store(RMS + out, 0.0)
            tl.store(Counts + out, 0)
            tl.store(Representatives + out * D + dim, 0.0, mask=dim < D)
        return
    token = tl.arange(0, P)
    valid = token < count
    offset = start % B + token
    key = LOAD(K, physical, offset, dim, valid, dim < D, KB, KT, KD, D)
    if SCALE_MODE != 0:
        key *= _lod_index_scale(KeyScale, physical * B + offset, valid, SCALE_MODE)[
            :, None
        ]
    sums = tl.sum(key, 0)
    rms = tl.sum(tl.sqrt(tl.sum(key * key, 1) / D), 0)
    mean_rms = rms / tl.maximum(count, 1)
    mean = sums / tl.maximum(count, 1)
    if USE_RMS:
        ratio = mean_rms / tl.maximum(tl.sqrt(tl.sum(mean * mean, 0) / D), 1.0e-30)
        if CLAMP > 0:
            ratio = tl.minimum(tl.maximum(ratio, 1.0), CLAMP)
        mean *= ratio
    tl.store(Sums + out * D + dim, sums, mask=dim < D)
    tl.store(RMS + out, rms)
    if WRITE_MEAN_RMS:
        tl.store(MeanRMS + out, mean_rms)
    tl.store(Counts + out, count)
    tl.store(Representatives + out * D + dim, mean, mask=dim < D)


class LoDPageBuffers:
    """Fixed-address page summaries with explicit per-tier storage policy.

    ``rebuild`` policy allocates [batch_size, ceil(max_tokens/page_size), ...].
    ``cache`` policy requires num_blocks and allocates
    [num_blocks, kernel_block_size/page_size, ...], keyed by the parent physical
    block IDs. Use ``rebuild_physical`` for this policy, not a second block table.

    FP32 raw sums/RMS sums support subsequent chunk/centroid aggregation; routing
    representatives use the configured BF16 or FP32 dtype. Native FP8 scales are
    explicit. Packed caches require a named codec and contain their own scales.
    Buffers must be allocated before capture and updated on the consumer stream.
    """

    def __init__(
        self,
        batch_size: int,
        max_tokens: int,
        head_dim: int,
        config: LoDGeometry,
        device: torch.device,
        *,
        num_blocks: int | None = None,
        codec_name: str | None = None,
    ):
        if any(
            type(x) is not int or x <= 0 for x in (batch_size, max_tokens, head_dim)
        ):
            raise ValueError("LoD page dimensions must be positive integers")
        if config.page_size * (1 << (head_dim - 1).bit_length()) > 65536:
            raise ValueError("LoD page reduction tile exceeds 65536 elements")
        self.config = config
        self.batch_size, self.max_tokens, self.head_dim = (
            batch_size,
            max_tokens,
            head_dim,
        )
        self.codec_name = codec_name
        self.physical = config.page_cache_policy == "cache"
        if self.physical:
            if type(num_blocks) is not int or num_blocks <= 0:
                raise ValueError("LoD cached pages require positive num_blocks")
            rows, pages = num_blocks, config.pages_per_kernel_block
        else:
            rows, pages = (
                batch_size,
                (max_tokens + config.page_size - 1) // config.page_size,
            )
        if rows * pages > 2147483647:
            raise ValueError("LoD page launch exceeds the flattened grid limit")
        self.key_sum = torch.zeros(
            (rows, pages, head_dim), device=device, dtype=torch.float32
        )
        self.key_rms_sum = torch.zeros(
            (rows, pages), device=device, dtype=torch.float32
        )
        self.count = torch.zeros((rows, pages), device=device, dtype=torch.int32)
        dtype = torch.bfloat16 if config.summary_dtype == "bf16" else torch.float32
        self.representatives = torch.zeros(
            (rows, pages, head_dim), device=device, dtype=dtype
        )

    def _update(
        self,
        keys: torch.Tensor,
        lengths: torch.Tensor,
        table: torch.Tensor | None,
        previous: torch.Tensor | None,
        key_scale: torch.Tensor | None,
        mean_rms_out: torch.Tensor | None = None,
    ) -> LoDPageBuffers:
        cfg = self.config
        if mean_rms_out is not None and (
            mean_rms_out.shape != self.key_rms_sum.shape
            or mean_rms_out.dtype != torch.float32
            or mean_rms_out.device != self.key_rms_sum.device
            or not mean_rms_out.is_contiguous()
            or mean_rms_out.data_ptr() == self.key_rms_sum.data_ptr()
        ):
            raise ValueError(
                "LoD mean RMS output must be separate contiguous FP32 page storage"
            )
        codec, kb, kt, kd, block = LoDKVCodecRegistry.resolve(
            keys, self.head_dim, cfg.kernel_block_size, codec_name=self.codec_name
        )
        if block != cfg.kernel_block_size:
            raise ValueError("LoD page cache block size differs from parent geometry")
        rows = self.count.shape[0] if self.physical else lengths.numel()
        if lengths.shape != (rows,) or rows > self.count.shape[0]:
            raise ValueError("LoD page lengths must match active rows")
        metadata = [lengths]
        if self.physical:
            if keys.shape[0] != rows:
                raise ValueError("LoD physical page capacity differs from native cache")
        else:
            if (
                table is None
                or table.ndim != 2
                or table.shape[0] < rows
                or table.shape[1] * block < self.max_tokens
                or table.stride(1) != 1
            ):
                raise ValueError(
                    "LoD page table is too small for request-local capacity"
                )
            metadata.append(table)
        if previous is not None:
            if self.physical or previous.shape != (rows,):
                raise ValueError("LoD append lengths require request-local rows")
            metadata.append(previous)
        if any(t.dtype not in (torch.int32, torch.int64) for t in metadata):
            raise ValueError("LoD page metadata must use integer tensors")
        if not lengths.is_contiguous() or (
            previous is not None and not previous.is_contiguous()
        ):
            raise ValueError("LoD page lengths must be contiguous")
        if not keys.is_cuda or any(
            t.device != self.key_sum.device for t in (keys, *metadata)
        ):
            raise ValueError("LoD page tensors must share one GPU")
        if torch.accelerator.current_device_index() != keys.device.index:
            raise ValueError("LoD page workspace GPU must be current")
        if keys.dtype == torch.uint8:
            if key_scale is not None:
                raise ValueError("LoD packed codecs already apply their own scales")
            mode = 0
        else:
            mode = lod_index_scale_mode(keys, key_scale)
        if rows:
            _lod_page_statistics[(rows * self.count.shape[1],)](
                keys,
                lengths if table is None else table,
                lengths,
                lengths if previous is None else previous,
                keys if key_scale is None else key_scale,
                self.key_sum,
                self.key_rms_sum,
                self.count,
                self.representatives,
                self.key_rms_sum if mean_rms_out is None else mean_rms_out,
                kb,
                kt,
                kd,
                0 if table is None else table.stride(0),
                0 if table is None else table.shape[1],
                keys.shape[0],
                self.head_dim,
                triton.next_power_of_2(self.head_dim),
                block,
                cfg.page_size,
                self.count.shape[1],
                block if self.physical else self.max_tokens,
                self.physical,
                previous is not None,
                mode,
                cfg.key_scaling == "rms",
                cfg.rms_scale_max or 0.0,
                codec.triton_load_k_tile,
                mean_rms_out is not None,
            )
        return self

    def rebuild(
        self,
        keys: torch.Tensor,
        block_table: torch.Tensor,
        visible_lengths: torch.Tensor,
        previous_lengths: torch.Tensor | None = None,
        *,
        key_scale: torch.Tensor | None = None,
        mean_rms_out: torch.Tensor | None = None,
    ) -> LoDPageBuffers:
        """Update request-local pages with replay-variable causal lengths.

        Append mode assumes unchanged slot/prefix ownership and monotone lengths.
        On recycling, truncation or prefix replacement, rebuild without previous
        lengths. Consumers must mask pages beyond each request's visible length.
        Optional mean_rms_out receives constituent-token mean RMS in the same
        pass; append mode leaves skipped prefix entries untouched, so callers
        must retain that output across append updates just like page statistics.
        """
        if self.physical:
            raise ValueError("LoD cached pages require rebuild_physical")
        return self._update(
            keys,
            visible_lengths,
            block_table,
            previous_lengths,
            key_scale,
            mean_rms_out,
        )

    def rebuild_physical(
        self,
        keys: torch.Tensor,
        valid_tokens: torch.Tensor,
        *,
        key_scale: torch.Tensor | None = None,
    ) -> LoDPageBuffers:
        """Rebuild physical summaries after native writes, before any cache reader.

        Valid token counts are per physical block. This baseline recomputes all
        blocks; it does not yet skip sealed prefix pages or transfer side state.
        """
        if not self.physical:
            raise ValueError("LoD request-local pages require rebuild")
        return self._update(keys, valid_tokens, None, None, key_scale)
