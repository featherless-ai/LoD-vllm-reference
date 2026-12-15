# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Full-attention native cache binding and Triton backend dispatch."""

import torch

from vllm.config.attention import FullAttLoDConfig

from .full_attn import FullAttLoDState
from .full_chunks import FullAttLoDChunkCache
from .prefill import FullAttLoDPrefill
from .reservation import FULL_LOD_DECODE_CAPACITY, FULL_LOD_SEGMENTS, LoDReservation
from .selector import FullAttLoDSelector
from .session import FullAttLoDSession


class FullAttLoDBinding:
    """Own side buffers, never native KV storage or a secondary block table.

    Bind after KV planning, before warmup/capture. Rebinding replaces workspaces
    and requires graph recapture. Summaries are published after native writes;
    chunks may use physical cached storage or query-local page reductions.
    Incremental publication requires exclusive scheduler write ownership and
    no externally imported KV. Integrations with KV transfer must leave it off.
    Only explicitly supported configurations are accepted. Unless reservation
    is explicitly disabled, budgeting includes every unprofiled buffer.
    """

    def __init__(
        self,
        config: FullAttLoDConfig,
        *,
        max_tokens: int,
        max_queries: int,
        heads: int,
        kv_heads: int,
        head_dim: int,
        query_dtype: torch.dtype,
        scale: float,
        query_tile: int = 16,
        incremental: bool = False,
        decode_capacity: int = FULL_LOD_DECODE_CAPACITY,
        share_fast_scratch: bool = False,
        reserve_fast_scratch: bool = True,
    ):
        if (
            not config.page_enabled
            or not config.chunk_enabled
            or config.page_cache_policy != "cache"
            or config.centroid_enabled
            or config.centroid_assignment_mode != "dot"
            or config.routing_population_weight
            or config.centroid_refinement_cap is not None
            or config.refinement != "token"
        ):
            raise NotImplementedError(
                "Full LoD Triton currently requires cached pages and enabled chunks, "
                "no centroids (default assignment/cap/topk weighting), "
                "and token refinement"
            )
        if any(
            type(x) is not int or x <= 0
            for x in (
                max_tokens,
                max_queries,
                heads,
                kv_heads,
                head_dim,
                query_tile,
                decode_capacity,
            )
        ):
            raise ValueError("Full LoD binding dimensions must be positive integers")
        if query_dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError("Full LoD requires floating native queries")
        if any(
            type(x) is not bool
            for x in (incremental, share_fast_scratch, reserve_fast_scratch)
        ):
            raise ValueError("Full LoD boolean flags must be bool")
        self.incremental = incremental
        self.config = config
        self.max_tokens, self.max_queries = max_tokens, max_queries
        self.heads, self.kv_heads, self.head_dim = heads, kv_heads, head_dim
        self.query_dtype, self.scale = query_dtype, scale
        self.tile = min(query_tile, max_queries)
        self.decode_capacity = min(max_queries, decode_capacity)
        self.share_fast_scratch = share_fast_scratch
        self.reserve_fast_scratch = reserve_fast_scratch
        window = config.chunk_size * config.window_chunks
        self.selected_pages = ((max_tokens + window - 1) // window) * config.top_pages
        self.prefill = None
        self.cache = None
        self.keys = self.values = None
        self.fast = None
        if self.config.uses_threshold and not self.supports_fast:
            raise NotImplementedError(
                "Full LoD threshold routing requires the fast path (head_dim=512, "
                "incremental=True, page_size=16, chunk_size=64, cached bf16 summaries)"
            )

    @property
    def supports_fast(self) -> bool:
        """Accept 16-page / 64-chunk cached BF16 3-tier geometries on D=512.

        Supports configurable window_chunks in {8, 16, 32}, top_chunks in
        1..min(window_chunks, 16), top_pages in 1..(top_chunks * 4), 64-token-
        aligned sink_tokens, 16-token-aligned local_tokens >= 128 and
        min_active_tokens, routing_key_scaling in {'rms', 'mean'},
        residual_key_scaling in {'mean', 'rms', 'none'}, and any rms_scale_max.
        """
        c = self.config
        return (
            self.incremental
            and self.head_dim == 512
            and self.query_dtype in (torch.float16, torch.bfloat16)
            and self.heads % self.kv_heads == 0
            and (self.heads // self.kv_heads) & (self.heads // self.kv_heads - 1) == 0
            and c.page_size == 16
            and c.chunk_size == 64
            and c.window_chunks in (8, 16, 32)
            and 1 <= c.top_chunks <= min(c.window_chunks, 16)
            and 1 <= c.top_pages <= c.top_chunks * 4
            and c.chunk_cache_policy == "cache"
            and c.summary_dtype == "bf16"
            and c.routing_key_scaling in ("rms", "mean")
            and c.residual_key_scaling in ("mean", "rms", "none")
            and (c.rms_scale_max is None or c.rms_scale_max >= 1.0)
            and c.routing_mode in ("topk", "threshold")
            and c.prefill_routing_mode in (None, "topk", "threshold")
            and c.decode_routing_mode in (None, "topk", "threshold")
            and c.page_routing_mode in ("topk", "threshold")
            and c.threshold_rule in ("region", "entry")
            and c.sink_tokens >= 0
            and c.sink_tokens % 64 == 0
            and c.local_tokens >= 128
            and c.local_tokens % 16 == 0
            and c.min_active_tokens >= c.sink_tokens + c.local_tokens + 256
            and c.min_active_tokens % 16 == 0
            and (
                c.adaptive_min_active_tokens is None
                or (
                    c.adaptive_min_active_tokens >= c.min_active_tokens
                    and c.adaptive_min_active_tokens % 16 == 0
                )
            )
        )

    def unbind(self) -> None:
        """Release native views and side storage when the runner tears down.

        Any graph referencing this binding must be discarded before reuse.
        """
        if self.fast is not None and self.share_fast_scratch:
            from .full_fast import clear_shared_3d_scratch

            clear_shared_3d_scratch()
        self.cache = self.keys = self.values = self.prefill = self.fast = None

    def reservation(self, allocation_block_size: int) -> LoDReservation | None:
        """Reserve logical bytes before allocation without changing native layout.

        A validity counter per *page* conservatively covers one per kernel block
        even if the engine splits allocation blocks. No full-batch output buffer
        is needed: the backend supplies its normal attention output tensor.
        """
        c = self.config
        if type(allocation_block_size) is not int or allocation_block_size <= 0:
            raise ValueError("Full LoD allocation block size must be positive")
        if (
            c.chunk_cache_policy == "cache"
            and c.chunk_size % allocation_block_size
            and allocation_block_size % c.chunk_size
        ):
            raise ValueError("Full LoD cached chunks must align with allocation blocks")
        if allocation_block_size % c.page_size:
            raise ValueError("Full LoD pages must divide native allocation blocks")
        if not c.reserve_kv_memory:
            return None
        summary_bytes = 2 if c.summary_dtype == "bf16" else 4
        query_bytes = 4 if self.query_dtype == torch.float32 else 2
        fixed = (
            self.tile
            * self.heads
            * (self.head_dim * (4 + query_bytes) + self.selected_pages * 4)
        )
        fixed += self.tile * 8  # tile request IDs and causal lengths
        per_page = self.kv_heads * (2 * self.head_dim * summary_bytes + 8) + 4
        if c.chunk_cache_policy == "cache":
            # A split kernel block can be as small as one page. Spanning chunks
            # need one slot per kernel block (leader identity), including owners.
            # Reserve that upper bound; bind may pack fewer slots on larger blocks.
            per_page += self.kv_heads * (self.head_dim * summary_bytes + 8) + 4
        if self.supports_fast:
            # Reference chunks retain V as well as K. Reserve per kernel page
            # even when the parent allocator uses larger, virtually split blocks.
            per_page = max(per_page, self.kv_heads * (8 * self.head_dim + 8))
            if self.reserve_fast_scratch:
                fast_scratch = (
                    self.decode_capacity
                    * self.heads
                    * FULL_LOD_SEGMENTS
                    * (self.head_dim + 2)
                    * 4
                )
                if c.uses_threshold:
                    fast_scratch += self.max_queries * self.heads * 33 * 4
                fixed = max(fixed, fast_scratch)
            elif self.share_fast_scratch:
                fixed = 0
        return LoDReservation(
            fixed,
            allocation_block_size // c.page_size * per_page,
            allocation_block_size,
        )

    def bind(
        self,
        cache: torch.Tensor,
        *,
        fp8_dtype: torch.dtype | None = None,
        max_tokens: int | None = None,
    ):
        """Bind logical [blocks, heads, tokens, 2*D] native packed cache views."""
        if (
            cache.ndim != 4
            or cache.shape[1] != self.kv_heads
            or cache.shape[-1] != 2 * self.head_dim
            or cache.shape[2] % self.config.page_size
        ):
            raise ValueError("Full LoD native Triton cache geometry mismatch")
        # Auto-fit may reduce model context after the reservation was made.
        # Shrinking windows is safe; increasing beyond the budget is not.
        max_tokens = self.max_tokens if max_tokens is None else max_tokens
        if type(max_tokens) is not int or not 0 < max_tokens <= self.max_tokens:
            raise ValueError("Full LoD bound context exceeds reserved capacity")
        window = self.config.chunk_size * self.config.window_chunks
        selected_pages = ((max_tokens + window - 1) // window) * self.config.top_pages
        native = cache.transpose(1, 2)
        if fp8_dtype is not None:
            native = native.view(fp8_dtype)
        keys, values = native.split(self.head_dim, dim=-1)
        if self.supports_fast and cache.shape[2] == 16:
            from .full_fast import FullAttLoDFast

            packed = cache if fp8_dtype is None else cache.view(fp8_dtype)
            fast = FullAttLoDFast(
                packed,
                heads=self.heads,
                max_tokens=max_tokens,
                max_queries=self.max_queries,
                decode_capacity=self.decode_capacity,
                share_scratch=self.share_fast_scratch,
                config=self.config,
            )
            self.keys, self.values, self.cache = keys, values, cache
            self.fast, self.prefill = fast, None
            return
        if self.config.uses_threshold:
            raise NotImplementedError(
                "Full LoD threshold routing requires 16-token physical cache blocks "
                "on the fast path"
            )
        c = self.config
        state = FullAttLoDState(
            cache.shape[0],
            cache.shape[2],
            c.page_size,
            self.kv_heads,
            self.head_dim,
            self.head_dim,
            self.tile,
            self.heads,
            selected_pages,
            cache.device,
            summary_dtype=torch.bfloat16
            if c.summary_dtype == "bf16"
            else torch.float32,
        )
        chunk_cache = (
            FullAttLoDChunkCache(state, max_tokens, c.chunk_size)
            if c.chunk_cache_policy == "cache"
            else None
        )
        selector = FullAttLoDSelector(
            state,
            max_tokens,
            chunk_size=c.chunk_size,
            window_chunks=c.window_chunks,
            top_chunks=c.top_chunks,
            top_pages=c.top_pages,
            key_scaling=c.routing_key_scaling,
            rms_scale_max=c.rms_scale_max,
            chunk_cache=chunk_cache,
        )
        session = FullAttLoDSession(
            state,
            selector,
            scale=self.scale,
            residual=c.residual_key_scaling,
            sink_tokens=c.sink_tokens,
            local_tokens=c.local_tokens,
            min_active_tokens=c.min_active_tokens,
            rms_scale_max=c.rms_scale_max,
        )
        prefill = FullAttLoDPrefill(
            session,
            self.max_queries,
            query_dtype=self.query_dtype,
            allocate_output=False,
        )
        # Publish together only after validation/allocation succeeds.
        self.keys, self.values, self.prefill, self.cache = keys, values, prefill, cache
        self.fast = None

    def forward(self, layer, query, cache, metadata, output):
        """Run after native KV writes on the same stream, with caller-owned output."""
        if (self.prefill is None and self.fast is None) or cache is not self.cache:
            raise ValueError("Full LoD cache must be bound before forward/capture")
        if (
            metadata.causal is not True
            or metadata.mm_prefix_range_tensor is not None
            or getattr(metadata, "rswa_prefix_lens", None) is not None
            or getattr(metadata, "rswa_window", None) is not None
        ):
            raise NotImplementedError(
                "Full LoD requires causal text-only attention "
                "without extra window masks"
            )
        if self.fast is not None:
            fp8 = self.keys.element_size() == 1
            self.fast.maintain(
                metadata,
                key_scale=layer._k_scale_float if fp8 else 1.0,
                value_scale=layer._v_scale_float if fp8 else 1.0,
            )
            n = metadata.num_actual_tokens
            self.fast.attend(
                query[:n],
                metadata,
                output[:n],
                scale=self.scale,
                key_scale=layer._k_scale,
                value_scale=layer._v_scale,
            )
            return output
        if self.keys.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            self.prefill.session.key_scale = layer._k_scale
            self.prefill.session.value_scale = layer._v_scale
        n = metadata.num_actual_tokens
        self.prefill.forward(
            query[:n],
            self.keys,
            self.values,
            metadata.block_table,
            metadata.query_start_loc,
            metadata.seq_lens,
            output=output[:n],
            written_slots=metadata.slot_mapping[:n] if self.incremental else None,
        )
        return output
