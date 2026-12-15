# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Layer-owned LoD pipelines with fixed buffers and explicit cache ownership."""

import math

import torch

from vllm.triton_utils import tl, triton

from .admission import LoDCentroidAdmission
from .codecs import LoDKVCodecRegistry
from .decode import LoDKVDecodeWorkspace
from .full_attn import FullAttLoDState
from .refine import LOD_INDEX_FLOAT_DTYPES, _lod_index_scale, lod_index_scale_mode
from .selector import FullAttLoDSelector, SparseAttLoDSelector


class FullAttLoDSession:
    """Compose dense GQA summary maintenance, two-tier selection and attention.

    Summaries are published after native KV writes on the same stream. The
    default rebuild handles arbitrary cache imports. Explicit written slots
    opt into incremental page publication; query starts also make cached chunk
    publication incremental. Both paths support fixed-address graph replay.
    State and selector must be allocated before capture for the exact query
    batch geometry. One session belongs to one layer/cache and one stream;
    never interleave writes from multiple owners. Differently sized query tiles
    require separate sessions. The session RMS clamp applies to residual keys;
    routing uses the selector's independently configured clamp.

    Decode and prefill both use per-query *causal* visible lengths. Prefill must
    not substitute the request's final length for earlier query positions.
    Native KV can contain later tokens: partial pages are always read exactly,
    and routing sees only complete pages below each query's visible length.

    The caller guarantees valid block mappings and lengths <= selector.max_tokens.
    Engine/backend integration, packed cache adapters, MLA-specific layouts,
    centroid routing and configurable refinement modes are not provided here.
    """

    def __init__(
        self,
        state: FullAttLoDState,
        selector: FullAttLoDSelector,
        *,
        scale: float,
        residual: str = "mean",
        sink_tokens: int = 0,
        local_tokens: int = 0,
        min_active_tokens: int = 0,
        rms_scale_max: float | None = None,
        key_scale: torch.Tensor | None = None,
        value_scale: torch.Tensor | None = None,
    ):
        if selector.state is not state:
            raise ValueError("LoD session selector must share its attention state")
        if residual not in ("mean", "rms", "none") or not math.isfinite(scale):
            raise ValueError(
                "LoD session requires finite scale and valid residual policy"
            )
        if any(
            type(x) is not int or x < 0
            for x in (
                sink_tokens,
                local_tokens,
                min_active_tokens,
            )
        ):
            raise ValueError("LoD session token bounds must be nonnegative integers")
        if rms_scale_max is not None and (
            not math.isfinite(rms_scale_max) or rms_scale_max < 1
        ):
            raise ValueError("LoD session RMS clamp must be finite and >= 1")
        self.state = state
        self.selector = selector
        self.scale = scale
        self.residual = residual
        self.sink_tokens = sink_tokens
        self.local_tokens = local_tokens
        self.min_active_tokens = min_active_tokens
        self.rms_scale_max = rms_scale_max
        # Capture keeps these addresses fixed; update scale values in-place.
        self.key_scale = key_scale
        self.value_scale = value_scale

    def maintain(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        valid_tokens: torch.Tensor,
        *,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor | None = None,
        written_slots: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
    ) -> None:
        """Publish physical pages and optional chunks once before query tiles.

        Slots opt into incremental pages under ``state.rebuild``'s ownership
        contract. Omitting them retains the conservative whole-pool rebuild.
        Cached chunks require final per-request lengths, not per-query causal
        lengths; queries ending inside a cached chunk use a causal page fallback.
        Supplying query starts as well as slots also updates only written
        chunks; otherwise chunk maintenance retains its full rebuild.
        """
        cache = self.selector.chunk_cache
        if cache is not None and seq_lens is None:
            raise ValueError("LoD cached chunks require per-request sequence lengths")
        self.state.rebuild(
            keys,
            values,
            valid_tokens,
            key_scale=self.key_scale,
            value_scale=self.value_scale,
            written_slots=written_slots,
        )
        if cache is not None:
            cache.rebuild(
                block_table,
                seq_lens,
                query_start_loc=query_start_loc if written_slots is not None else None,
                num_query_tokens=0 if written_slots is None else written_slots.numel(),
            )

    def forward_decode(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        visible_lengths: torch.Tensor,
        valid_tokens: torch.Tensor,
        *,
        request_seq_lens: torch.Tensor | None = None,
        written_slots: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the complete dense two-tier pipeline into borrowed FP32 output.

        ``valid_tokens`` holds token counts per physical block, not per request.
        Cached chunk selectors additionally require ``request_seq_lens`` with
        final lengths for each block-table row. Rebuilt chunks need no extra input.
        Metadata and input tensor addresses must stay stable for graph replay.
        All kernels use device-side lengths; no decode host synchronization or
        workspace allocation occurs here. Optional written slots follow the
        same incremental publication contract as ``maintain``.
        """
        self.maintain(
            keys,
            values,
            valid_tokens,
            block_table=block_table,
            seq_lens=request_seq_lens,
            written_slots=written_slots,
            query_start_loc=query_start_loc,
        )
        return self.select_and_attend(
            queries, keys, values, block_table, requests, visible_lengths
        )

    def select_and_attend(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        visible_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Consume prepared summaries for one causal tile without rebuilding.

        The caller must maintain summaries after native writes and must not
        mutate the cache or its scales between maintenance and these tiles.
        """
        selected = self.selector.select(queries, block_table, requests, visible_lengths)
        return self.state.attend(
            queries,
            keys,
            values,
            block_table,
            requests,
            visible_lengths,
            selected,
            scale=self.scale,
            residual=self.residual,
            sink_tokens=self.sink_tokens,
            local_tokens=self.local_tokens,
            min_active_tokens=self.min_active_tokens,
            rms_scale_max=self.rms_scale_max,
            key_scale=self.key_scale,
            value_scale=self.value_scale,
        )

    def forward_prefill(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        visible_lengths: torch.Tensor,
        valid_tokens: torch.Tensor,
        *,
        request_seq_lens: torch.Tensor | None = None,
        written_slots: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Process a fixed-size query tile using per-query causal visibility.

        The scheduler splits larger prefills into tiles sized for this session.
        Padding queries must have zero visible length and yield zero output.
        """
        return self.forward_decode(
            queries,
            keys,
            values,
            block_table,
            requests,
            visible_lengths,
            valid_tokens,
            request_seq_lens=request_seq_lens,
            written_slots=written_slots,
            query_start_loc=query_start_loc,
        )


@triton.jit
def _lod_index_summaries(
    K,
    Valid,
    Means,
    RMS,
    Counts,
    KScale,
    SCALE_MODE: tl.constexpr,
    B: tl.constexpr,
    P: tl.constexpr,
    D: tl.constexpr,
    TD: tl.constexpr,
):
    block = tl.program_id(0).to(tl.int64)
    page = tl.program_id(1)
    token = tl.arange(0, P)
    dim = tl.arange(0, TD)
    count = tl.minimum(
        P, tl.maximum(tl.minimum(tl.load(Valid + block), B) - page * P, 0)
    )
    key = tl.load(
        K + (block * B + page * P + token[:, None]) * D + dim[None, :],
        mask=(token[:, None] < count) & (dim[None, :] < D),
        other=0.0,
    ).to(tl.float32)
    key *= _lod_index_scale(
        KScale, block * B + page * P + token, token < count, SCALE_MODE
    )[:, None]
    offset = block * (B // P) + page
    divisor = tl.maximum(count, 1)
    tl.store(Means + offset * D + dim, tl.sum(key, 0) / divisor, mask=dim < D)
    tl.store(RMS + offset, tl.sum(tl.sqrt(tl.sum(key * key, 1) / D), 0) / divisor)
    tl.store(Counts + offset, count)


class SparseAttLoDSession:
    """Layer-owned dense index summary rebuild -> route -> refine pipeline.

    Like the dense full-attention baseline, all summaries are rebuilt after
    native KV writes, on the same stream, preventing stale physical-block reuse.
    This supports page routing, optionally pruned by chunks, with the
    selector's explicit token/page/direct refinement modes. Summary-only
    selection skips exact keys but maintenance still reads native KV.
    Optional centroid admission applies a bounded step budget per maintenance
    call, before routing, from explicit immutable-prefix metadata. Incremental
    page/chunk maintenance, prefix snapshots and model scheduling remain distinct
    work.
    The session's codec_name selects the legacy full-cache FP32 decode adapter.
    A codec_name on the selector instead loads packed tiles directly for
    request-local page routing, without a decoded allocation/pass. These paths
    are mutually exclusive; direct packed chunk pruning is not yet enabled.
    Centroid admission uses the same direct codec and owned native block table.
    No configuration mode is silently ignored.

    The selector fixes the query tile shape. Scheduler inputs include per-query
    causal lengths and per-physical-block valid token counts. Returned logical
    block IDs share the selector's storage and expire at its next invocation.
    """

    def __init__(
        self,
        selector: SparseAttLoDSelector,
        num_blocks: int,
        *,
        summary_dtype: torch.dtype = torch.bfloat16,
        key_scale: torch.Tensor | None = None,
        codec_name: str | None = None,
        request_capacity: int | None = None,
        defer_chunk_cache: bool = False,
        centroid_admission: LoDCentroidAdmission | None = None,
        centroid_null_block_id: int | None = None,
    ):
        if type(num_blocks) is not int or num_blocks <= 0:
            raise ValueError("LoD sparse session requires positive block capacity")
        if summary_dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("LoD sparse session summaries must be bf16 or fp32")
        if selector.page_size * (1 << (selector.head_dim - 1).bit_length()) > 65536:
            raise ValueError("LoD sparse session summary tile exceeds 65536 elements")
        if selector.block_size // selector.page_size > 65535:
            raise ValueError("LoD sparse summary page grid exceeds 65535")
        if type(defer_chunk_cache) is not bool or (
            defer_chunk_cache
            and (selector.summary_policy != "rebuild" or codec_name is not None)
        ):
            raise ValueError("LoD deferred chunks require native request-local pages")
        if centroid_admission is not None:
            if (
                selector.centroid_router is None
                or centroid_admission.progress is not selector.centroid_router.progress
                or type(centroid_null_block_id) is not int
                or not -1 <= centroid_null_block_id < num_blocks
            ):
                raise ValueError(
                    "LoD session centroid admission/router/null-policy mismatch"
                )
        elif centroid_null_block_id is not None:
            raise ValueError("LoD centroid null policy requires admission")
        if (
            selector.codec_name is not None
            and centroid_admission is not None
            and selector.block_size % centroid_admission.progress.unit_tokens
        ):
            raise ValueError("LoD direct centroid units must fit within codec blocks")
        self.centroid_admission = centroid_admission
        self.centroid_null_block_id = centroid_null_block_id
        self.selector = selector
        self.num_blocks = num_blocks
        if selector.codec_name is not None and codec_name is not None:
            raise ValueError("Choose one LoD packed decode path")
        if (
            codec_name is not None or selector.codec_name is not None
        ) and key_scale is not None:
            raise ValueError(
                "LoD packed codecs own dequantization; do not add key_scale"
            )
        self.decoder = (
            LoDKVDecodeWorkspace(
                num_blocks,
                selector.block_size,
                selector.head_dim,
                selector.coarse_scores.device,
                codec_name=codec_name,
            )
            if codec_name is not None
            else None
        )
        self.key_scale = key_scale
        shape = (num_blocks, selector.block_size // selector.page_size)
        device = selector.coarse_scores.device
        self.pages = None
        if selector.summary_policy == "rebuild":
            from .config import LoDGeometry
            from .pages import LoDPageBuffers

            if type(request_capacity) is not int or request_capacity <= 0:
                raise ValueError("LoD request-local session requires request_capacity")
            geometry = LoDGeometry(
                allocation_block_size=selector.block_size,
                kernel_block_size=selector.block_size,
                page_size=selector.page_size,
                chunk_size=selector.page_size,
                page_cache_policy="rebuild",
                key_scaling="mean",
                summary_dtype=("bf16" if summary_dtype == torch.bfloat16 else "fp32"),
            )
            self.pages = LoDPageBuffers(
                request_capacity,
                selector.max_tokens,
                selector.head_dim,
                geometry,
                device,
                codec_name=selector.codec_name,
            )
            self.means = self.pages.representatives
            self.counts = self.pages.count
            self.rms = torch.zeros_like(self.pages.key_rms_sum)
            if not defer_chunk_cache:
                self._initialize_chunk_cache()
            return
        self.means = torch.empty(
            (*shape, selector.head_dim), device=device, dtype=summary_dtype
        )
        self.rms = torch.empty(shape, device=device, dtype=torch.float32)
        self.counts = torch.zeros(shape, device=device, dtype=torch.int32)
        self._initialize_chunk_cache()

    def bind_request_local_blocks(self, num_blocks: int) -> None:
        """Attach native pool capacity without reallocating profiled slot buffers.

        Physical chunk arrays are allocated here, outside capture, and charged
        to the per-block reservation rather than model-load profiling. Rebinding
        requires recapture; publishing happens only after allocation succeeds.
        """
        if (
            self.pages is None
            or self.decoder is not None
            or type(num_blocks) is not int
            or num_blocks <= 0
        ):
            raise ValueError(
                "LoD request-local binding requires native positive capacity"
            )
        if (
            self.centroid_admission is not None
            and self.centroid_null_block_id >= num_blocks
        ):
            raise ValueError("LoD centroid null block exceeds rebound capacity")
        # Reuse a same-capacity physical workspace rather than doubling its
        # peak memory during rebind. The next maintenance refreshes its contents.
        if num_blocks == self.num_blocks and self.selector.chunk_cache is not None:
            self.invalidate_centroids()
            return
        self._initialize_chunk_cache(num_blocks)
        self.num_blocks = num_blocks
        self.invalidate_centroids()

    def invalidate_centroids(self) -> None:
        """Invalidate owned admission on pool/key/scale replacement before reuse.

        Call outside capture on the maintenance/replay stream.
        Does not release profiled buffers. A subsequent maintenance reconstructs
        the prefix even if the scheduler's row epoch has not changed. Externally
        maintained routers remain their caller's responsibility.
        """
        if self.centroid_admission is not None:
            p = self.centroid_admission.progress
            p.generation.fill_(-1)
            p.valid.zero_()

    def _initialize_chunk_cache(self, num_blocks: int | None = None) -> None:
        """Allocate physical chunk storage over either page layout before capture."""
        selector = self.selector
        if selector.chunk_size is not None and selector.chunk_cache_policy == "cache":
            from .sparse_chunks import SparseAttLoDChunkCache

            selector.chunk_cache = SparseAttLoDChunkCache(
                self.means,
                self.rms,
                self.counts,
                selector.block_size,
                selector.page_size,
                selector.max_tokens,
                selector.chunk_size,
                num_blocks=(self.num_blocks if num_blocks is None else num_blocks)
                if self.pages is not None
                else None,
            )

    def validate_admission_steps(self, admission_steps: int) -> None:
        """Validate the static scheduling bound before any maintenance GPU work."""
        if type(admission_steps) is not int or admission_steps <= 0:
            raise ValueError("LoD admission step budget must be a positive integer")
        if self.centroid_admission is None:
            if admission_steps != 1:
                raise ValueError("LoD admission step budget requires session admission")
            return
        p = self.centroid_admission.progress
        max_steps = p.max_tokens // (p.hierarchy.units * p.unit_tokens)
        if admission_steps > max_steps:
            raise ValueError("LoD admission step budget exceeds prefix capacity")

    def maintain(
        self,
        keys: torch.Tensor,
        valid_tokens: torch.Tensor | None,
        *,
        block_table: torch.Tensor | None = None,
        seq_lens: torch.Tensor | None = None,
        committed_lengths: torch.Tensor | None = None,
        generations: torch.Tensor | None = None,
        admission_steps: int = 1,
    ) -> torch.Tensor:
        """Rebuild summaries once after native writes; return the readable cache.

        Legacy packed adapters return a borrowed decoded workspace. A selector
        with a direct codec retains the parent's opaque cache, with no dense
        materialization. Multiple causal query tiles reuse the same summaries.
        admission_steps is a host scheduling bound, fixed during graph capture;
        GPU lengths still decide readiness. Extra steps do not advance coverage
        after catch-up, but still launch kernels. A large captured bound therefore
        costs work on every replay; it should not be a default hot-decode budget.
        This is a correctness baseline, not a fused long-prefix rebuild kernel.
        """
        s = self.selector
        self.validate_admission_steps(admission_steps)
        if self.centroid_admission is not None:
            if block_table is None or committed_lengths is None or generations is None:
                raise ValueError(
                    "LoD centroid maintenance requires committed-prefix metadata"
                )
        elif committed_lengths is not None or generations is not None:
            raise ValueError("LoD centroid metadata requires session admission")
        if (
            s.chunk_size is not None
            and s.chunk_cache_policy == "cache"
            and s.chunk_cache is None
        ):
            raise ValueError(
                "LoD deferred chunk cache must be bound before maintenance"
            )
        if s.chunk_cache is not None and (block_table is None or seq_lens is None):
            raise ValueError("LoD cached sparse chunks require per-request metadata")
        if valid_tokens is None and (self.pages is None or self.decoder is not None):
            raise ValueError(
                "LoD physical summaries/packed decode require valid counts"
            )
        if valid_tokens is not None and (
            valid_tokens.shape != (self.num_blocks,)
            or valid_tokens.dtype not in (torch.int32, torch.int64)
            or not valid_tokens.is_contiguous()
            or valid_tokens.device != keys.device
        ):
            raise ValueError("LoD sparse session valid-token metadata mismatch")
        if self.decoder is not None:
            keys = self.decoder.decode(keys, valid_tokens)
        direct = s.codec_name is not None
        if (
            keys.ndim != 3
            or keys.shape[0] != self.num_blocks
            or (
                not direct
                and (
                    keys.shape[1:] != (s.block_size, s.head_dim)
                    or keys.dtype not in LOD_INDEX_FLOAT_DTYPES
                    or not keys.is_contiguous()
                )
            )
            or not keys.is_cuda
            or keys.device != self.means.device
        ):
            raise ValueError(
                "LoD sparse session native cache/valid-token metadata mismatch"
            )
        if torch.accelerator.current_device_index() != keys.device.index:
            raise ValueError("LoD sparse session workspace GPU must be current")
        if direct:
            if keys.dtype != torch.uint8 or self.key_scale is not None:
                raise ValueError(
                    "LoD direct codec requires packed bytes and embedded scales"
                )
            _, _, _, _, block = LoDKVCodecRegistry.resolve(
                keys, s.head_dim, s.block_size, codec_name=s.codec_name
            )
            if block != s.block_size or block % s.sparse_size:
                raise ValueError("LoD direct codec block geometry mismatch")
            scale_mode = 0
        else:
            scale_mode = lod_index_scale_mode(keys, self.key_scale)
        if self.pages is not None:
            if block_table is None or seq_lens is None:
                raise ValueError("LoD request-local maintenance needs request metadata")
            self.pages.rebuild(
                keys,
                block_table,
                seq_lens,
                key_scale=self.key_scale,
                mean_rms_out=self.rms,
            )
        else:
            _lod_index_summaries[(self.num_blocks, s.block_size // s.page_size)](
                keys,
                valid_tokens,
                self.means,
                self.rms,
                self.counts,
                keys if self.key_scale is None else self.key_scale,
                scale_mode,
                s.block_size,
                s.page_size,
                s.head_dim,
                triton.next_power_of_2(s.head_dim),
            )
        if s.chunk_cache is not None:
            s.chunk_cache.rebuild(block_table, seq_lens)
        if self.centroid_admission is not None:
            # Summary validation/maintenance must succeed before advancing the
            # persistent prefix. Never infer this boundary from draft seq_lens.
            # Legacy full-cache decode yields FP32; direct codecs still borrow
            # opaque native packets, while native FP8 uses parent scales.
            for _ in range(admission_steps):
                self.centroid_admission.advance_native(
                    keys,
                    block_table,
                    committed_lengths,
                    generations,
                    null_block_id=self.centroid_null_block_id,
                    key_scale=self.key_scale,
                    codec_name=s.codec_name,
                )
        return keys

    def forward_decode(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        visible_lengths: torch.Tensor,
        valid_tokens: torch.Tensor,
        weights: torch.Tensor | None = None,
        *,
        request_seq_lens: torch.Tensor | None = None,
        committed_lengths: torch.Tensor | None = None,
        generations: torch.Tensor | None = None,
        admission_steps: int = 1,
    ) -> torch.Tensor:
        """Maintain summaries and select without host/device sync.

        Request-local pages and cached chunks additionally require final
        per-request sequence lengths. Per-query visible_lengths may be shorter
        (speculative decode).
        """
        keys = self.maintain(
            keys,
            valid_tokens,
            block_table=block_table,
            seq_lens=request_seq_lens,
            committed_lengths=committed_lengths,
            generations=generations,
            admission_steps=admission_steps,
        )
        return self.selector.select(
            queries,
            keys,
            self.means,
            self.rms,
            self.counts,
            block_table,
            requests,
            visible_lengths,
            weights,
            key_scale=self.key_scale,
        )

    def forward_prefill(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        block_table: torch.Tensor,
        requests: torch.Tensor,
        visible_lengths: torch.Tensor,
        valid_tokens: torch.Tensor,
        weights: torch.Tensor | None = None,
        *,
        request_seq_lens: torch.Tensor | None = None,
        committed_lengths: torch.Tensor | None = None,
        generations: torch.Tensor | None = None,
        admission_steps: int = 1,
    ) -> torch.Tensor:
        """Process one fixed query tile with separate causal lengths for each row."""
        return self.forward_decode(
            queries,
            keys,
            block_table,
            requests,
            visible_lengths,
            valid_tokens,
            weights,
            request_seq_lens=request_seq_lens,
            committed_lengths=committed_lengths,
            generations=generations,
            admission_steps=admission_steps,
        )
