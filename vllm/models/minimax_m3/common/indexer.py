# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax M3 lightning indexer: side cache, metadata, and impl.

The indexer scores KV blocks with the index heads and selects the top-k blocks
(plus fixed init/local blocks) that the main block-sparse attention
(`sparse_attention.py`) then attends to. It owns its own side cache
(`MiniMaxM3IndexerCache`, one index-key vector per token), metadata, and
metadata builder, mirroring how DeepSeek V4 keeps the indexer separate from the
main attention.

`MiniMaxM3Indexer` is the `nn.Module` the attention layer holds (like
`DeepseekV4Indexer`); it picks a kernel impl in `__init__` (via
`select_indexer_impl_cls`) and delegates `forward` to it.
"""

import math
from dataclasses import dataclass, replace
from typing import Any, ClassVar

import torch
from torch import nn

from vllm.config import (
    CacheConfig,
    VllmConfig,
    get_current_vllm_config,
    get_current_vllm_config_or_none,
)
from vllm.config.attention import IndexerKVDType
from vllm.config.cache import CacheDType
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.platforms import current_platform

if current_platform.is_rocm():
    from vllm.models.minimax_m3.amd.ops.index_topk import (
        minimax_m3_index_decode,
        minimax_m3_index_score,
        minimax_m3_index_topk,
    )
else:
    from vllm.models.minimax_m3.common.ops.index_topk import (
        minimax_m3_index_decode,
        minimax_m3_index_score,
        minimax_m3_index_topk,
    )

from vllm.models.minimax_m3.common.varlen_decode import (
    VarlenDecodeBuilderMixin,
    build_decode_query_layout,
    make_token_to_req_buffer,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadata,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayerConfig,
    MLAAttentionSpec,
    SparseCacheRole,
)

logger = init_logger(__name__)


class MiniMaxM3IndexerBackend(AttentionBackend):
    """Indexer side-cache backend (key-only)."""

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16, torch.float16]
    # bf16 today; mirrors the main backend to keep spec validation permissive.
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "bfloat16",
        "fp8",
        "fp8_e4m3",
        "fp8_e5m2",
    ]

    @staticmethod
    def get_name() -> str:
        return "MINIMAX_M3_SPARSE_INDEXER"

    @staticmethod
    def get_impl_cls() -> type["MiniMaxM3IndexerImpl"]:
        # Concrete impl chosen by select_indexer_impl_cls; base for introspection.
        return MiniMaxM3IndexerImpl

    @staticmethod
    def get_builder_cls() -> type["MiniMaxM3IndexerMetadataBuilder"]:
        return MiniMaxM3IndexerTritonMetadataBuilder

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [128]

    @classmethod
    def supports_device_cpu_query_lens_mismatch(cls) -> bool:
        # Only builders with ragged decode kernels read per-request query
        # lengths from the device; the others assume uniform rows.
        return (
            super().supports_device_cpu_query_lens_mismatch()
            and cls.get_builder_cls().supports_varlen_decode()
        )

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        return [128]

    @classmethod
    def is_sparse(cls) -> bool:
        return True


class MiniMaxM3IndexerCache(nn.Module, AttentionLayerBase):
    """Side KV cache for the indexer's per-token index keys (key-only).

    Registers itself in the static forward context so the KV-cache manager
    allocates it (like `DeepseekV32IndexerCache`).
    """

    def __init__(
        self,
        head_dim: int,
        prefix: str,
        cache_config: CacheConfig | None = None,
        indexer_kv_dtype: IndexerKVDType | str = "bf16",
        backend_cls: type[AttentionBackend] = MiniMaxM3IndexerBackend,
    ) -> None:
        super().__init__()
        # Per-token storage width in elements of ``dtype``.
        self.head_size = head_dim
        if indexer_kv_dtype in ("fp8", "fp8_e4m3"):
            cache_dtype = query_dtype = current_platform.fp8_dtype()
        elif indexer_kv_dtype == "bf16":
            cache_dtype = query_dtype = torch.bfloat16
        elif indexer_kv_dtype == "nvfp4":
            # Packed NVFP4 pages scored by the MSA Q8KV4 indexer with e4m3 Q.
            cache_dtype, query_dtype = torch.uint8, torch.float8_e4m3fn
            self.head_size = head_dim // 2 + head_dim // 16
        else:
            raise NotImplementedError(
                f"indexer_kv_dtype={indexer_kv_dtype!r} is not supported by the "
                "MiniMax M3 indexer cache (only 'bf16', 'fp8'/'fp8_e4m3' or "
                "'nvfp4')."
            )
        self.kv_cache = torch.tensor([])
        # Configured by the owning indexer. Request-local buffers are allocated
        # during model construction; physical summaries wait for cache binding.
        self.lod_options = None
        self.lod_centroid_options = None
        self.lod_centroid_budget = None
        self.lod_admission_steps = 1
        self.lod_prefill = None
        self.lod_key_scale = None
        self.lod_query_buffer = None
        self.lod_fast: Any = None
        self.lod_fast_routing: tuple[str, str, str, str, float, bool] = (
            "topk",
            "topk",
            "topk",
            "region",
            4.0,
            False,
        )
        self.head_dim = head_dim
        self.indexer_kv_dtype = indexer_kv_dtype
        # Side-cache storage dtype: bf16, e4m3 for the fp8 score path, or uint8
        # for packed NVFP4.
        self.dtype = cache_dtype
        # Index-query dtype the fused qk-norm/rope kernel emits.
        self.query_dtype = query_dtype
        self.prefix = prefix
        self.cache_config = cache_config
        # Impl-chosen backend -> each impl gets its own builder (get_attn_backend).
        self.backend_cls = backend_cls
        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

    def _fast_eligible(
        self,
        block_size: int,
        num_blocks: int = 2,
        vllm_cfg: VllmConfig | None = None,
    ) -> bool:
        """Check whether this layer can use SparseAttLoDFast safely."""
        if (
            self.lod_options is None
            or num_blocks <= 1
            or self.lod_centroid_options is not None
            or self.indexer_kv_dtype not in ("bf16", "fp8", "fp8_e4m3")
        ):
            return False
        options, _, summary_dtype, _, _ = self.lod_options
        if vllm_cfg is None:
            vllm_cfg = get_current_vllm_config()
        if (
            getattr(vllm_cfg, "speculative_config", None) is not None
            or getattr(vllm_cfg, "kv_transfer_config", None) is not None
        ):
            return False
        uses_threshold_or_norm = (
            self.lod_fast_routing[2] == "threshold" or self.lod_fast_routing[5]
        )
        allowed_refinement = ("none",) if uses_threshold_or_norm else ("none", "token")
        return (
            options["summary_policy"] == "cache"
            and options["chunk_size"] is None
            and options["head_dim"] >= 16
            and options["refinement"] in allowed_refinement
            and self.lod_fast_routing[1] == "topk"
            and summary_dtype == torch.bfloat16
            and block_size % options["sparse_block_size"] == 0
            and options["sparse_block_size"] % options["page_size"] == 0
            and options["sparse_block_size"] % 32 == 0
            and (options["top_k"] & (options["top_k"] - 1)) == 0
            and options["top_k"] <= 32
            and (options["candidate_k"] & (options["candidate_k"] - 1)) == 0
            and options["top_k"] <= options["candidate_k"] <= 512
        )

    def initialize_lod(
        self,
        block_size: int,
        num_blocks: int,
        device: torch.device,
        *,
        defer_chunk_cache: bool = False,
    ) -> None:
        """Allocate LoD workspaces before profiling when physical size is irrelevant.

        Request-local BF16 pages do not depend on num_blocks; their provisional
        capacity is replaced at bind without reallocating those profiled buffers.
        Optional physical chunks defer allocation until the pool size is known.
        Cached pages likewise require the native pool size at binding.
        """
        from vllm.v1.attention.lod.prefill import SparseAttLoDPrefill
        from vllm.v1.attention.lod.session import SparseAttLoDSession
        from vllm.v1.attention.lod.sparse_selector import SparseAttLoDSelector

        assert self.lod_options is not None
        options, max_queries, summary_dtype, query_dtype, request_capacity = (
            self.lod_options
        )
        # Fast cached-page sparse LoD path: incremental slot_mapping updates +
        # Split-K decode + per-request 2D MFMA prefill, writing directly to
        # topk_indices_buffer ([H, T, K] on both ROCm and CUDA).
        if self._fast_eligible(block_size, num_blocks):
            from vllm.v1.attention.lod.sparse_fast import SparseAttLoDFast

            max_seqs = getattr(
                getattr(get_current_vllm_config(), "scheduler_config", None),
                "max_num_seqs",
                32,
            )
            self.lod_fast = SparseAttLoDFast(
                num_blocks=num_blocks,
                block_size=block_size,
                sparse_block_size=options["sparse_block_size"],
                page_size=options["page_size"],
                heads=options["heads"],
                head_dim=options["head_dim"],
                max_tokens=options["max_tokens"],
                max_decode_seqs=max(int(max_seqs or 32), 32),
                max_prefill_tokens=max_queries,
                top_k=options["top_k"],
                candidate_k=options["candidate_k"],
                sink_blocks=options["sink_blocks"],
                local_blocks=options["local_blocks"],
                refinement=options["refinement"],
                key_scaling=options["key_scaling"],
                rms_scale_max=options["rms_scale_max"],
                routing_mode=self.lod_fast_routing[0],
                prefill_routing_mode=self.lod_fast_routing[1],
                decode_routing_mode=self.lod_fast_routing[2],
                threshold_rule=self.lod_fast_routing[3],
                region_threshold=self.lod_fast_routing[4],
                normalize_routing_query=self.lod_fast_routing[5],
                summary_dtype=summary_dtype,
                device=device,
            )
            self.lod_prefill = None
            return
        self.lod_fast = None
        admission = None
        selector_options = dict(options)
        if self.lod_centroid_options is not None:
            from vllm.v1.attention.lod.admission import LoDCentroidAdmission
            from vllm.v1.attention.lod.centroids import LoDCentroidHierarchy
            from vllm.v1.attention.lod.minimax import SparseAttLoDMiniMaxCentroidRouter
            from vllm.v1.attention.lod.progress import LoDCentroidProgress

            c = self.lod_centroid_options
            hierarchy = LoDCentroidHierarchy(
                c["rows"],
                c["units"],
                c["capacity"],
                options["head_dim"],
                device,
                key_scaling=options["key_scaling"],
                summary_dtype=summary_dtype,
                rms_scale_max=options["rms_scale_max"],
                assignment_mode=c.get("assignment_mode", "dot"),
            )
            progress = LoDCentroidProgress(
                hierarchy, c["unit_tokens"], options["max_tokens"], c["max_posts"]
            )
            admission = LoDCentroidAdmission(
                progress, min_centroids=c["minimum"], growth_factor=c["growth"]
            )
            routing_mode = c.get("routing_mode", "topk")
            pop_weight = c.get("population_weight", False)
            route_scale = (
                1.0 / math.sqrt(options["head_dim"])
                if (routing_mode == "threshold" or pop_weight)
                else 1.0
            )
            selector_options["centroid_router"] = SparseAttLoDMiniMaxCentroidRouter(
                progress,
                options["queries"],
                options["heads"],
                options["max_tokens"],
                options["sparse_block_size"],
                c["routes"],
                minimum_blocks=options["top_k"],
                sink_blocks=options["sink_blocks"],
                local_blocks=options["local_blocks"],
                scale=route_scale,
                population_weight=pop_weight,
                normalize_routing_query=c.get("normalize_routing_query", False),
                refinement_cap=c.get("refinement_cap"),
                routing_mode=routing_mode,
                threshold_rule=c.get("threshold_rule", "entry"),
                region_threshold=c.get("region_threshold", 64.0),
            )
        selector = SparseAttLoDSelector(
            block_size=block_size, device=device, **selector_options
        )
        session = SparseAttLoDSession(
            selector,
            num_blocks,
            summary_dtype=summary_dtype,
            key_scale=self.lod_key_scale,
            request_capacity=request_capacity,
            defer_chunk_cache=defer_chunk_cache,
            centroid_admission=admission,
            centroid_null_block_id=0 if admission is not None else None,
        )
        self.lod_prefill = SparseAttLoDPrefill(
            session, max_queries, query_dtype=query_dtype
        )

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        # Rebinding changes native pointers, so callers must recapture graphs.
        # Physical-page replacement builds atomically and can temporarily retain
        # both sessions (including centroid chains). Under a tight memory budget,
        # discard old graphs and unbind first instead of relying on atomic rebind.
        # [B, H=1, N, C] -> [B, N, C]
        keys = kv_cache.squeeze(1)
        if self.lod_prefill is not None and self.lod_prefill.session.pages is not None:
            session = self.lod_prefill.session
            if session.decoder is not None or self.lod_prefill.valid_tokens is not None:
                raise ValueError(
                    "MiniMax profiled request-local cache must use native keys"
                )
            if (
                keys.ndim != 3
                or keys.shape[1:]
                != (session.selector.block_size, session.selector.head_dim)
                or keys.shape[0] <= 0
                or keys.device != session.means.device
                or keys.dtype != self.dtype
            ):
                raise ValueError(
                    "MiniMax LoD bound cache differs from profiled geometry"
                )
            # Keep profiled request-local buffers. Only optional physical chunk
            # storage allocates here, covered by its separate per-block budget.
            session.bind_request_local_blocks(keys.shape[0])
        elif self.lod_options is not None:
            self.initialize_lod(keys.shape[1], keys.shape[0], keys.device)
        self.kv_cache = keys

    def unbind_lod_cache(self) -> None:
        """Release pool-dependent LoD storage on profiling/runner teardown.

        Request-local buffers belong to model-load memory accounting and retain
        their addresses for the next bind. Physical pages, their query workspaces,
        and physical chunks were reserved separately and must not keep a previous
        pool's allocation alive. Callers must discard captured graphs on unbind.
        """
        if self.lod_fast is not None:
            from vllm.v1.attention.lod.sparse_fast import (
                clear_shared_sparse_fast_scratch,
            )

            self.lod_fast = None
            clear_shared_sparse_fast_scratch()
        if self.lod_prefill is None:
            return
        self.lod_prefill.session.invalidate_centroids()
        if self.lod_prefill.session.pages is None:
            self.lod_prefill = None
        else:
            self.lod_prefill.session.selector.chunk_cache = None

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        # Request-local workspaces are already profiled during model load.
        # Cached summaries and their workspaces allocate at binding, so report
        # those separately without padding/changing the native cache layout.
        reservation = None
        if self.lod_options is not None:
            from vllm.v1.attention.lod.reservation import LoDReservation

            options, max_queries, summary_dtype, query_dtype, _ = self.lod_options
            allocation = vllm_config.cache_config.block_size
            kernel = MiniMaxM3IndexerBackend.get_supported_kernel_block_sizes()[0]
            assert isinstance(kernel, int)
            kernel_block = min(allocation, kernel)
            if self._fast_eligible(kernel_block, vllm_cfg=vllm_config):
                max_seqs = getattr(
                    getattr(vllm_config, "scheduler_config", None), "max_num_seqs", 32
                )
                ctx_caches = [
                    layer
                    for layer in getattr(
                        getattr(vllm_config, "compilation_config", None),
                        "static_forward_context",
                        {},
                    ).values()
                    if isinstance(layer, MiniMaxM3IndexerCache)
                    and layer._fast_eligible(kernel_block, vllm_cfg=vllm_config)
                ]
                is_first_fast = not ctx_caches or ctx_caches[0] is self
                reservation = LoDReservation.sparse_fast(
                    heads=options["heads"],
                    head_dim=options["head_dim"],
                    max_tokens=options["max_tokens"],
                    max_decode_seqs=max(int(max_seqs or 32), 32),
                    max_prefill_tokens=max(int(max_queries or 32), 32),
                    sparse_block_size=options["sparse_block_size"],
                    top_k=options["top_k"],
                    allocation_block_size=allocation,
                    page_size=options["page_size"],
                    summary_bytes=summary_dtype.itemsize,
                    refinement=options["refinement"],
                    candidate_k=options["candidate_k"],
                    include_shared_scratch=is_first_fast,
                    decode_use_threshold=self.lod_fast_routing[2] == "threshold",
                )
            elif options["summary_policy"] == "cache":
                reservation = LoDReservation.sparse_cached_pages(
                    query_tile=options["queries"],
                    heads=options["heads"],
                    head_dim=options["head_dim"],
                    max_tokens=options["max_tokens"],
                    sparse_block_size=options["sparse_block_size"],
                    candidate_k=options["candidate_k"],
                    top_k=options["top_k"],
                    max_query_tokens=max_queries,
                    allocation_block_size=allocation,
                    kernel_block_size=kernel_block,
                    page_size=options["page_size"],
                    summary_bytes=summary_dtype.itemsize,
                    query_bytes=query_dtype.itemsize,
                    chunk_size=options.get("chunk_size"),
                    chunk_candidate_k=options.get("chunk_candidate_k", 64),
                    chunk_cache_policy=options.get("chunk_cache_policy", "rebuild"),
                )
            elif (
                options.get("chunk_size") is not None
                and options.get("chunk_cache_policy") == "cache"
            ):
                reservation = LoDReservation.sparse_cached_chunks(
                    allocation_block_size=allocation,
                    kernel_block_size=kernel_block,
                    chunk_size=options["chunk_size"],
                    head_dim=options["head_dim"],
                    summary_bytes=summary_dtype.itemsize,
                )
        if (
            self.lod_options is not None
            and self.lod_centroid_budget is not None
            and options["summary_policy"] == "cache"
        ):
            # Rebuilt request-local sessions were already charged at model load.
            # Physical-page sessions are constructed after native pool sizing.
            assert reservation is not None
            reservation = replace(
                reservation,
                fixed_bytes=reservation.fixed_bytes
                + self.lod_centroid_budget.fixed_bytes,
            )
        # Key-only: MLAAttentionSpec budgets one vector/token (not 2x for K+V).
        spec = MLAAttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=1,
            head_size=self.head_size,
            dtype=self.dtype,
            cache_role=SparseCacheRole.INDEXER,
            lod_reservation=reservation,
        )
        return FullAttentionManager.layer_config(spec)

    def forward(self) -> None: ...

    def get_attn_backend(self) -> type[AttentionBackend]:
        return self.backend_cls


@dataclass(slots=True)
class MiniMaxM3IndexerPrefillMetadata:
    """Per-prefill index-scoring state."""

    cu_seqlens_q: torch.Tensor  # [num_prefills + 1] int32, rebased to 0
    seq_lens: torch.Tensor  # [num_prefills] int32, total KV lengths
    context_lens: torch.Tensor  # [num_prefills] int32 (cached/context tokens)
    block_table: torch.Tensor
    max_query_len: int
    max_seq_len: int


@dataclass(slots=True)
class MiniMaxM3IndexerDecodeMetadata:
    """Per-decode state (cudagraph-safe). `decode_query_len` is the uniform
    per-request query length (1, or 1 + num_speculative_tokens); it is 0 for
    a ragged batch, whose query lengths come from `query_start_loc`."""

    seq_lens: torch.Tensor  # [num_decodes] int32
    block_table: torch.Tensor
    max_seq_len: int
    decode_query_len: int
    max_decode_query_len: int
    query_start_loc: torch.Tensor | None = None
    token_to_req_indices: torch.Tensor | None = None


@dataclass
class MiniMaxM3IndexerMetadata(AttentionMetadata):
    """Indexer metadata, split into prefill and decode sub-metadata."""

    seq_lens: torch.Tensor
    max_seq_len: int
    slot_mapping: torch.Tensor

    num_actual_tokens: int  # total query tokens (decode-first batch)

    # Split counts; identical to the main metadata's (same reorder threshold).
    num_decodes: int
    num_decode_tokens: int
    num_prefills: int
    num_prefill_tokens: int

    prefill: MiniMaxM3IndexerPrefillMetadata | None = None
    decode: MiniMaxM3IndexerDecodeMetadata | None = None
    # The LoD packed-query adapter needs the unsplit parent scheduler metadata.
    lod_query_start_loc: torch.Tensor | None = None
    lod_block_table: torch.Tensor | None = None
    lod_generations: torch.Tensor | None = None
    # Parent batch's corrected prefix, not the possibly split query's context.
    lod_committed_lens: torch.Tensor | None = None


class MiniMaxM3IndexerMetadataBuilder(
    VarlenDecodeBuilderMixin, AttentionMetadataBuilder[MiniMaxM3IndexerMetadata]
):
    """Abstract base: shared setup only. The Triton and MSA builders are
    parallel subclasses that each own their full `build` (no shared code)."""

    # Full cudagraphs for uniform decode batches (incl. spec-decode verify).
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    # Raised to 1 + num_speculative_tokens by _init_reorder_batch_threshold when
    # spec decode is on; matches the main builder so the splits agree.
    reorder_batch_threshold: int = 1

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        hf_config = vllm_config.model_config.hf_config
        text_config = getattr(hf_config, "text_config", hf_config)
        # Index-query head count from model config (cache spec has 1 vec/token).
        total_index_heads = text_config.index_n_heads
        tp_size = get_tensor_model_parallel_world_size()
        if total_index_heads >= tp_size:
            assert total_index_heads % tp_size == 0
        else:
            assert tp_size % total_index_heads == 0
        self.num_index_heads = max(1, total_index_heads // tp_size)
        self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)
        assert self.reorder_batch_threshold is not None
        self.max_decode_query_len = self.reorder_batch_threshold

        # Stable context-length buffer for decode cudagraph replays.
        self.context_len_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            dtype=torch.int32,
            device=device,
        )
        # Stable per-token causal page-count buffer for decode cudagraph replays
        # (consumed by the MSA top-k path's sparse_topk_select num_valid_pages).
        self.num_valid_pages_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            dtype=torch.int32,
            device=device,
        )
        self.varlen_decode = self._use_varlen_decode(vllm_config)
        self.token_to_req_buffer = make_token_to_req_buffer(
            vllm_config, device, self.varlen_decode
        )


class MiniMaxM3IndexerTritonMetadataBuilder(MiniMaxM3IndexerMetadataBuilder):
    """Triton indexer metadata: no SM100 fmha_sm100 plan."""

    @classmethod
    def supports_varlen_decode(cls) -> bool:
        return current_platform.is_rocm()

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> MiniMaxM3IndexerMetadata:
        num_reqs = common_attn_metadata.num_reqs
        num_tokens = common_attn_metadata.num_actual_tokens
        query_start_loc = common_attn_metadata.query_start_loc
        seq_lens = common_attn_metadata.seq_lens
        block_table = common_attn_metadata.block_table_tensor

        num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = (
            split_decodes_and_prefills(
                common_attn_metadata,
                decode_threshold=self.reorder_batch_threshold,
                require_uniform=not self.varlen_decode,
            )
        )
        assert num_decodes + num_prefills == num_reqs
        assert num_decode_tokens + num_prefill_tokens == num_tokens

        # Decode-first batch: context lengths into the stable cudagraph buffer.
        context_lens = self.context_len_buffer[:num_reqs]
        context_lens.copy_(
            common_attn_metadata.compute_num_computed_tokens(), non_blocking=True
        )

        prefill_metadata: MiniMaxM3IndexerPrefillMetadata | None = None
        if num_prefills > 0:
            prefill_metadata = MiniMaxM3IndexerPrefillMetadata(
                cu_seqlens_q=(query_start_loc[num_decodes:] - num_decode_tokens).to(
                    torch.int32
                ),
                seq_lens=seq_lens[num_decodes:],
                context_lens=context_lens[num_decodes:],
                block_table=block_table[num_decodes:],
                max_query_len=common_attn_metadata.max_query_len,
                max_seq_len=common_attn_metadata.max_seq_len,
            )

        decode_metadata: MiniMaxM3IndexerDecodeMetadata | None = None
        if num_decodes > 0:
            decode_query_len, decode_qsl, token_to_req = build_decode_query_layout(
                common_attn_metadata,
                query_start_loc,
                num_decodes,
                num_decode_tokens,
                self.token_to_req_buffer,
                self.varlen_decode,
            )
            decode_metadata = MiniMaxM3IndexerDecodeMetadata(
                seq_lens=seq_lens[:num_decodes],
                block_table=block_table[:num_decodes],
                max_seq_len=common_attn_metadata.max_seq_len,
                decode_query_len=decode_query_len,
                max_decode_query_len=self.max_decode_query_len,
                query_start_loc=decode_qsl,
                token_to_req_indices=token_to_req,
            )

        return MiniMaxM3IndexerMetadata(
            seq_lens=seq_lens,
            max_seq_len=common_attn_metadata.max_seq_len,
            slot_mapping=common_attn_metadata.slot_mapping,
            num_actual_tokens=num_tokens,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            num_prefills=num_prefills,
            num_prefill_tokens=num_prefill_tokens,
            prefill=prefill_metadata,
            decode=decode_metadata,
            lod_query_start_loc=query_start_loc,
            lod_block_table=block_table,
            lod_generations=common_attn_metadata.lod_generations,
            lod_committed_lens=common_attn_metadata.lod_committed_lens,
        )


class MiniMaxM3IndexerImpl(nn.Module):
    """Abstract base for the indexer kernel impls.

    Each impl owns its side cache and reports its backend via
    `indexer_backend_cls` (so each gets its own builder). The Triton and MSA
    subclasses each own a full `forward` returning `(decode_topk,
    prefill_topk)` -- no shared forward code.
    """

    # Set by each impl so the side cache reports the matching backend + builder.
    indexer_backend_cls: ClassVar[type[AttentionBackend]] = MiniMaxM3IndexerBackend

    def __init__(
        self,
        *,
        num_kv_heads: int,
        scale: float,
        topk_blocks: int,
        sparse_block_size: int,
        num_index_heads: int,
        index_head_dim: int,
        prefix: str,
        init_blocks: int = 0,
        local_blocks: int = 0,
        score_type: str = "max",
        cache_config: CacheConfig | None = None,
        indexer_kv_dtype: IndexerKVDType | str = "bf16",
        topk_indices_buffer: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.num_kv_heads = num_kv_heads
        self.scale = scale
        self.topk_blocks = topk_blocks
        self.block_size = sparse_block_size
        self.init_blocks = init_blocks
        self.local_blocks = local_blocks
        self.score_type = score_type
        self.num_index_heads = num_index_heads
        self.index_head_dim = index_head_dim
        self.indexer_kv_dtype = indexer_kv_dtype
        # Shared, stable-address top-k output buffer (set by the model for the
        # cudagraph-safe MSA impl); None -> impl allocates fresh (eager).
        self.topk_indices_buffer = topk_indices_buffer
        topk_completion_counter = None
        if current_platform.is_rocm() and topk_indices_buffer is not None:
            topk_completion_counter = torch.zeros(
                topk_indices_buffer.shape[:2],
                dtype=torch.int32,
                device=topk_indices_buffer.device,
            )
        self.register_buffer(
            "topk_completion_counter",
            topk_completion_counter,
            persistent=False,
        )
        # Owns the side cache (registers itself in the static forward context).
        self.index_cache = MiniMaxM3IndexerCache(
            head_dim=index_head_dim,
            prefix=f"{prefix}.index_cache",
            cache_config=cache_config,
            indexer_kv_dtype=indexer_kv_dtype,
            backend_cls=type(self).indexer_backend_cls,
        )
        vllm_config = get_current_vllm_config()
        lod = vllm_config.attention_config.sparse_lod
        if lod.is_layer_enabled(
            prefix,
            total_layers=vllm_config.model_config.hf_text_config.num_hidden_layers,
        ):
            if not getattr(
                getattr(vllm_config, "cache_config", None),
                "enable_independent_attention_pools",
                False,
            ):
                raise ValueError(
                    "LoD attention requires --enable-independent-attention-pools"
                )
            # Explicitly bound the first engine hook to qualified primitives.
            # No requested tier or policy may be silently ignored.
            centroid_supported = (
                lod.centroid_enabled
                and not lod.chunk_enabled
                and lod.centroid_cache_policy == "rebuild"
                and lod.refinement in ("token", "page")
            )
            # Every tier borrows mutable selector/prefill outputs. Until each
            # ubatch owns a separate workspace, none can execute concurrently.
            if getattr(
                getattr(vllm_config, "parallel_config", None), "use_ubatching", False
            ):
                raise NotImplementedError(
                    "MiniMax LoD does not support concurrent ubatching"
                )
            routing_supported = (
                centroid_supported
                if lod.centroid_enabled
                else (
                    lod.chunk_enabled
                    and lod.chunk_cache_policy in ("rebuild", "cache")
                    and lod.refinement in ("token", "page")
                )
                or (
                    not lod.centroid_enabled
                    and not lod.chunk_enabled
                    and lod.refinement in ("token", "none")
                )
            )
            if (
                not lod.page_enabled
                or not routing_supported
                or indexer_kv_dtype not in ("bf16", "fp8", "fp8_e4m3")
                or score_type != "max"
            ):
                raise NotImplementedError(
                    "MiniMax core LoD currently requires BF16 or FP8 max scoring, "
                    "pages, and token/none page routing or token/page chunk routing; "
                    "centroids require rebuild state, no chunks, token/page refinement"
                )
            if num_index_heads != num_kv_heads:
                raise ValueError("MiniMax core LoD requires matching index/KV heads")
            if topk_indices_buffer is None:
                raise ValueError("MiniMax core LoD requires a persistent top-k buffer")
            if indexer_kv_dtype in ("fp8", "fp8_e4m3"):
                self.index_cache.lod_key_scale = torch.ones(
                    (), dtype=torch.float32, device=topk_indices_buffer.device
                )
                self.index_cache.lod_query_buffer = torch.empty(
                    (
                        vllm_config.scheduler_config.max_num_batched_tokens,
                        num_index_heads,
                        index_head_dim,
                    ),
                    dtype=vllm_config.model_config.dtype,
                    device=topk_indices_buffer.device,
                )
            max_tokens = vllm_config.model_config.max_model_len
            # Use a 128-query prefill tile on realistic serving batches to cut
            # per-chunk Triton/HSA kernel launches by 8x (avoiding MI325X AQL
            # kernarg ring exhaustion on 60-layer long-context chunked prefill
            # while keeping full CUDAGraph and async-scheduling compatibility).
            query_tile = (
                128
                if vllm_config.scheduler_config.max_num_batched_tokens >= 128
                else 16
            )
            pf_mode = lod.resolved_prefill_routing_mode()
            dc_mode = lod.resolved_decode_routing_mode()
            if centroid_supported:
                if pf_mode != dc_mode:
                    raise NotImplementedError(
                        "MiniMax centroid LoD requires matching prefill_routing_mode "
                        "and decode_routing_mode; phase-specific overrides are "
                        "supported on the non-centroid SparseAttLoDFast path"
                    )
                from vllm.v1.attention.lod.reservation import LoDReservation

                # Storage covers partial terminal pages conservatively. Admission
                # only publishes complete fixed intervals of immutable context.
                max_tokens = (
                    (max_tokens + lod.page_size - 1) // lod.page_size
                ) * lod.page_size
                minimum = lod.resolved_centroid_min_count()
                growth = lod.resolved_centroid_growth_factor()
                routes = lod.resolved_route_count()
                centroid_capacity = max(
                    minimum, routes, math.ceil(growth * math.sqrt(max_tokens))
                )
                c = dict(
                    rows=vllm_config.scheduler_config.max_num_seqs,
                    units=lod.centroid_update_tokens // lod.page_size,
                    capacity=centroid_capacity,
                    unit_tokens=lod.page_size,
                    max_posts=lod.centroid_max_pages,
                    minimum=minimum,
                    growth=growth,
                    routes=routes,
                    assignment_mode=lod.centroid_assignment_mode,
                    routing_mode=pf_mode,
                    threshold_rule=lod.threshold_rule,
                    region_threshold=lod.region_threshold,
                    population_weight=lod.routing_population_weight,
                    normalize_routing_query=lod.normalize_routing_query,
                    refinement_cap=lod.centroid_refinement_cap,
                )
                self.index_cache.lod_centroid_budget = LoDReservation.sparse_centroids(
                    request_capacity=c["rows"],
                    admission_units=c["units"],
                    centroid_capacity=c["capacity"],
                    head_dim=index_head_dim,
                    summary_bytes=2 if lod.summary_dtype == "bf16" else 4,
                    unit_tokens=c["unit_tokens"],
                    max_tokens=max_tokens,
                    max_posts=c["max_posts"],
                    query_tile=query_tile,
                    heads=num_index_heads,
                    sparse_block_size=sparse_block_size,
                    # The reference underfill retry retains native-top-k routes.
                    route_count=min(centroid_capacity, max(routes, topk_blocks)),
                    coherence=lod.centroid_assignment_mode == "coherence",
                    threshold=pf_mode == "threshold",
                )
                self.index_cache.lod_centroid_options = c
                # Bound graph/launch work independently of maximum context.
                # Four intervals cover a 512-token step at the default interval;
                # larger cold prefixes catch up over subsequent batches. The
                # centroid gate always opens uncovered tails, so this is a work
                # budget rather than pruning unadmitted context.
                self.index_cache.lod_admission_steps = min(
                    4, max_tokens // lod.centroid_update_tokens
                )
                logger.warning(
                    "MiniMax centroid LoD uses %d bounded catch-up steps per batch; "
                    "unadmitted context remains eligible; experimental mode",
                    self.index_cache.lod_admission_steps,
                )
            capacity = (max_tokens + sparse_block_size - 1) // sparse_block_size
            self.index_cache.lod_fast_routing = (
                lod.routing_mode,
                pf_mode,
                dc_mode,
                lod.threshold_rule,
                lod.region_threshold,
                lod.normalize_routing_query,
            )
            self.index_cache.lod_options = (
                dict(
                    queries=query_tile,
                    heads=num_index_heads,
                    head_dim=index_head_dim,
                    max_tokens=max_tokens,
                    page_size=lod.page_size,
                    sparse_block_size=sparse_block_size,
                    # Centroid/token mode refines every opened block, matching
                    # the reference; do not insert another page-pruning stage.
                    candidate_k=capacity
                    if centroid_supported
                    else min(lod.candidate_k, capacity),
                    top_k=topk_blocks,
                    key_scaling=lod.key_scaling,
                    rms_scale_max=lod.rms_scale_max,
                    sink_blocks=init_blocks,
                    local_blocks=local_blocks,
                    refinement=lod.refinement,
                    summary_policy=lod.page_cache_policy,
                    chunk_size=lod.chunk_size if lod.chunk_enabled else None,
                    chunk_candidate_k=lod.chunk_candidate_k,
                    chunk_cache_policy=lod.chunk_cache_policy,
                ),
                vllm_config.scheduler_config.max_num_batched_tokens,
                torch.bfloat16 if lod.summary_dtype == "bf16" else torch.float32,
                vllm_config.model_config.dtype,
                (
                    vllm_config.scheduler_config.max_num_seqs
                    if lod.page_cache_policy == "rebuild"
                    else None
                ),
            )
            if not centroid_supported and (
                pf_mode == "threshold"
                or dc_mode == "threshold"
                or lod.normalize_routing_query
            ):
                kernel = MiniMaxM3IndexerBackend.get_supported_kernel_block_sizes()[0]
                assert isinstance(kernel, int)
                fast_ok = self.index_cache._fast_eligible(
                    min(vllm_config.cache_config.block_size, kernel),
                    vllm_cfg=vllm_config,
                )
                if (
                    pf_mode == "threshold"
                    or not fast_ok
                    or (lod.normalize_routing_query and dc_mode != "threshold")
                ):
                    raise NotImplementedError(
                        "MiniMax non-centroid threshold/normalized routing requires "
                        "BF16 cached pages with refinement='none', "
                        "prefill_routing_mode='topk', decode_routing_mode='threshold', "
                        "no chunks, no speculation, and no KV connector"
                    )
            if lod.page_cache_policy == "rebuild":
                # Fixed request-local workspaces must be visible to model-load
                # memory accounting, not allocated after KV pool sizing.
                kernel = MiniMaxM3IndexerBackend.get_supported_kernel_block_sizes()[0]
                assert isinstance(kernel, int)
                self.index_cache.initialize_lod(
                    min(vllm_config.cache_config.block_size, kernel),
                    1,
                    topk_indices_buffer.device,
                    defer_chunk_cache=True,
                )

    def reserve_workspace(self) -> None:
        """Reserve the workspace-manager scratch `forward` needs; called from
        the memory-profiling run, which skips `forward`."""
        return

    def forward(
        self,
        index_query: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Return `(decode_topk, prefill_topk)`; implemented per kernel impl."""
        raise NotImplementedError


class MiniMaxM3IndexerTritonImpl(MiniMaxM3IndexerImpl):
    """Triton indexer score + top-k for both prefill and decode."""

    def forward(
        self,
        index_query: torch.Tensor,
        *,
        attention_block_table: torch.Tensor | None = None,
        sparse_block_table_out: torch.Tensor | None = None,
        sparse_context_lens_out: torch.Tensor | None = None,
        block_page_stride: int | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        attn_metadata = get_forward_context().attn_metadata
        if not isinstance(attn_metadata, dict):
            return None, None  # profiling run; caches unbound
        index_md = attn_metadata[self.index_cache.prefix]
        assert isinstance(index_md, MiniMaxM3IndexerMetadata)
        num_tokens = index_md.num_actual_tokens
        nd = index_md.num_decode_tokens
        iq = index_query[:num_tokens].view(
            -1, self.num_index_heads, self.index_head_dim
        )
        kv = self.index_cache.kv_cache

        # Both sides write into the single shared persistent topk_indices_buffer
        # (decode at [:, :nd], prefill at [:, nd:]) and return views into it; the
        # kernels' out= writes out[:, :total_q]. None -> allocate fresh.
        buf = self.topk_indices_buffer
        buf_htk = (
            buf if buf is None or current_platform.is_rocm() else buf.transpose(0, 1)
        )
        decode_topk: torch.Tensor | None = None
        prefill_topk: torch.Tensor | None = None
        lod_fast = self.index_cache.lod_fast
        if lod_fast is not None:
            assert buf_htk is not None
            # buf_htk is always [H, T, K] on both ROCm and CUDA (transposed on CUDA).
            lod_fast.update_pages(kv, index_md.slot_mapping[:num_tokens])
            if nd > 0:
                d = index_md.decode
                assert d is not None
                lod_fast.decode(
                    iq[:nd],
                    kv,
                    d.block_table,
                    d.seq_lens,
                    buf_htk[:, :nd],
                    decode_query_len=d.decode_query_len,
                    rocm_out=True,
                )
                decode_topk = buf_htk[:, :nd]
                if attention_block_table is not None:
                    from vllm.models.minimax_m3.amd.ops.sparse_pa import (
                        minimax_m3_build_sparse_block_table_decode,
                    )

                    assert sparse_block_table_out is not None
                    assert sparse_context_lens_out is not None
                    assert block_page_stride is not None
                    minimax_m3_build_sparse_block_table_decode(
                        decode_topk,
                        attention_block_table,
                        d.seq_lens,
                        d.decode_query_len,
                        block_page_stride,
                        out=(sparse_block_table_out, sparse_context_lens_out),
                    )
            if index_md.num_prefill_tokens > 0:
                p = index_md.prefill
                assert p is not None
                lod_fast.prefill(
                    iq[nd:num_tokens],
                    p.block_table,
                    p.cu_seqlens_q,
                    p.seq_lens,
                    buf_htk[:, nd:num_tokens],
                    keys=kv,
                    max_query_len=p.max_query_len,
                    rocm_out=True,
                )
                prefill_topk = buf_htk[:, nd:num_tokens]
            return decode_topk, prefill_topk
        lod = self.index_cache.lod_prefill
        if lod is not None:
            assert index_md.lod_query_start_loc is not None
            assert index_md.lod_block_table is not None
            assert buf_htk is not None
            centroid_kwargs = {}
            if lod.session.centroid_admission is not None:
                if (
                    index_md.lod_generations is None
                    or index_md.lod_committed_lens is None
                ):
                    raise RuntimeError(
                        "MiniMax centroid LoD requires runner epochs and "
                        "committed-prefix metadata"
                    )
                centroid_kwargs = dict(
                    generations=index_md.lod_generations,
                    committed_lengths=index_md.lod_committed_lens,
                    admission_steps=self.index_cache.lod_admission_steps,
                )
            if iq.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
                assert self.index_cache.lod_query_buffer is not None
                widened = self.index_cache.lod_query_buffer[:num_tokens]
                widened.copy_(iq)
                iq = widened
            selected = lod.forward(
                iq,
                kv,
                index_md.lod_block_table,
                index_md.lod_query_start_loc,
                index_md.seq_lens,
                **centroid_kwargs,
            )
            buf_htk[:, :num_tokens].copy_(selected.transpose(0, 1))
            if nd:
                decode_topk = buf_htk[:, :nd]
                if attention_block_table is not None:
                    from vllm.models.minimax_m3.amd.ops.sparse_pa import (
                        minimax_m3_build_sparse_block_table_decode,
                    )

                    d = index_md.decode
                    assert d is not None
                    assert sparse_block_table_out is not None
                    assert sparse_context_lens_out is not None
                    assert block_page_stride is not None
                    minimax_m3_build_sparse_block_table_decode(
                        decode_topk,
                        attention_block_table,
                        d.seq_lens,
                        d.decode_query_len,
                        block_page_stride,
                        out=(sparse_block_table_out, sparse_context_lens_out),
                    )
            if index_md.num_prefill_tokens:
                prefill_topk = buf_htk[:, nd:num_tokens]
            return decode_topk, prefill_topk
        if index_md.num_decodes > 0:
            d = index_md.decode
            assert d is not None
            fused_sparse_kwargs = {}
            if attention_block_table is not None:
                fused_sparse_kwargs = {
                    "attention_block_table": attention_block_table,
                    "sparse_block_table_out": sparse_block_table_out,
                    "sparse_context_lens_out": sparse_context_lens_out,
                    "block_page_stride": block_page_stride,
                }
            decode_backend_kwargs = {}
            if current_platform.is_rocm():
                decode_backend_kwargs["completion_counter"] = (
                    self.topk_completion_counter
                )
            decode_topk = minimax_m3_index_decode(
                iq[:nd],
                kv,
                d.block_table,
                d.seq_lens,
                d.max_seq_len,
                self.topk_blocks,
                self.init_blocks,
                self.local_blocks,
                self.num_kv_heads,
                d.decode_query_len,
                d.max_decode_query_len,
                out=buf_htk,
                **fused_sparse_kwargs,
                **decode_backend_kwargs,
                **(
                    {}
                    if d.query_start_loc is None
                    else {
                        "query_start_loc": d.query_start_loc,
                        "token_to_req_indices": d.token_to_req_indices,
                    }
                ),
            )
        if index_md.num_prefills > 0:
            p = index_md.prefill
            assert p is not None
            score = minimax_m3_index_score(
                iq[nd:],
                kv,
                p.block_table,
                p.cu_seqlens_q,
                p.seq_lens,
                p.context_lens,
                p.max_query_len,
                p.max_seq_len,
                self.num_kv_heads,
            )
            prefill_topk = minimax_m3_index_topk(
                score,
                p.cu_seqlens_q,
                p.context_lens,
                p.max_query_len,
                self.topk_blocks,
                self.init_blocks,
                self.local_blocks,
                out=buf_htk[:, nd:, :] if buf_htk is not None else None,
            )
        return decode_topk, prefill_topk


def select_indexer_impl_cls(
    *,
    topk_blocks: int,
    indexer_kv_dtype: IndexerKVDType | str = "bf16",
    use_flashinfer_msa: bool = False,
    lod_enabled: bool = False,
) -> type[MiniMaxM3IndexerImpl]:
    """Pick the indexer impl off the platform, top-k count, and cache dtype.

    On Blackwell (SM100) with `topk_blocks == 16` (the only width fmha_sm100's
    `sparse_topk_select` kernel supports), the fmha_sm100 score + top-k path is
    used for both bf16 and fp8 index caches. An nvfp4 index cache uses the MSA
    Q8KV4/Q8KV8 paged indexers (SM100/SM103/SM107 only). On SM90 and SM120/SM121, the
    flashinfer.msa_ops impl is used when the caller passes the
    `minimax_m3_use_flashinfer_msa` verdict. Everything else falls back to
    the Triton indexer, with fp8 restricted to CUDA platforms that advertise fp8
    support and to ROCm gfx942 (MI300-series, CDNA3). gfx950 (MI350-series)
    takes the fp8 path through the AITER indexer instead, so this fallback
    stays bf16-only there.
    """
    current_cfg = get_current_vllm_config_or_none()
    if getattr(
        getattr(current_cfg, "attention_config", None), "minimax_m3_indexer_cp", False
    ):
        if lod_enabled:
            raise ValueError("Sparse LoD does not support minimax_m3_indexer_cp")
        # AttentionConfig already rejects non-bf16 index caches; platform and
        # TP size are only known here.
        tp_size = get_tensor_model_parallel_world_size()
        if not current_platform.is_rocm() or tp_size < 2:
            raise ValueError(
                "attention_config.minimax_m3_indexer_cp requires ROCm with "
                f"tensor_parallel_size > 1 (got tensor_parallel_size={tp_size})"
            )
        if indexer_kv_dtype != "bf16":
            raise ValueError(
                "attention_config.minimax_m3_indexer_cp requires a bf16 index "
                f"cache, got indexer_kv_dtype={indexer_kv_dtype!r}"
            )
        # The CP impl reuses the Triton builder, which emits ragged decode
        # metadata under adaptive verification; CP decode scores uniform rows.
        spec_config = (
            current_cfg.speculative_config if current_cfg is not None else None
        )
        if spec_config is not None and spec_config.enable_adaptive_verification:
            raise ValueError(
                "attention_config.minimax_m3_indexer_cp does not support adaptive "
                "verification. Pass enable_adaptive_verification=false in the "
                "speculative config, or disable minimax_m3_indexer_cp."
            )
        from vllm.models.minimax_m3.amd.indexer_context_parallel import (
            MiniMaxM3IndexerTritonCPImpl,
        )

        logger.info_once(
            "MiniMax M3 indexer: selected Triton CP (context-parallel, ROCm) "
            "[topk_blocks=%d, tp=%d]",
            topk_blocks,
            tp_size,
        )
        return MiniMaxM3IndexerTritonCPImpl
    if indexer_kv_dtype == "mxfp4":
        raise NotImplementedError(
            "indexer_kv_dtype='mxfp4' is not supported by the MiniMax M3 indexer."
        )
    if lod_enabled:
        if indexer_kv_dtype in ("bf16", "fp8", "fp8_e4m3"):
            return MiniMaxM3IndexerTritonImpl
        raise NotImplementedError(
            f"indexer_kv_dtype={indexer_kv_dtype!r} is not supported with Sparse LoD."
        )
    is_cuda = current_platform.is_cuda()
    is_fp8 = indexer_kv_dtype in ("fp8", "fp8_e4m3")
    if is_fp8:
        if current_platform.is_rocm():
            from vllm.platforms.rocm import on_gfx942

            fp8_ok = on_gfx942()
        else:
            fp8_ok = is_cuda and current_platform.supports_fp8()
        if not fp8_ok:
            raise NotImplementedError(
                f"indexer_kv_dtype={indexer_kv_dtype!r} requires CUDA fp8 "
                "support or ROCm gfx942 for the Triton indexer. ROCm gfx950 "
                "supports fp8 through the AITER MSA indexer."
            )
    is_sm100 = is_cuda and current_platform.is_device_capability_family(100)
    if indexer_kv_dtype == "nvfp4":
        if not (
            is_cuda
            and (
                current_platform.is_device_capability(100)
                or current_platform.is_device_capability(103)
                or current_platform.is_device_capability(107)
            )
        ):
            raise NotImplementedError(
                "indexer_kv_dtype='nvfp4' requires an SM100, SM103 or SM107 GPU."
            )
        from vllm.models.minimax_m3.nvidia.indexer_nvfp4 import (
            MiniMaxM3IndexerNvfp4Impl,
        )

        logger.info_once(
            "MiniMax M3 indexer: selected NVFP4 (MSA Q8KV4 decode, Q8KV8 prefill) "
            "[topk_blocks=%d]",
            topk_blocks,
        )
        return MiniMaxM3IndexerNvfp4Impl
    use_msa = (
        is_sm100
        and not lod_enabled
        and topk_blocks == 16
        and indexer_kv_dtype in ("bf16", "fp8", "fp8_e4m3")
    )
    if use_msa:
        # Lazy import so AMD / non-SM100 never import fmha_sm100.
        from vllm.models.minimax_m3.nvidia.indexer_msa import (
            MiniMaxM3IndexerMSAImpl,
        )

        logger.info_once(
            "MiniMax M3 indexer: selected MSA (fmha_sm100 score + top-k) "
            "[topk_blocks=%d, indexer_kv_dtype=%s]",
            topk_blocks,
            indexer_kv_dtype,
        )
        return MiniMaxM3IndexerMSAImpl
    if use_flashinfer_msa:
        # Lazy import so unsupported / flashinfer-less setups never import it.
        from vllm.models.minimax_m3.nvidia.indexer_flashinfer import (
            MiniMaxM3IndexerFlashInferImpl,
        )

        logger.info_once(
            "MiniMax M3 indexer: selected FlashInfer MSA (proxy score + top-k) "
            "[topk_blocks=%d, indexer_kv_dtype=%s]",
            topk_blocks,
            indexer_kv_dtype,
        )
        return MiniMaxM3IndexerFlashInferImpl
    if indexer_kv_dtype not in ("bf16", "fp8", "fp8_e4m3"):
        raise NotImplementedError(
            f"indexer_kv_dtype={indexer_kv_dtype!r} is not supported by the "
            "Triton indexer impl."
        )
    logger.info_once(
        "MiniMax M3 indexer: selected Triton (no fmha_sm100) "
        "[topk_blocks=%d, indexer_kv_dtype=%s, sm100=%s]",
        topk_blocks,
        indexer_kv_dtype,
        is_sm100,
    )
    return MiniMaxM3IndexerTritonImpl


class MiniMaxM3Indexer(nn.Module):
    """Indexer module held by the attention layer (like `DeepseekV4Indexer`).

    Picks the kernel impl in `__init__` (`select_indexer_impl_cls`) and
    delegates `forward`; exposes the impl's side cache via `index_cache`.
    """

    def __init__(
        self,
        *,
        num_kv_heads: int,
        scale: float,
        topk_blocks: int,
        sparse_block_size: int,
        num_index_heads: int,
        index_head_dim: int,
        prefix: str,
        init_blocks: int = 0,
        local_blocks: int = 0,
        score_type: str = "max",
        cache_config: CacheConfig | None = None,
        indexer_kv_dtype: IndexerKVDType | str = "bf16",
        topk_indices_buffer: torch.Tensor | None = None,
        use_flashinfer_msa: bool = False,
    ) -> None:
        super().__init__()
        config = get_current_vllm_config()
        impl_cls = select_indexer_impl_cls(
            topk_blocks=topk_blocks,
            indexer_kv_dtype=indexer_kv_dtype,
            use_flashinfer_msa=use_flashinfer_msa,
            lod_enabled=config.attention_config.sparse_lod.is_layer_enabled(
                prefix,
                total_layers=config.model_config.hf_text_config.num_hidden_layers,
            ),
        )
        self.impl = impl_cls(
            num_kv_heads=num_kv_heads,
            scale=scale,
            topk_blocks=topk_blocks,
            sparse_block_size=sparse_block_size,
            num_index_heads=num_index_heads,
            index_head_dim=index_head_dim,
            prefix=prefix,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            score_type=score_type,
            cache_config=cache_config,
            indexer_kv_dtype=indexer_kv_dtype,
            topk_indices_buffer=topk_indices_buffer,
        )

    @property
    def index_cache(self) -> MiniMaxM3IndexerCache:
        return self.impl.index_cache

    @property
    def num_index_heads(self) -> int:
        return self.impl.num_index_heads

    def reserve_workspace(self) -> None:
        self.impl.reserve_workspace()

    def forward(
        self,
        index_query: torch.Tensor,
        *,
        attention_block_table: torch.Tensor | None = None,
        sparse_block_table_out: torch.Tensor | None = None,
        sparse_context_lens_out: torch.Tensor | None = None,
        block_page_stride: int | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if attention_block_table is None and all(
            arg is None
            for arg in (
                sparse_block_table_out,
                sparse_context_lens_out,
                block_page_stride,
            )
        ):
            return self.impl(index_query)
        if attention_block_table is None or any(
            arg is None
            for arg in (
                sparse_block_table_out,
                sparse_context_lens_out,
                block_page_stride,
            )
        ):
            raise ValueError(
                "MiniMax-M3 fused decode sparse-table arguments must be "
                "provided together"
            )
        if not current_platform.is_rocm() or not isinstance(
            self.impl, MiniMaxM3IndexerTritonImpl
        ):
            raise ValueError(
                "MiniMax-M3 fused decode sparse-table construction is ROCm-only"
            )
        return self.impl(
            index_query,
            attention_block_table=attention_block_table,
            sparse_block_table_out=sparse_block_table_out,
            sparse_context_lens_out=sparse_context_lens_out,
            block_page_stride=block_page_stride,
        )
