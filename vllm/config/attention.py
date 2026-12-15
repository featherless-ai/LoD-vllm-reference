# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import fnmatch
import math
import re
from dataclasses import field
from typing import Any, Literal

from pydantic import Field, field_validator

from vllm.config.utils import CompileFactors, config, get_compile_factors
from vllm.v1.attention.backends.mla.prefill.registry import MLAPrefillBackendEnum
from vllm.v1.attention.backends.registry import AttentionBackendEnum

IndexerKVDType = Literal["auto", "bf16", "fp8", "mxfp4", "nvfp4"]
MiniMaxM3MSADecodeBackend = Literal["triton", "cutlass"]
LoDSummaryDType = Literal["bf16", "fp32"]
LoDCachePolicy = Literal["rebuild", "cache"]
LoDRefinementMode = Literal["token", "page", "none"]
LoDKeyScaling = Literal["rms", "mean"]
LoDResidualKeyScaling = Literal["mean", "rms", "none"]
LoDRoutingMode = Literal["topk", "threshold"]
LoDThresholdRule = Literal["region", "entry"]
LoDCentroidAssignmentMode = Literal["dot", "cosine", "coherence"]


def _extract_lod_layer_index(layer_name: str) -> int | None:
    """Extract numeric transformer layer index from a vLLM layer prefix."""
    if not layer_name:
        return None
    parts = layer_name.split(".")
    for idx, part in enumerate(parts):
        if part == "layers" and idx + 1 < len(parts) and parts[idx + 1].isdigit():
            return int(parts[idx + 1])
    # Other numeric segments can be tensor-parallel ranks or MTP indices.
    # Nonstandard prefixes must supply layer_idx explicitly.
    return None


@config
class LoDConfigBase:
    """Base Level-of-Detail (LoD) configuration shared by sparse and full attention."""

    enabled: bool = False
    """Master switch for this LoD subsystem."""

    layers: list[int] | str | None = None
    """Optional layer filter: list of integer layer indices (e.g. [5, 11, 17]),
    glob/regex pattern on layer name, or None for all eligible layers."""

    exclude_first_k_layers: int = 0
    """Exempt the first K layers (layer_idx < K) so they remain exact."""

    exclude_last_k_layers: int = 0
    """Exempt the last K layers (layer_idx >= total_layers - K) so they remain exact."""

    summary_dtype: LoDSummaryDType = "bf16"
    """Storage dtype for Tier 1, Tier 2, and Centroid summaries ('bf16' or 'fp32')."""

    rms_scale_max: float | None = None
    """Optional upper clamp on the RMS rescale factor (None = unclamped)."""

    page_enabled: bool = True
    """Enable Tier 1 contiguous page summaries."""

    page_size: int = 64
    """Tokens per Tier 1 page (16, 32, 64, 128). Must divide parent block_size."""

    page_cache_policy: LoDCachePolicy = "rebuild"
    """Cache policy for Tier 1 pages ('rebuild' for request-local workspace,
    'cache' for block-aligned side cache)."""

    chunk_enabled: bool = False
    """Enable Tier 2 chunk summaries over Tier 1 pages or Tier 0 tokens."""

    chunk_size: int = 128
    """Tokens per Tier 2 chunk (must be a multiple of page_size)."""

    chunk_cache_policy: LoDCachePolicy = "rebuild"
    """Cache policy for Tier 2 chunks ('rebuild' or 'cache')."""

    centroid_enabled: bool = False
    """Enable dynamic novelty-seeded centroids."""

    centroid_cache_policy: LoDCachePolicy = "rebuild"
    """Centroid policy: rebuild or cache periodic state snapshots."""

    centroid_snapshot_blocks: int = 16
    """Block interval between full centroid state snapshots under 'cache'."""

    centroid_update_tokens: int = 128
    """Token interval at which new pages/chunks are merged into centroids."""

    route_count: int | None = None
    """Top centroids per query/KV head; None derives this from page_size."""

    centroid_min_count: int | None = None
    """Minimum centroid capacity (auto-derived from page_size if None)."""

    centroid_growth_factor: float | None = None
    """sqrt(T) centroid target growth factor (auto-derived from page_size if None)."""

    centroid_max_pages: int = 64
    """Maximum posting-list capacity (in blocks/pages) per centroid."""

    centroid_assignment_mode: LoDCentroidAssignmentMode = "dot"
    """Centroid similarity geometry for novelty seeding and assignment:
    'dot' (legacy inner product), 'cosine' (Paper §3.2 non-QK-norm directional),
    or 'coherence' (Paper §3.2 Eq. 10 QK-norm cos(k, k_bar) * rho_r)."""

    routing_population_weight: bool = False
    """Add +log(count) population weight to top-k routing scores (Paper §2.3)."""

    centroid_refinement_cap: int | None = None
    """Optional population cap B (Paper §2.4/§3.1, e.g. 1024): regions with
    count > B remain closed coarse summaries and are excluded from opening."""

    routing_mode: LoDRoutingMode = "topk"
    """Outer region/centroid selection policy ('topk' or Appendix A.6 'threshold')."""

    prefill_routing_mode: LoDRoutingMode | None = None
    """Optional prefill override for routing_mode (None inherits routing_mode).
    Safe to mix with a different decode_routing_mode because native KV cache and
    summary caches are layout-identical across both modes."""

    decode_routing_mode: LoDRoutingMode | None = None
    """Optional decode override for routing_mode (None inherits routing_mode).
    Safe to mix with a different prefill_routing_mode because native KV cache and
    summary caches are layout-identical across both modes."""

    threshold_rule: LoDThresholdRule = "entry"
    """Outer region threshold scaling rule when routing_mode='threshold':
    'entry' uses Appendix A.6 O(sqrt(n)) budget pi_r / n_r > 1 / (b * sqrt(n)),
    'region' uses equal-region scaling pi_r > c / N_regions."""

    region_threshold: float = 64.0
    """Outer threshold parameter (b for 'entry' rule, c for 'region' rule;
    default 64.0 is calibrated as b for threshold_rule='entry')."""

    prefill_region_threshold: float | None = None
    """Optional prefill override for region_threshold (None inherits
    region_threshold)."""

    normalize_routing_query: bool = False
    """Optional per-head query RMS normalization for routing logits only
    (Paper §3.2 Eq. 11; native unnormalized q is still used for attention)."""

    refinement: LoDRefinementMode = "token"
    """Candidate refinement granularity ('token' for exact 1-token KV scan,
    'page' for Tier 1 page summary scan, 'none' for direct coarse output)."""

    @field_validator(
        "page_size",
        "chunk_size",
        "centroid_snapshot_blocks",
        "centroid_update_tokens",
        "centroid_max_pages",
        "centroid_refinement_cap",
        "route_count",
        "centroid_min_count",
        "candidate_k",
        "chunk_candidate_k",
        "window_chunks",
        "top_chunks",
        "top_pages",
        "adaptive_min_active_tokens",
        mode="before",
        check_fields=False,
    )
    @classmethod
    def _positive_integer(cls, value: Any) -> Any:
        # None is valid only on the optional auto-resolved fields; pydantic
        # rejects it for all required integer fields after this validator.
        if value is not None and (type(value) is not int or value <= 0):
            raise ValueError("LoD counts and sizes must be positive integers")
        return value

    @field_validator(
        "exclude_first_k_layers",
        "exclude_last_k_layers",
        "sink_tokens",
        "local_tokens",
        "min_active_tokens",
        mode="before",
        check_fields=False,
    )
    @classmethod
    def _nonnegative_integer(cls, value: Any) -> Any:
        if type(value) is not int or value < 0:
            raise ValueError("LoD boundaries must be nonnegative integers")
        return value

    @field_validator(
        "rms_scale_max",
        "centroid_growth_factor",
        "region_threshold",
        "prefill_region_threshold",
        "page_threshold",
        "prefill_page_threshold",
        mode="before",
        check_fields=False,
    )
    @classmethod
    def _numeric_factor(cls, value: Any) -> Any:
        if value is not None and type(value) not in (int, float):
            raise ValueError("LoD scaling factors must be numeric, not bool or strings")
        return value

    @field_validator(
        "normalize_routing_query",
        "routing_population_weight",
        mode="before",
        check_fields=False,
    )
    @classmethod
    def _boolean_flag(cls, value: Any) -> Any:
        if type(value) is not bool:
            raise ValueError("LoD boolean flags must be bool")
        return value

    @field_validator("layers", mode="before")
    @classmethod
    def _validate_layers(cls, value: Any) -> Any:
        if isinstance(value, list):
            if any(type(index) is not int or index < 0 for index in value):
                raise ValueError("LoD layer indices must be nonnegative integers")
        elif isinstance(value, str):
            value = value.strip()
            if not value or value in ("glob:", "regex:"):
                raise ValueError("LoD layer pattern must not be empty")
            if value.startswith("regex:"):
                try:
                    re.compile(value[len("regex:") :])
                except re.error as error:
                    raise ValueError("Invalid LoD layer regex") from error
        elif value is not None:
            raise ValueError("LoD layers must be an integer list, pattern or None")
        return value

    def __post_init__(self) -> None:
        if self.page_size <= 0 or (self.page_size & (self.page_size - 1)) != 0:
            raise ValueError(
                f"LoD page_size must be a positive power of two, got {self.page_size}"
            )
        if self.chunk_size <= 0 or (self.chunk_size & (self.chunk_size - 1)) != 0:
            raise ValueError(
                f"LoD chunk_size must be a positive power of two, got {self.chunk_size}"
            )
        if (
            self.page_enabled
            and self.chunk_enabled
            and (self.chunk_size % self.page_size != 0)
        ):
            raise ValueError(
                f"LoD chunk_size ({self.chunk_size}) must be a multiple of "
                f"page_size ({self.page_size})"
            )
        if self.exclude_first_k_layers < 0 or self.exclude_last_k_layers < 0:
            raise ValueError(
                "LoD exclude_first_k_layers and exclude_last_k_layers must be >= 0"
            )
        if self.centroid_snapshot_blocks <= 0:
            raise ValueError("LoD centroid_snapshot_blocks must be positive")
        if (
            self.centroid_update_tokens <= 0
            or (self.centroid_update_tokens & (self.centroid_update_tokens - 1)) != 0
        ):
            raise ValueError(
                "LoD centroid_update_tokens must be a positive power of two"
            )
        if self.centroid_max_pages <= 0:
            raise ValueError("LoD centroid_max_pages must be positive")
        if self.centroid_assignment_mode not in ("dot", "cosine", "coherence"):
            raise ValueError(
                "LoD centroid_assignment_mode must be 'dot', 'cosine', or 'coherence'"
            )
        if not isinstance(self.routing_population_weight, bool):
            raise ValueError("LoD routing_population_weight must be bool")
        if self.centroid_refinement_cap is not None and (
            type(self.centroid_refinement_cap) is not int
            or self.centroid_refinement_cap <= 0
        ):
            raise ValueError(
                "LoD centroid_refinement_cap must be a positive integer or None"
            )
        if self.routing_mode not in ("topk", "threshold"):
            raise ValueError("LoD routing_mode must be 'topk' or 'threshold'")
        if self.threshold_rule not in ("region", "entry"):
            raise ValueError("LoD threshold_rule must be 'region' or 'entry'")
        if not isinstance(self.normalize_routing_query, bool):
            raise ValueError("LoD normalize_routing_query must be bool")
        for name, val in (
            ("region_threshold", self.region_threshold),
            ("prefill_region_threshold", self.prefill_region_threshold),
        ):
            if val is None:
                continue
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
                or val <= 0.0
            ):
                raise ValueError(f"LoD {name} must be a finite positive float")
        if self.rms_scale_max is not None and (
            not math.isfinite(self.rms_scale_max) or self.rms_scale_max < 1.0
        ):
            raise ValueError("LoD rms_scale_max must be finite and >= 1.0")
        if self.centroid_growth_factor is not None and (
            not math.isfinite(self.centroid_growth_factor)
            or self.centroid_growth_factor <= 0
        ):
            raise ValueError("LoD centroid_growth_factor must be finite and positive")
        if self.centroid_enabled:
            unit = (
                self.chunk_size
                if self.chunk_enabled
                else (self.page_size if self.page_enabled else 1)
            )
            if self.centroid_update_tokens % unit:
                raise ValueError("LoD centroid updates must contain whole input units")
        if self.enabled and not (
            self.page_enabled or self.chunk_enabled or self.centroid_enabled
        ):
            raise ValueError("Enabled LoD requires at least one summary tier")
        if self.refinement == "page" and not self.page_enabled:
            raise ValueError("LoD refinement='page' requires page_enabled=True")
        for attr in ("prefill_routing_mode", "decode_routing_mode"):
            override = getattr(self, attr)
            if override is not None and override not in ("topk", "threshold"):
                raise ValueError(f"Unsupported LoD {attr}={override!r}")

    def resolved_prefill_routing_mode(self) -> LoDRoutingMode:
        """Return effective routing mode for prefill ('topk' or 'threshold')."""
        return (
            self.routing_mode
            if self.prefill_routing_mode is None
            else self.prefill_routing_mode
        )

    def resolved_decode_routing_mode(self) -> LoDRoutingMode:
        """Return effective routing mode for decode ('topk' or 'threshold')."""
        return (
            self.routing_mode
            if self.decode_routing_mode is None
            else self.decode_routing_mode
        )

    @property
    def uses_threshold(self) -> bool:
        """True if either prefill or decode uses threshold routing."""
        return (
            self.resolved_prefill_routing_mode() == "threshold"
            or self.resolved_decode_routing_mode() == "threshold"
        )

    def resolved_route_count(self) -> int:
        if self.route_count is not None:
            return int(self.route_count)
        return 4 if self.page_size <= 32 else 8

    def resolved_centroid_min_count(self) -> int:
        if self.centroid_min_count is not None:
            return int(self.centroid_min_count)
        return 256 if self.page_size <= 32 else 128

    def resolved_centroid_growth_factor(self) -> float:
        if self.centroid_growth_factor is not None:
            return float(self.centroid_growth_factor)
        if self.page_size <= 16:
            return 4.0
        if self.page_size <= 64:
            return 2.0
        return 1.0

    def is_layer_enabled(
        self,
        layer_name: str = "",
        layer_idx: int | None = None,
        total_layers: int | None = None,
    ) -> bool:
        """Check whether LoD is enabled for the given transformer layer."""
        if not self.enabled:
            return False
        resolved_idx = (
            layer_idx if layer_idx is not None else _extract_lod_layer_index(layer_name)
        )
        if self.exclude_first_k_layers or self.exclude_last_k_layers:
            if resolved_idx is None:
                raise ValueError("LoD boundary filtering requires a layer index")
            if self.exclude_last_k_layers and (
                total_layers is None or total_layers <= 0
            ):
                raise ValueError("LoD last-layer exclusion requires total_layers")
        if resolved_idx is not None and (
            resolved_idx < 0
            or (total_layers is not None and resolved_idx >= total_layers)
        ):
            return False
        if resolved_idx is not None and resolved_idx >= 0:
            if (
                self.exclude_first_k_layers > 0
                and resolved_idx < self.exclude_first_k_layers
            ):
                return False
            if (
                self.exclude_last_k_layers > 0
                and total_layers is not None
                and total_layers > 0
                and resolved_idx >= (total_layers - self.exclude_last_k_layers)
            ):
                return False
        if self.layers is None:
            return True
        if isinstance(self.layers, list):
            if resolved_idx is None:
                return False
            return resolved_idx in self.layers
        pattern = str(self.layers).strip()
        if pattern.startswith("glob:"):
            return fnmatch.fnmatchcase(layer_name, pattern[len("glob:") :])
        if pattern.startswith("regex:"):
            return bool(re.search(pattern[len("regex:") :], layer_name))
        # Support comma-separated integer list in string form (e.g. "5,11,17")
        tokens = [t.strip() for t in pattern.split(",") if t.strip()]
        if tokens and all(t.isdigit() for t in tokens):
            if resolved_idx is None:
                return False
            return resolved_idx in {int(t) for t in tokens}
        if fnmatch.fnmatch(layer_name, pattern):
            return True
        try:
            return bool(re.search(pattern, layer_name))
        except re.error:
            return False

    def compile_factors(self) -> CompileFactors:
        return get_compile_factors(self, set())


@config
class SparseAttLoDConfig(LoDConfigBase):
    """Level-of-Detail (LoD) configuration for sparse attention / lightning indexers."""

    key_scaling: LoDKeyScaling = "rms"
    """Scaling applied to summary keys ('rms' restores mean constituent token RMS,
    'mean' uses plain arithmetic mean)."""

    chunk_candidate_k: int = 64
    """Top Tier 2 chunks passed to Tier 1 when routing without centroids."""

    candidate_k: int = 32
    """Number of coarse candidate sparse blocks passed into Stage 2 refinement."""

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.prefill_region_threshold is not None:
            raise ValueError(
                "SparseAttLoDConfig does not yet wire prefill_region_threshold; "
                "set region_threshold instead"
            )
        if self.candidate_k <= 0:
            raise ValueError("SparseAttLoDConfig candidate_k must be positive")
        if self.chunk_candidate_k <= 0:
            raise ValueError("SparseAttLoDConfig chunk_candidate_k must be positive")


@config
class FullAttLoDConfig(LoDConfigBase):
    """Level-of-Detail configuration for dense, GQA and MLA attention."""

    rms_scale_max: float | None = 2.5
    """Upper clamp on the RMS rescale factor (default 2.5 for full attention)."""

    page_size: int = 16
    """Tokens per Tier 1 page (default 16 for full attention)."""

    page_cache_policy: LoDCachePolicy = "cache"
    """Cache policy for Tier 1 pages (default 'cache' indexed by physical block_id)."""

    chunk_enabled: bool = True
    """Enable Tier 2 chunk summaries over Tier 1 pages by default."""

    chunk_size: int = 64
    """Tokens per Tier 2 chunk (default 64 = 4 pages of 16 tokens)."""

    chunk_cache_policy: LoDCachePolicy = "cache"
    """Cache policy for Tier 2 chunks (default 'cache' keyed by chunk leader block)."""

    routing_key_scaling: LoDKeyScaling = "rms"
    """Key scaling used when scoring summaries for Top-K routing ('rms' or 'mean')."""

    residual_key_scaling: LoDResidualKeyScaling = "mean"
    """How unselected background summaries are folded into online softmax:
    'mean' uses q·k_mean + ln(|p|), 'rms' uses (q·k_mean)*rms_scale + ln(|p|),
    'none' drops unselected summaries."""

    window_chunks: int = 16
    """Tier 2 chunks per super-tile window (16 * 64 = 1024 tokens)."""

    top_chunks: int = 4
    """Number of winning Tier 2 chunks opened per super-tile window."""

    top_pages: int = 2
    """Number of winning Tier 1 pages opened for exact token attention per window."""

    sink_tokens: int = 256
    """Leading tokens ([0, sink_tokens)) always attended at exact 1-token resolution."""

    local_tokens: int = 1024
    """Trailing local window tokens always attended at exact 1-token resolution."""

    min_active_tokens: int = 4096
    """Minimum sequence length before distant LoD activates."""

    page_routing_mode: LoDRoutingMode = "threshold"
    """Tier-1 page selection policy inside opened subchunks under 'threshold'
    ('threshold' normalizes page proxy weights within each 4-page subchunk against
    page_threshold / 4 with independent per-query-row frontiers; 'topk' falls back
    to tile-shared top_pages ranking per super-tile)."""

    page_threshold: float = 0.5
    """Within-subchunk Tier-1 page threshold c_page (opens p_{p|r} > c_page / 4)."""

    prefill_page_threshold: float | None = None
    """Optional 2D prefill override (q_len > 16) for page_threshold per sequence
    (None inherits page_threshold)."""

    adaptive_min_active_tokens: int | None = None
    """Optional causal-prefix cutoff (evaluated per query tile) at or below which
    queries execute 'topk' routing before transitioning to 'threshold' routing
    (None = min_active_tokens)."""

    reserve_kv_memory: bool = True
    """Reserve LoD side-cache bytes per block in the KV cache planner."""

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.window_chunks <= 0 or self.top_chunks <= 0 or self.top_pages <= 0:
            raise ValueError(
                "FullAttLoDConfig window and top-k counts must be positive"
            )
        if self.top_chunks > self.window_chunks:
            raise ValueError("FullAttLoDConfig top_chunks cannot exceed window_chunks")
        if (
            self.page_enabled
            and self.chunk_enabled
            and (self.top_pages > self.top_chunks * (self.chunk_size // self.page_size))
        ):
            raise ValueError("FullAttLoDConfig top_pages exceeds opened chunk capacity")
        if self.sink_tokens < 0 or self.local_tokens < 0 or self.min_active_tokens < 0:
            raise ValueError(
                "FullAttLoDConfig token window bounds must be non-negative"
            )
        if self.page_routing_mode not in ("topk", "threshold"):
            raise ValueError(
                "FullAttLoDConfig page_routing_mode must be 'topk' or 'threshold'"
            )
        for name, val in (
            ("page_threshold", self.page_threshold),
            ("prefill_page_threshold", self.prefill_page_threshold),
        ):
            if val is None:
                continue
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
                or val <= 0.0
            ):
                raise ValueError(
                    f"FullAttLoDConfig {name} must be a finite positive float"
                )
        for name, val in (
            ("page_threshold", self.page_threshold),
            ("prefill_page_threshold", self.prefill_page_threshold),
        ):
            if val is not None and val > 4.0:
                raise ValueError(
                    f"FullAttLoDConfig {name} must be <= 4.0 "
                    "(within-subchunk p_{p|r} > c_page / 4)"
                )
        if self.adaptive_min_active_tokens is not None and (
            isinstance(self.adaptive_min_active_tokens, bool)
            or not isinstance(self.adaptive_min_active_tokens, int)
            or self.adaptive_min_active_tokens < self.min_active_tokens
            or self.adaptive_min_active_tokens % 16 != 0
        ):
            raise ValueError(
                "FullAttLoDConfig adaptive_min_active_tokens must be a "
                "16-token-aligned integer >= min_active_tokens"
            )


@config
class HiSparseConfig:
    """Configuration for HiSparse DSA and QSA KV offloading."""

    device_buffer_size: int | None = Field(default=None, gt=0)
    """Total per-request GPU hot-buffer rows, including the newest-token slot.

    Defaults to one top-k per decode query plus one top-k of LRU slack. The
    physical allocation is rounded up to the GPU cache block size selected
    from the active backends.
    """

    eager_host_mirror: bool = True
    """Mirror decode-written KV rows to the host pool during the forward so
    page spills complete without moving data. When disabled, decode rows stay
    resident-only and evicted pages are copied to host at spill time. Prefill
    rows are always mirrored during the forward."""


@config
class AttentionConfig:
    """Configuration for attention mechanisms in vLLM."""

    backend: AttentionBackendEnum | None = None
    """Attention backend to use. Use "auto" or None for automatic
    selection. TORCH_SDPA is reserved for multi-modal encoder attention."""

    minimax_m3_msa_decode_backend: MiniMaxM3MSADecodeBackend = "cutlass"
    """Sparse decode kernel used by the MiniMax M3 MSA backend. "cutlass" falls
    back to Triton where the CUTLASS kernel does not support the platform, KV
    cache dtype, or head layout."""

    backend_per_kind: dict[str, AttentionBackendEnum] = field(default_factory=dict)
    """Per-KV-cache-group attention backend overrides, keyed by
    `KVCacheSpecKind` (e.g. `{"mla_attention": "FLASHINFER_MLA",
    "sliding_window_mla": "TRITON_MLA"}`). This lets a model that splits its
    layers across multiple KV-cache groups (e.g. interleaved full and
    sliding-window attention) use a different backend per group.

    An entry overrides `backend` for layers of the matching kind; kinds not
    listed fall back to `backend` (or automatic selection). A selected backend
    that is invalid for that kind raises at startup."""

    flash_attn_version: Literal[2, 3, 4] | None = None
    """Force vllm to use a specific flash-attention version (2, 3, or 4).
    Only valid when using the flash-attention backend."""

    flash_attn_max_num_splits_for_cuda_graph: int = 32
    """Flash Attention max number splits for cuda graph decode."""

    tokenspeed_mla_min_split_kv: int = Field(default=1, ge=1, le=256)
    """Minimum KV splits for TokenSpeed MLA decode. The default of 1 preserves
    automatic scheduling. Larger values request a split floor and may increase
    workspace memory. Only applies to the TokenSpeed MLA backend."""

    tq_max_kv_splits_for_cuda_graph: int = 32
    """TurboQuant max NUM_KV_SPLITS for cuda graph decode.
    Fixes the split count so grid dimensions are constant across captures,
    and buffers can be pre-allocated to avoid inflating the memory estimate."""

    use_trtllm_attention: bool | None = None
    """If set to True/False, use or don't use the TRTLLM attention backend
    in flashinfer. If None, auto-detect the attention backend in flashinfer."""

    disable_flashinfer_q_quantization: bool = False
    """If set, when using fp8 kv, do not quantize Q to fp8."""

    mla_prefill_backend: MLAPrefillBackendEnum | None = None
    """MLA prefill backend to use. If None, will be selected automatically.
    Valid options: FLASH_ATTN (FA3/FA4), FLASHINFER, TRTLLM_RAGGED; on ROCm,
    ROCM_AITER_FA and ROCM_AITER_FLYDSL_FP8. ROCM_AITER_FLYDSL_FP8 is opt-in
    (gfx950, bf16 models): it quantizes Q/K/V to FP8 per tensor at runtime and
    falls back to ROCM_AITER_FA for inputs the FlyDSL kernel cannot take."""

    use_prefill_query_quantization: bool = False
    """If set, quantize query for attention in prefill. On ROCM_AITER_FA
    (gfx942 and gfx950, FP8 KV cache) this applies to the full-attention
    layers. As in the attention backends that quantize the query with an FP8
    KV cache, the query uses the layer's static q scale, 1.0 unless the
    checkpoint provides one, so values whose magnitude exceeds the FP8 maximum
    are clipped."""

    flashinfer_paged_backend: Literal["trtllm-gen", "cake"] = "trtllm-gen"
    """FlashInfer backend of the FLASHINFER backend's paged TRTLLM decode and
    prefill calls. Set to "cake" by `--attention-backend CAKE`."""

    trtllm_ragged_backend: Literal["trtllm-gen", "cute-dsl"] = "trtllm-gen"
    """Kernel backend for cached-context TRTLLM_RAGGED MLA prefill.
    CuTe DSL requires FP8 queries for head dimension 192 and does not support
    head dimension 256. New-token prefill always uses TRTLLM."""

    indexer_kv_dtype: IndexerKVDType | str = "auto"
    """Data type for the sparse-attention indexer K cache. "auto" picks the
    model's default (bf16 for MiniMax M3, fp8 for the DeepSeek sparse
    indexer, mxfp4 for DeepSeek-V4 on ROCm CDNA4 with aiter). Quantized
    formats (fp8, mxfp4, nvfp4) require indexer kernel support in the
    backend; MiniMax M3 supports nvfp4 on SM100/SM103/SM107 with at most 8
    decode queries per request."""

    indexer_decode_cp: bool = False
    """Split the sparse-attention indexer's decode scoring across the
    tensor-parallel ranks by context instead of by index head: each rank scores
    a 1/TP slice of the index-K pages for every head and the ranks exchange
    their local top-k, so each reads 1/TP of the index-K cache per sparse
    layer. The index-K cache stays replicated, so this is unrelated to
    `--decode-context-parallel-size`, which shards the KV cache itself; the two
    cannot be combined. Implemented for the MiniMax M3 NVFP4 indexer, which
    needs `indexer_kv_dtype="nvfp4"` and TP 4 (one index head per rank); it is
    ignored with a warning where it does not apply. It pays off from about 4
    concurrent decodes at 128K context and grows with batch and context."""

    indexer_sparse_logits: bool | None = None
    """Score only candidate blocks in the DeepSeek V4.1 two-level indexer.
    None (default) enables it on SM90 and supported SM100 configurations;
    True forces it; False uses dense scoring. Requires no context parallelism.
    SM90 uses CuTe DSL with FP8 cache and dense fallback for short prefills.
    Unsupported cache, model geometry or microbatching raises at initialization,
    including with the default None.
    SM100 requires DeepGEMM >= 2.8 and DeepSelect (FP8/MXFP4 cache).
    ROCm gfx950 uses aiter with MXFP4 cache and remains opt-in."""

    indexer_logits_dtype: Literal["auto", "float32", "bfloat16"] = "auto"
    """Output dtype of DeepGEMM's dense MQA-logits kernels in the DeepSeek
    sparse-attention indexer, also used by Kimi K3. "auto" (default) picks the
    model's default: "bfloat16" for DeepSeek-V3.2 and DeepSeek-V4 on SM100,
    "float32" otherwise (Kimi K3 included).
    "float32" reduces the head-weighted scores in FP32 and feeds them to the
    top-k as is. "bfloat16" halves the logits memory; on SM100 it also reduces
    in BF16 with BF16 head weights and lets the top-k kernels that take BF16
    rank the logits directly (DeepSelect; in decode also the cooperative and
    persistent kernels), while the others read an FP32 copy. The sparse
    MQA-logits path (`indexer_sparse_logits`) emits BF16 on SM100 and FP32
    on SM90 and ROCm, independently of this setting."""

    sparse_mla_shard_q: bool = True
    """Under tensor parallelism, shard sparse-MLA (DSA) prefill by token
    instead of by head: each TP rank runs the indexer and the sparse attention
    for its slice of the tokens with all heads, and all-to-all exchanges move
    the query and the attention output between the layouts. Applies to steps
    with at least `sparse_mla_shard_q_min_tokens` prefill tokens on the
    FlashInfer sparse MLA or FlashAttention sparse MLA backend, or on FlashMLA
    sparse with an FP8 DeepSeek KV cache, without PCP.
    Under DCP (on FlashInfer and SM100, with
    the DCP group equal to the TP group), each rank attends a gathered copy of
    its tokens' context instead of the DCP-local cache. A mixed step's decode
    tokens stay sharded by head in the default mode (on the DCP path under
    DCP). On ROCm, models that opt in (currently HY4) shard on
    `ROCM_AITER_MLA_SPARSE` with an `fp8_ds_mla` KV cache or
    `VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA=1`, and only with fewer than 16
    local heads (e.g. HY4 at TP8). DeepSeek-V4.1 on ROCm shards only its
    indexer prefill this way and all-gathers the top-k back, with its
    attention sharded by head."""

    sparse_mla_shard_q_mode: Literal["default", "fuse_sp"] = "default"
    """ShardQ projection and communication mode. "default" uses head-sharded
    projections followed by query and output all-to-all exchanges. "fuse_sp"
    keeps contiguous SP input shards through the projections on the NVIDIA
    DeepSeek-V3.2 / GLM DSA path with `use_sequence_parallel_moe`, PP=1, and
    DCP=1: Q weights are replicated, compact KV and indexer K inputs are
    gathered for complete caches, and only the attention output is exchanged.
    Mixed steps then shard decode rows by token too. This trades additional
    Q/UK weight memory and less balanced causal indexer work for eliminating
    the hidden-state all-gather and query all-to-all. Requires
    `sparse_mla_shard_q=True`; unsupported configurations and ineligible
    steps retain the default path. `fuse_sp` is disabled when HiSparse is
    active."""

    sparse_mla_shard_q_min_tokens: int = Field(default=1024, ge=1)
    """Minimum number of tokens after a step's decodes (requests of at most
    `max_decode_query_len` tokens) for `sparse_mla_shard_q` to apply. Below
    it the all-to-all exchanges can cost more than they save."""

    minimax_m3_indexer_cp: bool = False
    """MiniMax M3 on ROCm with tensor_parallel_size > 1: score the sparse
    indexer context-parallel at decode. Each rank reads 1/TP of the index
    cache, scores every index head on it, and per-head top-k candidates are
    exchanged and merged, so the selected blocks match the default path.
    `indexer_kv_dtype` picks the kernels that do it: a bf16 index cache ("auto"
    or "bf16") runs the Triton CP indexer, an fp8 e4m3 one the AITER MSA CP
    indexer on gfx950. This shards indexer *work* and not the KV cache, so it
    is not `decode_context_parallel_size` and requires that to be 1."""

    hisparse_config: HiSparseConfig | None = None
    """HiSparse host-resident KV configuration. Setting this enables experimental
    Model Runner V2-only HiSparse DSA and QSA decode hot-buffering. It is inferred
    with defaults when HiSparseConnector is configured (directly or via
    MultiConnector); set it explicitly only to tune its fields."""

    use_non_causal: bool = False
    """Whether to use non-causal (bidirectional) attention."""

    sparse_mla_force_mqa: bool = False
    """Force sparse MLA to use forward_mqa for all requests, including prefill.
    When False (default), pure prefill batches use forward_mha when implemented.
    Set to True to always use the MQA path."""

    sparse_mla_prefill_workspace_factor: int | None = Field(default=None, ge=2)
    """Sparse MLA prefill workspace size, in multiples of `max_model_len`.
    FlashMLA sparse gathers a prefill step's context KV into this workspace and
    runs attention in more chunks when the step holds more. The sparse indexer's
    prefill K buffer is sized to fit in the same memory. Lower values return
    memory to the KV cache at long `max_model_len`; the minimum of 2 leaves room
    for a full-length request's context-parallel shard. If None, 5 when
    `max_model_len` is at most 256K tokens, else 2."""

    flex_attn_block_m: int | None = None
    """Triton kernel BLOCK_M tile size for flex attention.
    Must be a power of 2 >= 16. If None and VLLM_BATCH_INVARIANT=1,
    defaults to 16."""

    flex_attn_block_n: int | None = None
    """Triton kernel BLOCK_N tile size for flex attention.
    Must be a power of 2 >= 16. If None and VLLM_BATCH_INVARIANT=1,
    defaults to 16."""

    flex_attn_q_block_size: int | None = None
    """Logical Q block size for the flex attention block mask.
    Must be a power of 2 and divisible by flex_attn_block_m.
    If None, uses 16 for paged KV attention and 128 for encoder-only
    attention."""

    flex_attn_kv_block_size: int | None = None
    """Logical KV block size for the flex attention block mask.
    Must be a multiple of 16 and divisible by flex_attn_block_n.
    If None, uses the KV cache block size for paged KV attention and 128
    for encoder-only attention."""

    sparse_lod: SparseAttLoDConfig = field(default_factory=SparseAttLoDConfig)
    """Level-of-Detail (LoD) configuration for sparse attention / lightning indexers."""

    full_attn_lod: FullAttLoDConfig = field(default_factory=FullAttLoDConfig)
    """Level-of-Detail configuration for dense, GQA and MLA full attention."""

    def __post_init__(self) -> None:
        msa_aliases: dict[AttentionBackendEnum, MiniMaxM3MSADecodeBackend] = {
            AttentionBackendEnum.CUTLASS_MSA: "cutlass",
            AttentionBackendEnum.TRITON_MSA: "triton",
        }
        if self.backend in msa_aliases:
            self.minimax_m3_msa_decode_backend = msa_aliases[self.backend]
            # The alias selects only MiniMax's sparse decode kernel. Dense
            # layers still use the platform's normal automatic backend.
            self.backend = None
        if self.backend == AttentionBackendEnum.CAKE:
            self.flashinfer_paged_backend = "cake"
            self.backend = AttentionBackendEnum.FLASHINFER
        if AttentionBackendEnum.TORCH_SDPA in (
            self.backend,
            *self.backend_per_kind.values(),
        ):
            raise ValueError(
                "TORCH_SDPA is only supported for multi-modal encoder attention "
                "and cannot be used as a decoder attention backend."
            )
        # Checked here rather than at indexer selection, which the two CP
        # backends reach separately: bf16 goes to the Triton indexer and fp8
        # to the AITER MSA one, so neither ever sees the other's dtype and
        # neither can speak for the dtypes that have no CP indexer at all.
        if self.minimax_m3_indexer_cp and self.indexer_kv_dtype not in (
            "auto",
            "bf16",
            "fp8",
            "fp8_e4m3",
        ):
            raise ValueError(
                "minimax_m3_indexer_cp requires a bf16 or fp8 e4m3 index cache "
                "(indexer_kv_dtype 'auto', 'bf16', 'fp8' or 'fp8_e4m3'), got "
                f"{self.indexer_kv_dtype!r}"
            )

    def resolve_indexer_kv_dtype(
        self, default: IndexerKVDType | str
    ) -> IndexerKVDType | str:
        """Resolve `indexer_kv_dtype`, substituting `default` for "auto"."""
        if self.indexer_kv_dtype == "auto":
            return default
        return self.indexer_kv_dtype

    def resolve_indexer_logits_dtype(
        self, default: Literal["float32", "bfloat16"]
    ) -> Literal["float32", "bfloat16"]:
        """Resolve `indexer_logits_dtype`, substituting `default` for "auto"."""
        if self.indexer_logits_dtype == "auto":
            return default
        return self.indexer_logits_dtype

    def compile_factors(self) -> CompileFactors:
        """Provide a hash that uniquely identifies all the configs
        that affect the structure of the computation
        graph from input ids/embeddings to the final hidden states,
        excluding anything before input ids/embeddings and after
        the final hidden states.
        """
        return get_compile_factors(self, set())

    @field_validator("backend", mode="before")
    @classmethod
    def validate_backend_before(cls, value: Any) -> Any:
        """Enable parsing of the `backend` enum type from string.

        The special value "auto" is treated as None, which triggers
        automatic backend selection.
        """
        if isinstance(value, str):
            if value.lower() == "auto":
                return None
            return AttentionBackendEnum[value.upper()]
        return value

    @field_validator("mla_prefill_backend", mode="before")
    @classmethod
    def validate_mla_prefill_backend_before(cls, value: Any) -> Any:
        """Enable parsing of the `mla_prefill_backend` enum type from string."""
        if isinstance(value, str):
            return MLAPrefillBackendEnum[value.upper()]
        return value

    @field_validator("backend_per_kind", mode="before")
    @classmethod
    def validate_backend_per_kind_before(cls, value: Any) -> Any:
        """Parse the `backend_per_kind` map from strings.

        Keys must be valid `KVCacheSpecKind` values; values are parsed like
        `backend` (enum name, case-insensitive).
        """
        from vllm.v1.kv_cache_interface import KVCacheSpecKind

        if not isinstance(value, dict):
            return value
        valid_kinds = {kind.value for kind in KVCacheSpecKind}
        parsed: dict[str, AttentionBackendEnum] = {}
        for kind, backend in value.items():
            if kind not in valid_kinds:
                raise ValueError(
                    f"Unknown KV cache group kind '{kind}' in "
                    f"backend_per_kind. Valid kinds are: "
                    f"{', '.join(sorted(valid_kinds))}."
                )
            if isinstance(backend, str):
                backend = AttentionBackendEnum[backend.upper()]
            parsed[kind] = backend
        return parsed
