# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model-independent runtime geometry and configuration for Level-of-Detail (LoD)."""

import math
from dataclasses import dataclass

from vllm.config.attention import (
    FullAttLoDConfig,
    LoDCachePolicy,
    LoDCentroidAssignmentMode,
    LoDKeyScaling,
    LoDRefinementMode,
    LoDRoutingMode,
    LoDSummaryDType,
    LoDThresholdRule,
    SparseAttLoDConfig,
)


@dataclass(frozen=True)
class LoDGeometry:
    """Validated runtime geometry for Tier 1 (Page), Tier 2 (Chunk), and Centroid LoD.

    Keeps allocation blocks, kernel blocks, Tier 1 pages, and Tier 2 chunks explicit
    so block-table indexing and summary reductions remain aligned across both
    'rebuild' (request-local slot) and 'cache' (block-indexed) policies.
    """

    allocation_block_size: int = 256
    kernel_block_size: int = 128
    page_enabled: bool = True
    page_size: int = 64
    page_cache_policy: LoDCachePolicy = "rebuild"
    chunk_enabled: bool = False
    chunk_size: int = 64
    chunk_cache_policy: LoDCachePolicy = "rebuild"
    centroid_enabled: bool = False
    centroid_cache_policy: LoDCachePolicy = "rebuild"
    centroid_snapshot_blocks: int = 16
    centroid_update_tokens: int = 128
    route_count: int = 8
    centroid_min_count: int = 128
    centroid_growth_factor: float = 2.0
    centroid_max_pages: int = 64
    centroid_assignment_mode: LoDCentroidAssignmentMode = "dot"
    routing_population_weight: bool = False
    centroid_refinement_cap: int | None = None
    routing_mode: LoDRoutingMode = "topk"
    prefill_routing_mode: LoDRoutingMode | None = None
    decode_routing_mode: LoDRoutingMode | None = None
    threshold_rule: LoDThresholdRule = "entry"
    region_threshold: float = 64.0
    prefill_region_threshold: float | None = None
    page_routing_mode: LoDRoutingMode = "threshold"
    page_threshold: float = 0.5
    prefill_page_threshold: float | None = None
    min_active_tokens: int = 0
    adaptive_min_active_tokens: int | None = None
    normalize_routing_query: bool = False
    refinement: LoDRefinementMode = "token"
    summary_dtype: LoDSummaryDType = "bf16"
    key_scaling: LoDKeyScaling = "rms"
    rms_scale_max: float | None = None
    candidate_k: int = 32
    chunk_candidate_k: int = 64
    has_values: bool = False

    def __post_init__(self) -> None:
        for name in (
            "page_cache_policy",
            "chunk_cache_policy",
            "centroid_cache_policy",
        ):
            val = getattr(self, name)
            if val not in ("rebuild", "cache"):
                raise ValueError(
                    f"LoDGeometry {name} must be 'rebuild' or 'cache', got {val!r}"
                )
        for name in (
            "allocation_block_size",
            "kernel_block_size",
            "page_size",
            "chunk_size",
            "centroid_snapshot_blocks",
            "centroid_update_tokens",
            "route_count",
            "centroid_min_count",
            "centroid_max_pages",
            "candidate_k",
            "chunk_candidate_k",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(
                    f"LoDGeometry {name} must be a positive integer, got {value!r}"
                )
        if (
            type(self.centroid_growth_factor) not in (int, float)
            or not math.isfinite(self.centroid_growth_factor)
            or self.centroid_growth_factor <= 0
        ):
            raise ValueError("LoDGeometry centroid_growth_factor must be positive")
        for name in (
            "page_enabled",
            "chunk_enabled",
            "centroid_enabled",
            "has_values",
            "routing_population_weight",
            "normalize_routing_query",
        ):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"LoDGeometry {name} must be a bool")
        if self.centroid_assignment_mode not in ("dot", "cosine", "coherence"):
            raise ValueError(
                f"Unsupported LoDGeometry centroid_assignment_mode="
                f"{self.centroid_assignment_mode!r}"
            )
        if self.centroid_refinement_cap is not None and (
            type(self.centroid_refinement_cap) is not int
            or self.centroid_refinement_cap <= 0
        ):
            raise ValueError(
                "LoDGeometry centroid_refinement_cap must be a positive integer or None"
            )
        if self.routing_mode not in ("topk", "threshold"):
            raise ValueError(
                f"Unsupported LoDGeometry routing_mode={self.routing_mode!r}"
            )
        for attr in ("prefill_routing_mode", "decode_routing_mode"):
            override = getattr(self, attr)
            if override is not None and override not in ("topk", "threshold"):
                raise ValueError(f"Unsupported LoDGeometry {attr}={override!r}")
        if self.threshold_rule not in ("region", "entry"):
            raise ValueError(
                f"Unsupported LoDGeometry threshold_rule={self.threshold_rule!r}"
            )
        if self.page_routing_mode not in ("topk", "threshold"):
            raise ValueError(
                f"Unsupported LoDGeometry page_routing_mode={self.page_routing_mode!r}"
            )
        for name in (
            "region_threshold",
            "prefill_region_threshold",
            "page_threshold",
            "prefill_page_threshold",
        ):
            val = getattr(self, name)
            if val is not None and (
                type(val) not in (int, float) or not math.isfinite(val) or val <= 0
            ):
                raise ValueError(
                    f"LoDGeometry {name} must be a finite positive number or None"
                )
            if name in ("page_threshold", "prefill_page_threshold") and (
                val is not None and val > 4.0
            ):
                raise ValueError(f"LoDGeometry {name} must be in (0, 4.0], got {val!r}")
        if type(self.min_active_tokens) is not int or self.min_active_tokens < 0:
            raise ValueError("LoDGeometry min_active_tokens must be a nonnegative int")
        if self.adaptive_min_active_tokens is not None and (
            type(self.adaptive_min_active_tokens) is not int
            or self.adaptive_min_active_tokens < self.min_active_tokens
            or self.adaptive_min_active_tokens % 16 != 0
        ):
            raise ValueError(
                "LoDGeometry adaptive_min_active_tokens must be an int >= "
                "min_active_tokens and a multiple of 16"
            )
        if self.rms_scale_max is not None and (
            type(self.rms_scale_max) not in (int, float)
            or not math.isfinite(self.rms_scale_max)
            or self.rms_scale_max < 1
        ):
            raise ValueError("LoDGeometry RMS clamp must be finite and >= 1")
        if self.page_size & (self.page_size - 1) or self.chunk_size & (
            self.chunk_size - 1
        ):
            raise ValueError("LoDGeometry page/chunk sizes must be powers of two")
        if not self.page_enabled and self.page_size != 1:
            raise ValueError("LoDGeometry disabled pages must use unit token size")
        if not self.chunk_enabled and self.chunk_size != self.page_size:
            raise ValueError("LoDGeometry disabled chunks must use effective page size")
        if self.refinement == "page" and not self.page_enabled:
            raise ValueError("LoDGeometry page refinement requires pages")
        if self.allocation_block_size % self.kernel_block_size != 0:
            raise ValueError(
                f"LoDGeometry kernel_block_size ({self.kernel_block_size}) must divide "
                f"allocation_block_size ({self.allocation_block_size})"
            )
        if self.kernel_block_size % self.page_size != 0:
            raise ValueError(
                f"LoDGeometry page_size ({self.page_size}) must divide "
                f"kernel_block_size ({self.kernel_block_size})"
            )
        if self.chunk_size % self.page_size != 0:
            raise ValueError(
                f"LoDGeometry chunk_size ({self.chunk_size}) must be a multiple of "
                f"page_size ({self.page_size})"
            )
        if self.chunk_enabled and (
            max(self.chunk_size, self.kernel_block_size)
            % min(self.chunk_size, self.kernel_block_size)
        ):
            raise ValueError("LoDGeometry chunks must pack within or span whole blocks")
        if (
            self.chunk_enabled
            and self.chunk_cache_policy == "cache"
            and (
                max(self.chunk_size, self.allocation_block_size)
                % min(self.chunk_size, self.allocation_block_size)
            )
        ):
            raise ValueError(
                "LoDGeometry cached chunks must align to allocation blocks"
            )
        if (
            self.centroid_enabled
            and self.centroid_update_tokens % self.centroid_unit_size
        ):
            raise ValueError(
                "LoDGeometry centroid updates must contain whole input units"
            )
        if self.refinement not in ("token", "page", "none"):
            raise ValueError(f"Unsupported LoDGeometry refinement={self.refinement!r}")
        if self.summary_dtype not in ("bf16", "fp32"):
            raise ValueError(
                f"Unsupported LoDGeometry summary_dtype={self.summary_dtype!r}"
            )
        if self.key_scaling not in ("rms", "mean"):
            raise ValueError(
                f"Unsupported LoDGeometry key_scaling={self.key_scaling!r}"
            )

    @property
    def resolved_prefill_routing_mode(self) -> LoDRoutingMode:
        return (
            self.routing_mode
            if self.prefill_routing_mode is None
            else self.prefill_routing_mode
        )

    @property
    def resolved_decode_routing_mode(self) -> LoDRoutingMode:
        return (
            self.routing_mode
            if self.decode_routing_mode is None
            else self.decode_routing_mode
        )

    @property
    def uses_threshold(self) -> bool:
        return (
            self.resolved_prefill_routing_mode == "threshold"
            or self.resolved_decode_routing_mode == "threshold"
        )

    @classmethod
    def from_sparse_config(
        cls,
        cfg: SparseAttLoDConfig,
        *,
        allocation_block_size: int = 256,
        kernel_block_size: int = 128,
    ) -> "LoDGeometry":
        """Resolve sparse geometry without silently changing active tier sizes."""
        eff_page_size = cfg.page_size if cfg.page_enabled else 1
        eff_chunk_size = cfg.chunk_size if cfg.chunk_enabled else eff_page_size
        eff_update_tokens = cfg.centroid_update_tokens
        return cls(
            allocation_block_size=allocation_block_size,
            kernel_block_size=kernel_block_size,
            page_enabled=cfg.page_enabled,
            page_size=eff_page_size,
            page_cache_policy=cfg.page_cache_policy,
            chunk_enabled=cfg.chunk_enabled,
            chunk_size=eff_chunk_size,
            chunk_cache_policy=cfg.chunk_cache_policy,
            centroid_enabled=cfg.centroid_enabled,
            centroid_cache_policy=cfg.centroid_cache_policy,
            centroid_snapshot_blocks=cfg.centroid_snapshot_blocks,
            centroid_update_tokens=eff_update_tokens,
            route_count=cfg.resolved_route_count(),
            centroid_min_count=cfg.resolved_centroid_min_count(),
            centroid_growth_factor=cfg.resolved_centroid_growth_factor(),
            centroid_max_pages=cfg.centroid_max_pages,
            centroid_assignment_mode=cfg.centroid_assignment_mode,
            routing_population_weight=cfg.routing_population_weight,
            centroid_refinement_cap=cfg.centroid_refinement_cap,
            routing_mode=cfg.routing_mode,
            prefill_routing_mode=cfg.prefill_routing_mode,
            decode_routing_mode=cfg.decode_routing_mode,
            threshold_rule=cfg.threshold_rule,
            region_threshold=cfg.region_threshold,
            prefill_region_threshold=cfg.prefill_region_threshold,
            normalize_routing_query=cfg.normalize_routing_query,
            refinement=cfg.refinement,
            summary_dtype=cfg.summary_dtype,
            key_scaling=cfg.key_scaling,
            rms_scale_max=cfg.rms_scale_max,
            candidate_k=cfg.candidate_k,
            chunk_candidate_k=cfg.chunk_candidate_k,
            has_values=False,
        )

    @classmethod
    def from_full_attn_config(
        cls,
        cfg: FullAttLoDConfig,
        *,
        allocation_block_size: int = 16,
        kernel_block_size: int = 16,
    ) -> "LoDGeometry":
        """Resolve full-attention geometry, preserving the parent block sizes."""
        eff_page_size = cfg.page_size if cfg.page_enabled else 1
        eff_chunk_size = cfg.chunk_size if cfg.chunk_enabled else eff_page_size
        eff_update_tokens = cfg.centroid_update_tokens
        return cls(
            allocation_block_size=allocation_block_size,
            kernel_block_size=kernel_block_size,
            page_enabled=cfg.page_enabled,
            page_size=eff_page_size,
            page_cache_policy=cfg.page_cache_policy,
            chunk_enabled=cfg.chunk_enabled,
            chunk_size=eff_chunk_size,
            chunk_cache_policy=cfg.chunk_cache_policy,
            centroid_enabled=cfg.centroid_enabled,
            centroid_cache_policy=cfg.centroid_cache_policy,
            centroid_snapshot_blocks=cfg.centroid_snapshot_blocks,
            centroid_update_tokens=eff_update_tokens,
            route_count=cfg.resolved_route_count(),
            centroid_min_count=cfg.resolved_centroid_min_count(),
            centroid_growth_factor=cfg.resolved_centroid_growth_factor(),
            centroid_max_pages=cfg.centroid_max_pages,
            centroid_assignment_mode=cfg.centroid_assignment_mode,
            routing_population_weight=cfg.routing_population_weight,
            centroid_refinement_cap=cfg.centroid_refinement_cap,
            routing_mode=cfg.routing_mode,
            prefill_routing_mode=cfg.prefill_routing_mode,
            decode_routing_mode=cfg.decode_routing_mode,
            threshold_rule=cfg.threshold_rule,
            region_threshold=cfg.region_threshold,
            prefill_region_threshold=cfg.prefill_region_threshold,
            page_routing_mode=cfg.page_routing_mode,
            page_threshold=cfg.page_threshold,
            prefill_page_threshold=cfg.prefill_page_threshold,
            min_active_tokens=cfg.min_active_tokens,
            adaptive_min_active_tokens=cfg.adaptive_min_active_tokens,
            normalize_routing_query=cfg.normalize_routing_query,
            refinement=cfg.refinement,
            summary_dtype=cfg.summary_dtype,
            key_scaling=cfg.routing_key_scaling,
            rms_scale_max=cfg.rms_scale_max,
            candidate_k=cfg.top_pages,
            chunk_candidate_k=cfg.top_chunks,
            has_values=True,
        )

    @property
    def pages_per_allocation_block(self) -> int:
        return self.allocation_block_size // self.page_size

    @property
    def pages_per_kernel_block(self) -> int:
        return self.kernel_block_size // self.page_size

    @property
    def kernel_blocks_per_allocation_block(self) -> int:
        return self.allocation_block_size // self.kernel_block_size

    @property
    def pages_per_chunk(self) -> int:
        return self.chunk_size // self.page_size

    @property
    def pages_per_centroid_update(self) -> int:
        return self.centroid_update_tokens // self.page_size

    @property
    def chunks_per_kernel_block(self) -> int:
        return max(1, self.kernel_block_size // self.chunk_size)

    @property
    def kernel_blocks_per_chunk(self) -> int:
        return max(1, self.chunk_size // self.kernel_block_size)

    @property
    def centroid_unit_size(self) -> int:
        """Centroids consume chunks, otherwise pages, otherwise raw tokens."""
        if self.chunk_enabled:
            return self.chunk_size
        return self.page_size if self.page_enabled else 1

    @property
    def units_per_centroid_update(self) -> int:
        """Incoming centroid source units (not necessarily Tier 1 pages)."""
        return self.centroid_update_tokens // self.centroid_unit_size

    def target_centroids(self, coverage_tokens: int) -> int:
        """Bound the growth target by complete input units at this coverage."""
        if type(coverage_tokens) is not int or coverage_tokens < 0:
            raise ValueError("LoD centroid coverage must be a nonnegative integer")
        if coverage_tokens == 0:
            return 0
        units = coverage_tokens // self.centroid_unit_size
        desired = max(
            self.centroid_min_count,
            math.ceil(self.centroid_growth_factor * math.sqrt(coverage_tokens)),
        )
        return min(units, desired)
