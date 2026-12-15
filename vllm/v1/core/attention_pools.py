# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in independent KV cache pools: token granularity is not physical page size.

Each compatible `(manager_config, spec, is_draft)` group owns an independent
`BlockPool` and a disjoint `LBHNC` backing region sized proportionally to its
per-request admission demand. No cross-group physical page padding or
block-size inflation is used.
"""

from collections import defaultdict
from dataclasses import replace

import torch

from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.single_type_kv_cache_manager import (
    DFlashSlidingWindowManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheTensor,
    KVQuantMode,
    MambaSpec,
    MLAAttentionSpec,
    compute_layout_strides,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

_SUPPORTED_SPEC_TYPES = (
    AttentionSpec,
    MLAAttentionSpec,
    MambaSpec,
)

_SUPPORTED_MANAGER_TYPES = (
    FullAttentionManager,
    SlidingWindowManager,
    DFlashSlidingWindowManager,
    MambaManager,
)

_SUPPORTED_ATTENTION_PRECISIONS = {
    (torch.bfloat16, KVQuantMode.NONE),
    (torch.float16, KVQuantMode.NONE),
    (torch.float8_e4m3fn, KVQuantMode.NONE),
    (torch.float8_e4m3fnuz, KVQuantMode.NONE),
    (torch.uint8, KVQuantMode.FP8_PER_TENSOR),
}


def _resolved_layout_name(cache_config) -> str | None:
    if hasattr(cache_config, "get_resolved_kv_cache_layout"):
        return cache_config.get_resolved_kv_cache_layout().name
    return getattr(cache_config, "kv_cache_layout", None)


def validate_config(config, *, profiling: bool = False) -> None:
    """Fail closed before legacy grouping can equalize or pad physical pages."""
    cache, parallel = config.cache_config, config.parallel_config
    if getattr(
        getattr(config, "observability_config", None), "kv_cache_metrics", False
    ):
        raise ValueError(
            "Independent attention pools do not yet support KV residency "
            "metrics with group-local block IDs"
        )
    if getattr(cache, "enable_mamba_shared_prefix_checkpoint", False):
        raise ValueError(
            "Independent attention pools do not support shared-prefix Mamba checkpoints"
        )
    if (
        not cache.user_specified_block_size
        or not cache.block_size
        or cache.block_size <= 0
    ):
        raise ValueError(
            "Independent attention pools require an explicit positive block_size"
        )
    if getattr(cache, "prefix_match_unit", None) not in (None, cache.block_size):
        raise ValueError(
            "Independent attention pools do not support fine-grained "
            "prefix_match_unit != block_size"
        )
    if (
        config.scheduler_config.disable_hybrid_kv_cache_manager
        or _resolved_layout_name(cache) != "LBHNC"
    ):
        raise ValueError(
            "Independent attention pools require the hybrid manager and LBHNC"
        )
    if (
        any(
            getattr(parallel, key, 1) != 1
            for key in (
                "data_parallel_size",
                "pipeline_parallel_size",
                "decode_context_parallel_size",
                "prefill_context_parallel_size",
            )
        )
        or getattr(parallel, "tensor_parallel_size", 1) < 1
    ):
        raise ValueError(
            "Independent attention pools require DP/PP/DCP/PCP=1 and positive TP"
        )
    model = config.model_config
    if model.max_model_len <= 0 or getattr(model, "original_max_model_len", None) == -1:
        raise ValueError(
            "Independent attention pools require fixed max_model_len (not auto -1)"
        )
    if cache.num_gpu_blocks_override is not None and not profiling:
        raise ValueError(
            "Independent attention pools do not support num_gpu_blocks_override"
        )
    if getattr(cache, "kv_offloading_size", None) or getattr(
        config.scheduler_config, "watermark", 0
    ):
        raise ValueError(
            "Independent attention pools do not support offloading or watermark"
        )
    offload = getattr(config, "offload_config", None)
    if getattr(getattr(offload, "uva", None), "cpu_offload_gb", 0) or getattr(
        getattr(offload, "prefetch", None), "offload_group_size", 0
    ):
        raise ValueError("Independent attention pools do not support CPU offload")
    transfer = getattr(config, "kv_transfer_config", None)
    if transfer is not None:
        if transfer.kv_connector != "MooncakeStoreConnector":
            raise ValueError(
                "Independent attention pools only support MooncakeStoreConnector"
            )
        extra = getattr(transfer, "kv_connector_extra_config", {})
        if extra.get("canonical_pp_v1"):
            raise ValueError("Independent attention pools do not support canonical PP")
        if extra.get("store_tp_size") is not None or extra.get("enable_store_tp_lcm"):
            raise ValueError(
                "Independent attention pools do not support Store TP resharding"
            )


def get_groups(
    config,
    layer_configs: dict[str, KVCacheLayerConfig],
    *,
    profiling: bool = False,
) -> list[KVCacheGroup]:
    """Group exact normalized specs, manager policies, and explicit draft ownership.

    Only integer virtual-block splitting is allowed. Padded/storage-overridden
    specs cannot be resized here because doing so would reinterpret their bytes.
    During single-worker profiling before the draft model is attached, only
    target layers may be present; full engine planning requires both target and
    draft groups when speculative decoding is enabled.
    """
    validate_config(config, profiling=profiling)
    buckets: dict[tuple, dict[str, object]] = defaultdict(dict)
    block_size = config.cache_config.block_size
    for name, lc in layer_configs.items():
        if not isinstance(lc, KVCacheLayerConfig):
            raise ValueError(
                "Independent attention pools require KVCacheLayerConfig entries"
            )
        spec = lc.spec
        if (
            type(spec) not in _SUPPORTED_SPEC_TYPES
            or lc.manager_cls not in _SUPPORTED_MANAGER_TYPES
        ):
            raise ValueError(
                "Independent attention pools require Full/MLA/SWA/DFlash/Mamba layers"
            )
        if isinstance(spec, AttentionSpec) and spec.tokens_per_state != 1:
            raise ValueError(
                "Independent attention pools require 1-token attention states"
            )
        if getattr(spec, "storage_block_size", None) is not None:
            raise ValueError(
                "Independent attention pools reject storage_block_size overrides"
            )
        if isinstance(spec, MambaSpec):
            if spec.page_size_padded is not None:
                raise ValueError(
                    "Independent attention pools reject padded Mamba pages"
                )
            if spec.block_size == -1:
                spec = replace(spec, block_size=block_size)
            elif spec.block_size != block_size:
                raise ValueError(
                    "Independent attention pools require Mamba block_size to "
                    "match cache block_size"
                )
        else:
            if spec.block_size <= 0 or block_size % spec.block_size:
                raise ValueError(
                    "Requested token block_size must be a multiple of each "
                    "spec block_size"
                )
            if block_size != spec.block_size:
                if spec.page_size_padded is not None or getattr(
                    spec, "alignment", None
                ):
                    raise ValueError(
                        "Independent attention pools cannot resize padded/aligned pages"
                    )
                spec = replace(spec, block_size=block_size)
        draft = bool(lc.is_draft)
        buckets[lc.manager_config, spec, draft][name] = spec

    groups = [
        KVCacheGroup(
            dict(named_specs),
            manager_config,
            block_size,
            dcp_sharded=_spec.dcp_sharded,
            is_draft=draft,
        )
        for (manager_config, _spec, draft), named_specs in buckets.items()
    ]
    validate_groups(config, groups, profiling=profiling)
    return groups


def validate_groups(
    config,
    groups: list[KVCacheGroup],
    *,
    profiling: bool = False,
) -> None:
    """Protect direct planning/profiling callers from unvalidated groups."""
    block_size = config.cache_config.block_size
    if not groups:
        raise ValueError("Independent attention pools require nonempty groups")
    for g in groups:
        if (
            g.manager_cls not in _SUPPORTED_MANAGER_TYPES
            or g.block_size != block_size
            or g.host_resident
            or not g.kv_cache_specs
            or len(set(g.kv_cache_specs.values())) != 1
        ):
            raise ValueError(
                "Independent attention pools require uniform "
                "Full/MLA/SWA/DFlash/Mamba groups"
            )
        spec = next(iter(g.kv_cache_specs.values()))
        if (
            type(spec) not in _SUPPORTED_SPEC_TYPES
            or spec.block_size != block_size
            or spec.page_size_padded is not None
            or getattr(spec, "storage_block_size", None) is not None
            or (isinstance(spec, AttentionSpec) and spec.tokens_per_state != 1)
        ):
            raise ValueError(
                "Independent attention pools require unpadded normalized specs"
            )

    if getattr(config, "kv_transfer_config", None) is not None and any(
        issubclass(g.manager_cls, MambaManager) for g in groups
    ):
        raise ValueError(
            "Independent attention pools do not support external KV transfer "
            "with Mamba layers"
        )

    speculation = getattr(config, "speculative_config", None)
    draft_flags = {g.is_draft for g in groups}
    if speculation is None:
        if draft_flags != {False}:
            raise ValueError(
                "Independent attention pools reject draft groups without speculation"
            )
    elif not profiling:
        # Draft-free speculative methods (e.g. ngram/medusa/mtp without KV)
        # have no draft KV groups; KV-bearing drafters have both {False, True}.
        has_draft_kv = any(g.is_draft for g in groups)
        if has_draft_kv and draft_flags != {False, True}:
            raise ValueError(
                "Independent attention pools require both target and draft groups"
            )

    # Exact-spec pools own fixed, disjoint regions: recycling never changes a
    # page's precision. Reject arbitrary packed/per-token attention formats.
    attn_specs = [
        next(iter(g.kv_cache_specs.values()))
        for g in groups
        if isinstance(next(iter(g.kv_cache_specs.values())), AttentionSpec)
    ]
    precisions = {(s.dtype, s.kv_quant_mode) for s in attn_specs}
    if len(precisions) > 1 and (
        not precisions.issubset(_SUPPORTED_ATTENTION_PRECISIONS)
        or any(
            s.state_content_bytes is not None
            or s.num_head_slots is not None
            or getattr(s, "cache_dtype_str", None)
            not in (None, "auto", "bfloat16", "float16", "fp8", "fp8_e4m3", "fp8_e5m2")
            for s in attn_specs
        )
    ):
        raise ValueError(
            "Independent attention pools reject unsupported mixed/packed KV formats"
        )


def demands(config, groups: list[KVCacheGroup]) -> list[int]:
    """Per-request admission bounds across Full, MLA, SWA, DFlash, and Mamba groups.

    SWA and DFlash use the same `max_admission_blocks` method as their runtime
    managers. Mamba uses its configured state retention budget. Full attention
    reserves the entire context plus lookahead. An optional SWA floor
    percentage (0-100) scales sliding-window capacity relative to the largest
    demand pool.
    """
    lookahead = getattr(config, "num_lookahead_tokens", 0)
    max_len = config.model_config.max_model_len + lookahead
    in_flight = config.max_in_flight_tokens + lookahead
    raw: list[int] = []
    for g in groups:
        if g.manager_cls is DFlashSlidingWindowManager:
            # DFlashSlidingWindowManager.Params already adds its own lookahead.
            blocks = DFlashSlidingWindowManager.max_admission_blocks(
                g.manager_config,
                g.block_size,
                config.max_in_flight_tokens,
                max_len,
            )
            assert blocks is not None
            raw.append(blocks)
        elif issubclass(g.manager_cls, SlidingWindowManager):
            blocks = g.manager_cls.max_admission_blocks(
                g.manager_config,
                g.block_size,
                in_flight,
                max_len,
            )
            assert blocks is not None
            raw.append(blocks)
        elif issubclass(g.manager_cls, MambaManager):
            raw.append(max(1, g.max_allocated_blocks_per_request(config)))
        else:
            raw.append(cdiv(max_len, g.block_size))

    if not raw:
        return raw
    swa_ratio_pct = int(
        getattr(config.cache_config, "independent_pool_swa_ratio_pct", 0) or 0
    )
    if swa_ratio_pct <= 0:
        return raw
    swa_ratio_pct = max(0, min(100, swa_ratio_pct))
    r_max = max(raw)
    r_floor = (r_max * swa_ratio_pct + 99) // 100
    return [
        max(r, min(r_max, r_floor))
        if issubclass(g.manager_cls, SlidingWindowManager)
        else r
        for g, r in zip(groups, raw)
    ]


def plan_cache(
    config,
    groups: list[KVCacheGroup],
    budget: int,
    reference_slots: int | None = None,
    lod_reservations: dict[str, object] | None = None,
) -> KVCacheConfig:
    """Right-fit demand-proportional capacities using exact integer arithmetic.

    `Rmax`'s pool has `n` usable slots; every other pool gets
    `ceil(n * Rg / Rmax)`. Each pool also physically reserves block zero, even
    though the scheduler shares a null sentinel. Binary search finds the largest
    affordable `n`. All tensor descriptors describe the SAME total backing
    allocation.
    """
    validate_config(config)
    validate_groups(config, groups)
    required = demands(config, groups)
    if not required or min(required) <= 0:
        raise ValueError("Independent attention pools need nonempty positive demands")
    fixed = (
        sum(r.fixed_bytes for r in lod_reservations.values()) if lod_reservations else 0
    )
    budget = budget - fixed

    def _side_block_bytes(g: KVCacheGroup) -> int:
        if not lod_reservations:
            return 0
        total = 0
        for name in g.layer_names:
            if name not in lod_reservations:
                continue
            r = lod_reservations[name]
            basis = r.allocation_block_size or g.block_size
            total += (r.bytes_per_block * g.block_size + basis - 1) // basis
        return total

    costs = [g.page_size_bytes + _side_block_bytes(g) for g in groups]
    maximum = max(required)

    def counts(n: int) -> list[int]:
        return [1 + (n * r + maximum - 1) // maximum for r in required]

    def cost(n: int) -> int:
        return sum(c * size for c, size in zip(counts(n), costs))

    if budget < cost(maximum):
        raise ValueError(
            "Insufficient memory for one max-context request plus pool nulls"
        )
    lo, hi = maximum, budget // min(costs)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if cost(mid) <= budget:
            lo = mid
        else:
            hi = mid - 1
    n = lo if reference_slots is None else reference_slots
    if n < maximum or cost(n) > budget:
        raise ValueError(
            "Independent attention pool reference capacity exceeds rank budget"
        )
    return _layout(config, groups, counts(n), n + 1)


def profiling_cache(
    config,
    groups: list[KVCacheGroup],
    num_blocks: int | None = None,
) -> KVCacheConfig:
    """Materialize minimal disjoint pools for dummy graph capture / profiling.

    Dummy capture is not max-context admission: give each group the same dummy
    block count (`>= 2` so block 1 exists alongside physical null block 0),
    retaining unequal page bytes and disjoint `LBHNC` offsets.
    """
    validate_config(config, profiling=True)
    validate_groups(config, groups, profiling=True)
    count = (
        num_blocks
        if num_blocks is not None
        else config.cache_config.num_gpu_blocks_override
    )
    if count is None or count <= 0:
        raise ValueError("Independent profiling cache requires a positive block count")
    count = max(count, 2)
    return _layout(config, groups, [count] * len(groups), count)


def _layout(
    config,
    groups: list[KVCacheGroup],
    counts: list[int],
    reference_count: int,
) -> KVCacheConfig:
    """Shared physical layout for real capacity planning and dummy capture."""
    costs = [g.page_size_bytes for g in groups]
    size = sum(count * cost for count, cost in zip(counts, costs))
    offset = 0
    tensors, result = [], []
    for group, count, page_cost in zip(groups, counts, costs):
        spec = next(iter(group.kv_cache_specs.values()))
        layer_stride, block_stride, *_ = compute_layout_strides(
            spec,
            count,
            len(group.layer_names),
            KVCacheLayout.LBHNC,
        )
        tensors.append(
            KVCacheTensor(size, group.layer_names, layer_stride, block_stride, offset)
        )
        offset += count * page_cost
        result.append(replace(group, num_blocks=count))
    return KVCacheConfig(
        reference_count,
        tensors,
        result,
        prefix_cache_retention_interval=config.cache_config.prefix_cache_retention_interval,
        kv_cache_layout="LBHNC",
        independent_attention_pools=True,
    )


class AttentionBlockPools:
    """Group-local IDs, object-owner free/touch, and group-qualified hash lookup.

    The sentinel is shared for identity checks; each backing region still has
    its own physical null page. Ambiguous connector eviction IDs invalidate all
    pools conservatively. No unqualified block-index accessor is exposed.
    """

    def __init__(self, config: KVCacheConfig, **kwargs) -> None:
        if kwargs.get("metrics_collector") is not None:
            raise ValueError(
                "Independent attention pools do not support KV residency metrics"
            )
        self.pools = [
            BlockPool(num_gpu_blocks=g.num_blocks, **kwargs)
            for g in config.kv_cache_groups
        ]
        self.group_pools = self.pools
        self.null_block = self.pools[0].null_block
        for pool in self.pools[1:]:
            pool.null_block = self.null_block
            pool.blocks[0] = self.null_block
        self._owners = {
            id(b): i for i, p in enumerate(self.pools) for b in p.blocks[1:]
        }
        self.hash_block_size = self.pools[0].hash_block_size
        self.num_hash_lookahead_tokens = self.pools[0].num_hash_lookahead_tokens
        self.num_gpu_blocks = sum(p.num_gpu_blocks - 1 for p in self.pools) + 1

    def get_cached_block(self, block_hash, group_ids):
        result = []
        for gid in group_ids:
            hit = self.pools[gid].get_cached_block(block_hash, [gid])
            if hit is None:
                return None
            result.extend(hit)
        return result

    def _dispatch(self, method: str, blocks, **kwargs) -> None:
        buckets = [[] for _ in self.pools]
        for block in blocks:
            # Null never joins a free queue. Route it once, retaining the
            # underlying BlockPool's balanced touch/free reference accounting.
            owner = 0 if block is self.null_block else self._owners[id(block)]
            buckets[owner].append(block)
        for pool, bucket in zip(self.pools, buckets):
            if bucket:
                getattr(pool, method)(bucket, **kwargs)

    def free_blocks(self, blocks, **kwargs) -> None:
        self._dispatch("free_blocks", blocks, **kwargs)

    def touch(self, blocks) -> None:
        self._dispatch("touch", blocks)

    def unpin_blocks(self, blocks, **kwargs) -> None:
        self._dispatch("unpin_blocks", blocks, **kwargs)

    def deprioritize_blocks(self, blocks) -> None:
        self._dispatch("deprioritize_blocks", blocks)

    def is_block_writable(self, block) -> bool:
        owner = 0 if block is self.null_block else self._owners[id(block)]
        return self.pools[owner].is_block_writable(block)

    def get_num_free_blocks(self) -> int:
        return sum(p.get_num_free_blocks() for p in self.pools)

    def get_usage(self) -> float:
        # Aggregate free space must never hide exhaustion of a smaller pool.
        return max(p.get_usage() for p in self.pools)

    def evict_blocks(self, ids) -> None:
        ids = set(ids)
        for pool in self.pools:
            pool.evict_blocks({i for i in ids if 0 <= i < pool.num_gpu_blocks})

    def reset_prefix_cache(self) -> bool:
        if any(b.ref_cnt for p in self.pools for b in p.blocks if not b.is_null):
            return False
        return all(p.reset_prefix_cache() for p in self.pools)

    def take_events(self):
        return [event for p in self.pools for event in p.take_events()]

    def emit_cached_block_events(self, *args, **kwargs):
        gid = args[3] if len(args) > 3 else kwargs["kv_cache_group_id"]
        return self.pools[gid].emit_cached_block_events(*args, **kwargs)
