# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Serializable LoD side-storage budgets, independent of native cache layout."""

from dataclasses import dataclass

# Shared by fast-path allocation and planner accounting; changing the scratch
# arena geometry must never silently desynchronize the reserved byte budget.
FULL_LOD_DECODE_CAPACITY = 256
FULL_LOD_SEGMENTS = 64


@dataclass(frozen=True)
class FullAttLoDReservation:
    """Exact persistent page-summary bytes, excluding query output workspaces.

    Kept with CPU-only budgeting metadata so configuration tools do not need
    to import attention kernels. The original full_attn import remains valid.
    """

    block_size: int
    page_size: int
    kv_heads: int
    key_dim: int
    value_dim: int
    summary_element_bytes: int = 2

    def __post_init__(self):
        if (
            any(
                type(x) is not int or x <= 0
                for x in (
                    self.block_size,
                    self.page_size,
                    self.kv_heads,
                    self.key_dim,
                    self.value_dim,
                    self.summary_element_bytes,
                )
            )
            or self.block_size % self.page_size
        ):
            raise ValueError("LoD reservation requires positive aligned dimensions")

    @property
    def bytes_per_block(self) -> int:
        """K/V means, FP32 mean-token RMS and int32 count per page/head."""
        return (
            (self.block_size // self.page_size)
            * self.kv_heads
            * ((self.key_dim + self.value_dim) * self.summary_element_bytes + 8)
        )


@dataclass(frozen=True)
class LoDReservation:
    """Unprofiled storage owned by one layer, in logical tensor bytes.

    Fixed workspace bytes are charged once. Per-block bytes scale with native
    allocation blocks, including the pool's null block. Already-profiled buffers
    must not be included. This metadata never changes native strides, cache
    grouping or prefix identity; the planner removes it before grouping specs.
    Like the native KV budget, this does not predict allocator fragmentation.
    """

    fixed_bytes: int = 0
    bytes_per_block: int = 0
    # Preserve the basis through dataclasses.replace/block-size unification.
    # None means the original input spec's block size (or a pre-summed budget).
    allocation_block_size: int | None = None

    def __post_init__(self):
        if any(
            type(x) is not int or x < 0
            for x in (self.fixed_bytes, self.bytes_per_block)
        ):
            raise ValueError("LoD reservation bytes must be nonnegative integers")
        if self.allocation_block_size is not None and (
            type(self.allocation_block_size) is not int
            or self.allocation_block_size <= 0
        ):
            raise ValueError("LoD reservation block basis must be a positive integer")

    def native_budget(
        self, available: int, native_bytes_per_block: int, override: int | None = None
    ) -> int:
        """Solve fixed + blocks * (native + side) <= available.

        Return only the native pool's budget. Side arrays are allocated by the
        layer, not the pool. Explicit overrides cannot overrun a LoD reservation.
        """
        if type(native_bytes_per_block) is not int or native_bytes_per_block <= 0:
            raise ValueError("LoD reservation requires positive native block bytes")
        if type(available) is not int:
            raise ValueError("LoD available memory must be integer bytes")
        if available < self.fixed_bytes:
            raise ValueError("Available KV memory cannot cover fixed LoD workspaces")
        blocks = max(
            0,
            (available - self.fixed_bytes)
            // (native_bytes_per_block + self.bytes_per_block),
        )
        if override is not None:
            if type(override) is not int or override < 0 or override > blocks:
                raise ValueError(
                    "KV block override exceeds memory after LoD reservation"
                )
            blocks = override
        return blocks * native_bytes_per_block

    @classmethod
    def sparse_centroids(
        cls,
        *,
        request_capacity: int,
        admission_units: int,
        centroid_capacity: int,
        head_dim: int,
        summary_bytes: int,
        unit_tokens: int,
        max_tokens: int,
        max_posts: int,
        query_tile: int,
        heads: int,
        sparse_block_size: int,
        route_count: int,
        weighted_heads: bool = False,
        coherence: bool = False,
        threshold: bool = False,
    ) -> "LoDReservation":
        """Exact additional fixed bytes for the current centroid routing chain.

        Includes hierarchy statistics and assignment scratch, transaction state,
        postings/inverse index, admission staging and query routing workspaces.
        Source page/chunk statistics and the base sparse selector/prefill buffers
        are excluded: they have their own budgets or model-profile accounting.
        Do not charge this reservation again if the chain was already profiled.
        Exactness assumes progress and router use this same reserved max_tokens.
        A smaller runtime router is conservatively covered by this budget.
        No snapshot storage or allocator fragmentation is included.
        """
        dimensions = (
            request_capacity,
            admission_units,
            centroid_capacity,
            head_dim,
            unit_tokens,
            max_tokens,
            max_posts,
            query_tile,
            heads,
            sparse_block_size,
            route_count,
        )
        if any(type(x) is not int or x <= 0 for x in dimensions):
            raise ValueError(
                "LoD centroid reservation dimensions must be positive integers"
            )
        if (
            type(summary_bytes) is not int
            or summary_bytes not in (2, 4)
            or type(weighted_heads) is not bool
        ):
            raise ValueError("LoD centroid reservation dtype/head mode mismatch")
        r, n, c, d = request_capacity, admission_units, centroid_capacity, head_dim

        def power(x: int) -> int:
            return 1 << (x - 1).bit_length()

        if (
            n & (n - 1)
            or n + c > 65535
            or n * max(power(c), n, power(d)) > 65536
            or max_tokens > 2147483647
            or max_tokens % unit_tokens
            or n * unit_tokens > max_tokens
            or route_count > c
        ):
            raise ValueError("LoD centroid reservation exceeds aligned kernel capacity")
        query_rows = query_tile * (1 if weighted_heads else heads)
        unit_tile = power((sparse_block_size + unit_tokens - 1) // unit_tokens + 1)
        if query_rows > 65535 or unit_tile * power(route_count) > 65536:
            raise ValueError("LoD centroid reservation exceeds routing kernel capacity")
        # FP32 sums, RMS, int32 counts and stored representatives; length pair,
        # assignments, frozen existing scores, and incoming pairwise scores.
        hierarchy = r * (
            c * (d * (4 + summary_bytes) + 8) + 8 + 4 * n + 4 * n * c + 4 * n * n
        )
        if coherence:
            hierarchy += r * c * 4
        # Two int64 generations, eight int32 transaction flags/cursors,
        # posting lists/counts and the inverse logical-unit index.
        progress = r * (48 + 4 * c * (max_posts + 1) + 4 * (max_tokens // unit_tokens))
        admission = r * (n * (4 * d + 8) + 4)
        sparse_capacity = (max_tokens + sparse_block_size - 1) // sparse_block_size
        routing = query_rows * (4 * c + 8 * route_count + sparse_capacity)
        if threshold:
            routing += query_rows * ((c + 31) // 32) * 4
        return cls(fixed_bytes=hierarchy + progress + admission + routing)

    @classmethod
    def sparse_cached_chunks(
        cls,
        *,
        allocation_block_size: int,
        kernel_block_size: int,
        chunk_size: int,
        head_dim: int,
        summary_bytes: int,
    ) -> "LoDReservation":
        """Reserve physical chunks alone when request-local buffers are profiled."""
        if any(
            type(x) is not int or x <= 0
            for x in (
                allocation_block_size,
                kernel_block_size,
                chunk_size,
                head_dim,
                summary_bytes,
            )
        ):
            raise ValueError(
                "LoD chunk reservation dimensions must be positive integers"
            )
        if (
            allocation_block_size % kernel_block_size
            or chunk_size & (chunk_size - 1)
            or any(
                chunk_size % block and block % chunk_size
                for block in (allocation_block_size, kernel_block_size)
            )
        ):
            raise ValueError("LoD cached chunks must align with parent/kernel blocks")
        slots = (
            allocation_block_size
            // kernel_block_size
            * max(1, kernel_block_size // chunk_size)
        )
        # Each slot owns a key representative and FP32/int32 RMS/count/owner.
        return cls(0, slots * (head_dim * summary_bytes + 12), allocation_block_size)

    @classmethod
    def sparse_cached_pages(
        cls,
        *,
        query_tile: int,
        heads: int,
        head_dim: int,
        max_tokens: int,
        sparse_block_size: int,
        candidate_k: int,
        top_k: int,
        max_query_tokens: int,
        allocation_block_size: int,
        kernel_block_size: int,
        page_size: int,
        summary_bytes: int,
        query_bytes: int,
        chunk_size: int | None = None,
        chunk_candidate_k: int = 64,
        chunk_cache_policy: str = "rebuild",
    ) -> "LoDReservation":
        """Account for the current unweighted cached sparse session/adapter.

        Includes selector/refiner buffers, packed query/output workspaces,
        physical mean/RMS/count summaries and physical validity metadata. No
        packed decoder is included: this factory is for native floating/FP8 keys.
        Chunk routing adds query-local score/ID and top-k arrays. Cached chunks
        additionally own physical key/RMS/count storage and owner-election slots.
        """
        dimensions = (
            query_tile,
            heads,
            head_dim,
            max_tokens,
            sparse_block_size,
            candidate_k,
            top_k,
            max_query_tokens,
            allocation_block_size,
            kernel_block_size,
            page_size,
            summary_bytes,
            query_bytes,
        )
        if any(type(x) is not int or x <= 0 for x in dimensions):
            raise ValueError("LoD reservation dimensions must be positive integers")
        if allocation_block_size % kernel_block_size or kernel_block_size % page_size:
            raise ValueError("LoD reservation requires aligned parent/kernel/pages")
        if chunk_cache_policy not in ("cache", "rebuild"):
            raise ValueError("LoD chunk reservation requires cache or rebuild policy")
        capacity = (max_tokens + sparse_block_size - 1) // sparse_block_size
        # Refiner scores/IDs/values plus coarse IDs/scores and candidate IDs/scores.
        fixed = query_tile * heads * (12 * candidate_k + 8 * top_k + 8 * capacity)
        fixed += query_tile * heads * head_dim * query_bytes + query_tile * 8
        fixed += max_query_tokens * heads * top_k * 4
        if chunk_size is not None:
            if (
                type(chunk_size) is not int
                or chunk_size <= 0
                or chunk_size & (chunk_size - 1)
                or chunk_size % page_size
                or type(chunk_candidate_k) is not int
                or chunk_candidate_k <= 0
            ):
                raise ValueError(
                    "LoD chunk reservation requires aligned size and positive top-k"
                )
            chunks = (max_tokens + chunk_size - 1) // chunk_size
            fixed += query_tile * heads * 8 * (chunks + min(chunks, chunk_candidate_k))
        per_block = allocation_block_size // page_size * (head_dim * summary_bytes + 8)
        per_block += allocation_block_size // kernel_block_size * 4
        if chunk_size is not None and chunk_cache_policy == "cache":
            per_block += cls.sparse_cached_chunks(
                allocation_block_size=allocation_block_size,
                kernel_block_size=kernel_block_size,
                chunk_size=chunk_size,
                head_dim=head_dim,
                summary_bytes=summary_bytes,
            ).bytes_per_block
        return cls(fixed, per_block, allocation_block_size)

    @classmethod
    def sparse_fast(
        cls,
        *,
        heads: int,
        head_dim: int,
        max_tokens: int,
        max_decode_seqs: int,
        sparse_block_size: int,
        top_k: int,
        allocation_block_size: int,
        page_size: int,
        summary_bytes: int,
        refinement: str = "none",
        candidate_k: int = 32,
        max_prefill_tokens: int = 16384,
        include_shared_scratch: bool = True,
        decode_use_threshold: bool = False,
        region_blocks: int = 8,
        num_splits: int = 16,
    ) -> "LoDReservation":
        """Exact byte reservation for SparseAttLoDFast physical pages and scratch."""
        dimensions = (
            heads,
            head_dim,
            max_tokens,
            max_decode_seqs,
            max_prefill_tokens,
            sparse_block_size,
            top_k,
            candidate_k,
            allocation_block_size,
            page_size,
            summary_bytes,
            region_blocks,
            num_splits,
        )
        if any(type(x) is not int or x <= 0 for x in dimensions):
            raise ValueError(
                "LoD sparse_fast reservation dimensions must be positive integers"
            )
        if allocation_block_size % sparse_block_size or sparse_block_size % page_size:
            raise ValueError(
                "LoD sparse_fast reservation requires aligned block/sparse/page sizes"
            )
        seqs = max(1, max_decode_seqs)
        max_rows = seqs * heads
        max_sblocks = (max_tokens + sparse_block_size - 1) // sparse_block_size
        fixed = max_rows * num_splits * top_k * 8 if include_shared_scratch else 0
        use_parallel_mfma = (
            refinement == "token"
            and not decode_use_threshold
            and head_dim >= 16
            and (sparse_block_size & (sparse_block_size - 1)) == 0
            and candidate_k > 32
        )
        if use_parallel_mfma and include_shared_scratch:
            max_dec_cand_k = max(
                64, min(512, 1 << (max(candidate_k, top_k) - 1).bit_length())
            )
            max_pf_cand_k = max(
                64, min(128, 1 << (max(candidate_k, top_k) - 1).bit_length())
            )
            fixed += max_rows * (8 * 64 * 8)
            for ck in {64, 128, 256, max_dec_cand_k}:
                fixed += max_rows * ck * 8
            fixed += max(32, max_prefill_tokens) * heads * max_pf_cand_k * 8
        elif refinement != "none" and not use_parallel_mfma and include_shared_scratch:
            fixed += max_rows * max_sblocks * 8
        if decode_use_threshold:
            region_tokens = region_blocks * sparse_block_size
            max_regions = (max_tokens + region_tokens - 1) // region_tokens
            bit_words = max(1, (max_regions + 31) // 32)
            fixed += seqs * max_regions * head_dim * summary_bytes
            if include_shared_scratch:
                fixed += max_rows * bit_words * 4
        per_block = (allocation_block_size // page_size) * head_dim * summary_bytes
        return cls(fixed, per_block, allocation_block_size)
