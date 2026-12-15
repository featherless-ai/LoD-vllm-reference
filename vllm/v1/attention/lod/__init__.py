# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Public core LoD configuration, codec and session hooks.

Exports are lazy: CPU configuration/planning users must not import GPU kernels
just to inspect options or budgets. GPU workspaces still require explicit
construction/binding before warmup and capture. Importing this package allocates
no workspaces and does not install any model hooks or external codecs.
"""

from importlib import import_module

_EXPORTS = {
    "LoDConfigBase": "vllm.config.attention",
    "SparseAttLoDConfig": "vllm.config.attention",
    "FullAttLoDConfig": "vllm.config.attention",
    "LoDGeometry": ".config",
    "LoDReservation": ".reservation",
    "LoDKVCodec": ".codecs",
    "LoDKVCodecRegistry": ".codecs",
    "LoDKVDecodeWorkspace": ".decode",
    "LoDPageBuffers": ".pages",
    "LoDChunkBuffers": ".chunks",
    "LoDChunkSource": ".full_chunks",
    "LoDCentroidHierarchy": ".centroids",
    "LoDCentroidProgress": ".progress",
    "LoDCentroidAdmission": ".admission",
    "LoDRoutingWorkspace": ".routing",
    "SparseAttLoDRefiner": ".refine",
    "SparseAttLoDSelector": ".sparse_selector",
    "SparseAttLoDChunkCache": ".sparse_chunks",
    "SparseAttLoDCentroidRouter": ".sparse_centroids",
    "SparseAttLoDSession": ".session",
    "SparseAttLoDPrefill": ".prefill",
    "FullAttLoDReservation": ".reservation",
    "FullAttLoDState": ".full_attn",
    "FullAttLoDChunkCache": ".full_chunks",
    "FullAttLoDSelector": ".selector",
    "FullAttLoDSession": ".session",
    "FullAttLoDPrefill": ".prefill",
    "FullAttLoDBinding": ".binding",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    """Resolve one export on first access, preserving canonical class identity."""
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Expose available hooks to discovery tools without importing their modules."""
    return sorted(set(globals()) | set(__all__))
