<!-- markdownlint-disable MD001 MD041 -->
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/vllm-project/vllm/main/docs/assets/logos/vllm-logo-text-dark.png">
    <img alt="vLLM" src="https://raw.githubusercontent.com/vllm-project/vllm/main/docs/assets/logos/vllm-logo-text-light.png" width=55%>
  </picture>
</p>

<h3 align="center">
Reference Implementation: Level-of-Detail (LoD) Attention &amp; Independent Attention Pools (IAP) for vLLM
</h3>

---

## Overview

This repository provides the reference implementation of **Level-of-Detail (LoD) Attention** (`FullAttLoD` and `SparseAttLoD`) and **Independent Attention Pools (IAP)** built on upstream **vLLM** (`899943466f2da961fc8b31da38a951547966b749`, `#71390`).

The **`featherless-LoD`** branch (default branch) is the **fully merged reference branch** containing the complete stack:
- **Independent Attention Pools (`IAP`)**: Disjoint physical `LBHNC` KV regions and independent `BlockPool`s per heterogeneous attention group (`Full`, `MLA`/Indexer, `SlidingWindow`, `DFlash`/`DSpark` speculative draft, and `Mamba`), eliminating cross-group page padding and coupled eviction.
- **Level-of-Detail (`LoD`) Attention**: Multi-tier hierarchical KV compression and sub-linear routing (Tier-0 exact sink/local/selected tokens, Tier-1 page summaries, Tier-2 chunk summaries, and dynamic centroids) with fused Triton/MFMA kernels for both dense/GQA (`FullAttLoD`) and sparse indexer (`SparseAttLoD`) attention.
- **Model Integrations**: Out-of-the-box support from `featherless-LoD` for both **`google/gemma-4-31B-it`** (Full-Attention LoD + IAP) and **`MiniMaxAI/MiniMax-M3.1-Flash`** (Sparse LoD + IAP).

---

## Branch & Stacked PR Structure

Each architectural layer is preserved as a clean branch rooted at `featherless_ai/base` (`899943466f2da961fc8b31da38a951547966b749`) so individual components can be inspected or reviewed via stacked Pull Requests, while `main` tracks upstream `vllm`:

| Branch | Base Branch | Contents |
|---|---|---|
| `main` | *(upstream `vllm-project/vllm:main`)* | Tracks upstream `vllm` `main` |
| `featherless_ai/base` | *(upstream `899943466f`, `#71390`)* | Unmodified upstream vLLM baseline |
| `featherless_ai/independent-attention-pools` | `featherless_ai/base` | Model-agnostic Independent Attention Pools (IAP) core |
| `featherless_ai/IAP-gemma4` | `featherless_ai/independent-attention-pools` | Gemma 4 + DSpark/MTP IAP support |
| `featherless_ai/IAP-minimax31-flash` | `featherless_ai/independent-attention-pools` | MiniMax-M3.1 Flash + DSpark IAP support |
| `featherless_ai/lod-attention` | `featherless_ai/independent-attention-pools` | Core Level-of-Detail (`FullAttLoD` + `SparseAttLoD`) framework & Triton kernels |
| `featherless_ai/LOD-gemma4` | `featherless_ai/lod-attention` | Gemma 4 on top of LoD Attention + IAP |
| `featherless_ai/LOD-minimax31-flash` | `featherless_ai/lod-attention` | MiniMax-M3.1 Flash Sparse LoD + IAP |
| **`featherless-LoD`** *(default)* | `LOD-minimax31-flash` + `LOD-gemma4` | **Fully merged reference LoD + IAP stack + documentation** |

---

## Installation & Build (`featherless-LoD`)

All changes between `featherless_ai/base` (`899943466f2da961fc8b31da38a951547966b749`) and `featherless-LoD` are **100% pure Python and Triton kernels** (zero C++/CUDA/HIP source modifications). You can overlay `vllm/` onto the matching prebuilt upstream container/wheel in seconds or build from source.

### Option 1: NVIDIA CUDA (Pinned Prebuilt Wheel / Container + Pure-Python Overlay)

Using a Python 3.12 virtualenv with upstream's precompiled wheel for `899943466f2da961fc8b31da38a951547966b749` (or inside `docker.io/vllm/vllm-openai:nightly-899943466f2da961fc8b31da38a951547966b749` with `--entrypoint bash`):

```bash
git clone -b featherless-LoD https://github.com/featherless-ai/LoD-vllm-reference.git
cd LoD-vllm-reference

uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install vllm --extra-index-url https://wheels.vllm.ai/899943466f2da961fc8b31da38a951547966b749

# Overlay pure-Python LoD + IAP modules into site-packages/vllm while keeping prebuilt CUDA extensions:
python3 - <<'PY'
import importlib.metadata, pathlib, shutil

dst_vllm = pathlib.Path(importlib.metadata.distribution("vllm").locate_file("vllm")).resolve()
src_vllm = pathlib.Path("vllm").resolve()
assert dst_vllm.is_dir() and dst_vllm != src_vllm, f"Unexpected target: {dst_vllm}"

for py in list(dst_vllm.rglob("*.py")):
    rel = py.relative_to(dst_vllm)
    if py.name != "_version.py" and rel.parts[0] != "third_party":
        py.unlink()

for src in sorted(src_vllm.rglob("*.py")):
    rel = src.relative_to(src_vllm)
    dst = dst_vllm / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)

print(f"Installed LoD reference Python overlay into {dst_vllm}")
PY
```

### Option 2: AMD ROCm (Pinned Official Container + Pure-Python Overlay)

```bash
git clone -b featherless-LoD https://github.com/featherless-ai/LoD-vllm-reference.git

docker run -it --rm \
  --entrypoint bash \
  --device=/dev/kfd --device=/dev/dri --group-add video \
  --ipc=host --shm-size=64g \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -v "$PWD/LoD-vllm-reference:/opt/LoD-vllm-reference:ro" \
  docker.io/vllm/vllm-openai-rocm:nightly-899943466f2da961fc8b31da38a951547966b749@sha256:ae33d5e7466ab2ca373570f3b81bf6555272dddf74b650e965611e435ea897a3
```

Inside the container, apply the pure-Python overlay onto the container's installed `vllm` package:

```bash
/usr/bin/python3 - <<'PY'
import importlib.metadata, pathlib, shutil

dst_vllm = pathlib.Path(importlib.metadata.distribution("vllm").locate_file("vllm")).resolve()
src_vllm = pathlib.Path("/opt/LoD-vllm-reference/vllm").resolve()
assert dst_vllm.is_dir() and dst_vllm != src_vllm, f"Unexpected target: {dst_vllm}"

for py in list(dst_vllm.rglob("*.py")):
    rel = py.relative_to(dst_vllm)
    if py.name != "_version.py" and rel.parts[0] != "third_party":
        py.unlink()

for src in sorted(src_vllm.rglob("*.py")):
    rel = src.relative_to(src_vllm)
    dst = dst_vllm / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)

print(f"Installed LoD reference Python overlay into {dst_vllm}")
PY
```

### Option 3: Editable Build from Source (or Precompiled Base Wheel)

```bash
# Editable install reusing upstream precompiled C++/CUDA extensions from base commit 899943466f:
VLLM_USE_PRECOMPILED=1 \
VLLM_PRECOMPILED_WHEEL_COMMIT=899943466f2da961fc8b31da38a951547966b749 \
uv pip install --editable .

# Or full C++/CUDA/HIP build from source:
uv pip install --editable .
```

---

## Running Gemma 4 (`google/gemma-4-31B-it`) with Full-Attention LoD + IAP

Gemma 4 interleaves Sliding Window Attention (`head_dim=256`, `sliding_window=1024`) with 10 repeating Full-Attention layers (`layers 5, 11, 17, 23, 29, 35, 41, 47, 53, 59`, `head_dim=512`). Enabling both `--enable-independent-attention-pools` and `--attention-config.full_attn_lod.enabled true` places SWA and Full layers in disjoint `LBHNC` pools without page padding and runs hierarchical LoD on all 10 Full-Attention layers.

### Optional: Preparing a 1M-Context Checkpoint View (`> 262,144` Tokens)

If serving up to `1,048,576` tokens (`TP=4`, or `TP=1` on 256 GB HBM GPUs), create a lightweight symlinked directory with `max_position_embeddings = 1048576` so `Gemma4RotaryEmbedding` precomputes the full 1M RoPE table:

```bash
python3 - <<'PY'
import json, pathlib
from huggingface_hub import snapshot_download

src = pathlib.Path(snapshot_download("google/gemma-4-31B-it"))
dst = pathlib.Path("/tmp/gemma-4-31B-it-1m")
dst.mkdir(parents=True, exist_ok=True)

for item in sorted(src.iterdir()):
    target = dst / item.name
    if target.exists() or target.is_symlink():
        target.unlink()
    if item.name == "config.json":
        cfg = json.loads(item.read_text(encoding="utf-8"))
        cfg["max_position_embeddings"] = 1048576
        if isinstance(cfg.get("text_config"), dict):
            cfg["text_config"]["max_position_embeddings"] = 1048576
        target.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    else:
        target.symlink_to(item)

print(f"Prepared 1M-context checkpoint view at {dst}")
PY
```

*(For `<= 262,144` context, pass `google/gemma-4-31B-it` directly instead of `/tmp/gemma-4-31B-it-1m`.)*

### Launch on NVIDIA CUDA GPUs

- Single 96 GB GPU (`TP=1`): use `--tensor-parallel-size 1 --max-model-len 262144` (add `--dtype bfloat16 --quantization fp8` on SM90/SM100 GPUs for dynamic FP8 Tensor Core weights and larger KV capacity).
- 4x 96 GB GPUs (`TP=4`): use `--tensor-parallel-size 4 --max-model-len 1048576` with `/tmp/gemma-4-31B-it-1m`.

```bash
CUDA_VISIBLE_DEVICES="0,1,2,3" \
VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
VLLM_KV_CACHE_LAYOUT=LBHNC \
python3 -m vllm.entrypoints.cli.main serve /tmp/gemma-4-31B-it-1m \
  --served-model-name google/gemma-4-31B-it \
  --tensor-parallel-size 4 \
  --language-model-only \
  --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.9 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 16384 \
  --max-num-seqs 96 \
  --no-async-scheduling \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser gemma4 \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --trust-remote-code \
  --host 0.0.0.0 \
  --port 8000 \
  --block-size 16 \
  --enable-independent-attention-pools \
  --attention-config.backend TRITON_ATTN \
  --attention-config.full_attn_lod.enabled true \
  --attention-config.full_attn_lod.routing_mode topk \
  --attention-config.full_attn_lod.prefill_routing_mode threshold \
  --attention-config.full_attn_lod.decode_routing_mode topk \
  --attention-config.full_attn_lod.threshold_rule region \
  --attention-config.full_attn_lod.region_threshold 16.0 \
  --attention-config.full_attn_lod.top_chunks 4 \
  --attention-config.full_attn_lod.top_pages 2 \
  --attention-config.full_attn_lod.window_chunks 16 \
  --attention-config.full_attn_lod.sink_tokens 256 \
  --attention-config.full_attn_lod.local_tokens 1024 \
  --attention-config.full_attn_lod.summary_dtype bf16
```

### Launch on AMD ROCm GPUs (e.g. Instinct MI300X / MI325X)

Set `--tensor-parallel-size 1` (`HIP_VISIBLE_DEVICES="0"`) or `--tensor-parallel-size 4` (`HIP_VISIBLE_DEVICES="0,1,2,3"`):

```bash
HIP_VISIBLE_DEVICES="0,1,2,3" \
VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
VLLM_KV_CACHE_LAYOUT=LBHNC \
VLLM_ROCM_USE_AITER=1 \
VLLM_ROCM_USE_AITER_MHA=0 \
VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=NONE \
/usr/bin/python3 -m vllm.entrypoints.cli.main serve /tmp/gemma-4-31B-it-1m \
  --served-model-name google/gemma-4-31B-it \
  --tensor-parallel-size 4 \
  --language-model-only \
  --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.9 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 16384 \
  --max-num-seqs 96 \
  --no-async-scheduling \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser gemma4 \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --trust-remote-code \
  --host 0.0.0.0 \
  --port 8000 \
  --block-size 16 \
  --enable-independent-attention-pools \
  --attention-config.backend TRITON_ATTN \
  --attention-config.full_attn_lod.enabled true \
  --attention-config.full_attn_lod.routing_mode topk \
  --attention-config.full_attn_lod.prefill_routing_mode threshold \
  --attention-config.full_attn_lod.decode_routing_mode topk \
  --attention-config.full_attn_lod.threshold_rule region \
  --attention-config.full_attn_lod.region_threshold 16.0 \
  --attention-config.full_attn_lod.top_chunks 4 \
  --attention-config.full_attn_lod.top_pages 2 \
  --attention-config.full_attn_lod.window_chunks 16 \
  --attention-config.full_attn_lod.sink_tokens 256 \
  --attention-config.full_attn_lod.local_tokens 1024 \
  --attention-config.full_attn_lod.summary_dtype bf16
```

---

## Running MiniMax-M3.1 Flash (`MiniMaxAI/MiniMax-M3.1-Flash`) with Sparse LoD + IAP

`MiniMaxAI/MiniMax-M3.1-Flash` ships natively with `max_position_embeddings = 1048576` (`1M` context) and runs out of the box from `featherless-LoD` with FP8 main KV cache, FP8 Lightning Indexer cache, Independent Attention Pools, and fused `SparseAttLoDFast` (`page_size=64, candidate_k=512, refinement="token"`).

### Launch on AMD ROCm GPUs (`4x MI325X`, `TP=4`)

```bash
VLLM_KV_CACHE_LAYOUT=LBHNC \
/usr/bin/python3 -m vllm.entrypoints.cli.main serve MiniMaxAI/MiniMax-M3.1-Flash \
  --tensor-parallel-size 4 \
  --quantization-config.moe fp8_per_channel \
  --kv-cache-dtype fp8 \
  --block-size 128 \
  --enable-independent-attention-pools \
  --attention-config '{"indexer_kv_dtype":"fp8","sparse_lod":{"enabled":true,"page_size":64,"candidate_k":512,"refinement":"token","page_cache_policy":"cache","key_scaling":"rms"}}' \
  --max-model-len 1048576 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 96 \
  --max-num-batched-tokens 16384 \
  --enable-prefix-caching \
  --port 8000
```

*(On NVIDIA CUDA SM100 GPUs where native MXFP8/NVFP4 MoE kernels are available, omit `--quantization-config.moe fp8_per_channel`.)*

---

## Benchmarking with `vllm bench serve`

Note: `FullAttLoD` activates once sequence length reaches `min_active_tokens` (`4096` by default). Include `--num-warmups 1` (or send one `> 4,096`-token warmup completion after `/health` comes up) so Triton JIT-compiles both 2D prefill and 1D decode LoD kernels before timing:

```bash
vllm bench serve \
  --backend openai \
  --host 127.0.0.1 \
  --port 8000 \
  --endpoint /v1/completions \
  --model google/gemma-4-31B-it \
  --trust-remote-code \
  --dataset-name random \
  --random-input-len 131072 \
  --random-output-len 1000 \
  --num-prompts 16 \
  --max-concurrency 16 \
  --num-warmups 1 \
  --ignore-eos \
  --percentile-metrics ttft,tpot,itl,e2el
```

---

## Key CLI & Configuration Reference

### Independent Attention Pools (`CacheConfig`)
- `--enable-independent-attention-pools`: Partition heterogeneous KV cache groups into disjoint physical `LBHNC` regions and independent `BlockPool`s.
- `--independent-pool-swa-ratio-pct <0..100>`: Minimum Sliding Window pool capacity floor (`0..100%`, default `0`) relative to the largest pool's usable block count.

### Full-Attention LoD (`--attention-config.full_attn_lod.*`)
- `enabled` (`bool`, default `false`): Enable hierarchical LoD on eligible Full/GQA layers (`VLLM_KV_CACHE_LAYOUT=LBHNC`, `backend=TRITON_ATTN`, `--block-size 16`).
- `page_size` / `chunk_size` (`int`, defaults `16` / `64`): Tokens per Tier-1 page and Tier-2 chunk.
- `window_chunks` / `top_chunks` / `top_pages` (`int`, defaults `16` / `4` / `2`): Super-tile routing geometry (`16 * 64 = 1024` tokens per window).
- `prefill_routing_mode` / `decode_routing_mode` (`"topk" | "threshold"`): Independent routing policies for 2D prefill vs 1D decode (e.g. `threshold` prefill with `threshold_rule="region"`, `region_threshold=16.0` + `topk` decode).
- `sink_tokens` / `local_tokens` / `min_active_tokens` (`int`, defaults `256` / `1024` / `4096`): Exact-token attention boundaries.
- `layers` (`list[int] | str | None`): Optional layer-index list or glob/regex filter; `exclude_first_k_layers` / `exclude_last_k_layers` (`int`, default `0`) exempt leading or trailing layers.

### Sparse-Attention LoD (`--attention-config.sparse_lod.*`)
- `enabled` (`bool`, default `false`): Enable hierarchical LoD in the sparse Lightning Indexer.
- `page_size` (`int`, default `64`), `candidate_k` (`int`, default `32`), `refinement` (`"token" | "page" | "none"`), `page_cache_policy` (`"rebuild" | "cache"`), `key_scaling` (`"rms" | "mean"`).

---

## Running Unit & Kernel Tests

```bash
pytest -q \
  --import-mode=importlib \
  tests/v1/core/test_independent_attention_pools.py \
  tests/v1/core/test_iap_gemma4.py \
  tests/v1/core/test_iap_minimax31.py \
  tests/config/test_lod*.py \
  tests/v1/attention/test_lod_*.py
```

---

## Upstream vLLM Links & Citation

Based on [vLLM](https://github.com/vllm-project/vllm) ([Documentation](https://docs.vllm.ai) | [Paper](https://arxiv.org/abs/2309.06180)).

```bibtex
@inproceedings{kwon2023efficient,
  title={Efficient Memory Management for Large Language Model Serving with PagedAttention},
  author={Woosuk Kwon and Zhuohan Li and Siyuan Zhuang and Ying Sheng and Lianmin Zheng and Cody Hao Yu and Joseph E. Gonzalez and Hao Zhang and Ion Stoica},
  booktitle={Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles},
  year={2023}
}
```
