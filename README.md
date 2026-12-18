# Radian

**Radian** is an AMD-specialized LLM inference engine written in **Rust**, **HIP/ROCm**, and **Vulkan Compute (SPIR-V)**.

It combines **`llama.cpp`**'s native GGUF usability with **Strata**'s hierarchical Mixture-of-Experts (MoE) memory tiering, while making **Hybrid Linear-Attention + Sparse MoE** architectures (Gated DeltaNet + periodic Full/Sparse Attention + fine-grained MoE + MTP) first-class citizens across modern and legacy AMD GPUs.

## Key Design Pillars

- **Dual-Backend AMD Compute HAL:**
  - **Tier 1 (RDNA 2 / RDNA 3 / RDNA 4):** Native **HIP/ROCm** fast path (`Wave32`, SGPR block-scale loads, Infinity Cache–aware tiling, `dot4`, FP16/BF16/INT8/INT4/FP8 WMMA, async SDMA DMA overlap, HIP Graph decode capture). Dynamically loads `libamdhip64.so` at runtime so ROCm is never a hard startup dependency.
  - **Tier 2 (RDNA 1 / Vega / GCN 5):** **Vulkan Compute (RADV)** SPIR-V backend (`Wave32`/`Wave64`, FP16/int8/dot4 subgroup kernels, command-buffer capture).
  - **Tier 3 (Polaris / GCN 4 `gfx803`):** Strict **FP32-accumulate** Vulkan SPIR-V fallback shaders requiring zero optional FP16 arithmetic extensions.
  - **CPU Hybrid Backend:** Reference FP32 + multi-threaded quantized compute for cold RAM-resident MoE experts and golden numerical parity testing.
- **First-Class Hybrid Linear-Attention MoE:**
  - Dedicated fused single-step **Gated DeltaNet** decode kernels (LDS-cached `q`/`k` & per-head state) and chunkwise WY-representation prefill (`C = 64`).
  - **Unified Hybrid State Manager (`radian-state`):** Combines PagedAttention CoW KV blocks with checkpointed recurrent DeltaNet/`conv1d` state slabs so **Prefix Caching** and **MTP Speculative Decoding rollback** are bit-exact on recurrent layers.
  - Targets **Qwen3-Next / Qwen4-35B-A3B / Qwen3.8-Flash-Next / Inkling 2 Mini**, **DeepSeek (MLA + MTP)**, **Standard MoE** (Qwen3-MoE, Mixtral), and **Dense Transformers** (Llama 3, Qwen 2.5/3, Mistral).
- **Strata-Inspired 3-Tier MoE Engine:**
  - **Resident Spine** (embeddings, norms, DeltaNet/attention, routers, shared experts) permanently pinned in VRAM.
  - **Tier 0 VRAM Expert Cache:** Fixed-slot zero-fragmentation slab cache with W-TinyLFU eviction.
  - **Tier 1 Pinned Host RAM:** ReBAR / async SDMA copy-stream prefetching + cost-model cold CPU expert dispatch.
  - **Tier 2 NVMe `.strx` Packs:** Optional 4KB-aligned contiguous per-expert format streamed via Linux `io_uring` + `O_DIRECT`, with co-activation prefetching and **expert-centric prefill**.

## AMD Hardware Tier Matrix

| Tier | Architectures (`gfx` Targets) | Primary Backend | Wavefront | Key Hardware Features |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1A** | **RDNA 4** (`gfx1200`, `gfx1201`) | HIP (Vulkan opt-in) | Wave32 | FP8 / BF16 / FP16 / INT8 / INT4 WMMA, `sudot4`, dynamic scheduling |
| **Tier 1B** | **RDNA 3** (`gfx1100`–`gfx1103`) | HIP (Vulkan opt-in) | Wave32 | FP16 / BF16 / INT8 / INT4 WMMA, `sudot4`, dual-issue VALU |
| **Tier 1C** | **RDNA 2** (`gfx1030`–`gfx1035`) | HIP (Vulkan opt-in) | Wave32 | `v_dot4_i32_i8` (`sdot4`), packed FP16x2, large Infinity Cache |
| **Tier 2A** | **RDNA 1** (`gfx1010`, `gfx1012`) | Vulkan (RADV) | Wave32 | `dot4`, FP16 subgroup shaders |
| **Tier 2B** | **Vega / GCN 5** (`gfx900`, `gfx906`, `gfx90c`) | Vulkan (RADV) | Wave64 | HBM2 bandwidth, packed FP16, `dot4` (`gfx906`) |
| **Tier 3** | **Polaris / GCN 4** (`gfx803`) | Vulkan (RADV) | Wave64 | Strict FP32-accumulate SPIR-V fallback |

## Quick Start

Requires Rust `1.78+` (plus ROCm `hipcc` / `libamdhip64.so` for Tier 1 HIP execution, `libvulkan.so.1` for Vulkan compute execution, and `glslc` / `spirv-val` for Vulkan shader compilation/verification):

```bash
# Build & run unit tests (works on any CPU-only or GPU host)
cargo test --workspace

# Probe AMD GPUs, ReBAR/SAM, Infinity Cache, and toolchains
cargo run --release -p radian-cli -- probe
cargo run --release -p radian-cli -- probe --json

# Inspect a GGUF model's architecture (incl. MLA), Spine vs. Routed Expert footprint, and tokenizer
cargo run --release -p radian-cli -- inspect model.gguf --tokenize "Hello, Radian!"

# Run inference (Dense, Standard MoE, Hybrid DeltaNet-MoE, or DeepSeek MLA; auto-selects HIP, Vulkan on AMD GPUs, or CPU)
cargo run --release -p radian-cli -- run model.gguf --prompt "Explain RDNA Infinity Cache:" --backend auto --device 0

# Benchmark prefill/decode (with HIP/Vulkan graph capture and RDNA dot4 GEMV toggles)
cargo run --release -p radian-cli -- bench model.gguf --backend hip --device 0 --pp 64 --tg 64
cargo run --release -p radian-cli -- bench model.gguf --backend hip --device 0 --no-graph --no-dot4
cargo run --release -p radian-cli -- bench dense.gguf --backend vulkan --device 0 --pp 32 --tg 32

# Verify HIP kernels (incl. dot4, GEMM, WY DeltaNet, MLA, HIP Graph replay) or Vulkan shaders vs CPU oracle
cargo run --release -p radian-cli -- parity --backend hip --device 0
cargo run --release -p radian-cli -- parity --backend vulkan --device 0

# Compile & validate Vulkan Tier 1-3 GLSL compute shaders via glslc + spirv-val
cargo run --release -p radian-cli -- verify-shaders
```

## Documentation

- [docs/handoff.md](docs/handoff.md) — Current Phase 2B → Phase 3 handoff brief, open Draft PR #1/#2 status, verification matrix, and `llmserver` bring-up commands.
- [docs/architecture.md](docs/architecture.md) — Full system architecture, kernel specialization details, and phased implementation roadmap.
- [agent.md](agent.md) — Engineering conventions, locked-in invariants, current inventory, and next-stage handoff guide.
- [kernels/hip/README.md](kernels/hip/README.md) — Tier 1 Wave32 HIP kernel suite and ISA compilation details.
- [kernels/vulkan/README.md](kernels/vulkan/README.md) — Tier 1–3 Vulkan GLSL compute shaders, dynamic `libvulkan.so.1` runtime, and Polaris `gfx803` guarantees.

## Current Status

- [x] **Phase 0:** Cargo workspace scaffold, `radian-core` (types, quants, AMD ISA tier matrix, hybrid model configs), `radian-hal` (HAL traits + Linux DRM/KFD sysfs hardware prober with ReBAR detection), `radian-cli probe`, CI workflow.
- [x] **Phase 1 (Slices 1A–1C):** Zero-copy GGUF v2/v3 reader + BPE tokenizer + Wave32 repacker (`radian-formats`), CPU FP32/quantized golden oracle (`radian-backend-cpu`), dynamic `libamdhip64.so` + per-`gfx` `.hsaco` compiler/cache + Wave32 HIP kernels (`radian-backend-hip`), Vulkan Tier 1–3 shader compiler/validator (`radian-backend-vulkan`), Dense Transformer CPU & HIP runners (`radian-models`), and CLI `inspect`/`run`/`bench`/`parity`/`verify-shaders`.
- [x] **Phase 2A (Hybrid State, DeltaNet/MoE Core, `dot4` GEMV & HIP Graphs):** `radian-state` (PagedAttention CoW KV blocks + DeltaNet/Conv1D slabs + bit-exact checkpoint/rollback ring), CPU chunkwise WY DeltaNet prefill & MoE oracle ops, RDNA 2/3/4 `dot4` `Q8_1` GEMV, multi-head DeltaNet/conv1d/gated-RMSNorm/MoE HIP kernels, HIP Graph capture/replay, Vulkan DeltaNet/MoE shaders, and `HybridModel`/`HipHybridModel` runners wired into CLI + parity suite.
- [ ] **Phase 2B (Zero-Sync DeltaNet, WY Prefill GEMM, MLA & Vulkan Runtime — implemented on `phase-2b` / Draft PR #2, pending `llmserver` sign-off):** Zero-sync GPU DeltaNet gate prep & split, GPU shared-expert sigmoid gate, full/segmented hybrid HIP Graphs, GPU chunkwise WY prefill (`C <= 64`) + tiled/weight-reuse prefill GEMM (`F32`/`F16`/`Q4_0`/`Q8_0`/`Q4_K`; RDNA 3/4 WMMA deferred to a `gfx11`/`gfx12`-verified follow-up), DeepSeek MLA compressed latent KV runner (CPU + HIP), and dynamic `libvulkan.so.1` (`dlopen`, zero crates.io dependencies) Vulkan compute execution runtime with 12 strict-FP32 Tier 1–3 shaders, `VulkanCommandGraph` replay, and `VulkanDenseModel`. Verified on CPU + Mesa Lavapipe (software Vulkan); awaiting physical `gfx1030`/`gfx1031` HIP/RADV parity & benchmarks on `llmserver`.
- [ ] **Phase 3:** `.strx` 4KB-aligned packer (`radian pack`), `radian-io` (`io_uring` + `O_DIRECT`), `radian-cache` (W-TinyLFU VRAM expert cache, dual-stream SDMA prefetch, expert-centric prefill, cold CPU dispatch), MTP speculative decoding, multi-GPU `DeviceGroup`.
- [ ] **Phase 4:** Continuous batching + radix prefix caching, RDNA 4 FP8/MXFP4 kernels, OpenAI-compatible HTTP server (`/v1/chat/completions`, `/health`, `/slots`), C-ABI library.
