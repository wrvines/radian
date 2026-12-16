# Radian

**Radian** is an AMD-specialized LLM inference engine written in **Rust**, **HIP/ROCm**, and **Vulkan Compute (SPIR-V)**.

It combines **`llama.cpp`**'s native GGUF usability with **Strata**'s hierarchical Mixture-of-Experts (MoE) memory tiering, while making **Hybrid Linear-Attention + Sparse MoE** architectures (Gated DeltaNet + periodic Full/Sparse Attention + fine-grained MoE + MTP) first-class citizens across modern and legacy AMD GPUs.

## Key Design Pillars

- **Dual-Backend AMD Compute HAL:**
  - **Tier 1 (RDNA 2 / RDNA 3 / RDNA 4):** Native **HIP/ROCm** fast path (`Wave32`, SGPR block-scale loads, Infinity Cache–aware tiling, `dot4`, FP16/BF16/INT8/INT4/FP8 WMMA, async SDMA DMA overlap, HIP Graph decode capture). Dynamically loads `libamdhip64.so` at runtime so ROCm is never a hard startup dependency.
  - **Tier 2 (RDNA 1 / Vega / GCN 5):** **Vulkan Compute (RADV)** SPIR-V backend (`Wave32`/`Wave64`, FP16/int8/dot4 subgroup kernels, command-buffer capture).
  - **Tier 3 (Polaris / GCN 4 `gfx803`):** Strict **FP32-accumulate** Vulkan SPIR-V fallback shaders requiring zero optional FP16 arithmetic extensions.
  - **CPU Hybrid Backend:** Reference FP32 + AVX2/AVX-512/NEON SIMD compute for cold RAM-resident MoE experts and local testing.
- **First-Class Hybrid Linear-Attention MoE:**
  - Dedicated fused single-step **Gated DeltaNet** decode kernels (LDS-resident per-head state) and chunkwise WY-representation prefill kernels.
  - **Unified Hybrid State Manager:** Combines PagedAttention KV blocks with checkpointed recurrent DeltaNet/`conv1d` state slabs so **Prefix Caching** and **MTP Speculative Decoding rollback** work cleanly on recurrent layers.
  - Supports **Qwen3-Next / Qwen4-35B-A3B / Qwen3.8-Flash-Next / Inkling 2 Mini**, **DeepSeek (MLA + MTP)**, **Standard MoE** (Qwen3-MoE, Mixtral), and **Dense Transformers** (Llama 3, Qwen 2.5/3, Mistral).
- **Strata-Inspired 3-Tier MoE Engine:**
  - **Resident Spine** (embeddings, norms, DeltaNet/attention, routers, shared experts) permanently pinned in VRAM.
  - **Tier 0 VRAM Expert Cache:** Fixed-slot zero-fragmentation slab cache with W-TinyLFU eviction.
  - **Tier 1 Pinned Host RAM:** ReBAR / async SDMA copy-stream prefetching + cost-model cold CPU expert dispatch.
  - **Tier 2 NVMe `.strx` Packs:** Optional 4KB-aligned contiguous per-expert format streamed via Linux `io_uring` + `O_DIRECT`, with co-activation prefetching and **expert-centric prefill**.

## AMD Hardware Tier Matrix

| Tier | Architectures (`gfx` Targets) | Primary Backend | Wavefront | Key Hardware Features |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1A** | **RDNA 4** (`gfx1200`, `gfx1201`) | HIP (Vulkan opt-in) | Wave32 | FP8 / BF16 / FP16 / INT8 / INT4 WMMA, dynamic scheduling |
| **Tier 1B** | **RDNA 3** (`gfx1100`–`gfx1103`) | HIP (Vulkan opt-in) | Wave32 | FP16 / BF16 / INT8 / INT4 WMMA, dual-issue VALU |
| **Tier 1C** | **RDNA 2** (`gfx1030`–`gfx1035`) | HIP (Vulkan opt-in) | Wave32 | `v_dot4_i32_i8`, packed FP16x2, large Infinity Cache |
| **Tier 2A** | **RDNA 1** (`gfx1010`, `gfx1012`) | Vulkan (RADV) | Wave32 | `dot4`, FP16 subgroup shaders |
| **Tier 2B** | **Vega / GCN 5** (`gfx900`, `gfx906`, `gfx90c`) | Vulkan (RADV) | Wave64 | HBM2 bandwidth, packed FP16, `dot4` (`gfx906`) |
| **Tier 3** | **Polaris / GCN 4** (`gfx803`) | Vulkan (RADV) | Wave64 | Strict FP32-accumulate SPIR-V fallback |

## Quick Start (Phase 0)

Requires Rust `1.78+`:

```bash
cargo test --workspace
cargo run -p radian-cli -- probe
cargo run -p radian-cli -- probe --json
```

## Documentation

- [docs/architecture.md](docs/architecture.md) — Full system architecture, kernel specialization details, and 5-phase implementation roadmap.
- [agent.md](agent.md) — Engineering conventions, invariants, and contributor/agent guide.

## Current Status

- [x] **Phase 0:** Cargo workspace scaffold, `radian-core` (types, quants, AMD ISA tier matrix, hybrid model configs), `radian-hal` (HAL traits + Linux DRM/KFD sysfs hardware prober with ReBAR detection), `radian-cli probe`, CI workflow.
- [ ] **Phase 1:** GGUF v3 zero-copy reader, CPU oracle/SIMD backend, Dense Transformer MVP, Vulkan & HIP GEMV/GEMM/Attention kernels.
- [ ] **Phase 2:** Fused Gated DeltaNet kernels, Unified Checkpointed Hybrid State Manager, Hybrid Linear-Attention MoE & DeepSeek MLA, HIP Graph / Vulkan command buffer capture.
- [ ] **Phase 3:** `.strx` 4KB-aligned packer, `io_uring` + `O_DIRECT`, W-TinyLFU VRAM expert cache, expert-centric prefill, MTP speculative decoding, multi-GPU `DeviceGroup`.
- [ ] **Phase 4:** Continuous batching + radix prefix caching, RDNA 4 FP8/MXFP4 kernels, OpenAI-compatible HTTP server (`/v1/chat/completions`, `/health`, `/slots`), C-ABI library.
