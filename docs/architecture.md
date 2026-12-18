# Radian — Architecture & Implementation Plan

## 1. Vision & Confirmed Architectural Decisions

**Radian** is a high-performance, AMD-first LLM inference engine written in **Rust** (host runtime, scheduler, memory tiering, `io_uring`, serving) paired with hand-tuned **HIP/ROCm** and **Vulkan SPIR-V** compute kernels. The engine bridges **`llama.cpp`**'s universal GGUF usability with **Strata**'s hierarchical MoE expert caching, `O_DIRECT`/`io_uring` streaming, and expert-centric prefill—while making **Hybrid Linear-Attention + Sparse MoE** architectures (e.g., Qwen3-Next / Qwen4-35B-A3B / Qwen3.8-Flash-Next / Inkling 2 Mini) first-class citizens alongside Dense and DeepSeek-style MLA/MTP models.

| Dimension | Locked-In Choice |
| :--- | :--- |
| **Compute Backends** | **Dual-backend HAL**: HIP/ROCm fast-path (RDNA 2/3/4) + Vulkan Compute universal path (RDNA 1, Vega/GCN 5, Polaris/GCN 4, and Windows portability) + AVX2/AVX-512/NEON CPU hybrid fallback |
| **Language & Kernels** | **Rust** workspace for host engine + **HIP C++** (`hipcc`, dynamically loaded `libamdhip64.so`) + **GLSL → SPIR-V** (`glslc`/`shaderc`, dynamically loaded `libvulkan.so.1`) via thin FFI |
| **Execution Model** | Explicit layer/op runtime (`ModelArch` + `Backend` traits) + **HIP Graph** / **Vulkan Command Buffer** capture for zero-overhead decode |
| **Weight Formats** | **Native GGUF v3** (`Q4_0`, `Q4_K`, `Q6_K`, `Q8_0`, `F16`, `BF16`, `MXFP4`, `FP8`) with on-load RDNA weight repacking + optional Strata-style **`.strx`** 4KB-aligned expert pack for NVMe streaming |
| **Model Priority** | **Primary:** Hybrid Linear-Attention MoE (Gated DeltaNet + periodic Full/Sparse Attention + fine-grained MoE + shared experts + MTP). **Full Support:** Standard Dense (Llama 3, Qwen 2.5/3, Mistral), Standard MoE (Qwen3-MoE, Mixtral), DeepSeek (MLA + MTP) |
| **Hardware Scope** | **Linux-first** (Debian/Ubuntu, RADV + ROCm, `io_uring`), portable OS abstractions for Windows later. Single-GPU + CPU hybrid first, with multi-GPU `DeviceGroup` HAL traits baked in from Day 1 |
| **Serving & API** | CLI runner (`run`, `serve`, `bench`, `pack`, `probe`), OpenAI-compatible HTTP server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/slots`), continuous batching, PagedAttention + checkpointed hybrid prefix cache, speculative decoding (MTP + draft), Rust crate + C-ABI library |

---

## 2. System Architecture Overview

```mermaid
flowchart TD
    Client["CLI / OpenAI HTTP Server / C-ABI & Rust Crate"] --> Scheduler["Continuous Batching & Speculative Scheduler (MTP / Draft)"]
    Scheduler --> StateMgr["Unified Hybrid State Manager (Paged KV Blocks + Checkpointed DeltaNet/Conv1D Slabs)"]
    Scheduler --> ModelExec["Explicit Model Runner (Dense / MoE / DeepSeek MLA / Hybrid DeltaNet-MoE)"]
    ModelExec --> TierMgr["Strata-Style 3-Tier Expert Cache & Prefetcher (TinyLFU + Co-Activation Graph)"]

    subgraph MemoryHierarchy["3-Tier Memory Hierarchy"]
        Tier0["Tier 0: VRAM (Resident Spine + Fixed-Slot Expert Cache + KV/DeltaNet State)"]
        Tier1["Tier 1: Pinned Host RAM (ReBAR / Async SDMA Copy Stream + Cold CPU Compute)"]
        Tier2["Tier 2: NVMe .strx Pack (io_uring + O_DIRECT 4KB-Aligned Expert Blobs)"]
        Tier2 -->|"Async Prefetch / Expert-Centric Prefill"| Tier1
        Tier1 -->|"Overlapped SDMA DMA"| Tier0
    end

    TierMgr --> MemoryHierarchy
    ModelExec --> HAL["Compute HAL (Device / Stream / GraphCapture / Kernels)"]

    subgraph Backends["AMD-Specialized Compute Backends"]
        HIP["HIP/ROCm Backend (RDNA 2/3/4: Wave32, WMMA, FP8, SDMA, HIP Graphs)"]
        VK["Vulkan Compute Backend (RDNA 1-4, Vega, GCN 4: SPIR-V, Subgroup32/64, coopmat)"]
        CPU["CPU SIMD Backend (AVX-512 / AVX2 / NEON: Cold MoE Experts & Local Testing)"]
    end

    HAL --> HIP
    HAL --> VK
    HAL --> CPU
```

---

## 3. AMD Hardware Tier Matrix & ISA Specialization

Every device is classified at startup by `radian-hal` into an explicit **Capability Profile**:

| Tier | Architectures (`gfx` Targets) | Primary Backend | Wavefront | Matrix / Dot Hardware | Key Kernel Specializations |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tier 1A** | **RDNA 4** (`gfx1200`, `gfx1201`) | HIP (Vulkan opt-in) | Wave32 | FP8 (E4M3/E5M2), BF16, FP16, INT8, INT4 **WMMA** | 16x16x16 WMMA prefill GEMM + native FP8 KV/weights + dynamic wave scheduling + Infinity Cache L3-aware tiling + HIP Graph decode |
| **Tier 1B** | **RDNA 3** (`gfx1100`, `gfx1101`, `gfx1102`, `gfx1103`) | HIP (Vulkan opt-in) | Wave32 | FP16, BF16, INT8, INT4 **WMMA** | Dual-issue VALU decode GEMV (`Q4_K`/`Q8_0` unpacked in VGPRs) + WMMA prefill + LDS-resident DeltaNet state + HIP Graph decode |
| **Tier 1C** | **RDNA 2** (`gfx1030`, `gfx1031`, `gfx1032`, `gfx1034`, `gfx1035`) | HIP (Vulkan opt-in) | Wave32 | `v_dot4_i32_i8`, packed FP16x2 (no WMMA) | Large **Infinity Cache (up to 128 MB)** hot-weight & DeltaNet-state residency + `dot4` Q8_1-activation × Q4_K-weight GEMV + LDS double-buffering |
| **Tier 2A** | **RDNA 1** (`gfx1010`, `gfx1012`) | Vulkan (RADV) | Wave32 | `VK_KHR_shader_integer_dot_product`, FP16 | SPIR-V subgroup32 GEMV/GEMM (`dot4` + `float16_t`), command buffer capture |
| **Tier 2B** | **Vega / GCN 5** (`gfx900`, `gfx906`, `gfx90c`) | Vulkan (RADV) | Wave64 | Packed FP16 (`gfx900+`), `dot4` (`gfx906` Radeon VII) | SPIR-V subgroup64 kernels tuned for HBM2 bandwidth (484–1024 GB/s) where decode GEMV shines despite older ALU |
| **Tier 3** | **Polaris / GCN 4** (`gfx803` RX 400/500) | Vulkan (RADV) | Wave64 | FP32 VALU (no native fast FP16/dot4) | Strict **FP32-accumulate** SPIR-V shaders unpacking Q4/Q8 from 32-bit storage buffers; zero reliance on FP16 arithmetic extensions |

**Dynamic HIP & Vulkan Loading (`dlopen`):** Both GPU backends load their native runtimes dynamically at runtime with zero external crates.io dependencies: `radian-backend-hip` loads `libamdhip64.so` and dispatches per-target `.hsaco` code objects (`gfx1030`, `gfx1100`, `gfx1200`, `gfx1201`, etc.) via `hipModuleLoad`/`hipModuleLoadData`, and `radian-backend-vulkan` loads `libvulkan.so.1` for Vulkan 1.1 compute dispatch. One binary runs cleanly on machines without ROCm or Vulkan installed (falling back automatically to Vulkan/CPU), with zero `hipErrorInvalidDeviceFunction` crashes on unsupported consumer SKUs.

---

## 4. Core Engine Innovations

### 4.1 RDNA-Native Weight Repacking
Standard GGUF block layouts (`Q4_K`, `Q6_K`, `Q4_0`, `Q8_0`) are laid out sequentially for CPU SIMD. On load (or during `.strx` packing), Radian rearranges quantized blocks into **Wave32 / Wave64 Structure-of-Arrays (SoA) micro-tiles**:
- Separate scales/mins into contiguous headers so wavefronts load them once via scalar `s_load` (SMEM) into **SGPRs**, reducing VGPR pressure and boosting occupancy.
- Interleave 4-bit/8-bit payload nibbles so lanes issue coalesced 128-bit (`dwordx4`) vector loads across memory channels.
- Apply **Infinity Cache–aware tile-walk swizzling** sized to each GPU's L2/L3 cache.

### 4.2 First-Class Hybrid Linear-Attention (Gated DeltaNet + Sparse Attention)
1. **Fused Decode Kernel (`deltanet_step_fused`)**: Single fused HIP/SPIR-V kernel per layer executing `depthwise conv1d` → `SiLU` → `L2-norm(q, k)` → gated decay + rank-1 Delta Rule update $S_t = \alpha_t S_{t-1} + \beta_t k_t (v_t - S_{t-1}^T k_t)^T$ → output $o_t = S_t^T q_t$ → gated `RMSNorm`, keeping per-head state $S$ in **LDS (64–128 KB/WGP)**.
2. **Chunkwise Parallel Prefill (`deltanet_chunk_prefill`)**: Uses chunkwise WY representation ($C = 64$) to turn recurrence into intra-chunk GEMMs (hitting RDNA 3/4 WMMA / Vulkan `coopmat`) + fast inter-chunk state propagation.
3. **Unified Hybrid State Manager with Checkpointing**: PagedAttention KV blocks for softmax/sparse/MLA layers + fixed-size per-slot recurrent state slabs with a lightweight **checkpoint ring** enabling $O(1)$ rollback on rejected MTP/draft tokens and recurrent prefix caching.

### 4.3 Strata-Inspired 3-Tier MoE Engine
- **Resident Spine (Tier 0 VRAM):** Embeddings, norms, DeltaNet/attention weights, routers, and shared experts stay permanently pinned.
- **Tier 0 VRAM Expert Cache:** Fixed-slot slab cache (zero fragmentation) with **W-TinyLFU** admission/eviction.
- **Tier 1 Pinned Host RAM + Async SDMA Overlap:** `hipHostMalloc` / Vulkan `HOST_VISIBLE` pinned slabs leveraging PCIe **Resizable BAR (AMD SAM)**. A dedicated DMA copy stream overlaps Layer $L+1$ expert fetches with Layer $L$ compute, while a cost model dispatches overflow cold experts to the AVX2/AVX-512 CPU backend when PCIe is saturated.
- **Tier 2 NVMe `.strx` Streaming (`io_uring` + `O_DIRECT`) & Expert-Centric Prefill:** 4KB-aligned contiguous repacked expert blobs + co-activation edge graph. During prefill, route tokens across the chunk first and stream each unique active expert **once per layer**.

### 4.4 HIP Graph & Vulkan Command Buffer Decode Capture
Capture the decode forward pass into a **HIP Graph** or pre-recorded **Vulkan secondary command buffers**, updating only dynamic metadata (token ID, position, KV page table, expert slot pointer table) in a small device-mapped argument buffer.

---

## 5. Workspace Structure

```text
radian/
├── Cargo.toml
├── AGENTS.md
├── agent.md
├── docs/
│   ├── architecture.md
│   └── handoff.md
├── crates/
│   ├── radian-core/                # [Implemented] Tensor metadata, DType, Quant specs, AmdArch/Tier, ModelConfig
│   ├── radian-hal/                 # [Implemented] Device, Buffer, Stream, DeviceGroup, PlacementPlan, DRM/KFD probe
│   ├── radian-cli/                 # [Implemented] `probe`, `inspect`, `run`, `bench`, `parity --backend hip|vulkan`, `verify-shaders` (`pack`/`serve` stubs)
│   ├── radian-formats/             # [Implemented] Zero-copy GGUF v2/v3 reader (incl. MLA), BPE Tokenizer, Wave32 repacker (.strx in Phase 3)
│   ├── radian-backend-cpu/         # [Implemented] Golden FP32 + quantized matvec/matmul, GQA, DeltaNet WY prefill, MLA, MoE router, Q8_1 quant
│   ├── radian-backend-vulkan/      # [Implemented] Dynamic libvulkan.so.1 FFI, VulkanContext/CommandGraph replay, 12-shader GLSL -> SPIR-V verifier
│   ├── radian-backend-hip/         # [Implemented] Dynamic libamdhip64 FFI, per-gfx .hsaco loader, HIP Graphs, dot4, GEMM, WY, MLA, 46 kernels
│   ├── radian-state/               # [Implemented] Paged CoW KV blocks (incl. MLA latents) + Checkpointed DeltaNet/Conv1D slabs + rollback ring
│   ├── radian-models/              # [Implemented] Dense (CPU+HIP/Graph+Vulkan/Graph), MoE, Hybrid DeltaNet+MoE & DeepSeek MLA (CPU+HIP/Graph)
│   ├── radian-io/                  # [Phase 3] Linux io_uring + O_DIRECT async reader, pinned slab allocator
│   ├── radian-cache/               # [Phase 3] Strata 3-tier MoE Expert Cache (W-TinyLFU, prefetcher, expert-centric prefill)
│   ├── radian-runtime/             # [Phase 3-4] Continuous batching scheduler, sampling, MTP + draft speculation
│   ├── radian-server/              # [Phase 4] Axum OpenAI HTTP server (/v1/chat/completions, /health, /slots)
│   └── radian-capi/                # [Phase 4] Stable C-ABI (cbindgen)
└── kernels/
    ├── hip/                        # [Implemented] 46 Wave32 HIP C++ kernels (radian_kernels.hip -> per-gfx .hsaco)
    └── vulkan/                     # [Implemented] 12 Tier 1-3 strict-FP32 GLSL compute shaders (.comp -> SPIR-V via glslc)
```

---

## 6. Phased Implementation Roadmap

### Phase 0: Workspace, HAL & Hardware Probing *(Complete)*
- Cargo workspace, `radian-core`, `radian-hal`, `radian-cli probe`, CI workflow, `agent.md`, and architecture docs.

### Phase 1: End-to-End Dense Model MVP (CPU + Vulkan + HIP) *(Complete — Slices 1A–1C)*
- Zero-copy GGUF v2/v3 loader (`Q4_0`, `Q5_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `F16`, `BF16`) + BPE tokenizer + Wave32 repacker.
- CPU reference + multi-threaded quantized backend as golden numerical oracle.
- Dense Transformer (`Llama 3`, `Qwen 2.5/3`, `Mistral`) runners on CPU and HIP GPU.
- Vulkan Tier 1–3 strict-FP32 compute shaders (`glslc` + `spirv-val`) + HIP Wave32 kernels with dynamic `libamdhip64.so` loading and per-`gfx` `.hsaco` caching.
- `radian inspect`, `radian run`, `radian bench`, `radian parity`, and `radian verify-shaders`.

### Phase 2A: Hybrid Linear-Attention + MoE Core, `dot4` GEMV & HIP Graphs *(Complete — pending `llmserver` GPU run)*
- `radian-state`: Unified Checkpointed Hybrid State Manager (PagedAttention CoW KV blocks + Gated DeltaNet/Conv1D slabs + bit-exact rollback ring).
- CPU oracle ops: causal `conv1d`, L2-norm, gated RMSNorm, multi-head Gated DeltaNet, chunkwise WY parallel prefill ($C = 64$), MoE top-$k$ router, and `Q8_1` activation quantization.
- HIP Phase 2 kernels: RDNA 2/3/4 `dot4` (`sdot4`/`sudot4`) `Q8_1` GEMV (`Q4_0`, `Q4_K`), multi-head Gated DeltaNet, causal `conv1d`, gated RMSNorm, MoE top-$k$ router, `axpy`, and dynamic-pos HIP Graph capture/replay.
- Vulkan Tier 1–3 strict-FP32 `deltanet_step.comp` and `moe_axpy.comp` shaders.
- `HybridModel` & `HipHybridModel` runners supporting Standard MoE (`Qwen3-MoE`, `Mixtral`) and Hybrid DeltaNet-MoE (`Qwen3-Next` / `Qwen3.5` / `Qwen4-35B-A3B` / `Inkling 2 Mini`), wired into `radian run`/`bench`/`parity`.

### Phase 2B: Zero-Sync GPU DeltaNet, WY Prefill GEMM, DeepSeek MLA & Vulkan Execution *(Implemented on `phase-2b` / Draft PR #2 — pending `llmserver` sign-off)*
- Eliminate host staging sync inside `HipHybridModel` DeltaNet gate prep/split + GPU shared-expert sigmoid gate + full/segmented HIP Graph capture for hybrid layers.
- GPU chunkwise WY prefill (`C <= 64`) and tiled/weight-reuse prefill GEMM (`F32`/`F16`/`Q4_0`/`Q8_0`/`Q4_K`) wired into `prefill_tokens`. *(RDNA 3/4 WMMA intrinsics deferred to a `gfx11`/`gfx12`-verified follow-up.)*
- DeepSeek MLA (`MlaAttention`) compressed latent KV cache + matrix-absorbed runner (CPU + HIP) with checkpoint/rollback parity.
- Dynamic `libvulkan.so.1` (`dlopen`, zero crates.io dependencies) Vulkan Compute execution runtime in `radian-backend-vulkan` (`VulkanContext`, `VulkanCommandGraph` replay, specialization constants), 12 strict-FP32 Tier 1–3 shaders, and `VulkanDenseModel` for Tier 2/3 GPUs (`gfx101x`, `gfx90x`, `gfx803`).
- **Pending:** Verify HIP parity (`radian parity --backend hip`), RADV hardware Vulkan parity (`radian parity --backend vulkan`), and `dot4`/HIP Graph/Vulkan benchmarks on `llmserver` (`gfx1030` & `gfx1031`).

### Phase 3: Strata 3-Tier Expert Caching, NVMe `io_uring`, MTP & Multi-GPU
- `.strx` 4KB-aligned expert packer (`radian pack`).
- `radian-io` (`io_uring` + `O_DIRECT`) + `radian-cache` (W-TinyLFU VRAM slab cache, dual-stream SDMA prefetch, expert-centric prefill, cold CPU hybrid dispatch).
- MTP & draft speculative decoding wired into `radian-state` DeltaNet checkpoint/rollback.
- Multi-GPU execution via `DeviceGroup` (layer split + helper expert-cache GPUs, including mixed-gen AMD cards).

### Phase 4: Production Serving, Prefix Caching, RDNA 4 FP8 & C-ABI
- Continuous batching + radix prefix caching (KV blocks + DeltaNet state snapshots).
- RDNA 4 native FP8 (E4M3/E5M2) WMMA & `MXFP4` kernels + FP8 KV cache.
- OpenAI-compatible HTTP server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/slots`).
- Stable C-ABI (`radian-capi`) & publishable Rust crate API.
