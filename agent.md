# Agent Guide: Radian (AMD-Specialized LLM Inference Engine)

## Purpose and Current Stage

Radian is a high-performance LLM inference engine specialized for **AMD GPUs**—targeting **RDNA 2, RDNA 3, and RDNA 4** at peak performance while maintaining clean, first-class support for **RDNA 1, Vega (GCN 5), and Polaris (GCN 4)**.

The engine is written in **Rust** for the host runtime (scheduler, memory tiering, `io_uring` I/O, GGUF/`.strx` loaders, HTTP server, C-ABI) paired with hand-tuned **HIP C++** (`hipcc`) and **Vulkan GLSL → SPIR-V** (`glslc`/`shaderc`) compute kernels via thin FFI.

**Primary model focus:** **Hybrid Linear-Attention + Sparse MoE** architectures (interleaved Gated DeltaNet + periodic Full/Sparse Attention + fine-grained MoE + shared experts + MTP, e.g., Qwen3-Next, Qwen4-35B-A3B, Qwen3.8-Flash-Next, Inkling 2 Mini), alongside **Dense Transformers** (Llama 3, Qwen 2.5/3, Mistral), **Standard MoE** (Qwen3-MoE, Mixtral), and **DeepSeek-style MoE** (MLA + MTP).

**Current Milestone:** **Phase 2B implemented** (on `phase-2b`, [Draft PR #2](https://github.com/wrvines/radian/pull/2), implementation commit `d3e11e6`, GitHub Actions CI green; awaiting physical AMD GPU sign-off on `llmserver`; Phases 0, 1A–1C, and 2A landed on `main`).
- **Completed:** `radian-core`, `radian-hal`, `radian-formats` (GGUF v2/v3 zero-copy reader with DeepSeek MLA metadata/schedule detection, BPE tokenizer, Wave32 repacker), `radian-backend-cpu` (FP32/quantized golden oracle + causal `conv1d`, L2-norm, gated RMSNorm, chunkwise WY DeltaNet prefill, `matmul_quant`, `sigmoid_gate_axpy`, strided RoPE, absorbed & decompressed MLA decode, MoE top-k router), `radian-state` (Unified Checkpointed Hybrid State Manager with PagedAttention CoW KV blocks + Gated DeltaNet/Conv1D slabs + bit-exact rollback ring), `radian-backend-hip` (dynamic `libamdhip64.so` + per-`gfx` `.hsaco` compiler/cache + 46 Wave32 HIP kernels including RDNA 2/3/4 `dot4` `Q8_1` GEMV, tiled/weight-reuse prefill GEMM, zero-sync DeltaNet prep/split + chunkwise WY prefill `C <= 64`, DeepSeek MLA absorbed decode, MoE router, and HIP Graph capture/replay), `radian-backend-vulkan` (dynamic `libvulkan.so.1` via `dlopen` + 12 Tier 1–3 strict-FP32 GLSL shaders + `glslc`/`spirv-val` verifier + `VulkanContext`/`VulkanCommandGraph` replay), `radian-models` (`DenseModel`, `HipDenseModel` with `dot4` + HIP Graph + batched prefill, `VulkanDenseModel` with command-graph replay, `HybridModel`, `HipHybridModel` with zero-sync DeltaNet, DeepSeek MLA, hybrid/segmented HIP Graphs, and batched prefill), and `radian-cli` (`probe`, `inspect`, `run`, `bench`, `parity --backend hip|vulkan`, `verify-shaders`).
- **Next Stage:** **Physical `llmserver` sign-off → Phase 3** (see [docs/handoff.md](docs/handoff.md) and [Handoff to Next Stage](#handoff-to-next-stage-phase-2b--phase-3) below). Note that the Phase 2B docs and code live on `phase-2b` (`git fetch origin && git checkout phase-2b`), not `main` (`db18fdd`).
- **Open Draft PR #2:** `phase-2b` (`https://github.com/wrvines/radian/pull/2`, CI green on `d3e11e6`, 34/34 tests locally incl. Mesa Lavapipe) — Phase 2B implementation; awaiting `gfx1030`/`gfx1031` hardware verification on `llmserver` before marking ready for merge.
- **Open Draft PR #1:** `perf/skip-intermediate-prefill-logits` (CI green, 29/29 tests on `main` base) skips unused final norm & vocab projections on intermediate prefill tokens (+29.1% CPU prefill); ready for `gfx1030`/`gfx1031` hardware verification before merging (note minor overlap with `Runner::prefill_tokens` in `crates/radian-cli/src/main.rs`).

### Reference Development & Test Host (`llmserver`)

- **OS / CPU:** Ubuntu Linux `x86_64`, 16 logical CPUs, `io_uring` supported.
- **GPU 0:** `gfx1030` (RDNA 2, PCI `0x73a5`, 80 CUs, 15.98 GiB VRAM, 128 MiB Infinity Cache, PCIe 4.0 x16, ReBAR/SAM enabled).
- **GPU 1:** `gfx1031` (RDNA 2, PCI `0x73df`, 40 CUs, 11.98 GiB VRAM, 96 MiB Infinity Cache, PCIe 4.0 x16, ReBAR/SAM enabled).
- **Toolchains:** Upstream ROCm (`/opt/rocm/bin/hipcc`, `libamdhip64.so`) + Vulkan (`glslc` / `shaderc` 2026.3, `libvulkan.so.1`).
- **Build-Script Discovery Rule:** HIP kernel build scripts must automatically probe `$ROCM_PATH/bin/hipcc` and `/opt/rocm/bin/hipcc` in addition to `$PATH`, and compile native `.hsaco` objects for both `gfx1030` and `gfx1031` (plus RDNA 3/4 targets) so `gfx1031` runs natively with zero `HSA_OVERRIDE_GFX_VERSION` overrides.

See [docs/architecture.md](docs/architecture.md) for the complete blueprint and phased roadmap.

---

## Locked-In Architectural Invariants

Always preserve these core design decisions unless explicitly revised:

1. **Dual-Backend AMD Tiering (Zero Hard ROCm Lock-In):**
   - **Tier 1 (`gfx120x` RDNA 4, `gfx110x` RDNA 3, `gfx103x` RDNA 2):** HIP/ROCm fast path, with Vulkan selectable as fallback/override.
   - **Tier 2 (`gfx101x` RDNA 1, `gfx900`/`gfx906`/`gfx90c` Vega/GCN 5):** Vulkan Compute (RADV).
   - **Tier 3 (`gfx803` Polaris/GCN 4):** Strict FP32-accumulate Vulkan Compute shaders (no mandatory FP16 arithmetic extensions).
   - **Dynamic HIP Loading:** Load `libamdhip64.so` dynamically at runtime (`dlopen`) and dispatch per-architecture `.hsaco` code objects via `hipModuleLoad`/`hipModuleLoadData`. Never link `libamdhip64` in a way that crashes startup on Vulkan-only, legacy GCN, or macOS hosts, and never allow `hipErrorInvalidDeviceFunction` crashes when a GPU lacks a compiled `.hsaco`—route cleanly to Vulkan instead.

2. **Explicit Layer/Op Runtime + Decode Graph Capture:**
   - Do **not** introduce a heavyweight general compute-graph compiler (`ggml`-style DAG). Keep execution explicit per `ModelArch` calling `Backend` HAL primitives so fused Gated DeltaNet, MoE routing, and Strata tiering remain transparent and optimizable.
   - Eliminate CPU launch overhead during decode via **HIP Graph capture** (`hipStreamBeginCapture`) and **pre-recorded Vulkan command buffers** with device-mapped uniform metadata updates.

3. **AMD-Specific Kernel Rules:**
   - Respect wavefront widths explicitly: **Wave32** on RDNA 1–4, **Wave64** on Vega/GCN. Never hardcode NVIDIA Warp-32 assumptions into shared Vulkan shaders—use SPIR-V specialization constants (`SUBGROUP_SIZE`, `USE_FP16`, `USE_DOT4`, `USE_COOPMAT`).
   - Exploit AMD's **scalar unit (SGPRs / `s_load`)** for shared quantization block scales/mins, router indices, and loop invariants to minimize VGPR pressure and preserve occupancy.
   - Size GEMM/GEMV tile-walk orders for each GPU's **Infinity Cache (L3)** / L2 size and keep per-head Gated DeltaNet recurrent states in **LDS (64–128 KB/WGP)** where possible.
   - Note on `dot4` intrinsics: RDNA 2 (`gfx103x`) & `gfx906` use `__builtin_amdgcn_sdot4`; RDNA 3/4 (`gfx110x`/`gfx120x`) use `__builtin_amdgcn_sudot4`. Keep these guarded via `rad_dp4a` in `kernels/hip/radian_kernels.hip`.

4. **Hybrid Linear-Attention State Correctness:**
   - Softmax/Sparse/MLA attention layers use **PagedAttention KV blocks** (`KvBlockPool` with CoW refcounting).
   - Gated DeltaNet / SSM layers use fixed-size per-slot recurrent state slabs ($S \in \mathbb{R}^{H \times d_k \times d_v}$ + `conv1d` rolling history buffers).
   - **Checkpointing is mandatory:** Never assume recurrent state can be rolled back by token truncation. Any prefix caching or speculative decoding (MTP / draft) implementation must checkpoint and restore `(S_t, conv_buf)` snapshots cleanly on rejection or prefix fork (`HybridStateManager::checkpoint` / `rollback`).

5. **Strata-Inspired 3-Tier MoE Memory Hierarchy:**
   - Pin the **Resident Spine** (embeddings, norms, attention/DeltaNet weights, routers, shared experts) permanently in Tier 0 VRAM.
   - Manage routed experts in a **fixed-slot VRAM slab cache** (zero fragmentation, W-TinyLFU admission/eviction) backed by Tier 1 **Pinned Host RAM** (overlapped async SDMA copy stream + optional cold CPU SIMD dispatch) and Tier 2 **NVMe `.strx` packs** (4KB-aligned contiguous per-expert blobs read via Linux `io_uring` + `O_DIRECT`).
   - Support **native GGUF v3** directly with on-load RDNA weight repacking; keep `.strx` conversion strictly optional for NVMe-tier streaming.

6. **Multi-GPU Readiness & Portability:**
   - Keep Phase 1–2 focused on single-GPU + CPU hybrid execution, but maintain multi-GPU `DeviceGroup` and `PlacementPlan` abstractions in `radian-hal` so Phase 3 layer splitting and helper expert-cache GPUs (including mixed-gen AMD cards) plug in without refactoring core traits.
   - Target **Linux-first** (Debian/Ubuntu, RADV + ROCm, `io_uring`), while isolating OS-specific syscalls (`io_uring`, `/sys/class/drm`, `/sys/class/kfd`, `dlopen`) behind portable module boundaries so macOS dev builds and future Windows support stay clean.

7. **Serving & Telemetry Compatibility:**
   - OpenAI-compatible HTTP server (`radian-server`) must expose `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, and `/slots` (staying compatible with standard `llama-server` health/slot telemetry tooling).

---

## Repository Layout

Implemented workspace crates (9 members in `Cargo.toml`):
- `crates/radian-core/` — Fundamental types (`DType`, quant geometry, `AmdArch`, `HardwareTier`, `ModelConfig`, `ModelFamily`, `LayerKind`, `RadianError`). Keep dependency-light.
- `crates/radian-hal/` — Backend/device/buffer/stream traits, `DeviceGroup`, `PlacementPlan`, and Linux DRM/KFD sysfs hardware prober (`probe_system`, `find_hipcc`, `find_in_path`).
- `crates/radian-formats/` — Zero-copy GGUF v2/v3 reader + hybrid/MLA `ModelConfig` & Resident Spine / Routed Expert footprint analyzer, BPE tokenizer, Wave32 Q4_0/Q8_0 repacker (`.strx` packer planned in Phase 3).
- `crates/radian-backend-cpu/` — Golden FP32 reference + multi-threaded quantized matvec/matmul (`F32`, `F16`, `BF16`, `Q4_0`, `Q5_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`), GQA decode, causal `conv1d`, L2-norm, gated RMSNorm, Gated DeltaNet gate prep / single-step / chunkwise WY prefill, strided RoPE, absorbed & decompressed MLA decode, `sigmoid_gate_axpy`, MoE top-k router, `Q8_1` block quantization.
- `crates/radian-state/` — Unified Checkpointed Hybrid State Manager: `KvBlockPool` (PagedAttention CoW refcounting, also storing compressed MLA `(c_kv, k_pe)` latents), `DeltaNetLayerSlab`, and `HybridStateManager` with bounded checkpoint ring and bit-exact rollback.
- `crates/radian-backend-hip/` — Dynamic `libamdhip64.so` loader (`ffi.rs`), per-`gfx` `hipcc --genco` compiler/cache (`compiler.rs`), compute stream + RAII `HipGraphHandle` capture/replay + 46 kernel dispatch wrappers (`runtime.rs`).
- `crates/radian-backend-vulkan/` — Dynamic `libvulkan.so.1` loader (`ffi.rs`), `VulkanContext`/`VulkanBuffer`/`VulkanCommandGraph` replay (`runtime.rs`) with `SUBGROUP_SIZE`/`USE_FP16`/`USE_DOT4`/`USE_COOPMAT` specialization constants, and Tier 1–3 GLSL → SPIR-V compiler/validator (`glslc` + `spirv-val`) for 12 strict-FP32 shaders.
- `crates/radian-models/` — Explicit model runners: `DenseModel`, `HipDenseModel` (`dot4` + HIP Graph decode + chunked batched prefill), `VulkanDenseModel` (command-graph replay), `HybridModel` (Standard MoE + Hybrid DeltaNet-MoE + DeepSeek MLA backed by `radian-state`), `HipHybridModel` (zero-sync DeltaNet, DeepSeek MLA, hybrid/segmented HIP Graphs, chunked batched prefill), and `Sampler`.
- `crates/radian-cli/` — Main binary (`probe`, `inspect`, `run`, `bench`, `parity --backend hip|vulkan`, `verify-shaders`; stubs for Phase 3 `pack` and Phase 4 `serve`).

Kernel & doc directories:
- `kernels/hip/radian_kernels.hip` — 46 hand-tuned Wave32 HIP C++ kernels compiled per `gfx` ISA into `.hsaco`.
- `kernels/vulkan/*.comp` — 12 strict-FP32 Tier 1–3 GLSL 450 compute shaders (`gemv_f32`, `gemv_q4_0`, `gemv_q8_0`, `gemv_q4_k`, `silu_mul`, `add`, `rmsnorm`, `rope`, `kv_store`, `gqa_decode`, `deltanet_step`, `moe_axpy`).
- `docs/architecture.md` — Complete design specification and phased roadmap.
- `docs/handoff.md` — Single-page Phase 2B → Phase 3 handoff guide, honest verification matrix, and `llmserver` bring-up checklist.

---

## Handoff to Next Stage (Phase 2B → Phase 3)

### Current Verification Status (Honest Split)
- **Verified on CPU-only Ubuntu 24.04 VM (`devbox`, 4 vCPUs, no physical AMD GPU or `hipcc`; `glslc` 2023.8, `spirv-tools` 2025.1~rc1, Mesa Lavapipe 25.2.8 / `llvmpipe` LLVM 20.1.2 CPU software Vulkan ICD):**
  - `cargo fmt --all -- --check` — pass
  - `cargo clippy --workspace --all-targets -- -D warnings` — pass (0 warnings)
  - `cargo test --workspace` — **34/34 tests pass** (incl. Phase 2B CPU oracles, MLA absorbed vs decompressed & end-to-end rollback parity, Vulkan 1.1 LP64 ABI layout, Tier 3 shader invariants, and live Mesa Lavapipe compute/graph & `VulkanDenseModel` Wave32/Wave64 parity)
  - `cargo build --release -p radian-cli`, `radian probe`, `radian probe --json`, `radian --help` — pass
  - `radian verify-shaders` — **12/12 shaders `spirv-val=ok`**
  - `radian parity --backend vulkan --device 0` — **11/11 checks pass** on **Mesa Lavapipe (CPU software Vulkan, not RADV/physical GPU)**
  - `clang++ -x c++ -std=c++17 -fsyntax-only -Wall -Wextra` against stub HIP headers on `kernels/hip/radian_kernels.hip` — **0 warnings, 0 errors** *(syntax check only — NOT `hipcc` compilation!)*
  - GitHub Actions CI (`Format, Clippy, Test & Probe`) on Draft PR #2 (`d3e11e6`) — **pass** (25s)
- **Needs Hardware Verification on `llmserver` (`gfx1030` GPU 0 & `gfx1031` GPU 1):**
  ```bash
  git fetch origin && git checkout phase-2b
  cargo build --release -p radian-cli
  ./target/release/radian probe
  ./target/release/radian parity --backend hip --device 0
  ./target/release/radian parity --backend hip --device 1
  ./target/release/radian parity --backend vulkan --device 0
  ./target/release/radian verify-shaders
  ./target/release/radian bench <dense-or-hybrid.gguf> --backend hip --device 0 --pp 64 --tg 64
  ./target/release/radian bench <dense-or-hybrid.gguf> --backend hip --device 0 --no-graph --pp 64 --tg 64
  ./target/release/radian bench <dense-or-hybrid.gguf> --backend hip --device 0 --no-dot4 --pp 64 --tg 64
  ./target/release/radian bench <dense.gguf> --backend vulkan --device 0 --pp 32 --tg 32
  ```
  *Note for hardware bring-up:* Confirm all 46 HIP kernels (including `dot4`, tiled/weight-reuse prefill GEMM, chunkwise WY DeltaNet, and DeepSeek MLA) compile cleanly under `/opt/rocm/bin/hipcc` for both `gfx1030` and `gfx1031`, verify `hip_graph_replay` and the 12 new Phase 2B HIP parity checks pass on both GPUs, and verify RADV hardware Vulkan parity + greedy output equivalence vs CPU/HIP.

### Ordered Next Priorities

1. **Phase 2B — Complete Phase 2 Core (implemented on `phase-2b`, pending `llmserver` sign-off):**
   - **Zero-Sync GPU DeltaNet & Hybrid HIP Graphs:** Implemented (`radian_deltanet_prep_gates_f32`, `radian_split_qkv_f32`, `radian_sigmoid_gate_axpy_f32`, removed host staging buffers from `HipHybridModel`, added full-model and segmented HIP Graph capture around MoE top-k).
   - **GPU Chunkwise WY Prefill & Batched Prefill GEMM:** Implemented (`radian_deltanet_chunk_wy_f32` with `C <= 64`, 32×32 LDS-tiled `F32`/`F16` GEMM, Wave32 8-token register-blocked `Q4_0`/`Q8_0`/`Q4_K` GEMM, wired into `HipDenseModel::prefill_tokens` and `HipHybridModel::prefill_tokens`). *Deferred:* RDNA 3/4 WMMA intrinsics (requires `gfx11`/`gfx12` hardware & `hipcc` due to changed operand widths between `gfx11` and `gfx12`).
   - **DeepSeek MLA Runner:** Implemented (`ModelConfig` MLA fields, GGUF parsing/schedule detection preserving DeepSeek-V1, compressed latent KV cache + matrix absorption in `HybridModel` and `HipHybridModel`, plus CPU oracle parity & rollback tests).
   - **Vulkan Compute Execution Runtime:** Implemented using dynamic `libvulkan.so.1` via `dlopen` (preserving zero external crates.io dependencies) with `SUBGROUP_SIZE`/`USE_FP16`/`USE_DOT4`/`USE_COOPMAT` specialization constants, `VulkanCommandGraph` replay, 12 strict-FP32 Tier 1–3 shaders, `VulkanDenseModel`, and `radian parity --backend vulkan`.

2. **Phase 3 — Strata 3-Tier Expert Caching, NVMe `io_uring`, MTP & Multi-GPU:**
   - **`.strx` 4KB Expert Packer (`radian-formats` + `radian pack`):** Convert GGUF routed experts into 4KB-aligned contiguous Wave32-repacked expert blobs with co-activation metadata.
   - **`radian-io`:** Linux `io_uring` + `O_DIRECT` async reader + pinned host RAM slab pool (`hipHostMalloc` / ReBAR-friendly staging).
   - **`radian-cache`:** Fixed-slot Tier 0 VRAM expert cache with W-TinyLFU eviction, dedicated HIP SDMA copy stream prefetching Layer $L+1$ during Layer $L$ compute, expert-centric prefill, and cold CPU SIMD overflow dispatch.
   - **MTP / Draft Speculative Decoding:** Wire Multi-Token Prediction heads into `HybridStateManager::checkpoint()` / `rollback()`.
   - **Multi-GPU (`DeviceGroup`):** Layer split and helper expert-cache GPU support across `gfx1030` + `gfx1031` on `llmserver`.

---

## Verification & Quality Standards

- **Golden Oracle Parity:** Every HIP and Vulkan kernel added in Phase 1+ must be tested against the CPU FP32 reference implementation across non-aligned tensor shapes, batch sizes, and edge cases (including DeltaNet checkpoint/rollback parity).
- **Formatting & Lints:** All Rust crates must pass `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace`.
- **Shader Validation:** Validate all compiled SPIR-V shaders with `spirv-val`, explicitly verifying that Tier 3 (`gfx803`) variants use no unsupported FP16/int8/coopmat capabilities.
- **No Uncommitted Model Artifacts:** Never commit `.gguf`, `.strx`, `.safetensors`, `.hsaco`, `.spv`, or `Cargo.lock` build artifacts into Git.
- **Honest Environment Reporting:** Explicitly distinguish what was verified locally (e.g., macOS / Linux CPU CI) vs. on physical AMD GPU hardware (`gfx` target, driver/ROCm/Mesa version).
