# Agent Guide: Radian (AMD-Specialized LLM Inference Engine)

## Purpose and Current Stage

Radian is a high-performance LLM inference engine specialized for **AMD GPUs**—targeting **RDNA 2, RDNA 3, and RDNA 4** at peak performance while maintaining clean, first-class support for **RDNA 1, Vega (GCN 5), and Polaris (GCN 4)**.

The engine is written in **Rust** for the host runtime (scheduler, memory tiering, `io_uring` I/O, GGUF/`.strx` loaders, HTTP server, C-ABI) paired with hand-tuned **HIP C++** (`hipcc`) and **Vulkan GLSL → SPIR-V** (`glslc`/`shaderc`) compute kernels via thin FFI.

**Primary model focus:** **Hybrid Linear-Attention + Sparse MoE** architectures (interleaved Gated DeltaNet + periodic Full/Sparse Attention + fine-grained MoE + shared experts + MTP, e.g., Qwen3-Next, Qwen4-35B-A3B, Qwen3.8-Flash-Next, Inkling 2 Mini), alongside **Dense Transformers** (Llama 3, Qwen 2.5/3, Mistral), **Standard MoE** (Qwen3-MoE, Mixtral), and **DeepSeek-style MoE** (MLA + MTP).

**Current Milestone:** **Phase 2A complete** (Phases 0, 1A–1C, and 2A landed on `main`).
- **Completed:** `radian-core`, `radian-hal`, `radian-formats` (GGUF v2/v3 zero-copy reader, BPE tokenizer, Wave32 repacker), `radian-backend-cpu` (FP32/quantized golden oracle + causal `conv1d`, L2-norm, gated RMSNorm, chunkwise WY DeltaNet prefill, MoE top-k router), `radian-state` (Unified Checkpointed Hybrid State Manager with PagedAttention CoW KV blocks + Gated DeltaNet/Conv1D slabs + bit-exact rollback ring), `radian-backend-hip` (dynamic `libamdhip64.so` + per-`gfx` `.hsaco` compiler/cache + 29 Wave32 HIP kernels including RDNA 2/3/4 `dot4` `Q8_1` GEMV, multi-head Gated DeltaNet, MoE router, and HIP Graph capture/replay), `radian-backend-vulkan` (5 Tier 1–3 strict-FP32 GLSL shaders + `glslc`/`spirv-val` verifier), `radian-models` (`DenseModel`, `HipDenseModel` with `dot4` + HIP Graph capture, `HybridModel`, `HipHybridModel`), and `radian-cli` (`probe`, `inspect`, `run`, `bench`, `parity`, `verify-shaders`).
- **Next Stage:** **Phase 2B → Phase 3** (see [docs/handoff.md](docs/handoff.md) and [Handoff to Next Stage](#handoff-to-next-stage-phase-2b--phase-3) below).
- **Open Draft PR:** **PR #1** (`perf/skip-intermediate-prefill-logits`, CI green, 29/29 tests) skips unused final norm & vocab projections on intermediate prefill tokens (+29.1% CPU prefill); ready for `gfx1030`/`gfx1031` hardware verification before merging.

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
- `crates/radian-formats/` — Zero-copy GGUF v2/v3 reader + Resident Spine / Routed Expert footprint analyzer, BPE tokenizer, Wave32 Q4_0/Q8_0 repacker (`.strx` packer planned in Phase 3).
- `crates/radian-backend-cpu/` — Golden FP32 reference + multi-threaded quantized matvec (`F32`, `F16`, `BF16`, `Q4_0`, `Q5_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`), GQA decode, causal `conv1d`, L2-norm, gated RMSNorm, Gated DeltaNet single-step & chunkwise WY prefill, MoE top-k router, `Q8_1` block quantization.
- `crates/radian-state/` — Unified Checkpointed Hybrid State Manager: `KvBlockPool` (PagedAttention CoW refcounting), `DeltaNetLayerSlab`, and `HybridStateManager` with bounded checkpoint ring and bit-exact rollback.
- `crates/radian-backend-hip/` — Dynamic `libamdhip64.so` loader (`ffi.rs`), per-`gfx` `hipcc --genco` compiler/cache (`compiler.rs`), compute stream + RAII `HipGraphHandle` capture/replay + 29 kernel dispatch wrappers (`runtime.rs`).
- `crates/radian-backend-vulkan/` — Tier 1–3 GLSL → SPIR-V compiler/validator (`glslc` + `spirv-val`) for 5 shaders (ash compute execution runtime planned in Phase 2B).
- `crates/radian-models/` — Explicit model runners: `DenseModel`, `HipDenseModel` (`dot4` + HIP Graph decode), `HybridModel` (Standard MoE + Hybrid DeltaNet-MoE backed by `radian-state`), `HipHybridModel` (in-VRAM MoE + DeltaNet GPU runner), and `Sampler`.
- `crates/radian-cli/` — Main binary (`probe`, `inspect`, `run`, `bench`, `parity`, `verify-shaders`; stubs for Phase 3 `pack` and Phase 4 `serve`).

Kernel & doc directories:
- `kernels/hip/radian_kernels.hip` — 29 hand-tuned Wave32 HIP C++ kernels compiled per `gfx` ISA into `.hsaco`.
- `kernels/vulkan/*.comp` — 5 strict-FP32 Tier 1–3 GLSL 450 compute shaders (`gemv_f32`, `gemv_q4_0`, `silu_mul`, `deltanet_step`, `moe_axpy`).
- `docs/architecture.md` — Complete design specification and phased roadmap.
- `docs/handoff.md` — Single-page Phase 2A → 2B handoff guide, verification matrix, and PR #1 bring-up checklist.

---

## Handoff to Next Stage (Phase 2B → Phase 3)

### Current Verification Status (Honest Split)
- **Verified on Linux `x86_64` CPU CI VM (no physical AMD GPU, `hipcc`, or `glslc`):**
  - `cargo fmt --all -- --check` — pass
  - `cargo clippy --workspace --all-targets -- -D warnings` — pass
  - `cargo test --workspace` — **27/27 tests pass** (Paged KV CoW, WY chunkwise prefill vs sequential oracle across non-aligned lengths, Hybrid 3:1 DeltaNet+MoE bit-exact checkpoint/rollback parity, embedded HIP symbol checks, Tier 3 Vulkan shader invariant checks)
  - `radian probe`, `radian probe --json`, `radian --help` — pass
- **Needs Hardware Verification on `llmserver` (`gfx1030` GPU 0 & `gfx1031` GPU 1):**
  ```bash
  git pull origin main
  cargo build --release -p radian-cli
  ./target/release/radian probe
  ./target/release/radian parity --device 0
  ./target/release/radian parity --device 1
  ./target/release/radian verify-shaders
  ./target/release/radian bench <dense-or-moe.gguf> --backend hip --device 0 --pp 32 --tg 64
  ./target/release/radian bench <dense-or-moe.gguf> --backend hip --device 0 --no-graph --pp 32 --tg 64
  ./target/release/radian bench <dense-or-moe.gguf> --backend hip --device 0 --no-dot4 --pp 32 --tg 64
  ```
  *Note for hardware bring-up:* Check `radian_gemv_q4_0_dot4` and `radian_gemv_q4_k_dot4` compilation under `llmserver`'s ROCm `hipcc` for `gfx1030`/`gfx1031` (`__builtin_amdgcn_sdot4`) and verify `hip_graph_replay` passes on both GPUs.

### Ordered Next Priorities

1. **Phase 2B — Complete Phase 2 Core:**
   - **GPU DeltaNet Zero-Sync Path:** In `crates/radian-models/src/hip_hybrid.rs`, eliminate the temporary host downloads inside `GpuMixer::GatedDeltaNet` (decay/beta scalar computation and `[q, k, v]` split) by adding two tiny HIP kernels (`radian_deltanet_prep_gates_f32` and `radian_split_qkv_f32` or offset views), plus GPU-side shared-expert sigmoid gate and HIP Graph capture for `HipHybridModel` DeltaNet layers.
   - **GPU Chunkwise WY Prefill & Batched Prefill GEMM:** Add HIP chunkwise WY prefill (`C = 64`) for Gated DeltaNet layers and tiled/WMMA prefill GEMM so long prompts don't run token-by-token GEMV.
   - **DeepSeek MLA Runner:** Implement `MlaAttention` compressed latent KV projection (`attn_q_a`, `attn_q_b`, `attn_kv_a_mqa`, `attn_kv_b`, decoupled RoPE) in `HybridModel` and `HipHybridModel` with CPU oracle parity tests.
   - **Vulkan Compute Execution Runtime:** Add `ash` runtime dispatch in `crates/radian-backend-vulkan/` (buffer alloc, pipeline creation with `SUBGROUP_SIZE`/`USE_FP16`/`USE_DOT4` specialization constants, command buffer capture) so Tier 2/3 GPUs (`gfx101x`, `gfx90x`, `gfx803`) execute end-to-end.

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
