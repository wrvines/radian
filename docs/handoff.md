# Radian — Engineering Handoff Guide (Phase 2B → Phase 3)

This document is the single-page handoff brief for continuing Radian development on `llmserver` or in a fresh agent session. Read [agent.md](../agent.md) alongside this guide for locked-in architectural invariants.

---

## 1. Repository & Branch State

- **Repository:** `https://github.com/wrvines/radian` (public)
- **Default branch (`main`):** Phase 2A complete (`db18fdd`), **9 workspace crates**, zero external crates.io dependencies, **27/27 tests passing** on GitHub Actions Linux CI. *(Note: Phase 2B code and docs live on `phase-2b`, not `main`.)*
- **Open Draft Pull Request #2 (`phase-2b`, impl commit `d3e11e6`):** [PR #2](https://github.com/wrvines/radian/pull/2) — *Phase 2B: zero-sync DeltaNet, WY prefill GEMM, DeepSeek MLA, and Vulkan runtime* (GitHub Actions CI `Format, Clippy, Test & Probe` green on `d3e11e6`, 25s). Still **9 workspace crates**, **zero external crates.io dependencies**, **34/34 tests passing** locally (including Mesa Lavapipe CPU software Vulkan); awaiting physical AMD GPU verification on `llmserver`.
- **Open Draft Pull Request #1 (`perf/skip-intermediate-prefill-logits` @ `c2e39b9`):** *Skip unused vocabulary projections during prompt prefill* (+233 / -72, CI green, 29/29 tests passing on `main`).
  - Left untouched by `phase-2b`. Note a small merge overlap with `Runner::prefill_tokens` in `crates/radian-cli/src/main.rs` when reconciling PR #1 after `llmserver` sign-off.
  - **Before merging PR #1:**
    1. Compare greedy/seeded predictions and timings on `gfx1030` (GPU 0) and `gfx1031` (GPU 1) using real dense and hybrid GGUFs (both eager and HIP Graph modes, including short-prompt graph capture).
    2. Recheck decode throughput on longer runs to verify the small CPU decode variance observed in the 64-token synthetic run.

### Active Workspace Inventory (9 Crates)

| Crate / Dir | Current Implementation |
| :--- | :--- |
| `crates/radian-core` | `DType`, quant specs, `AmdArch` / `HardwareTier` (`gfx1201`–`gfx803`), `MatrixCaps`, `ModelConfig` (incl. MLA LoRA/RoPE ranks & `num_mla_layers()`), `RadianError` |
| `crates/radian-hal` | `Backend`, `HalBuffer`, `DeviceGroup`, `PlacementPlan`, `MemoryTier`, `StreamKind`, Linux DRM/KFD/PCI/ReBAR/Infinity Cache/toolchain prober |
| `crates/radian-formats` | Zero-copy GGUF v2/v3 parser, hybrid/MLA `ModelConfig` & Resident Spine / Routed Expert footprint analyzer (preserving DeepSeek-V1), GPT-2 + SentencePiece BPE tokenizer, Wave32 SoA repacker (`Q4_0`, `Q8_0`) |
| `crates/radian-state` | Unified Checkpointed Hybrid State Manager: PagedAttention CoW KV blocks (also storing compressed MLA `(c_kv, k_pe)` latents) + Gated DeltaNet / `conv1d` recurrent state slabs + bit-exact checkpoint/rollback ring |
| `crates/radian-backend-cpu` | Golden FP32 & multi-threaded quantized compute (`F32`, `F16`, `BF16`, `Q4_0`, `Q5_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`), `matmul_quant`, `Q8_1` activation quant, GQA, causal `conv1d`, L2-norm, gated RMSNorm, Gated DeltaNet gate prep / single-step / chunkwise WY prefill ($C=64$), strided RoPE, absorbed & decompressed MLA decode, `sigmoid_gate_axpy`, MoE top-$k$ router |
| `crates/radian-backend-hip` | Dynamic `libamdhip64.so` FFI (`dlopen`), per-`gfx` `.hsaco` compiler/cache (`hipcc --genco`), RAII `HipBuffer`, HIP Graph capture/replay, 46 Wave32 kernels (incl. RDNA 2/3/4 `dot4` `Q8_1` GEMV, tiled/weight-reuse prefill GEMM, zero-sync DeltaNet prep/split + chunkwise WY prefill, DeepSeek MLA absorbed decode, MoE router) |
| `crates/radian-backend-vulkan` | Dynamic `libvulkan.so.1` FFI (`dlopen`, zero crates.io deps), `VulkanContext` / `VulkanBuffer` / `VulkanCommandGraph` replay with `SUBGROUP_SIZE`/`USE_FP16`/`USE_DOT4`/`USE_COOPMAT` specialization constants, 12 Tier 1–3 strict-FP32 GLSL 450 shaders + `glslc`/`spirv-val` verifier |
| `crates/radian-models` | `DenseModel`, `HipDenseModel` (`dot4` + HIP Graph + chunked prefill), `VulkanDenseModel` (command-graph replay), `HybridModel` (Standard MoE + Hybrid DeltaNet-MoE + DeepSeek MLA), `HipHybridModel` (zero-sync DeltaNet, DeepSeek MLA, full/segmented HIP Graphs, chunked prefill), deterministic `Sampler` |
| `crates/radian-cli` | `probe`, `inspect` (incl. MLA info), `run`, `bench` (`--backend auto\|hip\|vulkan\|cpu`, `prefill_tokens`), `parity --backend hip\|vulkan`, `verify-shaders` (plus Phase 3–4 stubs `pack`, `serve`) |
| `kernels/hip/radian_kernels.hip` | 46 Wave32 HIP C++ kernels compiled natively per GPU ISA (29 Phase 1–2A + 17 Phase 2B) |
| `kernels/vulkan/*.comp` | 12 strict-FP32 Tier 1–3 GLSL shaders (`gemv_f32`, `gemv_q4_0`, `gemv_q8_0`, `gemv_q4_k`, `silu_mul`, `add`, `rmsnorm`, `rope`, `kv_store`, `gqa_decode`, `deltanet_step`, `moe_axpy`) |

---

## 2. Reference Hardware (`llmserver`)

Verified live via `radian probe`:

- **Host:** Ubuntu Linux `x86_64`, 16 logical CPUs, `io_uring=yes`
- **GPU 0 (`gfx1030`, PCI `0x73a5`):** RDNA 2 Navi 21 — 80 CUs, 15.98 GiB VRAM, 128 MiB Infinity Cache, PCIe 4.0 x16, ReBAR/SAM enabled (`/dev/dri/card0`)
- **GPU 1 (`gfx1031`, PCI `0x73df`):** RDNA 2 Navi 22 — 40 CUs, 11.98 GiB VRAM, 96 MiB Infinity Cache, PCIe 4.0 x16, ReBAR/SAM enabled (`/dev/dri/card1`)
- **Toolchains:** Upstream ROCm (`/opt/rocm/bin/hipcc`, `/opt/rocm/lib/libamdhip64.so`) + Vulkan (`/usr/bin/glslc` `shaderc 2026.3-1`, `libvulkan.so.1`). **Do not** install Ubuntu `apt install hipcc` alongside `/opt/rocm`.
- **Native `gfx1031` guarantee:** `radian-backend-hip` matches `hipDeviceGetPCIBusId` to sysfs DRM nodes and compiles per-`gfx` `.hsaco` modules—never require `HSA_OVERRIDE_GFX_VERSION`.

---

## 3. Honest Verification Matrix

| Check | Status | Environment |
| :--- | :--- | :--- |
| `cargo fmt --all -- --check` | **PASS** | CPU-only Ubuntu 24.04 VM (`devbox`, 4 vCPUs) |
| `cargo clippy --workspace --all-targets -- -D warnings` | **PASS** | CPU-only Ubuntu 24.04 VM (`devbox`) |
| `cargo test --workspace` (`34/34`, incl. MLA rollback + Lavapipe Wave32/64 tests) | **PASS** | CPU-only Ubuntu 24.04 VM (`devbox`) + Mesa Lavapipe (CPU software Vulkan) |
| `radian verify-shaders` (`12/12` `spirv-val=ok`) | **PASS** | `devbox` (`glslc` 2023.8, `spirv-tools` 2025.1~rc1) |
| `radian parity --backend vulkan --device 0` (`11/11`, `cosine_sim=1.0000000`) | **PASS** | `devbox` Mesa Lavapipe (`llvmpipe` LLVM 20.1.2 — **CPU software Vulkan, not RADV**) |
| `clang++ -std=c++17 -fsyntax-only -Wall -Wextra` on `radian_kernels.hip` | **PASS** | `devbox` against stub HIP headers (**syntax only — NOT `hipcc`**) |
| GitHub Actions CI (`Format, Clippy, Test & Probe`) on Draft PR #2 (`d3e11e6`) | **PASS** | GitHub Actions Linux CI (25s) |
| `radian probe` (GPU 0 `gfx1030` + GPU 1 `gfx1031`, ReBAR, Infinity Cache, toolchains) | **PASS** | Physical `llmserver` (Phase 2A) |
| `radian parity --backend hip --device 0` & `--device 1` (46 kernels incl. `dot4`, GEMM, WY, MLA, Graph) | **PENDING** | Run on `llmserver` |
| `radian parity --backend vulkan --device 0` (RADV hardware) | **PENDING** | Run on `llmserver` |
| Real GGUF `run` / `bench` (Dense + Hybrid DeltaNet-MoE + MLA; `--no-graph`, `--no-dot4`, `--backend vulkan`, PR #1) | **PENDING** | Run on `llmserver` |

---

## 4. Immediate Bring-Up Commands on `llmserver`

Run these on `llmserver` to sign off Phase 2B on real RDNA 2 silicon:

```bash
cd ~/radian
git fetch origin && git checkout phase-2b
cargo test --workspace
cargo build --release -p radian-cli

# 1. Verify all 46 HIP Wave32 kernels (incl. dot4, GEMM, WY DeltaNet, MLA, HIP Graph) on BOTH GPUs:
./target/release/radian parity --backend hip --device 0
./target/release/radian parity --backend hip --device 1

# 2. Verify all 12 Tier 1-3 Vulkan GLSL shaders via glslc / spirv-val and RADV parity:
./target/release/radian verify-shaders
./target/release/radian parity --backend vulkan --device 0

# 3. Inspect and benchmark a real Dense, Hybrid DeltaNet-MoE, or MLA GGUF:
./target/release/radian inspect /path/to/model.gguf --tokenize "Hello from Radian!"
./target/release/radian bench /path/to/model.gguf --backend hip --device 0 --pp 64 --tg 64
./target/release/radian bench /path/to/model.gguf --backend hip --device 0 --no-graph --pp 64 --tg 64
./target/release/radian bench /path/to/model.gguf --backend hip --device 0 --no-dot4 --pp 64 --tg 64
./target/release/radian bench /path/to/dense.gguf --backend vulkan --device 0 --pp 32 --tg 32
```

**Watch items during first GPU run:**
- Confirm all 46 kernels (especially `radian_gemv_q4_0_dot4`, `radian_gemv_q4_k_dot4`, `radian_gemm_*`, `radian_deltanet_chunk_wy_f32`, and `radian_mla_*`) compile cleanly under `/opt/rocm/bin/hipcc` for both `gfx1030` and `gfx1031`.
- Confirm `hip_graph_replay` and the 12 new Phase 2B HIP parity checks pass on both devices.
- Confirm RADV hardware Vulkan parity matches CPU oracle (and compare greedy `radian run` tokens between `--backend cpu`, `--backend hip`, `--backend hip --no-graph`, and `--backend vulkan`).
- Optionally test Draft PR #1 (`git fetch origin && git checkout perf/skip-intermediate-prefill-logits`) on `gfx1030`/`gfx1031` to check off its before-merge criteria.

---

## 5. Ordered Next Priorities (Phase 2B Sign-Off → Phase 3)

1. **Hardware Sign-Off & PR Reconciliation:** Run the `llmserver` checks above on `phase-2b`, fix any ROCm `hipcc`/RADV issues surfaced on real `gfx1030`/`gfx1031` hardware, record baseline tok/s numbers, and merge `phase-2b` (plus reconcile Draft PR #1).
2. **Phase 2B — Complete Phase 2 Core (implemented on `phase-2b`):**
   - **Zero-Sync GPU DeltaNet & Hybrid HIP Graphs:** Done (`radian_deltanet_prep_gates_f32`, `radian_split_qkv_f32`, `radian_sigmoid_gate_axpy_f32`, removed host staging buffers in `HipHybridModel`, full-model and segmented HIP Graphs around MoE top-k).
   - **GPU Chunkwise WY Prefill & Batched Prefill GEMM:** Done (`radian_deltanet_chunk_wy_f32` $C \le 64$, 32×32 LDS-tiled `F32`/`F16` GEMM, Wave32 8-token `Q4_0`/`Q8_0`/`Q4_K` GEMM, wired into `prefill_tokens`). *Deferred:* RDNA 3/4 WMMA intrinsics (requires `gfx11`/`gfx12` hardware due to changed operand widths between `gfx11` and `gfx12`).
   - **DeepSeek MLA Runner:** Done (`attn_q_a`/`attn_q_b` or direct `attn_q`, `attn_kv_a_mqa`, `attn_kv_a_norm`, `attn_kv_b`, decoupled RoPE, compressed latent KV cache + matrix absorption in `HybridModel` and `HipHybridModel`).
   - **Vulkan Compute Execution Runtime:** Done via dynamic `libvulkan.so.1` (`dlopen`, preserving zero crates.io dependencies) with `SUBGROUP_SIZE`/`USE_FP16`/`USE_DOT4`/`USE_COOPMAT` specialization constants, `VulkanCommandGraph` replay, 12 strict-FP32 Tier 1–3 shaders, and `VulkanDenseModel`.
3. **Phase 3 — Strata 3-Tier Expert Caching, NVMe `io_uring`, MTP & Multi-GPU:**
   - `.strx` 4KB-aligned Wave32-repacked expert packer (`radian-formats` + `radian pack`) with co-activation metadata.
   - `radian-io` (Linux `io_uring` + `O_DIRECT` async reader + pinned host RAM / ReBAR staging slabs).
   - `radian-cache` (fixed-slot Tier 0 VRAM expert cache with W-TinyLFU eviction, dedicated HIP SDMA copy stream prefetching Layer $L+1$ during Layer $L$ compute, expert-centric prefill, and cold CPU SIMD overflow dispatch).
   - Native MTP / draft speculative decoding wired into `HybridStateManager::checkpoint()` / `rollback()`.
   - Multi-GPU `DeviceGroup` across `gfx1030` (16 GiB primary) + `gfx1031` (12 GiB layer split / Tier 0.5 helper expert cache).
4. **Phase 4 — Production Serving, RDNA 4 FP8 & C-ABI:**
   - Continuous batching + radix prefix caching (KV blocks + DeltaNet state snapshots), RDNA 4 FP8/MXFP4 WMMA kernels, Axum OpenAI HTTP server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/slots`), and `radian-capi`.
