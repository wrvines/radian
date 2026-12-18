# Radian — Engineering Handoff Guide (Phase 2A → Phase 2B)

This document is the single-page handoff brief for continuing Radian development on `llmserver` or in a fresh agent session. Read [agent.md](../agent.md) alongside this guide for locked-in architectural invariants.

---

## 1. Repository & Branch State

- **Repository:** `https://github.com/wrvines/radian` (public)
- **Default branch (`main`):** Phase 2A complete (`f1ef33d` + this handoff doc), **9 workspace crates**, zero external crates.io dependencies, **27/27 tests passing** on GitHub Actions Linux CI.
- **Open Draft Pull Request:**
  - **PR #1 (`perf/skip-intermediate-prefill-logits` @ `c2e39b9`):** *Skip unused vocabulary projections during prompt prefill* (+233 / -72, CI green, 29/29 tests passing).
  - Advances KV cache and recurrent state on intermediate prompt tokens without running final RMSNorm, `lm_head` projection, or GPU logits download (measured **+29.1% CPU prefill** on 64-token prompts).
  - **Before merging PR #1:**
    1. Compare greedy/seeded predictions and timings on `gfx1030` (GPU 0) and `gfx1031` (GPU 1) using real dense and hybrid GGUFs (both eager and HIP Graph modes, including short-prompt graph capture).
    2. Recheck decode throughput on longer runs to verify the small CPU decode variance observed in the 64-token synthetic run.

### Active Workspace Inventory (9 Crates)

| Crate / Dir | Current Implementation |
| :--- | :--- |
| `crates/radian-core` | `DType`, quant specs, `AmdArch` / `HardwareTier` (`gfx1201`–`gfx803`), `MatrixCaps`, `ModelConfig`, `RadianError` |
| `crates/radian-hal` | `Backend`, `HalBuffer`, `DeviceGroup`, `PlacementPlan`, `MemoryTier`, `StreamKind`, Linux DRM/KFD/PCI/ReBAR/Infinity Cache/toolchain prober |
| `crates/radian-formats` | Zero-copy GGUF v2/v3 parser, hybrid `ModelConfig` & Resident Spine / Routed Expert footprint analyzer, GPT-2 + SentencePiece BPE tokenizer, Wave32 SoA repacker (`Q4_0`, `Q8_0`) |
| `crates/radian-state` | Unified Checkpointed Hybrid State Manager: PagedAttention CoW KV blocks + Gated DeltaNet / `conv1d` recurrent state slabs + bit-exact checkpoint/rollback ring |
| `crates/radian-backend-cpu` | Golden FP32 & multi-threaded quantized compute (`F32`, `F16`, `BF16`, `Q4_0`, `Q5_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`), `Q8_1` activation quant, GQA, causal `conv1d`, L2-norm, gated RMSNorm, chunkwise WY DeltaNet prefill ($C=64$), MoE top-$k$ router |
| `crates/radian-backend-hip` | Dynamic `libamdhip64.so` FFI (`dlopen`), per-`gfx` `.hsaco` compiler/cache (`hipcc --genco`), RAII `HipBuffer`, HIP Graph capture/replay, 29 Wave32 kernels including RDNA 2/3/4 `dot4` (`sdot4`/`sudot4`) `Q8_1` GEMV, multi-head Gated DeltaNet, `conv1d`, gated RMSNorm, MoE router |
| `crates/radian-backend-vulkan` | 5 Tier 1–3 strict-FP32 GLSL 450 shaders + `glslc`/`spirv-val` compiler/verifier (execution runtime scheduled for Phase 2B) |
| `crates/radian-models` | `DenseModel`, `HipDenseModel` (`dot4` + HIP Graph capture), `HybridModel`, `HipHybridModel` (Standard MoE + Hybrid DeltaNet-MoE), deterministic `Sampler` |
| `crates/radian-cli` | `probe`, `inspect`, `run`, `bench`, `parity`, `verify-shaders` (plus Phase 3–4 stubs `pack`, `serve`) |
| `kernels/hip/radian_kernels.hip` | 29 Wave32 HIP C++ kernels compiled natively per GPU ISA |
| `kernels/vulkan/*.comp` | 5 strict-FP32 Tier 1–3 GLSL shaders (`gemv_f32`, `gemv_q4_0`, `silu_mul`, `deltanet_step`, `moe_axpy`) |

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
| `cargo fmt --all -- --check` | **PASS** | GitHub Actions Linux CI |
| `cargo clippy --workspace --all-targets -- -D warnings` | **PASS** | GitHub Actions Linux CI |
| `cargo test --workspace` (`main`: 27/27; PR #1: 29/29) | **PASS** | GitHub Actions Linux CI |
| `radian probe` (GPU 0 `gfx1030` + GPU 1 `gfx1031`, ReBAR, Infinity Cache, toolchains) | **PASS** | Physical `llmserver` |
| `radian parity --device 0` & `--device 1` (incl. `dot4`, DeltaNet, MoE router, HIP Graph replay) | **PENDING** | Run on `llmserver` |
| `radian verify-shaders` (`glslc` + `spirv-val` across all 5 Tier 1–3 shaders) | **PENDING** | Run on `llmserver` |
| Real GGUF `run` / `bench` (Dense + Hybrid DeltaNet-MoE; `--no-graph`, `--no-dot4`, PR #1) | **PENDING** | Run on `llmserver` |

---

## 4. Immediate Bring-Up Commands on `llmserver`

Run these first to sign off Phase 2A on real RDNA 2 silicon:

```bash
cd ~/radian
git pull origin main
cargo test --workspace
cargo build --release -p radian-cli

# 1. Verify all 29 HIP Wave32 kernels + dot4 + HIP Graph replay on BOTH GPUs:
./target/release/radian parity --device 0
./target/release/radian parity --device 1

# 2. Verify all 5 Tier 1-3 Vulkan GLSL shaders via glslc / spirv-val:
./target/release/radian verify-shaders

# 3. Inspect and benchmark a real Dense or Hybrid DeltaNet-MoE GGUF:
./target/release/radian inspect /path/to/model.gguf --tokenize "Hello from Radian!"
./target/release/radian bench /path/to/model.gguf --backend hip --device 0 --pp 32 --tg 64
./target/release/radian bench /path/to/model.gguf --backend hip --device 0 --no-graph --pp 32 --tg 64
./target/release/radian bench /path/to/model.gguf --backend hip --device 0 --no-dot4 --pp 32 --tg 64
```

**Watch items during first GPU run:**
- Confirm `radian_gemv_q4_0_dot4` and `radian_gemv_q4_k_dot4` compile cleanly under `/opt/rocm/bin/hipcc` for both `gfx1030` and `gfx1031` (`__builtin_amdgcn_sdot4`).
- Confirm `hip_graph_replay` passes parity on both devices.
- Optionally test Draft PR #1 (`git fetch origin && git checkout perf/skip-intermediate-prefill-logits`) on `gfx1030`/`gfx1031` to check off its before-merge criteria.

---

## 5. Ordered Next Priorities (Phase 2B → Phase 3)

1. **Hardware Sign-Off & PR #1 Merge:** Run the `llmserver` checks above, fix any ROCm `hipcc`/runtime issues surfaced on real `gfx1030`/`gfx1031` hardware, record baseline tok/s numbers, and merge PR #1 once validated.
2. **Phase 2B — Complete Phase 2 Core:**
   - **Zero-Sync GPU DeltaNet & Hybrid HIP Graphs:** Eliminate temporary host downloads inside `HipHybridModel` (`GpuMixer::GatedDeltaNet` decay/beta prep and `[q, k, v]` split) with small HIP kernels (`radian_deltanet_prep_gates_f32`, `radian_split_qkv_f32`), move the shared-expert sigmoid gate to GPU, and capture full HIP Graphs for hybrid DeltaNet layers.
   - **GPU Chunkwise WY Prefill & Batched Prefill GEMM:** Port chunkwise WY DeltaNet prefill ($C = 64$) to HIP and add tiled / WMMA prefill GEMM so long prompts saturate compute instead of running token-by-token GEMV.
   - **DeepSeek MLA Runner:** Implement `MlaAttention` (`attn_q_a`, `attn_q_b`, `attn_kv_a_mqa`, `attn_kv_b`, decoupled RoPE) in `HybridModel` and `HipHybridModel` with CPU oracle parity tests.
   - **Vulkan Compute Execution Runtime:** Wire `ash` (or dynamic `libvulkan.so.1`) compute dispatch in `radian-backend-vulkan` with `SUBGROUP_SIZE`/`USE_FP16`/`USE_DOT4` specialization constants and command-buffer replay for Tier 2 (RDNA 1, Vega) and Tier 3 (Polaris `gfx803`).
3. **Phase 3 — Strata 3-Tier Expert Caching, NVMe `io_uring`, MTP & Multi-GPU:**
   - `.strx` 4KB-aligned Wave32-repacked expert packer (`radian-formats` + `radian pack`) with co-activation metadata.
   - `radian-io` (Linux `io_uring` + `O_DIRECT` async reader + pinned host RAM / ReBAR staging slabs).
   - `radian-cache` (fixed-slot Tier 0 VRAM expert cache with W-TinyLFU eviction, dedicated HIP SDMA copy stream prefetching Layer $L+1$ during Layer $L$ compute, expert-centric prefill, and cold CPU SIMD overflow dispatch).
   - Native MTP / draft speculative decoding wired into `HybridStateManager::checkpoint()` / `rollback()`.
   - Multi-GPU `DeviceGroup` across `gfx1030` (16 GiB primary) + `gfx1031` (12 GiB layer split / Tier 0.5 helper expert cache).
4. **Phase 4 — Production Serving, RDNA 4 FP8 & C-ABI:**
   - Continuous batching + radix prefix caching (KV blocks + DeltaNet state snapshots), RDNA 4 FP8/MXFP4 WMMA kernels, Axum OpenAI HTTP server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/slots`), and `radian-capi`.
