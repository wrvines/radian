# Agent Guide: Radian (AMD-Specialized LLM Inference Engine)

## Purpose and Current Stage

Radian is a high-performance LLM inference engine specialized for **AMD GPUs**—targeting **RDNA 2, RDNA 3, and RDNA 4** at peak performance while maintaining clean, first-class support for **RDNA 1, Vega (GCN 5), and Polaris (GCN 4)**.

The engine is written in **Rust** for the host runtime (scheduler, memory tiering, `io_uring` I/O, GGUF/`.strx` loaders, HTTP server, C-ABI) paired with hand-tuned **HIP C++** (`hipcc`) and **Vulkan GLSL → SPIR-V** (`glslc`/`shaderc`) compute kernels via thin FFI.

**Primary model focus:** **Hybrid Linear-Attention + Sparse MoE** architectures (interleaved Gated DeltaNet + periodic Full/Sparse Attention + fine-grained MoE + shared experts + MTP, e.g., Qwen3-Next, Qwen4-35B-A3B, Qwen3.8-Flash-Next, Inkling 2 Mini), alongside **Dense Transformers** (Llama 3, Qwen 2.5/3, Mistral), **Standard MoE** (Qwen3-MoE, Mixtral), and **DeepSeek-style MoE** (MLA + MTP).

**Current Milestone:** Phase 2A complete — `radian-state` (Unified Checkpointed Hybrid State Manager with PagedAttention CoW KV blocks + Gated DeltaNet/Conv1D slabs + bit-exact rollback ring), Phase 2 CPU oracle ops (causal `conv1d`, L2-norm, gated RMSNorm, chunkwise WY DeltaNet prefill, MoE top-k router), Phase 2 HIP kernels (RDNA 2/3/4 `dot4` `Q8_1` GEMV, multi-head Gated DeltaNet, causal `conv1d`, gated RMSNorm, MoE top-k router, dynamic-pos HIP Graph capture/replay), Vulkan Tier 1–3 DeltaNet/MoE shaders, `HybridModel` / `HipHybridModel` runners, and CLI/parity integration. Next up: **Phase 2B / Phase 3** (`llmserver` `gfx1030`/`gfx1031` hardware parity & benchmark validation, DeepSeek MLA runner, `.strx` 4KB expert packer, and Strata 3-tier `io_uring` expert cache).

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
   - **Dynamic HIP Loading:** Load `libamdhip64.so` dynamically at runtime (`dlopen`) and dispatch per-architecture `.hsaco` code objects via `hipModuleLoadData`. Never link `libamdhip64` in a way that crashes startup on Vulkan-only, legacy GCN, or macOS hosts, and never allow `hipErrorInvalidDeviceFunction` crashes when a GPU lacks a compiled `.hsaco`—route cleanly to Vulkan instead.

2. **Explicit Layer/Op Runtime + Decode Graph Capture:**
   - Do **not** introduce a heavyweight general compute-graph compiler (`ggml`-style DAG). Keep execution explicit per `ModelArch` calling `Backend` HAL primitives so fused Gated DeltaNet, MoE routing, and Strata tiering remain transparent and optimizable.
   - Eliminate CPU launch overhead during decode via **HIP Graph capture** (`hipStreamBeginCapture`) and **pre-recorded Vulkan command buffers** with device-mapped uniform metadata updates.

3. **AMD-Specific Kernel Rules:**
   - Respect wavefront widths explicitly: **Wave32** on RDNA 1–4, **Wave64** on Vega/GCN. Never hardcode NVIDIA Warp-32 assumptions into shared Vulkan shaders—use SPIR-V specialization constants (`SUBGROUP_SIZE`, `USE_FP16`, `USE_DOT4`, `USE_COOPMAT`).
   - Exploit AMD's **scalar unit (SGPRs / `s_load`)** for shared quantization block scales/mins, router indices, and loop invariants to minimize VGPR pressure and preserve occupancy.
   - Size GEMM/GEMV tile-walk orders for each GPU's **Infinity Cache (L3)** / L2 size and keep per-head Gated DeltaNet recurrent states in **LDS (64–128 KB/WGP)** where possible.

4. **Hybrid Linear-Attention State Correctness:**
   - Softmax/Sparse/MLA attention layers use **PagedAttention KV blocks**.
   - Gated DeltaNet / SSM layers use fixed-size per-slot recurrent state slabs ($S \in \mathbb{R}^{H \times d_k \times d_v}$ + `conv1d` ring buffers).
   - **Checkpointing is mandatory:** Never assume recurrent state can be rolled back by token truncation. Any prefix caching or speculative decoding (MTP / draft) implementation must checkpoint and restore `(S_t, conv_buf)` snapshots cleanly on rejection or prefix fork.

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

- `crates/radian-core/` — Fundamental types (`DType`, quant geometry, `AmdArch`, `HardwareTier`, `ModelConfig`, `RadianError`). Keep dependency-light.
- `crates/radian-hal/` — Backend/device/buffer/stream/graph traits, `DeviceGroup`, and Linux DRM/KFD hardware prober.
- `crates/radian-cli/` — Main binary (`radian probe`, and upcoming `run`, `serve`, `bench`, `pack`).
- `kernels/hip/` — Hand-tuned HIP C++ kernels compiled per `gfx` target into `.hsaco` modules (Phase 1+).
- `kernels/vulkan/` — GLSL compute shaders compiled to SPIR-V via `glslc` (Phase 1+).
- `docs/architecture.md` — Detailed design spec and phased roadmap.

---

## Verification & Quality Standards

- **Golden Oracle Parity:** Every HIP and Vulkan kernel added in Phase 1+ must be tested against the CPU FP32 reference implementation across non-aligned tensor shapes, batch sizes, and edge cases (including DeltaNet checkpoint/rollback parity).
- **Formatting & Lints:** All Rust crates must pass `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, and `cargo test --workspace`.
- **Shader Validation:** Validate all compiled SPIR-V shaders with `spirv-val`, explicitly verifying that Tier 3 (`gfx803`) variants use no unsupported FP16/int8/coopmat capabilities.
- **No Uncommitted Model Artifacts:** Never commit `.gguf`, `.strx`, `.safetensors`, `.hsaco`, or `.spv` build artifacts into Git.
- **Honest Environment Reporting:** Explicitly distinguish what was verified locally (e.g., macOS / Linux CPU CI) vs. on physical AMD GPU hardware (`gfx` target, driver/ROCm/Mesa version).
