# Vulkan Compute Shaders (Tier 1–3 Universal Path: RDNA 1–4, Vega/GCN 5, Polaris/GCN 4)

GLSL 450 compute shaders live here and are embedded into `radian-backend-vulkan` (`crates/radian-backend-vulkan/src/lib.rs`), compiled to SPIR-V (`vulkan1.1`) via `glslc` / `shaderc`, and validated with `spirv-val`.

## Implemented Tier 1–3 Shaders (12 Strict FP32-Safe Shaders)

- [`gemv_f32.comp`](gemv_f32.comp) — FP32 matrix-vector multiply.
- [`gemv_q4_0.comp`](gemv_q4_0.comp) — `Q4_0` dequantize-on-the-fly GEMV using 32-bit storage-buffer loads.
- [`gemv_q8_0.comp`](gemv_q8_0.comp) — `Q8_0` dequantize-on-the-fly GEMV using 32-bit storage-buffer loads.
- [`gemv_q4_k.comp`](gemv_q4_k.comp) — `Q4_K` dequantize-on-the-fly GEMV using 32-bit storage-buffer loads.
- [`silu_mul.comp`](silu_mul.comp) — Fused SwiGLU (`silu(gate) * up`).
- [`add.comp`](add.comp) — Elementwise residual add (`dst += rhs`).
- [`rmsnorm.comp`](rmsnorm.comp) — Per-row/per-head RMSNorm with FP32 workgroup reduction.
- [`rope.comp`](rope.comp) — Dynamic-position RoPE (Llama interleaved + NeoX split-half, reading `step_params`).
- [`kv_store.comp`](kv_store.comp) — Dynamic-position KV cache append (reading `step_params`).
- [`gqa_decode.comp`](gqa_decode.comp) — Online-softmax GQA decode (reading dynamic `seq_len` from `step_params`).
- [`deltanet_step.comp`](deltanet_step.comp) — Multi-head single-step Gated DeltaNet recurrent update.
- [`moe_axpy.comp`](moe_axpy.comp) — Weighted MoE expert accumulation (`dst += alpha * src`).

Run compilation/`spirv-val` verification and CPU-oracle parity via:

```bash
cargo run --release -p radian-cli -- verify-shaders
cargo run --release -p radian-cli -- parity --backend vulkan --device 0
```

## Runtime & Specialization Constants

`crates/radian-backend-vulkan/` loads `libvulkan.so.1` dynamically via `dlopen` (zero external crates.io dependencies, mirroring `radian-backend-hip` and keeping CPU-only/non-Linux hosts crash-free). It provides `VulkanContext` (device enumeration, pipeline cache, immediate dispatch), `VulkanBuffer` (4-byte-rounded allocations for 32-bit unpack shaders, preferring `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`), and `VulkanCommandGraph` (pre-recorded reusable command-buffer replay with automatic compute-to-compute memory barriers and dynamic `step_params` uniform updates). `VulkanDenseModel` in `crates/radian-models/` runs Dense models end-to-end (`F32`, `Q4_0`, `Q8_0`, `Q4_K`).

Every shader uses `local_size_x_id = 0` so one shader family covers Wave32 and Wave64 AMD architectures via `VulkanSpecialization`:

- `SUBGROUP_SIZE` — `32` (RDNA 1–4) or `64` (Vega / Polaris).
- `USE_FP16` — `1` on RDNA 1–4 & Vega, `0` on Polaris (`gfx803`).
- `USE_DOT4` — `1` on RDNA 1–4 & Vega 20 (`gfx906`), `0` on Vega 10 (`gfx900`) & Polaris (`gfx803`).
- `USE_COOPMAT` — `1` when `VK_KHR_cooperative_matrix` is advertised by the driver (RADV RDNA 3/4).

## Tier 3 (`gfx803`) Guarantee

All Tier 3 variants must validate cleanly with `spirv-val` using strict FP32 accumulation and 32-bit storage-buffer unpacking—requiring zero optional FP16/int8/cooperative-matrix extensions (enforced in `radian-backend-vulkan`'s unit tests).

## Next Up (Phase 3)

- Add `Q5_0`/`Q5_K`/`Q6_K`/`F16`/`BF16` GEMV shaders, tiled prefill GEMM, and Hybrid DeltaNet/MoE/MLA Vulkan model runner (`VulkanHybridModel`), plus opt-in `USE_FP16`/`USE_DOT4`/`USE_COOPMAT` Tier 1–2 shader variants.
