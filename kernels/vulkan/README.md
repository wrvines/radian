# Vulkan Compute Shaders (Tier 1–3 Universal Path: RDNA 1–4, Vega/GCN 5, Polaris/GCN 4)

GLSL 450 compute shaders live here and are embedded into `radian-backend-vulkan` (`crates/radian-backend-vulkan/src/lib.rs`), compiled to SPIR-V (`vulkan1.1`) via `glslc` / `shaderc`, and validated with `spirv-val`.

## Implemented Tier 1–3 Shaders (Strict FP32-Safe)

- [`gemv_f32.comp`](gemv_f32.comp) — FP32 matrix-vector multiply.
- [`gemv_q4_0.comp`](gemv_q4_0.comp) — `Q4_0` dequantize-on-the-fly GEMV using 32-bit storage-buffer loads.
- [`silu_mul.comp`](silu_mul.comp) — Fused SwiGLU (`silu(gate) * up`).
- [`deltanet_step.comp`](deltanet_step.comp) — Multi-head single-step Gated DeltaNet recurrent update.
- [`moe_axpy.comp`](moe_axpy.comp) — Weighted MoE expert accumulation (`dst += alpha * src`).

Run compilation and `spirv-val` verification via:

```bash
cargo run --release -p radian-cli -- verify-shaders
```

## Specialization Constants & Tiering

Every shader uses `local_size_x_id = 0` (and planned Tier 1–2 optimized variants will use specialization constants) so one shader family covers Wave32 and Wave64 AMD architectures cleanly:

- `SUBGROUP_SIZE` — `32` (RDNA 1–4) or `64` (Vega / Polaris).
- `USE_FP16` — `1` on RDNA 1–4 & Vega, `0` on Polaris (`gfx803`).
- `USE_DOT4` — `1` on RDNA 1–4 & Vega 20 (`gfx906`), `0` on Vega 10 (`gfx900`) & Polaris (`gfx803`).
- `USE_COOPMAT` — `1` when `VK_KHR_cooperative_matrix` is advertised by the driver (RADV RDNA 3/4).

## Tier 3 (`gfx803`) Guarantee

All Tier 3 variants must validate cleanly with `spirv-val` using strict FP32 accumulation and 32-bit storage-buffer unpacking—requiring zero optional FP16/int8/cooperative-matrix extensions (enforced in `radian-backend-vulkan`'s unit tests).

## Next Up (Phase 2B)

- Add `ash` Vulkan Compute execution runtime in `crates/radian-backend-vulkan/` (device selection, buffer allocation, pipeline/descriptor cache, pre-recorded command buffer decode capture) plus `Q4_K`/`Q6_K`/`Q8_0`, `rmsnorm`, `rope`, and `gqa_decode` shaders.
