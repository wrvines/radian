# Vulkan Compute Shaders (Tier 1–3 Universal Path: RDNA 1–4, Vega/GCN 5, Polaris/GCN 4)

GLSL compute shaders live here starting in Phase 1 and compile to SPIR-V via `glslc` / `shaderc`.

## Specialization Constants

Every shader uses specialization constants so one source covers Wave32 and Wave64 AMD architectures cleanly:

- `SUBGROUP_SIZE` — `32` (RDNA 1–4) or `64` (Vega / Polaris).
- `USE_FP16` — `1` on RDNA 1–4 & Vega, `0` on Polaris (`gfx803`).
- `USE_DOT4` — `1` on RDNA 1–4 & Vega 20 (`gfx906`), `0` on Vega 10 (`gfx900`) & Polaris (`gfx803`).
- `USE_COOPMAT` — `1` when `VK_KHR_cooperative_matrix` is advertised by the driver (RADV RDNA 3/4).

## Tier 3 (`gfx803`) Guarantee

All Tier 3 variants must validate cleanly with `spirv-val` using strict FP32 accumulation and 32-bit storage-buffer unpacking—requiring zero optional FP16/int8 arithmetic extensions.
