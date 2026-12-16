# HIP/ROCm Kernels (Tier 1: RDNA 2 / RDNA 3 / RDNA 4)

HIP C++ kernels live here starting in Phase 1.

## Compilation Strategy

- Kernels are compiled offline or via `build.rs` with `hipcc --genco` into per-target `.hsaco` code objects (`gfx1030`, `gfx1031`, `gfx1032`, `gfx1100`, `gfx1101`, `gfx1102`, `gfx1200`, `gfx1201`).
- `radian-backend-hip` dynamically loads `libamdhip64.so` at runtime (`dlopen`) and dispatches the matching `.hsaco` via `hipModuleLoadData`.
- If a host has no ROCm runtime or a GPU lacks a matching `.hsaco`, `radian-hal` routes execution cleanly to Vulkan or CPU without crashing.

## Planned Modules

- `common/` — Wave32 intrinsics, SGPR scalar scale loaders, WMMA (`gfx11`/`gfx12`), `dot4` (`gfx103`).
- `gemv_quant.hip` — Decode `Q4_0`/`Q4_K`/`Q6_K`/`Q8_0`/`MXFP4`/`FP8` GEMV with fused bias/SiLU/gate.
- `gemm_wmma.hip` — Prefill WMMA and Infinity Cache–swizzled GEMM.
- `flash_attn.hip` — PagedAttention / FlashAttention + DeepSeek MLA + QSA sparse attention.
- `deltanet.hip` — Fused single-step decode (LDS-resident state) & chunkwise WY prefill Gated DeltaNet.
- `moe_fused.hip` — Top-k router, shared + routed expert dispatch, scatter-add.
