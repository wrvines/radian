# HIP/ROCm Kernels (Tier 1: RDNA 2 / RDNA 3 / RDNA 4)

All Tier 1 Wave32 HIP C++ compute kernels live in [`radian_kernels.hip`](radian_kernels.hip) and are embedded into `radian-backend-hip` via `include_str!`.

## Compilation & Dispatch Strategy

- At runtime, `radian-backend-hip` resolves the exact target GPU ISA (`gfx1030`, `gfx1031`, `gfx1100`, `gfx1200`, `gfx1201`, etc., or `RADIAN_HIP_ARCH` override) and compiles `radian_kernels.hip` once via `hipcc --genco --offload-arch=<gfx> -O3 -ffast-math` into `$XDG_CACHE_HOME/radian/hsaco/` (keyed by FNV-1a content+ISA hash).
- `libamdhip64.so` is loaded dynamically via `dlopen` (`crates/radian-backend-hip/src/ffi.rs`) and `.hsaco` code objects are loaded via `hipModuleLoad`.
- If a host has no ROCm runtime or a GPU lacks a supported `.hsaco`, Radian falls back cleanly to Vulkan/CPU with zero startup crashes.

## Implemented Kernels (46 Kernels in `radian_kernels.hip`)

- **Norms, Elementwise & Positional Embeddings:**
  - `radian_rmsnorm_f32`, `radian_rmsnorm_rows_f32` (batched prefill rows), `radian_head_rmsnorm_f32` (Qwen3 QK-Norm), `radian_gated_rmsnorm_f32` (DeltaNet gated RMSNorm), `radian_l2_norm_heads_f32`
  - `radian_add_f32`, `radian_axpy_f32` (MoE weighted accumulation), `radian_sigmoid_gate_axpy_f32` (GPU-side shared-expert sigmoid gate + accumulate), `radian_silu_mul_f32`
  - `radian_rope_f32`, `radian_rope_dyn_f32`, `radian_rope_strided_dyn_f32` (Llama interleaved + Qwen/NeoX split-half, plus strided decoupled RoPE for MLA)
- **Quantized & Floating-Point Wave32 Decode GEMV (4 rows/block, 128 threads):**
  - `radian_gemv_f32`, `radian_gemv_f16`, `radian_gemv_bf16`
  - `radian_gemv_q4_0`, `radian_gemv_q5_0`, `radian_gemv_q8_0`, `radian_gemv_q4_k`, `radian_gemv_q5_k`, `radian_gemv_q6_k`
  - **RDNA 2/3/4 `dot4` `Q8_1` Fast Path:** `radian_quantize_q8_1_f32`, `radian_gemv_q4_0_dot4`, `radian_gemv_q4_k_dot4` using `rad_dp4a` (`__builtin_amdgcn_sdot4` on `gfx103x`/`gfx906`, `__builtin_amdgcn_sudot4` on `gfx110x`/`gfx120x`, portable scalar fallback otherwise)
- **Batched Prefill GEMM (Tiled LDS / Weight-Reuse):**
  - `radian_gemm_f32`, `radian_gemm_f16` (32×32 LDS-tiled)
  - `radian_gemm_q4_0`, `radian_gemm_q8_0`, `radian_gemm_q4_k` (Wave32 8-token register-blocked weight-reuse)
  - *Note:* RDNA 3/4 WMMA intrinsics are deferred to a `gfx11`/`gfx12`-verified follow-up because ROCm changed WMMA vector operand widths between `gfx11` and `gfx12`.
- **Attention & KV Cache (Eager + HIP-Graph Dynamic-Position Variants):**
  - `radian_kv_store_f32`, `radian_kv_store_dyn_f32`
  - `radian_gqa_decode_f32`, `radian_gqa_decode_dyn_f32` (online-softmax Flash-style GQA decode in LDS)
- **DeepSeek MLA (Matrix-Absorbed Compressed Latent KV):**
  - `radian_mla_split_kv_a_f32` (split `kv_a_mqa` into `c_kv` + `k_pe`)
  - `radian_mla_kv_store_dyn_f32` (store `(c_kv, k_pe)` at dynamic HIP-Graph position)
  - `radian_mla_q_absorb_f32` (absorb `W_uk^T` into `q_nope`)
  - `radian_mla_decode_dyn_f32` (tiled latent-KV online-softmax decode, arbitrary `kv_lora_rank`)
- **Hybrid Gated DeltaNet & Sparse MoE:**
  - `radian_causal_conv1d_step_f32` (depthwise causal conv1d + rolling shift state + optional SiLU)
  - `radian_deltanet_prep_gates_f32`, `radian_split_qkv_f32` (zero-sync GPU decay/beta prep and `[q, k, v]` split)
  - `radian_deltanet_step_f32` (single-head), `radian_deltanet_multihead_step_f32` (LDS-cached `q`/`k` multi-head recurrent update)
  - `radian_transpose_thd_to_htd_f32`, `radian_transpose_htd_to_thd_f32`, `radian_deltanet_chunk_wy_f32` (chunkwise WY prefill, `C <= 64`, head-major)
  - `radian_moe_topk_f32` (single-block softmax/sigmoid top-k router up to 1024 experts)

## Planned Next Kernels (Phase 3 / Phase 4)

- **Phase 2B follow-up (requires `gfx11`/`gfx12` hardware):** RDNA 3/4 WMMA prefill GEMM variants.
- **Phase 3:** PagedAttention block-table GQA kernel (`radian_paged_gqa_decode_f32`), fused multi-expert grouped GEMM for expert-centric prefill.
- **Phase 4:** RDNA 4 native FP8 (E4M3/E5M2) WMMA & `MXFP4` decode/prefill kernels.
