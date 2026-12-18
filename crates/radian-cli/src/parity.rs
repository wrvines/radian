use radian_backend_cpu::ops::{
    axpy_inplace, causal_conv1d_step, deltanet_multihead_chunk_prefill_ref,
    deltanet_multihead_step_ref, deltanet_prep_gates, deltanet_step_ref, gated_rmsnorm,
    gqa_attention_decode, l2_norm_heads_inplace, matmul_quant, matvec_quant, mla_attention_decode,
    mla_q_absorb, moe_router_topk, rmsnorm, rope_inplace, rope_strided_inplace, sigmoid_gate_axpy,
    silu_mul_inplace, MoeRoutingMode,
};
use radian_backend_hip::{deltanet_chunk_prefill_workspace_elems, HipContext};
use radian_backend_vulkan::VulkanContext;
use radian_core::Result;
use radian_formats::GgmlType;

#[derive(Debug, Clone)]
pub struct ParityCheck {
    pub name: &'static str,
    pub max_abs_err: f32,
    pub cosine_sim: f64,
    pub passed: bool,
}

/// Run numerical parity checks comparing every HIP Wave32 kernel against the CPU FP32 oracle.
pub fn run_hip_parity(device_id: usize) -> Result<(String, String, Vec<ParityCheck>)> {
    let ctx = HipContext::new(device_id)?;
    let mut results = Vec::new();

    // 1. RMSNorm
    {
        let n = 2048;
        let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.017 - 0.5).sin()).collect();
        let w: Vec<f32> = (0..n)
            .map(|i| 0.8 + 0.4 * ((i as f32) * 0.011).cos())
            .collect();
        let mut cpu_out = vec![0.0_f32; n];
        rmsnorm(&mut cpu_out, &x, &w, 1e-5)?;

        let d_x = ctx.upload_f32(&x)?;
        let d_w = ctx.upload_f32(&w)?;
        let d_out = ctx.alloc_f32(n)?;
        ctx.rmsnorm(&d_out, &d_x, &d_w, n, 1e-5)?;
        ctx.sync()?;
        let mut gpu_out = vec![0.0_f32; n];
        d_out.download_f32(&mut gpu_out)?;
        results.push(compare("rmsnorm_f32", &cpu_out, &gpu_out, 1e-4, 0.99999));
    }

    // 2. RoPE (Llama interleaved + Qwen/NeoX split-half)
    for (label, neox) in [("rope_interleaved", false), ("rope_neox", true)] {
        let heads = 16;
        let hd = 128;
        let orig: Vec<f32> = (0..(heads * hd))
            .map(|i| ((i as f32) * 0.023).sin())
            .collect();
        let mut cpu_v = orig.clone();
        rope_inplace(&mut cpu_v, heads, hd, 17, 1_000_000.0, neox)?;

        let d_v = ctx.upload_f32(&orig)?;
        ctx.rope_inplace(&d_v, heads, hd, 17, 1_000_000.0, neox)?;
        ctx.sync()?;
        let mut gpu_v = vec![0.0_f32; heads * hd];
        d_v.download_f32(&mut gpu_v)?;
        results.push(compare(label, &cpu_v, &gpu_v, 1e-4, 0.99999));
    }

    // 3. Fused SwiGLU
    {
        let n = 4096;
        let gate: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.013).sin() * 2.0).collect();
        let up: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.019).cos() * 1.5).collect();
        let mut cpu_g = gate.clone();
        silu_mul_inplace(&mut cpu_g, &up)?;

        let d_g = ctx.upload_f32(&gate)?;
        let d_u = ctx.upload_f32(&up)?;
        ctx.silu_mul_inplace(&d_g, &d_u, n)?;
        ctx.sync()?;
        let mut gpu_g = vec![0.0_f32; n];
        d_g.download_f32(&mut gpu_g)?;
        results.push(compare("silu_mul_f32", &cpu_g, &gpu_g, 1e-4, 0.99999));
    }

    // 4. GEMV across F32 + quantized formats (Q4_0, Q8_0, Q4_K, Q5_K, Q6_K) + RDNA dot4 (Q8_1)
    {
        let rows = 128;
        let cols = 512;
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i as f32) * 0.031 - 1.0).sin())
            .collect();
        let d_x = ctx.upload_f32(&x)?;
        let d_x_q8 = ctx.alloc_q8_1(cols)?;
        ctx.quantize_q8_1(&d_x_q8, &d_x, cols)?;
        let d_out = ctx.alloc_f32(rows)?;

        let formats = [
            ("gemv_f32", GgmlType::F32),
            ("gemv_q4_0", GgmlType::Q4_0),
            ("gemv_q8_0", GgmlType::Q8_0),
            ("gemv_q4_k", GgmlType::Q4K),
            ("gemv_q5_k", GgmlType::Q5K),
            ("gemv_q6_k", GgmlType::Q6K),
        ];

        for (label, ty) in formats {
            let raw = synth_quant_matrix(ty, rows, cols);
            let mut cpu_out = vec![0.0_f32; rows];
            matvec_quant(&mut cpu_out, &raw, ty, rows, cols, &x, 1)?;

            let d_w = ctx.upload_bytes(&raw)?;
            ctx.gemv_quant(&d_out, &d_w, ty, rows, cols, &d_x)?;
            ctx.sync()?;
            let mut gpu_out = vec![0.0_f32; rows];
            d_out.download_f32(&mut gpu_out)?;
            results.push(compare(label, &cpu_out, &gpu_out, 5e-2, 0.9999));

            if matches!(ty, GgmlType::Q4_0 | GgmlType::Q4K) {
                let dot4_label = if ty == GgmlType::Q4_0 {
                    "gemv_q4_0_dot4"
                } else {
                    "gemv_q4_k_dot4"
                };
                ctx.gemv_dot4_offset(&d_out, &d_w, 0, ty, rows, cols, &d_x_q8)?;
                ctx.sync()?;
                let mut dot4_out = vec![0.0_f32; rows];
                d_out.download_f32(&mut dot4_out)?;
                // Q8_1 activation quantization introduces ~0.5% relative error (cosine > 0.999).
                // Use a scale-aware bound so high-magnitude Q4_K outputs are checked relatively.
                results.push(compare_with_rel(
                    dot4_label, &cpu_out, &dot4_out, 5e-2, 1e-2, 0.999,
                ));
            }
        }
    }

    // 5. Flash-style Online-Softmax GQA Decode
    {
        let seq_len = 37;
        let q_heads = 16;
        let kv_heads = 2;
        let hd = 128;
        let q: Vec<f32> = (0..(q_heads * hd))
            .map(|i| ((i as f32) * 0.029).sin() * 0.5)
            .collect();
        let k_cache: Vec<f32> = (0..(seq_len * kv_heads * hd))
            .map(|i| ((i as f32) * 0.017).cos() * 0.5)
            .collect();
        let v_cache: Vec<f32> = (0..(seq_len * kv_heads * hd))
            .map(|i| ((i as f32) * 0.023).sin() * 0.5)
            .collect();

        let mut cpu_out = vec![0.0_f32; q_heads * hd];
        gqa_attention_decode(
            &mut cpu_out,
            &q,
            &k_cache,
            &v_cache,
            seq_len,
            q_heads,
            kv_heads,
            hd,
        )?;

        let d_q = ctx.upload_f32(&q)?;
        let d_kc = ctx.upload_f32(&k_cache)?;
        let d_vc = ctx.upload_f32(&v_cache)?;
        let d_out = ctx.alloc_f32(q_heads * hd)?;
        ctx.gqa_decode(&d_out, &d_q, &d_kc, &d_vc, seq_len, q_heads, kv_heads, hd)?;
        ctx.sync()?;
        let mut gpu_out = vec![0.0_f32; q_heads * hd];
        d_out.download_f32(&mut gpu_out)?;
        results.push(compare("gqa_decode_f32", &cpu_out, &gpu_out, 1e-4, 0.99999));
    }

    // 6. Fused Single-Step Gated DeltaNet (single head)
    {
        let dk = 128;
        let dv = 128;
        let state_init: Vec<f32> = (0..(dk * dv))
            .map(|i| ((i as f32) * 0.011).sin() * 0.1)
            .collect();
        let q: Vec<f32> = (0..dk).map(|i| ((i as f32) * 0.07).cos() * 0.2).collect();
        let k: Vec<f32> = (0..dk).map(|i| ((i as f32) * 0.05).sin() * 0.2).collect();
        let v: Vec<f32> = (0..dv).map(|i| ((i as f32) * 0.03).cos() * 0.5).collect();

        let mut cpu_state = state_init.clone();
        let mut cpu_out = vec![0.0_f32; dv];
        deltanet_step_ref(&mut cpu_state, &mut cpu_out, &q, &k, &v, 0.92, 0.35)?;

        let d_state = ctx.upload_f32(&state_init)?;
        let d_out = ctx.alloc_f32(dv)?;
        let d_q = ctx.upload_f32(&q)?;
        let d_k = ctx.upload_f32(&k)?;
        let d_v = ctx.upload_f32(&v)?;
        ctx.deltanet_step(&d_state, &d_out, &d_q, &d_k, &d_v, dk, dv, 0.92, 0.35)?;
        ctx.sync()?;

        let mut gpu_out = vec![0.0_f32; dv];
        let mut gpu_state = vec![0.0_f32; dk * dv];
        d_out.download_f32(&mut gpu_out)?;
        d_state.download_f32(&mut gpu_state)?;

        results.push(compare(
            "deltanet_step_out",
            &cpu_out,
            &gpu_out,
            1e-4,
            0.99999,
        ));
        results.push(compare(
            "deltanet_step_state",
            &cpu_state,
            &gpu_state,
            1e-4,
            0.99999,
        ));
    }

    // 7. Phase 2: Causal Conv1D + SiLU
    {
        let ch = 384;
        let k = 4;
        let state_init: Vec<f32> = (0..(ch * (k - 1)))
            .map(|i| ((i as f32) * 0.019).sin() * 0.4)
            .collect();
        let x: Vec<f32> = (0..ch).map(|i| ((i as f32) * 0.037).cos()).collect();
        let w: Vec<f32> = (0..(ch * k))
            .map(|i| ((i as f32) * 0.023).sin() * 0.5)
            .collect();
        let mut cpu_state = state_init.clone();
        let mut cpu_out = vec![0.0_f32; ch];
        causal_conv1d_step(&mut cpu_out, &mut cpu_state, &x, &w, None, ch, k, true)?;

        let d_state = ctx.upload_f32(&state_init)?;
        let d_x = ctx.upload_f32(&x)?;
        let d_w = ctx.upload_f32(&w)?;
        let d_out = ctx.alloc_f32(ch)?;
        ctx.causal_conv1d_step(&d_out, &d_state, &d_x, &d_w, None, ch, k, true)?;
        ctx.sync()?;
        let mut gpu_out = vec![0.0_f32; ch];
        let mut gpu_state = vec![0.0_f32; ch * (k - 1)];
        d_out.download_f32(&mut gpu_out)?;
        d_state.download_f32(&mut gpu_state)?;
        results.push(compare(
            "causal_conv1d_out",
            &cpu_out,
            &gpu_out,
            1e-4,
            0.99999,
        ));
        results.push(compare(
            "causal_conv1d_state",
            &cpu_state,
            &gpu_state,
            1e-6,
            0.999999,
        ));
    }

    // 8. Phase 2: Multi-Head Gated DeltaNet + L2-Norm + Gated RMSNorm
    {
        let heads = 8;
        let dk = 64;
        let dv = 64;
        let state_init: Vec<f32> = (0..(heads * dk * dv))
            .map(|i| ((i as f32) * 0.013).sin() * 0.1)
            .collect();
        let mut q: Vec<f32> = (0..(heads * dk))
            .map(|i| ((i as f32) * 0.041).cos())
            .collect();
        let mut k: Vec<f32> = (0..(heads * dk))
            .map(|i| ((i as f32) * 0.053).sin())
            .collect();
        let v: Vec<f32> = (0..(heads * dv))
            .map(|i| ((i as f32) * 0.029).cos() * 0.5)
            .collect();
        let z: Vec<f32> = (0..(heads * dv))
            .map(|i| ((i as f32) * 0.017).sin() * 1.2)
            .collect();
        let norm_w: Vec<f32> = (0..dv)
            .map(|i| 0.9 + 0.2 * ((i as f32) * 0.07).cos())
            .collect();
        let decays: Vec<f32> = (0..heads).map(|h| 0.8 + 0.02 * (h as f32)).collect();
        let betas: Vec<f32> = (0..heads).map(|h| 0.2 + 0.05 * (h as f32)).collect();

        let d_q = ctx.upload_f32(&q)?;
        let d_k = ctx.upload_f32(&k)?;
        let q_scale = 1.0_f32 / (dk as f32).sqrt();
        l2_norm_heads_inplace(&mut q, heads, dk, 1e-6, q_scale)?;
        l2_norm_heads_inplace(&mut k, heads, dk, 1e-6, 1.0)?;
        ctx.l2_norm_heads(&d_q, heads, dk, 1e-6, q_scale)?;
        ctx.l2_norm_heads(&d_k, heads, dk, 1e-6, 1.0)?;

        let mut cpu_state = state_init.clone();
        let mut cpu_out = vec![0.0_f32; heads * dv];
        deltanet_multihead_step_ref(
            &mut cpu_state,
            &mut cpu_out,
            &q,
            &k,
            &v,
            &decays,
            &betas,
            heads,
            dk,
            dv,
        )?;
        let mut cpu_gated = vec![0.0_f32; heads * dv];
        gated_rmsnorm(&mut cpu_gated, &cpu_out, &z, &norm_w, heads, dv, 1e-5)?;

        let d_state = ctx.upload_f32(&state_init)?;
        let d_v = ctx.upload_f32(&v)?;
        let d_z = ctx.upload_f32(&z)?;
        let d_nw = ctx.upload_f32(&norm_w)?;
        let d_dec = ctx.upload_f32(&decays)?;
        let d_beta = ctx.upload_f32(&betas)?;
        let d_out = ctx.alloc_f32(heads * dv)?;
        let d_gated = ctx.alloc_f32(heads * dv)?;

        ctx.deltanet_multihead_step(
            &d_state, &d_out, &d_q, &d_k, &d_v, &d_dec, &d_beta, heads, dk, dv,
        )?;
        ctx.gated_rmsnorm(&d_gated, &d_out, &d_z, &d_nw, heads, dv, 1e-5, true)?;
        ctx.sync()?;

        let mut gpu_gated = vec![0.0_f32; heads * dv];
        let mut gpu_state = vec![0.0_f32; heads * dk * dv];
        d_gated.download_f32(&mut gpu_gated)?;
        d_state.download_f32(&mut gpu_state)?;

        results.push(compare(
            "deltanet_mh_gated",
            &cpu_gated,
            &gpu_gated,
            1e-4,
            0.99999,
        ));
        results.push(compare(
            "deltanet_mh_state",
            &cpu_state,
            &gpu_state,
            1e-4,
            0.99999,
        ));
    }

    // 9. Phase 2: MoE Top-K Router (128 experts, top-8 softmax + renorm)
    {
        let n_exp = 128;
        let top_k = 8;
        let logits: Vec<f32> = (0..n_exp)
            .map(|i| ((i as f32) * 0.37).sin() * 3.0 + ((i as f32) * 0.11).cos())
            .collect();
        let cpu_routed = moe_router_topk(&logits, top_k, MoeRoutingMode::Softmax, true)?;
        let cpu_weights: Vec<f32> = cpu_routed.iter().map(|r| r.weight).collect();

        let d_logits = ctx.upload_f32(&logits)?;
        let d_idx = ctx.alloc_i32(top_k)?;
        let d_w = ctx.alloc_f32(top_k)?;
        ctx.moe_topk(&d_idx, &d_w, &d_logits, n_exp, top_k, false, true)?;
        ctx.sync()?;

        let mut gpu_idx = vec![0_i32; top_k];
        let mut gpu_w = vec![0.0_f32; top_k];
        d_idx.download_i32(&mut gpu_idx)?;
        d_w.download_f32(&mut gpu_w)?;

        let idx_match = cpu_routed
            .iter()
            .zip(gpu_idx.iter())
            .all(|(c, &g)| c.expert_idx == g as usize);
        let mut chk = compare("moe_topk_router", &cpu_weights, &gpu_w, 1e-4, 0.99999);
        chk.passed = chk.passed && idx_match;
        results.push(chk);
    }

    // 10. Phase 2: HIP Graph Capture & Dynamic-Position Replay
    if ctx.supports_graph_capture() {
        let heads = 8;
        let hd = 64;
        let n = heads * hd;
        let orig: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.027).sin()).collect();
        let d_v = ctx.upload_f32(&orig)?;
        let d_step = ctx.upload_i32(&[0, 1])?;

        let graph = ctx
            .capture_graph(|| ctx.rope_inplace_dyn(&d_v, heads, hd, &d_step, 1_000_000.0, true))?;

        // Replay graph at pos=19 without recapturing!
        let mut cpu_v = orig.clone();
        rope_inplace(&mut cpu_v, heads, hd, 19, 1_000_000.0, true)?;

        ctx.upload_f32_async(&d_v, &orig)?;
        ctx.upload_i32_async(&d_step, &[19, 20])?;
        ctx.launch_graph(&graph)?;
        ctx.sync()?;

        let mut gpu_v = vec![0.0_f32; n];
        d_v.download_f32(&mut gpu_v)?;
        results.push(compare("hip_graph_replay", &cpu_v, &gpu_v, 1e-4, 0.99999));
    }

    // 11. Phase 2B: Zero-Sync DeltaNet Gate Prep + QKV Split + Shared-Expert Sigmoid Gate
    {
        let heads = 17;
        let mut alpha_raw: Vec<f32> = (0..heads).map(|i| (i as f32) * 0.4 - 2.0).collect();
        alpha_raw[0] = 25.0;
        alpha_raw[heads - 1] = -25.0;
        let beta_raw: Vec<f32> = (0..heads).map(|i| (i as f32) * 0.3 - 1.5).collect();
        let a_log: Vec<f32> = (0..heads).map(|i| -1.0 + (i as f32) * 0.05).collect();
        let dt_bias: Vec<f32> = (0..heads).map(|i| ((i as f32) * 0.2).sin() * 0.3).collect();
        let mut cpu_dec = vec![0.0_f32; heads];
        let mut cpu_beta = vec![0.0_f32; heads];
        deltanet_prep_gates(
            &mut cpu_dec,
            &mut cpu_beta,
            &alpha_raw,
            &beta_raw,
            &a_log,
            &dt_bias,
        )?;
        let d_alpha = ctx.upload_f32(&alpha_raw)?;
        let d_beta_raw = ctx.upload_f32(&beta_raw)?;
        let d_a_log = ctx.upload_f32(&a_log)?;
        let d_dt_bias = ctx.upload_f32(&dt_bias)?;
        let d_dec = ctx.alloc_f32(heads)?;
        let d_beta = ctx.alloc_f32(heads)?;
        ctx.deltanet_prep_gates(
            &d_dec,
            &d_beta,
            &d_alpha,
            &d_beta_raw,
            &d_a_log,
            &d_dt_bias,
            heads,
        )?;
        ctx.sync()?;
        let mut gpu_dec = vec![0.0_f32; heads];
        let mut gpu_beta = vec![0.0_f32; heads];
        d_dec.download_f32(&mut gpu_dec)?;
        d_beta.download_f32(&mut gpu_beta)?;
        results.push(compare("dn_prep_decays", &cpu_dec, &gpu_dec, 1e-4, 0.99999));
        results.push(compare(
            "dn_prep_betas",
            &cpu_beta,
            &gpu_beta,
            1e-4,
            0.99999,
        ));

        let qk_dim = 97;
        let v_dim = 71;
        let qkv: Vec<f32> = (0..(2 * qk_dim + v_dim))
            .map(|i| (i as f32) * 0.1 - 5.0)
            .collect();
        let d_qkv = ctx.upload_f32(&qkv)?;
        let d_q = ctx.alloc_f32(qk_dim)?;
        let d_k = ctx.alloc_f32(qk_dim)?;
        let d_v = ctx.alloc_f32(v_dim)?;
        ctx.split_qkv(&d_q, &d_k, &d_v, &d_qkv, qk_dim, v_dim)?;
        ctx.sync()?;
        let mut g_q = vec![0.0_f32; qk_dim];
        let mut g_k = vec![0.0_f32; qk_dim];
        let mut g_v = vec![0.0_f32; v_dim];
        d_q.download_f32(&mut g_q)?;
        d_k.download_f32(&mut g_k)?;
        d_v.download_f32(&mut g_v)?;
        let mut merged = Vec::with_capacity(qkv.len());
        merged.extend_from_slice(&g_q);
        merged.extend_from_slice(&g_k);
        merged.extend_from_slice(&g_v);
        results.push(compare("split_qkv_f32", &qkv, &merged, 1e-6, 0.999999));

        let n = 257;
        let mut cpu_dst: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.03).sin()).collect();
        let src: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.07).cos()).collect();
        let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.05).sin() * 0.2).collect();
        let gw: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.11).cos() * 0.2).collect();
        let d_dst = ctx.upload_f32(&cpu_dst)?;
        let d_src = ctx.upload_f32(&src)?;
        let d_x = ctx.upload_f32(&x)?;
        let d_gw = ctx.upload_f32(&gw)?;
        sigmoid_gate_axpy(&mut cpu_dst, &src, &x, &gw)?;
        ctx.sigmoid_gate_axpy(&d_dst, &d_src, &d_x, &d_gw, n)?;
        ctx.sync()?;
        let mut gpu_dst = vec![0.0_f32; n];
        d_dst.download_f32(&mut gpu_dst)?;
        results.push(compare(
            "sigmoid_gate_axpy",
            &cpu_dst,
            &gpu_dst,
            1e-4,
            0.99999,
        ));
    }

    // 12. Phase 2B: Batched Prefill GEMM (F32, Q4_0, Q8_0, Q4_K) on non-aligned shapes
    {
        for (label, ty, m, n_tok, k) in [
            ("gemm_f32", GgmlType::F32, 53_usize, 19_usize, 71_usize),
            ("gemm_q4_0", GgmlType::Q4_0, 37, 13, 256),
            ("gemm_q8_0", GgmlType::Q8_0, 37, 13, 256),
            ("gemm_q4_k", GgmlType::Q4K, 29, 11, 512),
        ] {
            let raw = synth_quant_matrix(ty, m, k);
            let x: Vec<f32> = (0..(n_tok * k))
                .map(|i| ((i as f32) * 0.023 - 0.4).sin())
                .collect();
            let mut cpu_out = vec![0.0_f32; n_tok * m];
            matmul_quant(&mut cpu_out, &raw, ty, m, n_tok, k, &x, 1)?;
            let d_w = ctx.upload_bytes(&raw)?;
            let d_x = ctx.upload_f32(&x)?;
            let d_out = ctx.alloc_f32(n_tok * m)?;
            ctx.gemm_quant(&d_out, &d_w, ty, m, n_tok, k, &d_x)?;
            ctx.sync()?;
            let mut gpu_out = vec![0.0_f32; n_tok * m];
            d_out.download_f32(&mut gpu_out)?;
            results.push(compare(label, &cpu_out, &gpu_out, 5e-2, 0.9999));
        }
    }

    // 13. Phase 2B: Multi-Head Chunkwise WY DeltaNet Prefill (crosses C=64 boundary)
    {
        let heads = 4;
        let seq_len = 75;
        let dk = 32;
        let dv = 48;
        let init_state: Vec<f32> = (0..(heads * dk * dv))
            .map(|i| ((i as f32) * 0.017).sin() * 0.1)
            .collect();
        let mut q: Vec<f32> = (0..(heads * seq_len * dk))
            .map(|i| ((i as f32) * 0.051).cos())
            .collect();
        let mut k: Vec<f32> = (0..(heads * seq_len * dk))
            .map(|i| ((i as f32) * 0.037).sin())
            .collect();
        l2_norm_heads_inplace(&mut q, heads * seq_len, dk, 1e-6, 1.0 / (dk as f32).sqrt())?;
        l2_norm_heads_inplace(&mut k, heads * seq_len, dk, 1e-6, 1.0)?;
        let v: Vec<f32> = (0..(heads * seq_len * dv))
            .map(|i| ((i as f32) * 0.029).cos() * 0.5)
            .collect();
        let decays: Vec<f32> = (0..(heads * seq_len))
            .map(|i| {
                if i % seq_len == 19 {
                    0.0
                } else {
                    0.8 + 0.15 * ((i as f32) * 0.13).sin()
                }
            })
            .collect();
        let betas: Vec<f32> = (0..(heads * seq_len))
            .map(|i| 0.25 + 0.4 * ((i as f32) * 0.09).cos().abs())
            .collect();

        let mut cpu_state = init_state.clone();
        let mut cpu_out = vec![0.0_f32; heads * seq_len * dv];
        deltanet_multihead_chunk_prefill_ref(
            &mut cpu_state,
            &mut cpu_out,
            &q,
            &k,
            &v,
            &decays,
            &betas,
            heads,
            seq_len,
            dk,
            dv,
            64,
        )?;

        let d_state = ctx.upload_f32(&init_state)?;
        let d_q = ctx.upload_f32(&q)?;
        let d_k = ctx.upload_f32(&k)?;
        let d_v = ctx.upload_f32(&v)?;
        let d_dec = ctx.upload_f32(&decays)?;
        let d_beta = ctx.upload_f32(&betas)?;
        let d_out = ctx.alloc_f32(heads * seq_len * dv)?;
        let d_ws = ctx.alloc_f32(deltanet_chunk_prefill_workspace_elems(heads, dk, dv, 64))?;
        ctx.deltanet_chunk_prefill(
            &d_state, &d_out, &d_q, &d_k, &d_v, &d_dec, &d_beta, &d_ws, heads, seq_len, dk, dv, 64,
        )?;
        ctx.sync()?;
        let mut gpu_out = vec![0.0_f32; heads * seq_len * dv];
        let mut gpu_state = vec![0.0_f32; heads * dk * dv];
        d_out.download_f32(&mut gpu_out)?;
        d_state.download_f32(&mut gpu_state)?;
        results.push(compare(
            "deltanet_wy_out",
            &cpu_out,
            &gpu_out,
            5e-4,
            0.99999,
        ));
        results.push(compare(
            "deltanet_wy_state",
            &cpu_state,
            &gpu_state,
            5e-4,
            0.99999,
        ));
    }

    // 14. Phase 2B: DeepSeek MLA (strided RoPE + Q absorb + absorbed latent decode)
    {
        let heads = 4;
        let d_nope = 24;
        let d_rope = 16;
        let d_v = 20;
        let kv_rank = 64;
        let seq_len = 23;
        let scale = 1.0_f32 / ((d_nope + d_rope) as f32).sqrt();

        let orig_q: Vec<f32> = (0..(heads * (d_nope + d_rope)))
            .map(|i| ((i as f32) * 0.043).sin() * 0.5)
            .collect();
        let mut cpu_q = orig_q.clone();
        rope_strided_inplace(
            &mut cpu_q,
            heads,
            d_nope + d_rope,
            d_nope,
            d_rope,
            seq_len - 1,
            10_000.0,
            true,
        )?;
        let d_q = ctx.upload_f32(&orig_q)?;
        let d_step = ctx.upload_i32(&[(seq_len - 1) as i32, seq_len as i32])?;
        ctx.rope_strided_inplace_dyn(
            &d_q,
            heads,
            d_nope + d_rope,
            d_nope,
            d_rope,
            &d_step,
            10_000.0,
            true,
        )?;

        let w_kvb_f32: Vec<f32> = (0..(heads * (d_nope + d_v) * kv_rank))
            .map(|i| ((i as f32) * 0.019).cos() * 0.2)
            .collect();
        let w_kvb_bytes: Vec<u8> = w_kvb_f32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut w_uk_t = vec![0.0_f32; heads * kv_rank * d_nope];
        for h in 0..heads {
            for d in 0..d_nope {
                for r in 0..kv_rank {
                    w_uk_t[(h * kv_rank + r) * d_nope + d] =
                        w_kvb_f32[(h * (d_nope + d_v) + d) * kv_rank + r];
                }
            }
        }
        let mut cpu_q_abs = vec![0.0_f32; heads * kv_rank];
        mla_q_absorb(
            &mut cpu_q_abs,
            &cpu_q,
            &w_kvb_bytes,
            GgmlType::F32,
            heads,
            d_nope,
            d_rope,
            d_v,
            kv_rank,
        )?;
        let d_w_uk_t = ctx.upload_f32(&w_uk_t)?;
        let d_q_abs = ctx.alloc_f32(heads * kv_rank)?;
        ctx.mla_q_absorb(&d_q_abs, &d_q, &d_w_uk_t, heads, d_nope, d_rope, kv_rank)?;

        let ckv: Vec<f32> = (0..(seq_len * kv_rank))
            .map(|i| ((i as f32) * 0.013).sin() * 0.4)
            .collect();
        let kpe: Vec<f32> = (0..(seq_len * d_rope))
            .map(|i| ((i as f32) * 0.031).cos() * 0.4)
            .collect();
        let mut cpu_olat = vec![0.0_f32; heads * kv_rank];
        mla_attention_decode(
            &mut cpu_olat,
            &cpu_q_abs,
            &cpu_q,
            &ckv,
            &kpe,
            seq_len,
            heads,
            d_nope,
            d_rope,
            kv_rank,
            scale,
        )?;
        let d_cc = ctx.upload_f32(&ckv)?;
        let d_kc = ctx.upload_f32(&kpe)?;
        let d_olat = ctx.alloc_f32(heads * kv_rank)?;
        ctx.mla_decode_dyn(
            &d_olat, &d_q_abs, &d_q, &d_cc, &d_kc, &d_step, heads, d_nope, d_rope, kv_rank, scale,
        )?;
        ctx.sync()?;

        let mut gpu_q_abs = vec![0.0_f32; heads * kv_rank];
        let mut gpu_olat = vec![0.0_f32; heads * kv_rank];
        d_q_abs.download_f32(&mut gpu_q_abs)?;
        d_olat.download_f32(&mut gpu_olat)?;
        results.push(compare(
            "mla_q_absorb",
            &cpu_q_abs,
            &gpu_q_abs,
            1e-4,
            0.99999,
        ));
        results.push(compare(
            "mla_decode_dyn",
            &cpu_olat,
            &gpu_olat,
            1e-4,
            0.99999,
        ));
    }

    Ok((
        ctx.device_name().to_string(),
        ctx.gfx_target().to_string(),
        results,
    ))
}

/// Run numerical parity checks comparing all 12 Vulkan Tier 1-3 shaders + command-buffer replay
/// against the CPU FP32 oracle.
pub fn run_vulkan_parity(device_id: usize) -> Result<(String, String, Vec<ParityCheck>)> {
    let ctx = VulkanContext::new(device_id)?;
    let spec = ctx.specialization();
    let info = ctx.device_info().clone();
    let mut results = Vec::new();

    // 1. RMSNorm
    {
        let n = 512;
        let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.021 - 0.3).sin()).collect();
        let w: Vec<f32> = (0..n)
            .map(|i| 0.9 + 0.2 * ((i as f32) * 0.017).cos())
            .collect();
        let mut cpu_out = vec![0.0_f32; n];
        rmsnorm(&mut cpu_out, &x, &w, 1e-5)?;
        let d_out = ctx.alloc_f32(n)?;
        ctx.rmsnorm_heads(
            &d_out,
            &ctx.upload_f32(&x)?,
            &ctx.upload_f32(&w)?,
            1,
            n,
            1e-5,
            true,
        )?;
        let mut gpu_out = vec![0.0_f32; n];
        d_out.download_f32(&mut gpu_out)?;
        results.push(compare("vk_rmsnorm", &cpu_out, &gpu_out, 1e-4, 0.99999));
    }

    // 2. Add, SiLU-Mul, MoE AXPY
    {
        let n = 1029;
        let a: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.017).sin() * 2.0).collect();
        let b: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.023).cos() * 1.5).collect();

        let mut cpu_add = a.clone();
        axpy_inplace(&mut cpu_add, &b, 1.0)?;
        let d_a = ctx.upload_f32(&a)?;
        let d_b = ctx.upload_f32(&b)?;
        ctx.add_inplace(&d_a, &d_b, n)?;
        let mut gpu_add = vec![0.0_f32; n];
        d_a.download_f32(&mut gpu_add)?;
        results.push(compare("vk_add", &cpu_add, &gpu_add, 1e-5, 0.999999));

        let mut cpu_silu = a.clone();
        silu_mul_inplace(&mut cpu_silu, &b)?;
        let d_g = ctx.upload_f32(&a)?;
        ctx.silu_mul_inplace(&d_g, &d_b, n)?;
        let mut gpu_silu = vec![0.0_f32; n];
        d_g.download_f32(&mut gpu_silu)?;
        results.push(compare("vk_silu_mul", &cpu_silu, &gpu_silu, 1e-4, 0.99999));

        let mut cpu_axpy = a.clone();
        axpy_inplace(&mut cpu_axpy, &b, 0.37)?;
        let d_dst = ctx.upload_f32(&a)?;
        ctx.moe_axpy_inplace(&d_dst, &d_b, 0.37, n)?;
        let mut gpu_axpy = vec![0.0_f32; n];
        d_dst.download_f32(&mut gpu_axpy)?;
        results.push(compare("vk_moe_axpy", &cpu_axpy, &gpu_axpy, 1e-4, 0.99999));
    }

    // 3. GEMV (F32, Q4_0, Q8_0, Q4_K)
    {
        let rows = 67;
        let cols = 256;
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i as f32) * 0.031 - 0.5).sin())
            .collect();
        let d_x = ctx.upload_f32(&x)?;
        let d_out = ctx.alloc_f32(rows)?;
        for (label, ty) in [
            ("vk_gemv_f32", GgmlType::F32),
            ("vk_gemv_q4_0", GgmlType::Q4_0),
            ("vk_gemv_q8_0", GgmlType::Q8_0),
            ("vk_gemv_q4_k", GgmlType::Q4K),
        ] {
            let raw = synth_quant_matrix(ty, rows, cols);
            let mut cpu_out = vec![0.0_f32; rows];
            matvec_quant(&mut cpu_out, &raw, ty, rows, cols, &x, 1)?;
            let d_w = ctx.upload_bytes(&raw)?;
            ctx.gemv_quant(&d_out, &d_w, ty, rows, cols, &d_x)?;
            let mut gpu_out = vec![0.0_f32; rows];
            d_out.download_f32(&mut gpu_out)?;
            results.push(compare(label, &cpu_out, &gpu_out, 5e-2, 0.9999));
        }
    }

    // 4. Dynamic RoPE + KV Store + GQA Decode + Reusable VulkanCommandGraph Replay
    {
        let q_heads = 4;
        let kv_heads = 2;
        let hd = 64;
        let q_dim = q_heads * hd;
        let kv_dim = kv_heads * hd;
        let max_seq = 16;

        let mut d_q = ctx.alloc_f32(q_dim)?;
        let mut d_k = ctx.alloc_f32(kv_dim)?;
        let mut d_v = ctx.alloc_f32(kv_dim)?;
        let mut d_kc = ctx.alloc_f32(max_seq * kv_dim)?;
        let mut d_vc = ctx.alloc_f32(max_seq * kv_dim)?;
        d_kc.zero_fill()?;
        d_vc.zero_fill()?;
        let d_out = ctx.alloc_f32(q_dim)?;
        let mut d_step = ctx.upload_i32(&[0, 1])?;

        // Record once, replay across 5 positions updating only x/step_params!
        let graph = ctx.record_graph(|rec| {
            rec.rope_inplace_dyn(&d_q, &d_step, q_heads, hd, 10_000.0, true)?;
            rec.rope_inplace_dyn(&d_k, &d_step, kv_heads, hd, 10_000.0, true)?;
            rec.kv_store_dyn(&d_kc, &d_vc, &d_k, &d_v, &d_step, kv_dim)?;
            rec.gqa_decode_dyn(&d_out, &d_q, &d_kc, &d_vc, &d_step, q_heads, kv_heads, hd)
        })?;

        let mut cpu_kc = vec![0.0_f32; max_seq * kv_dim];
        let mut cpu_vc = vec![0.0_f32; max_seq * kv_dim];
        let mut cpu_out = vec![0.0_f32; q_dim];
        for pos in 0..5 {
            let mut q: Vec<f32> = (0..q_dim)
                .map(|i| (((i + pos * 7) as f32) * 0.031).sin() * 0.5)
                .collect();
            let mut k: Vec<f32> = (0..kv_dim)
                .map(|i| (((i + pos * 11) as f32) * 0.019).cos() * 0.5)
                .collect();
            let v: Vec<f32> = (0..kv_dim)
                .map(|i| (((i + pos * 13) as f32) * 0.029).sin() * 0.5)
                .collect();
            d_q.upload_f32(&q)?;
            d_k.upload_f32(&k)?;
            d_v.upload_f32(&v)?;
            d_step.upload_i32(&[pos as i32, (pos + 1) as i32])?;
            ctx.submit_graph(&graph)?;

            rope_inplace(&mut q, q_heads, hd, pos, 10_000.0, true)?;
            rope_inplace(&mut k, kv_heads, hd, pos, 10_000.0, true)?;
            cpu_kc[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&k);
            cpu_vc[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&v);
            gqa_attention_decode(
                &mut cpu_out,
                &q,
                &cpu_kc,
                &cpu_vc,
                pos + 1,
                q_heads,
                kv_heads,
                hd,
            )?;
        }
        let mut gpu_out = vec![0.0_f32; q_dim];
        d_out.download_f32(&mut gpu_out)?;
        results.push(compare(
            "vk_graph_gqa_replay",
            &cpu_out,
            &gpu_out,
            1e-4,
            0.99999,
        ));
    }

    // 5. Multi-Head Gated DeltaNet Step
    {
        let heads = 4;
        let dk = 32;
        let dv = 48;
        let state_init: Vec<f32> = (0..(heads * dk * dv))
            .map(|i| ((i as f32) * 0.013).sin() * 0.1)
            .collect();
        let q: Vec<f32> = (0..(heads * dk))
            .map(|i| ((i as f32) * 0.041).cos() * 0.2)
            .collect();
        let k: Vec<f32> = (0..(heads * dk))
            .map(|i| ((i as f32) * 0.053).sin() * 0.2)
            .collect();
        let v: Vec<f32> = (0..(heads * dv))
            .map(|i| ((i as f32) * 0.029).cos() * 0.5)
            .collect();
        let decays = vec![0.9_f32, 0.82, 0.95, 0.0];
        let betas = vec![0.3_f32, 0.45, 0.2, 0.6];

        let mut cpu_state = state_init.clone();
        let mut cpu_out = vec![0.0_f32; heads * dv];
        deltanet_multihead_step_ref(
            &mut cpu_state,
            &mut cpu_out,
            &q,
            &k,
            &v,
            &decays,
            &betas,
            heads,
            dk,
            dv,
        )?;
        let d_state = ctx.upload_f32(&state_init)?;
        let d_out = ctx.alloc_f32(heads * dv)?;
        ctx.deltanet_step(
            &d_state,
            &d_out,
            &ctx.upload_f32(&q)?,
            &ctx.upload_f32(&k)?,
            &ctx.upload_f32(&v)?,
            &ctx.upload_f32(&decays)?,
            &ctx.upload_f32(&betas)?,
            heads,
            dk,
            dv,
        )?;
        let mut gpu_out = vec![0.0_f32; heads * dv];
        let mut gpu_state = vec![0.0_f32; heads * dk * dv];
        d_out.download_f32(&mut gpu_out)?;
        d_state.download_f32(&mut gpu_state)?;
        results.push(compare(
            "vk_deltanet_out",
            &cpu_out,
            &gpu_out,
            1e-4,
            0.99999,
        ));
        results.push(compare(
            "vk_deltanet_state",
            &cpu_state,
            &gpu_state,
            1e-4,
            0.99999,
        ));
    }

    let profile = format!(
        "{}, Wave{}, fp16={}, dot4={}, coopmat={}",
        info.device_type_label(),
        spec.subgroup_size,
        spec.use_fp16,
        spec.use_dot4,
        spec.use_coopmat
    );
    Ok((info.name, profile, results))
}

fn synth_quant_matrix(ty: GgmlType, rows: usize, cols: usize) -> Vec<u8> {
    let row_bytes = ty.storage_bytes(cols as u64).unwrap() as usize;
    let mut buf = vec![0_u8; rows * row_bytes];
    if ty == GgmlType::F32 {
        for r in 0..rows {
            for c in 0..cols {
                let val = (((r * 13 + c * 7) % 31) as f32 - 15.0) * 0.02;
                let off = (r * cols + c) * 4;
                buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
            }
        }
        return buf;
    }

    for (idx, b) in buf.iter_mut().enumerate() {
        *b = ((idx * 37 + 19) % 251) as u8;
    }
    match ty {
        GgmlType::Q4_0 => {
            for blk in buf.chunks_exact_mut(18) {
                blk[0..2].copy_from_slice(&0x3000_u16.to_le_bytes()); // 0.125
            }
        }
        GgmlType::Q8_0 => {
            for blk in buf.chunks_exact_mut(34) {
                blk[0..2].copy_from_slice(&0x2800_u16.to_le_bytes()); // ~0.03125
            }
        }
        GgmlType::Q4K => {
            for blk in buf.chunks_exact_mut(144) {
                blk[0..2].copy_from_slice(&0x2400_u16.to_le_bytes());
                blk[2..4].copy_from_slice(&0x2000_u16.to_le_bytes());
            }
        }
        GgmlType::Q5K => {
            for blk in buf.chunks_exact_mut(176) {
                blk[0..2].copy_from_slice(&0x2400_u16.to_le_bytes());
                blk[2..4].copy_from_slice(&0x2000_u16.to_le_bytes());
            }
        }
        GgmlType::Q6K => {
            for blk in buf.chunks_exact_mut(210) {
                blk[208..210].copy_from_slice(&0x2400_u16.to_le_bytes());
            }
        }
        _ => {}
    }
    buf
}

fn compare(
    name: &'static str,
    cpu: &[f32],
    gpu: &[f32],
    max_err_limit: f32,
    min_cosine: f64,
) -> ParityCheck {
    compare_with_rel(name, cpu, gpu, max_err_limit, 0.0, min_cosine)
}

fn compare_with_rel(
    name: &'static str,
    cpu: &[f32],
    gpu: &[f32],
    max_abs_limit: f32,
    max_rel_limit: f32,
    min_cosine: f64,
) -> ParityCheck {
    let mut max_abs_err = 0.0_f32;
    let mut max_ref_mag = 0.0_f32;
    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;
    for (&a, &b) in cpu.iter().zip(gpu.iter()) {
        let diff = (a - b).abs();
        if diff > max_abs_err {
            max_abs_err = diff;
        }
        let mag = a.abs();
        if mag > max_ref_mag {
            max_ref_mag = mag;
        }
        dot += f64::from(a) * f64::from(b);
        norm_a += f64::from(a) * f64::from(a);
        norm_b += f64::from(b) * f64::from(b);
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    let cosine_sim = if denom > 0.0 { dot / denom } else { 1.0 };
    let err_limit = max_abs_limit.max(max_rel_limit * max_ref_mag);
    let passed = max_abs_err.is_finite()
        && cosine_sim.is_finite()
        && max_abs_err <= err_limit
        && cosine_sim >= min_cosine;

    ParityCheck {
        name,
        max_abs_err,
        cosine_sim,
        passed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compare_with_rel_scales_tolerance_for_large_outputs() {
        let cpu = [100.0_f32, -250.0, 180.0, 64.0];
        let gpu_ok = [100.2_f32, -249.55, 179.7, 64.1];
        let ok = compare_with_rel("q4k_dot4", &cpu, &gpu_ok, 5e-2, 1e-2, 0.999);
        assert!(ok.passed);

        let gpu_bad = [100.0_f32, -240.0, 180.0, 64.0];
        let bad = compare_with_rel("q4k_dot4", &cpu, &gpu_bad, 5e-2, 1e-2, 0.999);
        assert!(!bad.passed);
    }
}
