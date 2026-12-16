use radian_backend_cpu::ops::{
    causal_conv1d_step, deltanet_multihead_step_ref, deltanet_step_ref, gated_rmsnorm,
    gqa_attention_decode, l2_norm_heads_inplace, matvec_quant, moe_router_topk, rmsnorm,
    rope_inplace, silu_mul_inplace, MoeRoutingMode,
};
use radian_backend_hip::HipContext;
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
                results.push(compare(dot4_label, &cpu_out, &dot4_out, 2.5e-1, 0.999));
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

    Ok((
        ctx.device_name().to_string(),
        ctx.gfx_target().to_string(),
        results,
    ))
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
    let mut max_abs_err = 0.0_f32;
    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;
    for (&a, &b) in cpu.iter().zip(gpu.iter()) {
        let diff = (a - b).abs();
        if diff > max_abs_err {
            max_abs_err = diff;
        }
        dot += f64::from(a) * f64::from(b);
        norm_a += f64::from(a) * f64::from(a);
        norm_b += f64::from(b) * f64::from(b);
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    let cosine_sim = if denom > 0.0 { dot / denom } else { 1.0 };
    let passed = max_abs_err.is_finite()
        && cosine_sim.is_finite()
        && max_abs_err <= max_err_limit
        && cosine_sim >= min_cosine;

    ParityCheck {
        name,
        max_abs_err,
        cosine_sim,
        passed,
    }
}
