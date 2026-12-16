use radian_backend_cpu::ops::{
    deltanet_step_ref, gqa_attention_decode, matvec_quant, rmsnorm, rope_inplace, silu_mul_inplace,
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

    // 4. GEMV across F32 + quantized formats (Q4_0, Q8_0, Q4_K, Q5_K, Q6_K)
    {
        let rows = 128;
        let cols = 512;
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i as f32) * 0.031 - 1.0).sin())
            .collect();
        let d_x = ctx.upload_f32(&x)?;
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

    // 6. Fused Single-Step Gated DeltaNet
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
