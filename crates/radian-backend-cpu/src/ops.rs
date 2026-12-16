use radian_core::{RadianError, Result};
use radian_formats::GgmlType;

use crate::dequant::{dequantize_row, dot_row_f32, row_bytes};

/// RMSNorm: `out[i] = (x[i] / sqrt(mean(x^2) + eps)) * weight[i]`.
pub fn rmsnorm(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) -> Result<()> {
    if out.len() != x.len() || x.len() != weight.len() || x.is_empty() {
        return Err(RadianError::InvalidShape(format!(
            "rmsnorm shape mismatch: out={}, x={}, weight={}",
            out.len(),
            x.len(),
            weight.len()
        )));
    }
    let sum_sq: f32 = x.iter().map(|&v| v * v).sum();
    let inv_rms = 1.0_f32 / (sum_sq / (x.len() as f32) + eps).sqrt();
    for ((dst, &xv), &wv) in out.iter_mut().zip(x.iter()).zip(weight.iter()) {
        *dst = xv * inv_rms * wv;
    }
    Ok(())
}

/// Apply Rotary Positional Embedding in-place to `num_heads` vectors of dimension `head_dim`.
///
/// - `neox_style = false`: Llama interleaved pairs `(2i, 2i + 1)`.
/// - `neox_style = true`: Qwen / NeoX split-half pairs `(i, i + head_dim / 2)`.
pub fn rope_inplace(
    data: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    pos: usize,
    rope_theta: f32,
    neox_style: bool,
) -> Result<()> {
    if head_dim % 2 != 0 || data.len() != num_heads * head_dim {
        return Err(RadianError::InvalidShape(format!(
            "rope shape mismatch: data={}, heads={num_heads}, head_dim={head_dim}",
            data.len()
        )));
    }
    let half = head_dim / 2;
    let pos_f = pos as f32;
    let dim_f = head_dim as f32;

    for head in 0..num_heads {
        let base = head * head_dim;
        for i in 0..half {
            let freq = 1.0_f32 / rope_theta.powf((2 * i) as f32 / dim_f);
            let angle = pos_f * freq;
            let (sin_a, cos_a) = angle.sin_cos();
            let (idx0, idx1) = if neox_style {
                (base + i, base + i + half)
            } else {
                (base + 2 * i, base + 2 * i + 1)
            };
            let v0 = data[idx0];
            let v1 = data[idx1];
            data[idx0] = v0 * cos_a - v1 * sin_a;
            data[idx1] = v0 * sin_a + v1 * cos_a;
        }
    }
    Ok(())
}

/// Fused SwiGLU elementwise activation: `gate[i] = silu(gate[i]) * up[i]`.
pub fn silu_mul_inplace(gate: &mut [f32], up: &[f32]) -> Result<()> {
    if gate.len() != up.len() {
        return Err(RadianError::InvalidShape(format!(
            "silu_mul mismatch: gate={}, up={}",
            gate.len(),
            up.len()
        )));
    }
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        let sig = 1.0_f32 / (1.0_f32 + (-*g).exp());
        *g = (*g * sig) * u;
    }
    Ok(())
}

/// Numerically stable in-place softmax.
pub fn softmax_inplace(logits: &mut [f32]) {
    if logits.is_empty() {
        return;
    }
    let max_val = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0_f32;
    for v in logits.iter_mut() {
        *v = (*v - max_val).exp();
        sum += *v;
    }
    if sum > 0.0 {
        let inv = 1.0_f32 / sum;
        for v in logits.iter_mut() {
            *v *= inv;
        }
    }
}

/// Dequantize a single token embedding row directly from a quantized embedding matrix.
pub fn embedding_lookup(
    out: &mut [f32],
    weights: &[u8],
    ggml_type: GgmlType,
    cols: usize,
    token_id: u32,
) -> Result<()> {
    let stride = row_bytes(ggml_type, cols)?;
    let start = (token_id as usize)
        .checked_mul(stride)
        .ok_or_else(|| RadianError::InvalidShape("embedding offset overflow".into()))?;
    let end = start + stride;
    if end > weights.len() {
        return Err(RadianError::InvalidShape(format!(
            "token_id {token_id} out of bounds for embedding matrix"
        )));
    }
    dequantize_row(&weights[start..end], ggml_type, cols, out)
}

/// Multi-threaded quantized matrix-vector multiply: `out[r] = dot(W[r, :], x)`.
///
/// `weights` stores `rows` contiguous quantized rows of `cols` elements each.
pub fn matvec_quant(
    out: &mut [f32],
    weights: &[u8],
    ggml_type: GgmlType,
    rows: usize,
    cols: usize,
    x: &[f32],
    num_threads: usize,
) -> Result<()> {
    if out.len() != rows || x.len() != cols {
        return Err(RadianError::InvalidShape(format!(
            "matvec shape mismatch: out={} (rows={rows}), x={} (cols={cols})",
            out.len(),
            x.len()
        )));
    }
    let stride = row_bytes(ggml_type, cols)?;
    let required = rows
        .checked_mul(stride)
        .ok_or_else(|| RadianError::InvalidShape("matvec buffer size overflow".into()))?;
    if weights.len() < required {
        return Err(RadianError::InvalidShape(format!(
            "matvec weights len {} < required {required}",
            weights.len()
        )));
    }

    let threads = num_threads.max(1).min(rows.max(1));
    if threads == 1 || rows < 64 {
        for (r, dst) in out.iter_mut().enumerate() {
            let row = &weights[r * stride..(r + 1) * stride];
            *dst = dot_row_f32(row, ggml_type, x)?;
        }
        return Ok(());
    }

    let chunk_rows = rows.div_ceil(threads);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for (chunk_idx, out_chunk) in out.chunks_mut(chunk_rows).enumerate() {
            let row_start = chunk_idx * chunk_rows;
            let w_start = row_start * stride;
            let w_end = (row_start + out_chunk.len()) * stride;
            let w_slice = &weights[w_start..w_end];
            handles.push(scope.spawn(move || -> Result<()> {
                for (local_r, dst) in out_chunk.iter_mut().enumerate() {
                    let row = &w_slice[local_r * stride..(local_r + 1) * stride];
                    *dst = dot_row_f32(row, ggml_type, x)?;
                }
                Ok(())
            }));
        }
        for handle in handles {
            handle
                .join()
                .map_err(|_| RadianError::BackendUnavailable("CPU worker thread panicked".into()))??;
        }
        Ok(())
    })
}

/// Grouped-Query Attention (GQA) single-token decode over cached K/V `[seq_len, num_kv_heads, head_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn gqa_attention_decode(
    out: &mut [f32],
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    seq_len: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> Result<()> {
    if seq_len == 0 || num_kv_heads == 0 || num_q_heads % num_kv_heads != 0 {
        return Err(RadianError::InvalidShape(format!(
            "invalid GQA geometry: seq_len={seq_len}, q_heads={num_q_heads}, kv_heads={num_kv_heads}"
        )));
    }
    let kv_stride = num_kv_heads * head_dim;
    if q.len() != num_q_heads * head_dim
        || out.len() != num_q_heads * head_dim
        || k_cache.len() < seq_len * kv_stride
        || v_cache.len() < seq_len * kv_stride
    {
        return Err(RadianError::InvalidShape(
            "GQA buffer length mismatch".into(),
        ));
    }

    let group_size = num_q_heads / num_kv_heads;
    let scale = 1.0_f32 / (head_dim as f32).sqrt();
    let mut scores = vec![0.0_f32; seq_len];

    for qh in 0..num_q_heads {
        let kvh = qh / group_size;
        let q_vec = &q[qh * head_dim..(qh + 1) * head_dim];

        for (t, score) in scores.iter_mut().enumerate() {
            let k_off = t * kv_stride + kvh * head_dim;
            let k_vec = &k_cache[k_off..k_off + head_dim];
            let dot: f32 = q_vec.iter().zip(k_vec.iter()).map(|(a, b)| a * b).sum();
            *score = dot * scale;
        }
        softmax_inplace(&mut scores);

        let out_vec = &mut out[qh * head_dim..(qh + 1) * head_dim];
        out_vec.fill(0.0);
        for (t, &weight) in scores.iter().enumerate() {
            let v_off = t * kv_stride + kvh * head_dim;
            let v_vec = &v_cache[v_off..v_off + head_dim];
            for (o, &v) in out_vec.iter_mut().zip(v_vec.iter()) {
                *o += weight * v;
            }
        }
    }
    Ok(())
}

/// Golden FP32 reference single-step Gated DeltaNet recurrent update for one head.
///
/// Updates `state` (`[d_k, d_v]` row-major) in-place:
/// `S_t = decay * S_{t-1} + beta * k_t * (v_t - S_{t-1}^T k_t)^T`
/// and writes `out = S_t^T q_t`.
pub fn deltanet_step_ref(
    state: &mut [f32],
    out: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: f32,
    beta: f32,
) -> Result<()> {
    let dk = k.len();
    let dv = v.len();
    if q.len() != dk || out.len() != dv || state.len() != dk * dv {
        return Err(RadianError::InvalidShape(
            "DeltaNet reference step dimension mismatch".into(),
        ));
    }

    // Apply gated decay: S <- decay * S
    for s in state.iter_mut() {
        *s *= decay;
    }

    // Retrieve current memory prediction: pred_v[j] = sum_i S[i, j] * k[i]
    let mut pred_v = vec![0.0_f32; dv];
    for (i, &ki) in k.iter().enumerate() {
        let row = &state[i * dv..(i + 1) * dv];
        for (p, &s) in pred_v.iter_mut().zip(row.iter()) {
            *p += s * ki;
        }
    }

    // Rank-1 delta update: S[i, j] += beta * k[i] * (v[j] - pred_v[j])
    for (i, &ki) in k.iter().enumerate() {
        let coeff = beta * ki;
        let row = &mut state[i * dv..(i + 1) * dv];
        for (s, (&vj, &pj)) in row.iter_mut().zip(v.iter().zip(pred_v.iter())) {
            *s += coeff * (vj - pj);
        }
    }

    // Readout: out[j] = sum_i S[i, j] * q[i]
    out.fill(0.0);
    for (i, &qi) in q.iter().enumerate() {
        let row = &state[i * dv..(i + 1) * dv];
        for (o, &s) in out.iter_mut().zip(row.iter()) {
            *o += s * qi;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rmsnorm_and_rope_behave_accurately() {
        let x = [3.0_f32, 4.0];
        let w = [1.0_f32, 2.0];
        let mut out = [0.0_f32; 2];
        rmsnorm(&mut out, &x, &w, 0.0).unwrap();
        // rms = sqrt((9 + 16) / 2) = sqrt(12.5)
        let rms = 12.5_f32.sqrt();
        assert!((out[0] - 3.0 / rms).abs() < 1e-5);
        assert!((out[1] - 8.0 / rms).abs() < 1e-5);

        let mut v = [1.0_f32, 0.0, 0.0, 1.0];
        rope_inplace(&mut v, 1, 4, 0, 10_000.0, false).unwrap();
        assert!((v[0] - 1.0).abs() < 1e-6);
        assert!((v[3] - 1.0).abs() < 1e-6);

        let mut v_neox = [1.0_f32, 0.0, 0.0, 1.0];
        rope_inplace(&mut v_neox, 1, 4, 1, 10_000.0, true).unwrap();
        // Norm preserved under rotation.
        let norm_sq: f32 = v_neox.iter().map(|a| a * a).sum();
        assert!((norm_sq - 2.0).abs() < 1e-5);
    }

    #[test]
    fn deltanet_reference_step_recalls_associated_value() {
        let mut state = vec![0.0_f32; 4 * 4];
        let k = [1.0_f32, 0.0, 0.0, 0.0];
        let v = [2.0_f32, -3.0, 4.0, 5.0];
        let mut out = vec![0.0_f32; 4];

        deltanet_step_ref(&mut state, &mut out, &k, &k, &v, 1.0, 1.0).unwrap();
        for (got, expected) in out.iter().zip(v.iter()) {
            assert!((got - expected).abs() < 1e-6);
        }
    }
}
