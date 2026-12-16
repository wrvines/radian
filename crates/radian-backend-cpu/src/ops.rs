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
            handle.join().map_err(|_| {
                RadianError::BackendUnavailable("CPU worker thread panicked".into())
            })??;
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

/// Multi-head single-step Gated DeltaNet recurrent update.
///
/// Layouts:
/// - `states`: `[num_heads, dk, dv]`
/// - `out`: `[num_heads, dv]`
/// - `q`, `k`: `[num_heads, dk]`
/// - `v`: `[num_heads, dv]`
/// - `decays`, `betas`: `[num_heads]`
#[allow(clippy::too_many_arguments)]
pub fn deltanet_multihead_step_ref(
    states: &mut [f32],
    out: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decays: &[f32],
    betas: &[f32],
    num_heads: usize,
    dk: usize,
    dv: usize,
) -> Result<()> {
    if states.len() != num_heads * dk * dv
        || out.len() != num_heads * dv
        || q.len() != num_heads * dk
        || k.len() != num_heads * dk
        || v.len() != num_heads * dv
        || decays.len() != num_heads
        || betas.len() != num_heads
    {
        return Err(RadianError::InvalidShape(
            "deltanet_multihead_step_ref dimension mismatch".into(),
        ));
    }
    let state_stride = dk * dv;
    for h in 0..num_heads {
        deltanet_step_ref(
            &mut states[h * state_stride..(h + 1) * state_stride],
            &mut out[h * dv..(h + 1) * dv],
            &q[h * dk..(h + 1) * dk],
            &k[h * dk..(h + 1) * dk],
            &v[h * dv..(h + 1) * dv],
            decays[h],
            betas[h],
        )?;
    }
    Ok(())
}

/// Chunkwise parallel Gated DeltaNet prefill using the WY representation (default chunk size 64).
///
/// Mathematically equivalent to running [`deltanet_step_ref`] for `t = 0..seq_len`, while exposing
/// intra-chunk GEMM parallelism (`W`, `U`, `A_intra`, and end-of-chunk state update).
///
/// Layouts (single head):
/// - `state`: `[dk, dv]` (updated in-place to final state after `seq_len` steps)
/// - `out`: `[seq_len, dv]`
/// - `q`, `k`: `[seq_len, dk]`
/// - `v`: `[seq_len, dv]`
/// - `decays`, `betas`: `[seq_len]`
#[allow(clippy::too_many_arguments)]
pub fn deltanet_chunk_prefill_ref(
    state: &mut [f32],
    out: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decays: &[f32],
    betas: &[f32],
    seq_len: usize,
    dk: usize,
    dv: usize,
    chunk_size: usize,
) -> Result<()> {
    if chunk_size == 0
        || state.len() != dk * dv
        || out.len() != seq_len * dv
        || q.len() != seq_len * dk
        || k.len() != seq_len * dk
        || v.len() != seq_len * dv
        || decays.len() != seq_len
        || betas.len() != seq_len
    {
        return Err(RadianError::InvalidShape(
            "deltanet_chunk_prefill_ref dimension mismatch".into(),
        ));
    }

    let mut pos = 0;
    while pos < seq_len {
        let c = (seq_len - pos).min(chunk_size);

        // Precompute exact pairwise cumulative decay ratios:
        // gamma_prefix[t] = prod_{s=0..=t} alpha[s]
        // gamma_ratio[t * c + r] = prod_{s=r+1..=t} alpha[s] for r <= t (1.0 when r == t)
        let mut gamma_prefix = vec![1.0_f32; c];
        let mut gamma_ratio = vec![0.0_f32; c * c];
        for t in 0..c {
            let alpha_t = decays[pos + t];
            gamma_prefix[t] = if t == 0 {
                alpha_t
            } else {
                gamma_prefix[t - 1] * alpha_t
            };
            gamma_ratio[t * c + t] = 1.0;
            for r in 0..t {
                gamma_ratio[t * c + r] = gamma_ratio[(t - 1) * c + r] * alpha_t;
            }
        }

        // Build strictly lower-triangular M[t, r] = beta[t] * gamma_ratio[t, r] * dot(k[t], k[r])
        let mut m_mat = vec![0.0_f32; c * c];
        for t in 1..c {
            let kt = &k[(pos + t) * dk..(pos + t + 1) * dk];
            let bt = betas[pos + t];
            for r in 0..t {
                let kr = &k[(pos + r) * dk..(pos + r + 1) * dk];
                let dot: f32 = kt.iter().zip(kr.iter()).map(|(a, b)| a * b).sum();
                m_mat[t * c + r] = bt * gamma_ratio[t * c + r] * dot;
            }
        }

        // Solve (I + M) W = diag(beta * gamma_prefix) K and (I + M) U = diag(beta) V
        // via forward substitution.
        let mut w_mat = vec![0.0_f32; c * dk];
        let mut u_mat = vec![0.0_f32; c * dv];
        for t in 0..c {
            let bt = betas[pos + t];
            let bg = bt * gamma_prefix[t];
            let kt = &k[(pos + t) * dk..(pos + t + 1) * dk];
            let vt = &v[(pos + t) * dv..(pos + t + 1) * dv];

            for d in 0..dk {
                let mut acc = bg * kt[d];
                for r in 0..t {
                    acc -= m_mat[t * c + r] * w_mat[r * dk + d];
                }
                w_mat[t * dk + d] = acc;
            }
            for d in 0..dv {
                let mut acc = bt * vt[d];
                for r in 0..t {
                    acc -= m_mat[t * c + r] * u_mat[r * dv + d];
                }
                u_mat[t * dv + d] = acc;
            }
        }

        // Corrected chunk values: U_tilde = U - W @ S_{prev}  ([c, dv])
        let mut u_tilde = u_mat;
        for t in 0..c {
            let w_row = &w_mat[t * dk..(t + 1) * dk];
            let u_row = &mut u_tilde[t * dv..(t + 1) * dv];
            for (i, &wi) in w_row.iter().enumerate() {
                let s_row = &state[i * dv..(i + 1) * dv];
                for (u_val, &s_val) in u_row.iter_mut().zip(s_row.iter()) {
                    *u_val -= wi * s_val;
                }
            }
        }

        // Intra-chunk causal attention weights: A_intra[t, r] = gamma_ratio[t, r] * dot(q[t], k[r]) for r <= t
        let mut a_intra = vec![0.0_f32; c * c];
        for t in 0..c {
            let qt = &q[(pos + t) * dk..(pos + t + 1) * dk];
            for r in 0..=t {
                let kr = &k[(pos + r) * dk..(pos + r + 1) * dk];
                let dot: f32 = qt.iter().zip(kr.iter()).map(|(a, b)| a * b).sum();
                a_intra[t * c + r] = gamma_ratio[t * c + r] * dot;
            }
        }

        // Chunk outputs: O[t] = gamma_prefix[t] * (q[t]^T S_{prev}) + sum_{r<=t} A_intra[t, r] * U_tilde[r]
        for t in 0..c {
            let out_row = &mut out[(pos + t) * dv..(pos + t + 1) * dv];
            out_row.fill(0.0);

            let qt = &q[(pos + t) * dk..(pos + t + 1) * dk];
            let gp = gamma_prefix[t];
            for (i, &qi) in qt.iter().enumerate() {
                let coeff = gp * qi;
                let s_row = &state[i * dv..(i + 1) * dv];
                for (o_val, &s_val) in out_row.iter_mut().zip(s_row.iter()) {
                    *o_val += coeff * s_val;
                }
            }

            for r in 0..=t {
                let w_tr = a_intra[t * c + r];
                let u_row = &u_tilde[r * dv..(r + 1) * dv];
                for (o_val, &u_val) in out_row.iter_mut().zip(u_row.iter()) {
                    *o_val += w_tr * u_val;
                }
            }
        }

        // End-of-chunk recurrent state update:
        // S_end = gamma_prefix[c-1] * S_{prev} + sum_{r=0..c} (gamma_ratio[c-1, r] * k[r]) U_tilde[r]^T
        let g_end = gamma_prefix[c - 1];
        for s in state.iter_mut() {
            *s *= g_end;
        }
        for r in 0..c {
            let decay_r = gamma_ratio[(c - 1) * c + r];
            let kr = &k[(pos + r) * dk..(pos + r + 1) * dk];
            let u_row = &u_tilde[r * dv..(r + 1) * dv];
            for (i, &ki) in kr.iter().enumerate() {
                let coeff = decay_r * ki;
                let s_row = &mut state[i * dv..(i + 1) * dv];
                for (s_val, &u_val) in s_row.iter_mut().zip(u_row.iter()) {
                    *s_val += coeff * u_val;
                }
            }
        }

        pos += c;
    }

    Ok(())
}

/// Depthwise causal 1D convolution step with rolling shift buffer and optional SiLU activation.
///
/// - `conv_state`: `[channels, kernel_size - 1]` storing `[x_{t-(K-1)}, ..., x_{t-1}]` per channel.
/// - `weight`: `[channels, kernel_size]` where index `0` is oldest tap and `K-1` is current input.
#[allow(clippy::too_many_arguments)]
pub fn causal_conv1d_step(
    out: &mut [f32],
    conv_state: &mut [f32],
    x: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    channels: usize,
    kernel_size: usize,
    apply_silu: bool,
) -> Result<()> {
    if kernel_size == 0 {
        return Err(RadianError::InvalidShape(
            "causal_conv1d_step requires kernel_size >= 1".into(),
        ));
    }
    let hist_len = kernel_size - 1;
    if out.len() != channels
        || x.len() != channels
        || conv_state.len() != channels * hist_len
        || weight.len() != channels * kernel_size
        || bias.is_some_and(|b| b.len() != channels)
    {
        return Err(RadianError::InvalidShape(
            "causal_conv1d_step buffer shape mismatch".into(),
        ));
    }

    for c in 0..channels {
        let w = &weight[c * kernel_size..(c + 1) * kernel_size];
        let mut acc = bias.map_or(0.0_f32, |b| b[c]);

        if hist_len > 0 {
            let hist = &mut conv_state[c * hist_len..(c + 1) * hist_len];
            for k in 0..hist_len {
                acc += hist[k] * w[k];
            }
            for k in 0..(hist_len - 1) {
                hist[k] = hist[k + 1];
            }
            hist[hist_len - 1] = x[c];
        }
        acc += x[c] * w[kernel_size - 1];

        if apply_silu {
            let sig = 1.0_f32 / (1.0_f32 + (-acc).exp());
            acc *= sig;
        }
        out[c] = acc;
    }

    Ok(())
}

/// Per-head L2 normalization in-place with optional scale (e.g. `1.0 / sqrt(head_dim)` for `q`).
pub fn l2_norm_heads_inplace(
    data: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    eps: f32,
    scale: f32,
) -> Result<()> {
    if head_dim == 0 || data.len() != num_heads * head_dim {
        return Err(RadianError::InvalidShape(format!(
            "l2_norm_heads_inplace shape mismatch: len={}, heads={num_heads}, dim={head_dim}",
            data.len()
        )));
    }
    for h in 0..num_heads {
        let slice = &mut data[h * head_dim..(h + 1) * head_dim];
        let norm_sq: f32 = slice.iter().map(|&v| v * v).sum();
        let inv = scale / (norm_sq + eps).sqrt();
        for v in slice.iter_mut() {
            *v *= inv;
        }
    }
    Ok(())
}

/// Per-head gated RMSNorm: `out[h] = rmsnorm(x[h], weight, eps) * silu(gate[h])`.
pub fn gated_rmsnorm(
    out: &mut [f32],
    x: &[f32],
    gate: &[f32],
    weight: &[f32],
    num_heads: usize,
    head_dim: usize,
    eps: f32,
) -> Result<()> {
    let total = num_heads * head_dim;
    if head_dim == 0
        || out.len() != total
        || x.len() != total
        || gate.len() != total
        || (weight.len() != head_dim && weight.len() != total)
    {
        return Err(RadianError::InvalidShape(
            "gated_rmsnorm shape mismatch".into(),
        ));
    }
    let per_head_weight = weight.len() == head_dim;
    for h in 0..num_heads {
        let base = h * head_dim;
        let xh = &x[base..base + head_dim];
        let gh = &gate[base..base + head_dim];
        let oh = &mut out[base..base + head_dim];
        let wh = if per_head_weight {
            weight
        } else {
            &weight[base..base + head_dim]
        };
        let sum_sq: f32 = xh.iter().map(|&v| v * v).sum();
        let inv_rms = 1.0_f32 / (sum_sq / (head_dim as f32) + eps).sqrt();
        for i in 0..head_dim {
            let g = gh[i];
            let silu_g = g / (1.0_f32 + (-g).exp());
            oh[i] = xh[i] * inv_rms * wh[i] * silu_g;
        }
    }
    Ok(())
}

/// MoE router probability normalization mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MoeRoutingMode {
    /// Standard softmax over router logits (Mixtral, Qwen3-MoE, Qwen3-Next).
    Softmax,
    /// Independent sigmoid gates (DeepSeek-V3 / sigmoid-gated MoE).
    Sigmoid,
}

/// Selected MoE expert routing entry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoutedExpert {
    pub expert_idx: usize,
    pub weight: f32,
}

/// Select top-k MoE experts and routing weights from raw router logits.
pub fn moe_router_topk(
    logits: &[f32],
    top_k: usize,
    mode: MoeRoutingMode,
    renormalize: bool,
) -> Result<Vec<RoutedExpert>> {
    if logits.is_empty() || top_k == 0 || top_k > logits.len() {
        return Err(RadianError::InvalidShape(format!(
            "invalid MoE router geometry: num_experts={}, top_k={top_k}",
            logits.len()
        )));
    }

    let mut scores = logits.to_vec();
    match mode {
        MoeRoutingMode::Softmax => softmax_inplace(&mut scores),
        MoeRoutingMode::Sigmoid => {
            for s in scores.iter_mut() {
                *s = 1.0_f32 / (1.0_f32 + (-*s).exp());
            }
        }
    }

    let mut indexed: Vec<(usize, f32)> = scores.into_iter().enumerate().collect();
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    indexed.truncate(top_k);

    if renormalize {
        let sum: f32 = indexed.iter().map(|(_, w)| *w).sum();
        if sum > 0.0 {
            let inv = 1.0_f32 / sum;
            for (_, w) in indexed.iter_mut() {
                *w *= inv;
            }
        }
    }

    Ok(indexed
        .into_iter()
        .map(|(expert_idx, weight)| RoutedExpert { expert_idx, weight })
        .collect())
}

/// Scaled vector accumulation: `dst[i] += alpha * src[i]`.
pub fn axpy_inplace(dst: &mut [f32], src: &[f32], alpha: f32) -> Result<()> {
    if dst.len() != src.len() {
        return Err(RadianError::InvalidShape(format!(
            "axpy_inplace length mismatch: dst={}, src={}",
            dst.len(),
            src.len()
        )));
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += alpha * s;
    }
    Ok(())
}

/// Q8_1 quantized activation block (32 int8 values + FP32 scale `d` + weighted sum `s = d * sum(qs)`).
///
/// Used as the activation representation for RDNA 2/3/4 `dot4` quantized GEMV kernels.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct BlockQ8_1 {
    pub d: f32,
    pub s: f32,
    pub qs: [i8; 32],
}

/// Quantize an FP32 activation vector (length multiple of 32) into `Q8_1` blocks.
pub fn quantize_q8_1(x: &[f32]) -> Result<Vec<BlockQ8_1>> {
    if x.len() % 32 != 0 {
        return Err(RadianError::InvalidShape(format!(
            "quantize_q8_1 length {} not divisible by 32",
            x.len()
        )));
    }
    let mut blocks = Vec::with_capacity(x.len() / 32);
    for chunk in x.chunks_exact(32) {
        let amax = chunk.iter().copied().map(f32::abs).fold(0.0_f32, f32::max);
        let d = amax / 127.0_f32;
        let id = if d > 0.0 { 1.0_f32 / d } else { 0.0 };
        let mut qs = [0_i8; 32];
        let mut sum_q = 0_i32;
        for (dst, &v) in qs.iter_mut().zip(chunk.iter()) {
            let q = (v * id).round().clamp(-127.0, 127.0) as i32;
            *dst = q as i8;
            sum_q += q;
        }
        blocks.push(BlockQ8_1 {
            d,
            s: d * (sum_q as f32),
            qs,
        });
    }
    Ok(blocks)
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

    #[test]
    fn deltanet_chunk_wy_prefill_matches_step_by_step_oracle() {
        let dk = 16;
        let dv = 12;
        for &seq_len in &[1_usize, 7, 16, 37, 73] {
            let init_state: Vec<f32> = (0..(dk * dv))
                .map(|i| ((i as f32) * 0.031).sin() * 0.1)
                .collect();
            let mut q: Vec<f32> = (0..(seq_len * dk))
                .map(|i| ((i as f32) * 0.071).cos() * 0.3)
                .collect();
            let mut k: Vec<f32> = (0..(seq_len * dk))
                .map(|i| ((i as f32) * 0.053).sin() * 0.3)
                .collect();
            // L2-normalize k per step (matching real Gated DeltaNet regime).
            l2_norm_heads_inplace(&mut q, seq_len, dk, 1e-6, 1.0 / (dk as f32).sqrt()).unwrap();
            l2_norm_heads_inplace(&mut k, seq_len, dk, 1e-6, 1.0).unwrap();
            let v: Vec<f32> = (0..(seq_len * dv))
                .map(|i| ((i as f32) * 0.029).cos() * 0.5)
                .collect();
            let decays: Vec<f32> = (0..seq_len)
                .map(|t| {
                    // Include an exact 0.0 reset edge case at t == 11.
                    if t == 11 {
                        0.0
                    } else {
                        0.75 + 0.2 * ((t as f32) * 0.17).sin()
                    }
                })
                .collect();
            let betas: Vec<f32> = (0..seq_len)
                .map(|t| 0.2 + 0.5 * ((t as f32) * 0.13).cos().abs())
                .collect();

            // Sequential step-by-step oracle
            let mut seq_state = init_state.clone();
            let mut seq_out = vec![0.0_f32; seq_len * dv];
            for t in 0..seq_len {
                deltanet_step_ref(
                    &mut seq_state,
                    &mut seq_out[t * dv..(t + 1) * dv],
                    &q[t * dk..(t + 1) * dk],
                    &k[t * dk..(t + 1) * dk],
                    &v[t * dv..(t + 1) * dv],
                    decays[t],
                    betas[t],
                )
                .unwrap();
            }

            // Chunkwise WY prefill (test small chunk_size=16 to exercise multi-chunk boundaries)
            let mut chunk_state = init_state;
            let mut chunk_out = vec![0.0_f32; seq_len * dv];
            deltanet_chunk_prefill_ref(
                &mut chunk_state,
                &mut chunk_out,
                &q,
                &k,
                &v,
                &decays,
                &betas,
                seq_len,
                dk,
                dv,
                16,
            )
            .unwrap();

            for (a, b) in seq_out.iter().zip(chunk_out.iter()) {
                assert!(
                    (a - b).abs() < 1e-4,
                    "chunk WY output mismatch at seq_len={seq_len}: seq={a} vs chunk={b}"
                );
            }
            for (a, b) in seq_state.iter().zip(chunk_state.iter()) {
                assert!(
                    (a - b).abs() < 1e-4,
                    "chunk WY state mismatch at seq_len={seq_len}: seq={a} vs chunk={b}"
                );
            }
        }
    }

    #[test]
    fn causal_conv1d_and_moe_router_behave_accurately() {
        // 2 channels, kernel_size = 4, weights = [1, 2, 3, 4] for both channels.
        let channels = 2;
        let k = 4;
        let mut conv_state = vec![0.0_f32; channels * (k - 1)];
        let weight = [1.0_f32, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0];
        let mut out = [0.0_f32; 2];

        // Step 0: x = [1, 2] -> 4 * x
        causal_conv1d_step(
            &mut out,
            &mut conv_state,
            &[1.0, 2.0],
            &weight,
            None,
            channels,
            k,
            false,
        )
        .unwrap();
        assert!((out[0] - 4.0).abs() < 1e-6);
        assert!((out[1] - 8.0).abs() < 1e-6);

        // Step 1: x = [10, 0] -> 3 * prev + 4 * curr
        causal_conv1d_step(
            &mut out,
            &mut conv_state,
            &[10.0, 0.0],
            &weight,
            None,
            channels,
            k,
            false,
        )
        .unwrap();
        assert!((out[0] - 43.0).abs() < 1e-6);
        assert!((out[1] - 6.0).abs() < 1e-6);

        // MoE router top-2 softmax with renormalization
        let routed =
            moe_router_topk(&[0.2, 2.5, -1.0, 1.5], 2, MoeRoutingMode::Softmax, true).unwrap();
        assert_eq!(routed.len(), 2);
        assert_eq!(routed[0].expert_idx, 1);
        assert_eq!(routed[1].expert_idx, 3);
        assert!((routed[0].weight + routed[1].weight - 1.0).abs() < 1e-6);
        assert!(routed[0].weight > routed[1].weight);
    }
}
