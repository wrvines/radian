use std::path::Path;

use radian_backend_cpu::dequant::dequantize_row;
use radian_backend_cpu::ops::{
    embedding_lookup, gqa_attention_decode, matvec_quant, rmsnorm, rope_inplace, silu_mul_inplace,
};
use radian_core::{ModelConfig, ModelFamily, RadianError, Result};
use radian_formats::{GgmlType, GgufFile};

/// Quantized 2D weight matrix stored in GGML row-major layout `[rows, cols]`.
#[derive(Debug, Clone)]
pub struct QuantMatrix {
    pub rows: usize,
    pub cols: usize,
    pub ggml_type: GgmlType,
    pub data: Vec<u8>,
}

/// Weights for one standard dense transformer block.
#[derive(Debug, Clone)]
pub struct DenseLayerWeights {
    pub attn_norm: Vec<f32>,
    pub wq: QuantMatrix,
    pub wk: QuantMatrix,
    pub wv: QuantMatrix,
    pub wo: QuantMatrix,
    pub bq: Option<Vec<f32>>,
    pub bk: Option<Vec<f32>>,
    pub bv: Option<Vec<f32>>,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub ffn_norm: Vec<f32>,
    pub w_gate: QuantMatrix,
    pub w_up: QuantMatrix,
    pub w_down: QuantMatrix,
}

/// Loaded Dense Transformer weights (Llama 3, Qwen 2.5/3, Mistral).
#[derive(Debug, Clone)]
pub struct DenseModel {
    pub config: ModelConfig,
    pub arch_name: String,
    pub neox_rope: bool,
    pub token_embd: QuantMatrix,
    pub layers: Vec<DenseLayerWeights>,
    pub output_norm: Vec<f32>,
    pub output_head: Option<QuantMatrix>,
}

/// Preallocated KV cache and scratch buffers for zero-allocation decode steps.
#[derive(Debug, Clone)]
pub struct DenseState {
    pub max_seq_len: usize,
    pub k_caches: Vec<Vec<f32>>,
    pub v_caches: Vec<Vec<f32>>,
    x: Vec<f32>,
    xb: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    proj_out: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    logits: Vec<f32>,
}

impl DenseState {
    pub fn new(cfg: &ModelConfig, max_seq_len: usize) -> Self {
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let cache_elems = max_seq_len * kv_dim;
        Self {
            max_seq_len,
            k_caches: (0..cfg.num_layers)
                .map(|_| vec![0.0_f32; cache_elems])
                .collect(),
            v_caches: (0..cfg.num_layers)
                .map(|_| vec![0.0_f32; cache_elems])
                .collect(),
            x: vec![0.0_f32; cfg.hidden_size],
            xb: vec![0.0_f32; cfg.hidden_size],
            q: vec![0.0_f32; q_dim],
            k: vec![0.0_f32; kv_dim],
            v: vec![0.0_f32; kv_dim],
            attn_out: vec![0.0_f32; q_dim],
            proj_out: vec![0.0_f32; cfg.hidden_size],
            gate: vec![0.0_f32; cfg.intermediate_size],
            up: vec![0.0_f32; cfg.intermediate_size],
            logits: vec![0.0_f32; cfg.vocab_size],
        }
    }

    pub fn logits(&self) -> &[f32] {
        &self.logits
    }
}

impl DenseModel {
    /// Load a Dense Transformer GGUF model into host quantized memory.
    pub fn load_gguf<P: AsRef<Path>>(path: P, gguf: &GgufFile) -> Result<Self> {
        let path = path.as_ref();
        let config = gguf.extract_model_config()?;
        if config.family != ModelFamily::Dense {
            return Err(RadianError::UnsupportedArch(format!(
                "DenseModel only executes Dense architectures (got {:?}; MoE/DeltaNet scheduled for Phase 2)",
                config.family
            )));
        }

        let arch_name = gguf.architecture().unwrap_or("llama").to_string();
        let neox_rope = uses_neox_rope(&arch_name);

        let token_embd = load_matrix(gguf, path, "token_embd.weight")?;
        let output_norm = load_vec_f32(gguf, path, "output_norm.weight")?;
        let output_head = if gguf.tensor("output.weight").is_some() {
            Some(load_matrix(gguf, path, "output.weight")?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(config.num_layers);
        for i in 0..config.num_layers {
            layers.push(DenseLayerWeights {
                attn_norm: load_vec_f32(gguf, path, &format!("blk.{i}.attn_norm.weight"))?,
                wq: load_matrix(gguf, path, &format!("blk.{i}.attn_q.weight"))?,
                wk: load_matrix(gguf, path, &format!("blk.{i}.attn_k.weight"))?,
                wv: load_matrix(gguf, path, &format!("blk.{i}.attn_v.weight"))?,
                wo: load_matrix(gguf, path, &format!("blk.{i}.attn_output.weight"))?,
                bq: load_optional_vec_f32(gguf, path, &format!("blk.{i}.attn_q.bias"))?,
                bk: load_optional_vec_f32(gguf, path, &format!("blk.{i}.attn_k.bias"))?,
                bv: load_optional_vec_f32(gguf, path, &format!("blk.{i}.attn_v.bias"))?,
                q_norm: load_optional_vec_f32(gguf, path, &format!("blk.{i}.attn_q_norm.weight"))?,
                k_norm: load_optional_vec_f32(gguf, path, &format!("blk.{i}.attn_k_norm.weight"))?,
                ffn_norm: load_vec_f32(gguf, path, &format!("blk.{i}.ffn_norm.weight"))?,
                w_gate: load_matrix(gguf, path, &format!("blk.{i}.ffn_gate.weight"))?,
                w_up: load_matrix(gguf, path, &format!("blk.{i}.ffn_up.weight"))?,
                w_down: load_matrix(gguf, path, &format!("blk.{i}.ffn_down.weight"))?,
            });
        }

        Ok(Self {
            config,
            arch_name,
            neox_rope,
            token_embd,
            layers,
            output_norm,
            output_head,
        })
    }

    /// Run one token through all transformer layers and compute output vocabulary logits.
    pub fn forward_token<'a>(
        &self,
        state: &'a mut DenseState,
        token_id: u32,
        pos: usize,
        num_threads: usize,
    ) -> Result<&'a [f32]> {
        self.prefill_token(state, token_id, pos, num_threads)?;
        let cfg = &self.config;
        rmsnorm(&mut state.xb, &state.x, &self.output_norm, cfg.rms_norm_eps)?;
        let head = self.output_head.as_ref().unwrap_or(&self.token_embd);
        run_matvec(&mut state.logits, head, &state.xb, num_threads)?;
        Ok(&state.logits)
    }

    /// Advance the model state for an intermediate prompt token, leaving logits unchanged.
    pub fn prefill_token(
        &self,
        state: &mut DenseState,
        token_id: u32,
        pos: usize,
        num_threads: usize,
    ) -> Result<()> {
        if pos >= state.max_seq_len {
            return Err(RadianError::InvalidShape(format!(
                "position {pos} exceeds state max_seq_len {}",
                state.max_seq_len
            )));
        }

        let cfg = &self.config;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;

        embedding_lookup(
            &mut state.x,
            &self.token_embd.data,
            self.token_embd.ggml_type,
            self.token_embd.cols,
            token_id,
        )?;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            rmsnorm(&mut state.xb, &state.x, &layer.attn_norm, cfg.rms_norm_eps)?;

            run_matvec(&mut state.q, &layer.wq, &state.xb, num_threads)?;
            run_matvec(&mut state.k, &layer.wk, &state.xb, num_threads)?;
            run_matvec(&mut state.v, &layer.wv, &state.xb, num_threads)?;

            if let Some(bias) = &layer.bq {
                add_inplace(&mut state.q, bias)?;
            }
            if let Some(bias) = &layer.bk {
                add_inplace(&mut state.k, bias)?;
            }
            if let Some(bias) = &layer.bv {
                add_inplace(&mut state.v, bias)?;
            }

            if let Some(qn) = &layer.q_norm {
                apply_head_rmsnorm(
                    &mut state.q,
                    cfg.num_attention_heads,
                    cfg.head_dim,
                    qn,
                    cfg.rms_norm_eps,
                )?;
            }
            if let Some(kn) = &layer.k_norm {
                apply_head_rmsnorm(
                    &mut state.k,
                    cfg.num_kv_heads,
                    cfg.head_dim,
                    kn,
                    cfg.rms_norm_eps,
                )?;
            }

            rope_inplace(
                &mut state.q,
                cfg.num_attention_heads,
                cfg.head_dim,
                pos,
                cfg.rope_theta,
                self.neox_rope,
            )?;
            rope_inplace(
                &mut state.k,
                cfg.num_kv_heads,
                cfg.head_dim,
                pos,
                cfg.rope_theta,
                self.neox_rope,
            )?;

            let cache_off = pos * kv_dim;
            state.k_caches[layer_idx][cache_off..cache_off + kv_dim].copy_from_slice(&state.k);
            state.v_caches[layer_idx][cache_off..cache_off + kv_dim].copy_from_slice(&state.v);

            gqa_attention_decode(
                &mut state.attn_out,
                &state.q,
                &state.k_caches[layer_idx],
                &state.v_caches[layer_idx],
                pos + 1,
                cfg.num_attention_heads,
                cfg.num_kv_heads,
                cfg.head_dim,
            )?;

            run_matvec(&mut state.proj_out, &layer.wo, &state.attn_out, num_threads)?;
            add_inplace(&mut state.x, &state.proj_out)?;

            rmsnorm(&mut state.xb, &state.x, &layer.ffn_norm, cfg.rms_norm_eps)?;
            run_matvec(&mut state.gate, &layer.w_gate, &state.xb, num_threads)?;
            run_matvec(&mut state.up, &layer.w_up, &state.xb, num_threads)?;
            silu_mul_inplace(&mut state.gate, &state.up)?;
            run_matvec(&mut state.proj_out, &layer.w_down, &state.gate, num_threads)?;
            add_inplace(&mut state.x, &state.proj_out)?;
        }
        Ok(())
    }

    /// Total in-memory weight footprint in bytes.
    pub fn weight_bytes(&self) -> usize {
        let mut total = self.token_embd.data.len() + self.output_norm.len() * 4;
        if let Some(head) = &self.output_head {
            total += head.data.len();
        }
        for l in &self.layers {
            total += l.attn_norm.len() * 4
                + l.ffn_norm.len() * 4
                + l.wq.data.len()
                + l.wk.data.len()
                + l.wv.data.len()
                + l.wo.data.len()
                + l.w_gate.data.len()
                + l.w_up.data.len()
                + l.w_down.data.len();
        }
        total
    }
}

fn uses_neox_rope(arch: &str) -> bool {
    let lower = arch.to_ascii_lowercase();
    lower.starts_with("qwen")
        || lower.starts_with("gemma")
        || lower.starts_with("phi")
        || lower.contains("neox")
        || lower.contains("stablelm")
}

fn run_matvec(out: &mut [f32], mat: &QuantMatrix, x: &[f32], num_threads: usize) -> Result<()> {
    matvec_quant(
        out,
        &mat.data,
        mat.ggml_type,
        mat.rows,
        mat.cols,
        x,
        num_threads,
    )
}

fn add_inplace(dst: &mut [f32], rhs: &[f32]) -> Result<()> {
    if dst.len() != rhs.len() {
        return Err(RadianError::InvalidShape(format!(
            "vector add length mismatch: {} vs {}",
            dst.len(),
            rhs.len()
        )));
    }
    for (a, &b) in dst.iter_mut().zip(rhs.iter()) {
        *a += b;
    }
    Ok(())
}

fn apply_head_rmsnorm(
    vec: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    weight: &[f32],
    eps: f32,
) -> Result<()> {
    let mut tmp = vec![0.0_f32; head_dim];
    for h in 0..num_heads {
        let slice = &mut vec[h * head_dim..(h + 1) * head_dim];
        rmsnorm(&mut tmp, slice, weight, eps)?;
        slice.copy_from_slice(&tmp);
    }
    Ok(())
}

fn load_matrix(gguf: &GgufFile, path: &Path, name: &str) -> Result<QuantMatrix> {
    let info = gguf
        .tensor(name)
        .ok_or_else(|| RadianError::InvalidConfig(format!("missing tensor '{name}'")))?;
    if info.dims.len() != 2 {
        return Err(RadianError::InvalidShape(format!(
            "expected 2D matrix for '{name}', got {:?}",
            info.dims
        )));
    }
    // GGML stores dims in [ne0 (cols), ne1 (rows)] order.
    let cols = usize::try_from(info.dims[0])
        .map_err(|_| RadianError::InvalidShape(format!("cols overflow for '{name}'")))?;
    let rows = usize::try_from(info.dims[1])
        .map_err(|_| RadianError::InvalidShape(format!("rows overflow for '{name}'")))?;
    let data = gguf.read_tensor_bytes(path, info)?;
    Ok(QuantMatrix {
        rows,
        cols,
        ggml_type: info.ggml_type,
        data,
    })
}

fn load_vec_f32(gguf: &GgufFile, path: &Path, name: &str) -> Result<Vec<f32>> {
    let info = gguf
        .tensor(name)
        .ok_or_else(|| RadianError::InvalidConfig(format!("missing tensor '{name}'")))?;
    let elems = usize::try_from(info.num_elements())
        .map_err(|_| RadianError::InvalidShape(format!("element count overflow for '{name}'")))?;
    let raw = gguf.read_tensor_bytes(path, info)?;
    let mut out = vec![0.0_f32; elems];
    dequantize_row(&raw, info.ggml_type, elems, &mut out)?;
    Ok(out)
}

fn load_optional_vec_f32(gguf: &GgufFile, path: &Path, name: &str) -> Result<Option<Vec<f32>>> {
    if gguf.tensor(name).is_none() {
        return Ok(None);
    }
    Ok(Some(load_vec_f32(gguf, path, name)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampler::{Sampler, SamplingConfig};
    use radian_core::LayerKind;

    fn f32_matrix(rows: usize, cols: usize, scale: f32) -> QuantMatrix {
        let mut data = Vec::with_capacity(rows * cols * 4);
        for r in 0..rows {
            for c in 0..cols {
                let val = (((r * 7 + c * 13) % 19) as f32 - 9.0) * scale;
                data.extend_from_slice(&val.to_le_bytes());
            }
        }
        QuantMatrix {
            rows,
            cols,
            ggml_type: GgmlType::F32,
            data,
        }
    }

    fn synth_dense_model() -> DenseModel {
        let cfg = ModelConfig {
            family: ModelFamily::Dense,
            vocab_size: 16,
            hidden_size: 8,
            num_layers: 2,
            num_attention_heads: 2,
            num_kv_heads: 1,
            head_dim: 4,
            intermediate_size: 16,
            max_context_len: 32,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            layer_schedule: vec![LayerKind::FullAttention; 2],
            num_experts: 0,
            num_active_experts: 0,
            num_shared_experts: 0,
            mtp_heads: 0,
            deltanet_head_dim: 0,
            deltanet_conv_kernel: 0,
        };

        let make_layer = || DenseLayerWeights {
            attn_norm: vec![1.0; 8],
            wq: f32_matrix(8, 8, 0.05),
            wk: f32_matrix(4, 8, 0.05),
            wv: f32_matrix(4, 8, 0.05),
            wo: f32_matrix(8, 8, 0.05),
            bq: None,
            bk: None,
            bv: None,
            q_norm: Some(vec![1.0; 4]),
            k_norm: Some(vec![1.0; 4]),
            ffn_norm: vec![1.0; 8],
            w_gate: f32_matrix(16, 8, 0.05),
            w_up: f32_matrix(16, 8, 0.05),
            w_down: f32_matrix(8, 16, 0.05),
        };

        DenseModel {
            config: cfg,
            arch_name: "qwen3".to_string(),
            neox_rope: true,
            token_embd: f32_matrix(16, 8, 0.1),
            layers: vec![make_layer(), make_layer()],
            output_norm: vec![1.0; 8],
            output_head: None,
        }
    }

    #[test]
    fn state_only_prefill_matches_dense_forward() {
        let mut model = synth_dense_model();
        // Exercise a separate output projection as well as tied embeddings.
        for head in [None, Some(f32_matrix(16, 8, 0.2))] {
            model.output_head = head;
            let mut reference = DenseState::new(&model.config, 4);
            let mut state = DenseState::new(&model.config, 4);
            state.logits.fill(-42.0);
            for (pos, token) in [1, 4].into_iter().enumerate() {
                model.forward_token(&mut reference, token, pos, 1).unwrap();
                model.prefill_token(&mut state, token, pos, 1).unwrap();
                assert_eq!(state.logits(), &[-42.0; 16]);
            }
            assert_eq!(state.k_caches, reference.k_caches);
            assert_eq!(state.v_caches, reference.v_caches);
            for (pos, token) in [(2, 7), (3, 3)] {
                let expected = model.forward_token(&mut reference, token, pos, 1).unwrap();
                assert_eq!(
                    model.forward_token(&mut state, token, pos, 1).unwrap(),
                    expected
                );
            }
            assert!(model.prefill_token(&mut state, 1, 4, 1).is_err());
        }
    }

    #[test]
    fn runs_end_to_end_dense_prefill_and_decode() {
        let model = synth_dense_model();
        let cfg = &model.config;
        let mut state = DenseState::new(cfg, 32);
        let mut sampler = Sampler::new(SamplingConfig::default());

        // Prefill 3 prompt tokens, then decode 4 tokens.
        let mut next_tok = 0_u32;
        for (pos, &tok) in [1_u32, 4, 7].iter().enumerate() {
            let logits = model.forward_token(&mut state, tok, pos, 1).unwrap();
            assert!(logits.iter().all(|v| v.is_finite()));
            next_tok = sampler.sample(logits);
        }

        for step in 0..4 {
            let logits = model
                .forward_token(&mut state, next_tok, 3 + step, 1)
                .unwrap();
            assert!(logits.iter().all(|v| v.is_finite()));
            next_tok = sampler.sample(logits);
            assert!((next_tok as usize) < cfg.vocab_size);
        }
    }
}
