use std::path::Path;

use radian_backend_cpu::dequant::{dequantize_row, row_bytes};
use radian_backend_cpu::ops::{
    axpy_inplace, causal_conv1d_step, deltanet_multihead_step_ref, embedding_lookup, gated_rmsnorm,
    gqa_attention_decode, l2_norm_heads_inplace, matvec_quant, moe_router_topk, rmsnorm,
    rope_inplace, silu_mul_inplace, MoeRoutingMode,
};
use radian_core::{LayerKind, ModelConfig, RadianError, Result};
use radian_formats::{GgmlType, GgufFile};
use radian_state::{CheckpointId, HybridStateConfig, HybridStateManager, DEFAULT_KV_BLOCK_SIZE};

use crate::dense::QuantMatrix;

/// Contiguous bank of `num_experts` quantized 2D weight matrices (`[rows, cols]` each).
///
/// Supports both GGML packed 3D expert tensors (`blk.L.ffn_gate_exps.weight` with dims
/// `[cols, rows, num_experts]`) and unpacked per-expert tensors (`blk.L.ffn_gate.<E>.weight`).
#[derive(Debug, Clone)]
pub struct ExpertBank {
    pub num_experts: usize,
    pub rows: usize,
    pub cols: usize,
    pub ggml_type: GgmlType,
    pub expert_stride_bytes: usize,
    pub data: Vec<u8>,
}

impl ExpertBank {
    pub fn expert_slice(&self, expert_idx: usize) -> Result<&[u8]> {
        if expert_idx >= self.num_experts {
            return Err(RadianError::InvalidShape(format!(
                "expert_idx {expert_idx} out of bounds (num_experts={})",
                self.num_experts
            )));
        }
        let start = expert_idx * self.expert_stride_bytes;
        let end = start + self.expert_stride_bytes;
        Ok(&self.data[start..end])
    }
}

/// Standard Attention / GQA mixer weights (used in FullAttention / SparseAttention layers).
#[derive(Debug, Clone)]
pub struct AttentionMixerWeights {
    pub wq: QuantMatrix,
    pub wk: QuantMatrix,
    pub wv: QuantMatrix,
    pub wo: QuantMatrix,
    pub bq: Option<Vec<f32>>,
    pub bk: Option<Vec<f32>>,
    pub bv: Option<Vec<f32>>,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
}

/// Gated DeltaNet linear-attention mixer weights (Qwen3-Next / Qwen3.5 / Qwen4-35B-A3B / Inkling).
#[derive(Debug, Clone)]
pub struct DeltaNetMixerWeights {
    pub num_heads: usize,
    pub head_dim_k: usize,
    pub head_dim_v: usize,
    pub conv_kernel: usize,
    /// Projects `hidden_size -> conv_dim` (`num_heads * (2 * dk + dv)` for Q, K, V).
    pub w_qkv: QuantMatrix,
    /// Optional output gate projection `hidden_size -> num_heads * dv` for gated RMSNorm.
    pub w_z: Option<QuantMatrix>,
    /// Decay projection `hidden_size -> num_heads`.
    pub w_alpha: QuantMatrix,
    /// Update rate projection `hidden_size -> num_heads`.
    pub w_beta: QuantMatrix,
    /// Log-decay scale parameter `A_log[num_heads]` (decay = exp(-exp(A_log[h]) * softplus(a + dt_bias))).
    pub a_log: Vec<f32>,
    /// Per-head decay bias `dt_bias[num_heads]`.
    pub dt_bias: Vec<f32>,
    /// Depthwise causal conv1d weights `[conv_dim * conv_kernel]`.
    pub conv_weight: Vec<f32>,
    /// Optional depthwise causal conv1d bias `[conv_dim]`.
    pub conv_bias: Option<Vec<f32>>,
    /// Per-head (or full) RMSNorm weight applied after DeltaNet readout.
    pub norm_weight: Vec<f32>,
    /// Output projection `num_heads * dv -> hidden_size`.
    pub w_out: QuantMatrix,
}

impl DeltaNetMixerWeights {
    pub fn qk_dim(&self) -> usize {
        self.num_heads * self.head_dim_k
    }

    pub fn v_dim(&self) -> usize {
        self.num_heads * self.head_dim_v
    }

    pub fn conv_dim(&self) -> usize {
        self.qk_dim() * 2 + self.v_dim()
    }
}

/// Sequence mixer for a single transformer block.
#[derive(Debug, Clone)]
pub enum SequenceMixerWeights {
    Attention(AttentionMixerWeights),
    GatedDeltaNet(DeltaNetMixerWeights),
}

/// Dense SwiGLU feed-forward block weights.
#[derive(Debug, Clone)]
pub struct DenseFfnWeights {
    pub w_gate: QuantMatrix,
    pub w_up: QuantMatrix,
    pub w_down: QuantMatrix,
}

/// Always-active shared expert weights (pinned in Tier 0 Resident Spine).
#[derive(Debug, Clone)]
pub struct SharedExpertWeights {
    pub w_gate: QuantMatrix,
    pub w_up: QuantMatrix,
    pub w_down: QuantMatrix,
    /// Optional scalar sigmoid gate projection `[hidden_size]` (Qwen3-Next / Qwen3.5).
    pub gate_inp: Option<Vec<f32>>,
}

/// Sparse Mixture-of-Experts FFN weights (router + routed expert banks + optional shared expert).
#[derive(Debug, Clone)]
pub struct MoeFfnWeights {
    pub num_experts: usize,
    pub num_active_experts: usize,
    pub routing_mode: MoeRoutingMode,
    pub renormalize_topk: bool,
    pub router: QuantMatrix,
    pub experts_gate: ExpertBank,
    pub experts_up: ExpertBank,
    pub experts_down: ExpertBank,
    pub shared_expert: Option<SharedExpertWeights>,
}

/// Feed-forward block kind (Dense or Sparse MoE).
#[derive(Debug, Clone)]
pub enum FfnWeights {
    Dense(DenseFfnWeights),
    Moe(Box<MoeFfnWeights>),
}

/// Weights for one transformer layer in a Hybrid DeltaNet / MoE / Dense model.
#[derive(Debug, Clone)]
pub struct HybridLayerWeights {
    pub attn_norm: Vec<f32>,
    pub mixer: SequenceMixerWeights,
    pub ffn_norm: Vec<f32>,
    pub ffn: FfnWeights,
}

/// Unified CPU model runner supporting Standard MoE (Qwen3-MoE, Mixtral) and
/// Hybrid Linear-Attention + MoE (Qwen3-Next, Qwen3.5, Qwen4-35B-A3B, Inkling 2 Mini).
#[derive(Debug, Clone)]
pub struct HybridModel {
    pub config: ModelConfig,
    pub arch_name: String,
    pub neox_rope: bool,
    pub token_embd: QuantMatrix,
    pub layers: Vec<HybridLayerWeights>,
    pub output_norm: Vec<f32>,
    pub output_head: Option<QuantMatrix>,
}

/// Preallocated inference state for [`HybridModel`], backed by [`HybridStateManager`].
#[derive(Debug, Clone)]
pub struct HybridState {
    pub max_seq_len: usize,
    pub manager: HybridStateManager,
    x: Vec<f32>,
    xb: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    k_contig: Vec<f32>,
    v_contig: Vec<f32>,
    // Gated DeltaNet scratch
    dn_qkv_in: Vec<f32>,
    dn_qkv_conv: Vec<f32>,
    dn_z: Vec<f32>,
    dn_alpha_raw: Vec<f32>,
    dn_beta_raw: Vec<f32>,
    dn_decays: Vec<f32>,
    dn_betas: Vec<f32>,
    dn_out: Vec<f32>,
    dn_norm_out: Vec<f32>,
    // FFN / MoE scratch
    proj_out: Vec<f32>,
    moe_accum: Vec<f32>,
    router_logits: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    shared_gate: Vec<f32>,
    shared_up: Vec<f32>,
    logits: Vec<f32>,
}

impl HybridState {
    pub fn new(model: &HybridModel, max_seq_len: usize, max_checkpoints: usize) -> Result<Self> {
        let cfg = &model.config;
        let kv_dim = (cfg.num_kv_heads * cfg.head_dim).max(1);
        let q_dim = (cfg.num_attention_heads * cfg.head_dim).max(1);

        // Inspect actual DeltaNet dimensions from layers (or fall back to ModelConfig).
        let (dn_heads, dn_dk, dn_dv, dn_conv_dim, dn_conv_k) = model
            .layers
            .iter()
            .find_map(|l| match &l.mixer {
                SequenceMixerWeights::GatedDeltaNet(dn) => Some((
                    dn.num_heads,
                    dn.head_dim_k,
                    dn.head_dim_v,
                    dn.conv_dim(),
                    dn.conv_kernel,
                )),
                SequenceMixerWeights::Attention(_) => None,
            })
            .unwrap_or_else(|| {
                let hd = cfg.deltanet_head_dim.max(cfg.head_dim).max(1);
                let nh = cfg.num_attention_heads.max(1);
                (nh, hd, hd, nh * hd * 3, cfg.deltanet_conv_kernel.max(1))
            });

        let kv_layers = cfg.num_kv_attention_layers();
        let blocks_per_layer = max_seq_len.div_ceil(DEFAULT_KV_BLOCK_SIZE).max(1);
        let cow_headroom = kv_layers * (max_checkpoints.max(1) + 2);
        let state_cfg = HybridStateConfig {
            layer_schedule: cfg.layer_schedule.clone(),
            kv_dim,
            kv_block_size: DEFAULT_KV_BLOCK_SIZE,
            max_kv_blocks: (kv_layers * blocks_per_layer + cow_headroom).max(1),
            deltanet_heads: dn_heads,
            deltanet_head_dim_k: dn_dk,
            deltanet_head_dim_v: dn_dv,
            deltanet_conv_dim: dn_conv_dim,
            deltanet_conv_kernel: dn_conv_k,
            max_checkpoints: max_checkpoints.max(1),
        };
        let manager = HybridStateManager::new(&state_cfg)?;

        let max_ffn_inter = model
            .layers
            .iter()
            .map(|l| match &l.ffn {
                FfnWeights::Dense(d) => d.w_gate.rows,
                FfnWeights::Moe(m) => m.experts_gate.rows,
            })
            .max()
            .unwrap_or(cfg.intermediate_size)
            .max(1);

        let max_shared_inter = model
            .layers
            .iter()
            .filter_map(|l| match &l.ffn {
                FfnWeights::Moe(m) => m.shared_expert.as_ref().map(|s| s.w_gate.rows),
                FfnWeights::Dense(_) => None,
            })
            .max()
            .unwrap_or(1)
            .max(1);

        let max_experts = model
            .layers
            .iter()
            .filter_map(|l| match &l.ffn {
                FfnWeights::Moe(m) => Some(m.num_experts),
                FfnWeights::Dense(_) => None,
            })
            .max()
            .unwrap_or(1)
            .max(1);

        let dn_v_dim = dn_heads * dn_dv;

        Ok(Self {
            max_seq_len,
            manager,
            x: vec![0.0_f32; cfg.hidden_size],
            xb: vec![0.0_f32; cfg.hidden_size],
            q: vec![0.0_f32; q_dim],
            k: vec![0.0_f32; kv_dim],
            v: vec![0.0_f32; kv_dim],
            attn_out: vec![0.0_f32; q_dim],
            k_contig: vec![0.0_f32; max_seq_len * kv_dim],
            v_contig: vec![0.0_f32; max_seq_len * kv_dim],
            dn_qkv_in: vec![0.0_f32; dn_conv_dim],
            dn_qkv_conv: vec![0.0_f32; dn_conv_dim],
            dn_z: vec![0.0_f32; dn_v_dim],
            dn_alpha_raw: vec![0.0_f32; dn_heads],
            dn_beta_raw: vec![0.0_f32; dn_heads],
            dn_decays: vec![0.0_f32; dn_heads],
            dn_betas: vec![0.0_f32; dn_heads],
            dn_out: vec![0.0_f32; dn_v_dim],
            dn_norm_out: vec![0.0_f32; dn_v_dim],
            proj_out: vec![0.0_f32; cfg.hidden_size],
            moe_accum: vec![0.0_f32; cfg.hidden_size],
            router_logits: vec![0.0_f32; max_experts],
            gate: vec![0.0_f32; max_ffn_inter],
            up: vec![0.0_f32; max_ffn_inter],
            shared_gate: vec![0.0_f32; max_shared_inter],
            shared_up: vec![0.0_f32; max_shared_inter],
            logits: vec![0.0_f32; cfg.vocab_size],
        })
    }

    pub fn logits(&self) -> &[f32] {
        &self.logits
    }

    /// Snapshot both paged KV tables and all Gated DeltaNet `(S_t, conv_buf)` slabs.
    pub fn checkpoint(&mut self) -> CheckpointId {
        self.manager.checkpoint()
    }

    /// Bit-exact rollback of paged KV tables and Gated DeltaNet recurrent states.
    pub fn rollback(&mut self, checkpoint_id: CheckpointId) -> Result<()> {
        self.manager.rollback(checkpoint_id)
    }
}

impl HybridModel {
    /// Load a Standard MoE or Hybrid Gated DeltaNet + MoE GGUF model into host quantized memory.
    pub fn load_gguf<P: AsRef<Path>>(path: P, gguf: &GgufFile) -> Result<Self> {
        let path = path.as_ref();
        let config = gguf.extract_model_config()?;
        let arch_name = gguf.architecture().unwrap_or("qwen3moe").to_string();
        let neox_rope = uses_neox_rope(&arch_name);
        let sigmoid_routing = arch_name.to_ascii_lowercase().starts_with("deepseek");

        let token_embd = load_matrix(gguf, path, "token_embd.weight")?;
        let output_norm = load_vec_f32(gguf, path, "output_norm.weight")?;
        let output_head = if gguf.tensor("output.weight").is_some() {
            Some(load_matrix(gguf, path, "output.weight")?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(config.num_layers);
        for i in 0..config.num_layers {
            let attn_norm = load_vec_f32(gguf, path, &format!("blk.{i}.attn_norm.weight"))?;
            let ffn_norm = load_vec_f32_any(
                gguf,
                path,
                &[
                    &format!("blk.{i}.ffn_norm.weight"),
                    &format!("blk.{i}.post_attention_norm.weight"),
                ],
            )?;

            let mixer = match config.layer_schedule[i] {
                LayerKind::GatedDeltaNet => SequenceMixerWeights::GatedDeltaNet(
                    load_deltanet_layer(gguf, path, i, &config)?,
                ),
                LayerKind::FullAttention | LayerKind::SparseAttention | LayerKind::MlaAttention => {
                    SequenceMixerWeights::Attention(AttentionMixerWeights {
                        wq: load_matrix(gguf, path, &format!("blk.{i}.attn_q.weight"))?,
                        wk: load_matrix(gguf, path, &format!("blk.{i}.attn_k.weight"))?,
                        wv: load_matrix(gguf, path, &format!("blk.{i}.attn_v.weight"))?,
                        wo: load_matrix(gguf, path, &format!("blk.{i}.attn_output.weight"))?,
                        bq: load_optional_vec_f32(gguf, path, &format!("blk.{i}.attn_q.bias"))?,
                        bk: load_optional_vec_f32(gguf, path, &format!("blk.{i}.attn_k.bias"))?,
                        bv: load_optional_vec_f32(gguf, path, &format!("blk.{i}.attn_v.bias"))?,
                        q_norm: load_optional_vec_f32(
                            gguf,
                            path,
                            &format!("blk.{i}.attn_q_norm.weight"),
                        )?,
                        k_norm: load_optional_vec_f32(
                            gguf,
                            path,
                            &format!("blk.{i}.attn_k_norm.weight"),
                        )?,
                    })
                }
            };

            let ffn = if gguf
                .tensor(&format!("blk.{i}.ffn_gate_inp.weight"))
                .is_some()
            {
                FfnWeights::Moe(Box::new(load_moe_ffn(
                    gguf,
                    path,
                    i,
                    &config,
                    sigmoid_routing,
                )?))
            } else {
                FfnWeights::Dense(DenseFfnWeights {
                    w_gate: load_matrix(gguf, path, &format!("blk.{i}.ffn_gate.weight"))?,
                    w_up: load_matrix(gguf, path, &format!("blk.{i}.ffn_up.weight"))?,
                    w_down: load_matrix(gguf, path, &format!("blk.{i}.ffn_down.weight"))?,
                })
            };

            layers.push(HybridLayerWeights {
                attn_norm,
                mixer,
                ffn_norm,
                ffn,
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

    /// Execute one token across all hybrid layers (Gated DeltaNet + Attention + MoE) on CPU.
    pub fn forward_token<'a>(
        &self,
        state: &'a mut HybridState,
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
        state: &mut HybridState,
        token_id: u32,
        pos: usize,
        num_threads: usize,
    ) -> Result<()> {
        if pos >= state.max_seq_len {
            return Err(RadianError::InvalidShape(format!(
                "position {pos} exceeds HybridState max_seq_len {}",
                state.max_seq_len
            )));
        }

        let cfg = &self.config;
        embedding_lookup(
            &mut state.x,
            &self.token_embd.data,
            self.token_embd.ggml_type,
            self.token_embd.cols,
            token_id,
        )?;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            rmsnorm(&mut state.xb, &state.x, &layer.attn_norm, cfg.rms_norm_eps)?;

            match &layer.mixer {
                SequenceMixerWeights::Attention(attn) => {
                    run_attention_layer(
                        state,
                        layer_idx,
                        attn,
                        cfg,
                        pos,
                        self.neox_rope,
                        num_threads,
                    )?;
                }
                SequenceMixerWeights::GatedDeltaNet(dn) => {
                    run_deltanet_layer(state, layer_idx, dn, cfg.rms_norm_eps, num_threads)?;
                }
            }
            add_inplace(&mut state.x, &state.proj_out)?;

            rmsnorm(&mut state.xb, &state.x, &layer.ffn_norm, cfg.rms_norm_eps)?;
            match &layer.ffn {
                FfnWeights::Dense(ffn) => {
                    let inter = ffn.w_gate.rows;
                    run_matvec(
                        &mut state.gate[..inter],
                        &ffn.w_gate,
                        &state.xb,
                        num_threads,
                    )?;
                    run_matvec(&mut state.up[..inter], &ffn.w_up, &state.xb, num_threads)?;
                    silu_mul_inplace(&mut state.gate[..inter], &state.up[..inter])?;
                    run_matvec(
                        &mut state.proj_out,
                        &ffn.w_down,
                        &state.gate[..inter],
                        num_threads,
                    )?;
                    add_inplace(&mut state.x, &state.proj_out)?;
                }
                FfnWeights::Moe(moe) => {
                    run_moe_ffn(state, moe, num_threads)?;
                    add_inplace(&mut state.x, &state.moe_accum)?;
                }
            }
        }

        if pos + 1 > state.manager.seq_len() {
            state.manager.set_seq_len(pos + 1);
        }
        Ok(())
    }

    /// Total in-memory weight footprint in bytes (Resident Spine + Routed Experts).
    pub fn weight_bytes(&self) -> usize {
        let mut total = self.token_embd.data.len() + self.output_norm.len() * 4;
        if let Some(head) = &self.output_head {
            total += head.data.len();
        }
        for l in &self.layers {
            total += l.attn_norm.len() * 4 + l.ffn_norm.len() * 4;
            match &l.mixer {
                SequenceMixerWeights::Attention(a) => {
                    total += a.wq.data.len() + a.wk.data.len() + a.wv.data.len() + a.wo.data.len();
                }
                SequenceMixerWeights::GatedDeltaNet(d) => {
                    total += d.w_qkv.data.len()
                        + d.w_z.as_ref().map_or(0, |m| m.data.len())
                        + d.w_alpha.data.len()
                        + d.w_beta.data.len()
                        + d.w_out.data.len()
                        + (d.a_log.len()
                            + d.dt_bias.len()
                            + d.conv_weight.len()
                            + d.norm_weight.len())
                            * 4;
                }
            }
            match &l.ffn {
                FfnWeights::Dense(f) => {
                    total += f.w_gate.data.len() + f.w_up.data.len() + f.w_down.data.len();
                }
                FfnWeights::Moe(m) => {
                    total += m.router.data.len()
                        + m.experts_gate.data.len()
                        + m.experts_up.data.len()
                        + m.experts_down.data.len();
                    if let Some(sh) = &m.shared_expert {
                        total += sh.w_gate.data.len() + sh.w_up.data.len() + sh.w_down.data.len();
                    }
                }
            }
        }
        total
    }
}

fn run_attention_layer(
    state: &mut HybridState,
    layer_idx: usize,
    attn: &AttentionMixerWeights,
    cfg: &ModelConfig,
    pos: usize,
    neox_rope: bool,
    num_threads: usize,
) -> Result<()> {
    run_matvec(&mut state.q, &attn.wq, &state.xb, num_threads)?;
    run_matvec(&mut state.k, &attn.wk, &state.xb, num_threads)?;
    run_matvec(&mut state.v, &attn.wv, &state.xb, num_threads)?;

    if let Some(bias) = &attn.bq {
        add_inplace(&mut state.q, bias)?;
    }
    if let Some(bias) = &attn.bk {
        add_inplace(&mut state.k, bias)?;
    }
    if let Some(bias) = &attn.bv {
        add_inplace(&mut state.v, bias)?;
    }

    if let Some(qn) = &attn.q_norm {
        apply_head_rmsnorm(
            &mut state.q,
            cfg.num_attention_heads,
            cfg.head_dim,
            qn,
            cfg.rms_norm_eps,
        )?;
    }
    if let Some(kn) = &attn.k_norm {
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
        neox_rope,
    )?;
    rope_inplace(
        &mut state.k,
        cfg.num_kv_heads,
        cfg.head_dim,
        pos,
        cfg.rope_theta,
        neox_rope,
    )?;

    state.manager.write_kv(layer_idx, pos, &state.k, &state.v)?;
    let seq_len = pos + 1;
    let kv_elems = seq_len * cfg.num_kv_heads * cfg.head_dim;
    state.manager.gather_kv_contiguous(
        layer_idx,
        seq_len,
        &mut state.k_contig[..kv_elems],
        &mut state.v_contig[..kv_elems],
    )?;

    gqa_attention_decode(
        &mut state.attn_out,
        &state.q,
        &state.k_contig[..kv_elems],
        &state.v_contig[..kv_elems],
        seq_len,
        cfg.num_attention_heads,
        cfg.num_kv_heads,
        cfg.head_dim,
    )?;

    run_matvec(&mut state.proj_out, &attn.wo, &state.attn_out, num_threads)
}

fn run_deltanet_layer(
    state: &mut HybridState,
    layer_idx: usize,
    dn: &DeltaNetMixerWeights,
    rms_norm_eps: f32,
    num_threads: usize,
) -> Result<()> {
    let conv_dim = dn.conv_dim();
    let qk_dim = dn.qk_dim();
    let v_dim = dn.v_dim();

    run_matvec(
        &mut state.dn_qkv_in[..conv_dim],
        &dn.w_qkv,
        &state.xb,
        num_threads,
    )?;
    if let Some(w_z) = &dn.w_z {
        run_matvec(&mut state.dn_z[..v_dim], w_z, &state.xb, num_threads)?;
    }
    run_matvec(
        &mut state.dn_alpha_raw[..dn.num_heads],
        &dn.w_alpha,
        &state.xb,
        num_threads,
    )?;
    run_matvec(
        &mut state.dn_beta_raw[..dn.num_heads],
        &dn.w_beta,
        &state.xb,
        num_threads,
    )?;

    // Compute per-head gated decay alpha_h in (0, 1] and update rate beta_h in (0, 1).
    for h in 0..dn.num_heads {
        let a_val = state.dn_alpha_raw[h] + dn.dt_bias[h];
        let softplus_a = if a_val > 20.0 {
            a_val
        } else {
            (1.0_f32 + a_val.exp()).ln()
        };
        let g_log = -dn.a_log[h].exp() * softplus_a;
        state.dn_decays[h] = g_log.exp().clamp(0.0, 1.0);
        state.dn_betas[h] = 1.0_f32 / (1.0_f32 + (-state.dn_beta_raw[h]).exp());
    }

    // Causal depthwise conv1d + SiLU on concatenated [q, k, v] channels.
    {
        let slab = state.manager.deltanet_slab_mut(layer_idx)?;
        causal_conv1d_step(
            &mut state.dn_qkv_conv[..conv_dim],
            slab.conv_state_mut(),
            &state.dn_qkv_in[..conv_dim],
            &dn.conv_weight,
            dn.conv_bias.as_deref(),
            conv_dim,
            dn.conv_kernel,
            true,
        )?;
    }

    // Split [q, k, v] and L2-normalize q (with 1/sqrt(dk) scale) and k.
    let (q_slice, rest) = state.dn_qkv_conv[..conv_dim].split_at_mut(qk_dim);
    let (k_slice, v_slice) = rest.split_at_mut(qk_dim);
    let q_scale = 1.0_f32 / (dn.head_dim_k as f32).sqrt();
    l2_norm_heads_inplace(q_slice, dn.num_heads, dn.head_dim_k, 1e-6, q_scale)?;
    l2_norm_heads_inplace(k_slice, dn.num_heads, dn.head_dim_k, 1e-6, 1.0)?;

    // Multi-head recurrent Delta Rule update in-place on the layer slab.
    {
        let slab = state.manager.deltanet_slab_mut(layer_idx)?;
        deltanet_multihead_step_ref(
            slab.recurrent_state_mut(),
            &mut state.dn_out[..v_dim],
            q_slice,
            k_slice,
            v_slice,
            &state.dn_decays[..dn.num_heads],
            &state.dn_betas[..dn.num_heads],
            dn.num_heads,
            dn.head_dim_k,
            dn.head_dim_v,
        )?;
    }

    // Apply gated RMSNorm (if w_z present) or standard per-head RMSNorm.
    if dn.w_z.is_some() {
        gated_rmsnorm(
            &mut state.dn_norm_out[..v_dim],
            &state.dn_out[..v_dim],
            &state.dn_z[..v_dim],
            &dn.norm_weight,
            dn.num_heads,
            dn.head_dim_v,
            rms_norm_eps,
        )?;
    } else {
        let per_head = dn.norm_weight.len() == dn.head_dim_v;
        for h in 0..dn.num_heads {
            let base = h * dn.head_dim_v;
            let w = if per_head {
                &dn.norm_weight[..]
            } else {
                &dn.norm_weight[base..base + dn.head_dim_v]
            };
            rmsnorm(
                &mut state.dn_norm_out[base..base + dn.head_dim_v],
                &state.dn_out[base..base + dn.head_dim_v],
                w,
                rms_norm_eps,
            )?;
        }
    }

    run_matvec(
        &mut state.proj_out,
        &dn.w_out,
        &state.dn_norm_out[..v_dim],
        num_threads,
    )
}

fn run_moe_ffn(state: &mut HybridState, moe: &MoeFfnWeights, num_threads: usize) -> Result<()> {
    let n_exp = moe.num_experts;
    run_matvec(
        &mut state.router_logits[..n_exp],
        &moe.router,
        &state.xb,
        num_threads,
    )?;

    let routed = moe_router_topk(
        &state.router_logits[..n_exp],
        moe.num_active_experts,
        moe.routing_mode,
        moe.renormalize_topk,
    )?;

    state.moe_accum.fill(0.0);
    let inter = moe.experts_gate.rows;
    let hidden = moe.experts_down.rows;

    for choice in routed {
        let e = choice.expert_idx;
        let gate_bytes = moe.experts_gate.expert_slice(e)?;
        let up_bytes = moe.experts_up.expert_slice(e)?;
        let down_bytes = moe.experts_down.expert_slice(e)?;

        matvec_quant(
            &mut state.gate[..inter],
            gate_bytes,
            moe.experts_gate.ggml_type,
            inter,
            moe.experts_gate.cols,
            &state.xb,
            num_threads,
        )?;
        matvec_quant(
            &mut state.up[..inter],
            up_bytes,
            moe.experts_up.ggml_type,
            inter,
            moe.experts_up.cols,
            &state.xb,
            num_threads,
        )?;
        silu_mul_inplace(&mut state.gate[..inter], &state.up[..inter])?;
        matvec_quant(
            &mut state.proj_out[..hidden],
            down_bytes,
            moe.experts_down.ggml_type,
            hidden,
            moe.experts_down.cols,
            &state.gate[..inter],
            num_threads,
        )?;
        axpy_inplace(
            &mut state.moe_accum[..hidden],
            &state.proj_out[..hidden],
            choice.weight,
        )?;
    }

    if let Some(shared) = &moe.shared_expert {
        let s_inter = shared.w_gate.rows;
        run_matvec(
            &mut state.shared_gate[..s_inter],
            &shared.w_gate,
            &state.xb,
            num_threads,
        )?;
        run_matvec(
            &mut state.shared_up[..s_inter],
            &shared.w_up,
            &state.xb,
            num_threads,
        )?;
        silu_mul_inplace(
            &mut state.shared_gate[..s_inter],
            &state.shared_up[..s_inter],
        )?;
        run_matvec(
            &mut state.proj_out[..hidden],
            &shared.w_down,
            &state.shared_gate[..s_inter],
            num_threads,
        )?;

        let shared_scale = if let Some(gate_vec) = &shared.gate_inp {
            let dot: f32 = gate_vec
                .iter()
                .zip(state.xb.iter())
                .map(|(a, b)| a * b)
                .sum();
            1.0_f32 / (1.0_f32 + (-dot).exp())
        } else {
            1.0_f32
        };
        axpy_inplace(
            &mut state.moe_accum[..hidden],
            &state.proj_out[..hidden],
            shared_scale,
        )?;
    }

    Ok(())
}

fn load_deltanet_layer(
    gguf: &GgufFile,
    path: &Path,
    i: usize,
    cfg: &ModelConfig,
) -> Result<DeltaNetMixerWeights> {
    let w_qkv = load_matrix_any(
        gguf,
        path,
        &[
            &format!("blk.{i}.attn_qkv.weight"),
            &format!("blk.{i}.ssm_in.weight"),
        ],
    )?;
    let w_z = load_optional_matrix_any(
        gguf,
        path,
        &[
            &format!("blk.{i}.attn_gate.weight"),
            &format!("blk.{i}.ssm_z.weight"),
        ],
    )?;
    let w_alpha = load_matrix(gguf, path, &format!("blk.{i}.ssm_alpha.weight"))?;
    let w_beta = load_matrix(gguf, path, &format!("blk.{i}.ssm_beta.weight"))?;
    let a_log = load_vec_f32(gguf, path, &format!("blk.{i}.ssm_a"))?;
    let num_heads = a_log.len();
    let dt_bias = load_optional_vec_f32(gguf, path, &format!("blk.{i}.ssm_dt.bias"))?
        .unwrap_or_else(|| vec![0.0_f32; num_heads]);
    let conv_weight = load_vec_f32(gguf, path, &format!("blk.{i}.ssm_conv1d.weight"))?;
    let conv_bias = load_optional_vec_f32(gguf, path, &format!("blk.{i}.ssm_conv1d.bias"))?;
    let norm_weight = load_vec_f32(gguf, path, &format!("blk.{i}.ssm_norm.weight"))?;
    let w_out = load_matrix(gguf, path, &format!("blk.{i}.ssm_out.weight"))?;

    let v_dim = w_out.cols;
    let head_dim_v = v_dim / num_heads.max(1);
    let qk_total = w_qkv.rows.saturating_sub(v_dim);
    let head_dim_k = (qk_total / 2) / num_heads.max(1);
    let conv_kernel = cfg
        .deltanet_conv_kernel
        .max(conv_weight.len().checked_div(w_qkv.rows).unwrap_or(4));

    Ok(DeltaNetMixerWeights {
        num_heads,
        head_dim_k,
        head_dim_v,
        conv_kernel,
        w_qkv,
        w_z,
        w_alpha,
        w_beta,
        a_log,
        dt_bias,
        conv_weight,
        conv_bias,
        norm_weight,
        w_out,
    })
}

fn load_moe_ffn(
    gguf: &GgufFile,
    path: &Path,
    i: usize,
    cfg: &ModelConfig,
    sigmoid_routing: bool,
) -> Result<MoeFfnWeights> {
    let router = load_matrix(gguf, path, &format!("blk.{i}.ffn_gate_inp.weight"))?;
    let num_experts = router.rows;
    let num_active_experts = cfg.num_active_experts.max(1).min(num_experts);

    let experts_gate = load_expert_bank(gguf, path, i, "ffn_gate", num_experts)?;
    let experts_up = load_expert_bank(gguf, path, i, "ffn_up", num_experts)?;
    let experts_down = load_expert_bank(gguf, path, i, "ffn_down", num_experts)?;

    let shared_expert = if gguf
        .tensor(&format!("blk.{i}.ffn_gate_shexp.weight"))
        .is_some()
    {
        Some(SharedExpertWeights {
            w_gate: load_matrix(gguf, path, &format!("blk.{i}.ffn_gate_shexp.weight"))?,
            w_up: load_matrix(gguf, path, &format!("blk.{i}.ffn_up_shexp.weight"))?,
            w_down: load_matrix(gguf, path, &format!("blk.{i}.ffn_down_shexp.weight"))?,
            gate_inp: load_optional_vec_f32(
                gguf,
                path,
                &format!("blk.{i}.ffn_gate_inp_shexp.weight"),
            )?,
        })
    } else {
        None
    };

    Ok(MoeFfnWeights {
        num_experts,
        num_active_experts,
        routing_mode: if sigmoid_routing {
            MoeRoutingMode::Sigmoid
        } else {
            MoeRoutingMode::Softmax
        },
        renormalize_topk: true,
        router,
        experts_gate,
        experts_up,
        experts_down,
        shared_expert,
    })
}

fn load_expert_bank(
    gguf: &GgufFile,
    path: &Path,
    layer_idx: usize,
    stem: &str,
    num_experts: usize,
) -> Result<ExpertBank> {
    let packed_name = format!("blk.{layer_idx}.{stem}_exps.weight");
    if let Some(info) = gguf.tensor(&packed_name) {
        if info.dims.len() != 3 {
            return Err(RadianError::InvalidShape(format!(
                "expected 3D packed expert tensor for '{packed_name}', got {:?}",
                info.dims
            )));
        }
        let cols = usize::try_from(info.dims[0])
            .map_err(|_| RadianError::InvalidShape("expert cols overflow".into()))?;
        let rows = usize::try_from(info.dims[1])
            .map_err(|_| RadianError::InvalidShape("expert rows overflow".into()))?;
        let n_exp = usize::try_from(info.dims[2])
            .map_err(|_| RadianError::InvalidShape("expert count overflow".into()))?;
        let stride = rows * row_bytes(info.ggml_type, cols)?;
        let data = gguf.read_tensor_bytes(path, info)?;
        return Ok(ExpertBank {
            num_experts: n_exp,
            rows,
            cols,
            ggml_type: info.ggml_type,
            expert_stride_bytes: stride,
            data,
        });
    }

    // Unpacked per-expert tensors: blk.<L>.<stem>.<E>.weight
    let mut first_rows = 0;
    let mut first_cols = 0;
    let mut first_ty = GgmlType::F32;
    let mut stride = 0;
    let mut data = Vec::new();

    for e in 0..num_experts {
        let name = format!("blk.{layer_idx}.{stem}.{e}.weight");
        let mat = load_matrix(gguf, path, &name)?;
        if e == 0 {
            first_rows = mat.rows;
            first_cols = mat.cols;
            first_ty = mat.ggml_type;
            stride = mat.data.len();
            data.reserve(stride * num_experts);
        } else if mat.rows != first_rows || mat.cols != first_cols || mat.ggml_type != first_ty {
            return Err(RadianError::InvalidShape(format!(
                "inconsistent expert matrix shape/type at '{name}'"
            )));
        }
        data.extend_from_slice(&mat.data);
    }

    Ok(ExpertBank {
        num_experts,
        rows: first_rows,
        cols: first_cols,
        ggml_type: first_ty,
        expert_stride_bytes: stride,
        data,
    })
}

fn uses_neox_rope(arch: &str) -> bool {
    let lower = arch.to_ascii_lowercase();
    lower.starts_with("qwen")
        || lower.starts_with("gemma")
        || lower.starts_with("phi")
        || lower.contains("neox")
        || lower.contains("stablelm")
        || lower.contains("inkling")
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

fn load_matrix_any(gguf: &GgufFile, path: &Path, names: &[&str]) -> Result<QuantMatrix> {
    for &name in names {
        if gguf.tensor(name).is_some() {
            return load_matrix(gguf, path, name);
        }
    }
    Err(RadianError::InvalidConfig(format!(
        "missing required tensor (tried: {})",
        names.join(", ")
    )))
}

fn load_optional_matrix_any(
    gguf: &GgufFile,
    path: &Path,
    names: &[&str],
) -> Result<Option<QuantMatrix>> {
    for &name in names {
        if gguf.tensor(name).is_some() {
            return Ok(Some(load_matrix(gguf, path, name)?));
        }
    }
    Ok(None)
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

fn load_vec_f32_any(gguf: &GgufFile, path: &Path, names: &[&str]) -> Result<Vec<f32>> {
    for &name in names {
        if gguf.tensor(name).is_some() {
            return load_vec_f32(gguf, path, name);
        }
    }
    Err(RadianError::InvalidConfig(format!(
        "missing required 1D tensor (tried: {})",
        names.join(", ")
    )))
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
    use radian_core::ModelFamily;

    fn f32_matrix(rows: usize, cols: usize, seed: usize, scale: f32) -> QuantMatrix {
        let mut data = Vec::with_capacity(rows * cols * 4);
        for r in 0..rows {
            for c in 0..cols {
                let val = (((r * 7 + c * 13 + seed * 5) % 23) as f32 - 11.0) * scale;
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

    fn f32_expert_bank(
        num_experts: usize,
        rows: usize,
        cols: usize,
        seed: usize,
        scale: f32,
    ) -> ExpertBank {
        let stride = rows * cols * 4;
        let mut data = Vec::with_capacity(num_experts * stride);
        for e in 0..num_experts {
            let m = f32_matrix(rows, cols, seed + e * 17, scale);
            data.extend_from_slice(&m.data);
        }
        ExpertBank {
            num_experts,
            rows,
            cols,
            ggml_type: GgmlType::F32,
            expert_stride_bytes: stride,
            data,
        }
    }

    fn make_moe_ffn(hidden: usize, inter: usize, seed: usize) -> FfnWeights {
        FfnWeights::Moe(Box::new(MoeFfnWeights {
            num_experts: 4,
            num_active_experts: 2,
            routing_mode: MoeRoutingMode::Softmax,
            renormalize_topk: true,
            router: f32_matrix(4, hidden, seed + 1, 0.1),
            experts_gate: f32_expert_bank(4, inter, hidden, seed + 2, 0.04),
            experts_up: f32_expert_bank(4, inter, hidden, seed + 3, 0.04),
            experts_down: f32_expert_bank(4, hidden, inter, seed + 4, 0.04),
            shared_expert: Some(SharedExpertWeights {
                w_gate: f32_matrix(inter, hidden, seed + 5, 0.03),
                w_up: f32_matrix(inter, hidden, seed + 6, 0.03),
                w_down: f32_matrix(hidden, inter, seed + 7, 0.03),
                gate_inp: Some(vec![0.1; hidden]),
            }),
        }))
    }

    fn synth_hybrid_3_to_1_moe_model() -> HybridModel {
        let hidden = 8;
        let heads = 2;
        let hd = 4;
        let conv_dim = heads * hd * 3;
        let conv_kernel = 4;
        let schedule = ModelConfig::hybrid_3_to_1_schedule(4, LayerKind::FullAttention);
        let cfg = ModelConfig {
            family: ModelFamily::HybridDeltaNetMoe,
            vocab_size: 16,
            hidden_size: hidden,
            num_layers: 4,
            num_attention_heads: heads,
            num_kv_heads: 1,
            head_dim: hd,
            intermediate_size: 12,
            max_context_len: 32,
            rms_norm_eps: 1e-5,
            rope_theta: 1_000_000.0,
            layer_schedule: schedule,
            num_experts: 4,
            num_active_experts: 2,
            num_shared_experts: 1,
            mtp_heads: 0,
            deltanet_head_dim: hd,
            deltanet_conv_kernel: conv_kernel,
        };

        let mut layers = Vec::new();
        for i in 0..4 {
            let mixer = if i < 3 {
                SequenceMixerWeights::GatedDeltaNet(DeltaNetMixerWeights {
                    num_heads: heads,
                    head_dim_k: hd,
                    head_dim_v: hd,
                    conv_kernel,
                    w_qkv: f32_matrix(conv_dim, hidden, i * 10 + 1, 0.05),
                    w_z: Some(f32_matrix(heads * hd, hidden, i * 10 + 2, 0.05)),
                    w_alpha: f32_matrix(heads, hidden, i * 10 + 3, 0.05),
                    w_beta: f32_matrix(heads, hidden, i * 10 + 4, 0.05),
                    a_log: vec![-1.0; heads],
                    dt_bias: vec![0.1; heads],
                    conv_weight: vec![0.25; conv_dim * conv_kernel],
                    conv_bias: None,
                    norm_weight: vec![1.0; hd],
                    w_out: f32_matrix(hidden, heads * hd, i * 10 + 5, 0.05),
                })
            } else {
                SequenceMixerWeights::Attention(AttentionMixerWeights {
                    wq: f32_matrix(heads * hd, hidden, 41, 0.05),
                    wk: f32_matrix(hd, hidden, 42, 0.05),
                    wv: f32_matrix(hd, hidden, 43, 0.05),
                    wo: f32_matrix(hidden, heads * hd, 44, 0.05),
                    bq: None,
                    bk: None,
                    bv: None,
                    q_norm: Some(vec![1.0; hd]),
                    k_norm: Some(vec![1.0; hd]),
                })
            };
            layers.push(HybridLayerWeights {
                attn_norm: vec![1.0; hidden],
                mixer,
                ffn_norm: vec![1.0; hidden],
                ffn: make_moe_ffn(hidden, 12, i * 20),
            });
        }

        HybridModel {
            config: cfg,
            arch_name: "qwen35moe".to_string(),
            neox_rope: true,
            token_embd: f32_matrix(16, hidden, 99, 0.1),
            layers,
            output_norm: vec![1.0; hidden],
            output_head: None,
        }
    }

    #[test]
    fn state_only_prefill_preserves_hybrid_decode_and_rollback() {
        let model = synth_hybrid_3_to_1_moe_model();
        let mut reference = HybridState::new(&model, 32, 4).unwrap();
        let mut state = HybridState::new(&model, 32, 4).unwrap();
        state.logits.fill(-42.0);
        // Cross a KV page boundary while updating the recurrent layers.
        for pos in 0..17 {
            let token = (pos % 16) as u32;
            model.forward_token(&mut reference, token, pos, 1).unwrap();
            model.prefill_token(&mut state, token, pos, 1).unwrap();
            assert_eq!(state.logits(), &[-42.0; 16]);
        }
        assert_eq!(state.manager.seq_len(), 17);
        let checkpoint = state.checkpoint();
        let expected = model.forward_token(&mut reference, 5, 17, 1).unwrap();
        assert_eq!(model.forward_token(&mut state, 5, 17, 1).unwrap(), expected);
        state.rollback(checkpoint).unwrap();
        assert_eq!(model.forward_token(&mut state, 5, 17, 1).unwrap(), expected);
        let expected = model.forward_token(&mut reference, 9, 18, 1).unwrap();
        assert_eq!(model.forward_token(&mut state, 9, 18, 1).unwrap(), expected);
    }

    #[test]
    fn hybrid_deltanet_moe_end_to_end_and_checkpoint_rollback_parity() {
        let model = synth_hybrid_3_to_1_moe_model();
        let mut state = HybridState::new(&model, 32, 4).unwrap();
        let mut sampler = Sampler::new(SamplingConfig::default());

        // Prefill 3 prompt tokens.
        for (pos, &tok) in [2_u32, 5, 9].iter().enumerate() {
            let logits = model.forward_token(&mut state, tok, pos, 1).unwrap();
            assert!(logits.iter().all(|v| v.is_finite()));
        }

        // Checkpoint before speculative branch.
        let cp = state.checkpoint();

        // Advance 3 tokens along branch A and capture final logits.
        let mut branch_a_logits = Vec::new();
        let branch_a_tokens = [4_u32, 7, 11];
        for (step, &tok) in branch_a_tokens.iter().enumerate() {
            let logits = model.forward_token(&mut state, tok, 3 + step, 1).unwrap();
            assert!(logits.iter().all(|v| v.is_finite()));
            if step + 1 == branch_a_tokens.len() {
                branch_a_logits = logits.to_vec();
            }
        }

        // Rollback to checkpoint, run a DIFFERENT rejected draft branch B, then rollback again!
        state.rollback(cp).unwrap();
        for (step, &tok) in [1_u32, 14, 3, 8].iter().enumerate() {
            let _ = model.forward_token(&mut state, tok, 3 + step, 1).unwrap();
        }
        state.rollback(cp).unwrap();

        // Re-run branch A after rollback: must match branch_a_logits bit-for-bit!
        let mut replay_logits = Vec::new();
        for (step, &tok) in branch_a_tokens.iter().enumerate() {
            let logits = model.forward_token(&mut state, tok, 3 + step, 1).unwrap();
            if step + 1 == branch_a_tokens.len() {
                replay_logits = logits.to_vec();
            }
        }

        assert_eq!(branch_a_logits, replay_logits);
        let next_tok = sampler.sample(&replay_logits);
        assert!((next_tok as usize) < model.config.vocab_size);
    }
}
