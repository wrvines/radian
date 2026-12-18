use radian_backend_cpu::dequant::{dequantize_row, row_bytes};
use radian_backend_cpu::ops::{embedding_lookup, MoeRoutingMode};
use radian_backend_hip::{
    deltanet_chunk_prefill_workspace_elems, HipBuffer, HipContext, HipGraphHandle,
};
use radian_core::{ModelConfig, RadianError, Result};
use radian_formats::GgmlType;

use crate::dense::QuantMatrix;
use crate::hybrid::{
    AttentionMixerWeights, DeltaNetMixerWeights, ExpertBank, FfnWeights, HybridModel,
    MlaMixerWeights, MlaQueryProj, SequenceMixerWeights,
};

struct GpuMatrix {
    rows: usize,
    cols: usize,
    ggml_type: GgmlType,
    buf: HipBuffer,
}

impl GpuMatrix {
    fn supports_dot4(&self) -> bool {
        matches!(self.ggml_type, GgmlType::Q4_0 | GgmlType::Q4K) && self.cols % 32 == 0
    }
}

struct GpuExpertBank {
    rows: usize,
    cols: usize,
    ggml_type: GgmlType,
    expert_stride_bytes: usize,
    buf: HipBuffer,
}

impl GpuExpertBank {
    fn supports_dot4(&self) -> bool {
        matches!(self.ggml_type, GgmlType::Q4_0 | GgmlType::Q4K) && self.cols % 32 == 0
    }
}

struct GpuAttentionWeights {
    wq: GpuMatrix,
    wk: GpuMatrix,
    wv: GpuMatrix,
    wo: GpuMatrix,
    bq: Option<HipBuffer>,
    bk: Option<HipBuffer>,
    bv: Option<HipBuffer>,
    q_norm: Option<HipBuffer>,
    k_norm: Option<HipBuffer>,
}

struct GpuDeltaNetWeights {
    num_heads: usize,
    head_dim_k: usize,
    head_dim_v: usize,
    conv_kernel: usize,
    conv_dim: usize,
    w_qkv: GpuMatrix,
    w_z: Option<GpuMatrix>,
    w_alpha: GpuMatrix,
    w_beta: GpuMatrix,
    a_log: HipBuffer,
    dt_bias: HipBuffer,
    conv_weight: HipBuffer,
    conv_bias: Option<HipBuffer>,
    norm_weight: HipBuffer,
    norm_shared_per_head: bool,
    w_out: GpuMatrix,
}

enum GpuMlaQueryProj {
    Direct {
        wq: GpuMatrix,
    },
    Compressed {
        wq_a: GpuMatrix,
        q_a_norm: HipBuffer,
        wq_b: GpuMatrix,
    },
}

struct GpuMlaWeights {
    num_heads: usize,
    d_nope: usize,
    d_rope: usize,
    d_v: usize,
    kv_lora_rank: usize,
    q_proj: GpuMlaQueryProj,
    w_kv_a_mqa: GpuMatrix,
    kv_a_norm: HipBuffer,
    /// Native quantized `W_kv_b` `[num_heads * (d_nope + d_v), kv_lora_rank]`.
    w_kv_b: GpuMatrix,
    /// Byte stride of one row of `w_kv_b`.
    kv_b_row_bytes: usize,
    /// Pre-transposed FP32 `W_uk^T` `[num_heads, kv_lora_rank, d_nope]` for absorbed MLA decode.
    w_uk_t: HipBuffer,
    wo: GpuMatrix,
    attn_scale: f32,
}

enum GpuMixer {
    Attention {
        kv_slot: usize,
        weights: GpuAttentionWeights,
    },
    GatedDeltaNet {
        dn_slot: usize,
        weights: GpuDeltaNetWeights,
    },
    Mla {
        mla_slot: usize,
        weights: Box<GpuMlaWeights>,
    },
}

struct GpuSharedExpert {
    w_gate: GpuMatrix,
    w_up: GpuMatrix,
    w_down: GpuMatrix,
    gate_inp: Option<HipBuffer>,
}

struct GpuMoeFfn {
    num_experts: usize,
    num_active_experts: usize,
    sigmoid_mode: bool,
    renormalize_topk: bool,
    router: GpuMatrix,
    experts_gate: GpuExpertBank,
    experts_up: GpuExpertBank,
    experts_down: GpuExpertBank,
    shared_expert: Option<GpuSharedExpert>,
}

enum GpuFfn {
    Dense {
        w_gate: GpuMatrix,
        w_up: GpuMatrix,
        w_down: GpuMatrix,
    },
    Moe(Box<GpuMoeFfn>),
}

struct GpuHybridLayer {
    attn_norm: HipBuffer,
    mixer: GpuMixer,
    ffn_norm: HipBuffer,
    ffn: GpuFfn,
}

#[derive(Clone, Copy)]
struct MlaGeometry {
    max_q_rank: usize,
    max_q_dim: usize,
    max_kv_rank: usize,
    max_d_rope: usize,
    max_heads: usize,
    max_v_dim: usize,
}

/// GPU-resident Hybrid Gated DeltaNet + MoE / DeepSeek MLA / Standard MoE runner on AMD via HIP.
pub struct HipHybridModel {
    pub ctx: HipContext,
    pub config: ModelConfig,
    pub arch_name: String,
    pub neox_rope: bool,
    pub use_dot4: bool,
    has_moe: bool,
    token_embd_host: QuantMatrix,
    token_embd_gpu: Option<GpuMatrix>,
    layers: Vec<GpuHybridLayer>,
    num_kv_layers: usize,
    num_dn_layers: usize,
    dn_geometry: (usize, usize, usize, usize, usize),
    mla_slot_dims: Vec<(usize, usize)>,
    mla_geometry: MlaGeometry,
    output_norm: HipBuffer,
    output_head: Option<GpuMatrix>,
    vram_weight_bytes: usize,
}

/// Device-resident checkpoint snapshot of Gated DeltaNet recurrent + conv1d VRAM buffers.
pub struct HipHybridCheckpoint {
    pub seq_len: usize,
    dn_states: Vec<HipBuffer>,
    dn_conv_states: Vec<HipBuffer>,
}

/// GPU-resident KV caches, MLA compressed latent caches, DeltaNet recurrent slabs, MoE scratch,
/// and optional captured HIP Graphs.
pub struct HipHybridState {
    pub max_seq_len: usize,
    pub seq_len: usize,
    k_caches: Vec<HipBuffer>,
    v_caches: Vec<HipBuffer>,
    dn_states: Vec<HipBuffer>,
    dn_conv_states: Vec<HipBuffer>,
    mla_ckv_caches: Vec<HipBuffer>,
    mla_kpe_caches: Vec<HipBuffer>,
    step_params: HipBuffer,
    x: HipBuffer,
    xb: HipBuffer,
    x_q8: HipBuffer,
    expert_q8: HipBuffer,
    q: HipBuffer,
    k: HipBuffer,
    v: HipBuffer,
    attn_out: HipBuffer,
    dn_qkv_in: HipBuffer,
    dn_qkv_conv: HipBuffer,
    dn_q: HipBuffer,
    dn_k: HipBuffer,
    dn_v: HipBuffer,
    dn_z: HipBuffer,
    dn_alpha_raw: HipBuffer,
    dn_beta_raw: HipBuffer,
    dn_decays: HipBuffer,
    dn_betas: HipBuffer,
    dn_out: HipBuffer,
    dn_norm_out: HipBuffer,
    mla_q_a: HipBuffer,
    mla_q_a_norm: HipBuffer,
    mla_q: HipBuffer,
    mla_kv_a: HipBuffer,
    mla_c_kv_raw: HipBuffer,
    mla_c_kv: HipBuffer,
    mla_k_pe: HipBuffer,
    mla_q_abs: HipBuffer,
    mla_o_latent: HipBuffer,
    mla_attn_out: HipBuffer,
    proj_out: HipBuffer,
    moe_accum: HipBuffer,
    router_logits: HipBuffer,
    topk_indices_gpu: HipBuffer,
    topk_weights_gpu: HipBuffer,
    gate: HipBuffer,
    up: HipBuffer,
    shared_gate: HipBuffer,
    shared_up: HipBuffer,
    logits_gpu: HipBuffer,
    // Captured HIP Graphs (full-model when !has_moe, segmented around MoE top-k otherwise)
    captured_graph: Option<HipGraphHandle>,
    mixer_graphs: Vec<Option<HipGraphHandle>>,
    shared_graphs: Vec<Option<HipGraphHandle>>,
    head_graph: Option<HipGraphHandle>,
    // Minimal host staging (embedding upload, MoE top-k router indices/weights, final logits)
    embed_host_tmp: Vec<f32>,
    topk_indices_host: Vec<i32>,
    topk_weights_host: Vec<f32>,
    logits_host: Vec<f32>,
}

impl HipHybridState {
    pub fn new(model: &HipHybridModel, max_seq_len: usize) -> Result<Self> {
        let ctx = &model.ctx;
        let cfg = &model.config;
        let kv_dim = (cfg.num_kv_heads * cfg.head_dim).max(1);
        let q_dim = (cfg.num_attention_heads * cfg.head_dim).max(1);
        let (dn_heads, dn_dk, dn_dv, dn_conv_dim, dn_conv_k) = model.dn_geometry;
        let dn_qk_dim = (dn_heads * dn_dk).max(1);
        let dn_v_dim = (dn_heads * dn_dv).max(1);
        let dn_hist = dn_conv_k.saturating_sub(1).max(1);
        let mg = model.mla_geometry;

        let mut k_caches = Vec::with_capacity(model.num_kv_layers);
        let mut v_caches = Vec::with_capacity(model.num_kv_layers);
        for _ in 0..model.num_kv_layers {
            let mut kc = ctx.alloc_f32(max_seq_len * kv_dim)?;
            let mut vc = ctx.alloc_f32(max_seq_len * kv_dim)?;
            kc.zero_fill()?;
            vc.zero_fill()?;
            k_caches.push(kc);
            v_caches.push(vc);
        }

        let mut dn_states = Vec::with_capacity(model.num_dn_layers);
        let mut dn_conv_states = Vec::with_capacity(model.num_dn_layers);
        for _ in 0..model.num_dn_layers {
            let mut s = ctx.alloc_f32(dn_heads * dn_dk * dn_dv)?;
            let mut c = ctx.alloc_f32(dn_conv_dim * dn_hist)?;
            s.zero_fill()?;
            c.zero_fill()?;
            dn_states.push(s);
            dn_conv_states.push(c);
        }

        let mut mla_ckv_caches = Vec::with_capacity(model.mla_slot_dims.len());
        let mut mla_kpe_caches = Vec::with_capacity(model.mla_slot_dims.len());
        for &(kv_rank, d_rope) in &model.mla_slot_dims {
            let mut cc = ctx.alloc_f32(max_seq_len * kv_rank.max(1))?;
            let mut kc = ctx.alloc_f32(max_seq_len * d_rope.max(1))?;
            cc.zero_fill()?;
            kc.zero_fill()?;
            mla_ckv_caches.push(cc);
            mla_kpe_caches.push(kc);
        }

        let max_inter = model
            .layers
            .iter()
            .map(|l| match &l.ffn {
                GpuFfn::Dense { w_gate, .. } => w_gate.rows,
                GpuFfn::Moe(m) => m.experts_gate.rows,
            })
            .max()
            .unwrap_or(cfg.intermediate_size)
            .max(1);

        let max_shared = model
            .layers
            .iter()
            .filter_map(|l| match &l.ffn {
                GpuFfn::Moe(m) => m.shared_expert.as_ref().map(|s| s.w_gate.rows),
                GpuFfn::Dense { .. } => None,
            })
            .max()
            .unwrap_or(1)
            .max(1);

        let max_experts = cfg.num_experts.max(1);
        let max_active = cfg.num_active_experts.max(1);
        let max_q8_cols = cfg
            .hidden_size
            .max(q_dim)
            .max(dn_v_dim)
            .max(mg.max_q_rank)
            .max(mg.max_v_dim)
            .max(max_inter)
            .max(max_shared)
            .max(32);

        let mut step_params = ctx.alloc_i32(2)?;
        step_params.upload_i32(&[0, 1])?;

        let num_layers = model.layers.len();
        let mixer_graphs = (0..num_layers).map(|_| None).collect();
        let shared_graphs = (0..num_layers).map(|_| None).collect();

        Ok(Self {
            max_seq_len,
            seq_len: 0,
            k_caches,
            v_caches,
            dn_states,
            dn_conv_states,
            mla_ckv_caches,
            mla_kpe_caches,
            step_params,
            x: ctx.alloc_f32(cfg.hidden_size)?,
            xb: ctx.alloc_f32(cfg.hidden_size)?,
            x_q8: ctx.alloc_q8_1(max_q8_cols)?,
            expert_q8: ctx.alloc_q8_1(max_inter.max(max_shared).max(32))?,
            q: ctx.alloc_f32(q_dim)?,
            k: ctx.alloc_f32(kv_dim)?,
            v: ctx.alloc_f32(kv_dim)?,
            attn_out: ctx.alloc_f32(q_dim)?,
            dn_qkv_in: ctx.alloc_f32(dn_conv_dim.max(1))?,
            dn_qkv_conv: ctx.alloc_f32(dn_conv_dim.max(1))?,
            dn_q: ctx.alloc_f32(dn_qk_dim)?,
            dn_k: ctx.alloc_f32(dn_qk_dim)?,
            dn_v: ctx.alloc_f32(dn_v_dim)?,
            dn_z: ctx.alloc_f32(dn_v_dim)?,
            dn_alpha_raw: ctx.alloc_f32(dn_heads.max(1))?,
            dn_beta_raw: ctx.alloc_f32(dn_heads.max(1))?,
            dn_decays: ctx.alloc_f32(dn_heads.max(1))?,
            dn_betas: ctx.alloc_f32(dn_heads.max(1))?,
            dn_out: ctx.alloc_f32(dn_v_dim)?,
            dn_norm_out: ctx.alloc_f32(dn_v_dim)?,
            mla_q_a: ctx.alloc_f32(mg.max_q_rank.max(1))?,
            mla_q_a_norm: ctx.alloc_f32(mg.max_q_rank.max(1))?,
            mla_q: ctx.alloc_f32(mg.max_q_dim.max(1))?,
            mla_kv_a: ctx.alloc_f32((mg.max_kv_rank + mg.max_d_rope).max(1))?,
            mla_c_kv_raw: ctx.alloc_f32(mg.max_kv_rank.max(1))?,
            mla_c_kv: ctx.alloc_f32(mg.max_kv_rank.max(1))?,
            mla_k_pe: ctx.alloc_f32(mg.max_d_rope.max(1))?,
            mla_q_abs: ctx.alloc_f32((mg.max_heads * mg.max_kv_rank).max(1))?,
            mla_o_latent: ctx.alloc_f32((mg.max_heads * mg.max_kv_rank).max(1))?,
            mla_attn_out: ctx.alloc_f32(mg.max_v_dim.max(1))?,
            proj_out: ctx.alloc_f32(cfg.hidden_size)?,
            moe_accum: ctx.alloc_f32(cfg.hidden_size)?,
            router_logits: ctx.alloc_f32(max_experts)?,
            topk_indices_gpu: ctx.alloc_i32(max_active)?,
            topk_weights_gpu: ctx.alloc_f32(max_active)?,
            gate: ctx.alloc_f32(max_inter)?,
            up: ctx.alloc_f32(max_inter)?,
            shared_gate: ctx.alloc_f32(max_shared)?,
            shared_up: ctx.alloc_f32(max_shared)?,
            logits_gpu: ctx.alloc_f32(cfg.vocab_size)?,
            captured_graph: None,
            mixer_graphs,
            shared_graphs,
            head_graph: None,
            embed_host_tmp: vec![0.0_f32; cfg.hidden_size],
            topk_indices_host: vec![0_i32; max_active],
            topk_weights_host: vec![0.0_f32; max_active],
            logits_host: vec![0.0_f32; cfg.vocab_size],
        })
    }

    pub fn logits(&self) -> &[f32] {
        &self.logits_host
    }

    pub fn has_captured_graph(&self) -> bool {
        self.captured_graph.is_some()
            || self.head_graph.is_some()
            || self.mixer_graphs.iter().any(Option::is_some)
            || self.shared_graphs.iter().any(Option::is_some)
    }

    pub fn invalidate_graph(&mut self) {
        self.captured_graph = None;
        self.head_graph = None;
        for g in &mut self.mixer_graphs {
            *g = None;
        }
        for g in &mut self.shared_graphs {
            *g = None;
        }
    }

    /// Snapshot GPU-resident Gated DeltaNet `(S_t, conv_buf)` slabs in VRAM via device-to-device copy.
    pub fn checkpoint(&self, ctx: &HipContext) -> Result<HipHybridCheckpoint> {
        ctx.sync()?;
        let mut dn_states = Vec::with_capacity(self.dn_states.len());
        let mut dn_conv_states = Vec::with_capacity(self.dn_conv_states.len());
        for s in &self.dn_states {
            let mut copy = ctx.alloc_bytes(s.len_bytes())?;
            copy.copy_from_device(s)?;
            dn_states.push(copy);
        }
        for c in &self.dn_conv_states {
            let mut copy = ctx.alloc_bytes(c.len_bytes())?;
            copy.copy_from_device(c)?;
            dn_conv_states.push(copy);
        }
        Ok(HipHybridCheckpoint {
            seq_len: self.seq_len,
            dn_states,
            dn_conv_states,
        })
    }

    /// Restore GPU-resident Gated DeltaNet `(S_t, conv_buf)` slabs and sequence cursor from a checkpoint.
    pub fn rollback(&mut self, ctx: &HipContext, cp: &HipHybridCheckpoint) -> Result<()> {
        ctx.sync()?;
        for (dst, src) in self.dn_states.iter_mut().zip(cp.dn_states.iter()) {
            dst.copy_from_device(src)?;
        }
        for (dst, src) in self.dn_conv_states.iter_mut().zip(cp.dn_conv_states.iter()) {
            dst.copy_from_device(src)?;
        }
        self.seq_len = cp.seq_len;
        Ok(())
    }
}

impl HipHybridModel {
    /// Upload a loaded [`HybridModel`] (Resident Spine + In-VRAM Routed Experts) to Tier 0 VRAM.
    pub fn from_hybrid(model: HybridModel, device_id: usize) -> Result<Self> {
        let ctx = HipContext::new(device_id)?;
        let mut vram_weight_bytes = 0_usize;

        let output_norm = ctx.upload_f32(&model.output_norm)?;
        vram_weight_bytes += output_norm.len_bytes();

        let (output_head, token_embd_gpu) = match &model.output_head {
            Some(head) => {
                let gm = upload_matrix(&ctx, head)?;
                vram_weight_bytes += gm.buf.len_bytes();
                (Some(gm), None)
            }
            None => {
                let gm = upload_matrix(&ctx, &model.token_embd)?;
                vram_weight_bytes += gm.buf.len_bytes();
                (None, Some(gm))
            }
        };

        let mut kv_slot = 0_usize;
        let mut dn_slot = 0_usize;
        let mut mla_slot_dims: Vec<(usize, usize)> = Vec::new();
        let mut mla_geometry = MlaGeometry {
            max_q_rank: 0,
            max_q_dim: 0,
            max_kv_rank: 0,
            max_d_rope: 0,
            max_heads: 0,
            max_v_dim: 0,
        };
        let mut has_moe = false;
        let mut dn_geometry = (
            model.config.num_attention_heads.max(1),
            model
                .config
                .deltanet_head_dim
                .max(model.config.head_dim)
                .max(1),
            model
                .config
                .deltanet_head_dim
                .max(model.config.head_dim)
                .max(1),
            1_usize,
            model.config.deltanet_conv_kernel.max(1),
        );

        let mut layers = Vec::with_capacity(model.layers.len());
        for layer in &model.layers {
            let attn_norm = ctx.upload_f32(&layer.attn_norm)?;
            let ffn_norm = ctx.upload_f32(&layer.ffn_norm)?;
            vram_weight_bytes += attn_norm.len_bytes() + ffn_norm.len_bytes();

            let mixer = match &layer.mixer {
                SequenceMixerWeights::Attention(a) => {
                    let ga = upload_attention(&ctx, a, &mut vram_weight_bytes)?;
                    let slot = kv_slot;
                    kv_slot += 1;
                    GpuMixer::Attention {
                        kv_slot: slot,
                        weights: ga,
                    }
                }
                SequenceMixerWeights::GatedDeltaNet(d) => {
                    dn_geometry = (
                        d.num_heads,
                        d.head_dim_k,
                        d.head_dim_v,
                        d.conv_dim(),
                        d.conv_kernel,
                    );
                    let gd = upload_deltanet(&ctx, d, &mut vram_weight_bytes)?;
                    let slot = dn_slot;
                    dn_slot += 1;
                    GpuMixer::GatedDeltaNet {
                        dn_slot: slot,
                        weights: gd,
                    }
                }
                SequenceMixerWeights::Mla(m) => {
                    mla_geometry.max_q_rank = mla_geometry.max_q_rank.max(m.q_lora_rank());
                    mla_geometry.max_q_dim = mla_geometry.max_q_dim.max(m.q_dim());
                    mla_geometry.max_kv_rank = mla_geometry.max_kv_rank.max(m.kv_lora_rank);
                    mla_geometry.max_d_rope = mla_geometry.max_d_rope.max(m.d_rope);
                    mla_geometry.max_heads = mla_geometry.max_heads.max(m.num_heads);
                    mla_geometry.max_v_dim = mla_geometry.max_v_dim.max(m.v_dim());
                    let gm = upload_mla(&ctx, m, &mut vram_weight_bytes)?;
                    let slot = mla_slot_dims.len();
                    mla_slot_dims.push((m.kv_lora_rank, m.d_rope));
                    GpuMixer::Mla {
                        mla_slot: slot,
                        weights: Box::new(gm),
                    }
                }
            };

            let ffn = match &layer.ffn {
                FfnWeights::Dense(f) => {
                    let w_gate = upload_matrix(&ctx, &f.w_gate)?;
                    let w_up = upload_matrix(&ctx, &f.w_up)?;
                    let w_down = upload_matrix(&ctx, &f.w_down)?;
                    vram_weight_bytes +=
                        w_gate.buf.len_bytes() + w_up.buf.len_bytes() + w_down.buf.len_bytes();
                    GpuFfn::Dense {
                        w_gate,
                        w_up,
                        w_down,
                    }
                }
                FfnWeights::Moe(m) => {
                    has_moe = true;
                    let router = upload_matrix(&ctx, &m.router)?;
                    let experts_gate = upload_expert_bank(&ctx, &m.experts_gate)?;
                    let experts_up = upload_expert_bank(&ctx, &m.experts_up)?;
                    let experts_down = upload_expert_bank(&ctx, &m.experts_down)?;
                    vram_weight_bytes += router.buf.len_bytes()
                        + experts_gate.buf.len_bytes()
                        + experts_up.buf.len_bytes()
                        + experts_down.buf.len_bytes();

                    let shared_expert = match &m.shared_expert {
                        Some(sh) => {
                            let w_gate = upload_matrix(&ctx, &sh.w_gate)?;
                            let w_up = upload_matrix(&ctx, &sh.w_up)?;
                            let w_down = upload_matrix(&ctx, &sh.w_down)?;
                            let gate_inp = upload_opt_f32(&ctx, sh.gate_inp.as_deref())?;
                            vram_weight_bytes += w_gate.buf.len_bytes()
                                + w_up.buf.len_bytes()
                                + w_down.buf.len_bytes()
                                + gate_inp.as_ref().map_or(0, HipBuffer::len_bytes);
                            Some(GpuSharedExpert {
                                w_gate,
                                w_up,
                                w_down,
                                gate_inp,
                            })
                        }
                        None => None,
                    };

                    GpuFfn::Moe(Box::new(GpuMoeFfn {
                        num_experts: m.num_experts,
                        num_active_experts: m.num_active_experts,
                        sigmoid_mode: m.routing_mode == MoeRoutingMode::Sigmoid,
                        renormalize_topk: m.renormalize_topk,
                        router,
                        experts_gate,
                        experts_up,
                        experts_down,
                        shared_expert,
                    }))
                }
            };

            layers.push(GpuHybridLayer {
                attn_norm,
                mixer,
                ffn_norm,
                ffn,
            });
        }

        ctx.sync()?;

        Ok(Self {
            ctx,
            config: model.config,
            arch_name: model.arch_name,
            neox_rope: model.neox_rope,
            use_dot4: true,
            has_moe,
            token_embd_host: model.token_embd,
            token_embd_gpu,
            layers,
            num_kv_layers: kv_slot,
            num_dn_layers: dn_slot,
            dn_geometry,
            mla_slot_dims,
            mla_geometry,
            output_norm,
            output_head,
            vram_weight_bytes,
        })
    }

    pub fn vram_weight_bytes(&self) -> usize {
        self.vram_weight_bytes
    }

    /// Execute one token across all hybrid layers on GPU eagerly and return host vocabulary logits.
    pub fn forward_token<'a>(
        &self,
        state: &'a mut HipHybridState,
        token_id: u32,
        pos: usize,
    ) -> Result<&'a [f32]> {
        self.forward_token_impl(state, token_id, pos, false)
    }

    /// Execute one token on GPU using HIP Graph capture/replay when supported by ROCm.
    ///
    /// - When the model has no MoE layers, the entire forward pass is captured into one graph.
    /// - When MoE layers are present, each layer's mixer (Attention / GatedDeltaNet / MLA) +
    ///   router + top-k, its optional shared expert + residual add, and the final output head
    ///   are captured into graphs around the host-side top-k expert dispatch.
    pub fn forward_token_graphed<'a>(
        &self,
        state: &'a mut HipHybridState,
        token_id: u32,
        pos: usize,
    ) -> Result<&'a [f32]> {
        self.forward_token_impl(state, token_id, pos, self.ctx.supports_graph_capture())
    }

    fn forward_token_impl<'a>(
        &self,
        state: &'a mut HipHybridState,
        token_id: u32,
        pos: usize,
        use_graph: bool,
    ) -> Result<&'a [f32]> {
        if pos >= state.max_seq_len {
            return Err(RadianError::InvalidShape(format!(
                "position {pos} exceeds GPU HybridState max_seq_len {}",
                state.max_seq_len
            )));
        }

        embedding_lookup(
            &mut state.embed_host_tmp,
            &self.token_embd_host.data,
            self.token_embd_host.ggml_type,
            self.token_embd_host.cols,
            token_id,
        )?;
        let step_vals = [pos as i32, (pos + 1) as i32];
        self.ctx.upload_f32_async(&state.x, &state.embed_host_tmp)?;
        self.ctx.upload_i32_async(&state.step_params, &step_vals)?;

        if !self.has_moe {
            if use_graph {
                if state.captured_graph.is_none() {
                    let graph = self.ctx.capture_graph(|| {
                        for layer in &self.layers {
                            self.enqueue_mixer(state, layer)?;
                            self.ctx.rmsnorm(
                                &state.xb,
                                &state.x,
                                &layer.ffn_norm,
                                self.config.hidden_size,
                                self.config.rms_norm_eps,
                            )?;
                            if let GpuFfn::Dense {
                                w_gate,
                                w_up,
                                w_down,
                            } = &layer.ffn
                            {
                                self.enqueue_dense_ffn(state, w_gate, w_up, w_down)?;
                            }
                        }
                        self.enqueue_head(state)
                    })?;
                    state.captured_graph = Some(graph);
                }
                if let Some(graph) = &state.captured_graph {
                    self.ctx.launch_graph(graph)?;
                }
            } else {
                for layer in &self.layers {
                    self.enqueue_mixer(state, layer)?;
                    self.ctx.rmsnorm(
                        &state.xb,
                        &state.x,
                        &layer.ffn_norm,
                        self.config.hidden_size,
                        self.config.rms_norm_eps,
                    )?;
                    if let GpuFfn::Dense {
                        w_gate,
                        w_up,
                        w_down,
                    } = &layer.ffn
                    {
                        self.enqueue_dense_ffn(state, w_gate, w_up, w_down)?;
                    }
                }
                self.enqueue_head(state)?;
            }
        } else {
            for (layer_idx, layer) in self.layers.iter().enumerate() {
                match &layer.ffn {
                    GpuFfn::Dense {
                        w_gate,
                        w_up,
                        w_down,
                    } => {
                        if use_graph {
                            if state.mixer_graphs[layer_idx].is_none() {
                                let g = self.ctx.capture_graph(|| {
                                    self.enqueue_mixer(state, layer)?;
                                    self.ctx.rmsnorm(
                                        &state.xb,
                                        &state.x,
                                        &layer.ffn_norm,
                                        self.config.hidden_size,
                                        self.config.rms_norm_eps,
                                    )?;
                                    self.enqueue_dense_ffn(state, w_gate, w_up, w_down)
                                })?;
                                state.mixer_graphs[layer_idx] = Some(g);
                            }
                            if let Some(g) = &state.mixer_graphs[layer_idx] {
                                self.ctx.launch_graph(g)?;
                            }
                        } else {
                            self.enqueue_mixer(state, layer)?;
                            self.ctx.rmsnorm(
                                &state.xb,
                                &state.x,
                                &layer.ffn_norm,
                                self.config.hidden_size,
                                self.config.rms_norm_eps,
                            )?;
                            self.enqueue_dense_ffn(state, w_gate, w_up, w_down)?;
                        }
                    }
                    GpuFfn::Moe(moe) => {
                        let moe = moe.as_ref();
                        let xb_dot4 = self.use_dot4
                            && (moe.experts_gate.supports_dot4() || moe.experts_up.supports_dot4());

                        if use_graph {
                            if state.mixer_graphs[layer_idx].is_none() {
                                let g = self.ctx.capture_graph(|| {
                                    self.enqueue_mixer(state, layer)?;
                                    self.enqueue_moe_route(state, layer, moe, xb_dot4)
                                })?;
                                state.mixer_graphs[layer_idx] = Some(g);
                            }
                            if let Some(g) = &state.mixer_graphs[layer_idx] {
                                self.ctx.launch_graph(g)?;
                            }
                        } else {
                            self.enqueue_mixer(state, layer)?;
                            self.enqueue_moe_route(state, layer, moe, xb_dot4)?;
                        }

                        self.ctx.sync()?;
                        state
                            .topk_indices_gpu
                            .download_i32(&mut state.topk_indices_host[..moe.num_active_experts])?;
                        state
                            .topk_weights_gpu
                            .download_f32(&mut state.topk_weights_host[..moe.num_active_experts])?;

                        for slot in 0..moe.num_active_experts {
                            let exp_idx = state.topk_indices_host[slot] as usize;
                            let weight = state.topk_weights_host[slot];
                            self.enqueue_routed_expert(state, moe, exp_idx, weight, xb_dot4)?;
                        }

                        if use_graph {
                            if state.shared_graphs[layer_idx].is_none() {
                                let g = self
                                    .ctx
                                    .capture_graph(|| self.enqueue_moe_tail(state, moe, xb_dot4))?;
                                state.shared_graphs[layer_idx] = Some(g);
                            }
                            if let Some(g) = &state.shared_graphs[layer_idx] {
                                self.ctx.launch_graph(g)?;
                            }
                        } else {
                            self.enqueue_moe_tail(state, moe, xb_dot4)?;
                        }
                    }
                }
            }

            if use_graph {
                if state.head_graph.is_none() {
                    let g = self.ctx.capture_graph(|| self.enqueue_head(state))?;
                    state.head_graph = Some(g);
                }
                if let Some(g) = &state.head_graph {
                    self.ctx.launch_graph(g)?;
                }
            } else {
                self.enqueue_head(state)?;
            }
        }

        if pos + 1 > state.seq_len {
            state.seq_len = pos + 1;
        }

        self.ctx.sync()?;
        state.logits_gpu.download_f32(&mut state.logits_host)?;
        Ok(&state.logits_host)
    }

    /// Prefill a slice of tokens starting at `start_pos`. Uses chunked batched GEMM + GPU
    /// chunkwise WY DeltaNet prefill (`C = 64`) when all layers are DeltaNet + Dense FFN and
    /// `tokens.len() > 1`; otherwise executes via the zero-sync/graphed per-token path.
    pub fn prefill_tokens<'a>(
        &self,
        state: &'a mut HipHybridState,
        tokens: &[u32],
        start_pos: usize,
        use_graph: bool,
    ) -> Result<&'a [f32]> {
        if tokens.is_empty() {
            return Err(RadianError::InvalidShape(
                "prefill_tokens requires at least one token".into(),
            ));
        }
        if start_pos + tokens.len() > state.max_seq_len {
            return Err(RadianError::InvalidShape(format!(
                "prefill range {}..{} exceeds GPU HybridState max_seq_len {}",
                start_pos,
                start_pos + tokens.len(),
                state.max_seq_len
            )));
        }

        let use_wy_batch = tokens.len() > 1
            && !self.has_moe
            && self
                .layers
                .iter()
                .all(|l| matches!(l.mixer, GpuMixer::GatedDeltaNet { .. }));

        if !use_wy_batch {
            let use_graph = use_graph && self.ctx.supports_graph_capture();
            let last = tokens.len() - 1;
            for (i, &tok) in tokens[..last].iter().enumerate() {
                let _ = self.forward_token_impl(state, tok, start_pos + i, use_graph)?;
            }
            return self.forward_token_impl(state, tokens[last], start_pos + last, use_graph);
        }

        const CHUNK: usize = 64;
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let (dn_heads, dn_dk, dn_dv, dn_conv_dim, _) = self.dn_geometry;
        let qk_dim = dn_heads * dn_dk;
        let v_dim = dn_heads * dn_dv;
        let max_inter = self
            .layers
            .iter()
            .filter_map(|l| match &l.ffn {
                GpuFfn::Dense { w_gate, .. } => Some(w_gate.rows),
                GpuFfn::Moe(_) => None,
            })
            .max()
            .unwrap_or(cfg.intermediate_size)
            .max(1);
        let max_c = tokens.len().min(CHUNK);

        let d_x = self.ctx.alloc_f32(max_c * hidden)?;
        let d_xb = self.ctx.alloc_f32(max_c * hidden)?;
        let d_qkv = self.ctx.alloc_f32(max_c * dn_conv_dim.max(1))?;
        let d_z = self.ctx.alloc_f32(max_c * v_dim.max(1))?;
        let d_alpha = self.ctx.alloc_f32(max_c * dn_heads.max(1))?;
        let d_beta = self.ctx.alloc_f32(max_c * dn_heads.max(1))?;
        let d_q_thd = self.ctx.alloc_f32(max_c * qk_dim.max(1))?;
        let d_k_thd = self.ctx.alloc_f32(max_c * qk_dim.max(1))?;
        let d_v_thd = self.ctx.alloc_f32(max_c * v_dim.max(1))?;
        let d_dec_thd = self.ctx.alloc_f32(max_c * dn_heads.max(1))?;
        let d_beta_thd = self.ctx.alloc_f32(max_c * dn_heads.max(1))?;
        let d_q_htd = self.ctx.alloc_f32(max_c * qk_dim.max(1))?;
        let d_k_htd = self.ctx.alloc_f32(max_c * qk_dim.max(1))?;
        let d_v_htd = self.ctx.alloc_f32(max_c * v_dim.max(1))?;
        let d_dec_htd = self.ctx.alloc_f32(max_c * dn_heads.max(1))?;
        let d_beta_htd = self.ctx.alloc_f32(max_c * dn_heads.max(1))?;
        let d_out_htd = self.ctx.alloc_f32(max_c * v_dim.max(1))?;
        let d_out_thd = self.ctx.alloc_f32(max_c * v_dim.max(1))?;
        let d_norm_thd = self.ctx.alloc_f32(max_c * v_dim.max(1))?;
        let d_ws = self.ctx.alloc_f32(
            deltanet_chunk_prefill_workspace_elems(dn_heads, dn_dk, dn_dv, CHUNK).max(1),
        )?;
        let d_proj = self.ctx.alloc_f32(max_c * hidden)?;
        let d_gate = self.ctx.alloc_f32(max_c * max_inter)?;
        let d_up = self.ctx.alloc_f32(max_c * max_inter)?;
        let mut host_x = vec![0.0_f32; max_c * hidden];

        let mut offset = 0_usize;
        while offset < tokens.len() {
            let c = (tokens.len() - offset).min(CHUNK);
            for (ti, &tok) in tokens[offset..offset + c].iter().enumerate() {
                embedding_lookup(
                    &mut host_x[ti * hidden..(ti + 1) * hidden],
                    &self.token_embd_host.data,
                    self.token_embd_host.ggml_type,
                    self.token_embd_host.cols,
                    tok,
                )?;
            }
            self.ctx.upload_f32_async(&d_x, &host_x[..c * hidden])?;

            for layer in &self.layers {
                self.ctx.rmsnorm_rows(
                    &d_xb,
                    &d_x,
                    &layer.attn_norm,
                    c,
                    hidden,
                    cfg.rms_norm_eps,
                )?;
                if let GpuMixer::GatedDeltaNet { dn_slot, weights } = &layer.mixer {
                    let h = weights.num_heads;
                    let dk = weights.head_dim_k;
                    let dv = weights.head_dim_v;
                    let l_qk = h * dk;
                    let l_v = h * dv;

                    self.ctx.gemm_quant(
                        &d_qkv,
                        &weights.w_qkv.buf,
                        weights.w_qkv.ggml_type,
                        weights.w_qkv.rows,
                        c,
                        weights.w_qkv.cols,
                        &d_xb,
                    )?;
                    if let Some(w_z) = &weights.w_z {
                        self.ctx.gemm_quant(
                            &d_z,
                            &w_z.buf,
                            w_z.ggml_type,
                            w_z.rows,
                            c,
                            w_z.cols,
                            &d_xb,
                        )?;
                    }
                    self.ctx.gemm_quant(
                        &d_alpha,
                        &weights.w_alpha.buf,
                        weights.w_alpha.ggml_type,
                        weights.w_alpha.rows,
                        c,
                        weights.w_alpha.cols,
                        &d_xb,
                    )?;
                    self.ctx.gemm_quant(
                        &d_beta,
                        &weights.w_beta.buf,
                        weights.w_beta.ggml_type,
                        weights.w_beta.rows,
                        c,
                        weights.w_beta.cols,
                        &d_xb,
                    )?;

                    for ti in 0..c {
                        self.ctx.copy_d2d_async(
                            &state.dn_qkv_in,
                            0,
                            &d_qkv,
                            ti * weights.conv_dim * 4,
                            weights.conv_dim * 4,
                        )?;
                        self.ctx.causal_conv1d_step(
                            &state.dn_qkv_conv,
                            &state.dn_conv_states[*dn_slot],
                            &state.dn_qkv_in,
                            &weights.conv_weight,
                            weights.conv_bias.as_ref(),
                            weights.conv_dim,
                            weights.conv_kernel,
                            true,
                        )?;
                        self.ctx.split_qkv(
                            &state.dn_q,
                            &state.dn_k,
                            &state.dn_v,
                            &state.dn_qkv_conv,
                            l_qk,
                            l_v,
                        )?;
                        self.ctx.copy_d2d_async(
                            &d_q_thd,
                            ti * l_qk * 4,
                            &state.dn_q,
                            0,
                            l_qk * 4,
                        )?;
                        self.ctx.copy_d2d_async(
                            &d_k_thd,
                            ti * l_qk * 4,
                            &state.dn_k,
                            0,
                            l_qk * 4,
                        )?;
                        self.ctx
                            .copy_d2d_async(&d_v_thd, ti * l_v * 4, &state.dn_v, 0, l_v * 4)?;

                        self.ctx.copy_d2d_async(
                            &state.dn_alpha_raw,
                            0,
                            &d_alpha,
                            ti * h * 4,
                            h * 4,
                        )?;
                        self.ctx.copy_d2d_async(
                            &state.dn_beta_raw,
                            0,
                            &d_beta,
                            ti * h * 4,
                            h * 4,
                        )?;
                        self.ctx.deltanet_prep_gates(
                            &state.dn_decays,
                            &state.dn_betas,
                            &state.dn_alpha_raw,
                            &state.dn_beta_raw,
                            &weights.a_log,
                            &weights.dt_bias,
                            h,
                        )?;
                        self.ctx.copy_d2d_async(
                            &d_dec_thd,
                            ti * h * 4,
                            &state.dn_decays,
                            0,
                            h * 4,
                        )?;
                        self.ctx.copy_d2d_async(
                            &d_beta_thd,
                            ti * h * 4,
                            &state.dn_betas,
                            0,
                            h * 4,
                        )?;
                    }

                    let q_scale = 1.0_f32 / (dk as f32).sqrt();
                    self.ctx.l2_norm_heads(&d_q_thd, c * h, dk, 1e-6, q_scale)?;
                    self.ctx.l2_norm_heads(&d_k_thd, c * h, dk, 1e-6, 1.0)?;

                    self.ctx
                        .transpose_thd_to_htd(&d_q_htd, &d_q_thd, c, h, dk)?;
                    self.ctx
                        .transpose_thd_to_htd(&d_k_htd, &d_k_thd, c, h, dk)?;
                    self.ctx
                        .transpose_thd_to_htd(&d_v_htd, &d_v_thd, c, h, dv)?;
                    self.ctx
                        .transpose_thd_to_htd(&d_dec_htd, &d_dec_thd, c, h, 1)?;
                    self.ctx
                        .transpose_thd_to_htd(&d_beta_htd, &d_beta_thd, c, h, 1)?;

                    self.ctx.deltanet_chunk_prefill(
                        &state.dn_states[*dn_slot],
                        &d_out_htd,
                        &d_q_htd,
                        &d_k_htd,
                        &d_v_htd,
                        &d_dec_htd,
                        &d_beta_htd,
                        &d_ws,
                        h,
                        c,
                        dk,
                        dv,
                        CHUNK,
                    )?;
                    self.ctx
                        .transpose_htd_to_thd(&d_out_thd, &d_out_htd, c, h, dv)?;

                    let out_in = if weights.w_z.is_some() {
                        if weights.norm_shared_per_head {
                            self.ctx.gated_rmsnorm(
                                &d_norm_thd,
                                &d_out_thd,
                                &d_z,
                                &weights.norm_weight,
                                c * h,
                                dv,
                                cfg.rms_norm_eps,
                                true,
                            )?;
                        } else {
                            for ti in 0..c {
                                self.ctx.copy_d2d_async(
                                    &state.dn_out,
                                    0,
                                    &d_out_thd,
                                    ti * l_v * 4,
                                    l_v * 4,
                                )?;
                                self.ctx.copy_d2d_async(
                                    &state.dn_z,
                                    0,
                                    &d_z,
                                    ti * l_v * 4,
                                    l_v * 4,
                                )?;
                                self.ctx.gated_rmsnorm(
                                    &state.dn_norm_out,
                                    &state.dn_out,
                                    &state.dn_z,
                                    &weights.norm_weight,
                                    h,
                                    dv,
                                    cfg.rms_norm_eps,
                                    false,
                                )?;
                                self.ctx.copy_d2d_async(
                                    &d_norm_thd,
                                    ti * l_v * 4,
                                    &state.dn_norm_out,
                                    0,
                                    l_v * 4,
                                )?;
                            }
                        }
                        &d_norm_thd
                    } else {
                        if weights.norm_shared_per_head {
                            self.ctx.head_rmsnorm(
                                &d_out_thd,
                                &weights.norm_weight,
                                c * h,
                                dv,
                                cfg.rms_norm_eps,
                            )?;
                        } else {
                            let stride = dv * 4;
                            for ti in 0..c {
                                for hi in 0..h {
                                    self.ctx.head_rmsnorm_offset(
                                        &d_out_thd,
                                        (ti * h + hi) * stride,
                                        &weights.norm_weight,
                                        hi * stride,
                                        1,
                                        dv,
                                        cfg.rms_norm_eps,
                                    )?;
                                }
                            }
                        }
                        &d_out_thd
                    };

                    self.ctx.gemm_quant(
                        &d_proj,
                        &weights.w_out.buf,
                        weights.w_out.ggml_type,
                        weights.w_out.rows,
                        c,
                        weights.w_out.cols,
                        out_in,
                    )?;
                    self.ctx.add_inplace(&d_x, &d_proj, c * hidden)?;
                }

                self.ctx
                    .rmsnorm_rows(&d_xb, &d_x, &layer.ffn_norm, c, hidden, cfg.rms_norm_eps)?;
                if let GpuFfn::Dense {
                    w_gate,
                    w_up,
                    w_down,
                } = &layer.ffn
                {
                    let inter = w_gate.rows;
                    self.ctx.gemm_quant(
                        &d_gate,
                        &w_gate.buf,
                        w_gate.ggml_type,
                        inter,
                        c,
                        w_gate.cols,
                        &d_xb,
                    )?;
                    self.ctx.gemm_quant(
                        &d_up,
                        &w_up.buf,
                        w_up.ggml_type,
                        inter,
                        c,
                        w_up.cols,
                        &d_xb,
                    )?;
                    self.ctx.silu_mul_inplace(&d_gate, &d_up, c * inter)?;
                    self.ctx.gemm_quant(
                        &d_proj,
                        &w_down.buf,
                        w_down.ggml_type,
                        w_down.rows,
                        c,
                        w_down.cols,
                        &d_gate,
                    )?;
                    self.ctx.add_inplace(&d_x, &d_proj, c * hidden)?;
                }
            }

            if offset + c == tokens.len() {
                self.ctx
                    .copy_d2d_async(&state.x, 0, &d_x, (c - 1) * hidden * 4, hidden * 4)?;
            }
            self.ctx.sync()?;
            offset += c;
        }

        let end_pos = start_pos + tokens.len();
        if end_pos > state.seq_len {
            state.seq_len = end_pos;
        }

        self.enqueue_head(state)?;
        self.ctx.sync()?;
        state.logits_gpu.download_f32(&mut state.logits_host)?;
        Ok(&state.logits_host)
    }

    fn enqueue_mixer(&self, state: &HipHybridState, layer: &GpuHybridLayer) -> Result<()> {
        let cfg = &self.config;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;

        self.ctx.rmsnorm(
            &state.xb,
            &state.x,
            &layer.attn_norm,
            cfg.hidden_size,
            cfg.rms_norm_eps,
        )?;

        match &layer.mixer {
            GpuMixer::Attention { kv_slot, weights } => {
                let qkv_dot4 = self.use_dot4
                    && (weights.wq.supports_dot4()
                        || weights.wk.supports_dot4()
                        || weights.wv.supports_dot4());
                if qkv_dot4 {
                    self.ctx
                        .quantize_q8_1(&state.x_q8, &state.xb, cfg.hidden_size)?;
                }
                gemv_maybe_dot4(
                    &self.ctx,
                    &state.q,
                    &weights.wq,
                    &state.xb,
                    &state.x_q8,
                    qkv_dot4,
                )?;
                gemv_maybe_dot4(
                    &self.ctx,
                    &state.k,
                    &weights.wk,
                    &state.xb,
                    &state.x_q8,
                    qkv_dot4,
                )?;
                gemv_maybe_dot4(
                    &self.ctx,
                    &state.v,
                    &weights.wv,
                    &state.xb,
                    &state.x_q8,
                    qkv_dot4,
                )?;

                if let Some(bias) = &weights.bq {
                    self.ctx.add_inplace(&state.q, bias, q_dim)?;
                }
                if let Some(bias) = &weights.bk {
                    self.ctx.add_inplace(&state.k, bias, kv_dim)?;
                }
                if let Some(bias) = &weights.bv {
                    self.ctx.add_inplace(&state.v, bias, kv_dim)?;
                }
                if let Some(qn) = &weights.q_norm {
                    self.ctx.head_rmsnorm(
                        &state.q,
                        qn,
                        cfg.num_attention_heads,
                        cfg.head_dim,
                        cfg.rms_norm_eps,
                    )?;
                }
                if let Some(kn) = &weights.k_norm {
                    self.ctx.head_rmsnorm(
                        &state.k,
                        kn,
                        cfg.num_kv_heads,
                        cfg.head_dim,
                        cfg.rms_norm_eps,
                    )?;
                }

                self.ctx.rope_inplace_dyn(
                    &state.q,
                    cfg.num_attention_heads,
                    cfg.head_dim,
                    &state.step_params,
                    cfg.rope_theta,
                    self.neox_rope,
                )?;
                self.ctx.rope_inplace_dyn(
                    &state.k,
                    cfg.num_kv_heads,
                    cfg.head_dim,
                    &state.step_params,
                    cfg.rope_theta,
                    self.neox_rope,
                )?;
                self.ctx.kv_store_dyn(
                    &state.k_caches[*kv_slot],
                    &state.v_caches[*kv_slot],
                    &state.k,
                    &state.v,
                    &state.step_params,
                    kv_dim,
                )?;
                self.ctx.gqa_decode_dyn(
                    &state.attn_out,
                    &state.q,
                    &state.k_caches[*kv_slot],
                    &state.v_caches[*kv_slot],
                    &state.step_params,
                    cfg.num_attention_heads,
                    cfg.num_kv_heads,
                    cfg.head_dim,
                )?;

                let wo_dot4 = self.use_dot4 && weights.wo.supports_dot4();
                if wo_dot4 {
                    self.ctx
                        .quantize_q8_1(&state.x_q8, &state.attn_out, q_dim)?;
                }
                gemv_maybe_dot4(
                    &self.ctx,
                    &state.proj_out,
                    &weights.wo,
                    &state.attn_out,
                    &state.x_q8,
                    wo_dot4,
                )?;
            }
            GpuMixer::GatedDeltaNet { dn_slot, weights } => {
                let qk_dim = weights.num_heads * weights.head_dim_k;
                let v_dim = weights.num_heads * weights.head_dim_v;
                let in_dot4 = self.use_dot4
                    && (weights.w_qkv.supports_dot4()
                        || weights.w_z.as_ref().is_some_and(GpuMatrix::supports_dot4)
                        || weights.w_alpha.supports_dot4()
                        || weights.w_beta.supports_dot4());
                if in_dot4 {
                    self.ctx
                        .quantize_q8_1(&state.x_q8, &state.xb, cfg.hidden_size)?;
                }
                gemv_maybe_dot4(
                    &self.ctx,
                    &state.dn_qkv_in,
                    &weights.w_qkv,
                    &state.xb,
                    &state.x_q8,
                    in_dot4,
                )?;
                if let Some(w_z) = &weights.w_z {
                    gemv_maybe_dot4(&self.ctx, &state.dn_z, w_z, &state.xb, &state.x_q8, in_dot4)?;
                }
                gemv_maybe_dot4(
                    &self.ctx,
                    &state.dn_alpha_raw,
                    &weights.w_alpha,
                    &state.xb,
                    &state.x_q8,
                    in_dot4,
                )?;
                gemv_maybe_dot4(
                    &self.ctx,
                    &state.dn_beta_raw,
                    &weights.w_beta,
                    &state.xb,
                    &state.x_q8,
                    in_dot4,
                )?;

                self.ctx.causal_conv1d_step(
                    &state.dn_qkv_conv,
                    &state.dn_conv_states[*dn_slot],
                    &state.dn_qkv_in,
                    &weights.conv_weight,
                    weights.conv_bias.as_ref(),
                    weights.conv_dim,
                    weights.conv_kernel,
                    true,
                )?;

                // Zero-sync GPU gate prep and [q, k, v] split (HIP-Graph-capture-safe).
                self.ctx.deltanet_prep_gates(
                    &state.dn_decays,
                    &state.dn_betas,
                    &state.dn_alpha_raw,
                    &state.dn_beta_raw,
                    &weights.a_log,
                    &weights.dt_bias,
                    weights.num_heads,
                )?;
                self.ctx.split_qkv(
                    &state.dn_q,
                    &state.dn_k,
                    &state.dn_v,
                    &state.dn_qkv_conv,
                    qk_dim,
                    v_dim,
                )?;

                let q_scale = 1.0_f32 / (weights.head_dim_k as f32).sqrt();
                self.ctx.l2_norm_heads(
                    &state.dn_q,
                    weights.num_heads,
                    weights.head_dim_k,
                    1e-6,
                    q_scale,
                )?;
                self.ctx.l2_norm_heads(
                    &state.dn_k,
                    weights.num_heads,
                    weights.head_dim_k,
                    1e-6,
                    1.0,
                )?;

                self.ctx.deltanet_multihead_step(
                    &state.dn_states[*dn_slot],
                    &state.dn_out,
                    &state.dn_q,
                    &state.dn_k,
                    &state.dn_v,
                    &state.dn_decays,
                    &state.dn_betas,
                    weights.num_heads,
                    weights.head_dim_k,
                    weights.head_dim_v,
                )?;

                let dn_out_buf = if weights.w_z.is_some() {
                    self.ctx.gated_rmsnorm(
                        &state.dn_norm_out,
                        &state.dn_out,
                        &state.dn_z,
                        &weights.norm_weight,
                        weights.num_heads,
                        weights.head_dim_v,
                        cfg.rms_norm_eps,
                        weights.norm_shared_per_head,
                    )?;
                    &state.dn_norm_out
                } else {
                    if weights.norm_shared_per_head {
                        self.ctx.head_rmsnorm(
                            &state.dn_out,
                            &weights.norm_weight,
                            weights.num_heads,
                            weights.head_dim_v,
                            cfg.rms_norm_eps,
                        )?;
                    } else {
                        let stride = weights.head_dim_v * 4;
                        for h in 0..weights.num_heads {
                            self.ctx.head_rmsnorm_offset(
                                &state.dn_out,
                                h * stride,
                                &weights.norm_weight,
                                h * stride,
                                1,
                                weights.head_dim_v,
                                cfg.rms_norm_eps,
                            )?;
                        }
                    }
                    &state.dn_out
                };

                let out_dot4 = self.use_dot4 && weights.w_out.supports_dot4();
                if out_dot4 {
                    self.ctx.quantize_q8_1(&state.x_q8, dn_out_buf, v_dim)?;
                }
                gemv_maybe_dot4(
                    &self.ctx,
                    &state.proj_out,
                    &weights.w_out,
                    dn_out_buf,
                    &state.x_q8,
                    out_dot4,
                )?;
            }
            GpuMixer::Mla { mla_slot, weights } => {
                let m = weights.as_ref();
                let q_in_dot4 = match &m.q_proj {
                    GpuMlaQueryProj::Direct { wq } => {
                        self.use_dot4 && (wq.supports_dot4() || m.w_kv_a_mqa.supports_dot4())
                    }
                    GpuMlaQueryProj::Compressed { wq_a, .. } => {
                        self.use_dot4 && (wq_a.supports_dot4() || m.w_kv_a_mqa.supports_dot4())
                    }
                };
                if q_in_dot4 {
                    self.ctx
                        .quantize_q8_1(&state.x_q8, &state.xb, cfg.hidden_size)?;
                }

                gemv_maybe_dot4(
                    &self.ctx,
                    &state.mla_kv_a,
                    &m.w_kv_a_mqa,
                    &state.xb,
                    &state.x_q8,
                    q_in_dot4,
                )?;

                match &m.q_proj {
                    GpuMlaQueryProj::Direct { wq } => {
                        gemv_maybe_dot4(
                            &self.ctx,
                            &state.mla_q,
                            wq,
                            &state.xb,
                            &state.x_q8,
                            q_in_dot4,
                        )?;
                    }
                    GpuMlaQueryProj::Compressed {
                        wq_a,
                        q_a_norm,
                        wq_b,
                    } => {
                        gemv_maybe_dot4(
                            &self.ctx,
                            &state.mla_q_a,
                            wq_a,
                            &state.xb,
                            &state.x_q8,
                            q_in_dot4,
                        )?;
                        self.ctx.rmsnorm(
                            &state.mla_q_a_norm,
                            &state.mla_q_a,
                            q_a_norm,
                            wq_a.rows,
                            cfg.rms_norm_eps,
                        )?;
                        let qb_dot4 = self.use_dot4 && wq_b.supports_dot4();
                        if qb_dot4 {
                            self.ctx
                                .quantize_q8_1(&state.x_q8, &state.mla_q_a_norm, wq_a.rows)?;
                        }
                        gemv_maybe_dot4(
                            &self.ctx,
                            &state.mla_q,
                            wq_b,
                            &state.mla_q_a_norm,
                            &state.x_q8,
                            qb_dot4,
                        )?;
                    }
                }

                self.ctx.mla_split_kv_a(
                    &state.mla_c_kv_raw,
                    &state.mla_k_pe,
                    &state.mla_kv_a,
                    m.kv_lora_rank,
                    m.d_rope,
                )?;
                self.ctx.rmsnorm(
                    &state.mla_c_kv,
                    &state.mla_c_kv_raw,
                    &m.kv_a_norm,
                    m.kv_lora_rank,
                    cfg.rms_norm_eps,
                )?;

                self.ctx.rope_strided_inplace_dyn(
                    &state.mla_q,
                    m.num_heads,
                    m.d_nope + m.d_rope,
                    m.d_nope,
                    m.d_rope,
                    &state.step_params,
                    cfg.rope_theta,
                    self.neox_rope,
                )?;
                self.ctx.rope_strided_inplace_dyn(
                    &state.mla_k_pe,
                    1,
                    m.d_rope,
                    0,
                    m.d_rope,
                    &state.step_params,
                    cfg.rope_theta,
                    self.neox_rope,
                )?;
                self.ctx.mla_kv_store_dyn(
                    &state.mla_ckv_caches[*mla_slot],
                    &state.mla_kpe_caches[*mla_slot],
                    &state.mla_c_kv,
                    &state.mla_k_pe,
                    &state.step_params,
                    m.kv_lora_rank,
                    m.d_rope,
                )?;
                self.ctx.mla_q_absorb(
                    &state.mla_q_abs,
                    &state.mla_q,
                    &m.w_uk_t,
                    m.num_heads,
                    m.d_nope,
                    m.d_rope,
                    m.kv_lora_rank,
                )?;
                self.ctx.mla_decode_dyn(
                    &state.mla_o_latent,
                    &state.mla_q_abs,
                    &state.mla_q,
                    &state.mla_ckv_caches[*mla_slot],
                    &state.mla_kpe_caches[*mla_slot],
                    &state.step_params,
                    m.num_heads,
                    m.d_nope,
                    m.d_rope,
                    m.kv_lora_rank,
                    m.attn_scale,
                )?;

                let head_rows = m.d_nope + m.d_v;
                for h in 0..m.num_heads {
                    let w_off = (h * head_rows + m.d_nope) * m.kv_b_row_bytes;
                    self.ctx.gemv_quant_io_offset(
                        &state.mla_attn_out,
                        h * m.d_v * 4,
                        &m.w_kv_b.buf,
                        w_off,
                        m.w_kv_b.ggml_type,
                        m.d_v,
                        m.kv_lora_rank,
                        &state.mla_o_latent,
                        h * m.kv_lora_rank * 4,
                    )?;
                }

                let v_dim = m.num_heads * m.d_v;
                let wo_dot4 = self.use_dot4 && m.wo.supports_dot4();
                if wo_dot4 {
                    self.ctx
                        .quantize_q8_1(&state.x_q8, &state.mla_attn_out, v_dim)?;
                }
                gemv_maybe_dot4(
                    &self.ctx,
                    &state.proj_out,
                    &m.wo,
                    &state.mla_attn_out,
                    &state.x_q8,
                    wo_dot4,
                )?;
            }
        }

        self.ctx
            .add_inplace(&state.x, &state.proj_out, cfg.hidden_size)
    }

    fn enqueue_dense_ffn(
        &self,
        state: &HipHybridState,
        w_gate: &GpuMatrix,
        w_up: &GpuMatrix,
        w_down: &GpuMatrix,
    ) -> Result<()> {
        let cfg = &self.config;
        let ffn_dot4 = self.use_dot4 && (w_gate.supports_dot4() || w_up.supports_dot4());
        if ffn_dot4 {
            self.ctx
                .quantize_q8_1(&state.x_q8, &state.xb, cfg.hidden_size)?;
        }
        gemv_maybe_dot4(
            &self.ctx,
            &state.gate,
            w_gate,
            &state.xb,
            &state.x_q8,
            ffn_dot4,
        )?;
        gemv_maybe_dot4(&self.ctx, &state.up, w_up, &state.xb, &state.x_q8, ffn_dot4)?;
        self.ctx
            .silu_mul_inplace(&state.gate, &state.up, w_gate.rows)?;
        let down_dot4 = self.use_dot4 && w_down.supports_dot4();
        if down_dot4 {
            self.ctx
                .quantize_q8_1(&state.x_q8, &state.gate, w_gate.rows)?;
        }
        gemv_maybe_dot4(
            &self.ctx,
            &state.proj_out,
            w_down,
            &state.gate,
            &state.x_q8,
            down_dot4,
        )?;
        self.ctx
            .add_inplace(&state.x, &state.proj_out, cfg.hidden_size)
    }

    fn enqueue_moe_route(
        &self,
        state: &HipHybridState,
        layer: &GpuHybridLayer,
        moe: &GpuMoeFfn,
        xb_dot4: bool,
    ) -> Result<()> {
        let cfg = &self.config;
        self.ctx.rmsnorm(
            &state.xb,
            &state.x,
            &layer.ffn_norm,
            cfg.hidden_size,
            cfg.rms_norm_eps,
        )?;
        self.ctx.gemv_quant(
            &state.router_logits,
            &moe.router.buf,
            moe.router.ggml_type,
            moe.router.rows,
            moe.router.cols,
            &state.xb,
        )?;
        self.ctx.moe_topk(
            &state.topk_indices_gpu,
            &state.topk_weights_gpu,
            &state.router_logits,
            moe.num_experts,
            moe.num_active_experts,
            moe.sigmoid_mode,
            moe.renormalize_topk,
        )?;
        self.ctx.zero_fill_async(&state.moe_accum)?;
        if xb_dot4 {
            self.ctx
                .quantize_q8_1(&state.x_q8, &state.xb, cfg.hidden_size)?;
        }
        Ok(())
    }

    fn enqueue_routed_expert(
        &self,
        state: &HipHybridState,
        moe: &GpuMoeFfn,
        exp_idx: usize,
        weight: f32,
        xb_dot4: bool,
    ) -> Result<()> {
        gemv_expert_maybe_dot4(
            &self.ctx,
            &state.gate,
            &moe.experts_gate,
            exp_idx,
            &state.xb,
            &state.x_q8,
            xb_dot4,
        )?;
        gemv_expert_maybe_dot4(
            &self.ctx,
            &state.up,
            &moe.experts_up,
            exp_idx,
            &state.xb,
            &state.x_q8,
            xb_dot4,
        )?;
        self.ctx
            .silu_mul_inplace(&state.gate, &state.up, moe.experts_gate.rows)?;
        let down_dot4 = self.use_dot4 && moe.experts_down.supports_dot4();
        if down_dot4 {
            self.ctx
                .quantize_q8_1(&state.expert_q8, &state.gate, moe.experts_gate.rows)?;
        }
        gemv_expert_maybe_dot4(
            &self.ctx,
            &state.proj_out,
            &moe.experts_down,
            exp_idx,
            &state.gate,
            &state.expert_q8,
            down_dot4,
        )?;
        self.ctx.axpy_inplace(
            &state.moe_accum,
            &state.proj_out,
            weight,
            self.config.hidden_size,
        )
    }

    fn enqueue_moe_tail(
        &self,
        state: &HipHybridState,
        moe: &GpuMoeFfn,
        xb_dot4: bool,
    ) -> Result<()> {
        let hidden = self.config.hidden_size;
        if let Some(shared) = &moe.shared_expert {
            gemv_maybe_dot4(
                &self.ctx,
                &state.shared_gate,
                &shared.w_gate,
                &state.xb,
                &state.x_q8,
                xb_dot4,
            )?;
            gemv_maybe_dot4(
                &self.ctx,
                &state.shared_up,
                &shared.w_up,
                &state.xb,
                &state.x_q8,
                xb_dot4,
            )?;
            self.ctx
                .silu_mul_inplace(&state.shared_gate, &state.shared_up, shared.w_gate.rows)?;
            self.ctx.gemv_quant(
                &state.proj_out,
                &shared.w_down.buf,
                shared.w_down.ggml_type,
                shared.w_down.rows,
                shared.w_down.cols,
                &state.shared_gate,
            )?;
            if let Some(gate_w) = &shared.gate_inp {
                self.ctx.sigmoid_gate_axpy(
                    &state.moe_accum,
                    &state.proj_out,
                    &state.xb,
                    gate_w,
                    hidden,
                )?;
            } else {
                self.ctx
                    .axpy_inplace(&state.moe_accum, &state.proj_out, 1.0_f32, hidden)?;
            }
        }
        self.ctx.add_inplace(&state.x, &state.moe_accum, hidden)
    }

    fn enqueue_head(&self, state: &HipHybridState) -> Result<()> {
        let cfg = &self.config;
        self.ctx.rmsnorm(
            &state.xb,
            &state.x,
            &self.output_norm,
            cfg.hidden_size,
            cfg.rms_norm_eps,
        )?;
        let head = self
            .output_head
            .as_ref()
            .or(self.token_embd_gpu.as_ref())
            .ok_or_else(|| RadianError::InvalidConfig("missing GPU output head".into()))?;
        let head_dot4 = self.use_dot4 && head.supports_dot4();
        if head_dot4 {
            self.ctx
                .quantize_q8_1(&state.x_q8, &state.xb, cfg.hidden_size)?;
        }
        gemv_maybe_dot4(
            &self.ctx,
            &state.logits_gpu,
            head,
            &state.xb,
            &state.x_q8,
            head_dot4,
        )
    }
}

fn upload_matrix(ctx: &HipContext, mat: &QuantMatrix) -> Result<GpuMatrix> {
    let buf = ctx.upload_bytes(&mat.data)?;
    Ok(GpuMatrix {
        rows: mat.rows,
        cols: mat.cols,
        ggml_type: mat.ggml_type,
        buf,
    })
}

fn upload_expert_bank(ctx: &HipContext, bank: &ExpertBank) -> Result<GpuExpertBank> {
    let buf = ctx.upload_bytes(&bank.data)?;
    Ok(GpuExpertBank {
        rows: bank.rows,
        cols: bank.cols,
        ggml_type: bank.ggml_type,
        expert_stride_bytes: bank.expert_stride_bytes,
        buf,
    })
}

fn upload_opt_f32(ctx: &HipContext, data: Option<&[f32]>) -> Result<Option<HipBuffer>> {
    match data {
        Some(slice) => Ok(Some(ctx.upload_f32(slice)?)),
        None => Ok(None),
    }
}

fn upload_attention(
    ctx: &HipContext,
    a: &AttentionMixerWeights,
    total_bytes: &mut usize,
) -> Result<GpuAttentionWeights> {
    let wq = upload_matrix(ctx, &a.wq)?;
    let wk = upload_matrix(ctx, &a.wk)?;
    let wv = upload_matrix(ctx, &a.wv)?;
    let wo = upload_matrix(ctx, &a.wo)?;
    let bq = upload_opt_f32(ctx, a.bq.as_deref())?;
    let bk = upload_opt_f32(ctx, a.bk.as_deref())?;
    let bv = upload_opt_f32(ctx, a.bv.as_deref())?;
    let q_norm = upload_opt_f32(ctx, a.q_norm.as_deref())?;
    let k_norm = upload_opt_f32(ctx, a.k_norm.as_deref())?;
    *total_bytes +=
        wq.buf.len_bytes() + wk.buf.len_bytes() + wv.buf.len_bytes() + wo.buf.len_bytes();
    Ok(GpuAttentionWeights {
        wq,
        wk,
        wv,
        wo,
        bq,
        bk,
        bv,
        q_norm,
        k_norm,
    })
}

fn upload_deltanet(
    ctx: &HipContext,
    d: &DeltaNetMixerWeights,
    total_bytes: &mut usize,
) -> Result<GpuDeltaNetWeights> {
    let w_qkv = upload_matrix(ctx, &d.w_qkv)?;
    let w_z = match &d.w_z {
        Some(m) => Some(upload_matrix(ctx, m)?),
        None => None,
    };
    let w_alpha = upload_matrix(ctx, &d.w_alpha)?;
    let w_beta = upload_matrix(ctx, &d.w_beta)?;
    let a_log = ctx.upload_f32(&d.a_log)?;
    let dt_bias = ctx.upload_f32(&d.dt_bias)?;
    let conv_weight = ctx.upload_f32(&d.conv_weight)?;
    let conv_bias = upload_opt_f32(ctx, d.conv_bias.as_deref())?;
    let norm_weight = ctx.upload_f32(&d.norm_weight)?;
    let w_out = upload_matrix(ctx, &d.w_out)?;

    *total_bytes += w_qkv.buf.len_bytes()
        + w_z.as_ref().map_or(0, |m| m.buf.len_bytes())
        + w_alpha.buf.len_bytes()
        + w_beta.buf.len_bytes()
        + a_log.len_bytes()
        + dt_bias.len_bytes()
        + conv_weight.len_bytes()
        + norm_weight.len_bytes()
        + w_out.buf.len_bytes();

    Ok(GpuDeltaNetWeights {
        num_heads: d.num_heads,
        head_dim_k: d.head_dim_k,
        head_dim_v: d.head_dim_v,
        conv_kernel: d.conv_kernel,
        conv_dim: d.conv_dim(),
        w_qkv,
        w_z,
        w_alpha,
        w_beta,
        a_log,
        dt_bias,
        conv_weight,
        conv_bias,
        norm_weight,
        norm_shared_per_head: d.norm_weight.len() == d.head_dim_v,
        w_out,
    })
}

fn upload_mla(
    ctx: &HipContext,
    m: &MlaMixerWeights,
    total_bytes: &mut usize,
) -> Result<GpuMlaWeights> {
    let q_proj = match &m.q_proj {
        MlaQueryProj::Direct { wq } => {
            let gm = upload_matrix(ctx, wq)?;
            *total_bytes += gm.buf.len_bytes();
            GpuMlaQueryProj::Direct { wq: gm }
        }
        MlaQueryProj::Compressed {
            wq_a,
            q_a_norm,
            wq_b,
        } => {
            let ga = upload_matrix(ctx, wq_a)?;
            let gn = ctx.upload_f32(q_a_norm)?;
            let gb = upload_matrix(ctx, wq_b)?;
            *total_bytes += ga.buf.len_bytes() + gn.len_bytes() + gb.buf.len_bytes();
            GpuMlaQueryProj::Compressed {
                wq_a: ga,
                q_a_norm: gn,
                wq_b: gb,
            }
        }
    };

    let w_kv_a_mqa = upload_matrix(ctx, &m.w_kv_a_mqa)?;
    let kv_a_norm = ctx.upload_f32(&m.kv_a_norm)?;
    let w_kv_b = upload_matrix(ctx, &m.w_kv_b)?;
    let wo = upload_matrix(ctx, &m.wo)?;
    let kv_b_row_bytes = row_bytes(m.w_kv_b.ggml_type, m.kv_lora_rank)?;

    // Pre-transpose W_uk [num_heads, d_nope, kv_lora_rank] -> [num_heads, kv_lora_rank, d_nope] FP32
    // once at load time so absorbed MLA decode stays O(kv_lora_rank) per token with zero runtime dequant.
    let mut w_uk_t_host = vec![0.0_f32; m.num_heads * m.kv_lora_rank * m.d_nope];
    let mut row_tmp = vec![0.0_f32; m.kv_lora_rank];
    let head_rows = m.d_nope + m.d_v;
    for h in 0..m.num_heads {
        for d in 0..m.d_nope {
            let r_off = (h * head_rows + d) * kv_b_row_bytes;
            dequantize_row(
                &m.w_kv_b.data[r_off..r_off + kv_b_row_bytes],
                m.w_kv_b.ggml_type,
                m.kv_lora_rank,
                &mut row_tmp,
            )?;
            for (r, &val) in row_tmp.iter().enumerate() {
                w_uk_t_host[(h * m.kv_lora_rank + r) * m.d_nope + d] = val;
            }
        }
    }
    let w_uk_t = ctx.upload_f32(&w_uk_t_host)?;

    *total_bytes += w_kv_a_mqa.buf.len_bytes()
        + kv_a_norm.len_bytes()
        + w_kv_b.buf.len_bytes()
        + w_uk_t.len_bytes()
        + wo.buf.len_bytes();

    Ok(GpuMlaWeights {
        num_heads: m.num_heads,
        d_nope: m.d_nope,
        d_rope: m.d_rope,
        d_v: m.d_v,
        kv_lora_rank: m.kv_lora_rank,
        q_proj,
        w_kv_a_mqa,
        kv_a_norm,
        w_kv_b,
        kv_b_row_bytes,
        w_uk_t,
        wo,
        attn_scale: m.attn_scale,
    })
}

fn gemv_maybe_dot4(
    ctx: &HipContext,
    out: &HipBuffer,
    mat: &GpuMatrix,
    x_f32: &HipBuffer,
    x_q8: &HipBuffer,
    x_q8_ready: bool,
) -> Result<()> {
    if x_q8_ready && mat.supports_dot4() {
        ctx.gemv_dot4_offset(out, &mat.buf, 0, mat.ggml_type, mat.rows, mat.cols, x_q8)
    } else {
        ctx.gemv_quant(out, &mat.buf, mat.ggml_type, mat.rows, mat.cols, x_f32)
    }
}

fn gemv_expert_maybe_dot4(
    ctx: &HipContext,
    out: &HipBuffer,
    bank: &GpuExpertBank,
    expert_idx: usize,
    x_f32: &HipBuffer,
    x_q8: &HipBuffer,
    x_q8_ready: bool,
) -> Result<()> {
    let off = expert_idx * bank.expert_stride_bytes;
    if x_q8_ready && bank.supports_dot4() {
        ctx.gemv_dot4_offset(
            out,
            &bank.buf,
            off,
            bank.ggml_type,
            bank.rows,
            bank.cols,
            x_q8,
        )
    } else {
        ctx.gemv_quant_offset(
            out,
            &bank.buf,
            off,
            bank.ggml_type,
            bank.rows,
            bank.cols,
            x_f32,
        )
    }
}
