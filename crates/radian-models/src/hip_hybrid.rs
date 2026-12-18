use radian_backend_cpu::ops::{embedding_lookup, MoeRoutingMode};
use radian_backend_hip::{HipBuffer, HipContext};
use radian_core::{ModelConfig, RadianError, Result};
use radian_formats::GgmlType;

use crate::dense::QuantMatrix;
use crate::hybrid::{
    AttentionMixerWeights, DeltaNetMixerWeights, ExpertBank, FfnWeights, HybridModel,
    SequenceMixerWeights,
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
    a_log_host: Vec<f32>,
    dt_bias_host: Vec<f32>,
    conv_weight: HipBuffer,
    conv_bias: Option<HipBuffer>,
    norm_weight: HipBuffer,
    norm_shared_per_head: bool,
    w_out: GpuMatrix,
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
}

struct GpuSharedExpert {
    w_gate: GpuMatrix,
    w_up: GpuMatrix,
    w_down: GpuMatrix,
    gate_inp_host: Option<Vec<f32>>,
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

/// GPU-resident Hybrid Gated DeltaNet + MoE / Standard MoE runner on AMD RDNA 2/3/4 via HIP.
pub struct HipHybridModel {
    pub ctx: HipContext,
    pub config: ModelConfig,
    pub arch_name: String,
    pub neox_rope: bool,
    pub use_dot4: bool,
    token_embd_host: QuantMatrix,
    token_embd_gpu: Option<GpuMatrix>,
    layers: Vec<GpuHybridLayer>,
    num_kv_layers: usize,
    num_dn_layers: usize,
    dn_geometry: (usize, usize, usize, usize, usize),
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

/// GPU-resident KV caches, DeltaNet recurrent slabs, and MoE scratch buffers.
pub struct HipHybridState {
    pub max_seq_len: usize,
    pub seq_len: usize,
    k_caches: Vec<HipBuffer>,
    v_caches: Vec<HipBuffer>,
    dn_states: Vec<HipBuffer>,
    dn_conv_states: Vec<HipBuffer>,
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
    // Small host staging buffers
    embed_host_tmp: Vec<f32>,
    xb_host_tmp: Vec<f32>,
    dn_alpha_host: Vec<f32>,
    dn_beta_host: Vec<f32>,
    dn_decays_host: Vec<f32>,
    dn_betas_host: Vec<f32>,
    dn_qkv_host: Vec<f32>,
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
            .max(max_inter)
            .max(max_shared)
            .max(32);

        Ok(Self {
            max_seq_len,
            seq_len: 0,
            k_caches,
            v_caches,
            dn_states,
            dn_conv_states,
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
            embed_host_tmp: vec![0.0_f32; cfg.hidden_size],
            xb_host_tmp: vec![0.0_f32; cfg.hidden_size],
            dn_alpha_host: vec![0.0_f32; dn_heads.max(1)],
            dn_beta_host: vec![0.0_f32; dn_heads.max(1)],
            dn_decays_host: vec![0.0_f32; dn_heads.max(1)],
            dn_betas_host: vec![0.0_f32; dn_heads.max(1)],
            dn_qkv_host: vec![0.0_f32; dn_conv_dim.max(1)],
            topk_indices_host: vec![0_i32; max_active],
            topk_weights_host: vec![0.0_f32; max_active],
            logits_host: vec![0.0_f32; cfg.vocab_size],
        })
    }

    pub fn logits(&self) -> &[f32] {
        &self.logits_host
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
                            vram_weight_bytes += w_gate.buf.len_bytes()
                                + w_up.buf.len_bytes()
                                + w_down.buf.len_bytes();
                            Some(GpuSharedExpert {
                                w_gate,
                                w_up,
                                w_down,
                                gate_inp_host: sh.gate_inp.clone(),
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
            token_embd_host: model.token_embd,
            token_embd_gpu,
            layers,
            num_kv_layers: kv_slot,
            num_dn_layers: dn_slot,
            dn_geometry,
            output_norm,
            output_head,
            vram_weight_bytes,
        })
    }

    pub fn vram_weight_bytes(&self) -> usize {
        self.vram_weight_bytes
    }

    /// Execute one token across all hybrid layers on GPU and return host vocabulary logits.
    pub fn forward_token<'a>(
        &self,
        state: &'a mut HipHybridState,
        token_id: u32,
        pos: usize,
    ) -> Result<&'a [f32]> {
        self.enqueue_layers(state, token_id, pos)?;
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
        )?;

        self.ctx.sync()?;
        state.logits_gpu.download_f32(&mut state.logits_host)?;
        Ok(&state.logits_host)
    }

    /// Advance the model state for an intermediate prompt token, leaving logits unchanged.
    pub fn prefill_token(
        &self,
        state: &mut HipHybridState,
        token_id: u32,
        pos: usize,
    ) -> Result<()> {
        self.enqueue_layers(state, token_id, pos)?;
        // Finish all work before the next token reuses the host upload buffers.
        self.ctx.sync()
    }

    fn enqueue_layers(&self, state: &mut HipHybridState, token_id: u32, pos: usize) -> Result<()> {
        if pos >= state.max_seq_len {
            return Err(RadianError::InvalidShape(format!(
                "position {pos} exceeds GPU HybridState max_seq_len {}",
                state.max_seq_len
            )));
        }

        let cfg = &self.config;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;

        embedding_lookup(
            &mut state.embed_host_tmp,
            &self.token_embd_host.data,
            self.token_embd_host.ggml_type,
            self.token_embd_host.cols,
            token_id,
        )?;
        self.ctx.upload_f32_async(&state.x, &state.embed_host_tmp)?;

        for layer in &self.layers {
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

                    self.ctx.rope_inplace(
                        &state.q,
                        cfg.num_attention_heads,
                        cfg.head_dim,
                        pos,
                        cfg.rope_theta,
                        self.neox_rope,
                    )?;
                    self.ctx.rope_inplace(
                        &state.k,
                        cfg.num_kv_heads,
                        cfg.head_dim,
                        pos,
                        cfg.rope_theta,
                        self.neox_rope,
                    )?;
                    self.ctx.kv_store(
                        &state.k_caches[*kv_slot],
                        &state.v_caches[*kv_slot],
                        &state.k,
                        &state.v,
                        pos,
                        kv_dim,
                    )?;
                    self.ctx.gqa_decode(
                        &state.attn_out,
                        &state.q,
                        &state.k_caches[*kv_slot],
                        &state.v_caches[*kv_slot],
                        pos + 1,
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
                        gemv_maybe_dot4(
                            &self.ctx,
                            &state.dn_z,
                            w_z,
                            &state.xb,
                            &state.x_q8,
                            in_dot4,
                        )?;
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

                    // Compute per-head decay/beta scalars and split [q, k, v].
                    self.ctx.sync()?;
                    state
                        .dn_alpha_raw
                        .download_f32(&mut state.dn_alpha_host[..weights.num_heads])?;
                    state
                        .dn_beta_raw
                        .download_f32(&mut state.dn_beta_host[..weights.num_heads])?;
                    for h in 0..weights.num_heads {
                        let a_val = state.dn_alpha_host[h] + weights.dt_bias_host[h];
                        let softplus = if a_val > 20.0 {
                            a_val
                        } else {
                            (1.0_f32 + a_val.exp()).ln()
                        };
                        state.dn_decays_host[h] = (-weights.a_log_host[h].exp() * softplus)
                            .exp()
                            .clamp(0.0, 1.0);
                        state.dn_betas_host[h] =
                            1.0_f32 / (1.0_f32 + (-state.dn_beta_host[h]).exp());
                    }
                    self.ctx.upload_f32_async(
                        &state.dn_decays,
                        &state.dn_decays_host[..weights.num_heads],
                    )?;
                    self.ctx.upload_f32_async(
                        &state.dn_betas,
                        &state.dn_betas_host[..weights.num_heads],
                    )?;

                    state
                        .dn_qkv_conv
                        .download_f32(&mut state.dn_qkv_host[..weights.conv_dim])?;
                    self.ctx
                        .upload_f32_async(&state.dn_q, &state.dn_qkv_host[..qk_dim])?;
                    self.ctx
                        .upload_f32_async(&state.dn_k, &state.dn_qkv_host[qk_dim..2 * qk_dim])?;
                    self.ctx.upload_f32_async(
                        &state.dn_v,
                        &state.dn_qkv_host[2 * qk_dim..2 * qk_dim + v_dim],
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

                    if weights.w_z.is_some() {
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
                    } else {
                        self.ctx.head_rmsnorm(
                            &state.dn_out,
                            &weights.norm_weight,
                            weights.num_heads,
                            weights.head_dim_v,
                            cfg.rms_norm_eps,
                        )?;
                        state.dn_norm_out.copy_from_device(&state.dn_out)?;
                    }

                    let out_dot4 = self.use_dot4 && weights.w_out.supports_dot4();
                    if out_dot4 {
                        self.ctx
                            .quantize_q8_1(&state.x_q8, &state.dn_norm_out, v_dim)?;
                    }
                    gemv_maybe_dot4(
                        &self.ctx,
                        &state.proj_out,
                        &weights.w_out,
                        &state.dn_norm_out,
                        &state.x_q8,
                        out_dot4,
                    )?;
                }
            }

            self.ctx
                .add_inplace(&state.x, &state.proj_out, cfg.hidden_size)?;

            self.ctx.rmsnorm(
                &state.xb,
                &state.x,
                &layer.ffn_norm,
                cfg.hidden_size,
                cfg.rms_norm_eps,
            )?;

            match &layer.ffn {
                GpuFfn::Dense {
                    w_gate,
                    w_up,
                    w_down,
                } => {
                    let ffn_dot4 =
                        self.use_dot4 && (w_gate.supports_dot4() || w_up.supports_dot4());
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
                        .add_inplace(&state.x, &state.proj_out, cfg.hidden_size)?;
                }
                GpuFfn::Moe(moe) => {
                    let GpuMoeFfn {
                        num_experts,
                        num_active_experts,
                        sigmoid_mode,
                        renormalize_topk,
                        router,
                        experts_gate,
                        experts_up,
                        experts_down,
                        shared_expert,
                    } = moe.as_ref();
                    self.ctx.gemv_quant(
                        &state.router_logits,
                        &router.buf,
                        router.ggml_type,
                        router.rows,
                        router.cols,
                        &state.xb,
                    )?;
                    self.ctx.moe_topk(
                        &state.topk_indices_gpu,
                        &state.topk_weights_gpu,
                        &state.router_logits,
                        *num_experts,
                        *num_active_experts,
                        *sigmoid_mode,
                        *renormalize_topk,
                    )?;
                    self.ctx.zero_fill_async(&state.moe_accum)?;

                    // Quantize xb once for all top-k active experts (and shared expert).
                    let xb_dot4 = self.use_dot4
                        && (experts_gate.supports_dot4() || experts_up.supports_dot4());
                    if xb_dot4 {
                        self.ctx
                            .quantize_q8_1(&state.x_q8, &state.xb, cfg.hidden_size)?;
                    }

                    self.ctx.sync()?;
                    state
                        .topk_indices_gpu
                        .download_i32(&mut state.topk_indices_host[..*num_active_experts])?;
                    state
                        .topk_weights_gpu
                        .download_f32(&mut state.topk_weights_host[..*num_active_experts])?;

                    for slot in 0..*num_active_experts {
                        let exp_idx = state.topk_indices_host[slot] as usize;
                        let weight = state.topk_weights_host[slot];

                        gemv_expert_maybe_dot4(
                            &self.ctx,
                            &state.gate,
                            experts_gate,
                            exp_idx,
                            &state.xb,
                            &state.x_q8,
                            xb_dot4,
                        )?;
                        gemv_expert_maybe_dot4(
                            &self.ctx,
                            &state.up,
                            experts_up,
                            exp_idx,
                            &state.xb,
                            &state.x_q8,
                            xb_dot4,
                        )?;
                        self.ctx
                            .silu_mul_inplace(&state.gate, &state.up, experts_gate.rows)?;

                        let down_dot4 = self.use_dot4 && experts_down.supports_dot4();
                        if down_dot4 {
                            self.ctx.quantize_q8_1(
                                &state.expert_q8,
                                &state.gate,
                                experts_gate.rows,
                            )?;
                        }
                        gemv_expert_maybe_dot4(
                            &self.ctx,
                            &state.proj_out,
                            experts_down,
                            exp_idx,
                            &state.gate,
                            &state.expert_q8,
                            down_dot4,
                        )?;
                        self.ctx.axpy_inplace(
                            &state.moe_accum,
                            &state.proj_out,
                            weight,
                            cfg.hidden_size,
                        )?;
                    }

                    if let Some(shared) = shared_expert {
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
                        self.ctx.silu_mul_inplace(
                            &state.shared_gate,
                            &state.shared_up,
                            shared.w_gate.rows,
                        )?;
                        self.ctx.gemv_quant(
                            &state.proj_out,
                            &shared.w_down.buf,
                            shared.w_down.ggml_type,
                            shared.w_down.rows,
                            shared.w_down.cols,
                            &state.shared_gate,
                        )?;
                        let shared_scale = if let Some(gate_vec) = &shared.gate_inp_host {
                            state.xb.download_f32(&mut state.xb_host_tmp)?;
                            let dot: f32 = gate_vec
                                .iter()
                                .zip(state.xb_host_tmp.iter())
                                .map(|(a, b)| a * b)
                                .sum();
                            1.0_f32 / (1.0_f32 + (-dot).exp())
                        } else {
                            1.0_f32
                        };
                        self.ctx.axpy_inplace(
                            &state.moe_accum,
                            &state.proj_out,
                            shared_scale,
                            cfg.hidden_size,
                        )?;
                    }

                    self.ctx
                        .add_inplace(&state.x, &state.moe_accum, cfg.hidden_size)?;
                }
            }
        }

        if pos + 1 > state.seq_len {
            state.seq_len = pos + 1;
        }
        Ok(())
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
    let conv_weight = ctx.upload_f32(&d.conv_weight)?;
    let conv_bias = upload_opt_f32(ctx, d.conv_bias.as_deref())?;
    let norm_weight = ctx.upload_f32(&d.norm_weight)?;
    let w_out = upload_matrix(ctx, &d.w_out)?;

    *total_bytes += w_qkv.buf.len_bytes()
        + w_z.as_ref().map_or(0, |m| m.buf.len_bytes())
        + w_alpha.buf.len_bytes()
        + w_beta.buf.len_bytes()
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
        a_log_host: d.a_log.clone(),
        dt_bias_host: d.dt_bias.clone(),
        conv_weight,
        conv_bias,
        norm_weight,
        norm_shared_per_head: d.norm_weight.len() == d.head_dim_v,
        w_out,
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
