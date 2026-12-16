use radian_backend_cpu::ops::embedding_lookup;
use radian_backend_hip::{HipBuffer, HipContext};
use radian_core::{ModelConfig, RadianError, Result};
use radian_formats::GgmlType;

use crate::dense::{DenseModel, QuantMatrix};

struct GpuMatrix {
    rows: usize,
    cols: usize,
    ggml_type: GgmlType,
    buf: HipBuffer,
}

struct GpuLayerWeights {
    attn_norm: HipBuffer,
    wq: GpuMatrix,
    wk: GpuMatrix,
    wv: GpuMatrix,
    wo: GpuMatrix,
    bq: Option<HipBuffer>,
    bk: Option<HipBuffer>,
    bv: Option<HipBuffer>,
    q_norm: Option<HipBuffer>,
    k_norm: Option<HipBuffer>,
    ffn_norm: HipBuffer,
    w_gate: GpuMatrix,
    w_up: GpuMatrix,
    w_down: GpuMatrix,
}

/// GPU-resident Dense Transformer running natively on AMD RDNA 2/3/4 via HIP.
pub struct HipDenseModel {
    pub ctx: HipContext,
    pub config: ModelConfig,
    pub arch_name: String,
    pub neox_rope: bool,
    token_embd_host: QuantMatrix,
    token_embd_gpu: Option<GpuMatrix>,
    layers: Vec<GpuLayerWeights>,
    output_norm: HipBuffer,
    output_head: Option<GpuMatrix>,
    vram_weight_bytes: usize,
}

/// GPU-resident KV cache and activation scratch buffers for zero-allocation decode.
pub struct HipDenseState {
    pub max_seq_len: usize,
    k_caches: Vec<HipBuffer>,
    v_caches: Vec<HipBuffer>,
    x: HipBuffer,
    xb: HipBuffer,
    q: HipBuffer,
    k: HipBuffer,
    v: HipBuffer,
    attn_out: HipBuffer,
    proj_out: HipBuffer,
    gate: HipBuffer,
    up: HipBuffer,
    logits_gpu: HipBuffer,
    embed_host_tmp: Vec<f32>,
    logits_host: Vec<f32>,
}

impl HipDenseState {
    pub fn new(ctx: &HipContext, cfg: &ModelConfig, max_seq_len: usize) -> Result<Self> {
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let cache_elems = max_seq_len * kv_dim;

        let mut k_caches = Vec::with_capacity(cfg.num_layers);
        let mut v_caches = Vec::with_capacity(cfg.num_layers);
        for _ in 0..cfg.num_layers {
            let mut kc = ctx.alloc_f32(cache_elems)?;
            let mut vc = ctx.alloc_f32(cache_elems)?;
            kc.zero_fill()?;
            vc.zero_fill()?;
            k_caches.push(kc);
            v_caches.push(vc);
        }

        Ok(Self {
            max_seq_len,
            k_caches,
            v_caches,
            x: ctx.alloc_f32(cfg.hidden_size)?,
            xb: ctx.alloc_f32(cfg.hidden_size)?,
            q: ctx.alloc_f32(q_dim)?,
            k: ctx.alloc_f32(kv_dim)?,
            v: ctx.alloc_f32(kv_dim)?,
            attn_out: ctx.alloc_f32(q_dim)?,
            proj_out: ctx.alloc_f32(cfg.hidden_size)?,
            gate: ctx.alloc_f32(cfg.intermediate_size)?,
            up: ctx.alloc_f32(cfg.intermediate_size)?,
            logits_gpu: ctx.alloc_f32(cfg.vocab_size)?,
            embed_host_tmp: vec![0.0_f32; cfg.hidden_size],
            logits_host: vec![0.0_f32; cfg.vocab_size],
        })
    }

    pub fn logits(&self) -> &[f32] {
        &self.logits_host
    }
}

impl HipDenseModel {
    /// Upload all quantized weights of a loaded `DenseModel` into Tier 0 GPU VRAM.
    pub fn from_dense(model: DenseModel, device_id: usize) -> Result<Self> {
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
                // Tied embeddings: upload token_embd to VRAM so lm_head runs on GPU.
                let gm = upload_matrix(&ctx, &model.token_embd)?;
                vram_weight_bytes += gm.buf.len_bytes();
                (None, Some(gm))
            }
        };

        let mut layers = Vec::with_capacity(model.layers.len());
        for layer in &model.layers {
            let attn_norm = ctx.upload_f32(&layer.attn_norm)?;
            let wq = upload_matrix(&ctx, &layer.wq)?;
            let wk = upload_matrix(&ctx, &layer.wk)?;
            let wv = upload_matrix(&ctx, &layer.wv)?;
            let wo = upload_matrix(&ctx, &layer.wo)?;
            let bq = upload_opt_f32(&ctx, layer.bq.as_deref())?;
            let bk = upload_opt_f32(&ctx, layer.bk.as_deref())?;
            let bv = upload_opt_f32(&ctx, layer.bv.as_deref())?;
            let q_norm = upload_opt_f32(&ctx, layer.q_norm.as_deref())?;
            let k_norm = upload_opt_f32(&ctx, layer.k_norm.as_deref())?;
            let ffn_norm = ctx.upload_f32(&layer.ffn_norm)?;
            let w_gate = upload_matrix(&ctx, &layer.w_gate)?;
            let w_up = upload_matrix(&ctx, &layer.w_up)?;
            let w_down = upload_matrix(&ctx, &layer.w_down)?;

            vram_weight_bytes += attn_norm.len_bytes()
                + wq.buf.len_bytes()
                + wk.buf.len_bytes()
                + wv.buf.len_bytes()
                + wo.buf.len_bytes()
                + ffn_norm.len_bytes()
                + w_gate.buf.len_bytes()
                + w_up.buf.len_bytes()
                + w_down.buf.len_bytes();

            layers.push(GpuLayerWeights {
                attn_norm,
                wq,
                wk,
                wv,
                wo,
                bq,
                bk,
                bv,
                q_norm,
                k_norm,
                ffn_norm,
                w_gate,
                w_up,
                w_down,
            });
        }

        ctx.sync()?;

        Ok(Self {
            ctx,
            config: model.config,
            arch_name: model.arch_name,
            neox_rope: model.neox_rope,
            token_embd_host: model.token_embd,
            token_embd_gpu,
            layers,
            output_norm,
            output_head,
            vram_weight_bytes,
        })
    }

    pub fn vram_weight_bytes(&self) -> usize {
        self.vram_weight_bytes
    }

    /// Execute one token completely on GPU and return host vocabulary logits.
    pub fn forward_token<'a>(
        &self,
        state: &'a mut HipDenseState,
        token_id: u32,
        pos: usize,
    ) -> Result<&'a [f32]> {
        if pos >= state.max_seq_len {
            return Err(RadianError::InvalidShape(format!(
                "position {pos} exceeds GPU state max_seq_len {}",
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
        state.x.upload_f32(&state.embed_host_tmp)?;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            self.ctx.rmsnorm(
                &state.xb,
                &state.x,
                &layer.attn_norm,
                cfg.hidden_size,
                cfg.rms_norm_eps,
            )?;

            gemv(&self.ctx, &state.q, &layer.wq, &state.xb)?;
            gemv(&self.ctx, &state.k, &layer.wk, &state.xb)?;
            gemv(&self.ctx, &state.v, &layer.wv, &state.xb)?;

            if let Some(bias) = &layer.bq {
                self.ctx.add_inplace(&state.q, bias, q_dim)?;
            }
            if let Some(bias) = &layer.bk {
                self.ctx.add_inplace(&state.k, bias, kv_dim)?;
            }
            if let Some(bias) = &layer.bv {
                self.ctx.add_inplace(&state.v, bias, kv_dim)?;
            }

            if let Some(qn) = &layer.q_norm {
                self.ctx.head_rmsnorm(
                    &state.q,
                    qn,
                    cfg.num_attention_heads,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                )?;
            }
            if let Some(kn) = &layer.k_norm {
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
                &state.k_caches[layer_idx],
                &state.v_caches[layer_idx],
                &state.k,
                &state.v,
                pos,
                kv_dim,
            )?;

            self.ctx.gqa_decode(
                &state.attn_out,
                &state.q,
                &state.k_caches[layer_idx],
                &state.v_caches[layer_idx],
                pos + 1,
                cfg.num_attention_heads,
                cfg.num_kv_heads,
                cfg.head_dim,
            )?;

            gemv(&self.ctx, &state.proj_out, &layer.wo, &state.attn_out)?;
            self.ctx
                .add_inplace(&state.x, &state.proj_out, cfg.hidden_size)?;

            self.ctx.rmsnorm(
                &state.xb,
                &state.x,
                &layer.ffn_norm,
                cfg.hidden_size,
                cfg.rms_norm_eps,
            )?;
            gemv(&self.ctx, &state.gate, &layer.w_gate, &state.xb)?;
            gemv(&self.ctx, &state.up, &layer.w_up, &state.xb)?;
            self.ctx
                .silu_mul_inplace(&state.gate, &state.up, cfg.intermediate_size)?;
            gemv(&self.ctx, &state.proj_out, &layer.w_down, &state.gate)?;
            self.ctx
                .add_inplace(&state.x, &state.proj_out, cfg.hidden_size)?;
        }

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
        gemv(&self.ctx, &state.logits_gpu, head, &state.xb)?;

        state.logits_gpu.download_f32(&mut state.logits_host)?;
        Ok(&state.logits_host)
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

fn upload_opt_f32(ctx: &HipContext, data: Option<&[f32]>) -> Result<Option<HipBuffer>> {
    match data {
        Some(slice) => Ok(Some(ctx.upload_f32(slice)?)),
        None => Ok(None),
    }
}

fn gemv(ctx: &HipContext, out: &HipBuffer, mat: &GpuMatrix, x: &HipBuffer) -> Result<()> {
    ctx.gemv_quant(out, &mat.buf, mat.ggml_type, mat.rows, mat.cols, x)
}
