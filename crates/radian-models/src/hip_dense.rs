use radian_backend_cpu::ops::embedding_lookup;
use radian_backend_hip::{HipBuffer, HipContext, HipGraphHandle};
use radian_core::{ModelConfig, RadianError, Result};
use radian_formats::GgmlType;

use crate::dense::{DenseModel, QuantMatrix};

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
    pub use_dot4: bool,
    token_embd_host: QuantMatrix,
    token_embd_gpu: Option<GpuMatrix>,
    layers: Vec<GpuLayerWeights>,
    output_norm: HipBuffer,
    output_head: Option<GpuMatrix>,
    vram_weight_bytes: usize,
}

/// GPU-resident KV cache, activation scratch buffers, and optional captured HIP Graph.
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
    /// Pre-allocated Q8_1 scratch buffer sized for max(hidden_size, q_dim, intermediate_size).
    x_q8: HipBuffer,
    /// Device-resident `[pos, seq_len]` i32 parameter buffer for HIP Graph decode replay.
    step_params: HipBuffer,
    logits_gpu: HipBuffer,
    captured_graph: Option<HipGraphHandle>,
    embed_host_tmp: Vec<f32>,
    logits_host: Vec<f32>,
}

impl HipDenseState {
    pub fn new(ctx: &HipContext, cfg: &ModelConfig, max_seq_len: usize) -> Result<Self> {
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let cache_elems = max_seq_len * kv_dim;
        let max_q8_cols = cfg
            .hidden_size
            .max(q_dim)
            .max(cfg.intermediate_size)
            .max(32);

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

        let mut step_params = ctx.alloc_i32(2)?;
        step_params.zero_fill()?;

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
            x_q8: ctx.alloc_q8_1(max_q8_cols)?,
            step_params,
            logits_gpu: ctx.alloc_f32(cfg.vocab_size)?,
            captured_graph: None,
            embed_host_tmp: vec![0.0_f32; cfg.hidden_size],
            logits_host: vec![0.0_f32; cfg.vocab_size],
        })
    }

    pub fn logits(&self) -> &[f32] {
        &self.logits_host
    }

    pub fn has_captured_graph(&self) -> bool {
        self.captured_graph.is_some()
    }

    pub fn invalidate_graph(&mut self) {
        self.captured_graph = None;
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
            use_dot4: true,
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

    /// Execute one token completely on GPU (eager stream launch) and return host vocabulary logits.
    pub fn forward_token<'a>(
        &self,
        state: &'a mut HipDenseState,
        token_id: u32,
        pos: usize,
    ) -> Result<&'a [f32]> {
        self.forward_token_impl(state, token_id, pos, false)
    }

    /// Execute one token on GPU using HIP Graph capture + replay when supported by ROCm.
    ///
    /// Eliminates per-kernel CPU launch overhead by recording the entire transformer forward pass
    /// once with device-resident `[pos, seq_len]` parameters and replaying via `hipGraphLaunch`.
    pub fn forward_token_graphed<'a>(
        &self,
        state: &'a mut HipDenseState,
        token_id: u32,
        pos: usize,
    ) -> Result<&'a [f32]> {
        self.forward_token_impl(state, token_id, pos, self.ctx.supports_graph_capture())
    }

    /// Prefill a slice of prompt tokens starting at `start_pos` using chunked batched GEMM
    /// (`gemm_quant`, chunk size 64) for linear projections, returning the final token's logits.
    pub fn prefill_tokens<'a>(
        &self,
        state: &'a mut HipDenseState,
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
                "prefill range {}..{} exceeds GPU state max_seq_len {}",
                start_pos,
                start_pos + tokens.len(),
                state.max_seq_len
            )));
        }
        if tokens.len() == 1 {
            return if use_graph {
                self.forward_token_graphed(state, tokens[0], start_pos)
            } else {
                self.forward_token(state, tokens[0], start_pos)
            };
        }

        const CHUNK: usize = 64;
        let cfg = &self.config;
        let hidden = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let max_inter = self
            .layers
            .iter()
            .map(|l| l.w_gate.rows)
            .max()
            .unwrap_or(cfg.intermediate_size)
            .max(1);
        let max_c = tokens.len().min(CHUNK);

        let d_x = self.ctx.alloc_f32(max_c * hidden)?;
        let d_xb = self.ctx.alloc_f32(max_c * hidden)?;
        let d_q = self.ctx.alloc_f32(max_c * q_dim)?;
        let d_k = self.ctx.alloc_f32(max_c * kv_dim)?;
        let d_v = self.ctx.alloc_f32(max_c * kv_dim)?;
        let d_attn = self.ctx.alloc_f32(max_c * q_dim)?;
        let d_proj = self.ctx.alloc_f32(max_c * hidden)?;
        let d_gate = self.ctx.alloc_f32(max_c * max_inter)?;
        let d_up = self.ctx.alloc_f32(max_c * max_inter)?;
        let mut host_x = vec![0.0_f32; max_c * hidden];

        let mut offset = 0_usize;
        while offset < tokens.len() {
            let c = (tokens.len() - offset).min(CHUNK);
            let base_pos = start_pos + offset;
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

            for (layer_idx, layer) in self.layers.iter().enumerate() {
                self.ctx.rmsnorm_rows(
                    &d_xb,
                    &d_x,
                    &layer.attn_norm,
                    c,
                    hidden,
                    cfg.rms_norm_eps,
                )?;
                self.ctx.gemm_quant(
                    &d_q,
                    &layer.wq.buf,
                    layer.wq.ggml_type,
                    layer.wq.rows,
                    c,
                    layer.wq.cols,
                    &d_xb,
                )?;
                self.ctx.gemm_quant(
                    &d_k,
                    &layer.wk.buf,
                    layer.wk.ggml_type,
                    layer.wk.rows,
                    c,
                    layer.wk.cols,
                    &d_xb,
                )?;
                self.ctx.gemm_quant(
                    &d_v,
                    &layer.wv.buf,
                    layer.wv.ggml_type,
                    layer.wv.rows,
                    c,
                    layer.wv.cols,
                    &d_xb,
                )?;

                if let Some(bias) = &layer.bq {
                    for ti in 0..c {
                        self.ctx
                            .add_inplace_offset(&d_q, ti * q_dim * 4, bias, q_dim)?;
                    }
                }
                if let Some(bias) = &layer.bk {
                    for ti in 0..c {
                        self.ctx
                            .add_inplace_offset(&d_k, ti * kv_dim * 4, bias, kv_dim)?;
                    }
                }
                if let Some(bias) = &layer.bv {
                    for ti in 0..c {
                        self.ctx
                            .add_inplace_offset(&d_v, ti * kv_dim * 4, bias, kv_dim)?;
                    }
                }
                if let Some(qn) = &layer.q_norm {
                    self.ctx.head_rmsnorm(
                        &d_q,
                        qn,
                        c * cfg.num_attention_heads,
                        cfg.head_dim,
                        cfg.rms_norm_eps,
                    )?;
                }
                if let Some(kn) = &layer.k_norm {
                    self.ctx.head_rmsnorm(
                        &d_k,
                        kn,
                        c * cfg.num_kv_heads,
                        cfg.head_dim,
                        cfg.rms_norm_eps,
                    )?;
                }

                for ti in 0..c {
                    let pos = base_pos + ti;
                    self.ctx.rope_inplace_offset(
                        &d_q,
                        ti * q_dim * 4,
                        cfg.num_attention_heads,
                        cfg.head_dim,
                        pos,
                        cfg.rope_theta,
                        self.neox_rope,
                    )?;
                    self.ctx.rope_inplace_offset(
                        &d_k,
                        ti * kv_dim * 4,
                        cfg.num_kv_heads,
                        cfg.head_dim,
                        pos,
                        cfg.rope_theta,
                        self.neox_rope,
                    )?;
                    self.ctx.kv_store_offset(
                        &state.k_caches[layer_idx],
                        &state.v_caches[layer_idx],
                        &d_k,
                        ti * kv_dim * 4,
                        &d_v,
                        ti * kv_dim * 4,
                        pos,
                        kv_dim,
                    )?;
                    self.ctx.gqa_decode_offset(
                        &d_attn,
                        ti * q_dim * 4,
                        &d_q,
                        ti * q_dim * 4,
                        &state.k_caches[layer_idx],
                        &state.v_caches[layer_idx],
                        pos + 1,
                        cfg.num_attention_heads,
                        cfg.num_kv_heads,
                        cfg.head_dim,
                    )?;
                }

                self.ctx.gemm_quant(
                    &d_proj,
                    &layer.wo.buf,
                    layer.wo.ggml_type,
                    layer.wo.rows,
                    c,
                    layer.wo.cols,
                    &d_attn,
                )?;
                self.ctx.add_inplace(&d_x, &d_proj, c * hidden)?;

                self.ctx
                    .rmsnorm_rows(&d_xb, &d_x, &layer.ffn_norm, c, hidden, cfg.rms_norm_eps)?;
                let inter = layer.w_gate.rows;
                self.ctx.gemm_quant(
                    &d_gate,
                    &layer.w_gate.buf,
                    layer.w_gate.ggml_type,
                    inter,
                    c,
                    layer.w_gate.cols,
                    &d_xb,
                )?;
                self.ctx.gemm_quant(
                    &d_up,
                    &layer.w_up.buf,
                    layer.w_up.ggml_type,
                    inter,
                    c,
                    layer.w_up.cols,
                    &d_xb,
                )?;
                self.ctx.silu_mul_inplace(&d_gate, &d_up, c * inter)?;
                self.ctx.gemm_quant(
                    &d_proj,
                    &layer.w_down.buf,
                    layer.w_down.ggml_type,
                    layer.w_down.rows,
                    c,
                    layer.w_down.cols,
                    &d_gate,
                )?;
                self.ctx.add_inplace(&d_x, &d_proj, c * hidden)?;
            }

            if offset + c == tokens.len() {
                self.ctx
                    .copy_d2d_async(&state.x, 0, &d_x, (c - 1) * hidden * 4, hidden * 4)?;
            }
            // Keep host_x alive until async upload finishes before next chunk overwrites it.
            self.ctx.sync()?;
            offset += c;
        }

        self.ctx.rmsnorm(
            &state.xb,
            &state.x,
            &self.output_norm,
            hidden,
            cfg.rms_norm_eps,
        )?;
        let head = self
            .output_head
            .as_ref()
            .or(self.token_embd_gpu.as_ref())
            .ok_or_else(|| RadianError::InvalidConfig("missing GPU output head".into()))?;
        let head_dot4 = self.use_dot4 && head.supports_dot4();
        if head_dot4 {
            self.ctx.quantize_q8_1(&state.x_q8, &state.xb, hidden)?;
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

    fn forward_token_impl<'a>(
        &self,
        state: &'a mut HipDenseState,
        token_id: u32,
        pos: usize,
        use_graph: bool,
    ) -> Result<&'a [f32]> {
        if pos >= state.max_seq_len {
            return Err(RadianError::InvalidShape(format!(
                "position {pos} exceeds GPU state max_seq_len {}",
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

        if use_graph {
            if state.captured_graph.is_none() {
                let graph = self
                    .ctx
                    .capture_graph(|| self.enqueue_forward_kernels(state))?;
                state.captured_graph = Some(graph);
            }
            if let Some(graph) = &state.captured_graph {
                self.ctx.launch_graph(graph)?;
            }
        } else {
            self.enqueue_forward_kernels(state)?;
        }

        self.ctx.sync()?;
        state.logits_gpu.download_f32(&mut state.logits_host)?;
        Ok(&state.logits_host)
    }

    /// Enqueue all device kernels for one token using dynamic `[pos, seq_len]` in `state.step_params`.
    fn enqueue_forward_kernels(&self, state: &HipDenseState) -> Result<()> {
        let cfg = &self.config;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            self.ctx.rmsnorm(
                &state.xb,
                &state.x,
                &layer.attn_norm,
                cfg.hidden_size,
                cfg.rms_norm_eps,
            )?;

            // Quantize xb once for Q/K/V if any of them use dot4-eligible Q4_0 / Q4_K weights.
            let qkv_dot4 = self.use_dot4
                && (layer.wq.supports_dot4()
                    || layer.wk.supports_dot4()
                    || layer.wv.supports_dot4());
            if qkv_dot4 {
                self.ctx
                    .quantize_q8_1(&state.x_q8, &state.xb, cfg.hidden_size)?;
            }

            gemv_maybe_dot4(
                &self.ctx,
                &state.q,
                &layer.wq,
                &state.xb,
                &state.x_q8,
                qkv_dot4,
            )?;
            gemv_maybe_dot4(
                &self.ctx,
                &state.k,
                &layer.wk,
                &state.xb,
                &state.x_q8,
                qkv_dot4,
            )?;
            gemv_maybe_dot4(
                &self.ctx,
                &state.v,
                &layer.wv,
                &state.xb,
                &state.x_q8,
                qkv_dot4,
            )?;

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
                &state.k_caches[layer_idx],
                &state.v_caches[layer_idx],
                &state.k,
                &state.v,
                &state.step_params,
                kv_dim,
            )?;

            self.ctx.gqa_decode_dyn(
                &state.attn_out,
                &state.q,
                &state.k_caches[layer_idx],
                &state.v_caches[layer_idx],
                &state.step_params,
                cfg.num_attention_heads,
                cfg.num_kv_heads,
                cfg.head_dim,
            )?;

            let wo_dot4 = self.use_dot4 && layer.wo.supports_dot4();
            if wo_dot4 {
                self.ctx
                    .quantize_q8_1(&state.x_q8, &state.attn_out, q_dim)?;
            }
            gemv_maybe_dot4(
                &self.ctx,
                &state.proj_out,
                &layer.wo,
                &state.attn_out,
                &state.x_q8,
                wo_dot4,
            )?;
            self.ctx
                .add_inplace(&state.x, &state.proj_out, cfg.hidden_size)?;

            self.ctx.rmsnorm(
                &state.xb,
                &state.x,
                &layer.ffn_norm,
                cfg.hidden_size,
                cfg.rms_norm_eps,
            )?;

            let ffn_in_dot4 =
                self.use_dot4 && (layer.w_gate.supports_dot4() || layer.w_up.supports_dot4());
            if ffn_in_dot4 {
                self.ctx
                    .quantize_q8_1(&state.x_q8, &state.xb, cfg.hidden_size)?;
            }
            gemv_maybe_dot4(
                &self.ctx,
                &state.gate,
                &layer.w_gate,
                &state.xb,
                &state.x_q8,
                ffn_in_dot4,
            )?;
            gemv_maybe_dot4(
                &self.ctx,
                &state.up,
                &layer.w_up,
                &state.xb,
                &state.x_q8,
                ffn_in_dot4,
            )?;
            self.ctx
                .silu_mul_inplace(&state.gate, &state.up, cfg.intermediate_size)?;

            let down_dot4 = self.use_dot4 && layer.w_down.supports_dot4();
            if down_dot4 {
                self.ctx
                    .quantize_q8_1(&state.x_q8, &state.gate, cfg.intermediate_size)?;
            }
            gemv_maybe_dot4(
                &self.ctx,
                &state.proj_out,
                &layer.w_down,
                &state.gate,
                &state.x_q8,
                down_dot4,
            )?;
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

fn upload_opt_f32(ctx: &HipContext, data: Option<&[f32]>) -> Result<Option<HipBuffer>> {
    match data {
        Some(slice) => Ok(Some(ctx.upload_f32(slice)?)),
        None => Ok(None),
    }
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
