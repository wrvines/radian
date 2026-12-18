use radian_backend_cpu::ops::embedding_lookup;
use radian_backend_vulkan::{
    VulkanBuffer, VulkanCommandGraph, VulkanContext, VulkanRecorder, VulkanSpecialization,
};
use radian_core::{ModelConfig, RadianError, Result};
use radian_formats::GgmlType;

use crate::dense::{DenseModel, QuantMatrix};

struct VkMatrix {
    rows: usize,
    cols: usize,
    ggml_type: GgmlType,
    buf: VulkanBuffer,
}

struct VkLayerWeights {
    attn_norm: VulkanBuffer,
    wq: VkMatrix,
    wk: VkMatrix,
    wv: VkMatrix,
    wo: VkMatrix,
    bq: Option<VulkanBuffer>,
    bk: Option<VulkanBuffer>,
    bv: Option<VulkanBuffer>,
    q_norm: Option<VulkanBuffer>,
    k_norm: Option<VulkanBuffer>,
    ffn_norm: VulkanBuffer,
    w_gate: VkMatrix,
    w_up: VkMatrix,
    w_down: VkMatrix,
}

/// Dense Transformer runner backed by Vulkan 1.1 Compute (Tier 1-3, incl. Polaris `gfx803`,
/// Vega/GCN 5, RDNA 1-4, and CPU software Vulkan ICDs such as Lavapipe).
pub struct VulkanDenseModel {
    pub ctx: VulkanContext,
    pub config: ModelConfig,
    pub arch_name: String,
    pub neox_rope: bool,
    token_embd_host: QuantMatrix,
    token_embd_gpu: Option<VkMatrix>,
    layers: Vec<VkLayerWeights>,
    output_norm: VulkanBuffer,
    output_head: Option<VkMatrix>,
    weight_bytes: usize,
}

/// Device KV caches, scratch storage buffers, and optional pre-recorded Vulkan command graph.
pub struct VulkanDenseState {
    pub max_seq_len: usize,
    k_caches: Vec<VulkanBuffer>,
    v_caches: Vec<VulkanBuffer>,
    x: VulkanBuffer,
    xb: VulkanBuffer,
    q: VulkanBuffer,
    k: VulkanBuffer,
    v: VulkanBuffer,
    attn_out: VulkanBuffer,
    proj_out: VulkanBuffer,
    gate: VulkanBuffer,
    up: VulkanBuffer,
    step_params: VulkanBuffer,
    logits_gpu: VulkanBuffer,
    captured_graph: Option<VulkanCommandGraph>,
    embed_host_tmp: Vec<f32>,
    logits_host: Vec<f32>,
}

impl VulkanDenseState {
    pub fn new(ctx: &VulkanContext, cfg: &ModelConfig, max_seq_len: usize) -> Result<Self> {
        let kv_dim = (cfg.num_kv_heads * cfg.head_dim).max(1);
        let q_dim = (cfg.num_attention_heads * cfg.head_dim).max(1);
        let mut k_caches = Vec::with_capacity(cfg.num_layers);
        let mut v_caches = Vec::with_capacity(cfg.num_layers);
        for _ in 0..cfg.num_layers {
            let mut kc = ctx.alloc_f32(max_seq_len * kv_dim)?;
            let mut vc = ctx.alloc_f32(max_seq_len * kv_dim)?;
            kc.zero_fill()?;
            vc.zero_fill()?;
            k_caches.push(kc);
            v_caches.push(vc);
        }
        let mut step_params = ctx.alloc_i32(2)?;
        step_params.upload_i32(&[0, 1])?;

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

impl VulkanDenseModel {
    pub fn from_dense(model: DenseModel, device_id: usize) -> Result<Self> {
        let ctx = VulkanContext::new(device_id)?;
        Self::from_dense_with_context(model, ctx)
    }

    pub fn from_dense_with_spec(
        model: DenseModel,
        device_id: usize,
        spec: VulkanSpecialization,
    ) -> Result<Self> {
        let ctx = VulkanContext::new_with_spec(device_id, spec)?;
        Self::from_dense_with_context(model, ctx)
    }

    fn from_dense_with_context(model: DenseModel, ctx: VulkanContext) -> Result<Self> {
        let mut weight_bytes = 0_usize;
        let output_norm = ctx.upload_f32(&model.output_norm)?;
        weight_bytes += output_norm.len_bytes();

        let (output_head, token_embd_gpu) = match &model.output_head {
            Some(head) => {
                let m = upload_matrix(&ctx, head)?;
                weight_bytes += m.buf.len_bytes();
                (Some(m), None)
            }
            None => {
                let m = upload_matrix(&ctx, &model.token_embd)?;
                weight_bytes += m.buf.len_bytes();
                (None, Some(m))
            }
        };

        let mut layers = Vec::with_capacity(model.layers.len());
        for l in &model.layers {
            let attn_norm = ctx.upload_f32(&l.attn_norm)?;
            let wq = upload_matrix(&ctx, &l.wq)?;
            let wk = upload_matrix(&ctx, &l.wk)?;
            let wv = upload_matrix(&ctx, &l.wv)?;
            let wo = upload_matrix(&ctx, &l.wo)?;
            let bq = upload_opt_f32(&ctx, l.bq.as_deref())?;
            let bk = upload_opt_f32(&ctx, l.bk.as_deref())?;
            let bv = upload_opt_f32(&ctx, l.bv.as_deref())?;
            let q_norm = upload_opt_f32(&ctx, l.q_norm.as_deref())?;
            let k_norm = upload_opt_f32(&ctx, l.k_norm.as_deref())?;
            let ffn_norm = ctx.upload_f32(&l.ffn_norm)?;
            let w_gate = upload_matrix(&ctx, &l.w_gate)?;
            let w_up = upload_matrix(&ctx, &l.w_up)?;
            let w_down = upload_matrix(&ctx, &l.w_down)?;
            weight_bytes += attn_norm.len_bytes()
                + wq.buf.len_bytes()
                + wk.buf.len_bytes()
                + wv.buf.len_bytes()
                + wo.buf.len_bytes()
                + ffn_norm.len_bytes()
                + w_gate.buf.len_bytes()
                + w_up.buf.len_bytes()
                + w_down.buf.len_bytes();
            layers.push(VkLayerWeights {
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
            weight_bytes,
        })
    }

    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    /// Execute one token on Vulkan without retaining the recorded command buffer.
    pub fn forward_token<'a>(
        &self,
        state: &'a mut VulkanDenseState,
        token_id: u32,
        pos: usize,
    ) -> Result<&'a [f32]> {
        self.forward_token_impl(state, token_id, pos, false)
    }

    /// Execute one token using a cached pre-recorded [`VulkanCommandGraph`] (updating only
    /// `state.x` and `state.step_params = [pos, pos + 1]` before replay).
    pub fn forward_token_graphed<'a>(
        &self,
        state: &'a mut VulkanDenseState,
        token_id: u32,
        pos: usize,
    ) -> Result<&'a [f32]> {
        self.forward_token_impl(state, token_id, pos, true)
    }

    fn forward_token_impl<'a>(
        &self,
        state: &'a mut VulkanDenseState,
        token_id: u32,
        pos: usize,
        use_graph: bool,
    ) -> Result<&'a [f32]> {
        if pos >= state.max_seq_len {
            return Err(RadianError::InvalidShape(format!(
                "position {pos} exceeds Vulkan state max_seq_len {}",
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
        state.x.upload_f32(&state.embed_host_tmp)?;
        state
            .step_params
            .upload_i32(&[pos as i32, (pos + 1) as i32])?;

        if use_graph {
            if state.captured_graph.is_none() {
                let graph = self
                    .ctx
                    .record_graph(|rec| self.record_forward(rec, state))?;
                state.captured_graph = Some(graph);
            }
            if let Some(graph) = &state.captured_graph {
                self.ctx.submit_graph(graph)?;
            }
        } else {
            let graph = self
                .ctx
                .record_graph(|rec| self.record_forward(rec, state))?;
            self.ctx.submit_graph(&graph)?;
        }

        state.logits_gpu.download_f32(&mut state.logits_host)?;
        Ok(&state.logits_host)
    }

    fn record_forward(&self, rec: &mut VulkanRecorder<'_>, state: &VulkanDenseState) -> Result<()> {
        let cfg = &self.config;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            rec.rmsnorm_heads(
                &state.xb,
                &state.x,
                &layer.attn_norm,
                1,
                cfg.hidden_size,
                cfg.rms_norm_eps,
                true,
            )?;
            rec.gemv_quant(
                &state.q,
                &layer.wq.buf,
                layer.wq.ggml_type,
                layer.wq.rows,
                layer.wq.cols,
                &state.xb,
            )?;
            rec.gemv_quant(
                &state.k,
                &layer.wk.buf,
                layer.wk.ggml_type,
                layer.wk.rows,
                layer.wk.cols,
                &state.xb,
            )?;
            rec.gemv_quant(
                &state.v,
                &layer.wv.buf,
                layer.wv.ggml_type,
                layer.wv.rows,
                layer.wv.cols,
                &state.xb,
            )?;
            if let Some(b) = &layer.bq {
                rec.add_inplace(&state.q, b, q_dim)?;
            }
            if let Some(b) = &layer.bk {
                rec.add_inplace(&state.k, b, kv_dim)?;
            }
            if let Some(b) = &layer.bv {
                rec.add_inplace(&state.v, b, kv_dim)?;
            }
            if let Some(qn) = &layer.q_norm {
                rec.rmsnorm_heads(
                    &state.q,
                    &state.q,
                    qn,
                    cfg.num_attention_heads,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                    true,
                )?;
            }
            if let Some(kn) = &layer.k_norm {
                rec.rmsnorm_heads(
                    &state.k,
                    &state.k,
                    kn,
                    cfg.num_kv_heads,
                    cfg.head_dim,
                    cfg.rms_norm_eps,
                    true,
                )?;
            }
            rec.rope_inplace_dyn(
                &state.q,
                &state.step_params,
                cfg.num_attention_heads,
                cfg.head_dim,
                cfg.rope_theta,
                self.neox_rope,
            )?;
            rec.rope_inplace_dyn(
                &state.k,
                &state.step_params,
                cfg.num_kv_heads,
                cfg.head_dim,
                cfg.rope_theta,
                self.neox_rope,
            )?;
            rec.kv_store_dyn(
                &state.k_caches[layer_idx],
                &state.v_caches[layer_idx],
                &state.k,
                &state.v,
                &state.step_params,
                kv_dim,
            )?;
            rec.gqa_decode_dyn(
                &state.attn_out,
                &state.q,
                &state.k_caches[layer_idx],
                &state.v_caches[layer_idx],
                &state.step_params,
                cfg.num_attention_heads,
                cfg.num_kv_heads,
                cfg.head_dim,
            )?;
            rec.gemv_quant(
                &state.proj_out,
                &layer.wo.buf,
                layer.wo.ggml_type,
                layer.wo.rows,
                layer.wo.cols,
                &state.attn_out,
            )?;
            rec.add_inplace(&state.x, &state.proj_out, cfg.hidden_size)?;

            rec.rmsnorm_heads(
                &state.xb,
                &state.x,
                &layer.ffn_norm,
                1,
                cfg.hidden_size,
                cfg.rms_norm_eps,
                true,
            )?;
            rec.gemv_quant(
                &state.gate,
                &layer.w_gate.buf,
                layer.w_gate.ggml_type,
                layer.w_gate.rows,
                layer.w_gate.cols,
                &state.xb,
            )?;
            rec.gemv_quant(
                &state.up,
                &layer.w_up.buf,
                layer.w_up.ggml_type,
                layer.w_up.rows,
                layer.w_up.cols,
                &state.xb,
            )?;
            rec.silu_mul_inplace(&state.gate, &state.up, layer.w_gate.rows)?;
            rec.gemv_quant(
                &state.proj_out,
                &layer.w_down.buf,
                layer.w_down.ggml_type,
                layer.w_down.rows,
                layer.w_down.cols,
                &state.gate,
            )?;
            rec.add_inplace(&state.x, &state.proj_out, cfg.hidden_size)?;
        }

        rec.rmsnorm_heads(
            &state.xb,
            &state.x,
            &self.output_norm,
            1,
            cfg.hidden_size,
            cfg.rms_norm_eps,
            true,
        )?;
        let head = self
            .output_head
            .as_ref()
            .or(self.token_embd_gpu.as_ref())
            .ok_or_else(|| RadianError::InvalidConfig("missing Vulkan output head".into()))?;
        rec.gemv_quant(
            &state.logits_gpu,
            &head.buf,
            head.ggml_type,
            head.rows,
            head.cols,
            &state.xb,
        )
    }
}

fn upload_matrix(ctx: &VulkanContext, mat: &QuantMatrix) -> Result<VkMatrix> {
    if !matches!(
        mat.ggml_type,
        GgmlType::F32 | GgmlType::Q4_0 | GgmlType::Q8_0 | GgmlType::Q4K
    ) {
        return Err(RadianError::UnsupportedArch(format!(
            "VulkanDenseModel does not yet support {} weights (supported: F32, Q4_0, Q8_0, Q4_K)",
            mat.ggml_type
        )));
    }
    let buf = ctx.upload_bytes(&mat.data)?;
    Ok(VkMatrix {
        rows: mat.rows,
        cols: mat.cols,
        ggml_type: mat.ggml_type,
        buf,
    })
}

fn upload_opt_f32(ctx: &VulkanContext, data: Option<&[f32]>) -> Result<Option<VulkanBuffer>> {
    match data {
        Some(slice) => Ok(Some(ctx.upload_f32(slice)?)),
        None => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dense::{DenseLayerWeights, DenseState};
    use radian_core::{LayerKind, ModelFamily};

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

    #[test]
    fn vulkan_dense_graphed_matches_cpu_oracle_if_available() {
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
            q_lora_rank: 0,
            kv_lora_rank: 0,
            qk_rope_head_dim: 0,
            v_head_dim: 0,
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
        let cpu_model = DenseModel {
            config: cfg.clone(),
            arch_name: "qwen3".to_string(),
            neox_rope: true,
            token_embd: f32_matrix(16, 8, 0.1),
            layers: vec![make_layer(), make_layer()],
            output_norm: vec![1.0; 8],
            output_head: None,
        };

        // Test both Wave32 (RDNA) and Wave64 (Tier 3 Polaris strict FP32) when Vulkan + glslc exist.
        for spec in [
            VulkanSpecialization::default(),
            VulkanSpecialization::tier3_strict(),
        ] {
            let Ok(vk_model) = VulkanDenseModel::from_dense_with_spec(cpu_model.clone(), 0, spec)
            else {
                return;
            };
            let mut cpu_state = DenseState::new(&cfg, 32);
            let mut vk_state = VulkanDenseState::new(&vk_model.ctx, &cfg, 32).unwrap();

            for (pos, &tok) in [1_u32, 4, 7, 2, 11].iter().enumerate() {
                let cpu_logits = cpu_model
                    .forward_token(&mut cpu_state, tok, pos, 1)
                    .unwrap();
                let vk_logits = vk_model
                    .forward_token_graphed(&mut vk_state, tok, pos)
                    .unwrap();
                for (a, b) in cpu_logits.iter().zip(vk_logits.iter()) {
                    assert!(
                        (a - b).abs() < 1e-4,
                        "VulkanDenseModel mismatch at pos={pos}, sg={}: cpu={a} vs vk={b}",
                        spec.subgroup_size
                    );
                }
                assert!(vk_state.has_captured_graph());
            }
        }
    }
}
