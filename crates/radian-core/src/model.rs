use crate::error::{RadianError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelFamily {
    /// Standard dense transformer (Llama 3, Qwen 2.5/3, Mistral).
    Dense,
    /// Standard sparse Mixture-of-Experts (Qwen3-MoE, Mixtral, GPT-OSS).
    Moe,
    /// DeepSeek-style MLA compressed KV cache + MoE + MTP.
    DeepSeekMla,
    /// Hybrid Linear-Attention (Gated DeltaNet) + Full/Sparse Attention + MoE
    /// (Qwen3-Next, Qwen4-35B-A3B, Qwen3.8-Flash-Next, Inkling 2 Mini).
    HybridDeltaNetMoe,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LayerKind {
    FullAttention,
    SparseAttention,
    MlaAttention,
    GatedDeltaNet,
}

/// Core architectural hyperparameters for a loaded model.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    pub family: ModelFamily,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_attention_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub max_context_len: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    /// Per-layer attention/recurrence schedule; length must match `num_layers`.
    pub layer_schedule: Vec<LayerKind>,
    /// Number of routed experts per MoE layer (0 for dense models).
    pub num_experts: usize,
    /// Active routed experts selected per token (top-k).
    pub num_active_experts: usize,
    /// Always-active shared experts pinned in Tier 0 Resident Spine.
    pub num_shared_experts: usize,
    /// Multi-Token Prediction (MTP) heads for native speculative decoding.
    pub mtp_heads: usize,
    /// Gated DeltaNet recurrent head dimension (0 if no DeltaNet layers).
    pub deltanet_head_dim: usize,
    /// Causal depthwise conv1d kernel size for DeltaNet layers (typically 4).
    pub deltanet_conv_kernel: usize,
    /// DeepSeek MLA query LoRA compression rank (0 if uncompressed or non-MLA).
    pub q_lora_rank: usize,
    /// DeepSeek MLA KV latent compression rank (0 if non-MLA).
    pub kv_lora_rank: usize,
    /// DeepSeek MLA decoupled RoPE head dimension (0 if non-MLA).
    pub qk_rope_head_dim: usize,
    /// Value head dimension when different from `head_dim` (0 means equal to `head_dim`).
    pub v_head_dim: usize,
}

impl ModelConfig {
    /// Build a standard 3:1 hybrid Gated DeltaNet + Attention schedule of `num_layers`.
    pub fn hybrid_3_to_1_schedule(num_layers: usize, attention_kind: LayerKind) -> Vec<LayerKind> {
        (0..num_layers)
            .map(|idx| {
                if (idx + 1) % 4 == 0 {
                    attention_kind
                } else {
                    LayerKind::GatedDeltaNet
                }
            })
            .collect()
    }

    pub fn num_deltanet_layers(&self) -> usize {
        self.layer_schedule
            .iter()
            .filter(|kind| **kind == LayerKind::GatedDeltaNet)
            .count()
    }

    pub fn num_mla_layers(&self) -> usize {
        self.layer_schedule
            .iter()
            .filter(|kind| **kind == LayerKind::MlaAttention)
            .count()
    }

    pub fn num_kv_attention_layers(&self) -> usize {
        self.layer_schedule.len() - self.num_deltanet_layers()
    }

    pub fn is_moe(&self) -> bool {
        self.num_experts > 0
    }

    pub fn validate(&self) -> Result<()> {
        if self.num_layers == 0 {
            return Err(RadianError::InvalidConfig("num_layers must be > 0".into()));
        }
        if self.layer_schedule.len() != self.num_layers {
            return Err(RadianError::InvalidConfig(format!(
                "layer_schedule len ({}) != num_layers ({})",
                self.layer_schedule.len(),
                self.num_layers
            )));
        }
        if self.num_active_experts > self.num_experts {
            return Err(RadianError::InvalidConfig(format!(
                "num_active_experts ({}) > num_experts ({})",
                self.num_active_experts, self.num_experts
            )));
        }
        if self.num_deltanet_layers() > 0 && self.deltanet_head_dim == 0 {
            return Err(RadianError::InvalidConfig(
                "deltanet_head_dim must be > 0 when GatedDeltaNet layers are present".into(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_hybrid_3_to_1_moe_config() {
        let schedule = ModelConfig::hybrid_3_to_1_schedule(40, LayerKind::SparseAttention);
        let cfg = ModelConfig {
            family: ModelFamily::HybridDeltaNetMoe,
            vocab_size: 151_936,
            hidden_size: 2048,
            num_layers: 40,
            num_attention_heads: 16,
            num_kv_heads: 2,
            head_dim: 128,
            intermediate_size: 512,
            max_context_len: 262_144,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            layer_schedule: schedule,
            num_experts: 256,
            num_active_experts: 8,
            num_shared_experts: 1,
            mtp_heads: 2,
            deltanet_head_dim: 128,
            deltanet_conv_kernel: 4,
            q_lora_rank: 0,
            kv_lora_rank: 0,
            qk_rope_head_dim: 0,
            v_head_dim: 0,
        };
        assert!(cfg.validate().is_ok());
        assert_eq!(cfg.num_deltanet_layers(), 30);
        assert_eq!(cfg.num_kv_attention_layers(), 10);
        assert!(cfg.is_moe());
    }
}
