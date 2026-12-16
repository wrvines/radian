use radian_core::{RadianError, Result};

/// Fixed-size per-layer recurrent state slab for a Gated DeltaNet / SSM layer.
///
/// Holds:
/// - `recurrent_state`: `[num_heads, head_dim_k, head_dim_v]` row-major FP32 state matrix $S_t$
/// - `conv_state`: `[conv_dim, conv_history_len]` causal depthwise conv1d shift buffer
///   storing the previous `conv_kernel - 1` input frames per channel.
#[derive(Debug, Clone, PartialEq)]
pub struct DeltaNetLayerSlab {
    num_heads: usize,
    head_dim_k: usize,
    head_dim_v: usize,
    conv_dim: usize,
    conv_kernel: usize,
    /// Flattened `[num_heads * head_dim_k * head_dim_v]`.
    recurrent_state: Vec<f32>,
    /// Flattened `[conv_dim * conv_history_len]` where `conv_history_len = conv_kernel.saturating_sub(1)`.
    conv_state: Vec<f32>,
}

/// Immutable snapshot of a single [`DeltaNetLayerSlab`] for $O(1)$ rollback / prefix fork.
#[derive(Debug, Clone, PartialEq)]
pub struct DeltaNetLayerSnapshot {
    recurrent_state: Vec<f32>,
    conv_state: Vec<f32>,
}

impl DeltaNetLayerSlab {
    pub fn new(
        num_heads: usize,
        head_dim_k: usize,
        head_dim_v: usize,
        conv_dim: usize,
        conv_kernel: usize,
    ) -> Result<Self> {
        if num_heads == 0 || head_dim_k == 0 || head_dim_v == 0 {
            return Err(RadianError::InvalidConfig(format!(
                "invalid DeltaNet slab dims: heads={num_heads}, dk={head_dim_k}, dv={head_dim_v}"
            )));
        }
        let history_len = conv_kernel.saturating_sub(1);
        Ok(Self {
            num_heads,
            head_dim_k,
            head_dim_v,
            conv_dim,
            conv_kernel,
            recurrent_state: vec![0.0_f32; num_heads * head_dim_k * head_dim_v],
            conv_state: vec![0.0_f32; conv_dim * history_len],
        })
    }

    pub fn num_heads(&self) -> usize {
        self.num_heads
    }

    pub fn head_dim_k(&self) -> usize {
        self.head_dim_k
    }

    pub fn head_dim_v(&self) -> usize {
        self.head_dim_v
    }

    pub fn conv_dim(&self) -> usize {
        self.conv_dim
    }

    pub fn conv_kernel(&self) -> usize {
        self.conv_kernel
    }

    pub fn conv_history_len(&self) -> usize {
        self.conv_kernel.saturating_sub(1)
    }

    pub fn state_bytes(&self) -> usize {
        (self.recurrent_state.len() + self.conv_state.len()) * std::mem::size_of::<f32>()
    }

    pub fn recurrent_state(&self) -> &[f32] {
        &self.recurrent_state
    }

    pub fn recurrent_state_mut(&mut self) -> &mut [f32] {
        &mut self.recurrent_state
    }

    pub fn head_state(&self, head: usize) -> Result<&[f32]> {
        if head >= self.num_heads {
            return Err(RadianError::InvalidShape(format!(
                "DeltaNet head {head} out of range (num_heads={})",
                self.num_heads
            )));
        }
        let stride = self.head_dim_k * self.head_dim_v;
        let off = head * stride;
        Ok(&self.recurrent_state[off..off + stride])
    }

    pub fn head_state_mut(&mut self, head: usize) -> Result<&mut [f32]> {
        if head >= self.num_heads {
            return Err(RadianError::InvalidShape(format!(
                "DeltaNet head {head} out of range (num_heads={})",
                self.num_heads
            )));
        }
        let stride = self.head_dim_k * self.head_dim_v;
        let off = head * stride;
        Ok(&mut self.recurrent_state[off..off + stride])
    }

    pub fn conv_state(&self) -> &[f32] {
        &self.conv_state
    }

    pub fn conv_state_mut(&mut self) -> &mut [f32] {
        &mut self.conv_state
    }

    pub fn reset(&mut self) {
        self.recurrent_state.fill(0.0);
        self.conv_state.fill(0.0);
    }

    pub fn snapshot(&self) -> DeltaNetLayerSnapshot {
        DeltaNetLayerSnapshot {
            recurrent_state: self.recurrent_state.clone(),
            conv_state: self.conv_state.clone(),
        }
    }

    pub fn restore(&mut self, snap: &DeltaNetLayerSnapshot) -> Result<()> {
        if snap.recurrent_state.len() != self.recurrent_state.len()
            || snap.conv_state.len() != self.conv_state.len()
        {
            return Err(RadianError::InvalidShape(
                "DeltaNet snapshot dimensions do not match layer slab".into(),
            ));
        }
        self.recurrent_state.copy_from_slice(&snap.recurrent_state);
        self.conv_state.copy_from_slice(&snap.conv_state);
        Ok(())
    }
}
