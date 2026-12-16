pub mod deltanet_slab;
pub mod kv_pool;

use std::collections::VecDeque;

use radian_core::{LayerKind, ModelConfig, RadianError, Result};

pub use deltanet_slab::{DeltaNetLayerSlab, DeltaNetLayerSnapshot};
pub use kv_pool::{KvBlockPool, KvBlockTable, PhysicalBlockId, DEFAULT_KV_BLOCK_SIZE};

/// Monotonic identifier for a saved hybrid state checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CheckpointId(pub u64);

/// Maps a global transformer block index to its backing storage kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerStateSlot {
    /// Softmax / Sparse / MLA attention layer backed by PagedAttention KV blocks.
    KvAttention(usize),
    /// Gated DeltaNet / linear-attention layer backed by a recurrent + conv1d slab.
    GatedDeltaNet(usize),
}

/// Geometry required to initialize [`HybridStateManager`].
#[derive(Debug, Clone)]
pub struct HybridStateConfig {
    pub layer_schedule: Vec<LayerKind>,
    pub kv_dim: usize,
    pub kv_block_size: usize,
    pub max_kv_blocks: usize,
    pub deltanet_heads: usize,
    pub deltanet_head_dim_k: usize,
    pub deltanet_head_dim_v: usize,
    pub deltanet_conv_dim: usize,
    pub deltanet_conv_kernel: usize,
    /// Maximum checkpoints kept in the ring buffer (oldest is evicted automatically).
    pub max_checkpoints: usize,
}

impl HybridStateConfig {
    /// Construct a default hybrid state config from a [`ModelConfig`] and target context length.
    pub fn from_model_config(
        cfg: &ModelConfig,
        max_seq_len: usize,
        max_checkpoints: usize,
    ) -> Self {
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let kv_layers = cfg.num_kv_attention_layers();
        let block_size = DEFAULT_KV_BLOCK_SIZE;
        let blocks_per_layer = max_seq_len.div_ceil(block_size).max(1);
        // Reserve extra physical blocks for copy-on-write during checkpointing / speculation.
        let cow_headroom = kv_layers * (max_checkpoints.max(1) + 2);
        let max_kv_blocks = (kv_layers * blocks_per_layer + cow_headroom).max(1);

        let dn_head_dim = cfg.deltanet_head_dim.max(cfg.head_dim).max(1);
        let dn_heads = cfg.num_attention_heads.max(1);
        let dn_conv_dim = dn_heads * dn_head_dim * 3;
        let dn_conv_kernel = cfg.deltanet_conv_kernel.max(1);

        Self {
            layer_schedule: cfg.layer_schedule.clone(),
            kv_dim: kv_dim.max(1),
            kv_block_size: block_size,
            max_kv_blocks,
            deltanet_heads: dn_heads,
            deltanet_head_dim_k: dn_head_dim,
            deltanet_head_dim_v: dn_head_dim,
            deltanet_conv_dim: dn_conv_dim,
            deltanet_conv_kernel: dn_conv_kernel,
            max_checkpoints: max_checkpoints.max(1),
        }
    }
}

#[derive(Debug, Clone)]
struct StateCheckpoint {
    id: CheckpointId,
    seq_len: usize,
    kv_tables: Vec<KvBlockTable>,
    deltanet_snapshots: Vec<DeltaNetLayerSnapshot>,
}

/// Unified Checkpointed Hybrid State Manager for single-slot & speculative decode.
///
/// Combines:
/// 1. **PagedAttention KV blocks** (`KvBlockPool`) with copy-on-write refcounting for all
///    Full / Sparse / MLA attention layers.
/// 2. **Fixed-size Gated DeltaNet slabs** (`DeltaNetLayerSlab`) holding `(S_t, conv1d_buf)`.
/// 3. **Bounded Checkpoint Ring** guaranteeing bit-exact $O(1)$ rollback of both KV tables
///    and recurrent DeltaNet states on speculative/MTP token rejection or prefix fork.
#[derive(Debug, Clone)]
pub struct HybridStateManager {
    layer_map: Vec<LayerStateSlot>,
    kv_pool: KvBlockPool,
    kv_tables: Vec<KvBlockTable>,
    deltanet_slabs: Vec<DeltaNetLayerSlab>,
    seq_len: usize,
    checkpoints: VecDeque<StateCheckpoint>,
    max_checkpoints: usize,
    next_checkpoint_id: u64,
}

impl HybridStateManager {
    pub fn new(config: &HybridStateConfig) -> Result<Self> {
        let mut layer_map = Vec::with_capacity(config.layer_schedule.len());
        let mut kv_count = 0_usize;
        let mut dn_count = 0_usize;

        for &kind in &config.layer_schedule {
            match kind {
                LayerKind::GatedDeltaNet => {
                    layer_map.push(LayerStateSlot::GatedDeltaNet(dn_count));
                    dn_count += 1;
                }
                LayerKind::FullAttention | LayerKind::SparseAttention | LayerKind::MlaAttention => {
                    layer_map.push(LayerStateSlot::KvAttention(kv_count));
                    kv_count += 1;
                }
            }
        }

        let kv_pool = KvBlockPool::new(
            config.max_kv_blocks.max(1),
            config.kv_block_size,
            config.kv_dim,
        )?;
        let kv_tables = (0..kv_count).map(|_| KvBlockTable::default()).collect();
        let mut deltanet_slabs = Vec::with_capacity(dn_count);
        for _ in 0..dn_count {
            deltanet_slabs.push(DeltaNetLayerSlab::new(
                config.deltanet_heads,
                config.deltanet_head_dim_k,
                config.deltanet_head_dim_v,
                config.deltanet_conv_dim,
                config.deltanet_conv_kernel,
            )?);
        }

        Ok(Self {
            layer_map,
            kv_pool,
            kv_tables,
            deltanet_slabs,
            seq_len: 0,
            checkpoints: VecDeque::with_capacity(config.max_checkpoints.max(1)),
            max_checkpoints: config.max_checkpoints.max(1),
            next_checkpoint_id: 1,
        })
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    pub fn set_seq_len(&mut self, seq_len: usize) {
        self.seq_len = seq_len;
    }

    pub fn num_layers(&self) -> usize {
        self.layer_map.len()
    }

    pub fn num_kv_layers(&self) -> usize {
        self.kv_tables.len()
    }

    pub fn num_deltanet_layers(&self) -> usize {
        self.deltanet_slabs.len()
    }

    pub fn layer_slot(&self, layer_idx: usize) -> Result<LayerStateSlot> {
        self.layer_map.get(layer_idx).copied().ok_or_else(|| {
            RadianError::InvalidShape(format!(
                "layer_idx {layer_idx} out of bounds (num_layers={})",
                self.layer_map.len()
            ))
        })
    }

    pub fn kv_pool(&self) -> &KvBlockPool {
        &self.kv_pool
    }

    pub fn num_checkpoints(&self) -> usize {
        self.checkpoints.len()
    }

    /// Total memory footprint (bytes) of active recurrent DeltaNet slabs (excluding checkpoints).
    pub fn deltanet_slab_bytes(&self) -> usize {
        self.deltanet_slabs.iter().map(|s| s.state_bytes()).sum()
    }

    /// Write `(k, v)` for global `layer_idx` at token position `pos`.
    pub fn write_kv(&mut self, layer_idx: usize, pos: usize, k: &[f32], v: &[f32]) -> Result<()> {
        let kv_idx = match self.layer_slot(layer_idx)? {
            LayerStateSlot::KvAttention(idx) => idx,
            LayerStateSlot::GatedDeltaNet(_) => {
                return Err(RadianError::InvalidShape(format!(
                    "layer {layer_idx} is GatedDeltaNet, not a KV-attention layer"
                )));
            }
        };
        self.kv_pool
            .write_kv(&mut self.kv_tables[kv_idx], pos, k, v)?;
        if pos + 1 > self.seq_len {
            self.seq_len = pos + 1;
        }
        Ok(())
    }

    /// Gather contiguous `[seq_len, kv_dim]` K and V buffers for global `layer_idx`.
    pub fn gather_kv_contiguous(
        &self,
        layer_idx: usize,
        seq_len: usize,
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) -> Result<()> {
        let kv_idx = match self.layer_slot(layer_idx)? {
            LayerStateSlot::KvAttention(idx) => idx,
            LayerStateSlot::GatedDeltaNet(_) => {
                return Err(RadianError::InvalidShape(format!(
                    "layer {layer_idx} is GatedDeltaNet, not a KV-attention layer"
                )));
            }
        };
        self.kv_pool
            .gather_contiguous(&self.kv_tables[kv_idx], seq_len, k_out, v_out)
    }

    /// Read a single token's `(k, v)` vectors from paged storage for `layer_idx` at `pos`.
    pub fn read_kv(&self, layer_idx: usize, pos: usize) -> Result<(&[f32], &[f32])> {
        let kv_idx = match self.layer_slot(layer_idx)? {
            LayerStateSlot::KvAttention(idx) => idx,
            LayerStateSlot::GatedDeltaNet(_) => {
                return Err(RadianError::InvalidShape(format!(
                    "layer {layer_idx} is GatedDeltaNet, not a KV-attention layer"
                )));
            }
        };
        let table = &self.kv_tables[kv_idx];
        Ok((
            self.kv_pool.read_k(table, pos)?,
            self.kv_pool.read_v(table, pos)?,
        ))
    }

    /// Immutable reference to the DeltaNet slab of global `layer_idx`.
    pub fn deltanet_slab(&self, layer_idx: usize) -> Result<&DeltaNetLayerSlab> {
        let dn_idx = match self.layer_slot(layer_idx)? {
            LayerStateSlot::GatedDeltaNet(idx) => idx,
            LayerStateSlot::KvAttention(_) => {
                return Err(RadianError::InvalidShape(format!(
                    "layer {layer_idx} is KV-attention, not a GatedDeltaNet layer"
                )));
            }
        };
        Ok(&self.deltanet_slabs[dn_idx])
    }

    /// Mutable reference to the DeltaNet slab of global `layer_idx`.
    pub fn deltanet_slab_mut(&mut self, layer_idx: usize) -> Result<&mut DeltaNetLayerSlab> {
        let dn_idx = match self.layer_slot(layer_idx)? {
            LayerStateSlot::GatedDeltaNet(idx) => idx,
            LayerStateSlot::KvAttention(_) => {
                return Err(RadianError::InvalidShape(format!(
                    "layer {layer_idx} is KV-attention, not a GatedDeltaNet layer"
                )));
            }
        };
        Ok(&mut self.deltanet_slabs[dn_idx])
    }

    /// Capture a checkpoint of the current KV block tables and all Gated DeltaNet `(S_t, conv_buf)` slabs.
    ///
    /// KV prefix blocks are retained via reference counting (zero-copy until CoW mutation);
    /// DeltaNet recurrent states and conv1d histories are snapshotted for exact rollback.
    pub fn checkpoint(&mut self) -> CheckpointId {
        if self.checkpoints.len() >= self.max_checkpoints {
            if let Some(mut evicted) = self.checkpoints.pop_front() {
                for table in &mut evicted.kv_tables {
                    self.kv_pool.release_table(table);
                }
            }
        }

        let id = CheckpointId(self.next_checkpoint_id);
        self.next_checkpoint_id += 1;

        let kv_tables: Vec<KvBlockTable> = self
            .kv_tables
            .iter()
            .map(|table| self.kv_pool.retain_table(table))
            .collect();
        let deltanet_snapshots: Vec<DeltaNetLayerSnapshot> = self
            .deltanet_slabs
            .iter()
            .map(DeltaNetLayerSlab::snapshot)
            .collect();

        self.checkpoints.push_back(StateCheckpoint {
            id,
            seq_len: self.seq_len,
            kv_tables,
            deltanet_snapshots,
        });
        id
    }

    /// Restore both KV block tables and all Gated DeltaNet `(S_t, conv_buf)` slabs to `checkpoint_id`.
    ///
    /// The checkpoint remains available in the ring so multiple speculative branches or prefix forks
    /// can restore from the same point cleanly.
    pub fn rollback(&mut self, checkpoint_id: CheckpointId) -> Result<()> {
        let idx = self
            .checkpoints
            .iter()
            .position(|cp| cp.id == checkpoint_id)
            .ok_or_else(|| {
                RadianError::InvalidConfig(format!(
                    "checkpoint {:?} not found (may have been evicted from ring)",
                    checkpoint_id
                ))
            })?;

        // Release current active KV tables first, then retain from the checkpoint.
        for table in &mut self.kv_tables {
            self.kv_pool.release_table(table);
        }

        let cp_seq_len = self.checkpoints[idx].seq_len;
        let cp_kv_tables: Vec<KvBlockTable> = self.checkpoints[idx].kv_tables.clone();
        for (dst, src) in self.kv_tables.iter_mut().zip(cp_kv_tables.iter()) {
            *dst = self.kv_pool.retain_table(src);
        }

        for (slab, snap) in self
            .deltanet_slabs
            .iter_mut()
            .zip(self.checkpoints[idx].deltanet_snapshots.iter())
        {
            slab.restore(snap)?;
        }

        self.seq_len = cp_seq_len;
        Ok(())
    }

    /// Truncate sequence length without a checkpoint.
    ///
    /// Enforces Radian's Hybrid Linear-Attention invariant: pure attention models can truncate KV
    /// blocks directly, whereas models with Gated DeltaNet layers MUST roll back via [`Self::rollback`]
    /// because recurrent states cannot be inverted by token truncation.
    pub fn truncate_without_checkpoint(&mut self, new_seq_len: usize) -> Result<()> {
        if !self.deltanet_slabs.is_empty() {
            return Err(RadianError::InvalidConfig(
                "cannot truncate Hybrid DeltaNet state by token count; restore via checkpoint rollback()"
                    .into(),
            ));
        }
        if new_seq_len > self.seq_len {
            return Err(RadianError::InvalidShape(format!(
                "cannot truncate to {new_seq_len} > current seq_len {}",
                self.seq_len
            )));
        }
        for table in &mut self.kv_tables {
            self.kv_pool.truncate_table(table, new_seq_len);
        }
        self.seq_len = new_seq_len;
        Ok(())
    }

    /// Clear all active state and drop all checkpoints, returning all physical KV blocks to the pool.
    pub fn reset(&mut self) {
        for table in &mut self.kv_tables {
            self.kv_pool.release_table(table);
        }
        while let Some(mut cp) = self.checkpoints.pop_front() {
            for table in &mut cp.kv_tables {
                self.kv_pool.release_table(table);
            }
        }
        for slab in &mut self.deltanet_slabs {
            slab.reset();
        }
        self.seq_len = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hybrid_3_to_1_state_cfg() -> HybridStateConfig {
        HybridStateConfig {
            layer_schedule: ModelConfig::hybrid_3_to_1_schedule(4, LayerKind::FullAttention),
            kv_dim: 4,
            kv_block_size: 4,
            max_kv_blocks: 16,
            deltanet_heads: 2,
            deltanet_head_dim_k: 4,
            deltanet_head_dim_v: 4,
            deltanet_conv_dim: 12,
            deltanet_conv_kernel: 4,
            max_checkpoints: 4,
        }
    }

    #[test]
    fn hybrid_checkpoint_and_rollback_is_bit_exact() {
        let cfg = hybrid_3_to_1_state_cfg();
        let mut mgr = HybridStateManager::new(&cfg).unwrap();
        assert_eq!(mgr.num_deltanet_layers(), 3);
        assert_eq!(mgr.num_kv_layers(), 1);

        // Advance 3 prompt tokens across both DeltaNet (layers 0..2) and KV Attention (layer 3).
        for pos in 0..3 {
            let p = (pos + 1) as f32;
            for l in 0..3 {
                let slab = mgr.deltanet_slab_mut(l).unwrap();
                slab.recurrent_state_mut()[0] += p * (l as f32 + 1.0);
                slab.conv_state_mut()[pos] = p * 0.5;
            }
            mgr.write_kv(3, pos, &[p, p + 1.0, p + 2.0, p + 3.0], &[p; 4])
                .unwrap();
        }
        assert_eq!(mgr.seq_len(), 3);

        // Take checkpoint before speculative draft tokens.
        let cp = mgr.checkpoint();
        let saved_dn0_state = mgr.deltanet_slab(0).unwrap().recurrent_state().to_vec();
        let saved_dn0_conv = mgr.deltanet_slab(0).unwrap().conv_state().to_vec();

        // Speculatively advance 3 tokens (crossing KV block boundary at pos=4).
        for pos in 3..6 {
            let p = (pos + 10) as f32;
            for l in 0..3 {
                let slab = mgr.deltanet_slab_mut(l).unwrap();
                slab.recurrent_state_mut()[0] += p * 9.0;
                slab.conv_state_mut()[0] = -99.0;
            }
            mgr.write_kv(3, pos, &[p; 4], &[-p; 4]).unwrap();
        }
        assert_eq!(mgr.seq_len(), 6);
        assert_ne!(
            mgr.deltanet_slab(0).unwrap().recurrent_state(),
            saved_dn0_state.as_slice()
        );

        // Reject speculative draft -> rollback must restore both DeltaNet and KV bit-exact!
        mgr.rollback(cp).unwrap();
        assert_eq!(mgr.seq_len(), 3);
        assert_eq!(
            mgr.deltanet_slab(0).unwrap().recurrent_state(),
            saved_dn0_state.as_slice()
        );
        assert_eq!(
            mgr.deltanet_slab(0).unwrap().conv_state(),
            saved_dn0_conv.as_slice()
        );
        let (k2, v2) = mgr.read_kv(3, 2).unwrap();
        assert_eq!(k2, &[3.0, 4.0, 5.0, 6.0]);
        assert_eq!(v2, &[3.0, 3.0, 3.0, 3.0]);

        // Truncating without a checkpoint must be refused for hybrid DeltaNet models.
        assert!(mgr.truncate_without_checkpoint(2).is_err());

        // Reset releases all physical KV blocks back to the pool.
        mgr.reset();
        assert_eq!(mgr.kv_pool().allocated_blocks(), 0);
        assert_eq!(mgr.seq_len(), 0);
    }

    #[test]
    fn dense_attention_model_allows_kv_truncation() {
        let cfg = HybridStateConfig {
            layer_schedule: vec![LayerKind::FullAttention; 2],
            kv_dim: 4,
            kv_block_size: 4,
            max_kv_blocks: 8,
            deltanet_heads: 1,
            deltanet_head_dim_k: 4,
            deltanet_head_dim_v: 4,
            deltanet_conv_dim: 4,
            deltanet_conv_kernel: 4,
            max_checkpoints: 2,
        };
        let mut mgr = HybridStateManager::new(&cfg).unwrap();
        for pos in 0..6 {
            mgr.write_kv(0, pos, &[pos as f32; 4], &[1.0; 4]).unwrap();
            mgr.write_kv(1, pos, &[pos as f32; 4], &[2.0; 4]).unwrap();
        }
        assert_eq!(mgr.kv_pool().allocated_blocks(), 4);
        mgr.truncate_without_checkpoint(3).unwrap();
        assert_eq!(mgr.seq_len(), 3);
        assert_eq!(mgr.kv_pool().allocated_blocks(), 2);
    }
}
