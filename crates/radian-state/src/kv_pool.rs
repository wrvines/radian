use radian_core::{RadianError, Result};

/// Default PagedAttention KV block size (tokens per physical block).
pub const DEFAULT_KV_BLOCK_SIZE: usize = 16;

/// Handle to a physical KV cache block inside [`KvBlockPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PhysicalBlockId(pub usize);

#[derive(Debug, Clone)]
struct PhysicalBlock {
    ref_count: usize,
    /// `[block_size * kv_dim]` FP32 keys.
    k: Vec<f32>,
    /// `[block_size * kv_dim]` FP32 values.
    v: Vec<f32>,
}

/// Logical-to-physical block table for a single attention layer of one sequence slot.
#[derive(Debug, Clone, Default)]
pub struct KvBlockTable {
    blocks: Vec<PhysicalBlockId>,
}

impl KvBlockTable {
    pub fn blocks(&self) -> &[PhysicalBlockId] {
        &self.blocks
    }

    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }
}

/// PagedAttention KV block allocator with reference counting and copy-on-write (CoW).
///
/// Each physical block holds `block_size` tokens of `(K, V)` vectors of width `kv_dim`
/// (`num_kv_heads * head_dim`). Blocks are shared across forks and checkpoints via
/// `ref_count`, and copied lazily if a writer mutates a shared tail block.
#[derive(Debug, Clone)]
pub struct KvBlockPool {
    block_size: usize,
    kv_dim: usize,
    blocks: Vec<PhysicalBlock>,
    free_list: Vec<PhysicalBlockId>,
}

impl KvBlockPool {
    pub fn new(num_blocks: usize, block_size: usize, kv_dim: usize) -> Result<Self> {
        if block_size == 0 || kv_dim == 0 {
            return Err(RadianError::InvalidConfig(format!(
                "KV block pool requires non-zero block_size ({block_size}) and kv_dim ({kv_dim})"
            )));
        }
        let elems = block_size * kv_dim;
        let blocks = (0..num_blocks)
            .map(|_| PhysicalBlock {
                ref_count: 0,
                k: vec![0.0_f32; elems],
                v: vec![0.0_f32; elems],
            })
            .collect();
        // Pop from the end gives ascending IDs 0, 1, 2, ...
        let free_list = (0..num_blocks).rev().map(PhysicalBlockId).collect();
        Ok(Self {
            block_size,
            kv_dim,
            blocks,
            free_list,
        })
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn kv_dim(&self) -> usize {
        self.kv_dim
    }

    pub fn total_blocks(&self) -> usize {
        self.blocks.len()
    }

    pub fn free_blocks(&self) -> usize {
        self.free_list.len()
    }

    pub fn allocated_blocks(&self) -> usize {
        self.blocks.len() - self.free_list.len()
    }

    pub fn ref_count(&self, id: PhysicalBlockId) -> usize {
        self.blocks.get(id.0).map_or(0, |b| b.ref_count)
    }

    /// Allocate a fresh physical block with `ref_count = 1`.
    pub fn alloc_block(&mut self) -> Result<PhysicalBlockId> {
        let id = self.free_list.pop().ok_or_else(|| {
            RadianError::InvalidShape(format!(
                "KV block pool exhausted ({} blocks allocated)",
                self.blocks.len()
            ))
        })?;
        let blk = &mut self.blocks[id.0];
        blk.ref_count = 1;
        blk.k.fill(0.0);
        blk.v.fill(0.0);
        Ok(id)
    }

    /// Increment reference count for every block in `table` (used for forks & checkpoints).
    pub fn retain_table(&mut self, table: &KvBlockTable) -> KvBlockTable {
        for &id in &table.blocks {
            if let Some(blk) = self.blocks.get_mut(id.0) {
                blk.ref_count += 1;
            }
        }
        table.clone()
    }

    /// Decrement reference count for every block in `table`, returning zero-ref blocks to pool.
    pub fn release_table(&mut self, table: &mut KvBlockTable) {
        for id in table.blocks.drain(..) {
            self.release_block(id);
        }
    }

    fn release_block(&mut self, id: PhysicalBlockId) {
        if let Some(blk) = self.blocks.get_mut(id.0) {
            if blk.ref_count > 0 {
                blk.ref_count -= 1;
                if blk.ref_count == 0 {
                    self.free_list.push(id);
                }
            }
        }
    }

    /// Ensure logical block `logical_idx` exists and is exclusively owned (`ref_count == 1`).
    /// If the block is shared (`ref_count > 1`), performs Copy-on-Write into a fresh block.
    fn ensure_writable(
        &mut self,
        table: &mut KvBlockTable,
        logical_idx: usize,
    ) -> Result<PhysicalBlockId> {
        while table.blocks.len() <= logical_idx {
            let new_id = self.alloc_block()?;
            table.blocks.push(new_id);
        }

        let current_id = table.blocks[logical_idx];
        if self.blocks[current_id.0].ref_count > 1 {
            let new_id = self.alloc_block()?;
            let k_copy = self.blocks[current_id.0].k.clone();
            let v_copy = self.blocks[current_id.0].v.clone();
            self.blocks[new_id.0].k = k_copy;
            self.blocks[new_id.0].v = v_copy;
            self.release_block(current_id);
            table.blocks[logical_idx] = new_id;
            Ok(new_id)
        } else {
            Ok(current_id)
        }
    }

    /// Write `(k, v)` for sequence token position `pos` into `table`, performing CoW if shared.
    pub fn write_kv(
        &mut self,
        table: &mut KvBlockTable,
        pos: usize,
        k: &[f32],
        v: &[f32],
    ) -> Result<()> {
        if k.len() != self.kv_dim || v.len() != self.kv_dim {
            return Err(RadianError::InvalidShape(format!(
                "KV write width mismatch: k={}, v={}, expected kv_dim={}",
                k.len(),
                v.len(),
                self.kv_dim
            )));
        }
        let logical_idx = pos / self.block_size;
        let slot = pos % self.block_size;
        let phys_id = self.ensure_writable(table, logical_idx)?;
        let off = slot * self.kv_dim;
        let blk = &mut self.blocks[phys_id.0];
        blk.k[off..off + self.kv_dim].copy_from_slice(k);
        blk.v[off..off + self.kv_dim].copy_from_slice(v);
        Ok(())
    }

    /// Read the cached key slice for token position `pos`.
    pub fn read_k(&self, table: &KvBlockTable, pos: usize) -> Result<&[f32]> {
        let logical_idx = pos / self.block_size;
        let slot = pos % self.block_size;
        let phys_id = table.blocks.get(logical_idx).copied().ok_or_else(|| {
            RadianError::InvalidShape(format!(
                "KV read_k pos {pos} out of bounds (allocated {} blocks)",
                table.blocks.len()
            ))
        })?;
        let off = slot * self.kv_dim;
        Ok(&self.blocks[phys_id.0].k[off..off + self.kv_dim])
    }

    /// Read the cached value slice for token position `pos`.
    pub fn read_v(&self, table: &KvBlockTable, pos: usize) -> Result<&[f32]> {
        let logical_idx = pos / self.block_size;
        let slot = pos % self.block_size;
        let phys_id = table.blocks.get(logical_idx).copied().ok_or_else(|| {
            RadianError::InvalidShape(format!(
                "KV read_v pos {pos} out of bounds (allocated {} blocks)",
                table.blocks.len()
            ))
        })?;
        let off = slot * self.kv_dim;
        Ok(&self.blocks[phys_id.0].v[off..off + self.kv_dim])
    }

    /// Release trailing blocks beyond `new_seq_len`.
    pub fn truncate_table(&mut self, table: &mut KvBlockTable, new_seq_len: usize) {
        let needed_blocks = new_seq_len.div_ceil(self.block_size);
        while table.blocks.len() > needed_blocks {
            if let Some(id) = table.blocks.pop() {
                self.release_block(id);
            }
        }
    }

    /// Materialize contiguous `[seq_len, kv_dim]` K and V slices into caller-provided buffers.
    pub fn gather_contiguous(
        &self,
        table: &KvBlockTable,
        seq_len: usize,
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) -> Result<()> {
        let needed = seq_len * self.kv_dim;
        if k_out.len() < needed || v_out.len() < needed {
            return Err(RadianError::InvalidShape(format!(
                "gather_contiguous buffer too small: need {needed}, got k={}, v={}",
                k_out.len(),
                v_out.len()
            )));
        }
        let mut pos = 0;
        for &phys_id in &table.blocks {
            if pos >= seq_len {
                break;
            }
            let take = (seq_len - pos).min(self.block_size);
            let elems = take * self.kv_dim;
            let dst_off = pos * self.kv_dim;
            let blk = &self.blocks[phys_id.0];
            k_out[dst_off..dst_off + elems].copy_from_slice(&blk.k[..elems]);
            v_out[dst_off..dst_off + elems].copy_from_slice(&blk.v[..elems]);
            pos += take;
        }
        if pos < seq_len {
            return Err(RadianError::InvalidShape(format!(
                "KV table holds only {pos} tokens, requested {seq_len}"
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paged_kv_pool_supports_cow_fork_and_refcount_reclaim() {
        let mut pool = KvBlockPool::new(8, 4, 2).unwrap();
        let mut t1 = KvBlockTable::default();

        // Write 5 tokens (fills block 0 completely and slot 0 of block 1).
        for pos in 0..5 {
            let p = pos as f32;
            pool.write_kv(&mut t1, pos, &[p, p + 10.0], &[p * 2.0, p * 3.0])
                .unwrap();
        }
        assert_eq!(t1.num_blocks(), 2);
        assert_eq!(pool.allocated_blocks(), 2);

        // Retain into a forked/checkpointed table.
        let mut t2 = pool.retain_table(&t1);
        assert_eq!(pool.ref_count(t1.blocks()[0]), 2);
        assert_eq!(pool.ref_count(t1.blocks()[1]), 2);

        // Mutating slot 1 of block 1 in t1 triggers CoW on block 1 only.
        pool.write_kv(&mut t1, 5, &[99.0, 100.0], &[77.0, 88.0])
            .unwrap();
        assert_eq!(t1.blocks()[0], t2.blocks()[0]); // Full prefix block stays shared!
        assert_ne!(t1.blocks()[1], t2.blocks()[1]); // Partial tail block was CoW-cloned!
        assert_eq!(pool.allocated_blocks(), 3);

        // Original t2 retains untouched slot 0 of block 1, and t1 has both slot 0 and 1.
        assert_eq!(pool.read_k(&t2, 4).unwrap(), &[4.0, 14.0]);
        assert_eq!(pool.read_k(&t1, 4).unwrap(), &[4.0, 14.0]);
        assert_eq!(pool.read_k(&t1, 5).unwrap(), &[99.0, 100.0]);

        // Releasing both tables returns all blocks cleanly.
        pool.release_table(&mut t1);
        assert_eq!(pool.allocated_blocks(), 2);
        pool.release_table(&mut t2);
        assert_eq!(pool.allocated_blocks(), 0);
        assert_eq!(pool.free_blocks(), 8);
    }
}
