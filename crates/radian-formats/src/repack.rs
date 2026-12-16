use radian_core::{DType, RadianError, Result};

/// Number of lanes per RDNA Wave32 wavefront.
pub const WAVE32_LANES: usize = 32;

/// RDNA Wave32 Structure-of-Arrays (SoA) repacked buffer for quantized weights.
///
/// Separating FP16 block scales into a contiguous header lets AMD Wave32 kernels
/// load scales once via scalar `s_load` (SGPRs) while lanes issue coalesced 128-bit
/// (`dwordx4`) vector loads across interleaved payload bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Wave32RepackedWeights {
    pub dtype: DType,
    pub num_blocks: usize,
    /// Contiguous FP16 scale table (2 bytes per quantization block), padded to 64B alignment.
    pub scales_f16: Vec<u16>,
    /// Interleaved quantized weight payloads grouped in `WAVE32_LANES`-block tiles.
    pub payloads: Vec<u8>,
}

/// Repack standard GGUF `Q4_0` blocks (18 bytes each: 2B f16 scale + 16B nibbles)
/// into RDNA Wave32 SoA micro-tiles.
pub fn repack_q4_0_wave32(raw_q4_0: &[u8]) -> Result<Wave32RepackedWeights> {
    const BLOCK_BYTES: usize = 18;
    const PAYLOAD_BYTES: usize = 16;

    if raw_q4_0.len() % BLOCK_BYTES != 0 {
        return Err(RadianError::InvalidShape(format!(
            "Q4_0 byte length {} is not divisible by {BLOCK_BYTES}",
            raw_q4_0.len()
        )));
    }

    let num_blocks = raw_q4_0.len() / BLOCK_BYTES;
    let padded_blocks = num_blocks.div_ceil(WAVE32_LANES) * WAVE32_LANES;
    let mut scales_f16 = vec![0_u16; padded_blocks];
    let mut payloads = vec![0_u8; padded_blocks * PAYLOAD_BYTES];

    for blk in 0..num_blocks {
        let src = &raw_q4_0[blk * BLOCK_BYTES..(blk + 1) * BLOCK_BYTES];
        scales_f16[blk] = u16::from_le_bytes([src[0], src[1]]);

        let tile = blk / WAVE32_LANES;
        let lane = blk % WAVE32_LANES;
        let tile_base = tile * WAVE32_LANES * PAYLOAD_BYTES;
        // Group 4-byte dwords across 32 lanes so each lane reads coalesced dwordx4 chunks.
        for word in 0..4 {
            let dst_offset = tile_base + (word * WAVE32_LANES + lane) * 4;
            let src_offset = 2 + word * 4;
            payloads[dst_offset..dst_offset + 4].copy_from_slice(&src[src_offset..src_offset + 4]);
        }
    }

    Ok(Wave32RepackedWeights {
        dtype: DType::Q4_0,
        num_blocks,
        scales_f16,
        payloads,
    })
}

/// Inverse of `repack_q4_0_wave32` for bit-exact verification and CPU fallback tests.
pub fn unpack_q4_0_wave32(repacked: &Wave32RepackedWeights) -> Result<Vec<u8>> {
    const BLOCK_BYTES: usize = 18;
    const PAYLOAD_BYTES: usize = 16;

    if repacked.dtype != DType::Q4_0 {
        return Err(RadianError::InvalidShape(format!(
            "expected Q4_0 repacked weights, got {}",
            repacked.dtype
        )));
    }

    let mut out = vec![0_u8; repacked.num_blocks * BLOCK_BYTES];
    for blk in 0..repacked.num_blocks {
        let dst = &mut out[blk * BLOCK_BYTES..(blk + 1) * BLOCK_BYTES];
        dst[0..2].copy_from_slice(&repacked.scales_f16[blk].to_le_bytes());

        let tile = blk / WAVE32_LANES;
        let lane = blk % WAVE32_LANES;
        let tile_base = tile * WAVE32_LANES * PAYLOAD_BYTES;
        for word in 0..4 {
            let src_offset = tile_base + (word * WAVE32_LANES + lane) * 4;
            let dst_offset = 2 + word * 4;
            dst[dst_offset..dst_offset + 4]
                .copy_from_slice(&repacked.payloads[src_offset..src_offset + 4]);
        }
    }
    Ok(out)
}

/// Repack standard GGUF `Q8_0` blocks (34 bytes each: 2B f16 scale + 32B int8 weights)
/// into RDNA Wave32 SoA micro-tiles.
pub fn repack_q8_0_wave32(raw_q8_0: &[u8]) -> Result<Wave32RepackedWeights> {
    const BLOCK_BYTES: usize = 34;
    const PAYLOAD_BYTES: usize = 32;

    if raw_q8_0.len() % BLOCK_BYTES != 0 {
        return Err(RadianError::InvalidShape(format!(
            "Q8_0 byte length {} is not divisible by {BLOCK_BYTES}",
            raw_q8_0.len()
        )));
    }

    let num_blocks = raw_q8_0.len() / BLOCK_BYTES;
    let padded_blocks = num_blocks.div_ceil(WAVE32_LANES) * WAVE32_LANES;
    let mut scales_f16 = vec![0_u16; padded_blocks];
    let mut payloads = vec![0_u8; padded_blocks * PAYLOAD_BYTES];

    for blk in 0..num_blocks {
        let src = &raw_q8_0[blk * BLOCK_BYTES..(blk + 1) * BLOCK_BYTES];
        scales_f16[blk] = u16::from_le_bytes([src[0], src[1]]);

        let tile = blk / WAVE32_LANES;
        let lane = blk % WAVE32_LANES;
        let tile_base = tile * WAVE32_LANES * PAYLOAD_BYTES;
        for word in 0..8 {
            let dst_offset = tile_base + (word * WAVE32_LANES + lane) * 4;
            let src_offset = 2 + word * 4;
            payloads[dst_offset..dst_offset + 4].copy_from_slice(&src[src_offset..src_offset + 4]);
        }
    }

    Ok(Wave32RepackedWeights {
        dtype: DType::Q8_0,
        num_blocks,
        scales_f16,
        payloads,
    })
}

/// Inverse of `repack_q8_0_wave32` for bit-exact verification.
pub fn unpack_q8_0_wave32(repacked: &Wave32RepackedWeights) -> Result<Vec<u8>> {
    const BLOCK_BYTES: usize = 34;
    const PAYLOAD_BYTES: usize = 32;

    if repacked.dtype != DType::Q8_0 {
        return Err(RadianError::InvalidShape(format!(
            "expected Q8_0 repacked weights, got {}",
            repacked.dtype
        )));
    }

    let mut out = vec![0_u8; repacked.num_blocks * BLOCK_BYTES];
    for blk in 0..repacked.num_blocks {
        let dst = &mut out[blk * BLOCK_BYTES..(blk + 1) * BLOCK_BYTES];
        dst[0..2].copy_from_slice(&repacked.scales_f16[blk].to_le_bytes());

        let tile = blk / WAVE32_LANES;
        let lane = blk % WAVE32_LANES;
        let tile_base = tile * WAVE32_LANES * PAYLOAD_BYTES;
        for word in 0..8 {
            let src_offset = tile_base + (word * WAVE32_LANES + lane) * 4;
            let dst_offset = 2 + word * 4;
            dst[dst_offset..dst_offset + 4]
                .copy_from_slice(&repacked.payloads[src_offset..src_offset + 4]);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_0_wave32_repack_is_bit_exact() {
        // Test non-multiple-of-32 block count (37 blocks) to verify tail tile padding.
        let raw: Vec<u8> = (0..(37 * 18))
            .map(|i| ((i * 73 + 11) % 251) as u8)
            .collect();
        let repacked = repack_q4_0_wave32(&raw).unwrap();
        assert_eq!(repacked.num_blocks, 37);
        assert_eq!(repacked.scales_f16.len(), 64);
        assert_eq!(repacked.payloads.len(), 64 * 16);

        let restored = unpack_q4_0_wave32(&repacked).unwrap();
        assert_eq!(restored, raw);
    }

    #[test]
    fn q8_0_wave32_repack_is_bit_exact() {
        let raw: Vec<u8> = (0..(35 * 34)).map(|i| ((i * 41 + 3) % 256) as u8).collect();
        let repacked = repack_q8_0_wave32(&raw).unwrap();
        assert_eq!(repacked.num_blocks, 35);
        assert_eq!(repacked.scales_f16.len(), 64);
        assert_eq!(repacked.payloads.len(), 64 * 32);

        let restored = unpack_q8_0_wave32(&repacked).unwrap();
        assert_eq!(restored, raw);
    }
}
