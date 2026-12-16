use std::fmt;

use crate::error::{RadianError, Result};

/// Supported tensor element and block-quantized formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    F16,
    BF16,
    Fp8E4M3,
    Fp8E5M2,
    Q8_0,
    Q4_0,
    Q4K,
    Q6K,
    MxFp4,
}

impl DType {
    /// Number of scalar elements per quantization block (1 for unquantized types).
    pub const fn block_elements(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 | Self::Fp8E4M3 | Self::Fp8E5M2 => 1,
            Self::Q8_0 | Self::Q4_0 | Self::MxFp4 => 32,
            Self::Q4K | Self::Q6K => 256,
        }
    }

    /// Size of one block in bytes in standard GGUF/native packed layout.
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Fp8E4M3 | Self::Fp8E5M2 => 1,
            // 2-byte f16 scale + 32 int8 weights
            Self::Q8_0 => 34,
            // 2-byte f16 scale + 16 packed 4-bit bytes
            Self::Q4_0 => 18,
            // 1-byte E8M0 shared exponent + 16 packed FP4 bytes
            Self::MxFp4 => 17,
            // Q4_K super-block: 2+2 scales/mins + 12 packed scales + 128 qs
            Self::Q4K => 144,
            // Q6_K super-block: 128 ql + 64 qh + 16 scales + 2 d
            Self::Q6K => 210,
        }
    }

    /// Compute total byte footprint for `num_elements`, validating block alignment.
    pub fn storage_bytes(self, num_elements: usize) -> Result<usize> {
        let block = self.block_elements();
        if num_elements % block != 0 {
            return Err(RadianError::InvalidShape(format!(
                "element count {num_elements} is not divisible by {self} block size {block}"
            )));
        }
        let blocks = num_elements / block;
        blocks.checked_mul(self.block_bytes()).ok_or_else(|| {
            RadianError::InvalidShape(format!("byte size overflow for {num_elements} x {self}"))
        })
    }

    /// True if this format uses block quantization.
    pub const fn is_quantized(self) -> bool {
        self.block_elements() > 1
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::BF16 => "bf16",
            Self::Fp8E4M3 => "fp8_e4m3",
            Self::Fp8E5M2 => "fp8_e5m2",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
            Self::Q4K => "q4_k",
            Self::Q6K => "q6_k",
            Self::MxFp4 => "mxfp4",
        };
        f.write_str(label)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_quantized_storage_bytes() {
        assert_eq!(DType::F16.storage_bytes(1024).unwrap(), 2048);
        assert_eq!(DType::Q4_0.storage_bytes(64).unwrap(), 36);
        assert_eq!(DType::Q4K.storage_bytes(512).unwrap(), 288);
        assert_eq!(DType::Q6K.storage_bytes(256).unwrap(), 210);
        assert_eq!(DType::MxFp4.storage_bytes(32).unwrap(), 17);
    }

    #[test]
    fn rejects_unaligned_element_count() {
        assert!(DType::Q4K.storage_bytes(128).is_err());
        assert!(DType::Q4_0.storage_bytes(15).is_err());
    }
}
