use std::fmt;

/// AMD GPU ISA target classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AmdArch {
    // Tier 1A: RDNA 4
    Gfx1201,
    Gfx1200,
    // Tier 1B: RDNA 3
    Gfx1100,
    Gfx1101,
    Gfx1102,
    Gfx1103,
    // Tier 1C: RDNA 2
    Gfx1030,
    Gfx1031,
    Gfx1032,
    Gfx1034,
    Gfx1035,
    // Tier 2A: RDNA 1
    Gfx1010,
    Gfx1012,
    // Tier 2B: Vega / GCN 5
    Gfx906,
    Gfx900,
    Gfx90c,
    // Tier 3: Polaris / GCN 4
    Gfx803,
    // Fallback for unrecognized or non-AMD targets
    Unknown,
}

/// Hardware support tier governing backend dispatch and kernel specialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HardwareTier {
    /// RDNA 4 (gfx1200/gfx1201): HIP fast path, FP8/BF16/FP16/INT8/INT4 WMMA.
    Tier1A,
    /// RDNA 3 (gfx110x): HIP fast path, FP16/BF16/INT8/INT4 WMMA.
    Tier1B,
    /// RDNA 2 (gfx103x): HIP fast path, dot4 + packed FP16x2 + Infinity Cache tiling.
    Tier1C,
    /// RDNA 1 (gfx101x): Vulkan RADV Wave32, dot4 + FP16.
    Tier2A,
    /// Vega / GCN 5 (gfx900/gfx906/gfx90c): Vulkan RADV Wave64, HBM2 + FP16 (+ dot4 on gfx906).
    Tier2B,
    /// Polaris / GCN 4 (gfx803): Vulkan RADV Wave64 strict FP32-accumulate fallback.
    Tier3,
    /// Host CPU SIMD fallback (no supported AMD GPU detected).
    CpuOnly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackendKind {
    Hip,
    Vulkan,
    Cpu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WavefrontSize {
    Wave32 = 32,
    Wave64 = 64,
}

/// Matrix and low-precision arithmetic capabilities available on a given AMD ISA.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatrixCaps {
    pub wmma_fp16_bf16: bool,
    pub wmma_fp8: bool,
    pub wmma_int8_int4: bool,
    pub int_dot4: bool,
    pub native_fp16: bool,
}

impl AmdArch {
    /// Parse a normalized gfx target string (e.g. "gfx1201", "gfx1100", "gfx906", "gfx803").
    pub fn from_gfx_name(name: &str) -> Self {
        let lower = name.trim().to_ascii_lowercase();
        let trimmed = lower.split(':').next().unwrap_or(&lower);
        match trimmed {
            "gfx1201" => Self::Gfx1201,
            "gfx1200" => Self::Gfx1200,
            "gfx1100" => Self::Gfx1100,
            "gfx1101" => Self::Gfx1101,
            "gfx1102" => Self::Gfx1102,
            "gfx1103" => Self::Gfx1103,
            "gfx1030" => Self::Gfx1030,
            "gfx1031" => Self::Gfx1031,
            "gfx1032" => Self::Gfx1032,
            "gfx1034" => Self::Gfx1034,
            "gfx1035" => Self::Gfx1035,
            "gfx1010" => Self::Gfx1010,
            "gfx1012" => Self::Gfx1012,
            "gfx906" => Self::Gfx906,
            "gfx900" => Self::Gfx900,
            "gfx90c" => Self::Gfx90c,
            "gfx803" => Self::Gfx803,
            _ => Self::Unknown,
        }
    }

    pub const fn gfx_name(self) -> &'static str {
        match self {
            Self::Gfx1201 => "gfx1201",
            Self::Gfx1200 => "gfx1200",
            Self::Gfx1100 => "gfx1100",
            Self::Gfx1101 => "gfx1101",
            Self::Gfx1102 => "gfx1102",
            Self::Gfx1103 => "gfx1103",
            Self::Gfx1030 => "gfx1030",
            Self::Gfx1031 => "gfx1031",
            Self::Gfx1032 => "gfx1032",
            Self::Gfx1034 => "gfx1034",
            Self::Gfx1035 => "gfx1035",
            Self::Gfx1010 => "gfx1010",
            Self::Gfx1012 => "gfx1012",
            Self::Gfx906 => "gfx906",
            Self::Gfx900 => "gfx900",
            Self::Gfx90c => "gfx90c",
            Self::Gfx803 => "gfx803",
            Self::Unknown => "unknown",
        }
    }

    pub const fn family_name(self) -> &'static str {
        match self {
            Self::Gfx1201 | Self::Gfx1200 => "RDNA 4",
            Self::Gfx1100 | Self::Gfx1101 | Self::Gfx1102 | Self::Gfx1103 => "RDNA 3",
            Self::Gfx1030 | Self::Gfx1031 | Self::Gfx1032 | Self::Gfx1034 | Self::Gfx1035 => {
                "RDNA 2"
            }
            Self::Gfx1010 | Self::Gfx1012 => "RDNA 1",
            Self::Gfx906 | Self::Gfx900 | Self::Gfx90c => "Vega (GCN 5)",
            Self::Gfx803 => "Polaris (GCN 4)",
            Self::Unknown => "Unknown",
        }
    }

    pub const fn tier(self) -> HardwareTier {
        match self {
            Self::Gfx1201 | Self::Gfx1200 => HardwareTier::Tier1A,
            Self::Gfx1100 | Self::Gfx1101 | Self::Gfx1102 | Self::Gfx1103 => HardwareTier::Tier1B,
            Self::Gfx1030 | Self::Gfx1031 | Self::Gfx1032 | Self::Gfx1034 | Self::Gfx1035 => {
                HardwareTier::Tier1C
            }
            Self::Gfx1010 | Self::Gfx1012 => HardwareTier::Tier2A,
            Self::Gfx906 | Self::Gfx900 | Self::Gfx90c => HardwareTier::Tier2B,
            Self::Gfx803 => HardwareTier::Tier3,
            Self::Unknown => HardwareTier::CpuOnly,
        }
    }

    pub const fn recommended_backend(self) -> BackendKind {
        match self.tier() {
            HardwareTier::Tier1A | HardwareTier::Tier1B | HardwareTier::Tier1C => BackendKind::Hip,
            HardwareTier::Tier2A | HardwareTier::Tier2B | HardwareTier::Tier3 => {
                BackendKind::Vulkan
            }
            HardwareTier::CpuOnly => BackendKind::Cpu,
        }
    }

    pub const fn wavefront_size(self) -> WavefrontSize {
        match self {
            Self::Gfx1201
            | Self::Gfx1200
            | Self::Gfx1100
            | Self::Gfx1101
            | Self::Gfx1102
            | Self::Gfx1103
            | Self::Gfx1030
            | Self::Gfx1031
            | Self::Gfx1032
            | Self::Gfx1034
            | Self::Gfx1035
            | Self::Gfx1010
            | Self::Gfx1012 => WavefrontSize::Wave32,
            Self::Gfx906 | Self::Gfx900 | Self::Gfx90c | Self::Gfx803 | Self::Unknown => {
                WavefrontSize::Wave64
            }
        }
    }

    pub const fn matrix_caps(self) -> MatrixCaps {
        match self {
            Self::Gfx1201 | Self::Gfx1200 => MatrixCaps {
                wmma_fp16_bf16: true,
                wmma_fp8: true,
                wmma_int8_int4: true,
                int_dot4: true,
                native_fp16: true,
            },
            Self::Gfx1100 | Self::Gfx1101 | Self::Gfx1102 | Self::Gfx1103 => MatrixCaps {
                wmma_fp16_bf16: true,
                wmma_fp8: false,
                wmma_int8_int4: true,
                int_dot4: true,
                native_fp16: true,
            },
            Self::Gfx1030
            | Self::Gfx1031
            | Self::Gfx1032
            | Self::Gfx1034
            | Self::Gfx1035
            | Self::Gfx1010
            | Self::Gfx1012 => MatrixCaps {
                wmma_fp16_bf16: false,
                wmma_fp8: false,
                wmma_int8_int4: false,
                int_dot4: true,
                native_fp16: true,
            },
            Self::Gfx906 => MatrixCaps {
                wmma_fp16_bf16: false,
                wmma_fp8: false,
                wmma_int8_int4: false,
                int_dot4: true,
                native_fp16: true,
            },
            Self::Gfx900 | Self::Gfx90c => MatrixCaps {
                wmma_fp16_bf16: false,
                wmma_fp8: false,
                wmma_int8_int4: false,
                int_dot4: false,
                native_fp16: true,
            },
            Self::Gfx803 | Self::Unknown => MatrixCaps {
                wmma_fp16_bf16: false,
                wmma_fp8: false,
                wmma_int8_int4: false,
                int_dot4: false,
                native_fp16: false,
            },
        }
    }
}

impl fmt::Display for AmdArch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({})", self.gfx_name(), self.family_name())
    }
}

impl fmt::Display for HardwareTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Tier1A => "Tier 1A (RDNA 4)",
            Self::Tier1B => "Tier 1B (RDNA 3)",
            Self::Tier1C => "Tier 1C (RDNA 2)",
            Self::Tier2A => "Tier 2A (RDNA 1)",
            Self::Tier2B => "Tier 2B (Vega / GCN 5)",
            Self::Tier3 => "Tier 3 (Polaris / GCN 4)",
            Self::CpuOnly => "CPU-Only Fallback",
        };
        f.write_str(label)
    }
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Hip => "HIP/ROCm",
            Self::Vulkan => "Vulkan Compute",
            Self::Cpu => "CPU SIMD",
        };
        f.write_str(label)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_rdna4_through_polaris() {
        let rdna4 = AmdArch::from_gfx_name("gfx1201:xnack-");
        assert_eq!(rdna4.tier(), HardwareTier::Tier1A);
        assert_eq!(rdna4.recommended_backend(), BackendKind::Hip);
        assert_eq!(rdna4.wavefront_size(), WavefrontSize::Wave32);
        assert!(rdna4.matrix_caps().wmma_fp8);

        let rdna2 = AmdArch::from_gfx_name("gfx1030");
        assert_eq!(rdna2.tier(), HardwareTier::Tier1C);
        assert!(!rdna2.matrix_caps().wmma_fp16_bf16);
        assert!(rdna2.matrix_caps().int_dot4);

        let vega = AmdArch::from_gfx_name("gfx906");
        assert_eq!(vega.tier(), HardwareTier::Tier2B);
        assert_eq!(vega.recommended_backend(), BackendKind::Vulkan);
        assert_eq!(vega.wavefront_size(), WavefrontSize::Wave64);
        assert!(vega.matrix_caps().int_dot4);

        let polaris = AmdArch::from_gfx_name("gfx803");
        assert_eq!(polaris.tier(), HardwareTier::Tier3);
        assert_eq!(polaris.recommended_backend(), BackendKind::Vulkan);
        assert!(!polaris.matrix_caps().native_fp16);
    }
}
