use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use radian_core::{DType, LayerKind, ModelConfig, ModelFamily, RadianError, Result};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const MAX_STRING_LEN: usize = 64 * 1024 * 1024;
const MAX_ARRAY_LEN: usize = 16 * 1024 * 1024;
const MAX_DIMS: usize = 8;

/// GGML tensor storage type IDs stored in GGUF tensor info headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    Iq2Xxs,
    Iq2Xs,
    Iq3Xxs,
    Iq1S,
    Iq4Nl,
    Iq3S,
    Iq2S,
    Iq4Xs,
    I8,
    I16,
    I32,
    I64,
    F64,
    Iq1M,
    BF16,
    Tq1_0,
    Tq2_0,
    MxFp4,
    Unknown(u32),
}

impl GgmlType {
    pub const fn from_u32(raw: u32) -> Self {
        match raw {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            16 => Self::Iq2Xxs,
            17 => Self::Iq2Xs,
            18 => Self::Iq3Xxs,
            19 => Self::Iq1S,
            20 => Self::Iq4Nl,
            21 => Self::Iq3S,
            22 => Self::Iq2S,
            23 => Self::Iq4Xs,
            24 => Self::I8,
            25 => Self::I16,
            26 => Self::I32,
            27 => Self::I64,
            28 => Self::F64,
            29 => Self::Iq1M,
            30 => Self::BF16,
            34 => Self::Tq1_0,
            35 => Self::Tq2_0,
            39 => Self::MxFp4,
            other => Self::Unknown(other),
        }
    }

    pub const fn to_radian_dtype(self) -> Option<DType> {
        match self {
            Self::F32 => Some(DType::F32),
            Self::F16 => Some(DType::F16),
            Self::BF16 => Some(DType::BF16),
            Self::Q8_0 => Some(DType::Q8_0),
            Self::Q4_0 => Some(DType::Q4_0),
            Self::Q4K => Some(DType::Q4K),
            Self::Q6K => Some(DType::Q6K),
            Self::MxFp4 => Some(DType::MxFp4),
            _ => None,
        }
    }

    pub const fn block_elements(self) -> Option<u64> {
        match self {
            Self::F32
            | Self::F16
            | Self::BF16
            | Self::I8
            | Self::I16
            | Self::I32
            | Self::I64
            | Self::F64 => Some(1),
            Self::Q4_0
            | Self::Q4_1
            | Self::Q5_0
            | Self::Q5_1
            | Self::Q8_0
            | Self::Q8_1
            | Self::Iq4Nl
            | Self::MxFp4 => Some(32),
            Self::Q2K
            | Self::Q3K
            | Self::Q4K
            | Self::Q5K
            | Self::Q6K
            | Self::Q8K
            | Self::Iq2Xxs
            | Self::Iq2Xs
            | Self::Iq3Xxs
            | Self::Iq1S
            | Self::Iq3S
            | Self::Iq2S
            | Self::Iq4Xs
            | Self::Iq1M
            | Self::Tq1_0
            | Self::Tq2_0 => Some(256),
            Self::Unknown(_) => None,
        }
    }

    pub const fn block_bytes(self) -> Option<u64> {
        match self {
            Self::F32 | Self::I32 => Some(4),
            Self::F16 | Self::BF16 | Self::I16 => Some(2),
            Self::I8 => Some(1),
            Self::I64 | Self::F64 => Some(8),
            Self::Q4_0 | Self::Iq4Nl => Some(18),
            Self::Q4_1 => Some(20),
            Self::Q5_0 => Some(22),
            Self::Q5_1 => Some(24),
            Self::Q8_0 => Some(34),
            Self::Q8_1 => Some(36),
            Self::MxFp4 => Some(17),
            Self::Q2K => Some(84),
            Self::Q3K => Some(110),
            Self::Q4K => Some(144),
            Self::Q5K => Some(176),
            Self::Q6K => Some(210),
            Self::Q8K => Some(292),
            Self::Iq2Xxs => Some(66),
            Self::Iq2Xs => Some(74),
            Self::Iq3Xxs => Some(98),
            Self::Iq1S => Some(50),
            Self::Iq3S => Some(110),
            Self::Iq2S => Some(82),
            Self::Iq4Xs => Some(136),
            Self::Iq1M => Some(56),
            Self::Tq1_0 => Some(54),
            Self::Tq2_0 => Some(66),
            Self::Unknown(_) => None,
        }
    }

    pub fn storage_bytes(self, num_elements: u64) -> Option<u64> {
        let block = self.block_elements()?;
        let bytes = self.block_bytes()?;
        if num_elements % block != 0 {
            return None;
        }
        (num_elements / block).checked_mul(bytes)
    }
}

impl fmt::Display for GgmlType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::F32 => f.write_str("F32"),
            Self::F16 => f.write_str("F16"),
            Self::Q4_0 => f.write_str("Q4_0"),
            Self::Q4_1 => f.write_str("Q4_1"),
            Self::Q5_0 => f.write_str("Q5_0"),
            Self::Q5_1 => f.write_str("Q5_1"),
            Self::Q8_0 => f.write_str("Q8_0"),
            Self::Q8_1 => f.write_str("Q8_1"),
            Self::Q2K => f.write_str("Q2_K"),
            Self::Q3K => f.write_str("Q3_K"),
            Self::Q4K => f.write_str("Q4_K"),
            Self::Q5K => f.write_str("Q5_K"),
            Self::Q6K => f.write_str("Q6_K"),
            Self::Q8K => f.write_str("Q8_K"),
            Self::Iq2Xxs => f.write_str("IQ2_XXS"),
            Self::Iq2Xs => f.write_str("IQ2_XS"),
            Self::Iq3Xxs => f.write_str("IQ3_XXS"),
            Self::Iq1S => f.write_str("IQ1_S"),
            Self::Iq4Nl => f.write_str("IQ4_NL"),
            Self::Iq3S => f.write_str("IQ3_S"),
            Self::Iq2S => f.write_str("IQ2_S"),
            Self::Iq4Xs => f.write_str("IQ4_XS"),
            Self::I8 => f.write_str("I8"),
            Self::I16 => f.write_str("I16"),
            Self::I32 => f.write_str("I32"),
            Self::I64 => f.write_str("I64"),
            Self::F64 => f.write_str("F64"),
            Self::Iq1M => f.write_str("IQ1_M"),
            Self::BF16 => f.write_str("BF16"),
            Self::Tq1_0 => f.write_str("TQ1_0"),
            Self::Tq2_0 => f.write_str("TQ2_0"),
            Self::MxFp4 => f.write_str("MXFP4"),
            Self::Unknown(id) => write!(f, "UNKNOWN({id})"),
        }
    }
}

/// Typed metadata value stored in a GGUF header.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U8(v) => Some(u64::from(*v)),
            Self::U16(v) => Some(u64::from(*v)),
            Self::U32(v) => Some(u64::from(*v)),
            Self::U64(v) => Some(*v),
            Self::I32(v) if *v >= 0 => Some(*v as u64),
            Self::I64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().and_then(|v| usize::try_from(v).ok())
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::F32(v) => Some(*v),
            Self::F64(v) => Some(*v as f32),
            Self::U32(v) => Some(*v as f32),
            Self::I32(v) => Some(*v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[GgufValue]> {
        match self {
            Self::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }
}

/// Descriptor for a single tensor in a GGUF file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    /// Byte offset relative to `GgufFile::data_offset`.
    pub offset: u64,
}

impl TensorInfo {
    pub fn num_elements(&self) -> u64 {
        self.dims
            .iter()
            .copied()
            .fold(1_u64, |acc, d| acc.saturating_mul(d))
    }

    pub fn byte_size(&self) -> Option<u64> {
        self.ggml_type.storage_bytes(self.num_elements())
    }

    /// True if this tensor stores routed MoE expert weights (not shared experts or router gates).
    pub fn is_routed_expert(&self) -> bool {
        let name = self.name.as_str();
        if name.contains("_shexp") || name.contains("shared_exp") || name.contains("gate_inp") {
            return false;
        }
        if name.contains("_exps.") || name.contains("_exps_") {
            return true;
        }
        // Unpacked per-expert naming convention: blk.<L>.ffn_(gate|up|down).<E>.weight
        let parts: Vec<&str> = name.split('.').collect();
        if parts.len() >= 5 && parts[0] == "blk" && parts[2].starts_with("ffn_") {
            return parts[3].bytes().all(|b| b.is_ascii_digit());
        }
        false
    }
}

/// Memory breakdown separating the VRAM-pinned Resident Spine from tiered Routed Experts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightFootprint {
    pub total_bytes: u64,
    pub resident_spine_bytes: u64,
    pub routed_experts_bytes: u64,
    pub num_tensors: usize,
    pub routed_expert_tensors: usize,
    pub single_expert_bytes: Option<u64>,
    pub quant_histogram: BTreeMap<String, usize>,
}

/// Parsed GGUF v2/v3 header, metadata table, and tensor index (weights remain lazily on disk).
#[derive(Debug, Clone)]
pub struct GgufFile {
    pub version: u32,
    pub alignment: u64,
    pub data_offset: u64,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: Vec<TensorInfo>,
}

impl GgufFile {
    /// Parse a GGUF file's header, metadata, and tensor index without loading tensor weights.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let file = File::open(path)?;
        let mut reader = BufReader::new(file);
        Self::from_reader(&mut reader)
    }

    /// Parse a GGUF header from any seekable byte stream.
    pub fn from_reader<R: Read + Seek>(reader: &mut R) -> Result<Self> {
        let mut magic = [0_u8; 4];
        reader.read_exact(&mut magic)?;
        if &magic != GGUF_MAGIC {
            return Err(RadianError::InvalidConfig(format!(
                "invalid GGUF magic: expected 'GGUF', got {magic:?}"
            )));
        }

        let version = read_u32(reader)?;
        if version != 2 && version != 3 {
            return Err(RadianError::InvalidConfig(format!(
                "unsupported GGUF version {version} (expected 2 or 3)"
            )));
        }

        let tensor_count = read_u64(reader)?;
        let kv_count = read_u64(reader)?;

        let mut metadata = HashMap::with_capacity(usize::try_from(kv_count).unwrap_or(0).min(4096));
        for _ in 0..kv_count {
            let key = read_gguf_string(reader)?;
            let val_type = read_u32(reader)?;
            let val = read_gguf_value(reader, val_type)?;
            metadata.insert(key, val);
        }

        let mut tensors =
            Vec::with_capacity(usize::try_from(tensor_count).unwrap_or(0).min(16_384));
        for _ in 0..tensor_count {
            let name = read_gguf_string(reader)?;
            let n_dims = read_u32(reader)? as usize;
            if n_dims == 0 || n_dims > MAX_DIMS {
                return Err(RadianError::InvalidShape(format!(
                    "tensor '{name}' has invalid rank {n_dims}"
                )));
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(read_u64(reader)?);
            }
            let ggml_type = GgmlType::from_u32(read_u32(reader)?);
            let offset = read_u64(reader)?;
            tensors.push(TensorInfo {
                name,
                dims,
                ggml_type,
                offset,
            });
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(GgufValue::as_u64)
            .filter(|&a| a > 0 && a.is_power_of_two())
            .unwrap_or(32);

        let pos = reader.stream_position()?;
        let data_offset = align_up(pos, alignment);

        Ok(Self {
            version,
            alignment,
            data_offset,
            metadata,
            tensors,
        })
    }

    /// Read the raw bytes of a single tensor directly from disk by seeking to its aligned offset.
    pub fn read_tensor_bytes<P: AsRef<Path>>(
        &self,
        path: P,
        tensor: &TensorInfo,
    ) -> Result<Vec<u8>> {
        let size = tensor.byte_size().ok_or_else(|| {
            RadianError::InvalidShape(format!(
                "cannot compute byte size for tensor '{}' ({})",
                tensor.name, tensor.ggml_type
            ))
        })?;
        let size_usize = usize::try_from(size).map_err(|_| {
            RadianError::InvalidShape(format!(
                "tensor '{}' exceeds addressable memory",
                tensor.name
            ))
        })?;
        let mut file = File::open(path)?;
        let abs_offset = self
            .data_offset
            .checked_add(tensor.offset)
            .ok_or_else(|| RadianError::InvalidShape("tensor offset overflow".into()))?;
        file.seek(SeekFrom::Start(abs_offset))?;
        let mut buf = vec![0_u8; size_usize];
        file.read_exact(&mut buf)?;
        Ok(buf)
    }

    pub fn architecture(&self) -> Option<&str> {
        self.metadata
            .get("general.architecture")
            .and_then(GgufValue::as_str)
    }

    pub fn model_name(&self) -> Option<&str> {
        self.metadata
            .get("general.name")
            .and_then(GgufValue::as_str)
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// Extract Radian's `ModelConfig` from GGUF metadata and per-layer tensor structure.
    pub fn extract_model_config(&self) -> Result<ModelConfig> {
        let arch = self
            .architecture()
            .ok_or_else(|| RadianError::InvalidConfig("missing general.architecture".into()))?;

        let num_layers = self
            .arch_usize(arch, "block_count")
            .ok_or_else(|| RadianError::InvalidConfig(format!("missing {arch}.block_count")))?;

        let hidden_size = self.arch_usize(arch, "embedding_length").ok_or_else(|| {
            RadianError::InvalidConfig(format!("missing {arch}.embedding_length"))
        })?;

        let num_attention_heads = self.arch_usize(arch, "attention.head_count").unwrap_or(1);

        let num_kv_heads = self
            .arch_usize(arch, "attention.head_count_kv")
            .unwrap_or(num_attention_heads);

        let head_dim = self
            .arch_usize(arch, "attention.key_length")
            .unwrap_or_else(|| hidden_size / num_attention_heads.max(1));

        let intermediate_size = self
            .arch_usize(arch, "expert_feed_forward_length")
            .or_else(|| self.arch_usize(arch, "feed_forward_length"))
            .unwrap_or(hidden_size * 4);

        let max_context_len = self.arch_usize(arch, "context_length").unwrap_or(4096);

        let rms_norm_eps = self
            .arch_f32(arch, "attention.layer_norm_rms_epsilon")
            .unwrap_or(1e-5);

        let rope_theta = self.arch_f32(arch, "rope.freq_base").unwrap_or(10_000.0);

        let vocab_size = self
            .arch_usize(arch, "vocab_size")
            .or_else(|| {
                self.metadata
                    .get("tokenizer.ggml.tokens")
                    .and_then(GgufValue::as_array)
                    .map(<[GgufValue]>::len)
            })
            .or_else(|| {
                self.tensor("token_embd.weight")
                    .and_then(|t| t.dims.get(1).copied())
                    .and_then(|v| usize::try_from(v).ok())
            })
            .unwrap_or(0);

        let num_experts = self.arch_usize(arch, "expert_count").unwrap_or(0);
        let num_active_experts = self
            .arch_usize(arch, "expert_used_count")
            .unwrap_or(0)
            .min(num_experts);
        let num_shared_experts = self
            .arch_usize(arch, "expert_shared_count")
            .unwrap_or_else(|| usize::from(self.has_shared_expert_tensors()));
        let mtp_heads = self
            .arch_usize(arch, "nextn_predict_layers")
            .or_else(|| self.arch_usize(arch, "mtp.head_count"))
            .unwrap_or(0);

        let layer_schedule = self.infer_layer_schedule(arch, num_layers);
        let has_deltanet = layer_schedule.contains(&LayerKind::GatedDeltaNet);
        let has_mla = layer_schedule.contains(&LayerKind::MlaAttention);

        let deltanet_head_dim = if has_deltanet {
            self.arch_usize(arch, "ssm.state_size")
                .or_else(|| self.arch_usize(arch, "deltanet.head_dim"))
                .unwrap_or(head_dim.max(128))
        } else {
            0
        };

        let deltanet_conv_kernel = if has_deltanet {
            self.arch_usize(arch, "ssm.conv_kernel").unwrap_or(4)
        } else {
            0
        };

        let q_lora_rank = if has_mla {
            self.arch_usize(arch, "attention.q_lora_rank")
                .or_else(|| {
                    self.tensor("blk.0.attn_q_a.weight")
                        .and_then(|t| t.dims.get(1).copied())
                        .and_then(|v| usize::try_from(v).ok())
                })
                .unwrap_or(0)
        } else {
            0
        };

        let qk_rope_head_dim = if has_mla {
            self.arch_usize(arch, "rope.dimension_count").unwrap_or(0)
        } else {
            0
        };

        let kv_lora_rank = if has_mla {
            self.arch_usize(arch, "attention.kv_lora_rank")
                .or_else(|| {
                    self.tensor("blk.0.attn_kv_a_norm.weight")
                        .and_then(|t| t.dims.first().copied())
                        .and_then(|v| usize::try_from(v).ok())
                })
                .or_else(|| {
                    self.tensor("blk.0.attn_kv_a_mqa.weight")
                        .and_then(|t| t.dims.get(1).copied())
                        .and_then(|v| usize::try_from(v).ok())
                        .map(|rows| rows.saturating_sub(qk_rope_head_dim))
                })
                .unwrap_or(0)
        } else {
            0
        };

        let v_head_dim = self
            .arch_usize(arch, "attention.value_length")
            .unwrap_or(head_dim);

        let family = if has_deltanet {
            ModelFamily::HybridDeltaNetMoe
        } else if has_mla || arch.starts_with("deepseek") {
            ModelFamily::DeepSeekMla
        } else if num_experts > 0 {
            ModelFamily::Moe
        } else {
            ModelFamily::Dense
        };

        let cfg = ModelConfig {
            family,
            vocab_size,
            hidden_size,
            num_layers,
            num_attention_heads,
            num_kv_heads,
            head_dim,
            intermediate_size,
            max_context_len,
            rms_norm_eps,
            rope_theta,
            layer_schedule,
            num_experts,
            num_active_experts,
            num_shared_experts,
            mtp_heads,
            deltanet_head_dim,
            deltanet_conv_kernel,
            q_lora_rank,
            kv_lora_rank,
            qk_rope_head_dim,
            v_head_dim,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Analyze Resident Spine vs. Routed Expert memory footprint for Strata tier planning.
    pub fn memory_footprint(&self, num_experts: usize, num_layers: usize) -> WeightFootprint {
        let mut total_bytes = 0_u64;
        let mut resident_spine_bytes = 0_u64;
        let mut routed_experts_bytes = 0_u64;
        let mut routed_expert_tensors = 0_usize;
        let mut quant_histogram: BTreeMap<String, usize> = BTreeMap::new();

        for tensor in &self.tensors {
            *quant_histogram
                .entry(tensor.ggml_type.to_string())
                .or_insert(0) += 1;

            let bytes = tensor.byte_size().unwrap_or(0);
            total_bytes = total_bytes.saturating_add(bytes);
            if tensor.is_routed_expert() {
                routed_experts_bytes = routed_experts_bytes.saturating_add(bytes);
                routed_expert_tensors += 1;
            } else {
                resident_spine_bytes = resident_spine_bytes.saturating_add(bytes);
            }
        }

        let single_expert_bytes = if num_experts > 0 && num_layers > 0 && routed_experts_bytes > 0 {
            let total_expert_slots = (num_experts as u64).saturating_mul(num_layers as u64);
            routed_experts_bytes.checked_div(total_expert_slots)
        } else {
            None
        };

        WeightFootprint {
            total_bytes,
            resident_spine_bytes,
            routed_experts_bytes,
            num_tensors: self.tensors.len(),
            routed_expert_tensors,
            single_expert_bytes,
            quant_histogram,
        }
    }

    fn arch_usize(&self, arch: &str, suffix: &str) -> Option<usize> {
        let key = format!("{arch}.{suffix}");
        self.metadata.get(&key).and_then(GgufValue::as_usize)
    }

    fn arch_f32(&self, arch: &str, suffix: &str) -> Option<f32> {
        let key = format!("{arch}.{suffix}");
        self.metadata.get(&key).and_then(GgufValue::as_f32)
    }

    fn has_shared_expert_tensors(&self) -> bool {
        self.tensors
            .iter()
            .any(|t| t.name.contains("_shexp") || t.name.contains("shared_exp"))
    }

    fn infer_layer_schedule(&self, arch: &str, num_layers: usize) -> Vec<LayerKind> {
        let arch_lower = arch.to_ascii_lowercase();
        let is_hybrid_arch = arch_lower.contains("next")
            || arch_lower.contains("qwen35")
            || arch_lower.contains("qwen38")
            || arch_lower.contains("qwen4")
            || arch_lower.contains("inkling")
            || arch_lower.contains("deltanet");
        let is_mla_arch = arch_lower.starts_with("deepseek");

        let mut schedule = Vec::with_capacity(num_layers);
        for layer_idx in 0..num_layers {
            let prefix = format!("blk.{layer_idx}.");
            let mut has_ssm = false;
            let mut has_mla = false;
            let mut has_qsa = false;
            let mut has_attn = false;

            for tensor in &self.tensors {
                if !tensor.name.starts_with(&prefix) {
                    continue;
                }
                let rest = &tensor.name[prefix.len()..];
                if rest.starts_with("ssm_") || rest.contains("deltanet") {
                    has_ssm = true;
                }
                if rest.starts_with("attn_kv_a") || rest.starts_with("attn_q_a") {
                    has_mla = true;
                }
                if rest.contains("qsa") || rest.contains("sparse_attn") {
                    has_qsa = true;
                }
                if rest.starts_with("attn_q") || rest.starts_with("attn_k") {
                    has_attn = true;
                }
            }

            let kind = if has_ssm {
                LayerKind::GatedDeltaNet
            } else if has_mla {
                LayerKind::MlaAttention
            } else if has_qsa {
                LayerKind::SparseAttention
            } else if has_attn {
                LayerKind::FullAttention
            } else if is_hybrid_arch && (layer_idx + 1) % 4 != 0 {
                LayerKind::GatedDeltaNet
            } else if is_mla_arch {
                LayerKind::MlaAttention
            } else {
                LayerKind::FullAttention
            };
            schedule.push(kind);
        }
        schedule
    }
}

fn align_up(value: u64, alignment: u64) -> u64 {
    let rem = value % alignment;
    if rem == 0 {
        value
    } else {
        value + (alignment - rem)
    }
}

fn read_u8<R: Read>(reader: &mut R) -> Result<u8> {
    let mut b = [0_u8; 1];
    reader.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_i8<R: Read>(reader: &mut R) -> Result<i8> {
    Ok(read_u8(reader)? as i8)
}

fn read_u16<R: Read>(reader: &mut R) -> Result<u16> {
    let mut b = [0_u8; 2];
    reader.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_i16<R: Read>(reader: &mut R) -> Result<i16> {
    let mut b = [0_u8; 2];
    reader.read_exact(&mut b)?;
    Ok(i16::from_le_bytes(b))
}

fn read_u32<R: Read>(reader: &mut R) -> Result<u32> {
    let mut b = [0_u8; 4];
    reader.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_i32<R: Read>(reader: &mut R) -> Result<i32> {
    let mut b = [0_u8; 4];
    reader.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}

fn read_u64<R: Read>(reader: &mut R) -> Result<u64> {
    let mut b = [0_u8; 8];
    reader.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_i64<R: Read>(reader: &mut R) -> Result<i64> {
    let mut b = [0_u8; 8];
    reader.read_exact(&mut b)?;
    Ok(i64::from_le_bytes(b))
}

fn read_f32<R: Read>(reader: &mut R) -> Result<f32> {
    let mut b = [0_u8; 4];
    reader.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}

fn read_f64<R: Read>(reader: &mut R) -> Result<f64> {
    let mut b = [0_u8; 8];
    reader.read_exact(&mut b)?;
    Ok(f64::from_le_bytes(b))
}

fn read_gguf_string<R: Read>(reader: &mut R) -> Result<String> {
    let len = usize::try_from(read_u64(reader)?)
        .map_err(|_| RadianError::InvalidConfig("GGUF string length overflow".into()))?;
    if len > MAX_STRING_LEN {
        return Err(RadianError::InvalidConfig(format!(
            "GGUF string length {len} exceeds safety cap"
        )));
    }
    let mut bytes = vec![0_u8; len];
    reader.read_exact(&mut bytes)?;
    String::from_utf8(bytes)
        .map_err(|e| RadianError::InvalidConfig(format!("invalid UTF-8 in GGUF string: {e}")))
}

fn read_gguf_value<R: Read>(reader: &mut R, value_type: u32) -> Result<GgufValue> {
    match value_type {
        0 => Ok(GgufValue::U8(read_u8(reader)?)),
        1 => Ok(GgufValue::I8(read_i8(reader)?)),
        2 => Ok(GgufValue::U16(read_u16(reader)?)),
        3 => Ok(GgufValue::I16(read_i16(reader)?)),
        4 => Ok(GgufValue::U32(read_u32(reader)?)),
        5 => Ok(GgufValue::I32(read_i32(reader)?)),
        6 => Ok(GgufValue::F32(read_f32(reader)?)),
        7 => Ok(GgufValue::Bool(read_u8(reader)? != 0)),
        8 => Ok(GgufValue::String(read_gguf_string(reader)?)),
        9 => {
            let elem_type = read_u32(reader)?;
            let len = usize::try_from(read_u64(reader)?)
                .map_err(|_| RadianError::InvalidConfig("GGUF array length overflow".into()))?;
            if len > MAX_ARRAY_LEN {
                return Err(RadianError::InvalidConfig(format!(
                    "GGUF array length {len} exceeds safety cap"
                )));
            }
            let mut items = Vec::with_capacity(len.min(65_536));
            for _ in 0..len {
                items.push(read_gguf_value(reader, elem_type)?);
            }
            Ok(GgufValue::Array(items))
        }
        10 => Ok(GgufValue::U64(read_u64(reader)?)),
        11 => Ok(GgufValue::I64(read_i64(reader)?)),
        12 => Ok(GgufValue::F64(read_f64(reader)?)),
        other => Err(RadianError::InvalidConfig(format!(
            "unknown GGUF value type tag {other}"
        ))),
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;

    pub struct GgufBuilder {
        kvs: Vec<(String, GgufValue)>,
        tensors: Vec<(String, Vec<u64>, u32, u64)>,
    }

    impl GgufBuilder {
        pub fn new() -> Self {
            Self {
                kvs: Vec::new(),
                tensors: Vec::new(),
            }
        }

        pub fn kv(mut self, key: &str, val: GgufValue) -> Self {
            self.kvs.push((key.to_string(), val));
            self
        }

        pub fn tensor(mut self, name: &str, dims: Vec<u64>, ggml_type: u32, offset: u64) -> Self {
            self.tensors
                .push((name.to_string(), dims, ggml_type, offset));
            self
        }

        pub fn build(self) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(GGUF_MAGIC);
            out.extend_from_slice(&3_u32.to_le_bytes());
            out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
            out.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());

            for (key, val) in &self.kvs {
                write_str(&mut out, key);
                write_val(&mut out, val);
            }

            for (name, dims, ty, offset) in &self.tensors {
                write_str(&mut out, name);
                out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for d in dims {
                    out.extend_from_slice(&d.to_le_bytes());
                }
                out.extend_from_slice(&ty.to_le_bytes());
                out.extend_from_slice(&offset.to_le_bytes());
            }

            while out.len() % 32 != 0 {
                out.push(0);
            }
            out
        }
    }

    fn write_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn write_val(out: &mut Vec<u8>, val: &GgufValue) {
        match val {
            GgufValue::U32(v) => {
                out.extend_from_slice(&4_u32.to_le_bytes());
                out.extend_from_slice(&v.to_le_bytes());
            }
            GgufValue::F32(v) => {
                out.extend_from_slice(&6_u32.to_le_bytes());
                out.extend_from_slice(&v.to_le_bytes());
            }
            GgufValue::Bool(v) => {
                out.extend_from_slice(&7_u32.to_le_bytes());
                out.push(u8::from(*v));
            }
            GgufValue::String(s) => {
                out.extend_from_slice(&8_u32.to_le_bytes());
                write_str(out, s);
            }
            GgufValue::Array(items) => {
                out.extend_from_slice(&9_u32.to_le_bytes());
                let elem_tag = match items.first() {
                    Some(GgufValue::String(_)) | None => 8_u32,
                    Some(GgufValue::U32(_)) => 4_u32,
                    Some(GgufValue::I32(_)) => 5_u32,
                    Some(GgufValue::F32(_)) => 6_u32,
                    _ => 8_u32,
                };
                out.extend_from_slice(&elem_tag.to_le_bytes());
                out.extend_from_slice(&(items.len() as u64).to_le_bytes());
                for item in items {
                    match item {
                        GgufValue::String(s) => write_str(out, s),
                        GgufValue::U32(v) => out.extend_from_slice(&v.to_le_bytes()),
                        GgufValue::I32(v) => out.extend_from_slice(&v.to_le_bytes()),
                        GgufValue::F32(v) => out.extend_from_slice(&v.to_le_bytes()),
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::test_support::GgufBuilder;
    use super::*;

    #[test]
    fn parses_synthetic_hybrid_deltanet_moe_gguf() {
        let bytes = GgufBuilder::new()
            .kv(
                "general.architecture",
                GgufValue::String("qwen35moe".into()),
            )
            .kv("general.name", GgufValue::String("Qwen4-35B-A3B".into()))
            .kv("qwen35moe.block_count", GgufValue::U32(4))
            .kv("qwen35moe.embedding_length", GgufValue::U32(2048))
            .kv("qwen35moe.attention.head_count", GgufValue::U32(16))
            .kv("qwen35moe.attention.head_count_kv", GgufValue::U32(2))
            .kv("qwen35moe.expert_feed_forward_length", GgufValue::U32(512))
            .kv("qwen35moe.context_length", GgufValue::U32(262_144))
            .kv("qwen35moe.expert_count", GgufValue::U32(128))
            .kv("qwen35moe.expert_used_count", GgufValue::U32(8))
            .kv("qwen35moe.ssm.state_size", GgufValue::U32(128))
            .kv("qwen35moe.ssm.conv_kernel", GgufValue::U32(4))
            .kv("qwen35moe.nextn_predict_layers", GgufValue::U32(2))
            .tensor("token_embd.weight", vec![2048, 32_768], 12, 0) // Q4_K
            .tensor("blk.0.ssm_conv1d.weight", vec![4, 2048], 0, 1024)
            .tensor("blk.0.ffn_gate_shexp.weight", vec![2048, 512], 12, 2048)
            .tensor("blk.0.ffn_gate_exps.weight", vec![2048, 512, 128], 12, 4096)
            .tensor("blk.1.ssm_conv1d.weight", vec![4, 2048], 0, 8192)
            .tensor("blk.2.ssm_conv1d.weight", vec![4, 2048], 0, 12_288)
            .tensor("blk.3.attn_q.weight", vec![2048, 2048], 12, 16_384)
            .build();

        let gguf = GgufFile::from_reader(&mut Cursor::new(bytes)).unwrap();
        assert_eq!(gguf.version, 3);
        assert_eq!(gguf.alignment, 32);
        assert_eq!(gguf.data_offset % 32, 0);

        let cfg = gguf.extract_model_config().unwrap();
        assert_eq!(cfg.family, ModelFamily::HybridDeltaNetMoe);
        assert_eq!(cfg.num_deltanet_layers(), 3);
        assert_eq!(cfg.num_kv_attention_layers(), 1);
        assert_eq!(cfg.num_experts, 128);
        assert_eq!(cfg.num_active_experts, 8);
        assert_eq!(cfg.num_shared_experts, 1);
        assert_eq!(cfg.mtp_heads, 2);

        let footprint = gguf.memory_footprint(cfg.num_experts, cfg.num_layers);
        assert!(footprint.resident_spine_bytes > 0);
        assert!(footprint.routed_experts_bytes > 0);
        assert_eq!(footprint.routed_expert_tensors, 1);
        assert!(footprint.single_expert_bytes.is_some());
    }
}
