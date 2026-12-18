use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

use radian_core::{RadianError, Result};
use radian_hal::probe::find_hipcc;

/// Embedded HIP C++ kernel source compiled per exact GPU ISA (`gfx1030`, `gfx1031`, etc.).
pub const HIP_KERNEL_SOURCE: &str = include_str!("../../../kernels/hip/radian_kernels.hip");

/// Compile (or return cached) `.hsaco` device code object for the target AMD `gfx` ISA.
pub fn compile_or_load_hsaco(gfx_target: &str) -> Result<PathBuf> {
    let clean_gfx = gfx_target.trim().to_ascii_lowercase();
    if !clean_gfx.starts_with("gfx") || clean_gfx.len() < 6 {
        return Err(RadianError::UnsupportedArch(format!(
            "invalid AMD gfx target '{gfx_target}' for HIP compilation"
        )));
    }

    let cache_dir = resolve_cache_dir()?;
    fs::create_dir_all(&cache_dir)?;

    let hash = fnv1a_64(HIP_KERNEL_SOURCE.as_bytes(), clean_gfx.as_bytes());
    let hsaco_path = cache_dir.join(format!("radian-{clean_gfx}-{hash:016x}.hsaco"));
    if hsaco_path.is_file() {
        return Ok(hsaco_path);
    }

    let hipcc = find_hipcc().ok_or_else(|| {
        RadianError::BackendUnavailable(
            "hipcc not found (checked $ROCM_PATH/bin/hipcc, /opt/rocm/bin/hipcc, and $PATH)".into(),
        )
    })?;

    let pid = std::process::id();
    let src_path = cache_dir.join(format!("radian-{clean_gfx}-{hash:016x}-{pid}.hip"));
    let tmp_out = cache_dir.join(format!("radian-{clean_gfx}-{hash:016x}-{pid}.hsaco.tmp"));
    fs::write(&src_path, HIP_KERNEL_SOURCE)?;

    let output = Command::new(&hipcc)
        .arg("--genco")
        .arg(format!("--offload-arch={clean_gfx}"))
        .arg("-O3")
        .arg("-ffast-math")
        .arg(&src_path)
        .arg("-o")
        .arg(&tmp_out)
        .output();

    let _ = fs::remove_file(&src_path);

    let output = output.map_err(|err| {
        let _ = fs::remove_file(&tmp_out);
        RadianError::BackendUnavailable(format!("failed to invoke {}: {err}", hipcc.display()))
    })?;

    if !output.status.success() {
        let _ = fs::remove_file(&tmp_out);
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(RadianError::BackendUnavailable(format!(
            "hipcc failed for {clean_gfx}:\n{stderr}"
        )));
    }

    fs::rename(&tmp_out, &hsaco_path)?;
    Ok(hsaco_path)
}

fn resolve_cache_dir() -> Result<PathBuf> {
    if let Ok(xdg) = env::var("XDG_CACHE_HOME") {
        if !xdg.trim().is_empty() {
            return Ok(PathBuf::from(xdg).join("radian/hsaco"));
        }
    }
    if let Ok(home) = env::var("HOME") {
        if !home.trim().is_empty() {
            return Ok(PathBuf::from(home).join(".cache/radian/hsaco"));
        }
    }
    Ok(env::temp_dir().join("radian-hsaco"))
}

fn fnv1a_64(source: &[u8], arch: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for &b in source.iter().chain(b"::").chain(arch.iter()) {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_hip_source_contains_core_kernels() {
        assert!(HIP_KERNEL_SOURCE.contains("radian_rmsnorm_f32"));
        assert!(HIP_KERNEL_SOURCE.contains("radian_gemv_q4_k"));
        assert!(HIP_KERNEL_SOURCE.contains("radian_gemv_q6_k"));
        assert!(HIP_KERNEL_SOURCE.contains("radian_gqa_decode_f32"));
        assert!(HIP_KERNEL_SOURCE.contains("radian_deltanet_step_f32"));
        assert!(HIP_KERNEL_SOURCE.contains("radian_quantize_q8_1_f32"));
        assert!(HIP_KERNEL_SOURCE.contains("radian_gemv_q4_0_dot4"));
        assert!(HIP_KERNEL_SOURCE.contains("radian_gemv_q4_k_dot4"));
        assert!(HIP_KERNEL_SOURCE.contains("radian_causal_conv1d_step_f32"));
        assert!(HIP_KERNEL_SOURCE.contains("radian_deltanet_multihead_step_f32"));
        assert!(HIP_KERNEL_SOURCE.contains("radian_gated_rmsnorm_f32"));
        assert!(HIP_KERNEL_SOURCE.contains("radian_moe_topk_f32"));
        assert!(HIP_KERNEL_SOURCE.contains("radian_gqa_decode_dyn_f32"));
        assert!(HIP_KERNEL_SOURCE.contains("radian_deltanet_prep_gates_f32"));
        assert!(HIP_KERNEL_SOURCE.contains("radian_split_qkv_f32"));
        assert!(HIP_KERNEL_SOURCE.contains("radian_sigmoid_gate_axpy_f32"));
        assert!(HIP_KERNEL_SOURCE.contains("radian_rmsnorm_rows_f32"));
        assert!(HIP_KERNEL_SOURCE.contains("radian_gemm_f32"));
        assert!(HIP_KERNEL_SOURCE.contains("radian_gemm_f16"));
        assert!(HIP_KERNEL_SOURCE.contains("radian_gemm_q4_0"));
        assert!(HIP_KERNEL_SOURCE.contains("radian_gemm_q8_0"));
        assert!(HIP_KERNEL_SOURCE.contains("radian_gemm_q4_k"));
        assert!(HIP_KERNEL_SOURCE.contains("radian_deltanet_chunk_wy_f32"));
        assert!(HIP_KERNEL_SOURCE.contains("radian_rope_strided_dyn_f32"));
        assert!(HIP_KERNEL_SOURCE.contains("radian_mla_q_absorb_f32"));
        assert!(HIP_KERNEL_SOURCE.contains("radian_mla_decode_dyn_f32"));
    }

    #[test]
    fn rejects_invalid_gfx_target_string() {
        assert!(compile_or_load_hsaco("invalid").is_err());
    }
}
