pub mod ffi;
pub mod runtime;

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

use radian_core::{RadianError, Result};
use radian_hal::probe::find_in_path;

pub use runtime::{
    enumerate_devices, VulkanBuffer, VulkanCommandGraph, VulkanContext, VulkanDeviceInfo,
    VulkanRecorder, VulkanSpecialization,
};

/// Embedded GLSL 450 compute shaders validated across Tier 1-3 (including Polaris `gfx803`).
pub const SHADERS: &[(&str, &str)] = &[
    (
        "gemv_f32",
        include_str!("../../../kernels/vulkan/gemv_f32.comp"),
    ),
    (
        "gemv_q4_0",
        include_str!("../../../kernels/vulkan/gemv_q4_0.comp"),
    ),
    (
        "gemv_q8_0",
        include_str!("../../../kernels/vulkan/gemv_q8_0.comp"),
    ),
    (
        "gemv_q4_k",
        include_str!("../../../kernels/vulkan/gemv_q4_k.comp"),
    ),
    (
        "silu_mul",
        include_str!("../../../kernels/vulkan/silu_mul.comp"),
    ),
    ("add", include_str!("../../../kernels/vulkan/add.comp")),
    (
        "rmsnorm",
        include_str!("../../../kernels/vulkan/rmsnorm.comp"),
    ),
    ("rope", include_str!("../../../kernels/vulkan/rope.comp")),
    (
        "kv_store",
        include_str!("../../../kernels/vulkan/kv_store.comp"),
    ),
    (
        "gqa_decode",
        include_str!("../../../kernels/vulkan/gqa_decode.comp"),
    ),
    (
        "deltanet_step",
        include_str!("../../../kernels/vulkan/deltanet_step.comp"),
    ),
    (
        "moe_axpy",
        include_str!("../../../kernels/vulkan/moe_axpy.comp"),
    ),
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledShader {
    pub name: String,
    pub spv_path: PathBuf,
    pub spv_bytes: usize,
    pub validated_with_spirv_val: bool,
}

/// Load a cached SPIR-V module for embedded shader `name`, compiling via `glslc` on cache miss.
pub fn load_or_compile_shader_words(name: &str) -> Result<Vec<u32>> {
    let (_, src) = SHADERS
        .iter()
        .find(|&&(n, _)| n == name)
        .ok_or_else(|| RadianError::InvalidConfig(format!("unknown Vulkan shader '{name}'")))?;

    let cache_dir = resolve_spv_cache_dir();
    fs::create_dir_all(&cache_dir)?;

    let hash = fnv1a_64(src.as_bytes());
    let spv_path = cache_dir.join(format!("{name}-{hash:016x}.spv"));
    if !spv_path.is_file() {
        let glslc = find_in_path("glslc").ok_or_else(|| {
            RadianError::BackendUnavailable("glslc not found in $PATH (install shaderc)".into())
        })?;
        let pid = std::process::id();
        let src_path = cache_dir.join(format!("{name}-{hash:016x}-{pid}.comp"));
        let tmp_spv = cache_dir.join(format!("{name}-{hash:016x}-{pid}.spv.tmp"));
        fs::write(&src_path, src)?;

        let out = Command::new(&glslc)
            .arg("--target-env=vulkan1.1")
            .arg("-O")
            .arg(&src_path)
            .arg("-o")
            .arg(&tmp_spv)
            .output();
        let _ = fs::remove_file(&src_path);

        let out = out.map_err(|e| {
            let _ = fs::remove_file(&tmp_spv);
            RadianError::BackendUnavailable(format!("failed to invoke glslc: {e}"))
        })?;
        if !out.status.success() {
            let _ = fs::remove_file(&tmp_spv);
            let stderr = String::from_utf8_lossy(&out.stderr);
            return Err(RadianError::BackendUnavailable(format!(
                "glslc failed compiling '{name}':\n{stderr}"
            )));
        }
        fs::rename(&tmp_spv, &spv_path)?;
    }

    let bytes = fs::read(&spv_path)?;
    if bytes.len() % 4 != 0 || bytes.is_empty() {
        return Err(RadianError::BackendUnavailable(format!(
            "invalid SPIR-V binary length {} for '{name}'",
            bytes.len()
        )));
    }
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Ok(words)
}

/// Compile all embedded GLSL compute shaders via `glslc` and optionally validate with `spirv-val`.
pub fn compile_and_verify_shaders() -> Result<Vec<CompiledShader>> {
    let glslc = find_in_path("glslc").ok_or_else(|| {
        RadianError::BackendUnavailable("glslc not found in $PATH (install shaderc)".into())
    })?;
    let spirv_val = find_in_path("spirv-val");

    let cache_dir = resolve_spv_cache_dir();
    fs::create_dir_all(&cache_dir)?;

    let mut results = Vec::with_capacity(SHADERS.len());
    for &(name, src) in SHADERS {
        let src_path = cache_dir.join(format!("{name}.comp"));
        let spv_path = cache_dir.join(format!("{name}.spv"));
        fs::write(&src_path, src)?;

        let out = Command::new(&glslc)
            .arg("--target-env=vulkan1.1")
            .arg("-O")
            .arg(&src_path)
            .arg("-o")
            .arg(&spv_path)
            .output()
            .map_err(|e| RadianError::BackendUnavailable(format!("failed to invoke glslc: {e}")))?;

        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            return Err(RadianError::BackendUnavailable(format!(
                "glslc failed compiling '{name}':\n{stderr}"
            )));
        }

        let mut validated = false;
        if let Some(validator) = &spirv_val {
            let val_out = Command::new(validator)
                .arg("--target-env")
                .arg("vulkan1.1")
                .arg(&spv_path)
                .output()
                .map_err(|e| {
                    RadianError::BackendUnavailable(format!("failed to invoke spirv-val: {e}"))
                })?;
            if !val_out.status.success() {
                let stderr = String::from_utf8_lossy(&val_out.stderr);
                return Err(RadianError::BackendUnavailable(format!(
                    "spirv-val rejected '{name}':\n{stderr}"
                )));
            }
            validated = true;
        }

        let spv_bytes = fs::metadata(&spv_path)?.len() as usize;
        results.push(CompiledShader {
            name: name.to_string(),
            spv_path,
            spv_bytes,
            validated_with_spirv_val: validated,
        });
    }

    Ok(results)
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

fn resolve_spv_cache_dir() -> PathBuf {
    if let Ok(xdg) = env::var("XDG_CACHE_HOME") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg).join("radian/spv");
        }
    }
    if let Ok(home) = env::var("HOME") {
        if !home.trim().is_empty() {
            return PathBuf::from(home).join(".cache/radian/spv");
        }
    }
    env::temp_dir().join("radian-spv")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tier3_vulkan_shaders_require_no_fp16_or_int8_extensions() {
        assert_eq!(SHADERS.len(), 12);
        for &(name, src) in SHADERS {
            assert!(
                src.contains("#version 450"),
                "shader '{name}' must target GLSL 450"
            );
            assert!(
                src.contains("local_size_x_id = 0"),
                "shader '{name}' must specialize local_size_x via constant_id 0 (Wave32/Wave64)"
            );
            assert!(
                !src.contains("GL_EXT_shader_explicit_arithmetic_types_float16"),
                "Tier 3 shader '{name}' must not require FP16 arithmetic"
            );
            assert!(
                !src.contains("GL_EXT_shader_explicit_arithmetic_types_int8"),
                "Tier 3 shader '{name}' must not require int8 storage"
            );
            assert!(
                !src.contains("GL_KHR_cooperative_matrix"),
                "Tier 3 shader '{name}' must not require cooperative matrix"
            );
        }
    }
}
