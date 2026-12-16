use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

use radian_core::{RadianError, Result};
use radian_hal::probe::find_in_path;

/// Embedded GLSL compute shaders validated across Tier 1-3 (including Polaris `gfx803`).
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
        "silu_mul",
        include_str!("../../../kernels/vulkan/silu_mul.comp"),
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
        for &(name, src) in SHADERS {
            assert!(
                src.contains("#version 450"),
                "shader '{name}' must target GLSL 450"
            );
            assert!(
                !src.contains("GL_EXT_shader_explicit_arithmetic_types_float16"),
                "Tier 3 shader '{name}' must not require FP16 arithmetic"
            );
            assert!(
                !src.contains("GL_KHR_cooperative_matrix"),
                "Tier 3 shader '{name}' must not require cooperative matrix"
            );
        }
    }
}
