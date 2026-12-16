use std::env;
use std::path::{Path, PathBuf};

use radian_core::AmdArch;

use crate::DeviceCapabilities;

/// Summary of the host environment, GPU kernel toolchains, and all discovered AMD GPUs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SystemProbe {
    pub os: String,
    pub cpu_arch: String,
    pub logical_cpus: usize,
    pub hip_runtime_found: bool,
    pub vulkan_loader_found: bool,
    pub io_uring_supported: bool,
    pub hipcc_path: Option<String>,
    pub glslc_path: Option<String>,
    pub devices: Vec<DeviceCapabilities>,
}

/// Known consumer/pro AMD PCI device metadata (friendly name + Infinity Cache MiB).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AmdPciMeta {
    pub marketing_name: &'static str,
    pub infinity_cache_mib: Option<u64>,
}

/// Probe host capabilities, toolchains, and AMD GPUs (via Linux DRM/KFD sysfs where available).
pub fn probe_system() -> SystemProbe {
    let logical_cpus = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);

    let hip_runtime_found = library_exists(&[
        "/opt/rocm/lib/libamdhip64.so",
        "/usr/lib/libamdhip64.so",
        "/usr/lib/x86_64-linux-gnu/libamdhip64.so",
        "/usr/lib64/libamdhip64.so",
    ]);

    let vulkan_loader_found = library_exists(&[
        "/usr/lib/libvulkan.so.1",
        "/usr/lib/x86_64-linux-gnu/libvulkan.so.1",
        "/usr/lib64/libvulkan.so.1",
        "/opt/homebrew/lib/libvulkan.1.dylib",
        "/usr/local/lib/libvulkan.1.dylib",
    ]);

    let hipcc_path = find_hipcc().map(|p| p.display().to_string());
    let glslc_path = find_in_path("glslc").map(|p| p.display().to_string());
    let io_uring_supported = cfg!(target_os = "linux");
    let devices = probe_amd_devices();

    SystemProbe {
        os: env::consts::OS.to_string(),
        cpu_arch: env::consts::ARCH.to_string(),
        logical_cpus,
        hip_runtime_found,
        vulkan_loader_found,
        io_uring_supported,
        hipcc_path,
        glslc_path,
        devices,
    }
}

/// Locate `hipcc` checking `$ROCM_PATH/bin/hipcc`, `/opt/rocm/bin/hipcc`, and `$PATH`.
pub fn find_hipcc() -> Option<PathBuf> {
    if let Ok(rocm_path) = env::var("ROCM_PATH") {
        let candidate = Path::new(&rocm_path).join("bin/hipcc");
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    let default_rocm = Path::new("/opt/rocm/bin/hipcc");
    if default_rocm.is_file() {
        return Some(default_rocm.to_path_buf());
    }
    find_in_path("hipcc")
}

/// Locate an executable by name across `$PATH`.
pub fn find_in_path(binary: &str) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let candidate = dir.join(binary);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Look up common AMD PCI device IDs for friendly naming and Infinity Cache size.
pub fn lookup_amd_pci_meta(pci_device_hex: &str) -> Option<AmdPciMeta> {
    let normalized = pci_device_hex
        .trim()
        .trim_start_matches("0x")
        .trim_start_matches("0X")
        .to_ascii_lowercase();
    match normalized.as_str() {
        // RDNA 4 (Navi 48 / Navi 44)
        "7550" => Some(AmdPciMeta {
            marketing_name: "Radeon RX 9070 / 9070 XT (Navi 48)",
            infinity_cache_mib: Some(64),
        }),
        "7590" => Some(AmdPciMeta {
            marketing_name: "Radeon RX 9060 / 9060 XT (Navi 44)",
            infinity_cache_mib: Some(32),
        }),
        // RDNA 3 (Navi 31 / 32 / 33)
        "744c" => Some(AmdPciMeta {
            marketing_name: "Radeon RX 7900 Series (Navi 31)",
            infinity_cache_mib: Some(96),
        }),
        "747e" => Some(AmdPciMeta {
            marketing_name: "Radeon RX 7800 / 7700 XT (Navi 32)",
            infinity_cache_mib: Some(64),
        }),
        "7480" => Some(AmdPciMeta {
            marketing_name: "Radeon RX 7600 Series (Navi 33)",
            infinity_cache_mib: Some(32),
        }),
        // RDNA 2 (Navi 21 / 22 / 23)
        "73a5" => Some(AmdPciMeta {
            marketing_name: "Radeon RX 6950 XT / 6900 XT (Navi 21)",
            infinity_cache_mib: Some(128),
        }),
        "73bf" => Some(AmdPciMeta {
            marketing_name: "Radeon RX 6800 / 6800 XT / 6900 XT (Navi 21)",
            infinity_cache_mib: Some(128),
        }),
        "73df" => Some(AmdPciMeta {
            marketing_name: "Radeon RX 6700 XT / 6750 XT (Navi 22)",
            infinity_cache_mib: Some(96),
        }),
        "73ff" => Some(AmdPciMeta {
            marketing_name: "Radeon RX 6600 / 6650 XT (Navi 23)",
            infinity_cache_mib: Some(32),
        }),
        // RDNA 1 (Navi 10 / 14)
        "731f" => Some(AmdPciMeta {
            marketing_name: "Radeon RX 5700 / 5700 XT (Navi 10)",
            infinity_cache_mib: None,
        }),
        "7340" => Some(AmdPciMeta {
            marketing_name: "Radeon RX 5500 XT (Navi 14)",
            infinity_cache_mib: None,
        }),
        // Vega / GCN 5
        "66af" => Some(AmdPciMeta {
            marketing_name: "Radeon VII (Vega 20)",
            infinity_cache_mib: None,
        }),
        "687f" => Some(AmdPciMeta {
            marketing_name: "Radeon RX Vega 56 / 64 (Vega 10)",
            infinity_cache_mib: None,
        }),
        // Polaris / GCN 4
        "67df" => Some(AmdPciMeta {
            marketing_name: "Radeon RX 470 / 480 / 570 / 580 / 590 (Polaris 10/20)",
            infinity_cache_mib: None,
        }),
        _ => None,
    }
}

/// Decode AMDKFD numeric `gfx_target_version` into a normalized `gfx*` string.
///
/// Linux KFD encodes `gfx_target_version` as `major * 10000 + minor * 100 + stepping`
/// (for example: `120001` -> `"gfx1201"`, `100300` -> `"gfx1030"`, `90012` -> `"gfx90c"`).
pub fn decode_kfd_gfx_target_version(version: u32) -> Option<String> {
    if version == 0 {
        return None;
    }
    let major = version / 10_000;
    let minor = (version / 100) % 100;
    let stepping = version % 100;
    if major == 0 || minor > 15 || stepping > 15 {
        return None;
    }
    Some(format!("gfx{major}{minor:x}{stepping:x}"))
}

/// Detect whether PCIe Resizable BAR (AMD Smart Access Memory) exposes >= 90% of VRAM.
pub fn is_rebar_enabled(vram_total_bytes: u64, vram_visible_bytes: u64) -> bool {
    if vram_total_bytes == 0 || vram_visible_bytes == 0 {
        return false;
    }
    u128::from(vram_visible_bytes) * 100 >= u128::from(vram_total_bytes) * 90
}

fn library_exists(candidates: &[&str]) -> bool {
    candidates.iter().any(|path| Path::new(path).exists())
}

#[cfg(target_os = "linux")]
fn probe_amd_devices() -> Vec<DeviceCapabilities> {
    use std::fs;

    let mut kfd_nodes = read_kfd_gpu_nodes();
    let mut devices = Vec::new();

    let Ok(entries) = fs::read_dir("/sys/class/drm") else {
        return devices;
    };

    let mut card_dirs: Vec<_> = entries
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name().into_string().ok()?;
            if name.starts_with("card") && name[4..].bytes().all(|b| b.is_ascii_digit()) {
                Some((name, entry.path()))
            } else {
                None
            }
        })
        .collect();
    card_dirs.sort_by(|a, b| a.0.cmp(&b.0));

    for (card_name, card_path) in card_dirs {
        let dev_path = card_path.join("device");
        let Some(vendor) = read_trimmed(&dev_path.join("vendor")) else {
            continue;
        };
        if !vendor.eq_ignore_ascii_case("0x1002") {
            continue;
        }

        let vram_total = read_u64(&dev_path.join("mem_info_vram_total")).unwrap_or(0);
        let vram_visible = read_u64(&dev_path.join("mem_info_vis_vram_total")).unwrap_or(0);
        let rebar_enabled = is_rebar_enabled(vram_total, vram_visible);

        let link_speed = read_trimmed(&dev_path.join("current_link_speed"));
        let link_width = read_trimmed(&dev_path.join("current_link_width"));
        let pcie_link = match (link_speed, link_width) {
            (Some(speed), Some(width)) => Some(format!("{speed} x{width}")),
            (Some(speed), None) => Some(speed),
            _ => None,
        };

        let kfd_info = if !kfd_nodes.is_empty() {
            Some(kfd_nodes.remove(0))
        } else {
            None
        };

        let arch = kfd_info
            .as_ref()
            .and_then(|info| info.gfx_name.as_deref())
            .map(AmdArch::from_gfx_name)
            .unwrap_or(AmdArch::Unknown);

        let pci_id = read_trimmed(&dev_path.join("device"));
        let pci_meta = pci_id.as_deref().and_then(lookup_amd_pci_meta);
        let infinity_cache_bytes = pci_meta
            .and_then(|meta| meta.infinity_cache_mib)
            .map(|mib| mib * 1024 * 1024);

        let product_name = read_trimmed(&dev_path.join("product_name"))
            .or_else(|| {
                pci_meta.map(|meta| match &pci_id {
                    Some(id) => format!("{} [PCI {id}]", meta.marketing_name),
                    None => meta.marketing_name.to_string(),
                })
            })
            .or_else(|| pci_id.map(|id| format!("AMD GPU (PCI {id})")))
            .unwrap_or_else(|| "AMD GPU".to_string());

        let pci_bus_id = fs::canonicalize(&dev_path)
            .ok()
            .and_then(|p| p.file_name().map(|s| s.to_string_lossy().into_owned()));

        let index = devices.len();
        devices.push(DeviceCapabilities {
            index,
            name: product_name,
            arch,
            tier: arch.tier(),
            recommended_backend: arch.recommended_backend(),
            wavefront: arch.wavefront_size(),
            matrix_caps: arch.matrix_caps(),
            vram_total_bytes: vram_total,
            vram_visible_bytes: vram_visible,
            rebar_enabled,
            infinity_cache_bytes,
            compute_units: kfd_info.and_then(|info| info.compute_units),
            pcie_link,
            pci_bus_id,
            drm_card: Some(card_name),
        });
    }

    devices
}

#[cfg(target_os = "linux")]
struct KfdGpuInfo {
    gfx_name: Option<String>,
    compute_units: Option<u32>,
}

#[cfg(target_os = "linux")]
fn read_kfd_gpu_nodes() -> Vec<KfdGpuInfo> {
    use std::fs;

    let Ok(entries) = fs::read_dir("/sys/class/kfd/kfd/topology/nodes") else {
        return Vec::new();
    };

    let mut node_paths: Vec<_> = entries
        .flatten()
        .filter_map(|entry| {
            let num: u32 = entry.file_name().to_str()?.parse().ok()?;
            Some((num, entry.path()))
        })
        .collect();
    node_paths.sort_by_key(|(num, _)| *num);

    let mut nodes = Vec::new();
    for (_, path) in node_paths {
        let Ok(props) = fs::read_to_string(path.join("properties")) else {
            continue;
        };
        let mut gfx_version: u32 = 0;
        let mut simd_count: u32 = 0;
        let mut simd_per_cu: u32 = 0;

        for line in props.lines() {
            let mut parts = line.split_whitespace();
            let Some(key) = parts.next() else {
                continue;
            };
            let Some(val) = parts.next().and_then(|v| v.parse::<u32>().ok()) else {
                continue;
            };
            match key {
                "gfx_target_version" => gfx_version = val,
                "simd_count" => simd_count = val,
                "simd_per_cu" => simd_per_cu = val,
                _ => {}
            }
        }

        if simd_count == 0 && gfx_version == 0 {
            continue;
        }
        let compute_units = simd_count.checked_div(simd_per_cu);
        nodes.push(KfdGpuInfo {
            gfx_name: decode_kfd_gfx_target_version(gfx_version),
            compute_units,
        });
    }

    nodes
}

#[cfg(target_os = "linux")]
fn read_trimmed(path: &Path) -> Option<String> {
    std::fs::read_to_string(path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

#[cfg(target_os = "linux")]
fn read_u64(path: &Path) -> Option<u64> {
    read_trimmed(path)?.parse().ok()
}

#[cfg(not(target_os = "linux"))]
fn probe_amd_devices() -> Vec<DeviceCapabilities> {
    Vec::new()
}

/// Format a byte count into a concise human-readable GiB/MiB string.
pub fn format_bytes(bytes: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    if bytes as f64 >= GIB {
        format!("{:.2} GiB", bytes as f64 / GIB)
    } else if bytes as f64 >= MIB {
        format!("{:.0} MiB", bytes as f64 / MIB)
    } else {
        format!("{bytes} B")
    }
}

/// Serialize a `SystemProbe` as compact JSON without external serde dependencies.
pub fn probe_to_json(probe: &SystemProbe) -> String {
    use std::fmt::Write;

    let mut out = String::new();
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "  \"os\": \"{}\",", escape_json(&probe.os));
    let _ = writeln!(out, "  \"cpu_arch\": \"{}\",", escape_json(&probe.cpu_arch));
    let _ = writeln!(out, "  \"logical_cpus\": {},", probe.logical_cpus);
    let _ = writeln!(out, "  \"hip_runtime_found\": {},", probe.hip_runtime_found);
    let _ = writeln!(
        out,
        "  \"vulkan_loader_found\": {},",
        probe.vulkan_loader_found
    );
    let _ = writeln!(
        out,
        "  \"io_uring_supported\": {},",
        probe.io_uring_supported
    );
    let _ = writeln!(
        out,
        "  \"hipcc_path\": {},",
        json_opt_str(probe.hipcc_path.as_deref())
    );
    let _ = writeln!(
        out,
        "  \"glslc_path\": {},",
        json_opt_str(probe.glslc_path.as_deref())
    );
    out.push_str("  \"devices\": [");
    for (idx, dev) in probe.devices.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = writeln!(out, "\n    {{");
        let _ = writeln!(out, "      \"index\": {},", dev.index);
        let _ = writeln!(out, "      \"name\": \"{}\",", escape_json(&dev.name));
        let _ = writeln!(out, "      \"gfx\": \"{}\",", dev.arch.gfx_name());
        let _ = writeln!(out, "      \"family\": \"{}\",", dev.arch.family_name());
        let _ = writeln!(out, "      \"tier\": \"{}\",", dev.tier);
        let _ = writeln!(
            out,
            "      \"recommended_backend\": \"{}\",",
            dev.recommended_backend
        );
        let _ = writeln!(out, "      \"wavefront\": {},", dev.wavefront as u32);
        let _ = writeln!(out, "      \"vram_total_bytes\": {},", dev.vram_total_bytes);
        let _ = writeln!(
            out,
            "      \"vram_visible_bytes\": {},",
            dev.vram_visible_bytes
        );
        let _ = writeln!(out, "      \"rebar_enabled\": {},", dev.rebar_enabled);
        let _ = writeln!(
            out,
            "      \"infinity_cache_bytes\": {},",
            json_opt_u64(dev.infinity_cache_bytes)
        );
        let _ = writeln!(out, "      \"wmma_fp8\": {},", dev.matrix_caps.wmma_fp8);
        let _ = writeln!(
            out,
            "      \"wmma_fp16_bf16\": {},",
            dev.matrix_caps.wmma_fp16_bf16
        );
        let _ = writeln!(out, "      \"int_dot4\": {}", dev.matrix_caps.int_dot4);
        out.push_str("    }");
    }
    if !probe.devices.is_empty() {
        out.push_str("\n  ");
    }
    out.push_str("]\n}\n");
    out
}

fn json_opt_str(value: Option<&str>) -> String {
    match value {
        Some(s) => format!("\"{}\"", escape_json(s)),
        None => "null".to_string(),
    }
}

fn json_opt_u64(value: Option<u64>) -> String {
    match value {
        Some(v) => v.to_string(),
        None => "null".to_string(),
    }
}

fn escape_json(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_kfd_gfx_versions() {
        assert_eq!(
            decode_kfd_gfx_target_version(120_001).as_deref(),
            Some("gfx1201")
        );
        assert_eq!(
            decode_kfd_gfx_target_version(110_000).as_deref(),
            Some("gfx1100")
        );
        assert_eq!(
            decode_kfd_gfx_target_version(100_300).as_deref(),
            Some("gfx1030")
        );
        assert_eq!(
            decode_kfd_gfx_target_version(100_100).as_deref(),
            Some("gfx1010")
        );
        assert_eq!(
            decode_kfd_gfx_target_version(90_006).as_deref(),
            Some("gfx906")
        );
        assert_eq!(
            decode_kfd_gfx_target_version(90_012).as_deref(),
            Some("gfx90c")
        );
        assert_eq!(
            decode_kfd_gfx_target_version(80_003).as_deref(),
            Some("gfx803")
        );
        assert_eq!(decode_kfd_gfx_target_version(0), None);
    }

    #[test]
    fn detects_rebar_from_vram_aperture() {
        let total = 16_u64 * 1024 * 1024 * 1024;
        let small_bar = 256_u64 * 1024 * 1024;
        assert!(!is_rebar_enabled(total, small_bar));
        assert!(is_rebar_enabled(total, total));
        assert!(!is_rebar_enabled(0, 0));
    }

    #[test]
    fn resolves_known_amd_pci_ids() {
        let navi21 = lookup_amd_pci_meta("0x73a5").unwrap();
        assert_eq!(navi21.infinity_cache_mib, Some(128));
        let navi22 = lookup_amd_pci_meta("0x73df").unwrap();
        assert_eq!(navi22.infinity_cache_mib, Some(96));
        assert!(lookup_amd_pci_meta("0x0000").is_none());
    }

    #[test]
    fn serializes_probe_json_cleanly() {
        let probe = probe_system();
        let json = probe_to_json(&probe);
        assert!(json.starts_with('{'));
        assert!(json.contains("\"logical_cpus\""));
        assert!(json.contains("\"hipcc_path\""));
        assert!(json.contains("\"devices\""));
    }
}
