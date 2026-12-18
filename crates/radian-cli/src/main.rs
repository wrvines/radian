mod parity;

use std::env;
use std::io::{self, Write};
use std::process::ExitCode;
use std::time::Instant;

use radian_backend_vulkan::compile_and_verify_shaders;
use radian_core::{BackendKind, ModelFamily, RadianError};
use radian_formats::{BpeTokenizer, GgufFile};
use radian_hal::probe::{format_bytes, probe_system, probe_to_json};
use radian_models::{
    DenseModel, DenseState, HipDenseModel, HipDenseState, HipHybridModel, HipHybridState,
    HybridModel, HybridState, Sampler, SamplingConfig, VulkanDenseModel, VulkanDenseState,
};

const VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CliBackend {
    Auto,
    Hip,
    Vulkan,
    Cpu,
}

impl CliBackend {
    fn parse(raw: &str) -> Option<Self> {
        match raw.to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "hip" | "rocm" | "gpu" => Some(Self::Hip),
            "vulkan" | "vk" => Some(Self::Vulkan),
            "cpu" => Some(Self::Cpu),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct RunnerOptions {
    backend: CliBackend,
    device_id: usize,
    ctx_len: usize,
    threads: usize,
    use_graph: bool,
    use_dot4: bool,
}

enum Runner {
    HipDense {
        model: Box<HipDenseModel>,
        state: Box<HipDenseState>,
        use_graph: bool,
    },
    VulkanDense {
        model: Box<VulkanDenseModel>,
        state: Box<VulkanDenseState>,
        use_graph: bool,
    },
    CpuDense {
        model: Box<DenseModel>,
        state: Box<DenseState>,
        threads: usize,
    },
    HipHybrid {
        model: Box<HipHybridModel>,
        state: Box<HipHybridState>,
        use_graph: bool,
    },
    CpuHybrid {
        model: Box<HybridModel>,
        state: Box<HybridState>,
        threads: usize,
    },
}

struct LoadedRunner {
    runner: Runner,
    backend_desc: String,
    arch_name: String,
    vocab_size: usize,
    effective_ctx: usize,
}

impl Runner {
    fn load(path: &str, gguf: &GgufFile, opts: RunnerOptions) -> Result<LoadedRunner, String> {
        let cfg = gguf
            .extract_model_config()
            .map_err(|e| format!("failed to parse model config: {e}"))?;
        let effective_ctx = opts.ctx_len.min(cfg.max_context_len.max(1));
        let vocab_size = cfg.vocab_size.max(2);

        if cfg.family == ModelFamily::Dense {
            let dense =
                DenseModel::load_gguf(path, gguf).map_err(|e| format!("model load error: {e}"))?;
            let arch_name = dense.arch_name.clone();
            let (runner, backend_desc) = Self::build_dense(dense, opts, effective_ctx)?;
            Ok(LoadedRunner {
                runner,
                backend_desc,
                arch_name,
                vocab_size,
                effective_ctx,
            })
        } else {
            let hybrid = HybridModel::load_gguf(path, gguf)
                .map_err(|e| format!("hybrid/MoE model load error: {e}"))?;
            let arch_name = hybrid.arch_name.clone();
            let (runner, backend_desc) = Self::build_hybrid(hybrid, opts, effective_ctx)?;
            Ok(LoadedRunner {
                runner,
                backend_desc,
                arch_name,
                vocab_size,
                effective_ctx,
            })
        }
    }

    fn build_dense(
        dense: DenseModel,
        opts: RunnerOptions,
        effective_ctx: usize,
    ) -> Result<(Self, String), String> {
        let cfg = dense.config.clone();
        match opts.backend {
            CliBackend::Cpu => {
                let desc = format!(
                    "CPU backend ({} threads, ctx={effective_ctx})",
                    opts.threads
                );
                let state = DenseState::new(&cfg, effective_ctx);
                Ok((
                    Self::CpuDense {
                        model: Box::new(dense),
                        state: Box::new(state),
                        threads: opts.threads,
                    },
                    desc,
                ))
            }
            CliBackend::Hip => {
                let mut gpu_model = HipDenseModel::from_dense(dense, opts.device_id)
                    .map_err(|e| format!("HIP init failed on device {}: {e}", opts.device_id))?;
                gpu_model.use_dot4 = opts.use_dot4;
                let graph_active = opts.use_graph && gpu_model.ctx.supports_graph_capture();
                let gpu_state = HipDenseState::new(&gpu_model.ctx, &cfg, effective_ctx)
                    .map_err(|e| format!("HIP KV cache alloc failed: {e}"))?;
                let desc = format!(
                    "HIP GPU [{}] {} ({}, {} VRAM weights, dot4={}, graph={}, ctx={effective_ctx})",
                    gpu_model.ctx.device_id(),
                    gpu_model.ctx.device_name(),
                    gpu_model.ctx.gfx_target(),
                    format_bytes(gpu_model.vram_weight_bytes() as u64),
                    yes_no(opts.use_dot4),
                    yes_no(graph_active),
                );
                Ok((
                    Self::HipDense {
                        model: Box::new(gpu_model),
                        state: Box::new(gpu_state),
                        use_graph: graph_active,
                    },
                    desc,
                ))
            }
            CliBackend::Vulkan => Self::init_vulkan_dense(dense, opts, effective_ctx),
            CliBackend::Auto => {
                let probe = probe_system();
                let prefers_vulkan = probe
                    .devices
                    .iter()
                    .find(|d| d.index == opts.device_id)
                    .or_else(|| probe.devices.first())
                    .is_some_and(|d| d.recommended_backend == BackendKind::Vulkan);
                let mut hip_err: Option<String> = None;
                if probe.hip_runtime_found && !probe.devices.is_empty() && !prefers_vulkan {
                    match HipDenseModel::from_dense(dense.clone(), opts.device_id) {
                        Ok(mut gpu_model) => {
                            gpu_model.use_dot4 = opts.use_dot4;
                            let graph_active =
                                opts.use_graph && gpu_model.ctx.supports_graph_capture();
                            let gpu_state = HipDenseState::new(&gpu_model.ctx, &cfg, effective_ctx)
                                .map_err(|e| format!("HIP KV cache alloc failed: {e}"))?;
                            let desc = format!(
                                "HIP GPU [{}] {} ({}, {} VRAM weights, dot4={}, graph={}, ctx={effective_ctx})",
                                gpu_model.ctx.device_id(),
                                gpu_model.ctx.device_name(),
                                gpu_model.ctx.gfx_target(),
                                format_bytes(gpu_model.vram_weight_bytes() as u64),
                                yes_no(opts.use_dot4),
                                yes_no(graph_active),
                            );
                            return Ok((
                                Self::HipDense {
                                    model: Box::new(gpu_model),
                                    state: Box::new(gpu_state),
                                    use_graph: graph_active,
                                },
                                desc,
                            ));
                        }
                        Err(err) => {
                            hip_err = Some(err.to_string());
                        }
                    }
                }
                // Only auto-select Vulkan when a physical AMD GPU is detected so CPU-only hosts
                // with Lavapipe do not silently pick software Vulkan over native multi-threaded CPU.
                if probe.vulkan_loader_found && !probe.devices.is_empty() {
                    match Self::init_vulkan_dense(dense.clone(), opts, effective_ctx) {
                        Ok(res) => {
                            if let Some(err) = hip_err {
                                eprintln!("note: HIP auto-select fell back to Vulkan ({err})");
                            }
                            return Ok(res);
                        }
                        Err(err) => {
                            if let Some(h_err) = hip_err {
                                eprintln!(
                                    "note: HIP ({h_err}) and Vulkan ({err}) auto-select fell back to CPU"
                                );
                            } else {
                                eprintln!("note: Vulkan auto-select fell back to CPU ({err})");
                            }
                        }
                    }
                } else if let Some(err) = hip_err {
                    eprintln!("note: HIP auto-select fell back to CPU ({err})");
                }
                let desc = format!(
                    "CPU backend ({} threads, ctx={effective_ctx})",
                    opts.threads
                );
                let state = DenseState::new(&cfg, effective_ctx);
                Ok((
                    Self::CpuDense {
                        model: Box::new(dense),
                        state: Box::new(state),
                        threads: opts.threads,
                    },
                    desc,
                ))
            }
        }
    }

    fn init_vulkan_dense(
        dense: DenseModel,
        opts: RunnerOptions,
        effective_ctx: usize,
    ) -> Result<(Self, String), String> {
        let cfg = dense.config.clone();
        let vk_model = VulkanDenseModel::from_dense(dense, opts.device_id)
            .map_err(|e| format!("Vulkan init failed on device {}: {e}", opts.device_id))?;
        let vk_state = VulkanDenseState::new(&vk_model.ctx, &cfg, effective_ctx)
            .map_err(|e| format!("Vulkan KV cache alloc failed: {e}"))?;
        let info = vk_model.ctx.device_info();
        let spec = vk_model.ctx.specialization();
        let desc = format!(
            "Vulkan [{}] {} ({}, Wave{}, {} weights, graph={}, ctx={effective_ctx})",
            info.index,
            info.name,
            info.device_type_label(),
            spec.subgroup_size,
            format_bytes(vk_model.weight_bytes() as u64),
            yes_no(opts.use_graph),
        );
        Ok((
            Self::VulkanDense {
                model: Box::new(vk_model),
                state: Box::new(vk_state),
                use_graph: opts.use_graph,
            },
            desc,
        ))
    }

    fn build_hybrid(
        hybrid: HybridModel,
        opts: RunnerOptions,
        effective_ctx: usize,
    ) -> Result<(Self, String), String> {
        let family = hybrid.config.family;
        match opts.backend {
            CliBackend::Cpu => {
                let desc = format!(
                    "CPU {family:?} backend ({} threads, ctx={effective_ctx})",
                    opts.threads
                );
                let state = HybridState::new(&hybrid, effective_ctx, 4)
                    .map_err(|e| format!("HybridState alloc failed: {e}"))?;
                Ok((
                    Self::CpuHybrid {
                        model: Box::new(hybrid),
                        state: Box::new(state),
                        threads: opts.threads,
                    },
                    desc,
                ))
            }
            CliBackend::Vulkan => Err(format!(
                "Vulkan backend currently supports Dense models only (got {family:?}); use --backend hip or --backend cpu"
            )),
            CliBackend::Hip => {
                let mut gpu_model =
                    HipHybridModel::from_hybrid(hybrid, opts.device_id).map_err(|e| {
                        format!("HIP Hybrid init failed on device {}: {e}", opts.device_id)
                    })?;
                gpu_model.use_dot4 = opts.use_dot4;
                let graph_active = opts.use_graph && gpu_model.ctx.supports_graph_capture();
                let gpu_state = HipHybridState::new(&gpu_model, effective_ctx)
                    .map_err(|e| format!("HIP HybridState alloc failed: {e}"))?;
                let desc = format!(
                    "HIP GPU [{}] {} ({}, {family:?}, {} VRAM weights, dot4={}, graph={}, ctx={effective_ctx})",
                    gpu_model.ctx.device_id(),
                    gpu_model.ctx.device_name(),
                    gpu_model.ctx.gfx_target(),
                    format_bytes(gpu_model.vram_weight_bytes() as u64),
                    yes_no(opts.use_dot4),
                    yes_no(graph_active),
                );
                Ok((
                    Self::HipHybrid {
                        model: Box::new(gpu_model),
                        state: Box::new(gpu_state),
                        use_graph: graph_active,
                    },
                    desc,
                ))
            }
            CliBackend::Auto => {
                let probe = probe_system();
                if probe.hip_runtime_found && !probe.devices.is_empty() {
                    match HipHybridModel::from_hybrid(hybrid.clone(), opts.device_id) {
                        Ok(mut gpu_model) => {
                            gpu_model.use_dot4 = opts.use_dot4;
                            let graph_active =
                                opts.use_graph && gpu_model.ctx.supports_graph_capture();
                            let gpu_state = HipHybridState::new(&gpu_model, effective_ctx)
                                .map_err(|e| format!("HIP HybridState alloc failed: {e}"))?;
                            let desc = format!(
                                "HIP GPU [{}] {} ({}, {family:?}, {} VRAM weights, dot4={}, graph={}, ctx={effective_ctx})",
                                gpu_model.ctx.device_id(),
                                gpu_model.ctx.device_name(),
                                gpu_model.ctx.gfx_target(),
                                format_bytes(gpu_model.vram_weight_bytes() as u64),
                                yes_no(opts.use_dot4),
                                yes_no(graph_active),
                            );
                            return Ok((
                                Self::HipHybrid {
                                    model: Box::new(gpu_model),
                                    state: Box::new(gpu_state),
                                    use_graph: graph_active,
                                },
                                desc,
                            ));
                        }
                        Err(err) => {
                            eprintln!("note: HIP Hybrid auto-select fell back to CPU ({err})");
                        }
                    }
                }
                let desc = format!(
                    "CPU {family:?} backend ({} threads, ctx={effective_ctx})",
                    opts.threads
                );
                let state = HybridState::new(&hybrid, effective_ctx, 4)
                    .map_err(|e| format!("HybridState alloc failed: {e}"))?;
                Ok((
                    Self::CpuHybrid {
                        model: Box::new(hybrid),
                        state: Box::new(state),
                        threads: opts.threads,
                    },
                    desc,
                ))
            }
        }
    }

    fn forward_token(&mut self, token_id: u32, pos: usize) -> radian_core::Result<&[f32]> {
        match self {
            Self::HipDense {
                model,
                state,
                use_graph,
            } => {
                if *use_graph {
                    model.forward_token_graphed(state, token_id, pos)
                } else {
                    model.forward_token(state, token_id, pos)
                }
            }
            Self::VulkanDense {
                model,
                state,
                use_graph,
            } => {
                if *use_graph {
                    model.forward_token_graphed(state, token_id, pos)
                } else {
                    model.forward_token(state, token_id, pos)
                }
            }
            Self::CpuDense {
                model,
                state,
                threads,
            } => model.forward_token(state, token_id, pos, *threads),
            Self::HipHybrid {
                model,
                state,
                use_graph,
            } => {
                if *use_graph {
                    model.forward_token_graphed(state, token_id, pos)
                } else {
                    model.forward_token(state, token_id, pos)
                }
            }
            Self::CpuHybrid {
                model,
                state,
                threads,
            } => model.forward_token(state, token_id, pos, *threads),
        }
    }

    fn prefill_tokens(&mut self, tokens: &[u32], start_pos: usize) -> radian_core::Result<&[f32]> {
        if tokens.is_empty() {
            return Err(RadianError::InvalidShape(
                "prefill_tokens requires at least one token".into(),
            ));
        }
        match self {
            Self::HipDense {
                model,
                state,
                use_graph,
            } => model.prefill_tokens(state, tokens, start_pos, *use_graph),
            Self::HipHybrid {
                model,
                state,
                use_graph,
            } => model.prefill_tokens(state, tokens, start_pos, *use_graph),
            Self::VulkanDense {
                model,
                state,
                use_graph,
            } => {
                for (offset, &tok) in tokens.iter().enumerate() {
                    if *use_graph {
                        model.forward_token_graphed(state, tok, start_pos + offset)?;
                    } else {
                        model.forward_token(state, tok, start_pos + offset)?;
                    }
                }
                Ok(state.logits())
            }
            Self::CpuDense {
                model,
                state,
                threads,
            } => {
                for (offset, &tok) in tokens.iter().enumerate() {
                    model.forward_token(state, tok, start_pos + offset, *threads)?;
                }
                Ok(state.logits())
            }
            Self::CpuHybrid {
                model,
                state,
                threads,
            } => {
                for (offset, &tok) in tokens.iter().enumerate() {
                    model.forward_token(state, tok, start_pos + offset, *threads)?;
                }
                Ok(state.logits())
            }
        }
    }

    fn weight_bytes(&self) -> usize {
        match self {
            Self::HipDense { model, .. } => model.vram_weight_bytes(),
            Self::VulkanDense { model, .. } => model.weight_bytes(),
            Self::CpuDense { model, .. } => model.weight_bytes(),
            Self::HipHybrid { model, .. } => model.vram_weight_bytes(),
            Self::CpuHybrid { model, .. } => model.weight_bytes(),
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        None | Some("-h" | "--help" | "help") => {
            print_help();
            ExitCode::SUCCESS
        }
        Some("-V" | "--version") => {
            println!("radian {VERSION}");
            ExitCode::SUCCESS
        }
        Some("probe") => {
            let as_json = args.iter().skip(1).any(|arg| arg == "--json");
            run_probe(as_json);
            ExitCode::SUCCESS
        }
        Some("inspect") => run_inspect(&args[1..]),
        Some("run") => run_infer(&args[1..]),
        Some("bench") => run_bench(&args[1..]),
        Some("parity") => run_parity_cmd(&args[1..]),
        Some("verify-shaders") => run_verify_shaders(),
        Some("pack") => {
            eprintln!("radian: .strx packer scheduled for Phase 3 (see docs/architecture.md)");
            ExitCode::from(2)
        }
        Some("serve") => {
            eprintln!("radian: HTTP server scheduled for Phase 4 (see docs/architecture.md)");
            ExitCode::from(2)
        }
        Some(other) => {
            eprintln!("radian: unknown command '{other}'\n");
            print_help();
            ExitCode::from(2)
        }
    }
}

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
}

fn run_probe(as_json: bool) {
    let report = probe_system();
    if as_json {
        print!("{}", probe_to_json(&report));
        return;
    }

    println!("Radian Hardware Probe (v{VERSION})");
    println!(
        "Host: {} / {} ({} logical CPUs)",
        report.os, report.cpu_arch, report.logical_cpus
    );
    println!(
        "Runtimes: HIP={} | Vulkan={} | io_uring={}",
        yes_no(report.hip_runtime_found),
        yes_no(report.vulkan_loader_found),
        yes_no(report.io_uring_supported),
    );
    println!(
        "Toolchains: hipcc={} | glslc={}",
        report.hipcc_path.as_deref().unwrap_or("not found"),
        report.glslc_path.as_deref().unwrap_or("not found"),
    );

    if report.devices.is_empty() {
        println!("\nAMD GPUs detected via DRM/KFD: none (CPU fallback active)");
        return;
    }

    println!("\nDiscovered AMD GPUs ({}):", report.devices.len());
    for dev in &report.devices {
        println!("  [{}] {}", dev.index, dev.name);
        println!("      ISA / Tier : {} -> {}", dev.arch, dev.tier);
        println!(
            "      Backend    : {} (Wave{})",
            dev.recommended_backend, dev.wavefront as u32
        );
        println!(
            "      VRAM       : {} total / {} visible (ReBAR/SAM: {})",
            format_bytes(dev.vram_total_bytes),
            format_bytes(dev.vram_visible_bytes),
            yes_no(dev.rebar_enabled),
        );
        if let Some(cache_bytes) = dev.infinity_cache_bytes {
            println!("      Inf. Cache : {}", format_bytes(cache_bytes));
        }
        println!(
            "      Matrix     : FP8-WMMA={} | FP16/BF16-WMMA={} | INT-DOT4={} | FP16={}",
            yes_no(dev.matrix_caps.wmma_fp8),
            yes_no(dev.matrix_caps.wmma_fp16_bf16),
            yes_no(dev.matrix_caps.int_dot4),
            yes_no(dev.matrix_caps.native_fp16),
        );
        if let Some(cu) = dev.compute_units {
            println!("      Compute    : {cu} CUs");
        }
        if let Some(link) = &dev.pcie_link {
            println!("      PCIe Link  : {link}");
        }
        if let Some(bus) = &dev.pci_bus_id {
            println!("      PCI Bus    : {bus}");
        }
        if let Some(card) = &dev.drm_card {
            println!("      DRM Node   : /dev/dri/{card}");
        }
    }
}

fn run_parity_cmd(args: &[String]) -> ExitCode {
    let mut device_id: usize = 0;
    let mut backend = "hip";
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--device" | "-d" => {
                if let Some(val) = args.get(i + 1).and_then(|s| s.parse().ok()) {
                    device_id = val;
                    i += 2;
                    continue;
                }
            }
            "--backend" | "-b" => {
                if let Some(raw) = args.get(i + 1) {
                    match raw.to_ascii_lowercase().as_str() {
                        "hip" | "rocm" => backend = "hip",
                        "vulkan" | "vk" => backend = "vulkan",
                        other => {
                            eprintln!(
                                "radian parity: unsupported backend '{other}' (expected 'hip' or 'vulkan')"
                            );
                            return ExitCode::from(2);
                        }
                    }
                    i += 2;
                    continue;
                }
            }
            _ => {}
        }
        i += 1;
    }

    let (suite_label, unit_label, result) = if backend == "vulkan" {
        (
            "Vulkan",
            "Vulkan checks",
            parity::run_vulkan_parity(device_id),
        )
    } else {
        (
            "HIP",
            "HIP Wave32 kernels",
            parity::run_hip_parity(device_id),
        )
    };

    println!("Radian {suite_label} vs. CPU Oracle Parity Suite (device {device_id})");
    match result {
        Ok((dev_name, target_desc, checks)) => {
            println!("Target: [{device_id}] {dev_name} ({target_desc})\n");
            let mut all_ok = true;
            for chk in &checks {
                let status = if chk.passed { "PASS" } else { "FAIL" };
                println!(
                    "  [{status}] {:<24} max_abs_err={:.6e}  cosine_sim={:.7}",
                    chk.name, chk.max_abs_err, chk.cosine_sim
                );
                if !chk.passed {
                    all_ok = false;
                }
            }
            if all_ok {
                println!("\nAll {} {unit_label} passed parity!", checks.len());
                ExitCode::SUCCESS
            } else {
                eprintln!("\nOne or more {unit_label} failed parity!");
                ExitCode::FAILURE
            }
        }
        Err(err) => {
            eprintln!("radian parity: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run_verify_shaders() -> ExitCode {
    println!("Radian Vulkan SPIR-V Tier 1-3 Shader Verification");
    match compile_and_verify_shaders() {
        Ok(compiled) => {
            for s in &compiled {
                let val_tag = if s.validated_with_spirv_val {
                    "spirv-val=ok"
                } else {
                    "spirv-val=skipped"
                };
                println!(
                    "  [PASS] {:<14} {} bytes ({val_tag}) -> {}",
                    s.name,
                    s.spv_bytes,
                    s.spv_path.display()
                );
            }
            println!(
                "\nCompiled {} Vulkan compute shaders cleanly.",
                compiled.len()
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("radian verify-shaders: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run_inspect(args: &[String]) -> ExitCode {
    let Some(path) = args.first() else {
        eprintln!("usage: radian inspect <model.gguf> [--tokenize \"text\"]");
        return ExitCode::from(2);
    };

    let mut sample_text: Option<&str> = None;
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--tokenize" {
            if let Some(text) = args.get(i + 1) {
                sample_text = Some(text.as_str());
                i += 2;
                continue;
            }
        }
        i += 1;
    }

    let gguf = match GgufFile::open(path) {
        Ok(file) => file,
        Err(err) => {
            eprintln!("radian inspect: failed to open '{path}': {err}");
            return ExitCode::FAILURE;
        }
    };

    println!("Radian GGUF Inspector (v{VERSION})");
    println!("File         : {path}");
    println!(
        "GGUF Header  : v{} | alignment={}B | data_offset={}B | tensors={} | metadata_keys={}",
        gguf.version,
        gguf.alignment,
        gguf.data_offset,
        gguf.tensors.len(),
        gguf.metadata.len()
    );
    println!(
        "Model        : {} (arch={})",
        gguf.model_name().unwrap_or("<unnamed>"),
        gguf.architecture().unwrap_or("<unknown>")
    );

    match gguf.extract_model_config() {
        Ok(cfg) => {
            println!("Family       : {:?}", cfg.family);
            let mla_layers = cfg.num_mla_layers();
            if mla_layers > 0 {
                let std_attn = cfg.num_kv_attention_layers().saturating_sub(mla_layers);
                println!(
                    "Layers       : {} total ({} GatedDeltaNet, {} KV Attention, {} MLA)",
                    cfg.num_layers,
                    cfg.num_deltanet_layers(),
                    std_attn,
                    mla_layers
                );
                println!(
                    "MLA          : q_lora_rank={} | kv_lora_rank={} | qk_rope_head_dim={} | v_head_dim={}",
                    cfg.q_lora_rank,
                    cfg.kv_lora_rank,
                    cfg.qk_rope_head_dim,
                    if cfg.v_head_dim > 0 {
                        cfg.v_head_dim
                    } else {
                        cfg.head_dim
                    }
                );
            } else {
                println!(
                    "Layers       : {} total ({} GatedDeltaNet, {} KV Attention)",
                    cfg.num_layers,
                    cfg.num_deltanet_layers(),
                    cfg.num_kv_attention_layers()
                );
            }
            println!(
                "Dimensions   : hidden={} | heads={}/{} | head_dim={} | ffn={} | ctx={}",
                cfg.hidden_size,
                cfg.num_attention_heads,
                cfg.num_kv_heads,
                cfg.head_dim,
                cfg.intermediate_size,
                cfg.max_context_len
            );
            if cfg.is_moe() {
                println!(
                    "MoE          : {} routed ({} active) + {} shared | MTP heads={}",
                    cfg.num_experts, cfg.num_active_experts, cfg.num_shared_experts, cfg.mtp_heads
                );
            } else if cfg.mtp_heads > 0 {
                println!("MTP          : {} prediction heads", cfg.mtp_heads);
            }

            let fp = gguf.memory_footprint(cfg.num_experts, cfg.num_layers);
            println!(
                "\nWeight Footprint ({} tensors): {}",
                fp.num_tensors,
                format_bytes(fp.total_bytes)
            );
            println!(
                "  Resident Spine (Tier 0 pinned) : {}",
                format_bytes(fp.resident_spine_bytes)
            );
            println!(
                "  Routed Experts (Tier 0/1/2)    : {} ({} tensors)",
                format_bytes(fp.routed_experts_bytes),
                fp.routed_expert_tensors
            );
            if let Some(expert_bytes) = fp.single_expert_bytes {
                println!(
                    "  Est. Single Expert Slab        : {}",
                    format_bytes(expert_bytes)
                );
            }

            print!("  Quant Mix                      : ");
            for (idx, (qname, count)) in fp.quant_histogram.iter().enumerate() {
                if idx > 0 {
                    print!(", ");
                }
                print!("{qname}={count}");
            }
            println!();

            let probe = probe_system();
            if !probe.devices.is_empty() {
                let total_vram: u64 = probe.devices.iter().map(|d| d.vram_total_bytes).sum();
                println!(
                    "\nLocal AMD Fit Estimate ({} GPUs, {} combined VRAM):",
                    probe.devices.len(),
                    format_bytes(total_vram)
                );
                if fp.total_bytes < total_vram {
                    println!(
                        "  Full weights fit in combined VRAM with headroom for KV/DeltaNet state."
                    );
                } else if fp.resident_spine_bytes < total_vram {
                    let cache_budget = total_vram.saturating_sub(fp.resident_spine_bytes);
                    println!(
                        "  Resident Spine fits in VRAM; ~{} available for Tier 0 Expert Cache + state.",
                        format_bytes(cache_budget)
                    );
                } else {
                    println!(
                        "  Resident Spine exceeds combined VRAM; layer split/CPU offload required."
                    );
                }
            }
        }
        Err(err) => {
            println!("Config Note  : could not extract full ModelConfig ({err})");
        }
    }

    if let Some(text) = sample_text {
        match BpeTokenizer::from_gguf(&gguf) {
            Ok(tok) => {
                let ids = tok.encode(text, true);
                let roundtrip = tok.decode(&ids);
                println!("\nTokenizer ({:?}, vocab={}):", tok.kind, tok.vocab_size());
                println!("  Input   : {text:?}");
                println!("  IDs ({}) : {ids:?}", ids.len());
                println!("  Decoded : {roundtrip:?}");
            }
            Err(err) => {
                eprintln!("\nTokenizer error: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    ExitCode::SUCCESS
}

fn run_infer(args: &[String]) -> ExitCode {
    let Some(path) = args.first() else {
        eprintln!(
            "usage: radian run <model.gguf> --prompt \"text\" [--backend auto|hip|vulkan|cpu] [--device 0] [--max-tokens 64] [--temp 0.0] [--ctx 2048] [--graph|--no-graph] [--no-dot4]"
        );
        return ExitCode::from(2);
    };

    let mut prompt = String::from("Hello");
    let mut max_tokens: usize = 64;
    let mut ctx_len: usize = 2048;
    let mut threads = default_threads();
    let mut backend = CliBackend::Auto;
    let mut device_id: usize = 0;
    let mut use_graph = true;
    let mut use_dot4 = true;
    let mut sampling = SamplingConfig::default();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--prompt" | "-p" => {
                if let Some(val) = args.get(i + 1) {
                    prompt = val.clone();
                    i += 2;
                    continue;
                }
            }
            "--backend" | "-b" => {
                if let Some(val) = args.get(i + 1).and_then(|s| CliBackend::parse(s)) {
                    backend = val;
                    i += 2;
                    continue;
                }
            }
            "--device" | "-d" => {
                if let Some(val) = args.get(i + 1).and_then(|s| s.parse().ok()) {
                    device_id = val;
                    i += 2;
                    continue;
                }
            }
            "--max-tokens" | "-n" => {
                if let Some(val) = args.get(i + 1).and_then(|s| s.parse().ok()) {
                    max_tokens = val;
                    i += 2;
                    continue;
                }
            }
            "--ctx" | "-c" => {
                if let Some(val) = args.get(i + 1).and_then(|s| s.parse().ok()) {
                    ctx_len = val;
                    i += 2;
                    continue;
                }
            }
            "--threads" | "-t" => {
                if let Some(val) = args.get(i + 1).and_then(|s| s.parse().ok()) {
                    threads = val;
                    i += 2;
                    continue;
                }
            }
            "--temp" => {
                if let Some(val) = args.get(i + 1).and_then(|s| s.parse().ok()) {
                    sampling.temperature = val;
                    i += 2;
                    continue;
                }
            }
            "--top-k" => {
                if let Some(val) = args.get(i + 1).and_then(|s| s.parse().ok()) {
                    sampling.top_k = val;
                    i += 2;
                    continue;
                }
            }
            "--top-p" => {
                if let Some(val) = args.get(i + 1).and_then(|s| s.parse().ok()) {
                    sampling.top_p = val;
                    i += 2;
                    continue;
                }
            }
            "--seed" => {
                if let Some(val) = args.get(i + 1).and_then(|s| s.parse().ok()) {
                    sampling.seed = val;
                    i += 2;
                    continue;
                }
            }
            "--graph" => {
                use_graph = true;
            }
            "--no-graph" => {
                use_graph = false;
            }
            "--no-dot4" => {
                use_dot4 = false;
            }
            _ => {}
        }
        i += 1;
    }

    let load_start = Instant::now();
    let gguf = match GgufFile::open(path) {
        Ok(f) => f,
        Err(err) => {
            eprintln!("radian run: failed to open '{path}': {err}");
            return ExitCode::FAILURE;
        }
    };
    let tokenizer = match BpeTokenizer::from_gguf(&gguf) {
        Ok(t) => t,
        Err(err) => {
            eprintln!("radian run: tokenizer error: {err}");
            return ExitCode::FAILURE;
        }
    };
    let opts = RunnerOptions {
        backend,
        device_id,
        ctx_len,
        threads,
        use_graph,
        use_dot4,
    };
    let loaded = match Runner::load(path, &gguf, opts) {
        Ok(loaded) => loaded,
        Err(err) => {
            eprintln!("radian run: {err}");
            return ExitCode::FAILURE;
        }
    };
    let mut runner = loaded.runner;
    let backend_desc = loaded.backend_desc;
    let arch_name = loaded.arch_name;
    let effective_ctx = loaded.effective_ctx;
    let load_secs = load_start.elapsed().as_secs_f64();

    let mut sampler = Sampler::new(sampling);
    let prompt_tokens = tokenizer.encode(&prompt, true);
    if prompt_tokens.is_empty() {
        eprintln!("radian run: prompt produced 0 tokens");
        return ExitCode::FAILURE;
    }

    eprintln!(
        "Loaded {} ({arch_name}) in {:.2}s | {backend_desc}",
        gguf.model_name().unwrap_or(path),
        load_secs
    );

    let pp_start = Instant::now();
    let mut next_token = match runner.prefill_tokens(&prompt_tokens, 0) {
        Ok(logits) => sampler.sample(logits),
        Err(err) => {
            eprintln!("\nradian run: prefill failed: {err}");
            return ExitCode::FAILURE;
        }
    };
    let pp_secs = pp_start.elapsed().as_secs_f64();

    print!("{prompt}");
    let _ = io::stdout().flush();

    let tg_start = Instant::now();
    let mut generated_ids: Vec<u32> = Vec::with_capacity(max_tokens);
    let mut prev_decoded = String::new();

    for step in 0..max_tokens {
        let pos = prompt_tokens.len() + step;
        if pos >= effective_ctx {
            break;
        }
        if Some(next_token) == tokenizer.eos_id {
            break;
        }

        generated_ids.push(next_token);
        let full_decoded = tokenizer.decode(&generated_ids);
        if let Some(delta) = full_decoded.strip_prefix(&prev_decoded) {
            print!("{delta}");
            let _ = io::stdout().flush();
        }
        prev_decoded = full_decoded;

        match runner.forward_token(next_token, pos) {
            Ok(logits) => next_token = sampler.sample(logits),
            Err(err) => {
                eprintln!("\nradian run: decode failed at pos {pos}: {err}");
                return ExitCode::FAILURE;
            }
        }
    }
    let tg_secs = tg_start.elapsed().as_secs_f64();

    println!();
    let pp_tps = if pp_secs > 0.0 {
        prompt_tokens.len() as f64 / pp_secs
    } else {
        0.0
    };
    let tg_tps = if tg_secs > 0.0 {
        generated_ids.len() as f64 / tg_secs
    } else {
        0.0
    };
    eprintln!(
        "\nStats: prefill {} tok in {:.2}s ({:.2} tok/s) | decode {} tok in {:.2}s ({:.2} tok/s)",
        prompt_tokens.len(),
        pp_secs,
        pp_tps,
        generated_ids.len(),
        tg_secs,
        tg_tps
    );
    ExitCode::SUCCESS
}

fn run_bench(args: &[String]) -> ExitCode {
    let Some(path) = args.first() else {
        eprintln!(
            "usage: radian bench <model.gguf> [--backend auto|hip|vulkan|cpu] [--device 0] [--pp 32] [--tg 16] [--ctx 2048] [--graph|--no-graph] [--no-dot4]"
        );
        return ExitCode::from(2);
    };

    let mut pp_tokens: usize = 32;
    let mut tg_tokens: usize = 16;
    let mut ctx_len: usize = 2048;
    let mut threads = default_threads();
    let mut backend = CliBackend::Auto;
    let mut device_id: usize = 0;
    let mut use_graph = true;
    let mut use_dot4 = true;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--backend" | "-b" => {
                if let Some(val) = args.get(i + 1).and_then(|s| CliBackend::parse(s)) {
                    backend = val;
                    i += 2;
                    continue;
                }
            }
            "--device" | "-d" => {
                if let Some(val) = args.get(i + 1).and_then(|s| s.parse().ok()) {
                    device_id = val;
                    i += 2;
                    continue;
                }
            }
            "--pp" => {
                if let Some(val) = args.get(i + 1).and_then(|s| s.parse().ok()) {
                    pp_tokens = val;
                    i += 2;
                    continue;
                }
            }
            "--tg" => {
                if let Some(val) = args.get(i + 1).and_then(|s| s.parse().ok()) {
                    tg_tokens = val;
                    i += 2;
                    continue;
                }
            }
            "--ctx" | "-c" => {
                if let Some(val) = args.get(i + 1).and_then(|s| s.parse().ok()) {
                    ctx_len = val;
                    i += 2;
                    continue;
                }
            }
            "--threads" | "-t" => {
                if let Some(val) = args.get(i + 1).and_then(|s| s.parse().ok()) {
                    threads = val;
                    i += 2;
                    continue;
                }
            }
            "--graph" => {
                use_graph = true;
            }
            "--no-graph" => {
                use_graph = false;
            }
            "--no-dot4" => {
                use_dot4 = false;
            }
            _ => {}
        }
        i += 1;
    }

    let gguf = match GgufFile::open(path) {
        Ok(f) => f,
        Err(err) => {
            eprintln!("radian bench: failed to open '{path}': {err}");
            return ExitCode::FAILURE;
        }
    };
    let opts = RunnerOptions {
        backend,
        device_id,
        ctx_len: ctx_len.max(pp_tokens + tg_tokens + 1),
        threads,
        use_graph,
        use_dot4,
    };
    let loaded = match Runner::load(path, &gguf, opts) {
        Ok(loaded) => loaded,
        Err(err) => {
            eprintln!("radian bench: {err}");
            return ExitCode::FAILURE;
        }
    };
    let mut runner = loaded.runner;
    let backend_desc = loaded.backend_desc;
    let arch_name = loaded.arch_name;
    let vocab_size = loaded.vocab_size;

    let mut sampler = Sampler::new(SamplingConfig::default());
    let weight_gib = runner.weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);

    let pp_start = Instant::now();
    let mut next_tok = 1_u32;
    if pp_tokens > 0 {
        let prompt_tokens: Vec<u32> = (0..pp_tokens)
            .map(|pos| ((pos % vocab_size) as u32).max(1))
            .collect();
        match runner.prefill_tokens(&prompt_tokens, 0) {
            Ok(logits) => next_tok = sampler.sample(logits),
            Err(err) => {
                eprintln!("radian bench: pp failed: {err}");
                return ExitCode::FAILURE;
            }
        }
    }
    let pp_secs = pp_start.elapsed().as_secs_f64();

    let tg_start = Instant::now();
    for step in 0..tg_tokens {
        let pos = pp_tokens + step;
        match runner.forward_token(next_tok, pos) {
            Ok(logits) => next_tok = sampler.sample(logits),
            Err(err) => {
                eprintln!("radian bench: tg failed: {err}");
                return ExitCode::FAILURE;
            }
        }
    }
    let tg_secs = tg_start.elapsed().as_secs_f64();

    let pp_tps = if pp_secs > 0.0 {
        pp_tokens as f64 / pp_secs
    } else {
        0.0
    };
    let tg_tps = if tg_secs > 0.0 {
        tg_tokens as f64 / tg_secs
    } else {
        0.0
    };
    let eff_bw = tg_tps * weight_gib;

    println!("Radian Benchmark (v{VERSION})");
    println!("Target: {backend_desc}");
    println!(
        "Model : {} ({arch_name}, {})",
        gguf.model_name().unwrap_or(path),
        format_bytes(runner.weight_bytes() as u64)
    );
    println!("  pp{pp_tokens:<4}: {pp_tps:.2} tok/s ({pp_secs:.2}s)");
    println!("  tg{tg_tokens:<4}: {tg_tps:.2} tok/s ({tg_secs:.2}s, ~{eff_bw:.2} GiB/s weight BW)");
    ExitCode::SUCCESS
}

fn yes_no(flag: bool) -> &'static str {
    if flag {
        "yes"
    } else {
        "no"
    }
}

fn print_help() {
    println!(
        "radian {VERSION} - AMD-specialized LLM inference engine

USAGE:
    radian <COMMAND> [OPTIONS]

COMMANDS:
    probe [--json]                 Inspect host runtimes, toolchains, and AMD GPU tiers
    inspect <model.gguf> [OPTS]    Inspect GGUF architecture, Spine/Expert footprint, and tokenizer
    run <model.gguf> [OPTS]        Run Dense/MoE/Hybrid DeltaNet/MLA inference (--backend auto|hip|vulkan|cpu)
    bench <model.gguf> [OPTS]      Benchmark prefill/decode (--backend auto|hip|vulkan|cpu --graph|--no-graph --no-dot4)
    parity [OPTS]                  Verify HIP or Vulkan kernels vs CPU (--backend hip|vulkan --device N)
    verify-shaders                 Compile & validate Vulkan Tier 1-3 GLSL shaders via glslc
    pack                           Convert GGUF to 4KB-aligned .strx expert pack (Phase 3)
    serve                          Start OpenAI-compatible HTTP server (Phase 4)
    help                           Show this help message"
    );
}
