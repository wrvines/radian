use std::env;
use std::process::ExitCode;

use radian_formats::{BpeTokenizer, GgufFile};
use radian_hal::probe::{format_bytes, probe_system, probe_to_json};

const VERSION: &str = env!("CARGO_PKG_VERSION");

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
        Some("run" | "bench") => {
            eprintln!("radian: scheduled for Phase 1B (see docs/architecture.md)");
            ExitCode::from(2)
        }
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
        if let Some(card) = &dev.drm_card {
            println!("      DRM Node   : /dev/dri/{card}");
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
            println!(
                "Layers       : {} total ({} GatedDeltaNet, {} KV Attention)",
                cfg.num_layers,
                cfg.num_deltanet_layers(),
                cfg.num_kv_attention_layers()
            );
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
    run                            Run local inference on a GGUF or .strx model (Phase 1B)
    bench                          Benchmark prefill/decode throughput and cache hit rates (Phase 1B)
    pack                           Convert GGUF to 4KB-aligned .strx expert pack (Phase 3)
    serve                          Start OpenAI-compatible HTTP server (Phase 4)
    help                           Show this help message"
    );
}
