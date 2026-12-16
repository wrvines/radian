use std::env;
use std::process::ExitCode;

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
        Some("run" | "bench") => {
            eprintln!("radian: scheduled for Phase 1 (see docs/architecture.md)");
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
    probe [--json]    Inspect host runtimes and AMD GPU tiers (RDNA 1-4, Vega, GCN 4)
    run               Run local inference on a GGUF or .strx model (Phase 1)
    bench             Benchmark prefill/decode throughput and cache hit rates (Phase 1)
    pack              Convert GGUF to 4KB-aligned .strx expert pack (Phase 3)
    serve             Start OpenAI-compatible HTTP server (Phase 4)
    help              Show this help message"
    );
}
