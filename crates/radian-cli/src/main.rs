use std::env;
use std::io::{self, Write};
use std::process::ExitCode;
use std::time::Instant;

use radian_formats::{BpeTokenizer, GgufFile};
use radian_hal::probe::{format_bytes, probe_system, probe_to_json};
use radian_models::{DenseModel, DenseState, Sampler, SamplingConfig};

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
        Some("run") => run_infer(&args[1..]),
        Some("bench") => run_bench(&args[1..]),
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

fn run_infer(args: &[String]) -> ExitCode {
    let Some(path) = args.first() else {
        eprintln!(
            "usage: radian run <model.gguf> --prompt \"text\" [--max-tokens 64] [--temp 0.0] [--ctx 2048] [--threads N]"
        );
        return ExitCode::from(2);
    };

    let mut prompt = String::from("Hello");
    let mut max_tokens: usize = 64;
    let mut ctx_len: usize = 2048;
    let mut threads = default_threads();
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
    let model = match DenseModel::load_gguf(path, &gguf) {
        Ok(m) => m,
        Err(err) => {
            eprintln!("radian run: model load error: {err}");
            return ExitCode::FAILURE;
        }
    };
    let load_secs = load_start.elapsed().as_secs_f64();

    let effective_ctx = ctx_len.min(model.config.max_context_len.max(1));
    let mut state = DenseState::new(&model.config, effective_ctx);
    let mut sampler = Sampler::new(sampling);

    let prompt_tokens = tokenizer.encode(&prompt, true);
    if prompt_tokens.is_empty() {
        eprintln!("radian run: prompt produced 0 tokens");
        return ExitCode::FAILURE;
    }

    eprintln!(
        "Loaded {} ({}, {}) in {:.2}s | CPU backend ({threads} threads, ctx={effective_ctx})",
        gguf.model_name().unwrap_or(path),
        model.arch_name,
        format_bytes(model.weight_bytes() as u64),
        load_secs
    );

    let pp_start = Instant::now();
    let mut next_token = 0_u32;
    for (pos, &tok) in prompt_tokens.iter().enumerate() {
        match model.forward_token(&mut state, tok, pos, threads) {
            Ok(logits) => {
                if pos + 1 == prompt_tokens.len() {
                    next_token = sampler.sample(logits);
                }
            }
            Err(err) => {
                eprintln!("\nradian run: prefill failed at pos {pos}: {err}");
                return ExitCode::FAILURE;
            }
        }
    }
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

        match model.forward_token(&mut state, next_token, pos, threads) {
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
            "usage: radian bench <model.gguf> [--pp 32] [--tg 16] [--ctx 2048] [--threads N]"
        );
        return ExitCode::from(2);
    };

    let mut pp_tokens: usize = 32;
    let mut tg_tokens: usize = 16;
    let mut ctx_len: usize = 2048;
    let mut threads = default_threads();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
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
    let model = match DenseModel::load_gguf(path, &gguf) {
        Ok(m) => m,
        Err(err) => {
            eprintln!("radian bench: model load error: {err}");
            return ExitCode::FAILURE;
        }
    };

    let effective_ctx = ctx_len
        .max(pp_tokens + tg_tokens + 1)
        .min(model.config.max_context_len.max(1));
    let mut state = DenseState::new(&model.config, effective_ctx);
    let mut sampler = Sampler::new(SamplingConfig::default());
    let weight_gib = model.weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);

    let pp_start = Instant::now();
    let mut next_tok = 1_u32;
    for pos in 0..pp_tokens {
        let tok = ((pos % model.config.vocab_size.max(2)) as u32).max(1);
        match model.forward_token(&mut state, tok, pos, threads) {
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
        match model.forward_token(&mut state, next_tok, pos, threads) {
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

    println!("Radian Benchmark (v{VERSION}, CPU {threads} threads)");
    println!(
        "Model : {} ({}, {})",
        gguf.model_name().unwrap_or(path),
        model.arch_name,
        format_bytes(model.weight_bytes() as u64)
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
    run <model.gguf> [OPTS]        Run local inference on a Dense GGUF model (CPU reference; GPU in Phase 1C)
    bench <model.gguf> [OPTS]      Benchmark prefill/decode throughput and effective weight bandwidth
    pack                           Convert GGUF to 4KB-aligned .strx expert pack (Phase 3)
    serve                          Start OpenAI-compatible HTTP server (Phase 4)
    help                           Show this help message"
    );
}
