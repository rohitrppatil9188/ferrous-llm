#![allow(dead_code)]
mod cuda;
mod deepseek;
mod dflash2;
#[cfg(unix)]
mod direct_io_unix;
mod gguf;
mod gpu_ops;
mod iq_tables;
mod model;
mod profiler;
mod quant;
mod qwen35;
mod qwen35moe;
mod qwen4;
mod sampler;
mod spec;
mod tiered;
mod tokenizer;

#[cfg(test)]
mod tests;

use std::io::{self, BufRead, Write};
use std::sync::Arc;

use cuda::CudaContext;
use gguf::GgufFile;
use gpu_ops::GpuKernels;
use model::{LlmModel, LoadOptions};
use profiler::{HW_NVME_QD8_GBS, HW_RAM_BW_GBS, HW_VRAM_BW_GBS, RunStats};
use sampler::{Sampler, SamplerConfig};
use spec::{SpecMode, generate, generate_incremental};
use tokenizer::Tokenizer;

/// Incremental UTF-8 live token streamer (zero garbled multi-byte emojis/punctuation!)
struct StreamPrinter {
    pending: Vec<u8>,
}

impl StreamPrinter {
    fn new() -> Self {
        Self { pending: Vec::new() }
    }

    fn push_token(&mut self, tok: u32, tokenizer: &Tokenizer) {
        if tokenizer.is_stop(tok) {
            return;
        }
        let bytes = tokenizer.decode_token_bytes(tok);
        if bytes.is_empty() {
            return;
        }
        self.pending.extend_from_slice(&bytes);
        let mut stdout = io::stdout();
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let _ = stdout.write_all(s.as_bytes());
                let _ = stdout.flush();
                self.pending.clear();
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    let _ = stdout.write_all(&self.pending[..valid]);
                    let _ = stdout.flush();
                    self.pending.drain(..valid);
                }
                if e.error_len().is_some() {
                    // Invalid byte sequence: flush lossily so stream never stalls
                    let s = String::from_utf8_lossy(&self.pending).into_owned();
                    let _ = stdout.write_all(s.as_bytes());
                    let _ = stdout.flush();
                    self.pending.clear();
                }
            }
        }
    }

    fn finish(&mut self) {
        let mut stdout = io::stdout();
        if !self.pending.is_empty() {
            let s = String::from_utf8_lossy(&self.pending).into_owned();
            let _ = stdout.write_all(s.as_bytes());
            self.pending.clear();
        }
        let _ = writeln!(stdout);
        let _ = stdout.flush();
    }
}

fn print_usage() {
    eprintln!(
        r#"ferrous-llm — From-scratch Rust + sm_86 CUDA + AVX2/AVX-512 LLM & MoE Inference Engine

USAGE:
  ferrous-llm chat    --model <file.gguf> [OPTIONS]   # Interactive live-streaming chat!
  ferrous-llm run     --model <file.gguf> [OPTIONS]
  ferrous-llm bench   --model <file.gguf> [OPTIONS]
  ferrous-llm profile --model <file.gguf> [OPTIONS]
  ferrous-llm info    --model <file.gguf>
  ferrous-llm tokenize --model <file.gguf> --prompt <TEXT> [--chat] [--think|--no-think] [--no-bos]
  ferrous-llm logits  --model <file.gguf> (--tokens <CSV> | --prompt <TEXT>) [OPTIONS]

OPTIONS:
  --model <PATH>        Path to GGUF v2/v3 model file
  --prompt <TEXT>       Input prompt text
  --chat                Wrap prompt in architecture chat template
  --max-tokens <N>      Tokens to generate (default: 128)
  --ctx <N>             Max context / KV cache length (default: 2048)
  --temp <F>            Sampling temperature (0.0 = greedy, default: 0.0)
  --top-k <N>           Top-K sampling (default: 40)
  --top-p <F>           Top-P nucleus sampling (default: 0.9)
  --repeat-penalty <F>  Repetition penalty (default: 1.0)
  --seed <N>            PRNG seed (default: 42)
  --vram-mb <N>         Explicit VRAM budget in MiB (0 = auto)
  --ram-mb <N>          Explicit RAM expert cache budget in MiB (0 = auto)
  --threads <N>         CPU worker threads for RAM experts (0 = auto)
  --spec <MODE>         Speculative decoding: none | ngram | draft | mtp | dflash2
  --draft-model <PATH>  Small GGUF draft model for `--spec draft` or `--spec dflash2`
  --ple <PATH>          Optional Split-2 PLE Engram GGUF for Qwen4-35B-A3B (auto-detected if omitted)
  --spec-k <N>          Draft lookahead tokens K (default: 4)
  --runs <N>            Number of timed runs for `bench` (default: 2)
  --think / --no-think  Enable or suppress <think> reasoning block (when supported)
  --no-preload          Disable startup MoE cache pre-warming (for cold-start A/B tests)
  --cpu-only            Force tiered CPU/NVMe path for dense layers (testing)
"#
    );
}

struct CliArgs {
    cmd: String,
    model: String,
    prompt: String,
    system: Option<String>,
    tokens_csv: Option<String>,
    prompts_file: Option<String>,
    multi_turn_file: Option<String>,
    no_bos: bool,
    max_batch: usize,
    chat: bool,
    max_tokens: usize,
    ctx: usize,
    temp: f32,
    top_k: usize,
    top_p: f32,
    repeat_penalty: f32,
    seed: u64,
    vram_mb: usize,
    ram_mb: usize,
    threads: usize,
    spec: String,
    draft_model: Option<String>,
    ple_path: Option<String>,
    spec_k: usize,
    runs: usize,
    cpu_only: bool,
    think: Option<bool>,
    preload: bool,
}

fn parse_args() -> Result<CliArgs, String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        print_usage();
        return Err("Missing subcommand".into());
    }
    let cmd = args[1].clone();
    if cmd == "-h" || cmd == "--help" {
        print_usage();
        std::process::exit(0);
    }

    let is_chat_cmd = cmd == "chat";
    let mut cli = CliArgs {
        cmd,
        model: String::new(),
        prompt: "Explain in 3 concise sentences how Mixture-of-Experts language models achieve fast inference.".to_string(),
        system: None,
        tokens_csv: None,
        prompts_file: None,
        multi_turn_file: None,
        no_bos: false,
        max_batch: 0,
        chat: is_chat_cmd,
        max_tokens: if is_chat_cmd { 512 } else { 128 },
        ctx: 2048,
        temp: if is_chat_cmd { 0.7 } else { 0.0 },
        top_k: 40,
        top_p: 0.9,
        repeat_penalty: if is_chat_cmd { 1.08 } else { 1.0 },
        seed: 42,
        vram_mb: 0,
        ram_mb: 0,
        threads: 0,
        spec: "none".to_string(),
        draft_model: None,
        ple_path: None,
        spec_k: 4,
        runs: 2,
        cpu_only: false,
        think: None,
        preload: true,
    };

    let mut temp_explicit = false;
    let mut rep_explicit = false;
    let mut i = 2;
    while i < args.len() {
        let flag = args[i].as_str();
        let next = |idx: usize| -> Result<String, String> {
            args.get(idx + 1)
                .cloned()
                .ok_or_else(|| format!("Missing value for {flag}"))
        };
        match flag {
            "--model" | "-m" => { cli.model = next(i)?; i += 2; }
            "--prompt" | "-p" => { cli.prompt = next(i)?; i += 2; }
            "--system" | "-sys" => { cli.system = Some(next(i)?); i += 2; }
            "--tokens" => { cli.tokens_csv = Some(next(i)?); i += 2; }
            "--prompts-file" => { cli.prompts_file = Some(next(i)?); i += 2; }
            "--multi-turn-file" => { cli.multi_turn_file = Some(next(i)?); i += 2; }
            "--no-bos" => { cli.no_bos = true; i += 1; }
            "--max-batch" => { cli.max_batch = next(i)?.parse().map_err(|_| "bad --max-batch")?; i += 2; }
            "--chat" => { cli.chat = true; i += 1; }
            "--max-tokens" | "-n" => { cli.max_tokens = next(i)?.parse().map_err(|_| "bad --max-tokens")?; i += 2; }
            "--ctx" | "-c" => { cli.ctx = next(i)?.parse().map_err(|_| "bad --ctx")?; i += 2; }
            "--temp" => { cli.temp = next(i)?.parse().map_err(|_| "bad --temp")?; temp_explicit = true; i += 2; }
            "--top-k" => { cli.top_k = next(i)?.parse().map_err(|_| "bad --top-k")?; i += 2; }
            "--top-p" => { cli.top_p = next(i)?.parse().map_err(|_| "bad --top-p")?; i += 2; }
            "--repeat-penalty" => { cli.repeat_penalty = next(i)?.parse().map_err(|_| "bad --repeat-penalty")?; rep_explicit = true; i += 2; }
            "--seed" => { cli.seed = next(i)?.parse().map_err(|_| "bad --seed")?; i += 2; }
            "--vram-mb" => { cli.vram_mb = next(i)?.parse().map_err(|_| "bad --vram-mb")?; i += 2; }
            "--ram-mb" => { cli.ram_mb = next(i)?.parse().map_err(|_| "bad --ram-mb")?; i += 2; }
            "--threads" | "-t" => { cli.threads = next(i)?.parse().map_err(|_| "bad --threads")?; i += 2; }
            "--spec" => { cli.spec = next(i)?; i += 2; }
            "--draft-model" | "--draft" => { cli.draft_model = Some(next(i)?); i += 2; }
            "--ple" => { cli.ple_path = Some(next(i)?); i += 2; }
            "--spec-k" => { cli.spec_k = next(i)?.parse().map_err(|_| "bad --spec-k")?; i += 2; }
            "--runs" => { cli.runs = next(i)?.parse().map_err(|_| "bad --runs")?; i += 2; }
            "--cpu-only" => { cli.cpu_only = true; i += 1; }
            "--think" => { cli.think = Some(true); i += 1; }
            "--no-think" => { cli.think = Some(false); i += 1; }
            "--no-preload" => { cli.preload = false; i += 1; }
            other => return Err(format!("Unknown argument: {other}")),
        }
    }

    if cli.model.is_empty() {
        return Err("Missing required --model <file.gguf>".into());
    }
    // Speculative decoding (MTP / DFlash2 / N-Gram) verifies greedy argmax drafts on GPU (16 B D2H vs 4 MB logits!).
    // In `chat` mode, default to fast greedy sampling when `--spec` is active unless user explicitly passed `--temp`.
    if is_chat_cmd && cli.spec != "none" && !temp_explicit {
        cli.temp = 0.0;
        if !rep_explicit {
            cli.repeat_penalty = 1.0;
        }
    }
    Ok(cli)
}

fn cmd_info(model_path: &str) -> Result<(), String> {
    let g = GgufFile::open(model_path)?;
    let total_tensor_bytes: usize = g.tensors.values().map(|t| t.nbytes).sum();
    let mut by_type = std::collections::BTreeMap::<&str, (usize, usize)>::new();
    for t in g.tensors.values() {
        let e = by_type.entry(t.ggml_type.name()).or_default();
        e.0 += 1;
        e.1 += t.nbytes;
    }
    println!("GGUF File    : {}", model_path);
    println!("Version      : v{} | Arch: {} | Tensors: {} | File: {:.2} GB", g.version, g.arch(), g.tensors.len(), g.mmap.len() as f64 / 1e9);
    println!("Tensor Data  : {:.2} GB (alignment={})", total_tensor_bytes as f64 / 1e9, g.alignment);
    println!("Quant Types  :");
    for (k, (cnt, bytes)) in by_type {
        println!("  {:8}: {:4} tensors ({:7.2} MiB)", k, cnt, bytes as f64 / 1048576.0);
    }
    println!("Hardware Ceilings (measured):");
    println!("  Tier 0 VRAM : {:.2} GB/s | Tier 1 RAM : {:.2} GB/s | Tier 2 NVMe QD=8 : {:.2} GB/s", HW_VRAM_BW_GBS, HW_RAM_BW_GBS, HW_NVME_QD8_GBS);
    Ok(())
}

fn parse_tokens_csv(csv: &str) -> Result<Vec<u32>, String> {
    csv.split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<u32>().map_err(|_| format!("Invalid token id: {s}")))
        .collect()
}

fn load_prompt_lines(path: &str) -> Result<Vec<String>, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("Failed to read {path}: {e}"))?;
    let lines: Vec<String> = raw
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| l.replace("\\n", "\n"))
        .collect();
    if lines.is_empty() {
        return Err(format!("No prompts found in {path}"));
    }
    Ok(lines)
}

fn print_top_logits(logits: &[f32], tokenizer: &Tokenizer, top_n: usize) {
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        if v.is_finite() && v > max_v {
            max_v = v;
        }
    }
    let mut sum_exp = 0.0f64;
    for &v in logits {
        if v.is_finite() {
            sum_exp += ((v - max_v) as f64).exp();
        }
    }
    let log_z = max_v as f64 + sum_exp.ln();
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(top_n + 1);
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        if top.len() < top_n || v > top.last().unwrap().1 {
            top.push((i as u32, v));
            top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            if top.len() > top_n {
                top.truncate(top_n);
            }
        }
    }
    for (rank, (id, logit)) in top.into_iter().enumerate() {
        let logp = logit as f64 - log_z;
        let prob = logp.exp();
        let raw_tok = tokenizer.vocab.get(id as usize).map(|s| s.as_str()).unwrap_or("");
        let decoded = String::from_utf8_lossy(&tokenizer.decode_token_bytes(id)).into_owned();
        println!(
            "#{:<2} id={:<6} logit={:9.4} logprob={:9.5} prob={:.6} piece={:?} decoded={:?}",
            rank + 1, id, logit, logp, prob, raw_tok, decoded
        );
    }
}

fn cmd_tokenize(cli: &CliArgs) -> Result<(), String> {
    let g = GgufFile::open(&cli.model)?;
    let tok = Tokenizer::from_gguf(&g)?;
    let formatted = if cli.chat {
        tok.format_chat_ex(&cli.prompt, cli.system.as_deref(), cli.think)
    } else {
        cli.prompt.clone()
    };
    let add_bos_ov = if cli.no_bos { Some(false) } else { None };
    let ids = tok.encode(&formatted, add_bos_ov);
    let id_str: Vec<String> = ids.iter().map(|x| x.to_string()).collect();
    println!("[{}]", id_str.join(", "));
    Ok(())
}

fn run_main() -> Result<(), String> {
    let cli = parse_args()?;
    if cli.cmd == "info" {
        return cmd_info(&cli.model);
    }
    if cli.cmd == "tokenize" {
        return cmd_tokenize(&cli);
    }

    let cuda = Arc::new(CudaContext::new(0)?);
    let kernels = Arc::new(GpuKernels::load(&cuda)?);

    let spec_mode = match cli.spec.as_str() {
        "none" => SpecMode::None,
        "ngram" => SpecMode::Ngram { n: 3, k: cli.spec_k },
        "mtp" => SpecMode::Mtp { k: cli.spec_k },
        "dflash2" => {
            if cli.draft_model.is_none() {
                return Err("--spec dflash2 requires --draft-model <dflash2.gguf>".into());
            }
            SpecMode::DFlash2 { k: cli.spec_k }
        }
        "draft" => {
            if cli.draft_model.is_none() {
                return Err("--spec draft requires --draft-model <path>".into());
            }
            SpecMode::Draft { k: cli.spec_k }
        }
        other => return Err(format!("Unknown --spec mode: {other} (expected none|ngram|draft|mtp|dflash2)")),
    };

    // Detect mmproj/vision projectors and dedicated architectures (`deepseek2`, `qwen35`, `qwen4exp`) early!
    let peek_arch = {
        let g = GgufFile::open(&cli.model)?;
        let arch_str = g.arch().to_string();
        if g.get_str("general.type") == Some("mmproj") || arch_str == "clip" {
            return Err(format!(
                "Unsupported GGUF: '{}' is a vision/multimodal projector (general.architecture = '{}', general.type = '{}'). \
                 Multimodal vision projectors (mmproj/CLIP/SigLIP) require a separate vision encoder pipeline and are planned for a dedicated milestone; \
                 please load the companion text language model GGUF instead.",
                g.path.file_name().unwrap_or_default().to_string_lossy(),
                arch_str,
                g.get_str("general.type").unwrap_or("unknown")
            ));
        }
        arch_str
    };

    // Detect DeepSeek-V2 / V3 / R1 / Moonlight (`deepseek2`) MLA + MoE architecture early!
    if peek_arch == "deepseek2" {
        let t_opts = LoadOptions {
            max_ctx: cli.ctx,
            vram_budget_mb: cli.vram_mb,
            ram_cache_mb: cli.ram_mb,
            cpu_threads: cli.threads,
            max_batch: if cli.max_batch > 0 { cli.max_batch } else { 8 },
            decode_batch: if matches!(spec_mode, SpecMode::None) { 1 } else { cli.spec_k + 1 },
            force_cpu_only: cli.cpu_only,
            preload: cli.preload,
        };
        let mut ds = deepseek::DeepSeekModel::load(&cli.model, Arc::clone(&cuda), Arc::clone(&kernels), &t_opts)?;
        let prompt_tokens = if let Some(ref csv) = cli.tokens_csv {
            parse_tokens_csv(csv)?
        } else {
            let formatted = if cli.chat {
                ds.tokenizer.format_chat_ex(&cli.prompt, cli.system.as_deref(), cli.think)
            } else {
                cli.prompt.clone()
            };
            ds.tokenizer.encode(&formatted, if cli.no_bos { Some(false) } else { None })
        };
        let sampler_cfg = SamplerConfig {
            temperature: cli.temp,
            top_k: cli.top_k,
            top_p: cli.top_p,
            repeat_penalty: cli.repeat_penalty,
            repeat_last_n: 64,
            seed: cli.seed,
        };
        match cli.cmd.as_str() {
            "logits" => {
                if prompt_tokens.is_empty() {
                    return Err("Empty prompt for logits subcommand".into());
                }
                ds.reset_cache()?;
                let mut stats = RunStats::default();
                let max_b = if cli.max_batch > 0 { cli.max_batch } else { 8 };
                let mut idx = 0usize;
                while idx < prompt_tokens.len() {
                    let end = (idx + max_b).min(prompt_tokens.len());
                    ds.forward_tokens(&prompt_tokens[idx..end], &mut stats)?;
                    idx = end;
                }
                let logits: Vec<f32> = ds.logits_row_mut().to_vec();
                print_top_logits(&logits, &ds.tokenizer, 10);
                return Ok(());
            }
            "run" => {
                let mut sampler = Sampler::new(sampler_cfg);
                let mut printer = StreamPrinter::new();
                let (_toks, stats) = ds.generate(&prompt_tokens, cli.max_tokens, &mut sampler, |tok, tkr| {
                    printer.push_token(tok, tkr);
                })?;
                printer.finish();
                stats.print_summary(false);
                return Ok(());
            }
            "profile" => {
                let mut sampler = Sampler::new(sampler_cfg);
                let (toks, stats) = ds.generate(&prompt_tokens, cli.max_tokens, &mut sampler, |_, _| {})?;
                println!("{}", ds.tokenizer.decode(&toks));
                stats.print_summary(true);
                return Ok(());
            }
            "bench" => {
                if let Some(ref pf) = cli.prompts_file {
                    let prompts = load_prompt_lines(pf)?;
                    let mut sum_tps = 0.0f64;
                    let mut sum_steady = 0.0f64;
                    let mut sum_ttft = 0.0f64;
                    let mut peak_vram = 0usize;
                    let mut peak_ram = 0usize;
                    for (idx, p) in prompts.iter().enumerate() {
                        let formatted = if cli.chat {
                            ds.tokenizer.format_chat_ex(p, cli.system.as_deref(), cli.think)
                        } else {
                            p.clone()
                        };
                        let toks_in = ds.tokenizer.encode(&formatted, if cli.no_bos { Some(false) } else { None });
                        let mut sampler = Sampler::new(sampler_cfg.clone());
                        let (toks_out, stats) = ds.generate(&toks_in, cli.max_tokens, &mut sampler, |_, _| {})?;
                        let dec = ds.tokenizer.decode(&toks_out);
                        sum_tps += stats.decode_tps();
                        sum_steady += stats.steady_tps();
                        sum_ttft += stats.ttft_ms;
                        peak_vram = peak_vram.max(stats.peak_vram_bytes);
                        peak_ram = peak_ram.max(stats.peak_ram_bytes);
                        eprintln!(
                            "[prompt {}/{}] in={} out={} | TTFT={:.1}ms ({:.1} T/s) | dec={:.2} T/s (steady={:.2}) | VRAM={:.1}% RAM={:.1}% NVMe={:.1}% | peakV={:.0}MiB peakR={:.0}MiB",
                            idx + 1, prompts.len(), stats.prompt_tokens, toks_out.len(),
                            stats.ttft_ms, stats.prompt_tps(), stats.decode_tps(), stats.steady_tps(),
                            stats.vram_hit_rate(), stats.ram_hit_rate(), stats.nvme_miss_rate(),
                            stats.peak_vram_bytes as f64 / 1048576.0, stats.peak_ram_bytes as f64 / 1048576.0,
                        );
                        println!("<<<PROMPT_{}>>>\n{}\n<<<END_PROMPT_{}>>>", idx + 1, dec, idx + 1);
                    }
                    let n = prompts.len() as f64;
                    eprintln!(
                        "Diverse Multi-Prompt Summary ({} prompts): avg_TTFT={:.1}ms | avg_dec={:.2} T/s | avg_steady={:.2} T/s | peak_VRAM={:.0} MiB | peak_RAM={:.0} MiB",
                        prompts.len(), sum_ttft / n, sum_tps / n, sum_steady / n,
                        peak_vram as f64 / 1048576.0, peak_ram as f64 / 1048576.0,
                    );
                    return Ok(());
                }
                let runs = cli.runs.max(1);
                let mut sum_tps = 0.0f64;
                let mut best_tps = 0.0f64;
                let mut sample_out = String::new();
                for r in 0..runs {
                    let mut sampler = Sampler::new(sampler_cfg.clone());
                    let (toks, stats) = ds.generate(&prompt_tokens, cli.max_tokens, &mut sampler, |_, _| {})?;
                    let tps = stats.decode_tps();
                    if tps > best_tps { best_tps = tps; }
                    sum_tps += tps;
                    eprintln!(
                        "[bench run {}/{}] TTFT: {:.0} ms | decode: {:.2} T/s | VRAM: {:.1}% | RAM: {:.1}% | NVMe: {:.1}%",
                        r + 1, runs, stats.ttft_ms, tps,
                        stats.vram_hit_rate(), stats.ram_hit_rate(), stats.nvme_miss_rate(),
                    );
                    if r == runs - 1 { sample_out = ds.tokenizer.decode(&toks); }
                }
                println!("\n--- Sample Output ---\n{sample_out}\n---------------------");
                eprintln!("Bench Summary ({runs} runs): avg={:.2} T/s | peak={:.2} T/s", sum_tps / runs as f64, best_tps);
                return Ok(());
            }
            "chat" => {
                let mut sampler = Sampler::new(sampler_cfg);
                let mut history: Vec<u32> = Vec::new();
                let mut has_turn = false;
                let mut last_stats: Option<RunStats> = None;
                let stdin = io::stdin();
                eprintln!("\n=== ferrous-llm DeepSeek MLA Interactive Chat (live streaming) ===");
                eprintln!("Commands: /stats | /clear | /exit\n");
                loop {
                    print!("You> ");
                    let _ = io::stdout().flush();
                    let mut line = String::new();
                    if stdin.lock().read_line(&mut line).map_err(|e| format!("stdin error: {e}"))? == 0 { break; }
                    let msg = line.trim();
                    if msg.is_empty() { continue; }
                    if matches!(msg, "/exit" | "/quit" | "exit" | "quit") { break; }
                    if msg == "/clear" || msg == "/reset" {
                        ds.reset_cache()?;
                        history.clear();
                        has_turn = false;
                        eprintln!("[chat] Context cleared.\n");
                        continue;
                    }
                    if msg == "/stats" {
                        if let Some(ref st) = last_stats { st.print_summary(true); } else { eprintln!("[chat] No turns run yet."); }
                        continue;
                    }
                    let mut reset_kv = !has_turn || ds.kv_pos + 64 >= ds.max_seq;
                    let txt = if reset_kv {
                        ds.tokenizer.format_chat_ex(msg, cli.system.as_deref(), cli.think)
                    } else {
                        ds.tokenizer.format_chat_followup_ex(msg, cli.think)
                    };
                    let mut toks = ds.tokenizer.encode(&txt, if reset_kv { None } else { Some(false) });
                    if !reset_kv {
                        if let Some(&last_h) = history.last() {
                            if !ds.tokenizer.is_stop(last_h) && ds.kv_pos < history.len() {
                                history.pop();
                                toks.insert(0, last_h);
                            } else if ds.tokenizer.is_stop(last_h) && toks.first() == Some(&last_h) {
                                history.pop();
                            }
                        }
                    }
                    if !reset_kv && ds.kv_pos + toks.len() + 16 >= ds.max_seq {
                        reset_kv = true;
                        let fresh = ds.tokenizer.format_chat_ex(msg, cli.system.as_deref(), cli.think);
                        toks = ds.tokenizer.encode(&fresh, None);
                    }
                    let avail_gen = ds.max_seq.saturating_sub((if reset_kv { 0 } else { ds.kv_pos }) + toks.len() + 2);
                    let max_gen = cli.max_tokens.min(avail_gen.max(1));
                    print!("\nAI> ");
                    let _ = io::stdout().flush();
                    let mut printer = StreamPrinter::new();
                    let (gen_toks, stats) = ds.generate_incremental(&toks, &mut history, reset_kv, max_gen, &mut sampler, |t, tkr| {
                        printer.push_token(t, tkr);
                    })?;
                    printer.finish();
                    has_turn = true;
                    eprintln!(
                        "[{:.2} T/s | {} tok | TTFT {:.0} ms | VRAM {:.1}% / RAM {:.1}% / NVMe {:.1}% | ctx {}/{}]\n",
                        stats.decode_tps(), gen_toks.len(), stats.ttft_ms,
                        stats.vram_hit_rate(), stats.ram_hit_rate(), stats.nvme_miss_rate(),
                        ds.kv_pos, ds.max_seq,
                    );
                    last_stats = Some(stats);
                }
                return Ok(());
            }
            other => return Err(format!("Unknown subcommand: {other}")),
        }
    }

    // Detect Qwen3.5 / Qwen3.8 Hybrid-Dense (`qwen35`) architecture early and dispatch to Qwen35Model!
    if peek_arch == "qwen35" {
        let t_opts = LoadOptions {
            max_ctx: cli.ctx,
            vram_budget_mb: cli.vram_mb,
            ram_cache_mb: cli.ram_mb,
            cpu_threads: cli.threads,
            max_batch: if cli.max_batch > 0 { cli.max_batch } else { 16 },
            decode_batch: if matches!(spec_mode, SpecMode::None) { 1 } else { cli.spec_k + 1 },
            force_cpu_only: cli.cpu_only,
            preload: cli.preload,
        };
        let mut q35 = qwen35::Qwen35Model::load(&cli.model, Arc::clone(&cuda), Arc::clone(&kernels), &t_opts)?;
        let prompt_tokens = if let Some(ref csv) = cli.tokens_csv {
            parse_tokens_csv(csv)?
        } else {
            let formatted = if cli.chat {
                q35.tokenizer.format_chat_ex(&cli.prompt, cli.system.as_deref(), cli.think)
            } else {
                cli.prompt.clone()
            };
            q35.tokenizer.encode(&formatted, if cli.no_bos { Some(false) } else { None })
        };
        let sampler_cfg = SamplerConfig {
            temperature: cli.temp,
            top_k: cli.top_k,
            top_p: cli.top_p,
            repeat_penalty: cli.repeat_penalty,
            repeat_last_n: 64,
            seed: cli.seed,
        };
        match cli.cmd.as_str() {
            "logits" => {
                if prompt_tokens.is_empty() {
                    return Err("Empty prompt for logits subcommand".into());
                }
                q35.reset_cache()?;
                let mut stats = RunStats::default();
                let max_b = if cli.max_batch > 0 { cli.max_batch } else { 16 };
                let mut idx = 0usize;
                while idx < prompt_tokens.len() {
                    let end = (idx + max_b).min(prompt_tokens.len());
                    q35.forward_tokens(&prompt_tokens[idx..end], &mut stats)?;
                    idx = end;
                }
                let logits: Vec<f32> = q35.logits_row_mut().to_vec();
                print_top_logits(&logits, &q35.tokenizer, 10);
                return Ok(());
            }
            "run" => {
                let mut sampler = Sampler::new(sampler_cfg);
                let mut printer = StreamPrinter::new();
                let (_toks, stats) = q35.generate(&prompt_tokens, cli.max_tokens, &mut sampler, |tok, tkr| {
                    printer.push_token(tok, tkr);
                })?;
                printer.finish();
                stats.print_summary(false);
                return Ok(());
            }
            "profile" => {
                let mut sampler = Sampler::new(sampler_cfg);
                let (toks, stats) = q35.generate(&prompt_tokens, cli.max_tokens, &mut sampler, |_, _| {})?;
                println!("{}", q35.tokenizer.decode(&toks));
                stats.print_summary(true);
                return Ok(());
            }
            "bench" => {
                if let Some(ref pf) = cli.prompts_file {
                    let prompts = load_prompt_lines(pf)?;
                    let mut sum_tps = 0.0f64;
                    let mut sum_steady = 0.0f64;
                    let mut sum_ttft = 0.0f64;
                    let mut peak_vram = 0usize;
                    let mut peak_ram = 0usize;
                    for (idx, p) in prompts.iter().enumerate() {
                        let formatted = if cli.chat {
                            q35.tokenizer.format_chat_ex(p, cli.system.as_deref(), cli.think)
                        } else {
                            p.clone()
                        };
                        let toks_in = q35.tokenizer.encode(&formatted, if cli.no_bos { Some(false) } else { None });
                        let mut sampler = Sampler::new(sampler_cfg.clone());
                        let (toks_out, stats) = q35.generate(&toks_in, cli.max_tokens, &mut sampler, |_, _| {})?;
                        let dec = q35.tokenizer.decode(&toks_out);
                        sum_tps += stats.decode_tps();
                        sum_steady += stats.steady_tps();
                        sum_ttft += stats.ttft_ms;
                        peak_vram = peak_vram.max(stats.peak_vram_bytes);
                        peak_ram = peak_ram.max(stats.peak_ram_bytes);
                        eprintln!(
                            "[prompt {}/{}] in={} out={} | TTFT={:.1}ms ({:.1} T/s) | dec={:.2} T/s (steady={:.2}) | peakV={:.0}MiB peakR={:.0}MiB",
                            idx + 1, prompts.len(), stats.prompt_tokens, toks_out.len(),
                            stats.ttft_ms, stats.prompt_tps(), stats.decode_tps(), stats.steady_tps(),
                            stats.peak_vram_bytes as f64 / 1048576.0, stats.peak_ram_bytes as f64 / 1048576.0,
                        );
                        println!("<<<PROMPT_{}>>>\n{}\n<<<END_PROMPT_{}>>>", idx + 1, dec, idx + 1);
                    }
                    let n = prompts.len() as f64;
                    eprintln!(
                        "Diverse Multi-Prompt Summary ({} prompts): avg_TTFT={:.1}ms | avg_dec={:.2} T/s | avg_steady={:.2} T/s | peak_VRAM={:.0} MiB | peak_RAM={:.0} MiB",
                        prompts.len(), sum_ttft / n, sum_tps / n, sum_steady / n,
                        peak_vram as f64 / 1048576.0, peak_ram as f64 / 1048576.0,
                    );
                    return Ok(());
                }
                if let Some(ref mf) = cli.multi_turn_file {
                    let turns = load_prompt_lines(mf)?;
                    let mut history: Vec<u32> = Vec::new();
                    let mut sampler = Sampler::new(sampler_cfg.clone());
                    for (t_idx, msg) in turns.iter().enumerate() {
                        let mut reset_kv = t_idx == 0 || q35.kv_pos + 64 >= q35.max_seq;
                        let formatted = if reset_kv {
                            q35.tokenizer.format_chat_ex(msg, cli.system.as_deref(), cli.think)
                        } else {
                            q35.tokenizer.format_chat_followup_ex(msg, cli.think)
                        };
                        let mut toks_in = q35.tokenizer.encode(&formatted, if reset_kv && !cli.no_bos { None } else { Some(false) });
                        if !reset_kv {
                            if let Some(&last_h) = history.last() {
                                if !q35.tokenizer.is_stop(last_h) && q35.kv_pos < history.len() {
                                    history.pop();
                                    toks_in.insert(0, last_h);
                                } else if q35.tokenizer.is_stop(last_h) && toks_in.first() == Some(&last_h) {
                                    history.pop();
                                }
                            }
                        }
                        if !reset_kv && q35.kv_pos + toks_in.len() + 16 >= q35.max_seq {
                            reset_kv = true;
                            let fresh = q35.tokenizer.format_chat_ex(msg, cli.system.as_deref(), cli.think);
                            toks_in = q35.tokenizer.encode(&fresh, if !cli.no_bos { None } else { Some(false) });
                        }
                        let avail_gen = q35.max_seq.saturating_sub((if reset_kv { 0 } else { q35.kv_pos }) + toks_in.len() + 2);
                        let max_gen = cli.max_tokens.min(avail_gen.max(1));
                        let (toks_out, stats) = q35.generate_incremental(&toks_in, &mut history, reset_kv, max_gen, &mut sampler, |_, _| {})?;
                        let dec = q35.tokenizer.decode(&toks_out);
                        eprintln!(
                            "[turn {}/{}] in={} out={} ctx={}/{} | TTFT={:.1}ms | dec={:.2} T/s",
                            t_idx + 1, turns.len(), stats.prompt_tokens, toks_out.len(), q35.kv_pos, q35.max_seq,
                            stats.ttft_ms, stats.decode_tps(),
                        );
                        println!("<<<TURN_{}>>>\n{}\n<<<END_TURN_{}>>>", t_idx + 1, dec, t_idx + 1);
                    }
                    return Ok(());
                }
                let runs = cli.runs.max(1);
                let mut sum_tps = 0.0f64;
                let mut best_tps = 0.0f64;
                let mut sample_out = String::new();
                for r in 0..runs {
                    let mut sampler = Sampler::new(sampler_cfg.clone());
                    let (toks, stats) = q35.generate(&prompt_tokens, cli.max_tokens, &mut sampler, |_, _| {})?;
                    let tps = stats.decode_tps();
                    if tps > best_tps { best_tps = tps; }
                    sum_tps += tps;
                    eprintln!("[bench run {}/{}] TTFT: {:.0} ms | decode: {:.2} T/s", r + 1, runs, stats.ttft_ms, tps);
                    if r == runs - 1 { sample_out = q35.tokenizer.decode(&toks); }
                }
                println!("\n--- Sample Output ---\n{sample_out}\n---------------------");
                eprintln!("Bench Summary ({runs} runs): avg={:.2} T/s | peak={:.2} T/s", sum_tps / runs as f64, best_tps);
                return Ok(());
            }
            "chat" => {
                let mut sampler = Sampler::new(sampler_cfg);
                let mut history: Vec<u32> = Vec::new();
                let mut has_turn = false;
                let mut think_opt = cli.think;
                let mut last_stats: Option<RunStats> = None;
                let stdin = io::stdin();
                eprintln!("\n=== ferrous-llm Qwen3.5/3.8 Interactive Chat (live streaming) ===");
                eprintln!("Commands: /think (toggle reasoning) | /stats | /clear | /exit\n");
                loop {
                    print!("You> ");
                    let _ = io::stdout().flush();
                    let mut line = String::new();
                    if stdin.lock().read_line(&mut line).map_err(|e| format!("stdin error: {e}"))? == 0 { break; }
                    let msg = line.trim();
                    if msg.is_empty() { continue; }
                    if matches!(msg, "/exit" | "/quit" | "exit" | "quit") { break; }
                    if msg == "/think" {
                        let cur = think_opt.unwrap_or(true);
                        think_opt = Some(!cur);
                        eprintln!("[chat] Thinking: {}", if !cur { "ON" } else { "OFF" });
                        continue;
                    }
                    if msg == "/clear" || msg == "/reset" {
                        q35.reset_cache()?;
                        history.clear();
                        has_turn = false;
                        eprintln!("[chat] Context cleared.\n");
                        continue;
                    }
                    if msg == "/stats" {
                        if let Some(ref st) = last_stats { st.print_summary(true); } else { eprintln!("[chat] No turns run yet."); }
                        continue;
                    }
                    let mut reset_kv = !has_turn || q35.kv_pos + 64 >= q35.max_seq;
                    let txt = if reset_kv {
                        q35.tokenizer.format_chat_ex(msg, cli.system.as_deref(), think_opt)
                    } else {
                        q35.tokenizer.format_chat_followup_ex(msg, think_opt)
                    };
                    let mut toks = q35.tokenizer.encode(&txt, if reset_kv { None } else { Some(false) });
                    if !reset_kv {
                        if let Some(&last_h) = history.last() {
                            if !q35.tokenizer.is_stop(last_h) && q35.kv_pos < history.len() {
                                history.pop();
                                toks.insert(0, last_h);
                            } else if q35.tokenizer.is_stop(last_h) && toks.first() == Some(&last_h) {
                                history.pop();
                            }
                        }
                    }
                    if !reset_kv && q35.kv_pos + toks.len() + 16 >= q35.max_seq {
                        reset_kv = true;
                        let fresh = q35.tokenizer.format_chat_ex(msg, cli.system.as_deref(), think_opt);
                        toks = q35.tokenizer.encode(&fresh, None);
                    }
                    let avail_gen = q35.max_seq.saturating_sub((if reset_kv { 0 } else { q35.kv_pos }) + toks.len() + 2);
                    let max_gen = cli.max_tokens.min(avail_gen.max(1));
                    print!("\nAI> ");
                    let _ = io::stdout().flush();
                    let mut printer = StreamPrinter::new();
                    let (gen_toks, stats) = q35.generate_incremental(&toks, &mut history, reset_kv, max_gen, &mut sampler, |t, tkr| {
                        printer.push_token(t, tkr);
                    })?;
                    printer.finish();
                    has_turn = true;
                    eprintln!("[{:.2} T/s | {} tok | TTFT {:.0} ms | ctx {}/{}]\n", stats.decode_tps(), gen_toks.len(), stats.ttft_ms, q35.kv_pos, q35.max_seq);
                    last_stats = Some(stats);
                }
                return Ok(());
            }
            other => return Err(format!("Unknown subcommand: {other}")),
        }
    }

    // Detect Qwen4 (`qwen4exp`) architecture early and dispatch to dedicated Qwen4Model engine!
    if peek_arch == "qwen4exp" {
        let t_opts = LoadOptions {
            max_ctx: cli.ctx,
            vram_budget_mb: cli.vram_mb,
            ram_cache_mb: cli.ram_mb,
            cpu_threads: cli.threads,
            max_batch: if cli.max_batch > 0 { cli.max_batch } else { (cli.spec_k + 2).max(8) },
            decode_batch: if matches!(spec_mode, SpecMode::None) { 1 } else { cli.spec_k + 1 },
            force_cpu_only: cli.cpu_only,
            preload: cli.preload,
        };
        let mut q4 = qwen4::Qwen4Model::load(
            &cli.model,
            cli.ple_path.as_deref(),
            if matches!(spec_mode, SpecMode::DFlash2 { .. }) { cli.draft_model.as_deref() } else { None },
            matches!(spec_mode, SpecMode::Mtp { .. }),
            Arc::clone(&cuda),
            Arc::clone(&kernels),
            &t_opts,
        )?;
        let prompt_tokens = if let Some(ref csv) = cli.tokens_csv {
            parse_tokens_csv(csv)?
        } else {
            let formatted = if cli.chat {
                q4.tokenizer.format_chat_ex(&cli.prompt, cli.system.as_deref(), cli.think)
            } else {
                cli.prompt.clone()
            };
            q4.tokenizer.encode(&formatted, if cli.no_bos { Some(false) } else { None })
        };
        let sampler_cfg = SamplerConfig {
            temperature: cli.temp,
            top_k: cli.top_k,
            top_p: cli.top_p,
            repeat_penalty: cli.repeat_penalty,
            repeat_last_n: 64,
            seed: cli.seed,
        };
        match cli.cmd.as_str() {
            "logits" => {
                if prompt_tokens.is_empty() {
                    return Err("Empty prompt for logits subcommand".into());
                }
                q4.reset_cache()?;
                let mut stats = RunStats::default();
                let max_b = if cli.max_batch > 0 { cli.max_batch } else { 8 };
                let mut idx = 0usize;
                while idx < prompt_tokens.len() {
                    let end = (idx + max_b).min(prompt_tokens.len());
                    let _ = q4.forward_tokens(&prompt_tokens[idx..end], false, false, true, &mut stats)?;
                    idx = end;
                }
                let logits: Vec<f32> = q4.logits_row_mut(0).to_vec();
                print_top_logits(&logits, &q4.tokenizer, 10);
                return Ok(());
            }
            "run" => {
                let mut sampler = Sampler::new(sampler_cfg);
                let mut printer = StreamPrinter::new();
                let (_toks, stats) = q4.generate(&prompt_tokens, cli.max_tokens, &mut sampler, spec_mode, |tok, tkr| {
                    printer.push_token(tok, tkr);
                })?;
                printer.finish();
                stats.print_summary(false);
                return Ok(());
            }
            "profile" => {
                let mut sampler = Sampler::new(sampler_cfg);
                let (toks, stats) = q4.generate(&prompt_tokens, cli.max_tokens, &mut sampler, spec_mode, |_, _| {})?;
                println!("{}", q4.tokenizer.decode(&toks));
                stats.print_summary(true);
                return Ok(());
            }
            "bench" => {
                if let Some(ref pf) = cli.prompts_file {
                    let prompts = load_prompt_lines(pf)?;
                    let mut sum_tps = 0.0f64;
                    let mut sum_steady = 0.0f64;
                    let mut sum_ttft = 0.0f64;
                    let mut peak_vram = 0usize;
                    let mut peak_ram = 0usize;
                    for (idx, p) in prompts.iter().enumerate() {
                        let formatted = if cli.chat {
                            q4.tokenizer.format_chat_ex(p, cli.system.as_deref(), cli.think)
                        } else {
                            p.clone()
                        };
                        let toks_in = q4.tokenizer.encode(&formatted, if cli.no_bos { Some(false) } else { None });
                        let mut sampler = Sampler::new(sampler_cfg.clone());
                        let (toks_out, stats) = q4.generate(&toks_in, cli.max_tokens, &mut sampler, spec_mode, |_, _| {})?;
                        let dec = q4.tokenizer.decode(&toks_out);
                        sum_tps += stats.decode_tps();
                        sum_steady += stats.steady_tps();
                        sum_ttft += stats.ttft_ms;
                        peak_vram = peak_vram.max(stats.peak_vram_bytes);
                        peak_ram = peak_ram.max(stats.peak_ram_bytes);
                        eprintln!(
                            "[prompt {}/{}] in={} out={} | TTFT={:.1}ms ({:.1} T/s) | dec={:.2} T/s (steady={:.2}) | VRAM={:.1}% RAM={:.1}% NVMe={:.1}% | peakV={:.0}MiB peakR={:.0}MiB",
                            idx + 1, prompts.len(), stats.prompt_tokens, toks_out.len(),
                            stats.ttft_ms, stats.prompt_tps(), stats.decode_tps(), stats.steady_tps(),
                            stats.vram_hit_rate(), stats.ram_hit_rate(), stats.nvme_miss_rate(),
                            stats.peak_vram_bytes as f64 / 1048576.0, stats.peak_ram_bytes as f64 / 1048576.0,
                        );
                        println!("<<<PROMPT_{}>>>\n{}\n<<<END_PROMPT_{}>>>", idx + 1, dec, idx + 1);
                    }
                    let n = prompts.len() as f64;
                    eprintln!(
                        "Diverse Multi-Prompt Summary ({} prompts): avg_TTFT={:.1}ms | avg_dec={:.2} T/s | avg_steady={:.2} T/s | peak_VRAM={:.0} MiB | peak_RAM={:.0} MiB",
                        prompts.len(), sum_ttft / n, sum_tps / n, sum_steady / n,
                        peak_vram as f64 / 1048576.0, peak_ram as f64 / 1048576.0,
                    );
                    return Ok(());
                }
                if let Some(ref mf) = cli.multi_turn_file {
                    let turns = load_prompt_lines(mf)?;
                    let mut history: Vec<u32> = Vec::new();
                    let mut sum_tps = 0.0f64;
                    let mut sum_steady = 0.0f64;
                    let mut sum_ttft = 0.0f64;
                    let mut peak_vram = 0usize;
                    let mut peak_ram = 0usize;
                    let mut sampler = Sampler::new(sampler_cfg.clone());
                    for (t_idx, msg) in turns.iter().enumerate() {
                        let mut reset_kv = t_idx == 0;
                        let mut formatted = if reset_kv {
                            q4.tokenizer.format_chat_ex(msg, cli.system.as_deref(), cli.think)
                        } else {
                            q4.tokenizer.format_chat_followup_ex(msg, cli.think)
                        };
                        let mut toks_in = q4.tokenizer.encode(&formatted, if reset_kv && !cli.no_bos { None } else { Some(false) });
                        if !reset_kv {
                            if let Some(&last_h) = history.last() {
                                if !q4.tokenizer.is_stop(last_h) && q4.kv_pos < history.len() {
                                    history.pop();
                                    toks_in.insert(0, last_h);
                                } else if q4.tokenizer.is_stop(last_h) && toks_in.first() == Some(&last_h) {
                                    history.pop();
                                }
                            }
                        }
                        if !reset_kv && q4.kv_pos + toks_in.len() + 16 >= q4.max_seq {
                            reset_kv = true;
                            formatted = q4.tokenizer.format_chat_ex(msg, cli.system.as_deref(), cli.think);
                            toks_in = q4.tokenizer.encode(&formatted, if !cli.no_bos { None } else { Some(false) });
                        }
                        let avail_gen = q4.max_seq.saturating_sub((if reset_kv { 0 } else { q4.kv_pos }) + toks_in.len() + 2);
                        let max_gen = cli.max_tokens.min(avail_gen.max(1));
                        let (toks_out, stats) = q4.generate_incremental(&toks_in, &mut history, reset_kv, max_gen, &mut sampler, spec_mode, |_, _| {})?;
                        let dec = q4.tokenizer.decode(&toks_out);
                        sum_tps += stats.decode_tps();
                        sum_steady += stats.steady_tps();
                        sum_ttft += stats.ttft_ms;
                        peak_vram = peak_vram.max(stats.peak_vram_bytes);
                        peak_ram = peak_ram.max(stats.peak_ram_bytes);
                        eprintln!(
                            "[turn {}/{}] in={} out={} ctx={}/{} | TTFT={:.1}ms ({:.1} T/s) | dec={:.2} T/s (steady={:.2}) | VRAM={:.1}% RAM={:.1}% NVMe={:.1}% | peakV={:.0}MiB peakR={:.0}MiB",
                            t_idx + 1, turns.len(), stats.prompt_tokens, toks_out.len(), q4.kv_pos, q4.max_seq,
                            stats.ttft_ms, stats.prompt_tps(), stats.decode_tps(), stats.steady_tps(),
                            stats.vram_hit_rate(), stats.ram_hit_rate(), stats.nvme_miss_rate(),
                            stats.peak_vram_bytes as f64 / 1048576.0, stats.peak_ram_bytes as f64 / 1048576.0,
                        );
                        println!("<<<TURN_{}>>>\n{}\n<<<END_TURN_{}>>>", t_idx + 1, dec, t_idx + 1);
                    }
                    let n = turns.len() as f64;
                    eprintln!(
                        "Multi-Turn Summary ({} turns): avg_TTFT={:.1}ms | avg_dec={:.2} T/s | avg_steady={:.2} T/s | peak_VRAM={:.0} MiB | peak_RAM={:.0} MiB",
                        turns.len(), sum_ttft / n, sum_tps / n, sum_steady / n,
                        peak_vram as f64 / 1048576.0, peak_ram as f64 / 1048576.0,
                    );
                    return Ok(());
                }
                let runs = cli.runs.max(1);
                let mut best_tps = 0.0f64;
                let mut sum_tps = 0.0f64;
                let mut last_stats = None;
                let mut sample_out = String::new();
                for r in 0..runs {
                    let mut sampler = Sampler::new(sampler_cfg.clone());
                    let (toks, stats) = q4.generate(&prompt_tokens, cli.max_tokens, &mut sampler, spec_mode, |_, _| {})?;
                    let tps = stats.decode_tps();
                    if tps > best_tps { best_tps = tps; }
                    sum_tps += tps;
                    eprintln!(
                        "[bench run {}/{}] TTFT: {:.0} ms ({:.1} T/s) | decode: {:.2} T/s (cold1-5: {:.2} | steady: {:.2}) | VRAM: {:.1}% | RAM: {:.1}% | NVMe: {:.1}%",
                        r + 1, runs, stats.ttft_ms, stats.prompt_tps(), tps, stats.first5_tps(), stats.steady_tps(),
                        stats.vram_hit_rate(), stats.ram_hit_rate(), stats.nvme_miss_rate(),
                    );
                    if r == runs - 1 {
                        sample_out = q4.tokenizer.decode(&toks);
                    }
                    last_stats = Some(stats);
                }
                println!("\n--- Sample Output ---\n{sample_out}\n---------------------");
                if let Some(st) = last_stats {
                    st.print_summary(true);
                    eprintln!("Bench Summary ({runs} runs): avg={:.2} T/s | peak={:.2} T/s", sum_tps / runs as f64, best_tps);
                }
                return Ok(());
            }
            "chat" => {
                let mut sampler = Sampler::new(sampler_cfg);
                let mut history: Vec<u32> = Vec::new();
                let mut has_turn = false;
                let mut think_opt = cli.think;
                let mut last_stats: Option<RunStats> = None;
                let stdin = io::stdin();
                eprintln!("\n=== ferrous-llm Qwen4 Interactive Chat (live streaming) ===");
                eprintln!("Commands: /think (toggle reasoning) | /stats (full breakdown) | /clear (reset KV) | /exit (quit)\n");
                loop {
                    print!("You> ");
                    let _ = io::stdout().flush();
                    let mut line = String::new();
                    if stdin.lock().read_line(&mut line).map_err(|e| format!("stdin error: {e}"))? == 0 { break; }
                    let msg = line.trim();
                    if msg.is_empty() { continue; }
                    if matches!(msg, "/exit" | "/quit" | "exit" | "quit") { break; }
                    if msg == "/think" {
                        let cur = think_opt.unwrap_or(true);
                        think_opt = Some(!cur);
                        eprintln!("[chat] Thinking: {}", if !cur { "ON" } else { "OFF" });
                        continue;
                    }
                    if msg == "/clear" || msg == "/reset" {
                        q4.reset_cache()?;
                        history.clear();
                        has_turn = false;
                        eprintln!("[chat] Context cleared (VRAM/RAM hot-expert caches kept warm!).\n");
                        continue;
                    }
                    if msg == "/stats" {
                        if let Some(ref st) = last_stats {
                            st.print_summary(true);
                        } else {
                            eprintln!("[chat] No turns run yet.");
                        }
                        continue;
                    }
                    let mut reset_kv = !has_turn;
                    if has_turn && q4.kv_pos + 64 >= q4.max_seq {
                        eprintln!("[chat] Context limit reached ({} tok) — resetting conversation KV.", q4.max_seq);
                        reset_kv = true;
                    }
                    let txt = if reset_kv {
                        q4.tokenizer.format_chat_ex(msg, cli.system.as_deref(), think_opt)
                    } else {
                        q4.tokenizer.format_chat_followup_ex(msg, think_opt)
                    };
                    let mut toks = q4.tokenizer.encode(&txt, if reset_kv { None } else { Some(false) });
                    if !reset_kv {
                        if let Some(&last_h) = history.last() {
                            if !q4.tokenizer.is_stop(last_h) && q4.kv_pos < history.len() {
                                history.pop();
                                toks.insert(0, last_h);
                            } else if q4.tokenizer.is_stop(last_h) && toks.first() == Some(&last_h) {
                                history.pop();
                            }
                        }
                    }
                    if !reset_kv && q4.kv_pos + toks.len() + 16 >= q4.max_seq {
                        reset_kv = true;
                        let fresh = q4.tokenizer.format_chat_ex(msg, cli.system.as_deref(), think_opt);
                        toks = q4.tokenizer.encode(&fresh, None);
                    }
                    let avail_gen = q4.max_seq.saturating_sub((if reset_kv { 0 } else { q4.kv_pos }) + toks.len() + 2);
                    let max_gen = cli.max_tokens.min(avail_gen.max(1));
                    print!("\nAI> ");
                    let _ = io::stdout().flush();
                    let mut printer = StreamPrinter::new();
                    let (gen_toks, stats) = q4.generate_incremental(&toks, &mut history, reset_kv, max_gen, &mut sampler, spec_mode, |t, tkr| {
                        printer.push_token(t, tkr);
                    })?;
                    printer.finish();
                    has_turn = true;
                    if stats.spec_steps > 0 {
                        let acc_pct = 100.0 * stats.spec_accepted as f64 / stats.spec_drafted.max(1) as f64;
                        let tps_step = (stats.spec_steps + stats.spec_accepted) as f64 / stats.spec_steps as f64;
                        eprintln!(
                            "[{:.2} T/s | {} tok | TTFT {:.0} ms | Spec {:.0}% ({:.2} tok/step) | VRAM {:.1}% / RAM {:.1}% / NVMe {:.1}%]\n",
                            stats.decode_tps(), gen_toks.len(), stats.ttft_ms, acc_pct, tps_step,
                            stats.vram_hit_rate(), stats.ram_hit_rate(), stats.nvme_miss_rate(),
                        );
                    } else {
                        eprintln!(
                            "[{:.2} T/s | {} tok | TTFT {:.0} ms | VRAM {:.1}% / RAM {:.1}% / NVMe {:.1}%]\n",
                            stats.decode_tps(), gen_toks.len(), stats.ttft_ms,
                            stats.vram_hit_rate(), stats.ram_hit_rate(), stats.nvme_miss_rate(),
                        );
                    }
                    last_stats = Some(stats);
                }
                return Ok(());
            }
            other => return Err(format!("Unknown subcommand: {other}")),
        }
    }

    // Detect Qwen3.5 / Qwen3.6 MoE (`qwen35moe`) hybrid GDN + MoE architecture early!
    if peek_arch == "qwen35moe" {
        let t_opts = LoadOptions {
            max_ctx: cli.ctx,
            vram_budget_mb: cli.vram_mb,
            ram_cache_mb: cli.ram_mb,
            cpu_threads: cli.threads,
            max_batch: if cli.max_batch > 0 { cli.max_batch } else { 8 },
            decode_batch: 1,
            force_cpu_only: cli.cpu_only,
            preload: cli.preload,
        };
        let mut qm = qwen35moe::Qwen35MoeModel::load(&cli.model, Arc::clone(&cuda), Arc::clone(&kernels), &t_opts)?;
        let prompt_tokens = if let Some(ref csv) = cli.tokens_csv {
            parse_tokens_csv(csv)?
        } else {
            let formatted = if cli.chat {
                qm.tokenizer.format_chat_ex(&cli.prompt, cli.system.as_deref(), cli.think)
            } else {
                cli.prompt.clone()
            };
            qm.tokenizer.encode(&formatted, if cli.no_bos { Some(false) } else { None })
        };
        let sampler_cfg = SamplerConfig {
            temperature: cli.temp,
            top_k: cli.top_k,
            top_p: cli.top_p,
            repeat_penalty: cli.repeat_penalty,
            repeat_last_n: 64,
            seed: cli.seed,
        };
        match cli.cmd.as_str() {
            "logits" => {
                if prompt_tokens.is_empty() {
                    return Err("Empty prompt for logits subcommand".into());
                }
                qm.reset_cache()?;
                let mut stats = RunStats::default();
                let max_b = 8usize;
                let mut idx = 0usize;
                while idx < prompt_tokens.len() {
                    let end = (idx + max_b).min(prompt_tokens.len());
                    qm.forward_tokens(&prompt_tokens[idx..end], &mut stats)?;
                    idx = end;
                }
                let logits = qm.logits_row_mut().to_vec();
                print_top_logits(&logits, &qm.tokenizer, 10);
                return Ok(());
            }
            "run" => {
                let mut sampler = Sampler::new(sampler_cfg);
                let mut printer = StreamPrinter::new();
                let (_toks, stats) = qm.generate(&prompt_tokens, cli.max_tokens, &mut sampler, |tok, tkr| {
                    printer.push_token(tok, tkr);
                })?;
                printer.finish();
                stats.print_summary(false);
                return Ok(());
            }
            "profile" => {
                let mut sampler = Sampler::new(sampler_cfg);
                let (gen_toks, stats) = qm.generate(&prompt_tokens, cli.max_tokens, &mut sampler, |_, _| {})?;
                println!("{}", qm.tokenizer.decode(&gen_toks));
                stats.print_summary(true);
                return Ok(());
            }
            "bench" => {
                if let Some(ref pf) = cli.prompts_file {
                    let prompts = load_prompt_lines(pf)?;
                    let mut sum_tps = 0.0f64;
                    let mut sum_steady = 0.0f64;
                    let mut sum_ttft = 0.0f64;
                    let mut peak_vram = 0usize;
                    let mut peak_ram = 0usize;
                    for (idx, p) in prompts.iter().enumerate() {
                        let formatted = if cli.chat {
                            qm.tokenizer.format_chat_ex(p, cli.system.as_deref(), cli.think)
                        } else {
                            p.clone()
                        };
                        let toks_in = qm.tokenizer.encode(&formatted, if cli.no_bos { Some(false) } else { None });
                        let mut sampler = Sampler::new(sampler_cfg.clone());
                        let (toks_out, stats) = qm.generate(&toks_in, cli.max_tokens, &mut sampler, |_, _| {})?;
                        let dec = qm.tokenizer.decode(&toks_out);
                        sum_tps += stats.decode_tps();
                        sum_steady += stats.steady_tps();
                        sum_ttft += stats.ttft_ms;
                        peak_vram = peak_vram.max(stats.peak_vram_bytes);
                        peak_ram = peak_ram.max(stats.peak_ram_bytes);
                        eprintln!(
                            "[prompt {}/{}] in={} out={} | TTFT={:.1}ms ({:.1} T/s) | dec={:.2} T/s (steady={:.2}) | VRAM={:.1}% RAM={:.1}% NVMe={:.1}% | peakV={:.0}MiB peakR={:.0}MiB",
                            idx + 1, prompts.len(), stats.prompt_tokens, toks_out.len(),
                            stats.ttft_ms, stats.prompt_tps(), stats.decode_tps(), stats.steady_tps(),
                            stats.vram_hit_rate(), stats.ram_hit_rate(), stats.nvme_miss_rate(),
                            stats.peak_vram_bytes as f64 / 1048576.0, stats.peak_ram_bytes as f64 / 1048576.0,
                        );
                        println!("<<<PROMPT_{}>>>\n{}\n<<<END_PROMPT_{}>>>", idx + 1, dec, idx + 1);
                    }
                    let n = prompts.len() as f64;
                    eprintln!(
                        "Diverse Multi-Prompt Summary ({} prompts): avg_TTFT={:.1}ms | avg_dec={:.2} T/s | avg_steady={:.2} T/s | peak_VRAM={:.0} MiB | peak_RAM={:.0} MiB",
                        prompts.len(), sum_ttft / n, sum_tps / n, sum_steady / n,
                        peak_vram as f64 / 1048576.0, peak_ram as f64 / 1048576.0,
                    );
                    return Ok(());
                }
                if let Some(ref mf) = cli.multi_turn_file {
                    let turns = load_prompt_lines(mf)?;
                    let mut history: Vec<u32> = Vec::new();
                    let mut sampler = Sampler::new(sampler_cfg.clone());
                    for (t_idx, msg) in turns.iter().enumerate() {
                        let reset_kv = t_idx == 0 || qm.kv_pos + 64 >= qm.max_seq;
                        let formatted = if reset_kv {
                            qm.tokenizer.format_chat_ex(msg, cli.system.as_deref(), cli.think)
                        } else {
                            qm.tokenizer.format_chat_followup_ex(msg, cli.think)
                        };
                        let mut toks_in = qm.tokenizer.encode(&formatted, if reset_kv && !cli.no_bos { None } else { Some(false) });
                        if !reset_kv {
                            if let Some(&last_h) = history.last() {
                                if !qm.tokenizer.is_stop(last_h) && qm.kv_pos < history.len() {
                                    history.pop();
                                    toks_in.insert(0, last_h);
                                } else if qm.tokenizer.is_stop(last_h) && toks_in.first() == Some(&last_h) {
                                    history.pop();
                                }
                            }
                        }
                        let avail_gen = qm.max_seq.saturating_sub((if reset_kv { 0 } else { qm.kv_pos }) + toks_in.len() + 2);
                        let max_gen = cli.max_tokens.min(avail_gen.max(1));
                        let (toks_out, stats) = qm.generate_incremental(&toks_in, &mut history, reset_kv, max_gen, &mut sampler, |_, _| {})?;
                        eprintln!(
                            "[turn {}/{}] in={} out={} ctx={}/{} | TTFT={:.1}ms | dec={:.2} T/s",
                            t_idx + 1, turns.len(), stats.prompt_tokens, toks_out.len(), qm.kv_pos, qm.max_seq,
                            stats.ttft_ms, stats.decode_tps(),
                        );
                        println!("<<<TURN_{}>>>\n{}\n<<<END_TURN_{}>>>", t_idx + 1, qm.tokenizer.decode(&toks_out), t_idx + 1);
                    }
                    return Ok(());
                }
                let runs = cli.runs.max(1);
                let mut best_tps = 0.0f64;
                let mut sum_tps = 0.0f64;
                let mut last_stats = None;
                let mut sample_out = String::new();
                for r in 0..runs {
                    let mut sampler = Sampler::new(sampler_cfg.clone());
                    let (toks, stats) = qm.generate(&prompt_tokens, cli.max_tokens, &mut sampler, |_, _| {})?;
                    let tps = stats.decode_tps();
                    if tps > best_tps { best_tps = tps; }
                    sum_tps += tps;
                    eprintln!(
                        "[bench run {}/{}] TTFT: {:.0} ms ({:.1} T/s) | decode: {:.2} T/s (cold1-5: {:.2} | steady: {:.2}) | VRAM: {:.1}% | RAM: {:.1}% | NVMe: {:.1}%",
                        r + 1, runs, stats.ttft_ms, stats.prompt_tps(), tps, stats.first5_tps(), stats.steady_tps(),
                        stats.vram_hit_rate(), stats.ram_hit_rate(), stats.nvme_miss_rate(),
                    );
                    if r == runs - 1 { sample_out = qm.tokenizer.decode(&toks); }
                    last_stats = Some(stats);
                }
                println!("\n--- Sample Output ---\n{sample_out}\n---------------------");
                if let Some(st) = last_stats {
                    st.print_summary(true);
                    eprintln!("Bench Summary ({runs} runs): avg={:.2} T/s | peak={:.2} T/s", sum_tps / runs as f64, best_tps);
                }
                return Ok(());
            }
            "chat" => {
                let mut sampler = Sampler::new(sampler_cfg);
                let mut history: Vec<u32> = Vec::new();
                let mut has_turn = false;
                let mut think_opt = cli.think;
                let mut last_stats: Option<RunStats> = None;
                let stdin = io::stdin();
                eprintln!("\n=== ferrous-llm Qwen3.5/3.6 MoE Interactive Chat (live token streaming) ===");
                eprintln!("Commands: /think (toggle reasoning) | /stats (full breakdown) | /clear (reset KV) | /exit (quit)\n");
                loop {
                    print!("You> ");
                    let _ = io::stdout().flush();
                    let mut line = String::new();
                    if stdin.lock().read_line(&mut line).map_err(|e| format!("stdin error: {e}"))? == 0 { break; }
                    let user_msg = line.trim();
                    if user_msg.is_empty() { continue; }
                    match user_msg {
                        "/exit" | "/quit" | "exit" | "quit" => break,
                        "/think" => {
                            let cur = think_opt.unwrap_or(true);
                            think_opt = Some(!cur);
                            eprintln!("[chat] Thinking: {}", if !cur { "ON" } else { "OFF" });
                            continue;
                        }
                        "/clear" | "/reset" => {
                            qm.reset_cache()?;
                            history.clear();
                            has_turn = false;
                            eprintln!("[chat] Context cleared (VRAM/RAM hot-expert caches kept warm!).\n");
                            continue;
                        }
                        "/stats" => {
                            if let Some(ref st) = last_stats {
                                st.print_summary(true);
                            } else {
                                eprintln!("[chat] No turns run yet.");
                            }
                            continue;
                        }
                        _ => {}
                    }
                    let mut reset_kv = !has_turn || qm.kv_pos + 64 >= qm.max_seq;
                    let txt = if reset_kv {
                        qm.tokenizer.format_chat_ex(user_msg, cli.system.as_deref(), think_opt)
                    } else {
                        qm.tokenizer.format_chat_followup_ex(user_msg, think_opt)
                    };
                    let mut toks = qm.tokenizer.encode(&txt, if reset_kv { None } else { Some(false) });
                    if !reset_kv {
                        if let Some(&last_h) = history.last() {
                            if !qm.tokenizer.is_stop(last_h) && qm.kv_pos < history.len() {
                                history.pop();
                                toks.insert(0, last_h);
                            } else if qm.tokenizer.is_stop(last_h) && toks.first() == Some(&last_h) {
                                history.pop();
                            }
                        }
                    }
                    if !reset_kv && qm.kv_pos + toks.len() + 16 >= qm.max_seq {
                        reset_kv = true;
                        toks = qm.tokenizer.encode(
                            &qm.tokenizer.format_chat_ex(user_msg, cli.system.as_deref(), think_opt), None,
                        );
                    }
                    let avail_gen = qm.max_seq.saturating_sub((if reset_kv { 0 } else { qm.kv_pos }) + toks.len() + 2);
                    let max_gen = cli.max_tokens.min(avail_gen.max(1));
                    print!("\nAI> ");
                    let _ = io::stdout().flush();
                    let mut printer = StreamPrinter::new();
                    let (gen_toks, stats) = qm.generate_incremental(&toks, &mut history, reset_kv, max_gen, &mut sampler, |t, tkr| {
                        printer.push_token(t, tkr);
                    })?;
                    printer.finish();
                    has_turn = true;
                    eprintln!(
                        "[{:.2} T/s | {} tok | TTFT {:.0} ms | VRAM {:.1}% / RAM {:.1}% / NVMe {:.1}% | ctx {}/{}]\n",
                        stats.decode_tps(), gen_toks.len(), stats.ttft_ms,
                        stats.vram_hit_rate(), stats.ram_hit_rate(), stats.nvme_miss_rate(),
                        qm.kv_pos, qm.max_seq,
                    );
                    last_stats = Some(stats);
                }
                return Ok(());
            }
            other => return Err(format!("Unknown subcommand: {other}")),
        }
    }

    // Load draft model FIRST if requested so target's VRAM expert cache cleanly budgets remaining VRAM!
    let mut draft_model = if let Some(ref dp) = cli.draft_model {
        let d_opts = LoadOptions {
            max_ctx: cli.ctx,
            vram_budget_mb: 0,
            ram_cache_mb: 512,
            cpu_threads: cli.threads,
            max_batch: 16,
            decode_batch: 1,
            force_cpu_only: false,
            preload: false,
        };
        eprintln!("[spec] Loading draft model: {dp}");
        Some(LlmModel::load(dp, Arc::clone(&cuda), Arc::clone(&kernels), &d_opts)?)
    } else {
        None
    };

    let t_opts = LoadOptions {
        max_ctx: cli.ctx,
        vram_budget_mb: cli.vram_mb,
        ram_cache_mb: cli.ram_mb,
        cpu_threads: cli.threads,
        max_batch: if cli.max_batch > 0 { cli.max_batch } else { (cli.spec_k + 2).max(16) },
        decode_batch: if matches!(spec_mode, SpecMode::None) { 1 } else { cli.spec_k + 1 },
        force_cpu_only: cli.cpu_only,
        preload: cli.preload,
    };
    let mut model = LlmModel::load(&cli.model, Arc::clone(&cuda), Arc::clone(&kernels), &t_opts)?;

    let prompt_tokens = if let Some(ref csv) = cli.tokens_csv {
        parse_tokens_csv(csv)?
    } else {
        let formatted = if cli.chat {
            model.tokenizer.format_chat_ex(&cli.prompt, cli.system.as_deref(), cli.think)
        } else {
            cli.prompt.clone()
        };
        model.tokenizer.encode(&formatted, if cli.no_bos { Some(false) } else { None })
    };

    let sampler_cfg = SamplerConfig {
        temperature: cli.temp,
        top_k: cli.top_k,
        top_p: cli.top_p,
        repeat_penalty: cli.repeat_penalty,
        repeat_last_n: 64,
        seed: cli.seed,
    };

    match cli.cmd.as_str() {
        "logits" => {
            if prompt_tokens.is_empty() {
                return Err("Empty prompt for logits subcommand".into());
            }
            model.reset_cache()?;
            let mut stats = RunStats::default();
            let max_b = model.scratch.max_batch;
            let mut idx = 0usize;
            while idx < prompt_tokens.len() {
                let end = (idx + max_b).min(prompt_tokens.len());
                let _ = model.forward_tokens(&prompt_tokens[idx..end], false, false, &mut stats)?;
                idx = end;
            }
            let logits: Vec<f32> = model.logits_row(0).to_vec();
            print_top_logits(&logits, &model.tokenizer, 10);
            Ok(())
        }
        "chat" => {
            let mut sampler = Sampler::new(sampler_cfg);
            let mut history: Vec<u32> = Vec::new();
            let mut has_turn = false;
            let mut last_stats: Option<RunStats> = None;
            let mut think_opt = cli.think;
            let stdin = io::stdin();

            eprintln!("\n=== ferrous-llm Interactive Chat (live token streaming) ===");
            eprintln!("Commands: /clear (reset) | /think (toggle thinking) | /stats (full breakdown) | /exit (quit)\n");

            loop {
                print!("You> ");
                let _ = io::stdout().flush();
                let mut line = String::new();
                let n = stdin.lock().read_line(&mut line).map_err(|e| format!("stdin error: {e}"))?;
                if n == 0 {
                    break;
                }
                let user_msg = line.trim();
                if user_msg.is_empty() {
                    continue;
                }
                match user_msg {
                    "/exit" | "/quit" | "exit" | "quit" => break,
                    "/clear" | "/reset" => {
                        model.reset_cache()?;
                        if let Some(d) = draft_model.as_mut() {
                            d.reset_cache()?;
                        }
                        history.clear();
                        has_turn = false;
                        eprintln!("[chat] Context cleared (VRAM/RAM hot-expert caches kept warm!).\n");
                        continue;
                    }
                    "/think" => {
                        let default_on = model.tokenizer.has_think_template
                            || matches!(model.tokenizer.arch.as_str(), "lfm2moe" | "lfm2");
                        let cur = think_opt.unwrap_or(default_on);
                        think_opt = Some(!cur);
                        eprintln!("[chat] Thinking mode: {}", if !cur { "ON" } else { "OFF" });
                        continue;
                    }
                    "/stats" => {
                        if let Some(ref st) = last_stats {
                            st.print_summary(true);
                        } else {
                            eprintln!("[chat] No turns run yet.");
                        }
                        continue;
                    }
                    _ => {}
                }

                // Auto-reset KV cache if nearing context limit (preserving hot VRAM/RAM experts!)
                let mut reset_kv = !has_turn;
                if has_turn && model.kv.pos + 64 >= model.kv.max_seq {
                    eprintln!("[chat] Context limit reached ({} tok) — resetting conversation KV (experts stay warm!).", model.kv.max_seq);
                    reset_kv = true;
                }

                let turn_text = if reset_kv {
                    model.tokenizer.format_chat_ex(user_msg, cli.system.as_deref(), think_opt)
                } else {
                    model.tokenizer.format_chat_followup_ex(user_msg, think_opt)
                };
                let mut turn_tokens = model.tokenizer.encode(&turn_text, if reset_kv { None } else { Some(false) });
                // If previous turn hit max_tokens without emitting stop, feed its final un-cached token first
                // (popping it from `history` so `generate_incremental` does not duplicate it!).
                if !reset_kv {
                    if let Some(&last_h) = history.last() {
                        if !model.tokenizer.is_stop(last_h) && model.kv.pos < history.len() {
                            history.pop();
                            turn_tokens.insert(0, last_h);
                        } else if model.tokenizer.is_stop(last_h) && turn_tokens.first() == Some(&last_h) {
                            history.pop();
                        }
                    }
                }
                if !reset_kv && model.kv.pos + turn_tokens.len() + 16 >= model.kv.max_seq {
                    reset_kv = true;
                    let fresh_text = model.tokenizer.format_chat_ex(user_msg, cli.system.as_deref(), think_opt);
                    turn_tokens = model.tokenizer.encode(&fresh_text, None);
                }

                let avail_gen = model.kv.max_seq.saturating_sub((if reset_kv { 0 } else { model.kv.pos }) + turn_tokens.len() + 2);
                let max_gen = cli.max_tokens.min(avail_gen.max(1));

                print!("\nAI> ");
                let _ = io::stdout().flush();
                let mut printer = StreamPrinter::new();
                let (gen_toks, stats) = generate_incremental(
                    &mut model,
                    draft_model.as_mut(),
                    &turn_tokens,
                    &mut history,
                    reset_kv,
                    max_gen,
                    &mut sampler,
                    spec_mode,
                    |tok, tkr| printer.push_token(tok, tkr),
                )?;
                printer.finish();
                has_turn = true;

                let tot_exp = stats.tier0_vram_hits + stats.tier1_ram_hits + stats.tier2_nvme_misses;
                if tot_exp > 0 {
                    eprintln!(
                        "[{:.2} T/s | {} tok | TTFT {:.0} ms | VRAM {:.1}% / RAM {:.1}% / NVMe {:.1}% | ctx {}/{}]\n",
                        stats.decode_tps(),
                        gen_toks.len(),
                        stats.ttft_ms,
                        stats.vram_hit_rate(),
                        100.0 * stats.tier1_ram_hits as f64 / tot_exp as f64,
                        100.0 * stats.tier2_nvme_misses as f64 / tot_exp as f64,
                        model.kv.pos,
                        model.kv.max_seq,
                    );
                } else {
                    eprintln!(
                        "[{:.2} T/s | {} tok | TTFT {:.0} ms | ctx {}/{}]\n",
                        stats.decode_tps(),
                        gen_toks.len(),
                        stats.ttft_ms,
                        model.kv.pos,
                        model.kv.max_seq,
                    );
                }
                last_stats = Some(stats);
            }
            Ok(())
        }
        "run" => {
            let mut sampler = Sampler::new(sampler_cfg);
            let mut printer = StreamPrinter::new();
            let (_gen_toks, stats) = generate(
                &mut model,
                draft_model.as_mut(),
                &prompt_tokens,
                cli.max_tokens,
                &mut sampler,
                spec_mode,
                |tok, tkr| printer.push_token(tok, tkr),
            )?;
            printer.finish();
            stats.print_summary(false);
            Ok(())
        }
        "profile" => {
            let mut sampler = Sampler::new(sampler_cfg);
            let (gen_toks, stats) = generate(
                &mut model,
                draft_model.as_mut(),
                &prompt_tokens,
                cli.max_tokens,
                &mut sampler,
                spec_mode,
                |_, _| {},
            )?;
            println!("{}", model.tokenizer.decode(&gen_toks));
            stats.print_summary(true);
            Ok(())
        }
        "bench" => {
            if let Some(ref pf) = cli.prompts_file {
                let prompts = load_prompt_lines(pf)?;
                let mut sum_tps = 0.0f64;
                let mut sum_steady = 0.0f64;
                let mut sum_ttft = 0.0f64;
                let mut peak_vram = 0usize;
                let mut peak_ram = 0usize;
                for (idx, p) in prompts.iter().enumerate() {
                    let formatted = if cli.chat {
                        model.tokenizer.format_chat_ex(p, cli.system.as_deref(), cli.think)
                    } else {
                        p.clone()
                    };
                    let toks_in = model.tokenizer.encode(&formatted, if cli.no_bos { Some(false) } else { None });
                    let mut sampler = Sampler::new(sampler_cfg.clone());
                    let (toks_out, stats) = generate(
                        &mut model,
                        draft_model.as_mut(),
                        &toks_in,
                        cli.max_tokens,
                        &mut sampler,
                        spec_mode,
                        |_, _| {},
                    )?;
                    let dec = model.tokenizer.decode(&toks_out);
                    sum_tps += stats.decode_tps();
                    sum_steady += stats.steady_tps();
                    sum_ttft += stats.ttft_ms;
                    peak_vram = peak_vram.max(stats.peak_vram_bytes);
                    peak_ram = peak_ram.max(stats.peak_ram_bytes);
                    eprintln!(
                        "[prompt {}/{}] in={} out={} | TTFT={:.1}ms ({:.1} T/s) | dec={:.2} T/s (steady={:.2}) | VRAM={:.1}% RAM={:.1}% NVMe={:.1}% | peakV={:.0}MiB peakR={:.0}MiB",
                        idx + 1, prompts.len(), stats.prompt_tokens, toks_out.len(),
                        stats.ttft_ms, stats.prompt_tps(), stats.decode_tps(), stats.steady_tps(),
                        stats.vram_hit_rate(), stats.ram_hit_rate(), stats.nvme_miss_rate(),
                        stats.peak_vram_bytes as f64 / 1048576.0, stats.peak_ram_bytes as f64 / 1048576.0,
                    );
                    println!("<<<PROMPT_{}>>>\n{}\n<<<END_PROMPT_{}>>>", idx + 1, dec, idx + 1);
                }
                let n = prompts.len() as f64;
                eprintln!(
                    "Diverse Multi-Prompt Summary ({} prompts): avg_TTFT={:.1}ms | avg_dec={:.2} T/s | avg_steady={:.2} T/s | peak_VRAM={:.0} MiB | peak_RAM={:.0} MiB",
                    prompts.len(), sum_ttft / n, sum_tps / n, sum_steady / n,
                    peak_vram as f64 / 1048576.0, peak_ram as f64 / 1048576.0,
                );
                return Ok(());
            }
            if let Some(ref mf) = cli.multi_turn_file {
                let turns = load_prompt_lines(mf)?;
                let mut history: Vec<u32> = Vec::new();
                let mut sum_tps = 0.0f64;
                let mut sum_steady = 0.0f64;
                let mut sum_ttft = 0.0f64;
                let mut peak_vram = 0usize;
                let mut peak_ram = 0usize;
                let mut sampler = Sampler::new(sampler_cfg.clone());
                for (t_idx, msg) in turns.iter().enumerate() {
                    let mut reset_kv = t_idx == 0;
                    let mut formatted = if reset_kv {
                        model.tokenizer.format_chat_ex(msg, cli.system.as_deref(), cli.think)
                    } else {
                        model.tokenizer.format_chat_followup_ex(msg, cli.think)
                    };
                    let mut toks_in = model.tokenizer.encode(&formatted, if reset_kv && !cli.no_bos { None } else { Some(false) });
                    if !reset_kv {
                        if let Some(&last_h) = history.last() {
                            if !model.tokenizer.is_stop(last_h) && model.kv.pos < history.len() {
                                history.pop();
                                toks_in.insert(0, last_h);
                            } else if model.tokenizer.is_stop(last_h) && toks_in.first() == Some(&last_h) {
                                history.pop();
                            }
                        }
                    }
                    if !reset_kv && model.kv.pos + toks_in.len() + 16 >= model.kv.max_seq {
                        reset_kv = true;
                        formatted = model.tokenizer.format_chat_ex(msg, cli.system.as_deref(), cli.think);
                        toks_in = model.tokenizer.encode(&formatted, if !cli.no_bos { None } else { Some(false) });
                    }
                    let avail_gen = model.kv.max_seq.saturating_sub((if reset_kv { 0 } else { model.kv.pos }) + toks_in.len() + 2);
                    let max_gen = cli.max_tokens.min(avail_gen.max(1));
                    let (toks_out, stats) = generate_incremental(
                        &mut model,
                        draft_model.as_mut(),
                        &toks_in,
                        &mut history,
                        reset_kv,
                        max_gen,
                        &mut sampler,
                        spec_mode,
                        |_, _| {},
                    )?;
                    let dec = model.tokenizer.decode(&toks_out);
                    sum_tps += stats.decode_tps();
                    sum_steady += stats.steady_tps();
                    sum_ttft += stats.ttft_ms;
                    peak_vram = peak_vram.max(stats.peak_vram_bytes);
                    peak_ram = peak_ram.max(stats.peak_ram_bytes);
                    eprintln!(
                        "[turn {}/{}] in={} out={} ctx={}/{} | TTFT={:.1}ms ({:.1} T/s) | dec={:.2} T/s (steady={:.2}) | VRAM={:.1}% RAM={:.1}% NVMe={:.1}% | peakV={:.0}MiB peakR={:.0}MiB",
                        t_idx + 1, turns.len(), stats.prompt_tokens, toks_out.len(), model.kv.pos, model.kv.max_seq,
                        stats.ttft_ms, stats.prompt_tps(), stats.decode_tps(), stats.steady_tps(),
                        stats.vram_hit_rate(), stats.ram_hit_rate(), stats.nvme_miss_rate(),
                        stats.peak_vram_bytes as f64 / 1048576.0, stats.peak_ram_bytes as f64 / 1048576.0,
                    );
                    println!("<<<TURN_{}>>>\n{}\n<<<END_TURN_{}>>>", t_idx + 1, dec, t_idx + 1);
                }
                let n = turns.len() as f64;
                eprintln!(
                    "Multi-Turn Summary ({} turns): avg_TTFT={:.1}ms | avg_dec={:.2} T/s | avg_steady={:.2} T/s | peak_VRAM={:.0} MiB | peak_RAM={:.0} MiB",
                    turns.len(), sum_ttft / n, sum_tps / n, sum_steady / n,
                    peak_vram as f64 / 1048576.0, peak_ram as f64 / 1048576.0,
                );
                return Ok(());
            }
            let runs = cli.runs.max(1);
            let mut best_tps = 0.0f64;
            let mut sum_tps = 0.0f64;
            let mut last_stats = None;
            let mut sample_out = String::new();
            for r in 0..runs {
                let mut sampler = Sampler::new(sampler_cfg.clone());
                let (gen_toks, stats) = generate(
                    &mut model,
                    draft_model.as_mut(),
                    &prompt_tokens,
                    cli.max_tokens,
                    &mut sampler,
                    spec_mode,
                    |_, _| {},
                )?;
                let tps = stats.decode_tps();
                if tps > best_tps {
                    best_tps = tps;
                }
                sum_tps += tps;
                eprintln!(
                    "[bench run {}/{}] TTFT: {:.0} ms ({:.1} T/s) | decode: {:.2} T/s (cold1-5: {:.2} | steady: {:.2}) | VRAM: {:.1}% | RAM: {:.1}% | NVMe: {:.1}%",
                    r + 1,
                    runs,
                    stats.ttft_ms,
                    stats.prompt_tps(),
                    tps,
                    stats.first5_tps(),
                    stats.steady_tps(),
                    stats.vram_hit_rate(),
                    stats.ram_hit_rate(),
                    stats.nvme_miss_rate(),
                );
                if r == runs - 1 {
                    sample_out = model.tokenizer.decode(&gen_toks);
                }
                last_stats = Some(stats);
            }
            println!("\n--- Sample Output ---\n{sample_out}\n---------------------");
            if let Some(st) = last_stats {
                st.print_summary(true);
                eprintln!("Bench Summary ({runs} runs): avg={:.2} T/s | peak={:.2} T/s", sum_tps / runs as f64, best_tps);
            }
            Ok(())
        }
        other => Err(format!("Unknown subcommand: {other}")),
    }
}

fn main() {
    if let Err(e) = run_main() {
        eprintln!("ERROR: {e}");
        std::process::exit(1);
    }
}
