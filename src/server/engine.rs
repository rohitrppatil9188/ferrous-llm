//! Drive the same forward passes as CLI non-speculative generation. Keep the
//! CUDA context and all recurrent, KV and expert state on the creating thread.
use super::{Job, STOP, Shared, api::Input, http, output::Reply};
use crate::{
    CliArgs, CudaContext, GpuKernels, LlmModel, LoadOptions, RunStats, Sampler, Tokenizer,
    deepseek::DeepSeekModel, qwen4::Qwen4Model, qwen35::Qwen35Model,
};
use crate::{
    elastic::{self, Layout},
    tiered::RamExpertCache,
};
use std::sync::{Arc, atomic::Ordering::Relaxed};
use std::time::{Duration, Instant};

enum Model {
    Standard(Box<LlmModel>),
    DeepSeek(Box<DeepSeekModel>),
    Hybrid(Box<Qwen35Model>),
    Q4(Box<Qwen4Model>),
}
impl Model {
    fn window(&mut self) -> elastic::Window<'_> {
        match self {
            Self::Standard(m) => m.cache_window(),
            Self::Q4(m) => m.cache_window(),
            Self::Hybrid(m) => m.cache_window(),
            Self::DeepSeek(m) => m.cache_window(),
        }
    }
    fn drain(&mut self, invalidate: bool) -> Result<(), String> {
        match self {
            Self::Standard(m) => {
                m.drain_transfers()?;
                if invalidate {
                    m.invalidate_kv_graphs();
                }
            }
            Self::Q4(m) => {
                m.drain_transfers()?;
                if invalidate {
                    m.invalidate_kv_graphs();
                }
            }
            Self::Hybrid(m) => m.cuda.sync()?,
            Self::DeepSeek(m) => m.cuda.sync()?,
        }
        Ok(())
    }
    fn ram_cache(&mut self) -> Option<&mut RamExpertCache> {
        match self {
            Self::Standard(m) => m.ram_exp_cache.as_mut(),
            Self::Q4(m) => m.cache_ram(),
            Self::DeepSeek(m) => m.cache_ram(),
            Self::Hybrid(_) => None,
        }
    }
    fn protected_slots(&self, batch: usize) -> usize {
        let (n, k) = match self {
            Self::Standard(m) => (m.cfg.n_experts, m.cfg.n_experts_used),
            Self::Q4(m) => (m.cfg.n_experts, m.cfg.n_experts_used),
            Self::DeepSeek(m) => (m.cfg.n_experts, m.cfg.n_experts_used),
            Self::Hybrid(_) => (0, 0),
        };
        (n.min(k * batch) + 4).max(16)
    }

    fn safe_batch(&self, requested: usize) -> Result<usize, String> {
        match self {
            Self::Standard(m) => fit_batch(
                requested,
                m.cfg.n_experts,
                m.cfg.n_experts_used,
                m.ram_exp_cache.as_ref().map_or(0, |c| c.capacity_slots()),
            ),
            Self::Q4(m) => fit_batch(
                requested,
                m.cfg.n_experts,
                m.cfg.n_experts_used,
                m.expert_slots(),
            ),
            Self::DeepSeek(m) => fit_batch(
                requested,
                m.cfg.n_experts,
                m.cfg.n_experts_used,
                m.expert_slots(),
            ),
            Self::Hybrid(_) => Ok(requested),
        }
    }
    fn tokenizer(&self) -> &Tokenizer {
        match self {
            Self::Standard(m) => &m.tokenizer,
            Self::DeepSeek(m) => &m.tokenizer,
            Self::Hybrid(m) => &m.tokenizer,
            Self::Q4(m) => &m.tokenizer,
        }
    }
    fn state(&self) -> (usize, usize, bool) {
        match self {
            Self::Standard(m) => (
                m.kv.pos,
                m.kv.max_seq,
                m.kv.conv_states.iter().any(Option::is_some),
            ),
            Self::DeepSeek(m) => (m.kv_pos, m.max_seq, false),
            Self::Hybrid(m) => (m.kv_pos, m.max_seq, true),
            Self::Q4(m) => (m.kv_pos, m.max_seq, true),
        }
    }
    fn rewind(&mut self, n: usize) -> Result<(), String> {
        if n == 0 {
            return match self {
                Self::Standard(m) => m.reset_cache(),
                Self::DeepSeek(m) => m.reset_cache(),
                Self::Hybrid(m) => m.reset_cache(),
                Self::Q4(m) => m.reset_cache(),
            };
        }
        if self.state().0 == n {
            return Ok(());
        }
        match self {
            Self::Standard(m) => m.rollback_kv(n),
            Self::DeepSeek(m) => m.kv_pos = n,
            _ => return Err("Recurrent state cannot rewind".into()),
        }
        Ok(())
    }
    fn forward(
        &mut self,
        ids: &[u32],
        decode: bool,
        greedy: bool,
        stats: &mut RunStats,
    ) -> Result<Option<u32>, String> {
        match self {
            Self::Standard(m) => Ok(m.forward_tokens(ids, decode, greedy, stats)?.0),
            Self::Q4(m) => Ok(m.forward_tokens(ids, decode, greedy, true, stats)?.0),
            Self::DeepSeek(m) => {
                m.forward_tokens(ids, stats)?;
                Ok(None)
            }
            Self::Hybrid(m) => {
                m.forward_tokens(ids, stats)?;
                Ok(None)
            }
        }
    }
    fn logits(&mut self) -> &mut [f32] {
        match self {
            Self::Standard(m) => m.logits_row_mut(0),
            Self::DeepSeek(m) => m.logits_row_mut(),
            Self::Hybrid(m) => m.logits_row_mut(),
            Self::Q4(m) => m.logits_row_mut(0),
        }
    }
}

// Larger input blocks share expert pages across tokens. Only the standard
// MoE path splits CPU jobs and CUDA launches into bounded subgroups.
fn check_prefill_width(
    width: usize,
    arch: &str,
    adaptive: bool,
    batched: bool,
) -> Result<(), String> {
    if width <= 16 || (width <= 64 && adaptive && batched && matches!(arch, "lfm2moe" | "qwen3moe"))
    {
        return Ok(());
    }
    Err(
        "Use --max-batch 0..16, or up to 64 with --adaptive --batch-prefill on LFM2 or Qwen3 MoE"
            .into(),
    )
}

// Preserve a close recurrent checkpoint when a client may omit reasoning
// on continuation. Never bisect a step already issued to the GPU.
fn prompt_end(offset: usize, width: usize, len: usize, checkpoint: Option<usize>) -> usize {
    let end = (offset + width).min(len);
    if width > 16
        && let Some(n) = checkpoint
        && offset + 16 < n
        && n < end
    {
        n
    } else {
        end
    }
}

// All CPU jobs in a layer stay protected through the final Direct I/O wave.
fn fit_batch(
    requested: usize,
    experts: usize,
    top_k: usize,
    slots: usize,
) -> Result<usize, String> {
    if experts == 0 {
        return Ok(requested);
    }
    if top_k > 16 {
        return Err("Server supports at most 16 routed experts per token".into());
    }
    if top_k == 0 || top_k > experts || slots < top_k {
        return Err("Cannot hold one routed token in expert cache".into());
    }
    Ok(if slots >= experts {
        requested
    } else {
        requested.min(slots / top_k)
    })
}

// Keep one input token for fresh logits. Position alone cannot restore a
// convolution or delta network, so those models only resume exact extensions.
fn reusable(cached: &[u32], pos: usize, input: &[u32], recurrent: bool) -> usize {
    if cached.len() != pos {
        return 0;
    }
    let n = cached
        .iter()
        .zip(input)
        .take_while(|(a, b)| a == b)
        .count()
        .min(input.len().saturating_sub(1));
    if recurrent && n != pos { 0 } else { n }
}

pub(super) struct Engine {
    layout: Option<Layout>,
    ram_cap: usize,
    last_budget: Instant,
    thermal: Option<super::thermal::Guard>,
    checkpoint: Option<(usize, Vec<Vec<u8>>)>,
    model: Model,
    cached: Vec<u32>,
    cuda: Arc<CudaContext>,
    batch: usize,
    batch_prefill: bool,
    auto_spec: bool,
    spec_width: usize,
    batched: usize,
    pub(super) limit: usize,
    think: Option<bool>,
}
fn budget(request: usize, free: usize, reserve: usize) -> usize {
    let available = free.saturating_sub(reserve);
    if request == 0 {
        available
    } else {
        request.min(available)
    }
}
impl Drop for Engine {
    fn drop(&mut self) {
        if let Some(layout) = &mut self.layout {
            // The host aliases are used only by the standard Qwen3 path.
            // Finish all reads and invalidate their graphs before unpinning.
            if self.cuda.sync().is_ok() {
                if let Model::Standard(model) = &mut self.model {
                    model.invalidate_kv_graphs();
                }
                layout.release_mapped(&self.cuda);
            }
        }
    }
}
impl Engine {
    pub fn load(
        cli: &CliArgs,
        arch: &str,
        cuda: Arc<CudaContext>,
        kernels: Arc<GpuKernels>,
    ) -> Result<Self, String> {
        let thermal = cli
            .server
            .thermal_guard
            .then(super::thermal::Guard::new)
            .transpose()?;
        check_prefill_width(
            cli.max_batch,
            arch,
            cli.server.adaptive,
            cli.server.batch_prefill,
        )?;
        let (ram, total) = super::ram();
        if cli.server.batch_prefill
            && !cli.server.adaptive
            && !matches!(arch, "lfm2" | "lfm2moe" | "qwen3" | "qwen3moe")
        {
            return Err("--batch-prefill requires LFM2 or Qwen3".into());
        }
        let free = cuda.mem_info()?.0 >> 20;
        // Leave extra room for the client starting after model load, pinned
        // staging, the tokenizer and the bounded set of outstanding HTTP bodies.
        let adaptive = cli.server.adaptive;
        let ram_extra = if adaptive {
            512 + 4 * cli.server.queue
        } else {
            1792
        };
        let ram_cache_mb = budget(cli.ram_mb, ram, super::reserve(total) + ram_extra);
        let vram_budget_mb = budget(cli.vram_mb, free, if adaptive { 360 } else { 448 });
        if ram_cache_mb < 512 || vram_budget_mb < 512 {
            return Err("Insufficient headroom for server (need at least 512 MiB per budget after reserves)".into());
        }
        cuda.limit_allocations(vram_budget_mb << 20);
        let batch = if cli.max_batch == 0 { 8 } else { cli.max_batch };
        let opts = LoadOptions {
            max_ctx: if adaptive {
                cli.ctx.min(elastic::INITIAL)
            } else {
                cli.ctx
            },
            vram_budget_mb,
            ram_cache_mb,
            cpu_threads: cli.threads,
            // Also sizes the two indirect GPU control buffers. Even a single
            // decode token can route to more experts than the prefill width.
            max_batch: batch.max(8),
            decode_batch: 1,
            force_cpu_only: false,
            fixed_experts: !adaptive || cli.server.stable,
            elastic: adaptive,
            lookahead: cli.server.lookahead,
            backing: cli.server.backing,
            context_limit: cli.ctx,
            preload: cli.preload,
        };
        let path = &cli.model;
        let mut model = match arch {
            "deepseek2" => Model::DeepSeek(Box::new(DeepSeekModel::load(
                path,
                cuda.clone(),
                kernels,
                &opts,
            )?)),
            "qwen35" => Model::Hybrid(Box::new(Qwen35Model::load(
                path,
                cuda.clone(),
                kernels,
                &opts,
            )?)),
            "qwen4exp" => Model::Q4(Box::new(Qwen4Model::load(
                path,
                cli.ple_path.as_deref(),
                None,
                false,
                cuda.clone(),
                kernels,
                &opts,
            )?)),
            _ => Model::Standard(Box::new(LlmModel::load(
                path,
                cuda.clone(),
                kernels,
                &opts,
            )?)),
        };
        let requested = batch;
        let batch = model.safe_batch(batch)?;
        if requested > 16 || requested != batch {
            eprintln!("[prefill] Requested {requested} tokens per block, using {batch}");
        }
        let auto_spec = cli.spec == "auto"
            && matches!(arch, "lfm2" | "qwen3")
            && matches!(&model, Model::Standard(m) if m.cfg.n_experts==0 && m.tok_emb_gpu_ptr!=0);
        if cli.spec == "auto" && !auto_spec {
            eprintln!(
                "[verify] Using conventional decoding. This model has no eligible dense verification path."
            );
        }
        let limit = if adaptive {
            cli.ctx
        } else {
            model.state().1.min(cli.ctx)
        };
        let layout = if adaptive {
            Some(Layout::new(
                model.window(),
                &cuda,
                vram_budget_mb << 20,
                limit,
                matches!(arch, "qwen3" | "qwen3moe"),
            )?)
        } else {
            None
        };
        Ok(Self {
            layout,
            ram_cap: cli.ram_mb,
            last_budget: Instant::now(),
            thermal,
            checkpoint: None,
            model,
            cached: Vec::new(),
            cuda,
            batch,
            auto_spec,
            spec_width: batch.min(1 + cli.spec_k.min(4)),
            batch_prefill: cli.server.batch_prefill,
            batched: 0,
            limit,
            think: cli.think,
        })
    }
    // Only the inference owner may resize. A 250ms cadence also runs
    // between idle waits, so a pressure event can recover without a request.
    pub fn maintain(&mut self) -> Result<(), String> {
        if self.layout.is_none() || self.last_budget.elapsed() < Duration::from_millis(250) {
            return Ok(());
        }
        self.last_budget = Instant::now();
        let (free, total) = super::ram();
        let floor = self.model.protected_slots(self.batch);
        let Some(cache) = self.model.ram_cache() else {
            return Ok(());
        };
        let n = cache.target(free, super::reserve(total), self.ram_cap, floor);
        if n != cache.capacity_slots() {
            let shrinking = n < cache.capacity_slots();
            self.model.drain(false)?;
            if shrinking && let Model::Standard(m) = &mut self.model {
                m.drop_backups();
            }
            self.model.ram_cache().unwrap().rebalance(n)?;
        }
        Ok(())
    }

    fn ensure_context(&mut self, needed: usize, reset: bool) -> Result<(), Failure> {
        let Some(layout) = &mut self.layout else {
            return Ok(());
        };
        let old = self.model.state().1;
        let capacity = elastic::target(old, needed, layout.limit, reset);
        if capacity == old {
            return Ok(());
        }
        self.model.drain(true)?;
        let (ram, total) = super::ram();
        let mut spare = ram.saturating_sub(super::reserve(total) + 384) << 20;
        let need = layout.host_growth(capacity);
        if need > spare {
            let floor = self.model.protected_slots(self.batch);
            if let Model::Standard(m) = &mut self.model {
                m.drop_backups();
            }
            if let Some(cache) = self.model.ram_cache() {
                cache.release_for_context(need - spare, floor)?;
                spare = super::ram().0.saturating_sub(super::reserve(total) + 384) << 20;
            }
        }
        if !layout.resize(self.model.window(), &self.cuda, capacity, spare)? {
            return Err(Failure::Unavailable(
                "Not enough memory to resize the context safely".into(),
            ));
        }
        Ok(())
    }

    pub fn refresh(&self, shared: &Shared) -> bool {
        let free = self.cuda.mem_info().map(|v| v.0 >> 20).unwrap_or(0);
        shared.vram.store(free, Relaxed);
        shared.healthy()
    }
    pub fn handle(&mut self, mut job: Job, shared: &Shared) -> Result<(), String> {
        let mut streaming = false;
        let result = self.generate(&mut job, shared, &mut streaming);
        if let Some(guard) = &mut self.thermal {
            guard.finish();
        }
        if let Err(e) = result {
            // Never assume a partially executed forward pass is safe to resume.
            self.cached.clear();
            self.checkpoint = None;
            match e {
                Failure::Gone => {
                    shared.cancelled.fetch_add(1, Relaxed);
                    eprintln!("[serve] client disconnected, generation cancelled");
                }
                Failure::Engine(ref msg) | Failure::Unavailable(ref msg) => {
                    eprintln!("[serve] {msg}");
                    let fatal = matches!(e, Failure::Engine(_));
                    if fatal {
                        STOP.store(true, Relaxed);
                    }
                    let msg = "Generation unavailable. Check memory, cooling and server log.";
                    let _ = super::output::fail(
                        &mut job.socket,
                        job.request.protocol,
                        streaming,
                        503,
                        msg,
                    );
                    if fatal {
                        return Err("Model execution failed, restart required".into());
                    }
                }
            }
        }
        Ok(())
    }
    fn guard(&mut self, shared: &Shared, s: &std::net::TcpStream) -> Result<(), Failure> {
        if http::disconnected(s) {
            return Err(Failure::Gone);
        }
        if let Some(guard) = &mut self.thermal {
            guard
                .check(|| STOP.load(Relaxed) || http::disconnected(s))
                .map_err(|msg| {
                    if http::disconnected(s) {
                        Failure::Gone
                    } else {
                        Failure::Unavailable(msg.into())
                    }
                })?;
        }
        self.maintain()?;
        if STOP.load(Relaxed) || !self.refresh(shared) {
            return Err(Failure::Unavailable(
                "Stopping or insufficient headroom".into(),
            ));
        }
        Ok(())
    }
    fn generate(
        &mut self,
        job: &mut Job,
        shared: &Shared,
        streaming: &mut bool,
    ) -> Result<(), Failure> {
        let start = Instant::now();
        let wait = job.enqueued.elapsed();
        let s = &mut job.socket;
        self.guard(shared, s)?;
        let r = &mut job.request;
        let chat = matches!(r.input, Input::Chat { .. });
        let (text, style) =
            match r
                .input
                .render(self.model.tokenizer(), r.think.or(self.think), &r.tools)
            {
                Ok(v) => v,
                Err(e) => {
                    http::error(s, 400, e);
                    return Ok(());
                }
            };
        if !bounded_prompt(&text, self.model.tokenizer()) {
            http::error(s, 400, "Prompt exceeds tokenizer work limit");
            return Ok(());
        }
        let input = self.model.tokenizer().encode(&text, None);
        if r.protocol == super::api::Protocol::Count {
            http::send(
                s,
                200,
                &format!(r#"{{"input_tokens":{}}}"#, input.len()),
                false,
            )?;
            return Ok(());
        }
        let available = self.limit.saturating_sub(input.len());
        let max = r.max.unwrap_or(available.min(512));
        if input.is_empty() || max == 0 || max > available {
            http::error(
                s,
                400,
                "Empty input or prompt plus requested tokens exceeds context",
            );
            return Ok(());
        }
        let (pos, _, recurrent) = self.model.state();
        // Only batch full blocks before the first assistant response. Cold
        // replay and cache extension then agree on every decode boundary.
        let fast = self.layout.is_some();
        let batched = if fast {
            0
        } else if chat && self.batch_prefill && self.batch > 1 {
            let before = text
                .split_once("<|im_start|>assistant\n")
                .map(|(l, _)| l)
                .unwrap_or("");
            if before.is_empty() {
                0
            } else {
                let prefix = self.model.tokenizer().encode(before, None);
                let common = prefix
                    .iter()
                    .zip(&input)
                    .take_while(|(a, b)| a == b)
                    .count();
                common.min(input.len() - 1) / self.batch * self.batch
            }
        } else {
            0
        };
        let mut reused = if chat && self.batched == batched {
            reusable(&self.cached, pos, &input, recurrent)
        } else {
            0
        };
        if reused < batched {
            reused = 0;
        }
        self.batched = batched;
        // OpenCode can omit the reasoning on tool follow-ups. The prefix
        // is still reusable if we retained its exact convolution state.
        if let Some((n, snap)) = self.checkpoint.take() {
            if fast
                && chat
                && reused == 0
                && n < input.len()
                && n <= pos
                && self.cached.get(..n) == input.get(..n)
            {
                if let Model::Standard(m) = &mut self.model {
                    m.restore_conv_states(&snap)?;
                    m.rollback_kv(n);
                    reused = n;
                }
            }
        }
        self.model.rewind(reused)?;
        self.ensure_context(input.len(), reused == 0)?;
        self.cached.truncate(reused);
        let mut answer = Reply::new(
            job.id,
            &shared.model,
            r,
            chat && text.ends_with("<think>"),
            style,
        );
        let mut sampler = Sampler::new(r.sampling.clone());
        // GPU argmax discards the rest of the logits. A history penalty
        // must run before argmax, including at zero temperature.
        let greedy = sampler.cfg.temperature <= 1e-6
            && (sampler.cfg.repeat_penalty == 1. || sampler.cfg.repeat_last_n == 0);
        let mut stats = RunStats::default();
        self.guard(shared, s)?;
        answer.start(s, input.len())?;
        // Long prefill, reasoning and buffered tool calls can all be silent.
        let mut last_ping = std::time::Instant::now();
        let mut ping = |s: &mut std::net::TcpStream| -> std::io::Result<()> {
            if r.stream && last_ping.elapsed().as_secs() >= 10 {
                use std::io::Write;
                s.write_all(b": keep-alive\n\n")?;
                last_ping = std::time::Instant::now();
            }
            Ok(())
        };
        *streaming = r.stream;
        let mut arg = None;
        let mut offset = reused;
        // On a tool follow-up the rendered history may lose the <think>
        // marker and the forced call prefix. Save the previous whole block
        // before the template suffix, never a guessed convolution position.
        let checkpoint = if fast && chat && recurrent && input.len() >= 64 {
            Some(input.len().saturating_sub(16).max(reused))
        } else {
            None
        };
        let mut progress = Instant::now();
        while offset < input.len() {
            let decode = if fast && self.batch_prefill {
                input.len() - offset == 1
            } else {
                chat && offset >= batched
            };
            let width = if decode { 1 } else { self.batch };
            let end = prompt_end(offset, width, input.len(), checkpoint);
            if checkpoint.is_some_and(|n| offset <= n && n < end)
                && let Model::Standard(m) = &self.model
            {
                let bytes =
                    m.kv.conv_states
                        .iter()
                        .flatten()
                        .map(|b| b.bytes)
                        .sum::<usize>();
                if bytes > 0 && bytes <= 8 * 1024 * 1024 {
                    self.checkpoint = Some((offset, m.snapshot_conv_states()?));
                }
            }
            let chunk = &input[offset..end];
            offset = end;
            self.guard(shared, s)?;
            ping(s)?;
            let last = self.cached.len() + chunk.len() == input.len();
            if fast
                && !last
                && !decode
                && let Model::Standard(m) = &mut self.model
            {
                m.prefill_block(chunk, &mut stats)?;
            } else {
                arg = self
                    .model
                    .forward(chunk, decode, !last || greedy, &mut stats)?;
            }
            self.cached.extend_from_slice(chunk);
            if fast && progress.elapsed().as_secs() >= 30 {
                eprintln!(
                    "[prefill] request {} {}/{} reused={} elapsed={:.2}s rate={:.2} tok/s",
                    job.id,
                    offset,
                    input.len(),
                    reused,
                    start.elapsed().as_secs_f64(),
                    (offset - reused) as f64 / start.elapsed().as_secs_f64()
                );
                progress = Instant::now();
            }
        }
        let prefill = start.elapsed();
        let prefill_disk = stats.tier2_nvme_misses;
        let prefill_bytes = stats.nvme_bytes_read;
        let prefill_cpu = stats.prompt_cpu_experts_s;
        let mut stats = RunStats::default();
        let decode_start = Instant::now();
        let mut stopped = false;
        let mut count = 0;
        let mut steps = 0;
        let mut verifier = super::verify::Verifier::new();
        let auto =
            self.auto_spec && greedy && sampler.cfg.repeat_penalty == 1. && self.spec_width >= 2;
        if let Model::Standard(m) = &mut self.model {
            m.start_reply();
        }
        for i in 0..max {
            self.guard(shared, s)?;
            ping(s)?;
            let token = arg.unwrap_or_else(|| sampler.sample(self.model.logits(), &self.cached));
            if self.model.tokenizer().is_stop(token) {
                stopped = true;
                break;
            }
            count += 1;
            let t = self.model.tokenizer();
            let bytes = match t.vocab.get(token as usize).map(String::as_str) {
                Some(marker @ (super::tools::LFM_START | super::tools::LFM_END))
                    if style == Some(super::tools::Style::Liquid) =>
                {
                    marker.as_bytes().to_vec()
                }
                _ => t.decode_token_bytes(token),
            };
            if answer.token(s, &bytes)? {
                stopped = true;
                break;
            }
            if i + 1 == max {
                break;
            }
            self.guard(shared, s)?;
            if let Some(next) = verifier.pending.pop_front() {
                arg = Some(next);
                steps += 1;
                continue;
            }
            self.ensure_context(self.cached.len() + 1, false)?;
            if auto && let Model::Standard(m) = &mut self.model {
                arg = Some(verifier.step(
                    m,
                    &mut self.cached,
                    token,
                    self.spec_width,
                    max - i - 1,
                    shared.vram.load(Relaxed),
                    &mut stats,
                )?);
                steps += 1;
                continue;
            }
            arg = self.model.forward(&[token], true, greedy, &mut stats)?;
            // Only actual model inputs advance KV. Never add a sampled but unprocessed token.
            self.cached.push(token);
            steps += 1;
        }
        // A user stop string can end the stream inside an accepted block.
        // Do not expose unconsumed recurrent state to the next request.
        if !verifier.pending.is_empty() {
            self.cached.clear();
            self.checkpoint = None;
            self.model.rewind(0)?;
        }
        if self.model.state().0 != self.cached.len() {
            return Err(Failure::Engine("Inconsistent KV position".into()));
        }
        if !chat {
            self.cached.clear()
        }
        let seconds = decode_start.elapsed().as_secs_f64();
        answer.finish(s, input.len(), reused, count, stopped)?;
        if auto {
            let v = &verifier.trial;
            eprintln!(
                "[verify] request {} blocks={} proposals={} accepted={} rejected_blocks={} verify_ms={:.3} fallback={} memory_skips={}",
                job.id,
                v.attempts,
                v.drafted,
                v.accepted,
                verifier.rejected,
                v.verify_ns as f64 / 1e6,
                v.stopped,
                verifier.memory_skips
            );
        }
        if let Model::Standard(m) = &self.model {
            m.report_experts(job.id);
        }
        eprintln!(
            "[time] request {} queue_ms={} prefill_ms={} decode_ms={:.1} decode_tps={:.2} kv_capacity={} gpu={} ram={} disk={} promoted={} expert_io_mib={:.1} cpu_ms={:.1} io_ms={:.1} trunk_ms={:.1} prefill_disk={} prefill_expert_mib={:.1} prefill_cpu_ms={:.1}",
            job.id,
            wait.as_millis(),
            prefill.as_millis(),
            seconds * 1000.,
            steps as f64 / seconds.max(1e-9),
            self.model.state().1,
            stats.tier0_vram_hits,
            stats.tier1_ram_hits,
            stats.tier2_nvme_misses,
            stats.vram_promotions,
            stats.nvme_bytes_read as f64 / 1048576.,
            stats.t_cpu_experts_s * 1000.,
            stats.t_nvme_io_s * 1000.,
            stats.t_gpu_trunk_s * 1000.,
            prefill_disk,
            prefill_bytes as f64 / 1048576.,
            prefill_cpu * 1000.
        );

        eprintln!(
            "[serve] request {} prompt={} reused={} completion={}",
            job.id,
            input.len(),
            reused,
            count
        );
        Ok(())
    }
}
// The Part 1 BPE encoder scans a piece repeatedly. Bound that work before
// occupying the sole inference thread, without splitting or altering tokens.
fn bounded_prompt(text: &str, t: &Tokenizer) -> bool {
    if text.len() > 512 * 1024 || (t.is_spm && text.len() > 128 * 1024) {
        return false;
    }
    if t.is_spm {
        return true;
    }
    let mut work = 0;
    for piece in crate::tokenizer::pretokenize_with_kind(text, t.pre_kind) {
        if piece.len() > 2048 {
            return false;
        }
        work += piece.len() * piece.len();
        if work > 16 * 1024 * 1024 {
            return false;
        }
    }
    true
}
enum Failure {
    Gone,
    Unavailable(String),
    Engine(String),
}
impl From<String> for Failure {
    fn from(s: String) -> Self {
        Self::Engine(s)
    }
}
impl From<std::io::Error> for Failure {
    fn from(_: std::io::Error) -> Self {
        Self::Gone
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prompt_blocks_keep_a_close_checkpoint_without_losing_tokens() {
        for len in 64..=259 {
            for width in [1, 8, 16, 17, 31, 32, 48, 64] {
                for start in [0, 31, len - 17, len - 1] {
                    let checkpoint = (len - 16).max(start);
                    let mut p = start;
                    let mut saved = None;
                    while p < len {
                        let end = prompt_end(p, width, len, Some(checkpoint));
                        assert!(p < end && end <= len && end - p <= width);
                        if p <= checkpoint && checkpoint < end {
                            assert!(saved.replace(p).is_none());
                        }
                        p = end;
                    }
                    assert_eq!(p, len);
                    assert!(len - saved.unwrap() <= 32);
                    assert_eq!(
                        prompt_end(start, width, len, None),
                        (start + width).min(len)
                    );
                }
            }
        }
    }
    #[test]
    fn wide_prefill_is_scoped_and_memory_limited() {
        for arch in ["qwen3moe", "lfm2moe"] {
            for width in [17, 31, 32, 63, 64] {
                assert!(check_prefill_width(width, arch, true, true).is_ok());
                assert!(check_prefill_width(width, arch, true, false).is_err());
                assert!(check_prefill_width(width, arch, false, true).is_err());
            }
            assert!(check_prefill_width(65, arch, true, true).is_err());
        }
        for arch in [
            "qwen4exp",
            "deepseek2",
            "lfm2",
            "qwen3",
            "qwen35",
            "unknown",
        ] {
            assert!(check_prefill_width(16, arch, false, false).is_ok());
            assert!(check_prefill_width(17, arch, true, true).is_err());
        }
        assert_eq!(fit_batch(128, 128, 8, 96), Ok(12));
        assert_eq!(fit_batch(128, 32, 4, 32), Ok(128));
    }
    #[test]
    fn protect_entire_routed_batch() {
        assert_eq!(fit_batch(16, 128, 8, 17), Ok(2));
        assert_eq!(fit_batch(16, 32, 4, 32), Ok(16));
        assert_eq!(fit_batch(8, 0, 0, 0), Ok(8));
        assert!(fit_batch(8, 128, 8, 7).is_err());
        assert!(fit_batch(8, 128, 0, 16).is_err());
        assert!(fit_batch(8, 128, 17, 128).is_err());
    }
    #[test]
    fn cache_boundaries() {
        let c = &[1, 2, 3];
        for (pos, input, recurrent, expected) in [
            (3, &[1, 2, 3, 4][..], true, 3),
            (3, &[1, 2, 4], true, 0),
            (3, c, true, 0),
            (3, &[1, 2, 4], false, 2),
            (3, c, false, 2),
            (3, &[1, 2], false, 1),
            (2, c, false, 0),
            (0, &[], false, 0),
        ] {
            assert_eq!(reusable(c, pos, input, recurrent), expected)
        }
    }
    #[test]
    fn bounds() {
        assert_eq!(budget(0, 4000, 448), 3552);
        assert_eq!(budget(usize::MAX, 2048, 2560), 0);
        assert_eq!(budget(4096, 6000, 2560), 3440);
        assert_eq!(budget(1024, 6000, 2560), 1024);
    }
}
