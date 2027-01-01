use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use crate::cuda::{CuDevicePtr, CudaContext, GpuBuf, PinnedBuf};
use crate::gguf::{GgufFile, TensorInfo};
use crate::gpu_ops::{GpuKernels, MoeDownArgs16, MoeGateUpArgs16};
use crate::model::{GpuWeight, LoadOptions};
use crate::profiler::{RunStats, dur_s, get_process_ram_bytes, get_system_ram_bytes};
use crate::quant::{
    CpuPool, CpuQ8Block, GgmlType, dequantize_row, quantize_f32_to_cpu_q8,
    vec_dot_quant_2row_b1_dispatched, vec_dot_quant_multi_dispatched,
};
use crate::sampler::Sampler;
use crate::tiered::{
    DirectNvmeReader, DirectReadRaw, DirectReadReq, ExpertDiskLoc, ExpertKey,
    RamExpertCache, VramExpertCache, VramExpertPtrs,
};
use crate::tokenizer::Tokenizer;

/// Qwen3.5 / Qwen3.6 MoE (`general.architecture = qwen35moe`):
/// Hybrid 3:1 Gated DeltaNet + Full Gated Attention trunk (identical to `qwen35`),
/// with 100% MoE FFN (routed top-K + sigmoid-gated shared expert) on every layer,
/// executed on ferrous-llm's 3-tier VRAM / RAM / NVMe expert engine.
#[derive(Debug, Clone)]
pub struct Qwen35MoeConfig {
    pub n_layers_all: usize,
    pub n_layers: usize,
    pub dim: usize,
    pub expert_ffn_dim: usize,
    pub shexp_ffn_dim: usize,
    pub vocab_size: usize,
    pub context_length: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_base: f32,
    pub rms_eps: f32,
    pub ssm_conv_kernel: usize,
    pub ssm_d_state: usize,
    pub ssm_n_group: usize, // H_k
    pub ssm_dt_rank: usize, // H_v
    pub ssm_d_inner: usize, // H_v * d_state
    pub is_recurrent: Vec<bool>,
    pub n_experts: usize,
    pub n_experts_used: usize,
    pub expert_weights_scale: f32,
}

impl Qwen35MoeConfig {
    pub fn from_gguf(g: &GgufFile) -> Result<Self, String> {
        let p = "qwen35moe";
        let n_layers_all = g
            .get_u32(&format!("{p}.block_count"))
            .ok_or("missing qwen35moe.block_count")? as usize;
        let nextn = g.get_u32(&format!("{p}.nextn_predict_layers")).unwrap_or(0) as usize;
        let n_layers = n_layers_all.saturating_sub(nextn);
        let dim = g
            .get_u32(&format!("{p}.embedding_length"))
            .ok_or("missing qwen35moe.embedding_length")? as usize;
        let n_heads = g
            .get_u32(&format!("{p}.attention.head_count"))
            .ok_or("missing qwen35moe.attention.head_count")? as usize;
        let n_kv_heads = g.get_u32(&format!("{p}.attention.head_count_kv")).unwrap_or(2) as usize;
        let head_dim = g.get_u32(&format!("{p}.attention.key_length")).unwrap_or(256) as usize;
        let rope_dim = g.get_u32(&format!("{p}.rope.dimension_count")).unwrap_or(64) as usize;
        let rope_base = g.get_f32(&format!("{p}.rope.freq_base")).unwrap_or(10_000_000.0);
        let rms_eps = g
            .get_f32(&format!("{p}.attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-6);
        let context_length = g.get_u32(&format!("{p}.context_length")).unwrap_or(262_144) as usize;

        let n_experts = g
            .get_u32(&format!("{p}.expert_count"))
            .ok_or("missing qwen35moe.expert_count")? as usize;
        let n_experts_used = g
            .get_u32(&format!("{p}.expert_used_count"))
            .ok_or("missing qwen35moe.expert_used_count")? as usize;
        let expert_ffn_dim = g
            .get_u32(&format!("{p}.expert_feed_forward_length"))
            .ok_or("missing qwen35moe.expert_feed_forward_length")? as usize;
        let shexp_ffn_dim = g
            .get_u32(&format!("{p}.expert_shared_feed_forward_length"))
            .unwrap_or(expert_ffn_dim as u32) as usize;
        let expert_weights_scale = g.get_f32(&format!("{p}.expert_weights_scale")).unwrap_or(1.0);

        let ssm_conv_kernel = g.get_u32(&format!("{p}.ssm.conv_kernel")).unwrap_or(4) as usize;
        let ssm_d_state = g.get_u32(&format!("{p}.ssm.state_size")).unwrap_or(128) as usize;
        let ssm_n_group = g.get_u32(&format!("{p}.ssm.group_count")).unwrap_or(16) as usize;
        let ssm_dt_rank = g.get_u32(&format!("{p}.ssm.time_step_rank")).unwrap_or(32) as usize;
        let ssm_d_inner = g
            .get_u32(&format!("{p}.ssm.inner_size"))
            .unwrap_or((ssm_dt_rank * ssm_d_state) as u32) as usize;

        if n_layers == 0 || dim == 0 || n_heads == 0 || n_kv_heads == 0 || n_experts == 0 || n_experts_used == 0 {
            return Err(format!(
                "Invalid qwen35moe dimensions: L={n_layers} D={dim} H={n_heads}/{n_kv_heads} MoE={n_experts}x{n_experts_used}"
            ));
        }
        if head_dim == 0 || head_dim > 256 || rope_dim > head_dim {
            return Err(format!(
                "Unsupported qwen35moe attention dims: head_dim={head_dim}, rope_dim={rope_dim}"
            ));
        }
        if ssm_conv_kernel != 4 || ssm_d_state != 128 || ssm_n_group == 0 || ssm_dt_rank == 0 {
            return Err(format!(
                "Unsupported qwen35moe SSM: conv_kernel={ssm_conv_kernel} d_state={ssm_d_state} H_k={ssm_n_group} H_v={ssm_dt_rank}"
            ));
        }
        if ssm_d_inner != ssm_dt_rank * ssm_d_state {
            return Err(format!(
                "qwen35moe ssm_d_inner ({ssm_d_inner}) != H_v ({ssm_dt_rank}) * d_state ({ssm_d_state})"
            ));
        }

        let is_recurrent = if let Some(arr) = g.get_bool_arr(&format!("{p}.attention.recurrent_layers")) {
            if arr.len() < n_layers {
                return Err(format!(
                    "Invalid qwen35moe.attention.recurrent_layers len ({}) < n_layers ({n_layers})",
                    arr.len()
                ));
            }
            arr
        } else {
            let interval = g.get_u32(&format!("{p}.full_attention_interval")).unwrap_or(4) as usize;
            if interval == 0 {
                return Err("Invalid qwen35moe.full_attention_interval=0".into());
            }
            (0..n_layers_all).map(|i| i < n_layers && ((i + 1) % interval != 0)).collect()
        };

        let emb = g.tensor("token_embd.weight")?;
        if emb.dims.len() < 2 {
            return Err(format!(
                "Corrupted qwen35moe token_embd.weight: expected 2D, got {}D",
                emb.dims.len()
            ));
        }
        let vocab_size = emb.dims[1] as usize;

        Ok(Self {
            n_layers_all,
            n_layers,
            dim,
            expert_ffn_dim,
            shexp_ffn_dim,
            vocab_size,
            context_length,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_dim,
            rope_base,
            rms_eps,
            ssm_conv_kernel,
            ssm_d_state,
            ssm_n_group,
            ssm_dt_rank,
            ssm_d_inner,
            is_recurrent,
            n_experts,
            n_experts_used,
            expert_weights_scale,
        })
    }

    #[inline]
    pub fn conv_dim(&self) -> usize {
        2 * self.ssm_n_group * self.ssm_d_state + self.ssm_d_inner
    }
}

enum GdnQkvProj {
    Fused(GpuWeight),
    Separate { qkv: GpuWeight, gate: GpuWeight },
}

enum GdnBaProj {
    Fused(GpuWeight),
    Separate { beta: GpuWeight, alpha: GpuWeight },
}

enum Qwen35MoeMixer {
    Gdn {
        gdn_idx: usize,
        qkv_proj: GdnQkvProj,
        ba_proj: GdnBaProj,
        conv1d: GpuBuf,   // [4, conv_dim] F32
        ssm_dt: GpuBuf,   // [H_v] F32
        ssm_a: GpuBuf,    // [H_v] F32
        ssm_norm: GpuBuf, // [d_state] F32
        ssm_out: GpuWeight,
    },
    FullAttn {
        attn_idx: usize,
        wq: GpuWeight, // [dim, n_heads * head_dim * 2] ([Q|gate] interleaved per head)
        wk: GpuWeight,
        wv: GpuWeight,
        wo: GpuWeight,
        q_norm: GpuBuf,
        k_norm: GpuBuf,
    },
}

struct Qwen35MoeLayer {
    attn_norm: GpuBuf,
    post_attn_norm: GpuBuf, // GGUF blk.{l}.post_attention_norm.weight (used before MoE FFN)
    mixer: Qwen35MoeMixer,
    router: GpuWeight, // ffn_gate_inp [n_experts, dim] F32
    shexp_gate: GpuBuf, // ffn_gate_inp_shexp [dim] F32
    shexp_gate_w: GpuWeight,
    shexp_up_w: GpuWeight,
    shexp_down_w: GpuWeight,
    gate_ty: GgmlType,
    up_ty: GgmlType,
    down_ty: GgmlType,
    expert_locs: Vec<ExpertDiskLoc>,
}

struct GdnState {
    s_state: GpuBuf, // [H_v, d_state, d_state] F32
    conv: GpuBuf,    // [3, conv_dim] F32
}

struct Qwen35MoeScratch {
    max_batch: usize,
    x: GpuBuf,
    x_norm: GpuBuf,
    x_q8: GpuBuf,
    qkv: GpuBuf,
    z: GpuBuf,
    ba: GpuBuf,
    beta_tmp: GpuBuf,
    alpha_tmp: GpuBuf,
    conv_out: GpuBuf,
    gdn_out: GpuBuf,
    ssm_q8: GpuBuf,
    attn_q: GpuBuf,
    attn_gate: GpuBuf,
    attn_k: GpuBuf,
    attn_v: GpuBuf,
    router_out: GpuBuf,
    h_router: PinnedBuf,
    gate: GpuBuf,
    up: GpuBuf,
    mid_q8: GpuBuf,
    moe_acc: GpuBuf,
    moe_tmp: GpuBuf,
    shexp_out: GpuBuf,
    cpu_delta_gpu: GpuBuf,
    h_cpu_delta: PinnedBuf,
    h_x: PinnedBuf,
    logits: GpuBuf,
    h_logits: PinnedBuf,
    cpu_x_f32: Vec<f32>,
    cpu_q8_x: Vec<Vec<CpuQ8Block>>,
    cpu_gate: Vec<f32>,
    cpu_q8_mid: Vec<Vec<CpuQ8Block>>,
}

pub struct Qwen35MoeModel {
    pub gguf: GgufFile,
    pub cfg: Qwen35MoeConfig,
    pub tokenizer: Tokenizer,
    pub cuda: Arc<CudaContext>,
    pub kernels: Arc<GpuKernels>,
    cpu_pool: Arc<CpuPool>,
    tok_emb_info: TensorInfo,
    output_norm: GpuBuf,
    output_weight: GpuWeight,
    layers: Vec<Qwen35MoeLayer>,
    gdn_states: Vec<GdnState>,
    attn_k_caches: Vec<GpuBuf>,
    attn_v_caches: Vec<GpuBuf>,
    scratch: Qwen35MoeScratch,
    vram_exp_cache: VramExpertCache,
    ram_exp_cache: RamExpertCache,
    nvme_reader: DirectNvmeReader,
    pending_demote: Option<(usize, ExpertKey, ExpertDiskLoc)>, // (ram_slot, evicted_key, loc) for async D2H
    trunk_vram_bytes_per_tok: u64,
    pub kv_pos: usize,
    pub max_seq: usize,
    pub peak_vram_bytes: usize,
}

#[inline]
fn q8_1_row_bytes(k: usize) -> usize {
    ((k + 31) / 32) * 40
}

fn upload_f32(ctx: &CudaContext, gguf: &GgufFile, name: &str) -> Result<GpuBuf, String> {
    let info = gguf.tensor(name)?;
    let n: usize = info.dims.iter().map(|&d| d as usize).product();
    let raw = gguf.tensor_bytes(info);
    let mut out = vec![0.0f32; n];
    dequantize_row(info.ggml_type, raw, &mut out);
    GpuBuf::from_f32(ctx, &out)
}

fn upload_weight(
    ctx: &CudaContext,
    reader: &mut DirectNvmeReader,
    stage: &mut crate::tiered::AlignedLoadBuf,
    gguf: &GgufFile,
    name: &str,
) -> Result<GpuWeight, String> {
    let info = gguf.tensor(name)?;
    let cols = info.dims[0] as usize;
    let rows = if info.dims.len() >= 2 { info.dims[1] as usize } else { 1 };
    let buf = reader.stream_file_to_gpu(ctx, info.file_offset, info.nbytes, stage)?;
    Ok(GpuWeight { buf, ty: info.ggml_type, rows, cols })
}

fn build_expert_locs(
    g: &GgufFile,
    il: usize,
    n_exp: usize,
) -> Result<(GgmlType, GgmlType, GgmlType, Vec<ExpertDiskLoc>), String> {
    let g_info = g.tensor(&format!("blk.{il}.ffn_gate_exps.weight"))?;
    let u_info = g.tensor(&format!("blk.{il}.ffn_up_exps.weight"))?;
    let d_info = g.tensor(&format!("blk.{il}.ffn_down_exps.weight"))?;
    let g_eb = g_info.nbytes / n_exp;
    let u_eb = u_info.nbytes / n_exp;
    let d_eb = d_info.nbytes / n_exp;
    let mut locs = Vec::with_capacity(n_exp);
    for e in 0..n_exp {
        locs.push(ExpertDiskLoc {
            gate_off: g_info.file_offset + (e * g_eb) as u64,
            up_off: u_info.file_offset + (e * u_eb) as u64,
            down_off: d_info.file_offset + (e * d_eb) as u64,
            gate_bytes: g_eb,
            up_bytes: u_eb,
            down_bytes: d_eb,
        });
    }
    Ok((g_info.ggml_type, u_info.ggml_type, d_info.ggml_type, locs))
}

impl Qwen35MoeModel {
    pub fn load<P: AsRef<Path>>(
        path: P,
        cuda: Arc<CudaContext>,
        kernels: Arc<GpuKernels>,
        opts: &LoadOptions,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let gguf = GgufFile::open(path.as_ref())?;
        let cfg = Qwen35MoeConfig::from_gguf(&gguf)?;
        let tokenizer = Tokenizer::from_gguf(&gguf)?;

        let max_seq = opts.max_ctx.min(cfg.context_length.max(256)).max(256);
        let max_batch = opts.max_batch.clamp(1, 16);

        let dim = cfg.dim;
        let conv_dim = cfg.conv_dim();
        let d_inner = cfg.ssm_d_inner;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let effn = cfg.expert_ffn_dim;
        let n_gdn = (0..cfg.n_layers).filter(|&i| cfg.is_recurrent[i]).count();
        let n_full = cfg.n_layers - n_gdn;

        let (free_vram, total_vram) = cuda.mem_info()?;
        let vram_budget = if opts.vram_budget_mb > 0 {
            (opts.vram_budget_mb * 1024 * 1024).min(free_vram.saturating_sub(180 * 1024 * 1024))
        } else {
            free_vram.saturating_sub(220 * 1024 * 1024)
        };
        let (avail_ram, total_ram) = get_system_ram_bytes();
        let avail_ram_u = avail_ram as usize;
        let ram_budget = if opts.ram_cache_mb > 0 {
            let req = opts.ram_cache_mb * 1024 * 1024;
            let hard_cap = avail_ram_u.saturating_sub(1024 * 1024 * 1024).max(128 * 1024 * 1024);
            req.min(hard_cap)
        } else {
            let os_reserve: usize = if total_ram >= 24 * 1024 * 1024 * 1024 {
                2048 * 1024 * 1024
            } else {
                1536 * 1024 * 1024
            };
            avail_ram_u.saturating_sub(os_reserve).max(128 * 1024 * 1024)
        };
        let n_cpu = if opts.cpu_threads > 0 {
            opts.cpu_threads
        } else {
            let logical = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
            if logical >= 12 { logical / 2 } else { logical.min(4) }
        };
        let cpu_pool = Arc::new(CpuPool::new(n_cpu));

        eprintln!(
            "[load] {} | arch=Qwen35Moe | L={} (+{} MTP) D={} H={}/{} HD={} V={} | MoE={}x{} shexp={} | ctx={}",
            path.as_ref().file_name().unwrap_or_default().to_string_lossy(),
            cfg.n_layers,
            cfg.n_layers_all - cfg.n_layers,
            dim,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
            cfg.vocab_size,
            cfg.n_experts,
            cfg.n_experts_used,
            cfg.shexp_ffn_dim,
            max_seq,
        );
        eprintln!(
            "[mem]  GPU {} ({:.0}/{:.0} MiB free, budget {:.0} MiB) | RAM ({:.1}/{:.1} GiB avail, cache {:.0} MiB) | CPU {}T",
            cuda.device_name,
            free_vram as f64 / 1048576.0,
            total_vram as f64 / 1048576.0,
            vram_budget as f64 / 1048576.0,
            avail_ram as f64 / 1073741824.0,
            total_ram as f64 / 1073741824.0,
            ram_budget as f64 / 1048576.0,
            n_cpu,
        );

        let mut load_reader = DirectNvmeReader::open(path.as_ref(), 0)?;
        let mut stage = crate::tiered::AlignedLoadBuf::new(16 * 1024 * 1024)?;

        let output_norm = upload_f32(&cuda, &gguf, "output_norm.weight")?;
        let output_name = if gguf.has_tensor("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let output_weight = upload_weight(&cuda, &mut load_reader, &mut stage, &gguf, output_name)?;
        let tok_emb_info = gguf.tensor("token_embd.weight")?.clone();

        // Mandatory GPU state & scratch footprint before sizing expert caches
        let max_k_q8 = dim.max(q_dim).max(d_inner).max(effn);

        let scratch = Qwen35MoeScratch {
            max_batch,
            x: GpuBuf::alloc(&cuda, max_batch * dim * 4)?,
            x_norm: GpuBuf::alloc(&cuda, max_batch * dim * 4)?,
            x_q8: GpuBuf::alloc(&cuda, max_batch * q8_1_row_bytes(dim))?,
            qkv: GpuBuf::alloc(&cuda, max_batch * (conv_dim + d_inner).max(q_dim * 2) * 4)?,
            z: GpuBuf::alloc(&cuda, max_batch * d_inner * 4)?,
            ba: GpuBuf::alloc(&cuda, max_batch * 2 * cfg.ssm_dt_rank * 4)?,
            beta_tmp: GpuBuf::alloc(&cuda, max_batch * cfg.ssm_dt_rank * 4)?,
            alpha_tmp: GpuBuf::alloc(&cuda, max_batch * cfg.ssm_dt_rank * 4)?,
            conv_out: GpuBuf::alloc(&cuda, max_batch * conv_dim * 4)?,
            gdn_out: GpuBuf::alloc(&cuda, max_batch * d_inner * 4)?,
            ssm_q8: GpuBuf::alloc(&cuda, max_batch * q8_1_row_bytes(d_inner.max(q_dim)))?,
            attn_q: GpuBuf::alloc(&cuda, max_batch * q_dim * 4)?,
            attn_gate: GpuBuf::alloc(&cuda, max_batch * q_dim * 4)?,
            attn_k: GpuBuf::alloc(&cuda, max_batch * kv_dim * 4)?,
            attn_v: GpuBuf::alloc(&cuda, max_batch * kv_dim * 4)?,
            router_out: GpuBuf::alloc(&cuda, max_batch * cfg.n_experts * 4)?,
            h_router: PinnedBuf::alloc(&cuda, max_batch * cfg.n_experts * 4)?,
            gate: GpuBuf::alloc(&cuda, max_batch.max(16) * effn * 4)?,
            up: GpuBuf::alloc(&cuda, max_batch.max(16) * effn * 4)?,
            mid_q8: GpuBuf::alloc(&cuda, max_batch.max(16) * q8_1_row_bytes(d_inner.max(effn)))?,
            moe_acc: GpuBuf::alloc(&cuda, max_batch * dim * 4)?,
            moe_tmp: GpuBuf::alloc(&cuda, max_batch * dim * 4)?,
            shexp_out: GpuBuf::alloc(&cuda, max_batch * dim * 4)?,
            cpu_delta_gpu: GpuBuf::alloc(&cuda, max_batch * dim * 4)?,
            h_cpu_delta: PinnedBuf::alloc(&cuda, max_batch * dim * 4)?,
            h_x: PinnedBuf::alloc(&cuda, max_batch * dim * 4)?,
            logits: GpuBuf::alloc(&cuda, cfg.vocab_size * 4)?,
            h_logits: PinnedBuf::alloc(&cuda, cfg.vocab_size * 4)?,
            cpu_x_f32: vec![0.0f32; max_batch * max_k_q8],
            cpu_q8_x: (0..max_batch).map(|_| Vec::with_capacity((max_k_q8 + 31) / 32)).collect(),
            cpu_gate: Vec::new(),
            cpu_q8_mid: Vec::new(),
        };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut gdn_idx = 0usize;
        let mut attn_idx = 0usize;
        for il in 0..cfg.n_layers {
            let attn_norm = upload_f32(&cuda, &gguf, &format!("blk.{il}.attn_norm.weight"))?;
            let post_attn_norm = upload_f32(&cuda, &gguf, &format!("blk.{il}.post_attention_norm.weight"))?;

            let mixer = if cfg.is_recurrent[il] {
                let qkv_proj = if gguf.has_tensor(&format!("blk.{il}.attn_qkv_gate.weight")) {
                    GdnQkvProj::Fused(upload_weight(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.attn_qkv_gate.weight"))?)
                } else {
                    GdnQkvProj::Separate {
                        qkv: upload_weight(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.attn_qkv.weight"))?,
                        gate: upload_weight(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.attn_gate.weight"))?,
                    }
                };
                let ba_proj = if gguf.has_tensor(&format!("blk.{il}.ssm_beta_alpha_cat.weight")) {
                    GdnBaProj::Fused(upload_weight(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ssm_beta_alpha_cat.weight"))?)
                } else {
                    GdnBaProj::Separate {
                        beta: upload_weight(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ssm_beta.weight"))?,
                        alpha: upload_weight(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ssm_alpha.weight"))?,
                    }
                };
                let conv1d = upload_f32(&cuda, &gguf, &format!("blk.{il}.ssm_conv1d.weight"))?;
                let ssm_dt = upload_f32(&cuda, &gguf, &format!("blk.{il}.ssm_dt.bias"))?;
                let ssm_a = upload_f32(&cuda, &gguf, &format!("blk.{il}.ssm_a"))?;
                let ssm_norm = upload_f32(&cuda, &gguf, &format!("blk.{il}.ssm_norm.weight"))?;
                let ssm_out = upload_weight(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ssm_out.weight"))?;
                let idx = gdn_idx;
                gdn_idx += 1;
                Qwen35MoeMixer::Gdn { gdn_idx: idx, qkv_proj, ba_proj, conv1d, ssm_dt, ssm_a, ssm_norm, ssm_out }
            } else {
                let wq = upload_weight(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.attn_q.weight"))?;
                let wk = upload_weight(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.attn_k.weight"))?;
                let wv = upload_weight(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.attn_v.weight"))?;
                let wo = upload_weight(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.attn_output.weight"))?;
                let q_norm = upload_f32(&cuda, &gguf, &format!("blk.{il}.attn_q_norm.weight"))?;
                let k_norm = upload_f32(&cuda, &gguf, &format!("blk.{il}.attn_k_norm.weight"))?;
                let idx = attn_idx;
                attn_idx += 1;
                Qwen35MoeMixer::FullAttn { attn_idx: idx, wq, wk, wv, wo, q_norm, k_norm }
            };

            let router = upload_weight(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ffn_gate_inp.weight"))?;
            let shexp_gate = upload_f32(&cuda, &gguf, &format!("blk.{il}.ffn_gate_inp_shexp.weight"))?;
            let shexp_gate_w = upload_weight(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ffn_gate_shexp.weight"))?;
            let shexp_up_w = upload_weight(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ffn_up_shexp.weight"))?;
            let shexp_down_w = upload_weight(&cuda, &mut load_reader, &mut stage, &gguf, &format!("blk.{il}.ffn_down_shexp.weight"))?;
            let (gate_ty, up_ty, down_ty, expert_locs) = build_expert_locs(&gguf, il, cfg.n_experts)?;

            layers.push(Qwen35MoeLayer {
                attn_norm,
                post_attn_norm,
                mixer,
                router,
                shexp_gate,
                shexp_gate_w,
                shexp_up_w,
                shexp_down_w,
                gate_ty,
                up_ty,
                down_ty,
                expert_locs,
            });
        }

        let mut gdn_states = Vec::with_capacity(n_gdn);
        for _ in 0..n_gdn {
            let s_state = GpuBuf::alloc(
                &cuda,
                cfg.ssm_dt_rank * cfg.ssm_d_state * cfg.ssm_d_state * 4,
            )?;
            let conv = GpuBuf::alloc(&cuda, 3 * conv_dim * 4)?;
            cuda.memset_zero(s_state.ptr, s_state.bytes)?;
            cuda.memset_zero(conv.ptr, conv.bytes)?;
            gdn_states.push(GdnState { s_state, conv });
        }
        let mut attn_k_caches = Vec::with_capacity(n_full);
        let mut attn_v_caches = Vec::with_capacity(n_full);
        for _ in 0..n_full {
            let kc = GpuBuf::alloc(&cuda, max_seq * kv_dim * 2)?;
            let vc = GpuBuf::alloc(&cuda, max_seq * kv_dim * 2)?;
            cuda.memset_zero(kc.ptr, kc.bytes)?;
            cuda.memset_zero(vc.ptr, vc.bytes)?;
            attn_k_caches.push(kc);
            attn_v_caches.push(vc);
        }
        cuda.sync_stream(cuda.compute_stream)?;

        // Dynamic mixed-quant GGUFs (Unsloth UD-*) can store different quant types per layer,
        // so size the fixed-stride expert caches by the MAX gate/up/down bytes and pass exact
        // per-expert lengths on every read / compute.
        let mut max_gate = 0usize;
        let mut max_up = 0usize;
        let mut max_down = 0usize;
        for l in &layers {
            for loc in &l.expert_locs {
                max_gate = max_gate.max(loc.gate_bytes);
                max_up = max_up.max(loc.up_bytes);
                max_down = max_down.max(loc.down_bytes);
            }
        }
        let expert_bytes = max_gate + max_up + max_down;
        let used_trunk = cuda.allocated_vram.load(std::sync::atomic::Ordering::Relaxed);
        let vram_for_experts = vram_budget.saturating_sub(used_trunk);
        let vram_exp_cache = VramExpertCache::new(
            &cuda,
            vram_for_experts,
            max_gate,
            max_up,
            max_down,
            cfg.n_layers,
            cfg.n_experts,
        )?;
        let ram_exp_cache = RamExpertCache::new(
            ram_budget,
            max_gate,
            max_up,
            max_down,
            cfg.n_layers * cfg.n_experts,
        )?;
        let nvme_reader = DirectNvmeReader::open(path.as_ref(), 0)?;

        eprintln!(
            "[moe]  Expert size {:.2} MiB | Tier0 VRAM slots: {} ({:.0} MiB, {:.1}% of {}) | Tier1 RAM slots: {} ({:.0} MiB, {:.1}%)",
            expert_bytes as f64 / 1048576.0,
            vram_exp_cache.num_slots,
            vram_exp_cache.pool_bytes as f64 / 1048576.0,
            100.0 * vram_exp_cache.num_slots as f64 / (cfg.n_layers * cfg.n_experts) as f64,
            cfg.n_layers * cfg.n_experts,
            ram_exp_cache.capacity_slots(),
            ram_exp_cache.total_bytes() as f64 / 1048576.0,
            100.0 * ram_exp_cache.capacity_slots() as f64 / (cfg.n_layers * cfg.n_experts) as f64,
        );

        // Dense trunk weight bytes read per decode token (mixer + router + shared expert + LM head).
        let mut trunk_bytes: u64 = output_weight.buf.bytes as u64;
        for l in &layers {
            match &l.mixer {
                Qwen35MoeMixer::Gdn { qkv_proj, ba_proj, conv1d, ssm_dt, ssm_a, ssm_norm, ssm_out, .. } => {
                    match qkv_proj {
                        GdnQkvProj::Fused(w) => trunk_bytes += w.buf.bytes as u64,
                        GdnQkvProj::Separate { qkv, gate } => {
                            trunk_bytes += (qkv.buf.bytes + gate.buf.bytes) as u64;
                        }
                    }
                    match ba_proj {
                        GdnBaProj::Fused(w) => trunk_bytes += w.buf.bytes as u64,
                        GdnBaProj::Separate { beta, alpha } => {
                            trunk_bytes += (beta.buf.bytes + alpha.buf.bytes) as u64;
                        }
                    }
                    trunk_bytes += (conv1d.bytes + ssm_dt.bytes + ssm_a.bytes + ssm_norm.bytes + ssm_out.buf.bytes) as u64;
                }
                Qwen35MoeMixer::FullAttn { wq, wk, wv, wo, q_norm, k_norm, .. } => {
                    trunk_bytes += (wq.buf.bytes + wk.buf.bytes + wv.buf.bytes + wo.buf.bytes
                        + q_norm.bytes + k_norm.bytes) as u64;
                }
            }
            trunk_bytes += (l.router.buf.bytes + l.shexp_gate.bytes + l.shexp_gate_w.buf.bytes
                + l.shexp_up_w.buf.bytes + l.shexp_down_w.buf.bytes) as u64;
        }

        let mut model = Self {
            gguf,
            cfg,
            tokenizer,
            cuda: Arc::clone(&cuda),
            kernels,
            cpu_pool,
            tok_emb_info,
            output_norm,
            output_weight,
            layers,
            gdn_states,
            attn_k_caches,
            attn_v_caches,
            scratch,
            vram_exp_cache,
            ram_exp_cache,
            nvme_reader,
            pending_demote: None,
            trunk_vram_bytes_per_tok: trunk_bytes,
            kv_pos: 0,
            max_seq,
            peak_vram_bytes: cuda.allocated_vram.load(std::sync::atomic::Ordering::Relaxed),
        };
        if opts.preload {
            model.preload_experts()?;
        }
        eprintln!("[load] Ready in {:.2}s", t0.elapsed().as_secs_f64());
        Ok(model)
    }

    /// Stream experts into Tier 0 VRAM + Tier 1 RAM caches: balanced per-layer quotas, ranked by a
    /// static router prior (router row L2 norm) within each layer, then sorted by disk offset so
    /// NVMe streams sequentially. Dynamic promotions/swaps adapt the placement during inference.
    fn preload_experts(&mut self) -> Result<(), String> {
        let t_warm = Instant::now();
        let n_layers = self.cfg.n_layers;
        let n_experts = self.cfg.n_experts;
        let dim = self.cfg.dim;
        let n_slots = self.vram_exp_cache.num_slots;
        let r_slots = self.ram_exp_cache.capacity_slots().min((n_layers * n_experts).saturating_sub(n_slots));
        let base_v = n_slots / n_layers;
        let rem_v = n_slots % n_layers;
        let base_r = r_slots / n_layers;
        let rem_r = r_slots % n_layers;
        let mut vram_plan: Vec<(usize, usize)> = Vec::with_capacity(n_slots);
        let mut ram_plan: Vec<(usize, usize)> = Vec::with_capacity(r_slots);
        let mut row_tmp = vec![0.0f32; dim];
        for il in 0..n_layers {
            let v_quota = (base_v + usize::from(il < rem_v)).min(n_experts);
            let r_quota = (base_r + usize::from(il < rem_r)).min(n_experts - v_quota);
            let mut scored: Vec<(usize, f32)> = Vec::with_capacity(n_experts);
            if let Ok(r_info) = self.gguf.tensor(&format!("blk.{il}.ffn_gate_inp.weight")) {
                let raw = self.gguf.tensor_bytes(r_info);
                let rb = r_info.ggml_type.row_bytes(dim);
                for e in 0..n_experts {
                    dequantize_row(r_info.ggml_type, &raw[e * rb..(e + 1) * rb], &mut row_tmp);
                    let norm2: f32 = row_tmp.iter().map(|&v| v * v).sum();
                    scored.push((e, norm2));
                }
            } else {
                for e in 0..n_experts {
                    scored.push((e, -(e as f32)));
                }
            }
            scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            for (rank, &(e, _)) in scored.iter().enumerate() {
                if rank < v_quota {
                    vram_plan.push((il, e));
                } else if rank < v_quota + r_quota {
                    ram_plan.push((il, e));
                }
            }
        }
        vram_plan.sort_unstable_by_key(|&(l, e)| self.layers[l].expert_locs[e].gate_off);
        ram_plan.sort_unstable_by_key(|&(l, e)| self.layers[l].expert_locs[e].gate_off);

        let max_exp = self.layers.iter().flat_map(|l| l.expert_locs.iter())
            .map(|loc| loc.total_bytes()).max().unwrap_or(0);
        let mut stage_bufs: Vec<Vec<u8>> = (0..5).map(|_| vec![0u8; max_exp]).collect();
        let mut total_io = 0u64;
        for chunk in vram_plan.chunks(5) {
            let locs: Vec<ExpertDiskLoc> = chunk.iter().map(|&(l, e)| self.layers[l].expert_locs[e]).collect();
            let io_b = {
                let mut reqs: Vec<DirectReadReq<'_>> = Vec::with_capacity(chunk.len() * 3);
                for (buf, loc) in stage_bufs.iter_mut().zip(locs.iter()) {
                    let (g_s, rest) = buf.split_at_mut(loc.gate_bytes);
                    let (u_s, rest2) = rest.split_at_mut(loc.up_bytes);
                    let d_s = &mut rest2[..loc.down_bytes];
                    reqs.push(DirectReadReq { file_offset: loc.gate_off, dst: g_s });
                    reqs.push(DirectReadReq { file_offset: loc.up_off, dst: u_s });
                    reqs.push(DirectReadReq { file_offset: loc.down_off, dst: d_s });
                }
                self.nvme_reader.read_batch(&mut reqs)?
            };
            total_io += io_b;
            for (i, (&(l, e), loc)) in chunk.iter().zip(locs.iter()).enumerate() {
                let buf = &stage_bufs[i];
                let g_s = &buf[..loc.gate_bytes];
                let u_s = &buf[loc.gate_bytes..loc.gate_bytes + loc.up_bytes];
                let d_s = &buf[loc.gate_bytes + loc.up_bytes..loc.gate_bytes + loc.up_bytes + loc.down_bytes];
                self.vram_exp_cache.preload_slot(
                    &self.cuda,
                    ExpertKey { layer: l as u16, expert: e as u16 },
                    g_s,
                    u_s,
                    d_s,
                    0,
                )?;
            }
        }
        drop(stage_bufs);
        self.vram_exp_cache.begin_step(&self.cuda)?;

        for chunk in ram_plan.chunks(5) {
            let mut slots = Vec::with_capacity(chunk.len());
            {
                let rc = &mut self.ram_exp_cache;
                for &(l, e) in chunk {
                    let slot = rc.alloc_slot(ExpertKey { layer: l as u16, expert: e as u16 }, &slots);
                    slots.push(slot);
                }
            }
            let locs: Vec<ExpertDiskLoc> = chunk.iter().map(|&(l, e)| self.layers[l].expert_locs[e]).collect();
            let mut raw_reqs: Vec<DirectReadRaw> = Vec::with_capacity(chunk.len() * 3);
            {
                let rc = &self.ram_exp_cache;
                for (&slot, loc) in slots.iter().zip(locs.iter()) {
                    let (gp, gc, up, uc, dp, dc) = rc.slot_direct_raw_ptrs(slot);
                    raw_reqs.push(DirectReadRaw { file_offset: loc.gate_off, raw_dst: gp, raw_cap: gc, exact_len: loc.gate_bytes });
                    raw_reqs.push(DirectReadRaw { file_offset: loc.up_off, raw_dst: up, raw_cap: uc, exact_len: loc.up_bytes });
                    raw_reqs.push(DirectReadRaw { file_offset: loc.down_off, raw_dst: dp, raw_cap: dc, exact_len: loc.down_bytes });
                }
            }
            let (n_sub, skips) = self.nvme_reader.submit_direct_wave(&raw_reqs)?;
            debug_assert_eq!(n_sub, raw_reqs.len());
            total_io += self.nvme_reader.finish_direct_wave()?;
            let rc = &mut self.ram_exp_cache;
            for (i, &slot) in slots.iter().enumerate() {
                rc.set_head_skips(slot, [skips[i * 3], skips[i * 3 + 1], skips[i * 3 + 2]]);
            }
        }

        let dt = t_warm.elapsed().as_secs_f64();
        eprintln!(
            "[warm] Preloaded {} VRAM + {} RAM experts ({:.2} GB in {:.2}s = {:.2} GB/s)",
            vram_plan.len(),
            ram_plan.len(),
            total_io as f64 / 1e9,
            dt,
            (total_io as f64 / 1e9) / dt.max(1e-6),
        );
        Ok(())
    }

    /// Commits any in-flight async VRAM->RAM demotion from `demote_pinned` into its reserved RAM slot.
    fn flush_pending_demote(&mut self) -> Result<(), String> {
        let Some((ram_slot, ev_key, ev_loc)) = self.pending_demote.take() else {
            return Ok(());
        };
        self.vram_exp_cache.sync_copy_stream(&self.cuda)?;
        let (dg, du, dd) = self.vram_exp_cache.demote_slices(ev_loc.gate_bytes, ev_loc.up_bytes, ev_loc.down_bytes);
        self.ram_exp_cache.commit_demoted_slot(ram_slot, ev_key, dg, du, dd);
        Ok(())
    }

    pub fn reset_cache(&mut self) -> Result<(), String> {
        self.flush_pending_demote()?;
        self.kv_pos = 0;
        for st in &self.gdn_states {
            self.cuda.memset_zero(st.s_state.ptr, st.s_state.bytes)?;
            self.cuda.memset_zero(st.conv.ptr, st.conv.bytes)?;
        }
        for kc in &self.attn_k_caches {
            self.cuda.memset_zero(kc.ptr, kc.bytes)?;
        }
        for vc in &self.attn_v_caches {
            self.cuda.memset_zero(vc.ptr, vc.bytes)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_linear(
        &self,
        w: &GpuWeight,
        x_f32: CuDevicePtr,
        x_q8: CuDevicePtr,
        y: CuDevicePtr,
        batch: i32,
        add_to_y: bool,
    ) -> Result<(), String> {
        let (xf, xq) = if w.ty.uses_q8_1_gpu() { (0, x_q8) } else { (x_f32, 0) };
        self.kernels.gemv(
            &self.cuda,
            w.ty,
            w.buf.ptr,
            xf,
            xq,
            y,
            0,
            w.rows as i32,
            w.cols as i32,
            batch,
            add_to_y,
            self.cuda.compute_stream,
        )
    }

    pub fn forward_tokens(&mut self, tokens: &[u32], stats: &mut RunStats) -> Result<(), String> {
        let batch = tokens.len();
        if batch == 0 || batch > self.scratch.max_batch {
            return Err(format!("qwen35moe invalid batch={batch} (max={})", self.scratch.max_batch));
        }
        if self.kv_pos + batch > self.max_seq {
            return Err(format!(
                "Context limit exceeded: pos={} + batch={} > max_seq={}",
                self.kv_pos, batch, self.max_seq
            ));
        }

        let cfg = self.cfg.clone();
        let dim = cfg.dim;
        let conv_dim = cfg.conv_dim();
        let d_inner = cfg.ssm_d_inner;
        let h_k = cfg.ssm_n_group as i32;
        let h_v = cfg.ssm_dt_rank as i32;
        let n_heads = cfg.n_heads as i32;
        let n_kv_heads = cfg.n_kv_heads as i32;
        let head_dim = cfg.head_dim as i32;
        let eps = cfg.rms_eps;
        let effn = cfg.expert_ffn_dim;
        let start_pos = self.kv_pos;
        let max_seq_i32 = self.max_seq as i32;
        let b_i32 = batch as i32;
        let stream = self.cuda.compute_stream;
        let n_experts = cfg.n_experts;
        let top_k = cfg.n_experts_used;
        let scale_w = cfg.expert_weights_scale;

        // 1. Token embedding lookup
        {
            let emb_raw = self.gguf.tensor_bytes(&self.tok_emb_info);
            let emb_row_bytes = self.tok_emb_info.ggml_type.row_bytes(dim);
            for (bi, &tok) in tokens.iter().enumerate() {
                let tid = (tok as usize).min(cfg.vocab_size - 1);
                let row = &emb_raw[tid * emb_row_bytes..(tid + 1) * emb_row_bytes];
                dequantize_row(
                    self.tok_emb_info.ggml_type,
                    row,
                    &mut self.scratch.cpu_x_f32[bi * dim..(bi + 1) * dim],
                );
            }
            let emb_bytes = unsafe {
                std::slice::from_raw_parts(self.scratch.cpu_x_f32.as_ptr() as *const u8, batch * dim * 4)
            };
            self.cuda.h2d(self.scratch.x.ptr, emb_bytes)?;
        }

        // Complete any in-flight async VRAM->RAM demotion & H2D promotion from the previous step.
        self.flush_pending_demote()?;
        self.vram_exp_cache.begin_step(&self.cuda)?;
        let is_decode = batch == 1;

        // 2. Layer loop
        for il in 0..cfg.n_layers {
            // If an async VRAM->RAM demotion from an earlier layer belongs to THIS layer, commit it before lookup!
            if matches!(self.pending_demote, Some((_, ek, _)) if ek.layer as usize == il) {
                self.flush_pending_demote()?;
            }
            let t_layer = Instant::now();
            let layer = &self.layers[il];
            self.kernels.rms_norm_and_q8_1(
                &self.cuda,
                self.scratch.x.ptr,
                layer.attn_norm.ptr,
                self.scratch.x_norm.ptr,
                self.scratch.x_q8.ptr,
                dim as i32,
                eps,
                b_i32,
                stream,
            )?;

            match &layer.mixer {
                Qwen35MoeMixer::Gdn {
                    gdn_idx,
                    qkv_proj,
                    ba_proj,
                    conv1d,
                    ssm_dt,
                    ssm_a,
                    ssm_norm,
                    ssm_out,
                } => {
                    let is_fused_qkv = matches!(qkv_proj, GdnQkvProj::Fused(_));
                    match qkv_proj {
                        GdnQkvProj::Fused(w) => self.run_linear(
                            w, self.scratch.x_norm.ptr, self.scratch.x_q8.ptr,
                            self.scratch.qkv.ptr, b_i32, false,
                        )?,
                        GdnQkvProj::Separate { qkv, gate } => {
                            self.run_linear(qkv, self.scratch.x_norm.ptr, self.scratch.x_q8.ptr,
                                self.scratch.qkv.ptr, b_i32, false)?;
                            self.run_linear(gate, self.scratch.x_norm.ptr, self.scratch.x_q8.ptr,
                                self.scratch.z.ptr, b_i32, false)?;
                        }
                    }
                    match ba_proj {
                        GdnBaProj::Fused(w) => self.run_linear(
                            w, self.scratch.x_norm.ptr, self.scratch.x_q8.ptr,
                            self.scratch.ba.ptr, b_i32, false,
                        )?,
                        GdnBaProj::Separate { beta, alpha } => {
                            self.run_linear(beta, self.scratch.x_norm.ptr, self.scratch.x_q8.ptr,
                                self.scratch.beta_tmp.ptr, b_i32, false)?;
                            self.run_linear(alpha, self.scratch.x_norm.ptr, self.scratch.x_q8.ptr,
                                self.scratch.alpha_tmp.ptr, b_i32, false)?;
                            self.kernels.q35_pack_ba(
                                &self.cuda, self.scratch.beta_tmp.ptr, self.scratch.alpha_tmp.ptr,
                                self.scratch.ba.ptr, h_v, b_i32, stream,
                            )?;
                        }
                    }
                    let qkv_stride = if is_fused_qkv { (conv_dim + d_inner) as i32 } else { conv_dim as i32 };
                    self.kernels.q4_ssm_conv1d_silu(
                        &self.cuda, self.scratch.qkv.ptr, conv1d.ptr, self.gdn_states[*gdn_idx].conv.ptr,
                        0, self.scratch.conv_out.ptr, conv_dim as i32, qkv_stride, b_i32, true, stream,
                    )?;
                    self.kernels.q4_gated_delta_net_step(
                        &self.cuda, self.scratch.conv_out.ptr, self.scratch.ba.ptr, ssm_dt.ptr, ssm_a.ptr,
                        self.gdn_states[*gdn_idx].s_state.ptr, 0, 0, 0, self.scratch.gdn_out.ptr,
                        h_k, h_v, b_i32, eps, true, stream,
                    )?;
                    let (z_ptr, z_stride, z_offset) = if is_fused_qkv {
                        (self.scratch.qkv.ptr, (conv_dim + d_inner) as i32, conv_dim as i32)
                    } else {
                        (self.scratch.z.ptr, d_inner as i32, 0)
                    };
                    let need_f32 = !ssm_out.ty.uses_q8_1_gpu();
                    let ssm_f32_out = if need_f32 { self.scratch.conv_out.ptr } else { 0 };
                    self.kernels.q35_ssm_norm_gate_q8_1(
                        &self.cuda, self.scratch.gdn_out.ptr, ssm_norm.ptr, z_ptr, ssm_f32_out,
                        self.scratch.ssm_q8.ptr, h_v, z_stride, z_offset, eps, b_i32, stream,
                    )?;
                    self.run_linear(
                        ssm_out, ssm_f32_out, self.scratch.ssm_q8.ptr,
                        self.scratch.x.ptr, b_i32, true,
                    )?;
                }
                Qwen35MoeMixer::FullAttn { attn_idx, wq, wk, wv, wo, q_norm, k_norm } => {
                    self.run_linear(wq, self.scratch.x_norm.ptr, self.scratch.x_q8.ptr,
                        self.scratch.qkv.ptr, b_i32, false)?;
                    self.run_linear(wk, self.scratch.x_norm.ptr, self.scratch.x_q8.ptr,
                        self.scratch.attn_k.ptr, b_i32, false)?;
                    self.run_linear(wv, self.scratch.x_norm.ptr, self.scratch.x_q8.ptr,
                        self.scratch.attn_v.ptr, b_i32, false)?;
                    self.kernels.q4_q_gate_deinterleave(
                        &self.cuda, self.scratch.qkv.ptr, self.scratch.attn_q.ptr,
                        self.scratch.attn_gate.ptr, n_heads, head_dim, b_i32, stream,
                    )?;
                    self.kernels.qk_norm_rope_kv_update_f16(
                        &self.cuda,
                        self.scratch.attn_q.ptr, self.scratch.attn_k.ptr, self.scratch.attn_v.ptr,
                        q_norm.ptr, k_norm.ptr,
                        self.attn_k_caches[*attn_idx].ptr, self.attn_v_caches[*attn_idx].ptr,
                        n_heads, n_kv_heads, head_dim, cfg.rope_dim as i32, eps,
                        start_pos as i32, 0, max_seq_i32, b_i32, cfg.rope_base,
                        1.0, 0.0, 1.0, 32.0, 1.0, 0, 0, stream,
                    )?;
                    let scale = 1.0f32 / (head_dim as f32).sqrt();
                    let fuse_q8 = wo.ty.uses_q8_1_gpu() && (head_dim & 31) == 0;
                    let attn_out_f32 = if fuse_q8 { 0 } else { self.scratch.qkv.ptr };
                    let attn_out_q8 = if fuse_q8 { self.scratch.ssm_q8.ptr } else { 0 };
                    self.kernels.gqa_attention_f16(
                        &self.cuda,
                        self.scratch.attn_q.ptr,
                        self.attn_k_caches[*attn_idx].ptr,
                        self.attn_v_caches[*attn_idx].ptr,
                        0,
                        self.scratch.attn_gate.ptr,
                        attn_out_f32,
                        attn_out_q8,
                        n_heads, n_kv_heads, head_dim, start_pos as i32, 0, 0,
                        scale, b_i32, stream,
                    )?;
                    if !fuse_q8 && wo.ty.uses_q8_1_gpu() {
                        self.kernels.quantize_q8_1(
                            &self.cuda, attn_out_f32, self.scratch.ssm_q8.ptr,
                            n_heads * head_dim, b_i32, stream,
                        )?;
                    }
                    self.run_linear(
                        wo, attn_out_f32, self.scratch.ssm_q8.ptr,
                        self.scratch.x.ptr, b_i32, true,
                    )?;
                }
            }

            // Post-attention norm (shared with FFN norm in qwen35moe)
            self.kernels.rms_norm_and_q8_1(
                &self.cuda,
                self.scratch.x.ptr,
                layer.post_attn_norm.ptr,
                self.scratch.x_norm.ptr,
                self.scratch.x_q8.ptr,
                dim as i32,
                eps,
                b_i32,
                stream,
            )?;

            // ---- Routed MoE FFN (3-tier VRAM / RAM / NVMe) ----
            self.run_linear(
                &layer.router,
                self.scratch.x_norm.ptr,
                0,
                self.scratch.router_out.ptr,
                b_i32,
                false,
            )?;
            let h_router_bytes = batch * cfg.n_experts * 4;
            self.cuda.d2h_async(self.scratch.h_router.ptr, self.scratch.router_out.ptr, h_router_bytes, stream)?;
            // Pipeline the CPU expert input copy with the router D2H: one sync yields both.
            self.cuda.d2h_async(self.scratch.h_x.ptr, self.scratch.x_norm.ptr, batch * dim * 4, stream)?;
            self.cuda.sync_stream(stream)?;
            if is_decode {
                stats.t_gpu_trunk_s += dur_s(t_layer.elapsed());
            }
            let router = self.scratch.h_router.as_f32_slice();

            let mut expert_routes: BTreeMap<usize, Vec<(usize, f32)>> = BTreeMap::new();
            for bi in 0..batch {
                let row = &router[bi * n_experts..(bi + 1) * n_experts];
                let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                let mut scores = vec![0.0f32; n_experts];
                for e in 0..n_experts {
                    let v = (row[e] - max_v).exp();
                    scores[e] = v;
                    sum += v;
                }
                let inv_all = 1.0 / sum.max(1e-12);
                let mut ranked: Vec<(usize, f32)> = (0..n_experts)
                    .map(|e| (e, scores[e] * inv_all))
                    .collect();
                ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let wsum: f32 = ranked[..top_k].iter().map(|&(_, w)| w).sum();
                let inv = if wsum > 1e-12 { 1.0 / wsum } else { 1.0 };
                for &(eid, w) in &ranked[..top_k] {
                    expert_routes.entry(eid).or_default().push((bi, w * inv * scale_w));
                }
            }

            // Classify into VRAM / RAM / NVMe
            let mut gpu_jobs: Vec<(VramExpertPtrs, Vec<(usize, f32)>)> = Vec::new();
            let mut ram_jobs: Vec<(usize, usize, Vec<(usize, f32)>)> = Vec::new();
            let mut nvme_jobs: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
            let mut protected_ram_slots: Vec<usize> = Vec::new();
            let layer_exp_bytes = layer.expert_locs[0].total_bytes() as u64;
            let hit_counts = self.vram_exp_cache.hit_counts.clone();
            for (eid, routes) in expert_routes {
                let key = ExpertKey { layer: il as u16, expert: eid as u16 };
                self.vram_exp_cache.record_hit(key);
                if let Some(ptrs) = self.vram_exp_cache.get(key) {
                    if is_decode {
                        stats.tier0_vram_hits += 1;
                        stats.vram_bytes_read += layer_exp_bytes;
                    }
                    gpu_jobs.push((ptrs, routes));
                } else if let Some(slot) = self.ram_exp_cache.touch(key) {
                    if is_decode {
                        stats.tier1_ram_hits += 1;
                        stats.ram_bytes_read += layer_exp_bytes;
                    }
                    protected_ram_slots.push(slot);
                    ram_jobs.push((eid, slot, routes));
                } else {
                    if is_decode {
                        stats.tier2_nvme_misses += 1;
                        stats.ram_bytes_read += layer_exp_bytes;
                    }
                    nvme_jobs.push((eid, routes));
                }
            }

            // Allocate RAM slots for NVMe cold misses and split into QD<=16 direct-I/O waves
            let mut nvme_waves: Vec<(Vec<DirectReadRaw>, Vec<(usize, usize, Vec<(usize, f32)>)>)> = Vec::new();
            let mut nvme_skips_vec: Vec<Vec<u16>> = Vec::new();
            if !nvme_jobs.is_empty() {
                let mut protected: Vec<usize> = protected_ram_slots.clone();
                let mut staged_jobs: Vec<(usize, usize, Vec<(usize, f32)>)> = Vec::with_capacity(nvme_jobs.len());
                {
                    let rc = &mut self.ram_exp_cache;
                    for &(eid, ref routes) in &nvme_jobs {
                        let key = ExpertKey { layer: il as u16, expert: eid as u16 };
                        let slot = rc.alloc_slot_lfu(key, &protected, &hit_counts, n_experts);
                        protected.push(slot);
                        staged_jobs.push((eid, slot, routes.clone()));
                    }
                }
                for chunk in staged_jobs.chunks(5) {
                    let mut reqs: Vec<DirectReadRaw> = Vec::with_capacity(chunk.len() * 3);
                    {
                        let rc = &self.ram_exp_cache;
                        for &(eid, slot, _) in chunk {
                            let loc = layer.expert_locs[eid];
                            let (gp, gc, up, uc, dp, dc) = rc.slot_direct_raw_ptrs(slot);
                            reqs.push(DirectReadRaw { file_offset: loc.gate_off, raw_dst: gp, raw_cap: gc, exact_len: loc.gate_bytes });
                            reqs.push(DirectReadRaw { file_offset: loc.up_off, raw_dst: up, raw_cap: uc, exact_len: loc.up_bytes });
                            reqs.push(DirectReadRaw { file_offset: loc.down_off, raw_dst: dp, raw_cap: dc, exact_len: loc.down_bytes });
                        }
                    }
                    nvme_waves.push((reqs, chunk.to_vec()));
                }
                // Submit wave 0 non-blocking; GPU + CPU RAM experts run while DMA is in flight!
                if let Some((reqs, _)) = nvme_waves.first() {
                    let (n_sub, sk) = self.nvme_reader.submit_direct_wave(reqs)?;
                    debug_assert_eq!(n_sub, reqs.len());
                    nvme_skips_vec.push(sk[..reqs.len()].to_vec());
                }
            }

            // ---- Execute GPU VRAM experts (batched fast path for uniform K-quants) ----
            if !gpu_jobs.is_empty() {
                let g_ty = layer.gate_ty;
                let u_ty = layer.up_ty;
                let d_ty = layer.down_ty;
                let can_batch = g_ty == u_ty
                    && matches!(g_ty, GgmlType::Q2K | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q8_0)
                    && matches!(d_ty, GgmlType::Q2K | GgmlType::Q3K | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q8_0 | GgmlType::IQ4_NL);
                if can_batch {
                    let mut flat: Vec<(VramExpertPtrs, usize, f32)> = Vec::with_capacity(top_k * batch);
                    for (ptrs, routes) in &gpu_jobs {
                        for &(bi, w) in routes {
                            flat.push((*ptrs, bi, w));
                        }
                    }
                    for chunk in flat.chunks(16) {
                        let n_j = chunk.len();
                        let mut gu = MoeGateUpArgs16 {
                            gate: [0; 16], up: [0; 16], tok_bi: [0; 16],
                            n_jobs: n_j as i32, _pad: 0,
                        };
                        let mut dn = MoeDownArgs16 {
                            down: [0; 16], weight: [0.0; 16], tok_bi: [0; 16],
                            n_jobs: n_j as i32, batch_b: b_i32,
                        };
                        for (j, &(ptrs, bi, w)) in chunk.iter().enumerate() {
                            gu.gate[j] = ptrs.gate;
                            gu.up[j] = ptrs.up;
                            gu.tok_bi[j] = bi as i32;
                            dn.down[j] = ptrs.down;
                            dn.weight[j] = w;
                            dn.tok_bi[j] = bi as i32;
                        }
                        self.kernels.moe_batch_gate_up(
                            &self.cuda, g_ty, gu, self.scratch.x_q8.ptr,
                            self.scratch.gate.ptr, self.scratch.up.ptr,
                            effn as i32, dim as i32, stream,
                        )?;
                        self.kernels.swiglu_and_q8_1(
                            &self.cuda, self.scratch.gate.ptr, self.scratch.up.ptr,
                            self.scratch.mid_q8.ptr, effn as i32, n_j as i32, stream,
                        )?;
                        self.kernels.moe_batch_down_add(
                            &self.cuda, d_ty, dn, self.scratch.mid_q8.ptr,
                            self.scratch.x.ptr, dim as i32, effn as i32, stream,
                        )?;
                    }
                } else {
                    self.kernels.vec_zero(&self.cuda, self.scratch.moe_acc.ptr, (batch * dim) as i32, stream)?;
                    for (ptrs, routes) in &gpu_jobs {
                        for &(bi, weight) in routes {
                            let x_ptr = self.scratch.x_norm.ptr + (bi * dim * 4) as u64;
                            let xq_ptr = self.scratch.x_q8.ptr + (bi * q8_1_row_bytes(dim)) as u64;
                            let xf = if g_ty.uses_q8_1_gpu() { 0 } else { x_ptr };
                            let xq = if g_ty.uses_q8_1_gpu() { xq_ptr } else { 0 };
                            self.kernels.gemv(&self.cuda, g_ty, ptrs.gate, xf, xq,
                                self.scratch.gate.ptr, 0, effn as i32, dim as i32, 1, false, stream)?;
                            let uf = if u_ty.uses_q8_1_gpu() { 0 } else { x_ptr };
                            let uq = if u_ty.uses_q8_1_gpu() { xq_ptr } else { 0 };
                            self.kernels.gemv(&self.cuda, u_ty, ptrs.up, uf, uq,
                                self.scratch.up.ptr, 0, effn as i32, dim as i32, 1, false, stream)?;
                            if d_ty.uses_q8_1_gpu() {
                                self.kernels.swiglu_and_q8_1(&self.cuda, self.scratch.gate.ptr,
                                    self.scratch.up.ptr, self.scratch.mid_q8.ptr, effn as i32, 1, stream)?;
                                self.kernels.gemv(&self.cuda, d_ty, ptrs.down, 0,
                                    self.scratch.mid_q8.ptr, self.scratch.moe_tmp.ptr, 0,
                                    dim as i32, effn as i32, 1, false, stream)?;
                            } else {
                                self.kernels.swiglu(&self.cuda, self.scratch.gate.ptr,
                                    self.scratch.up.ptr, effn as i32, stream)?;
                                self.kernels.gemv(&self.cuda, d_ty, ptrs.down,
                                    self.scratch.gate.ptr, 0, self.scratch.moe_tmp.ptr, 0,
                                    dim as i32, effn as i32, 1, false, stream)?;
                            }
                            let acc_ptr = self.scratch.moe_acc.ptr + (bi * dim * 4) as u64;
                            self.kernels.vec_axpy(&self.cuda, acc_ptr, self.scratch.moe_tmp.ptr,
                                weight, dim as i32, stream)?;
                        }
                    }
                    self.kernels.vec_add(&self.cuda, self.scratch.x.ptr, self.scratch.moe_acc.ptr,
                        (batch * dim) as i32, stream)?;
                }
            }

            // ---- Queue shared-expert GPU work immediately (async, ordered on compute_stream) ----
            // Routed-expert and shared-expert kernels all add into `x` on the same stream, so their
            // results commute and execute back-to-back while the CPU works on RAM/NVMe experts below.
            self.run_linear(&layer.shexp_gate_w, self.scratch.x_norm.ptr, self.scratch.x_q8.ptr,
                self.scratch.gate.ptr, b_i32, false)?;
            self.run_linear(&layer.shexp_up_w, self.scratch.x_norm.ptr, self.scratch.x_q8.ptr,
                self.scratch.up.ptr, b_i32, false)?;
            if layer.shexp_down_w.ty.uses_q8_1_gpu() {
                self.kernels.swiglu_and_q8_1(&self.cuda, self.scratch.gate.ptr, self.scratch.up.ptr,
                    self.scratch.mid_q8.ptr, cfg.shexp_ffn_dim as i32, b_i32, stream)?;
                self.run_linear(&layer.shexp_down_w, 0, self.scratch.mid_q8.ptr,
                    self.scratch.shexp_out.ptr, b_i32, false)?;
            } else {
                self.kernels.swiglu(&self.cuda, self.scratch.gate.ptr, self.scratch.up.ptr,
                    (batch * cfg.shexp_ffn_dim) as i32, stream)?;
                self.run_linear(&layer.shexp_down_w, self.scratch.gate.ptr, 0,
                    self.scratch.shexp_out.ptr, b_i32, false)?;
            }
            self.kernels.q4_shexp_gate_add(
                &self.cuda,
                self.scratch.x_norm.ptr,
                layer.shexp_gate.ptr,
                self.scratch.shexp_out.ptr,
                self.scratch.x.ptr,
                dim as i32,
                b_i32,
                stream,
            )?;

            // ---- Execute CPU RAM + NVMe-loaded experts concurrently with the queued GPU work ----
            let has_cpu_work = !ram_jobs.is_empty() || !nvme_waves.is_empty();
            let mut cpu_all_jobs: Vec<(usize, usize, Vec<(usize, f32)>)> = Vec::new();
            if has_cpu_work {
                // `h_x` was copied together with the router D2H above (no extra sync needed here).
                for bi in 0..batch {
                    quantize_f32_to_cpu_q8(
                        &self.scratch.h_x.as_f32_slice()[bi * dim..(bi + 1) * dim],
                        &mut self.scratch.cpu_q8_x[bi],
                    );
                }
                let h_delta = self.scratch.h_cpu_delta.as_f32_mut_slice();
                for v in h_delta.iter_mut() { *v = 0.0; }
                let mut t_cpu_s = 0.0f64;
                let mut t_io_s = 0.0f64;
                let mut io_bytes_total = 0u64;

                // Tier 1 RAM hits run while NVMe wave 0 DMA is in flight and GPU kernels execute.
                if !ram_jobs.is_empty() {
                    let t_c = Instant::now();
                    run_cpu_experts(
                        &self.cpu_pool, &self.ram_exp_cache, layer, dim, effn,
                        self.scratch.h_x.as_f32_slice(), &self.scratch.cpu_q8_x,
                        &ram_jobs, &mut self.scratch.cpu_gate, &mut self.scratch.cpu_q8_mid, h_delta,
                    );
                    t_cpu_s += dur_s(t_c.elapsed());
                }
                cpu_all_jobs.extend(ram_jobs);

                // Tier 2 NVMe waves: finish current wave -> set skips -> submit next -> run CPU on this wave.
                for wi in 0..nvme_waves.len() {
                    let t_fin = Instant::now();
                    let io_b = self.nvme_reader.finish_direct_wave()?;
                    t_io_s += dur_s(t_fin.elapsed());
                    io_bytes_total += io_b;
                    {
                        let rc = &mut self.ram_exp_cache;
                        let sk = &nvme_skips_vec[wi];
                        for (i, &(_, slot, _)) in nvme_waves[wi].1.iter().enumerate() {
                            rc.set_head_skips(slot, [sk[i * 3], sk[i * 3 + 1], sk[i * 3 + 2]]);
                        }
                    }
                    if wi + 1 < nvme_waves.len() {
                        let t_sub = Instant::now();
                        let (n_sub, sk) = self.nvme_reader.submit_direct_wave(&nvme_waves[wi + 1].0)?;
                        t_io_s += dur_s(t_sub.elapsed());
                        debug_assert_eq!(n_sub, nvme_waves[wi + 1].0.len());
                        nvme_skips_vec.push(sk[..nvme_waves[wi + 1].0.len()].to_vec());
                    }
                    let wave_jobs = std::mem::take(&mut nvme_waves[wi].1);
                    let t_c = Instant::now();
                    run_cpu_experts(
                        &self.cpu_pool, &self.ram_exp_cache, layer, dim, effn,
                        self.scratch.h_x.as_f32_slice(), &self.scratch.cpu_q8_x,
                        &wave_jobs, &mut self.scratch.cpu_gate, &mut self.scratch.cpu_q8_mid, h_delta,
                    );
                    t_cpu_s += dur_s(t_c.elapsed());
                    cpu_all_jobs.extend(wave_jobs);
                }

                // One async H2D + vec_add for ALL CPU contributions (queued after GPU kernels on stream).
                let d_bytes = batch * dim * 4;
                let t_up = Instant::now();
                self.cuda.h2d_async(self.scratch.cpu_delta_gpu.ptr, self.scratch.h_cpu_delta.ptr, d_bytes, stream)?;
                self.kernels.vec_add(&self.cuda, self.scratch.x.ptr, self.scratch.cpu_delta_gpu.ptr,
                    (batch * dim) as i32, stream)?;
                if is_decode {
                    stats.t_cpu_experts_s += t_cpu_s;
                    stats.t_nvme_io_s += t_io_s;
                    stats.nvme_bytes_read += io_bytes_total;
                    stats.pcie_bytes_xfer += d_bytes as u64;
                    stats.t_pcie_sync_s += dur_s(t_up.elapsed());
                }
            }

            // ---- Dynamic async hot-expert promotion + VRAM<->RAM swap-demotion ----
            // Promotions run on `copy_stream` (H2D staging) with async D2H demotion into `demote_pinned`;
            // the next forward step's `flush_pending_demote`/`begin_step` commits/waits for them.
            if !cpu_all_jobs.is_empty() {
                let t_prom = Instant::now();
                let max_promos = if self.vram_exp_cache.has_empty_slots() {
                    8
                } else if is_decode {
                    1
                } else {
                    4
                };
                let mut promoted_this_layer = 0usize;
                for &(eid, slot, _) in &cpu_all_jobs {
                    if promoted_this_layer >= max_promos {
                        break;
                    }
                    // Flush any prior in-flight demotion before queueing a new swap that reuses `demote_pinned`.
                    if self.pending_demote.is_some() && !self.vram_exp_cache.has_empty_slots() {
                        self.flush_pending_demote()?;
                    }
                    let key = ExpertKey { layer: il as u16, expert: eid as u16 };
                    let loc = self.layers[il].expert_locs[eid];
                    let (promoted, evicted) = {
                        let (gb, ub, db) = self.ram_exp_cache.slot_slices_sized(slot, loc.gate_bytes, loc.up_bytes, loc.down_bytes);
                        self.vram_exp_cache.maybe_promote_or_swap(&self.cuda, key, gb, ub, db)?
                    };
                    if promoted {
                        if let Some(ev_key) = evicted {
                            let ev_loc = self.layers[ev_key.layer as usize].expert_locs[ev_key.expert as usize];
                            // Reserve this RAM slot until the async D2H completes on `copy_stream`.
                            self.ram_exp_cache.reserve_for_demote(slot, key);
                            self.pending_demote = Some((slot, ev_key, ev_loc));
                            if is_decode {
                                stats.pcie_bytes_xfer += ev_loc.total_bytes() as u64;
                            }
                        } else {
                            self.ram_exp_cache.remove(key);
                        }
                        promoted_this_layer += 1;
                        if is_decode {
                            stats.vram_promotions += 1;
                            stats.pcie_bytes_xfer += loc.total_bytes() as u64;
                        }
                    }
                }
                if is_decode && promoted_this_layer > 0 {
                    stats.t_vram_promote_s += dur_s(t_prom.elapsed());
                }
            }
        }

        // 3. Final RMSNorm + LM head for LAST token in batch
        let t_final = Instant::now();
        let last_x_ptr = self.scratch.x.ptr + ((batch - 1) * dim * 4) as u64;
        self.kernels.rms_norm_and_q8_1(
            &self.cuda, last_x_ptr, self.output_norm.ptr,
            self.scratch.x_norm.ptr, self.scratch.x_q8.ptr,
            dim as i32, eps, 1, stream,
        )?;
        self.run_linear(&self.output_weight, self.scratch.x_norm.ptr, self.scratch.x_q8.ptr,
            self.scratch.logits.ptr, 1, false)?;
        self.cuda.d2h_async(
            self.scratch.h_logits.ptr, self.scratch.logits.ptr,
            cfg.vocab_size * 4, stream,
        )?;
        self.cuda.sync_stream(stream)?;
        if is_decode {
            stats.t_gpu_trunk_s += dur_s(t_final.elapsed());
            stats.vram_bytes_read += self.trunk_vram_bytes_per_tok;
            // Attention reads the f16 K/V cache up to the current position on full-attn layers.
            stats.vram_bytes_read += ((start_pos + 1)
                * self.attn_k_caches.len()
                * 2
                * cfg.n_kv_heads
                * cfg.head_dim
                * 2) as u64;
        }

        self.kv_pos += batch;
        self.peak_vram_bytes = self.peak_vram_bytes.max(self.cuda.peak_allocated_bytes());
        stats.peak_vram_bytes = stats.peak_vram_bytes.max(self.peak_vram_bytes);
        let (_, peak_ram) = get_process_ram_bytes();
        stats.peak_ram_bytes = stats.peak_ram_bytes.max(peak_ram);
        Ok(())
    }

    pub fn logits_row_mut(&mut self) -> &mut [f32] {
        &mut self.scratch.h_logits.as_f32_mut_slice()[..self.cfg.vocab_size]
    }

    pub fn generate<F: FnMut(u32, &Tokenizer)>(
        &mut self,
        prompt_tokens: &[u32],
        max_tokens: usize,
        sampler: &mut Sampler,
        on_token: F,
    ) -> Result<(Vec<u32>, RunStats), String> {
        let mut history = Vec::new();
        self.generate_incremental(prompt_tokens, &mut history, true, max_tokens, sampler, on_token)
    }

    pub fn generate_incremental<F: FnMut(u32, &Tokenizer)>(
        &mut self,
        new_tokens: &[u32],
        history: &mut Vec<u32>,
        reset_kv: bool,
        max_tokens: usize,
        sampler: &mut Sampler,
        mut on_token: F,
    ) -> Result<(Vec<u32>, RunStats), String> {
        let mut stats = RunStats::default();
        if reset_kv {
            self.reset_cache()?;
            history.clear();
        }
        if new_tokens.is_empty() {
            return Err("Empty prompt".into());
        }
        let t_prefill = Instant::now();
        let max_b = self.scratch.max_batch;
        let mut idx = 0;
        while idx < new_tokens.len() {
            let end = (idx + max_b).min(new_tokens.len());
            self.forward_tokens(&new_tokens[idx..end], &mut stats)?;
            idx = end;
        }
        history.extend_from_slice(new_tokens);
        stats.prompt_tokens = new_tokens.len();
        stats.prompt_time_s = dur_s(t_prefill.elapsed());
        stats.ttft_ms = stats.prompt_time_s * 1000.0;

        if max_tokens == 0 {
            return Ok((Vec::new(), stats));
        }

        let mut generated = Vec::with_capacity(max_tokens);
        let mut next_tok = {
            let logits = self.logits_row_mut();
            sampler.sample(logits, history)
        };
        if self.tokenizer.is_stop(next_tok) {
            return Ok((generated, stats));
        }
        generated.push(next_tok);
        history.push(next_tok);
        on_token(next_tok, &self.tokenizer);

        let t_dec = Instant::now();
        for step in 1..max_tokens {
            if self.kv_pos + 1 >= self.max_seq {
                break;
            }
            let t_tok = Instant::now();
            self.forward_tokens(&[next_tok], &mut stats)?;
            let dt = dur_s(t_tok.elapsed());
            if step <= 5 {
                stats.first5_time_s += dt;
                stats.first5_tokens += 1;
            } else {
                stats.steady_time_s += dt;
                stats.steady_tokens += 1;
            }
            next_tok = {
                let logits = self.logits_row_mut();
                sampler.sample(logits, history)
            };
            if self.tokenizer.is_stop(next_tok) {
                break;
            }
            generated.push(next_tok);
            history.push(next_tok);
            on_token(next_tok, &self.tokenizer);
        }
        stats.decode_time_s = dur_s(t_dec.elapsed());
        stats.decode_tokens = generated.len().saturating_sub(1);
        Ok((generated, stats))
    }
}

impl Drop for Qwen35MoeModel {
    fn drop(&mut self) {
        let _ = self.flush_pending_demote();
        let _ = self.cuda.sync_stream(self.cuda.compute_stream);
        self.output_norm.free_with(&self.cuda);
        self.output_weight.buf.free_with(&self.cuda);
        for l in &mut self.layers {
            l.attn_norm.free_with(&self.cuda);
            l.post_attn_norm.free_with(&self.cuda);
            match &mut l.mixer {
                Qwen35MoeMixer::Gdn {
                    qkv_proj, ba_proj, conv1d, ssm_dt, ssm_a, ssm_norm, ssm_out, ..
                } => {
                    match qkv_proj {
                        GdnQkvProj::Fused(w) => w.buf.free_with(&self.cuda),
                        GdnQkvProj::Separate { qkv, gate } => {
                            qkv.buf.free_with(&self.cuda);
                            gate.buf.free_with(&self.cuda);
                        }
                    }
                    match ba_proj {
                        GdnBaProj::Fused(w) => w.buf.free_with(&self.cuda),
                        GdnBaProj::Separate { beta, alpha } => {
                            beta.buf.free_with(&self.cuda);
                            alpha.buf.free_with(&self.cuda);
                        }
                    }
                    conv1d.free_with(&self.cuda);
                    ssm_dt.free_with(&self.cuda);
                    ssm_a.free_with(&self.cuda);
                    ssm_norm.free_with(&self.cuda);
                    ssm_out.buf.free_with(&self.cuda);
                }
                Qwen35MoeMixer::FullAttn { wq, wk, wv, wo, q_norm, k_norm, .. } => {
                    wq.buf.free_with(&self.cuda);
                    wk.buf.free_with(&self.cuda);
                    wv.buf.free_with(&self.cuda);
                    wo.buf.free_with(&self.cuda);
                    q_norm.free_with(&self.cuda);
                    k_norm.free_with(&self.cuda);
                }
            }
            l.router.buf.free_with(&self.cuda);
            l.shexp_gate.free_with(&self.cuda);
            l.shexp_gate_w.buf.free_with(&self.cuda);
            l.shexp_up_w.buf.free_with(&self.cuda);
            l.shexp_down_w.buf.free_with(&self.cuda);
        }
        for st in &mut self.gdn_states {
            st.s_state.free_with(&self.cuda);
            st.conv.free_with(&self.cuda);
        }
        for kc in &mut self.attn_k_caches { kc.free_with(&self.cuda); }
        for vc in &mut self.attn_v_caches { vc.free_with(&self.cuda); }
        self.vram_exp_cache.free_with(&self.cuda);
        let s = &mut self.scratch;
        for b in [
            &mut s.x, &mut s.x_norm, &mut s.x_q8, &mut s.qkv, &mut s.z, &mut s.ba,
            &mut s.beta_tmp, &mut s.alpha_tmp, &mut s.conv_out, &mut s.gdn_out,
            &mut s.ssm_q8, &mut s.attn_q, &mut s.attn_gate, &mut s.attn_k, &mut s.attn_v,
            &mut s.router_out, &mut s.gate, &mut s.up, &mut s.mid_q8, &mut s.moe_acc,
            &mut s.moe_tmp, &mut s.shexp_out, &mut s.cpu_delta_gpu, &mut s.logits,
        ] {
            b.free_with(&self.cuda);
        }
        s.h_router.free_with(&self.cuda);
        s.h_cpu_delta.free_with(&self.cuda);
        s.h_x.free_with(&self.cuda);
        s.h_logits.free_with(&self.cuda);
    }
}

/// Parallel CPU AVX2/AVX-512 VNNI execution of Tier 1 RAM + Tier 2 NVMe-loaded experts.
/// Accumulates weighted MoE deltas into `h_delta` [B, dim].
#[allow(clippy::too_many_arguments)]
fn run_cpu_experts(
    cpu_pool: &CpuPool,
    rcache: &RamExpertCache,
    layer: &Qwen35MoeLayer,
    dim: usize,
    effn: usize,
    h_x: &[f32],
    cpu_q8_x: &[Vec<CpuQ8Block>],
    jobs: &[(usize, usize, Vec<(usize, f32)>)], // (eid, ram_slot, routes)
    cpu_gate: &mut Vec<f32>,
    cpu_q8_mid: &mut Vec<Vec<CpuQ8Block>>,
    h_delta: &mut [f32],
) {
    let g_ty = layer.gate_ty;
    let u_ty = layer.up_ty;
    let d_ty = layer.down_ty;
    let g_row_bytes = g_ty.row_bytes(dim);
    let u_row_bytes = u_ty.row_bytes(dim);
    let d_row_bytes = d_ty.row_bytes(effn);
    let has_vnni = cpu_pool.has_vnni;

    struct CpuJob<'a> {
        g_bytes: &'a [u8],
        u_bytes: &'a [u8],
        d_bytes: &'a [u8],
        routes: &'a [(usize, f32)],
        mid_base: usize,
    }
    let mut total_mids = 0usize;
    let mut desc: Vec<CpuJob<'_>> = Vec::with_capacity(jobs.len());
    for (eid, slot, routes) in jobs {
        let loc = layer.expert_locs[*eid];
        let (g_b, u_b, d_b) = rcache.slot_slices_sized(*slot, loc.gate_bytes, loc.up_bytes, loc.down_bytes);
        desc.push(CpuJob { g_bytes: g_b, u_bytes: u_b, d_bytes: d_b, routes: routes.as_slice(), mid_base: total_mids });
        total_mids += routes.len();
    }
    if cpu_gate.len() < total_mids * effn {
        cpu_gate.resize(total_mids * effn, 0.0);
    }
    if cpu_q8_mid.len() < total_mids {
        cpu_q8_mid.resize_with(total_mids, Vec::new);
    }

    // Barrier 1: gate + up + SiLU(g)*u
    let total_rows = desc.len() * effn;
    let gate_ptr = cpu_gate.as_mut_ptr() as usize;
    cpu_pool.parallel_for(|tid, nt| {
        let chunk = (total_rows + nt - 1) / nt;
        let r0 = tid * chunk;
        let r1 = (r0 + chunk).min(total_rows);
        if r0 >= r1 { return; }
        let gate_base = gate_ptr as *mut f32;
        let mut g_tmp = [0.0f32; 16];
        let mut u_tmp = [0.0f32; 16];
        let mut cur = r0;
        while cur < r1 {
            let ji = cur / effn;
            let rs = cur % effn;
            let re = (r1 - ji * effn).min(effn);
            let job = &desc[ji];
            let n_tok = job.routes.len();
            let mut xs_f32: [&[f32]; 16] = [&[]; 16];
            let mut xs_q8: [&[CpuQ8Block]; 16] = [&[]; 16];
            for (t, &(bi, _)) in job.routes.iter().enumerate() {
                xs_f32[t] = &h_x[bi * dim..(bi + 1) * dim];
                xs_q8[t] = cpu_q8_x[bi].as_slice();
            }
            let xf = &xs_f32[..n_tok];
            let xq = &xs_q8[..n_tok];
            if n_tok == 1 && g_ty == u_ty {
                for r in rs..re {
                    let gw = &job.g_bytes[r * g_row_bytes..(r + 1) * g_row_bytes];
                    let uw = &job.u_bytes[r * u_row_bytes..(r + 1) * u_row_bytes];
                    let (gv, uv) = vec_dot_quant_2row_b1_dispatched(has_vnni, g_ty, gw, uw, xf[0], xq[0]);
                    let act = (gv / (1.0 + (-gv).exp())) * uv;
                    unsafe { *gate_base.add(job.mid_base * effn + r) = act; }
                }
            } else {
                for r in rs..re {
                    let gw = &job.g_bytes[r * g_row_bytes..(r + 1) * g_row_bytes];
                    let uw = &job.u_bytes[r * u_row_bytes..(r + 1) * u_row_bytes];
                    vec_dot_quant_multi_dispatched(has_vnni, g_ty, gw, xf, xq, &mut g_tmp[..n_tok]);
                    vec_dot_quant_multi_dispatched(has_vnni, u_ty, uw, xf, xq, &mut u_tmp[..n_tok]);
                    for t in 0..n_tok {
                        let gv = g_tmp[t];
                        let uv = u_tmp[t];
                        let act = (gv / (1.0 + (-gv).exp())) * uv;
                        unsafe { *gate_base.add((job.mid_base + t) * effn + r) = act; }
                    }
                }
            }
            cur = ji * effn + re;
        }
    });

    for m in 0..total_mids {
        quantize_f32_to_cpu_q8(&cpu_gate[m * effn..(m + 1) * effn], &mut cpu_q8_mid[m]);
    }

    // Barrier 2: down projection + weighted accumulate into h_delta
    let delta_ptr = h_delta.as_mut_ptr() as usize;
    let cpu_gate_ref = cpu_gate.as_slice();
    let cpu_q8_mid_ref = cpu_q8_mid.as_slice();
    cpu_pool.parallel_for(|tid, nt| {
        let chunk = (dim + nt - 1) / nt;
        let r0 = tid * chunk;
        let r1 = (r0 + chunk).min(dim);
        if r0 >= r1 { return; }
        let delta_base = delta_ptr as *mut f32;
        let mut d_tmp = [0.0f32; 16];
        for job in &desc {
            let n_tok = job.routes.len();
            let mut mf: [&[f32]; 16] = [&[]; 16];
            let mut mq: [&[CpuQ8Block]; 16] = [&[]; 16];
            for t in 0..n_tok {
                let m = job.mid_base + t;
                mf[t] = &cpu_gate_ref[m * effn..(m + 1) * effn];
                mq[t] = cpu_q8_mid_ref[m].as_slice();
            }
            let mfs = &mf[..n_tok];
            let mqs = &mq[..n_tok];
            if n_tok == 1 {
                let (bi, w) = job.routes[0];
                let mut r = r0;
                while r + 2 <= r1 {
                    let dw0 = &job.d_bytes[r * d_row_bytes..(r + 1) * d_row_bytes];
                    let dw1 = &job.d_bytes[(r + 1) * d_row_bytes..(r + 2) * d_row_bytes];
                    let (v0, v1) = vec_dot_quant_2row_b1_dispatched(has_vnni, d_ty, dw0, dw1, mfs[0], mqs[0]);
                    unsafe {
                        *delta_base.add(bi * dim + r) += w * v0;
                        *delta_base.add(bi * dim + r + 1) += w * v1;
                    }
                    r += 2;
                }
                if r < r1 {
                    let dw = &job.d_bytes[r * d_row_bytes..(r + 1) * d_row_bytes];
                    vec_dot_quant_multi_dispatched(has_vnni, d_ty, dw, mfs, mqs, &mut d_tmp[..1]);
                    unsafe { *delta_base.add(bi * dim + r) += w * d_tmp[0]; }
                }
            } else {
                for r in r0..r1 {
                    let dw = &job.d_bytes[r * d_row_bytes..(r + 1) * d_row_bytes];
                    vec_dot_quant_multi_dispatched(has_vnni, d_ty, dw, mfs, mqs, &mut d_tmp[..n_tok]);
                    for (t, &(bi, w)) in job.routes.iter().enumerate() {
                        unsafe { *delta_base.add(bi * dim + r) += w * d_tmp[t]; }
                    }
                }
            }
        }
    });
}
