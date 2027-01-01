use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use crate::cuda::{CudaContext, GpuBuf, PinnedBuf};
use crate::gguf::{GgufFile, TensorInfo};
use crate::gpu_ops::{GpuKernels, MoeDownArgs16, MoeGateUpArgs16};
use crate::model::{GpuWeight, LoadOptions};
use crate::profiler::{RunStats, dur_s, get_process_ram_bytes, get_system_ram_bytes};
use crate::quant::{
    CpuPool, CpuQ8Block, GgmlType, dequantize_row, quantize_f32_to_cpu_q8,
    vec_dot_quant_multi_dispatched,
};
use crate::sampler::Sampler;
use crate::tiered::{DirectNvmeReader, DirectReadRaw, ExpertDiskLoc, ExpertKey, RamExpertCache, VramExpertCache};
use crate::tokenizer::Tokenizer;

#[derive(Debug, Clone)]
pub struct DeepSeekConfig {
    pub n_layers: usize,
    pub n_layers_all: usize,
    pub leading_dense: usize,
    pub dim: usize,
    pub ffn_dim: usize,
    pub expert_ffn_dim: usize,
    pub n_experts: usize,
    pub n_experts_used: usize,
    pub n_expert_shared: usize,
    pub expert_gating_func: u32, // 1 = softmax, 2 = sigmoid
    pub expert_weights_norm: bool,
    pub expert_weights_scale: f32,
    pub n_expert_groups: usize,
    pub n_group_used: usize,
    pub vocab_size: usize,
    pub context_length: usize,
    pub n_heads: usize,
    pub is_mla_absorbed: bool,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub head_dim_k_mla: usize, // 192 (nope + rope)
    pub head_dim_v_mla: usize, // 128
    pub rope_dim: usize,       // 64
    pub nope_dim: usize,       // head_dim_k_mla - rope_dim = 128
    pub rms_eps: f32,
    pub rope_base: f32,
    pub rope_freq_scale: f32,
    pub yarn_ext_factor: f32,
    pub yarn_attn_factor: f32, // RoPE cos/sin mscale
    pub yarn_beta_fast: f32,
    pub yarn_beta_slow: f32,
    pub yarn_orig_ctx: usize,
    pub kq_scale: f32,
}

/// Compute exact `llama.cpp` `deepseek2` YaRN RoPE & `kq_scale` parameters (`deepseek2.cpp:3-13, 46-50, 434-439`).
pub fn compute_deepseek2_yarn_params(
    head_dim_k_mla: usize,
    is_yarn: bool,
    rope_factor: f32,
    yarn_log_multiplier_raw: f32,
) -> (f32, f32, f32, f32) {
    if !is_yarn || rope_factor <= 1.0 {
        return (1.0, 0.0, 1.0, 1.0 / (head_dim_k_mla as f32).sqrt());
    }
    let freq_scale = 1.0 / rope_factor;
    let ext_factor = 1.0f32;
    let rope_yarn_log_mul = yarn_log_multiplier_raw / 0.1f32;
    // Matches llama_model_deepseek2::get_yarn_attn_factor + llama_model::get_yarn_attn_factor
    let attn_factor_org = if rope_yarn_log_mul != 0.0 && rope_yarn_log_mul != 1.0 {
        1.0f32
    } else {
        1.0f32 + 0.1f32 * rope_factor.ln()
    };
    let mscale = attn_factor_org * (1.0f32 + 0.1f32 * rope_yarn_log_mul * rope_factor.ln());
    let kq_scale = (mscale * mscale) / (head_dim_k_mla as f32).sqrt();
    // In our rope_apply/mla_yarn_sincos kernels, `yarn_attn_factor` is applied directly as cos/sin magnitude
    // (without the extra *(1 + 0.1*ln(factor)) factor inside ggml_rope_ext), so pass `attn_factor_org`!
    (freq_scale, ext_factor, attn_factor_org, kq_scale)
}

/// Pure-CPU DeepSeek-V2/V3 MoE router (exact match to `llama-graph.cpp:2480-2603`):
/// supports Softmax (`gating=1`) and Sigmoid (`gating=2`), bias-assisted selection (`exp_probs_b`),
/// optional group-limited top-k (`n_groups > 1`), weight normalization, and weight scaling.
pub fn deepseek_route_topk(
    logits: &[f32],
    exp_probs_b: Option<&[f32]>,
    n_used: usize,
    gating_func: u32,
    norm_w: bool,
    w_scale: f32,
    n_groups: usize,
    n_group_used: usize,
) -> Vec<(usize, f32)> {
    let n = logits.len();
    let mut probs = vec![0.0f32; n];
    if gating_func == 2 {
        for i in 0..n {
            probs[i] = 1.0f32 / (1.0f32 + (-logits[i]).exp());
        }
    } else {
        let mut max_v = f32::NEG_INFINITY;
        for &v in logits {
            if v > max_v { max_v = v; }
        }
        let mut sum = 0.0f32;
        for i in 0..n {
            let e = (logits[i] - max_v).exp();
            probs[i] = e;
            sum += e;
        }
        let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        for p in &mut probs {
            *p *= inv;
        }
    }

    let mut sel = probs.clone();
    if let Some(bias) = exp_probs_b {
        for i in 0..n.min(bias.len()) {
            sel[i] += bias[i];
        }
    }

    // Optional group-limited top-k (DeepSeek-V3/R1)
    if n_groups > 1 && n_group_used > 0 && n_group_used < n_groups && n % n_groups == 0 {
        let per_grp = n / n_groups;
        let mut gscores: Vec<(usize, f32)> = (0..n_groups)
            .map(|g| {
                let slice = &sel[g * per_grp..(g + 1) * per_grp];
                let mut top1 = f32::NEG_INFINITY;
                let mut top2 = f32::NEG_INFINITY;
                for &v in slice {
                    if v > top1 {
                        top2 = top1;
                        top1 = v;
                    } else if v > top2 {
                        top2 = v;
                    }
                }
                let s = if per_grp >= 2 { top1 + top2 } else { top1 };
                (g, s)
            })
            .collect();
        gscores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut keep = vec![false; n_groups];
        for &(g, _) in gscores.iter().take(n_group_used) {
            keep[g] = true;
        }
        for g in 0..n_groups {
            if !keep[g] {
                for i in g * per_grp..(g + 1) * per_grp {
                    sel[i] = f32::NEG_INFINITY;
                }
            }
        }
    }

    let mut idxs: Vec<usize> = (0..n).collect();
    idxs.sort_by(|&a, &b| sel[b].total_cmp(&sel[a]).then_with(|| a.cmp(&b)));
    let k = n_used.min(n);
    let mut out: Vec<(usize, f32)> = idxs[..k].iter().map(|&e| (e, probs[e])).collect();

    if norm_w {
        let sum: f32 = out.iter().map(|x| x.1).sum();
        let denom = sum.max(6.103515625e-5f32);
        for item in &mut out {
            item.1 /= denom;
        }
    }
    if w_scale != 0.0 && w_scale != 1.0 {
        for item in &mut out {
            item.1 *= w_scale;
        }
    }
    out
}

impl DeepSeekConfig {
    pub fn from_gguf(g: &GgufFile) -> Result<Self, String> {
        let p = "deepseek2";
        let n_layers_all = g.get_u32(&format!("{p}.block_count")).ok_or("missing deepseek2.block_count")? as usize;
        let nextn = g.get_u32(&format!("{p}.nextn_predict_layers")).unwrap_or(0) as usize;
        let n_layers = n_layers_all.saturating_sub(nextn);
        let leading_dense = g.get_u32(&format!("{p}.leading_dense_block_count")).unwrap_or(1) as usize;
        let dim = g.get_u32(&format!("{p}.embedding_length")).ok_or("missing deepseek2.embedding_length")? as usize;
        let ffn_dim = g.get_u32(&format!("{p}.feed_forward_length")).unwrap_or(dim as u32 * 4) as usize;
        let expert_ffn_dim = g
            .get_u32(&format!("{p}.expert_feed_forward_length"))
            .or_else(|| g.get_u32_arr(&format!("{p}.expert_feed_forward_length")).and_then(|v| v.first().copied()))
            .unwrap_or(1408) as usize;
        let n_experts = g.get_u32(&format!("{p}.expert_count")).unwrap_or(0) as usize;
        let n_experts_used = g.get_u32(&format!("{p}.expert_used_count")).unwrap_or(0) as usize;
        let n_expert_shared = g.get_u32(&format!("{p}.expert_shared_count")).unwrap_or(0) as usize;
        let expert_gating_func = g.get_u32(&format!("{p}.expert_gating_func")).unwrap_or(1);
        let expert_weights_norm = g.get_bool(&format!("{p}.expert_weights_norm")).unwrap_or(false);
        let expert_weights_scale = g.get_f32(&format!("{p}.expert_weights_scale")).unwrap_or(1.0);
        let n_expert_groups = g.get_u32(&format!("{p}.expert_group_count")).unwrap_or(1) as usize;
        let n_group_used = g.get_u32(&format!("{p}.expert_group_used_count")).unwrap_or(1) as usize;

        let n_heads = g.get_u32(&format!("{p}.attention.head_count")).ok_or("missing deepseek2.attention.head_count")? as usize;
        let kv_lora_rank = g.get_u32(&format!("{p}.attention.kv_lora_rank")).ok_or("missing deepseek2.attention.kv_lora_rank")? as usize;
        let context_length = g.get_u32(&format!("{p}.context_length")).unwrap_or(16384) as usize;
        if n_layers == 0 || dim == 0 || n_heads == 0 {
            return Err(format!("Invalid deepseek2 dimensions: n_layers={n_layers}, dim={dim}, n_heads={n_heads}"));
        }
        if kv_lora_rank == 0 || kv_lora_rank > 512 {
            return Err(format!("Unsupported deepseek2 kv_lora_rank={kv_lora_rank} (supported: 1..=512)"));
        }
        let q_lora_rank = if g.has_tensor("blk.0.attn_q_a.weight") {
            g.get_u32(&format!("{p}.attention.q_lora_rank")).unwrap_or(0) as usize
        } else {
            0
        };
        let is_mla_absorbed = g.has_tensor("blk.0.attn_k_b.weight") && g.has_tensor("blk.0.attn_v_b.weight");
        let head_dim_k_mla = g
            .get_u32(&format!("{p}.attention.key_length_mla"))
            .or_else(|| g.get_u32(&format!("{p}.attention.key_length")))
            .unwrap_or(192) as usize;
        let head_dim_v_mla = g
            .get_u32(&format!("{p}.attention.value_length_mla"))
            .or_else(|| g.get_u32(&format!("{p}.attention.value_length")))
            .unwrap_or(128) as usize;
        let rope_dim = g.get_u32(&format!("{p}.rope.dimension_count")).unwrap_or(64) as usize;
        if head_dim_k_mla <= rope_dim || head_dim_k_mla > 640 {
            return Err(format!(
                "Unsupported deepseek2 head_dim_k_mla={head_dim_k_mla} (must be > rope_dim={rope_dim} and <= 640)"
            ));
        }
        if kv_lora_rank + rope_dim > 640 {
            return Err(format!(
                "Unsupported deepseek2 absorbed key dim kv_lora_rank+rope_dim={} (max 640)",
                kv_lora_rank + rope_dim
            ));
        }
        if head_dim_v_mla == 0 || head_dim_v_mla > 512 {
            return Err(format!("Unsupported deepseek2 head_dim_v_mla={head_dim_v_mla} (supported: 1..=512)"));
        }
        let nope_dim = head_dim_k_mla - rope_dim;
        let rms_eps = g.get_f32(&format!("{p}.attention.layer_norm_rms_epsilon")).unwrap_or(1e-6);
        let rope_base = g.get_f32(&format!("{p}.rope.freq_base")).unwrap_or(10000.0);

        let scaling_type = g.get_str(&format!("{p}.rope.scaling.type")).unwrap_or("none");
        let is_yarn = scaling_type == "yarn";
        let rope_factor = g.get_f32(&format!("{p}.rope.scaling.factor")).unwrap_or(1.0);
        let yarn_log_mul = g.get_f32(&format!("{p}.rope.scaling.yarn_log_multiplier")).unwrap_or(0.0);
        let yarn_orig_ctx = g.get_u32(&format!("{p}.rope.scaling.original_context_length")).unwrap_or(4096) as usize;
        let yarn_beta_fast = g.get_f32(&format!("{p}.rope.scaling.yarn_beta_fast")).unwrap_or(32.0);
        let yarn_beta_slow = g.get_f32(&format!("{p}.rope.scaling.yarn_beta_slow")).unwrap_or(1.0);

        let (rope_freq_scale, yarn_ext_factor, yarn_attn_factor, kq_scale) =
            compute_deepseek2_yarn_params(head_dim_k_mla, is_yarn, rope_factor, yarn_log_mul);

        let emb = g.tensor("token_embd.weight")?;
        if emb.dims.len() < 2 {
            return Err(format!("Corrupted deepseek2 token_embd.weight: expected 2D, got {}D", emb.dims.len()));
        }
        let vocab_size = emb.dims[1] as usize;

        Ok(Self {
            n_layers,
            n_layers_all,
            leading_dense,
            dim,
            ffn_dim,
            expert_ffn_dim,
            n_experts,
            n_experts_used,
            n_expert_shared,
            expert_gating_func,
            expert_weights_norm,
            expert_weights_scale,
            n_expert_groups,
            n_group_used,
            vocab_size,
            context_length,
            n_heads,
            is_mla_absorbed,
            q_lora_rank,
            kv_lora_rank,
            head_dim_k_mla,
            head_dim_v_mla,
            rope_dim,
            nope_dim,
            rms_eps,
            rope_base,
            rope_freq_scale,
            yarn_ext_factor,
            yarn_attn_factor,
            yarn_beta_fast,
            yarn_beta_slow,
            yarn_orig_ctx,
            kq_scale,
        })
    }
}

enum QProj {
    Direct(GpuWeight),
    LoRA { wq_a: GpuWeight, q_a_norm: GpuBuf, wq_b: GpuWeight },
}

enum KvExpand {
    Absorbed {
        wk_b: GpuBuf,
        wk_b_ty: GgmlType,
        wk_b_head_bytes: usize,
        wv_b: GpuBuf,
        wv_b_ty: GgmlType,
        wv_b_head_bytes: usize,
    },
    Unabsorbed {
        wkv_b: GpuWeight,
    },
}

enum DeepSeekFfn {
    Dense {
        gate: GpuWeight,
        up: GpuWeight,
        down: GpuWeight,
    },
    Moe {
        router: GpuWeight,
        exp_probs_b: Option<Vec<f32>>,
        gate_ty: GgmlType,
        up_ty: GgmlType,
        down_ty: GgmlType,
        expert_locs: Vec<ExpertDiskLoc>,
        shexp_gate: Option<GpuWeight>,
        shexp_up: Option<GpuWeight>,
        shexp_down: Option<GpuWeight>,
    },
}

struct DeepSeekLayer {
    attn_norm: GpuBuf,
    q_proj: QProj,
    wkv_a_mqa: GpuWeight,
    kv_a_norm: GpuBuf,
    kv_expand: KvExpand,
    wo: GpuWeight,
    ffn_norm: GpuBuf,
    ffn: DeepSeekFfn,
}

struct DeepSeekScratch {
    max_batch: usize,
    x: GpuBuf,
    x_norm: GpuBuf,
    x_q8: GpuBuf,
    q_a: Option<GpuBuf>,
    q_a_norm: Option<GpuBuf>,
    q_a_q8: Option<GpuBuf>,
    q_full: GpuBuf,          // [B, H * head_dim_k_mla]
    q_nope_hbd: GpuBuf,      // [H, B, nope]
    q_nope_q8: GpuBuf,       // [H, B, nope / 32 * 40]
    q_abs_hbd: GpuBuf,       // [H, B, kv_lora]
    q_pe_bhr: GpuBuf,        // [B, H, rope]
    q_cur: GpuBuf,           // [B, H, kv_lora + rope]
    kv_cmpr_pe: GpuBuf,      // [B, kv_lora + rope]
    kv_cmpr: GpuBuf,         // [B, kv_lora]
    kv_cmpr_norm: GpuBuf,    // [B, kv_lora]
    kv_cmpr_q8: GpuBuf,      // [B, kv_lora / 32 * 40]
    kv_expanded: GpuBuf,     // [B, H * (nope + v_dim)] (for unabsorbed)
    attn_latent_hbd: GpuBuf, // [H, B, kv_lora] (absorbed) or [B, H, v_dim] (unabsorbed)
    attn_latent_q8: GpuBuf,  // [H, B, kv_lora / 32 * 40]
    attn_v_hbd: GpuBuf,      // [H, B, v_dim]
    attn_out: GpuBuf,        // [B, H * v_dim]
    attn_out_q8: GpuBuf,     // [B, H * v_dim / 32 * 40]
    // FFN / MoE scratch
    ffn_gate: GpuBuf,        // [B, max(ffn_dim, shexp_dim)]
    ffn_up: GpuBuf,          // [B, max(ffn_dim, shexp_dim)]
    ffn_mid_q8: GpuBuf,      // [B, max(ffn_dim, shexp_dim) / 32 * 40]
    router_out: GpuBuf,      // [B, n_experts]
    h_router: PinnedBuf,
    moe_gate: GpuBuf,        // [16, expert_ffn_dim]
    moe_up: GpuBuf,          // [16, expert_ffn_dim]
    moe_mid_q8: GpuBuf,      // [16, expert_ffn_dim / 32 * 40]
    moe_tmp: GpuBuf,         // [B, dim]
    logits: GpuBuf,          // [vocab_size]
    h_logits: PinnedBuf,
    // Reusable CPU buffers for Tier 1/2 RAM/NVMe experts
    cpu_x_f32: Vec<f32>,
    cpu_q8_rows: Vec<Vec<CpuQ8Block>>,
    cpu_delta: Vec<f32>,
    cpu_exp_gate: Vec<f32>,
    cpu_exp_up: Vec<f32>,
    cpu_exp_mid: Vec<f32>,
    cpu_exp_mid_q8: Vec<CpuQ8Block>,
}

pub struct DeepSeekModel {
    pub gguf: GgufFile,
    pub cfg: DeepSeekConfig,
    pub tokenizer: Tokenizer,
    pub cuda: Arc<CudaContext>,
    pub kernels: Arc<GpuKernels>,
    cpu_pool: CpuPool,
    tok_emb_info: TensorInfo,
    output_norm: GpuBuf,
    output_weight: GpuWeight,
    layers: Vec<DeepSeekLayer>,
    k_caches: Vec<GpuBuf>,
    v_caches: Vec<Option<GpuBuf>>,
    vram_cache: Option<VramExpertCache>,
    ram_cache: Option<RamExpertCache>,
    nvme_reader: Option<DirectNvmeReader>,
    scratch: DeepSeekScratch,
    pub kv_pos: usize,
    pub max_seq: usize,
    pub peak_vram_bytes: usize,
    trunk_vram_bytes_per_step: u64,
}

#[inline]
fn q8_1_row_bytes(k: usize) -> usize {
    ((k + 31) / 32) * 40
}

fn load_gpu_weight(g: &GgufFile, name: &str, cuda: &CudaContext) -> Result<GpuWeight, String> {
    let info = g.tensor(name)?;
    let cols = info.dims[0] as usize;
    let rows = info.dims.get(1).copied().unwrap_or(1) as usize;
    let raw = g.tensor_bytes(info);
    let buf = GpuBuf::from_bytes(cuda, raw)?;
    Ok(GpuWeight { buf, ty: info.ggml_type, rows, cols })
}

fn load_f32_vec(g: &GgufFile, name: &str) -> Result<Vec<f32>, String> {
    let info = g.tensor(name)?;
    let n_elem: usize = info.dims.iter().map(|&d| d as usize).product();
    let raw = g.tensor_bytes(info);
    let mut vals = vec![0.0f32; n_elem];
    match info.ggml_type {
        GgmlType::F32 => {
            for (i, ch) in raw.chunks_exact(4).enumerate() {
                vals[i] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            }
        }
        other => {
            let ne0 = info.dims[0] as usize;
            let nrows = n_elem / ne0;
            let rbytes = other.row_bytes(ne0);
            for r in 0..nrows {
                dequantize_row(other, &raw[r * rbytes..(r + 1) * rbytes], &mut vals[r * ne0..(r + 1) * ne0]);
            }
        }
    }
    Ok(vals)
}

fn load_f32_gpu(g: &GgufFile, name: &str, cuda: &CudaContext) -> Result<GpuBuf, String> {
    let vals = load_f32_vec(g, name)?;
    GpuBuf::from_f32(cuda, &vals)
}

impl DeepSeekModel {
    pub(crate) fn expert_slots(&self) -> usize {
        self.ram_cache.as_ref().map_or(0, RamExpertCache::capacity_slots)
    }

    pub fn load(
        path: &str,
        cuda: Arc<CudaContext>,
        kernels: Arc<GpuKernels>,
        opts: &LoadOptions,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let gguf = GgufFile::open(path)?;
        let cfg = DeepSeekConfig::from_gguf(&gguf)?;
        let tokenizer = Tokenizer::from_gguf(&gguf)?;

        let max_seq = opts.max_ctx.min(cfg.context_length.max(128)).max(128);
        let max_batch = opts.max_batch.clamp(1, 16);

        // Pre-check GPU trunk + KV + scratch footprint against safe VRAM headroom BEFORE allocating!
        let (free_vram_pre, total_vram) = cuda.mem_info()?;
        let vram_reserve = 260 * 1024 * 1024usize;
        let max_allowed_vram = if opts.vram_budget_mb > 0 {
            (opts.vram_budget_mb * 1024 * 1024).min(free_vram_pre.saturating_sub(vram_reserve))
        } else {
            free_vram_pre.saturating_sub(vram_reserve)
        };
        let output_name = if gguf.has_tensor("output.weight") { "output.weight" } else { "token_embd.weight" };
        let mut est_trunk_vram = gguf.tensor(output_name)?.nbytes + cfg.dim * 4;
        for il in 0..cfg.n_layers {
            for suffix in &[
                "attn_q.weight", "attn_q_a.weight", "attn_q_b.weight", "attn_kv_a_mqa.weight",
                "attn_k_b.weight", "attn_v_b.weight", "attn_kv_b.weight", "attn_output.weight",
                "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", "ffn_gate_inp.weight",
                "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
            ] {
                if let Some(ti) = gguf.tensors.get(&format!("blk.{il}.{suffix}")) {
                    est_trunk_vram += ti.nbytes;
                }
            }
            est_trunk_vram += if cfg.is_mla_absorbed {
                max_seq * (cfg.kv_lora_rank + cfg.rope_dim) * 2
            } else {
                max_seq * cfg.n_heads * (cfg.head_dim_k_mla + cfg.head_dim_v_mla) * 2
            };
        }
        let est_scratch_vram = max_batch * (cfg.dim * 12 + cfg.n_heads * (cfg.kv_lora_rank + cfg.head_dim_k_mla) * 8)
            + cfg.vocab_size * 4;
        if !opts.force_cpu_only && est_trunk_vram + est_scratch_vram > max_allowed_vram {
            return Err(format!(
                "DeepSeek GPU-resident trunk + KV ({:.0} MiB) exceeds safe VRAM budget ({:.0} MiB with 260 MiB OS reserve). \
                 Reduce --ctx (currently {max_seq}) or use a smaller quantization.",
                (est_trunk_vram + est_scratch_vram) as f64 / 1048576.0,
                max_allowed_vram as f64 / 1048576.0
            ));
        }

        let vram_before_trunk = cuda.allocated_bytes();
        let tok_emb_info = gguf.tensor("token_embd.weight")?.clone();
        let output_weight = load_gpu_weight(&gguf, output_name, &cuda)?;
        let output_norm = load_f32_gpu(&gguf, "output_norm.weight", &cuda)?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut max_gate_exp_bytes = 0usize;
        let mut max_up_exp_bytes = 0usize;
        let mut max_down_exp_bytes = 0usize;
        let mut total_moe_experts = 0usize;
        let mut shexp_max_dim = cfg.ffn_dim;

        for il in 0..cfg.n_layers {
            let attn_norm = load_f32_gpu(&gguf, &format!("blk.{il}.attn_norm.weight"), &cuda)?;
            let q_proj = if cfg.q_lora_rank > 0 {
                QProj::LoRA {
                    wq_a: load_gpu_weight(&gguf, &format!("blk.{il}.attn_q_a.weight"), &cuda)?,
                    q_a_norm: load_f32_gpu(&gguf, &format!("blk.{il}.attn_q_a_norm.weight"), &cuda)?,
                    wq_b: load_gpu_weight(&gguf, &format!("blk.{il}.attn_q_b.weight"), &cuda)?,
                }
            } else {
                QProj::Direct(load_gpu_weight(&gguf, &format!("blk.{il}.attn_q.weight"), &cuda)?)
            };
            let wkv_a_mqa = load_gpu_weight(&gguf, &format!("blk.{il}.attn_kv_a_mqa.weight"), &cuda)?;
            let kv_a_norm = load_f32_gpu(&gguf, &format!("blk.{il}.attn_kv_a_norm.weight"), &cuda)?;

            let kv_expand = if cfg.is_mla_absorbed {
                let kb_info = gguf.tensor(&format!("blk.{il}.attn_k_b.weight"))?;
                let vb_info = gguf.tensor(&format!("blk.{il}.attn_v_b.weight"))?;
                let wk_b = GpuBuf::from_bytes(&cuda, gguf.tensor_bytes(kb_info))?;
                let wv_b = GpuBuf::from_bytes(&cuda, gguf.tensor_bytes(vb_info))?;
                KvExpand::Absorbed {
                    wk_b,
                    wk_b_ty: kb_info.ggml_type,
                    wk_b_head_bytes: kb_info.nbytes / cfg.n_heads,
                    wv_b,
                    wv_b_ty: vb_info.ggml_type,
                    wv_b_head_bytes: vb_info.nbytes / cfg.n_heads,
                }
            } else {
                KvExpand::Unabsorbed {
                    wkv_b: load_gpu_weight(&gguf, &format!("blk.{il}.attn_kv_b.weight"), &cuda)?,
                }
            };
            let wo = load_gpu_weight(&gguf, &format!("blk.{il}.attn_output.weight"), &cuda)?;
            let ffn_norm = load_f32_gpu(&gguf, &format!("blk.{il}.ffn_norm.weight"), &cuda)?;

            let ffn = if il < cfg.leading_dense || cfg.n_experts == 0 {
                DeepSeekFfn::Dense {
                    gate: load_gpu_weight(&gguf, &format!("blk.{il}.ffn_gate.weight"), &cuda)?,
                    up: load_gpu_weight(&gguf, &format!("blk.{il}.ffn_up.weight"), &cuda)?,
                    down: load_gpu_weight(&gguf, &format!("blk.{il}.ffn_down.weight"), &cuda)?,
                }
            } else {
                let router = load_gpu_weight(&gguf, &format!("blk.{il}.ffn_gate_inp.weight"), &cuda)?;
                let exp_probs_b = if gguf.has_tensor(&format!("blk.{il}.exp_probs_b.bias")) {
                    Some(load_f32_vec(&gguf, &format!("blk.{il}.exp_probs_b.bias"))?)
                } else {
                    None
                };
                let g_info = gguf.tensor(&format!("blk.{il}.ffn_gate_exps.weight"))?;
                let u_info = gguf.tensor(&format!("blk.{il}.ffn_up_exps.weight"))?;
                let d_info = gguf.tensor(&format!("blk.{il}.ffn_down_exps.weight"))?;
                let g_exp = g_info.nbytes / cfg.n_experts;
                let u_exp = u_info.nbytes / cfg.n_experts;
                let d_exp = d_info.nbytes / cfg.n_experts;
                max_gate_exp_bytes = max_gate_exp_bytes.max(g_exp);
                max_up_exp_bytes = max_up_exp_bytes.max(u_exp);
                max_down_exp_bytes = max_down_exp_bytes.max(d_exp);
                let mut expert_locs = Vec::with_capacity(cfg.n_experts);
                for e in 0..cfg.n_experts {
                    expert_locs.push(ExpertDiskLoc {
                        gate_off: g_info.file_offset + (e * g_exp) as u64,
                        gate_bytes: g_exp,
                        up_off: u_info.file_offset + (e * u_exp) as u64,
                        up_bytes: u_exp,
                        down_off: d_info.file_offset + (e * d_exp) as u64,
                        down_bytes: d_exp,
                    });
                }
                total_moe_experts += cfg.n_experts;

                let (shexp_gate, shexp_up, shexp_down) = if gguf.has_tensor(&format!("blk.{il}.ffn_gate_shexp.weight")) {
                    let sg = load_gpu_weight(&gguf, &format!("blk.{il}.ffn_gate_shexp.weight"), &cuda)?;
                    let su = load_gpu_weight(&gguf, &format!("blk.{il}.ffn_up_shexp.weight"), &cuda)?;
                    let sd = load_gpu_weight(&gguf, &format!("blk.{il}.ffn_down_shexp.weight"), &cuda)?;
                    shexp_max_dim = shexp_max_dim.max(sg.rows);
                    (Some(sg), Some(su), Some(sd))
                } else {
                    (None, None, None)
                };

                DeepSeekFfn::Moe {
                    router,
                    exp_probs_b,
                    gate_ty: g_info.ggml_type,
                    up_ty: u_info.ggml_type,
                    down_ty: d_info.ggml_type,
                    expert_locs,
                    shexp_gate,
                    shexp_up,
                    shexp_down,
                }
            };

            layers.push(DeepSeekLayer {
                attn_norm,
                q_proj,
                wkv_a_mqa,
                kv_a_norm,
                kv_expand,
                wo,
                ffn_norm,
                ffn,
            });
        }

        // Allocate MLA KV Caches
        let mut k_caches = Vec::with_capacity(cfg.n_layers);
        let mut v_caches = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            if cfg.is_mla_absorbed {
                // Absorbed MLA: 1 single latent head of (kv_lora_rank + rope_dim) FP16! V_cache shares K_cache!
                let kc = GpuBuf::alloc(&cuda, max_seq * (cfg.kv_lora_rank + cfg.rope_dim) * 2)?;
                cuda.memset_zero(kc.ptr, kc.bytes)?;
                k_caches.push(kc);
                v_caches.push(None);
            } else {
                let kc = GpuBuf::alloc(&cuda, max_seq * cfg.n_heads * cfg.head_dim_k_mla * 2)?;
                let vc = GpuBuf::alloc(&cuda, max_seq * cfg.n_heads * cfg.head_dim_v_mla * 2)?;
                cuda.memset_zero(kc.ptr, kc.bytes)?;
                cuda.memset_zero(vc.ptr, vc.bytes)?;
                k_caches.push(kc);
                v_caches.push(Some(vc));
            }
        }

        let kv_total_d = cfg.kv_lora_rank + cfg.rope_dim;
        let trunk_vram_bytes_per_step = cuda.allocated_bytes().saturating_sub(vram_before_trunk) as u64;
        let max_k_q8 = cfg.dim.max(cfg.kv_lora_rank).max(cfg.n_heads * cfg.head_dim_v_mla).max(shexp_max_dim).max(cfg.expert_ffn_dim);
        let scratch = DeepSeekScratch {
            max_batch,
            x: GpuBuf::alloc(&cuda, max_batch * cfg.dim * 4)?,
            x_norm: GpuBuf::alloc(&cuda, max_batch * cfg.dim * 4)?,
            x_q8: GpuBuf::alloc(&cuda, max_batch * q8_1_row_bytes(max_k_q8))?,
            q_a: if cfg.q_lora_rank > 0 { Some(GpuBuf::alloc(&cuda, max_batch * cfg.q_lora_rank * 4)?) } else { None },
            q_a_norm: if cfg.q_lora_rank > 0 { Some(GpuBuf::alloc(&cuda, max_batch * cfg.q_lora_rank * 4)?) } else { None },
            q_a_q8: if cfg.q_lora_rank > 0 { Some(GpuBuf::alloc(&cuda, max_batch * q8_1_row_bytes(cfg.q_lora_rank))?) } else { None },
            q_full: GpuBuf::alloc(&cuda, max_batch * cfg.n_heads * cfg.head_dim_k_mla * 4)?,
            q_nope_hbd: GpuBuf::alloc(&cuda, cfg.n_heads * max_batch * cfg.nope_dim * 4)?,
            q_nope_q8: GpuBuf::alloc(&cuda, cfg.n_heads * max_batch * q8_1_row_bytes(cfg.nope_dim))?,
            q_abs_hbd: GpuBuf::alloc(&cuda, cfg.n_heads * max_batch * cfg.kv_lora_rank * 4)?,
            q_pe_bhr: GpuBuf::alloc(&cuda, max_batch * cfg.n_heads * cfg.rope_dim * 4)?,
            q_cur: GpuBuf::alloc(&cuda, max_batch * cfg.n_heads * kv_total_d * 4)?,
            kv_cmpr_pe: GpuBuf::alloc(&cuda, max_batch * kv_total_d * 4)?,
            kv_cmpr: GpuBuf::alloc(&cuda, max_batch * cfg.kv_lora_rank * 4)?,
            kv_cmpr_norm: GpuBuf::alloc(&cuda, max_batch * cfg.kv_lora_rank * 4)?,
            kv_cmpr_q8: GpuBuf::alloc(&cuda, max_batch * q8_1_row_bytes(cfg.kv_lora_rank))?,
            kv_expanded: GpuBuf::alloc(
                &cuda,
                if cfg.is_mla_absorbed { 64 } else { max_batch * cfg.n_heads * (cfg.nope_dim + cfg.head_dim_v_mla) * 4 },
            )?,
            attn_latent_hbd: GpuBuf::alloc(&cuda, cfg.n_heads * max_batch * cfg.kv_lora_rank.max(cfg.head_dim_v_mla) * 4)?,
            attn_latent_q8: GpuBuf::alloc(&cuda, cfg.n_heads * max_batch * q8_1_row_bytes(cfg.kv_lora_rank))?,
            attn_v_hbd: GpuBuf::alloc(&cuda, cfg.n_heads * max_batch * cfg.head_dim_v_mla * 4)?,
            attn_out: GpuBuf::alloc(&cuda, max_batch * cfg.n_heads * cfg.head_dim_v_mla * 4)?,
            attn_out_q8: GpuBuf::alloc(&cuda, max_batch * q8_1_row_bytes(cfg.n_heads * cfg.head_dim_v_mla))?,
            ffn_gate: GpuBuf::alloc(&cuda, max_batch * shexp_max_dim * 4)?,
            ffn_up: GpuBuf::alloc(&cuda, max_batch * shexp_max_dim * 4)?,
            ffn_mid_q8: GpuBuf::alloc(&cuda, max_batch * q8_1_row_bytes(shexp_max_dim))?,
            router_out: GpuBuf::alloc(&cuda, max_batch * cfg.n_experts.max(1) * 4)?,
            h_router: PinnedBuf::alloc(&cuda, max_batch * cfg.n_experts.max(1) * 4)?,
            moe_gate: GpuBuf::alloc(&cuda, 16 * cfg.expert_ffn_dim.max(32) * 4)?,
            moe_up: GpuBuf::alloc(&cuda, 16 * cfg.expert_ffn_dim.max(32) * 4)?,
            moe_mid_q8: GpuBuf::alloc(&cuda, 16 * q8_1_row_bytes(cfg.expert_ffn_dim.max(32)))?,
            moe_tmp: GpuBuf::alloc(&cuda, max_batch * cfg.dim * 4)?,
            logits: GpuBuf::alloc(&cuda, cfg.vocab_size * 4)?,
            h_logits: PinnedBuf::alloc(&cuda, cfg.vocab_size * 4)?,
            cpu_x_f32: vec![0.0f32; max_batch * cfg.dim],
            cpu_q8_rows: (0..max_batch).map(|_| Vec::with_capacity((cfg.dim + 31) / 32)).collect(),
            cpu_delta: vec![0.0f32; max_batch * cfg.dim],
            cpu_exp_gate: vec![0.0f32; max_batch * cfg.expert_ffn_dim.max(32)],
            cpu_exp_up: vec![0.0f32; max_batch * cfg.expert_ffn_dim.max(32)],
            cpu_exp_mid: vec![0.0f32; max_batch * cfg.expert_ffn_dim.max(32)],
            cpu_exp_mid_q8: Vec::with_capacity((cfg.expert_ffn_dim.max(32) + 31) / 32),
        };

        // Allocate 3-Tier VRAM / RAM / NVMe Expert Caches with strict laptop memory guardrails!
        let (free_vram, _total_vram_post) = cuda.mem_info()?;
        let (avail_ram, _total_ram) = get_system_ram_bytes();

        let (vram_cache, ram_cache, nvme_reader) = if total_moe_experts > 0 {
            // No static expert preloader here. Keep MLA on the GPU and the
            // routed experts on the same CPU path for each server request.
            let vram_budget = if opts.force_cpu_only || opts.fixed_experts {
                0
            } else if opts.vram_budget_mb > 0 {
                let used_now = cuda.allocated_bytes();
                let rem_opt = (opts.vram_budget_mb * 1024 * 1024).saturating_sub(used_now);
                rem_opt.min(free_vram.saturating_sub(vram_reserve))
            } else {
                free_vram.saturating_sub(vram_reserve)
            };
            let vc = VramExpertCache::with_policy(
                &cuda,
                vram_budget,
                max_gate_exp_bytes,
                max_up_exp_bytes,
                max_down_exp_bytes,
                cfg.n_layers,
                cfg.n_experts,
                total_moe_experts,
                opts.elastic,
            )?;

            // Leave >= 2.0 GiB OS RAM headroom on 16 GB laptop!
            let ram_reserve = 2048u64 * 1024 * 1024;
            let max_safe_ram = avail_ram.saturating_sub(ram_reserve) as usize;
            let ram_budget = if opts.ram_cache_mb > 0 {
                (opts.ram_cache_mb * 1024 * 1024).min(max_safe_ram.max(128 * 1024 * 1024))
            } else {
                (max_safe_ram * 75 / 100).max(128 * 1024 * 1024)
            };
            let rc = RamExpertCache::with_policy(
                ram_budget,
                max_gate_exp_bytes,
                max_up_exp_bytes,
                max_down_exp_bytes,
                total_moe_experts,
                opts.elastic,
            )?;
            let nvme = DirectNvmeReader::open(Path::new(path), 0)?;
            (Some(vc), Some(rc), Some(nvme))
        } else {
            (None, None, None)
        };

        let threads = if opts.cpu_threads > 0 { opts.cpu_threads } else { 6 };
        let cpu_pool = CpuPool::new(threads);

        let used_vram = cuda.peak_allocated_bytes();

        eprintln!(
            "[deepseek2] Loaded {} ({}L: {} dense + {} MoE x {}E top-{} | MLA={} | q_lora={} kv_lora={} | YaRN={} kq_scale={:.5} | gating={} bias_norm={} scale={:.3}) in {:.2}s | VRAM {:.0}/{:.0} MiB (VSlots={} RSlots={})",
            path,
            cfg.n_layers,
            cfg.leading_dense,
            cfg.n_layers.saturating_sub(cfg.leading_dense),
            cfg.n_experts,
            cfg.n_experts_used,
            if cfg.is_mla_absorbed { "Absorbed-MQA" } else { "Unabsorbed-MHA" },
            cfg.q_lora_rank,
            cfg.kv_lora_rank,
            cfg.yarn_ext_factor > 0.0,
            cfg.kq_scale,
            if cfg.expert_gating_func == 2 { "sigmoid" } else { "softmax" },
            cfg.expert_weights_norm,
            cfg.expert_weights_scale,
            t0.elapsed().as_secs_f64(),
            used_vram as f64 / 1048576.0,
            total_vram as f64 / 1048576.0,
            vram_cache.as_ref().map_or(0, |v| v.num_slots),
            ram_cache.as_ref().map_or(0, |r| r.capacity_slots()),
        );

        Ok(Self {
            gguf,
            cfg,
            tokenizer,
            cuda,
            kernels,
            cpu_pool,
            tok_emb_info,
            output_norm,
            output_weight,
            layers,
            k_caches,
            v_caches,
            vram_cache,
            ram_cache,
            nvme_reader,
            scratch,
            kv_pos: 0,
            max_seq,
            peak_vram_bytes: used_vram,
            trunk_vram_bytes_per_step,
        })
    }

    pub(crate) fn cache_window(&mut self) -> crate::elastic::Window<'_> {
        crate::elastic::Window {
            device: self.k_caches.iter_mut().chain(self.v_caches.iter_mut().flatten()).collect(),
            host: Vec::new(),
            pool: self.vram_cache.as_mut(),
            capacity: &mut self.max_seq,
            pos: self.kv_pos,
        }
    }

    pub(crate) fn cache_ram(&mut self) -> Option<&mut RamExpertCache> {
        self.ram_cache.as_mut()
    }

    pub fn reset_cache(&mut self) -> Result<(), String> {
        self.kv_pos = 0;
        for kc in &self.k_caches {
            self.cuda.memset_zero(kc.ptr, kc.bytes)?;
        }
        for vc in self.v_caches.iter().flatten() {
            self.cuda.memset_zero(vc.ptr, vc.bytes)?;
        }
        Ok(())
    }

    pub fn forward_tokens(&mut self, tokens: &[u32], stats: &mut RunStats) -> Result<(), String> {
        let batch = tokens.len();
        if batch == 0 || batch > self.scratch.max_batch {
            return Err(format!("deepseek2 invalid batch={batch} (max={})", self.scratch.max_batch));
        }
        if self.kv_pos + batch > self.max_seq {
            return Err(format!("Context limit exceeded: pos={} + batch={} > max_seq={}", self.kv_pos, batch, self.max_seq));
        }

        // Borrow-split all fields cleanly: ZERO raw pointers, ZERO aliasing UB!
        let Self {
            gguf,
            cfg,
            cuda,
            kernels,
            cpu_pool,
            tok_emb_info,
            output_norm,
            output_weight,
            layers,
            k_caches,
            v_caches,
            vram_cache,
            ram_cache,
            nvme_reader,
            scratch,
            kv_pos,
            max_seq,
            peak_vram_bytes,
            trunk_vram_bytes_per_step,
            ..
        } = self;

        if let Some(vc) = vram_cache.as_mut() {
            vc.begin_step(cuda)?;
        }

        stats.vram_bytes_read += *trunk_vram_bytes_per_step;

        let dim = cfg.dim;
        let n_heads = cfg.n_heads;
        let nope = cfg.nope_dim;
        let rope_dim = cfg.rope_dim;
        let kv_lora = cfg.kv_lora_rank;
        let v_dim = cfg.head_dim_v_mla;
        let eps = cfg.rms_eps;
        let start_pos = *kv_pos;
        let max_seq_i32 = *max_seq as i32;
        let b_i32 = batch as i32;
        let stream = cuda.compute_stream;

        // 1. Token embedding lookup from mmap
        let emb_raw = gguf.tensor_bytes(tok_emb_info);
        let emb_row_bytes = tok_emb_info.ggml_type.row_bytes(dim);
        for (bi, &tok) in tokens.iter().enumerate() {
            let tid = (tok as usize).min(cfg.vocab_size - 1);
            let row = &emb_raw[tid * emb_row_bytes..(tid + 1) * emb_row_bytes];
            dequantize_row(
                tok_emb_info.ggml_type,
                row,
                &mut scratch.cpu_x_f32[bi * dim..(bi + 1) * dim],
            );
        }
        let emb_bytes = unsafe {
            std::slice::from_raw_parts(scratch.cpu_x_f32.as_ptr() as *const u8, batch * dim * 4)
        };
        cuda.h2d(scratch.x.ptr, emb_bytes)?;

        // 2. Layer loop
        let n_layers = cfg.n_layers;
        for il in 0..n_layers {
            let l = &layers[il];

            // ---- Attention RMSNorm ----
            kernels.rms_norm_and_q8_1(
                cuda,
                scratch.x.ptr,
                l.attn_norm.ptr,
                scratch.x_norm.ptr,
                scratch.x_q8.ptr,
                dim as i32,
                eps,
                b_i32,
                stream,
            )?;

            // ---- Q Projection (Direct or LoRA) ----
            match &l.q_proj {
                QProj::Direct(wq) => {
                    kernels.gemv(
                        cuda, wq.ty, wq.buf.ptr, scratch.x_norm.ptr, scratch.x_q8.ptr,
                        scratch.q_full.ptr, 0, wq.rows as i32, wq.cols as i32, b_i32, false, stream,
                    )?;
                }
                QProj::LoRA { wq_a, q_a_norm, wq_b } => {
                    let qa = scratch.q_a.as_ref().unwrap().ptr;
                    let qan = scratch.q_a_norm.as_ref().unwrap().ptr;
                    let qaq8 = scratch.q_a_q8.as_ref().unwrap().ptr;
                    kernels.gemv(
                        cuda, wq_a.ty, wq_a.buf.ptr, scratch.x_norm.ptr, scratch.x_q8.ptr,
                        qa, 0, wq_a.rows as i32, wq_a.cols as i32, b_i32, false, stream,
                    )?;
                    kernels.rms_norm_and_q8_1(
                        cuda, qa, q_a_norm.ptr, qan, qaq8, cfg.q_lora_rank as i32, eps, b_i32, stream,
                    )?;
                    kernels.gemv(
                        cuda, wq_b.ty, wq_b.buf.ptr, qan, qaq8,
                        scratch.q_full.ptr, 0, wq_b.rows as i32, wq_b.cols as i32, b_i32, false, stream,
                    )?;
                }
            }

            // ---- KV Latent Projection & Norm ----
            kernels.gemv(
                cuda, l.wkv_a_mqa.ty, l.wkv_a_mqa.buf.ptr, scratch.x_norm.ptr, scratch.x_q8.ptr,
                scratch.kv_cmpr_pe.ptr, 0, l.wkv_a_mqa.rows as i32, l.wkv_a_mqa.cols as i32, b_i32, false, stream,
            )?;
            kernels.mla_extract_kv_cmpr(
                cuda, scratch.kv_cmpr_pe.ptr, scratch.kv_cmpr.ptr,
                kv_lora as i32, (kv_lora + rope_dim) as i32, b_i32, stream,
            )?;
            kernels.rms_norm_and_q8_1(
                cuda, scratch.kv_cmpr.ptr, l.kv_a_norm.ptr,
                scratch.kv_cmpr_norm.ptr, scratch.kv_cmpr_q8.ptr,
                kv_lora as i32, eps, b_i32, stream,
            )?;

            // ---- MLA Attention (Absorbed MQA vs Legacy Unabsorbed MHA) ----
            match &l.kv_expand {
                KvExpand::Absorbed { wk_b, wk_b_ty, wk_b_head_bytes, wv_b, wv_b_ty, wv_b_head_bytes } => {
                    kernels.mla_split_q_and_rope(
                        cuda, scratch.q_full.ptr, scratch.q_nope_hbd.ptr, scratch.q_pe_bhr.ptr,
                        n_heads as i32, nope as i32, rope_dim as i32, start_pos as i32, b_i32,
                        cfg.rope_base, cfg.rope_freq_scale, cfg.yarn_ext_factor, cfg.yarn_attn_factor,
                        cfg.yarn_beta_fast, cfg.yarn_beta_slow, cfg.yarn_orig_ctx as i32, stream,
                    )?;
                    kernels.mla_k_cache_absorbed(
                        cuda, scratch.kv_cmpr_norm.ptr, scratch.kv_cmpr_pe.ptr, k_caches[il].ptr,
                        kv_lora as i32, rope_dim as i32, start_pos as i32, max_seq_i32, b_i32,
                        cfg.rope_base, cfg.rope_freq_scale, cfg.yarn_ext_factor, cfg.yarn_attn_factor,
                        cfg.yarn_beta_fast, cfg.yarn_beta_slow, cfg.yarn_orig_ctx as i32, stream,
                    )?;
                    if wk_b_ty.uses_q8_1_gpu() {
                        kernels.quantize_q8_1(
                            cuda, scratch.q_nope_hbd.ptr, scratch.q_nope_q8.ptr,
                            nope as i32, (n_heads * batch) as i32, stream,
                        )?;
                    }
                    let nope_q8_rb = q8_1_row_bytes(nope);
                    for h in 0..n_heads {
                        let w_ptr = wk_b.ptr + (h * *wk_b_head_bytes) as u64;
                        let x_f = scratch.q_nope_hbd.ptr + (h * batch * nope * 4) as u64;
                        let x_q = scratch.q_nope_q8.ptr + (h * batch * nope_q8_rb) as u64;
                        let y_p = scratch.q_abs_hbd.ptr + (h * batch * kv_lora * 4) as u64;
                        kernels.gemv(
                            cuda, *wk_b_ty, w_ptr, x_f, x_q, y_p, 0,
                            kv_lora as i32, nope as i32, b_i32, false, stream,
                        )?;
                    }
                    kernels.mla_concat_q_absorbed(
                        cuda, scratch.q_abs_hbd.ptr, scratch.q_pe_bhr.ptr, scratch.q_cur.ptr,
                        n_heads as i32, kv_lora as i32, rope_dim as i32, b_i32, stream,
                    )?;
                    let k_stride = (kv_lora + rope_dim) as i32;
                    kernels.mla_attention_f16(
                        cuda, scratch.q_cur.ptr, k_caches[il].ptr, k_caches[il].ptr,
                        scratch.attn_latent_hbd.ptr,
                        n_heads as i32, 1, k_stride, kv_lora as i32, k_stride, k_stride,
                        start_pos as i32, b_i32, cfg.kq_scale, true, stream,
                    )?;
                    if wv_b_ty.uses_q8_1_gpu() {
                        kernels.quantize_q8_1(
                            cuda, scratch.attn_latent_hbd.ptr, scratch.attn_latent_q8.ptr,
                            kv_lora as i32, (n_heads * batch) as i32, stream,
                        )?;
                    }
                    let kv_q8_rb = q8_1_row_bytes(kv_lora);
                    for h in 0..n_heads {
                        let w_ptr = wv_b.ptr + (h * *wv_b_head_bytes) as u64;
                        let x_f = scratch.attn_latent_hbd.ptr + (h * batch * kv_lora * 4) as u64;
                        let x_q = scratch.attn_latent_q8.ptr + (h * batch * kv_q8_rb) as u64;
                        let y_p = scratch.attn_v_hbd.ptr + (h * batch * v_dim * 4) as u64;
                        kernels.gemv(
                            cuda, *wv_b_ty, w_ptr, x_f, x_q, y_p, 0,
                            v_dim as i32, kv_lora as i32, b_i32, false, stream,
                        )?;
                    }
                    kernels.mla_permute_hbd_to_bhd(
                        cuda, scratch.attn_v_hbd.ptr, scratch.attn_out.ptr,
                        n_heads as i32, b_i32, v_dim as i32, stream,
                    )?;
                }
                KvExpand::Unabsorbed { wkv_b } => {
                    kernels.mla_split_q_and_rope(
                        cuda, scratch.q_full.ptr, 0, 0,
                        n_heads as i32, nope as i32, rope_dim as i32, start_pos as i32, b_i32,
                        cfg.rope_base, cfg.rope_freq_scale, cfg.yarn_ext_factor, cfg.yarn_attn_factor,
                        cfg.yarn_beta_fast, cfg.yarn_beta_slow, cfg.yarn_orig_ctx as i32, stream,
                    )?;
                    kernels.gemv(
                        cuda, wkv_b.ty, wkv_b.buf.ptr, scratch.kv_cmpr_norm.ptr, scratch.kv_cmpr_q8.ptr,
                        scratch.kv_expanded.ptr, 0, wkv_b.rows as i32, wkv_b.cols as i32, b_i32, false, stream,
                    )?;
                    let v_cache_ptr = v_caches[il].as_ref().unwrap().ptr;
                    kernels.mla_k_cache_unabsorbed(
                        cuda, scratch.kv_expanded.ptr, scratch.kv_cmpr_pe.ptr,
                        k_caches[il].ptr, v_cache_ptr,
                        n_heads as i32, nope as i32, v_dim as i32, kv_lora as i32, rope_dim as i32,
                        start_pos as i32, max_seq_i32, b_i32,
                        cfg.rope_base, cfg.rope_freq_scale, cfg.yarn_ext_factor, cfg.yarn_attn_factor,
                        cfg.yarn_beta_fast, cfg.yarn_beta_slow, cfg.yarn_orig_ctx as i32, stream,
                    )?;
                    let k_stride = (nope + rope_dim) as i32;
                    kernels.mla_attention_f16(
                        cuda, scratch.q_full.ptr, k_caches[il].ptr, v_cache_ptr,
                        scratch.attn_out.ptr,
                        n_heads as i32, n_heads as i32, k_stride, v_dim as i32, k_stride, v_dim as i32,
                        start_pos as i32, b_i32, cfg.kq_scale, false, stream,
                    )?;
                }
            }

            // Output projection + residual add into x
            if l.wo.ty.uses_q8_1_gpu() {
                kernels.quantize_q8_1(
                    cuda, scratch.attn_out.ptr, scratch.attn_out_q8.ptr,
                    (n_heads * v_dim) as i32, b_i32, stream,
                )?;
            }
            kernels.gemv(
                cuda, l.wo.ty, l.wo.buf.ptr, scratch.attn_out.ptr, scratch.attn_out_q8.ptr,
                scratch.x.ptr, 0, l.wo.rows as i32, l.wo.cols as i32, b_i32, true, stream,
            )?;

            // ---- FFN Norm ----
            kernels.rms_norm_and_q8_1(
                cuda,
                scratch.x.ptr,
                l.ffn_norm.ptr,
                scratch.x_norm.ptr,
                scratch.x_q8.ptr,
                dim as i32,
                eps,
                b_i32,
                stream,
            )?;

            // ---- FFN (Leading Dense OR 3-Tier MoE + Shared Expert) ----
            match &l.ffn {
                DeepSeekFfn::Dense { gate, up, down } => {
                    kernels.gemv(
                        cuda, gate.ty, gate.buf.ptr, scratch.x_norm.ptr, scratch.x_q8.ptr,
                        scratch.ffn_gate.ptr, 0, gate.rows as i32, gate.cols as i32, b_i32, false, stream,
                    )?;
                    kernels.gemv(
                        cuda, up.ty, up.buf.ptr, scratch.x_norm.ptr, scratch.x_q8.ptr,
                        scratch.ffn_up.ptr, 0, up.rows as i32, up.cols as i32, b_i32, false, stream,
                    )?;
                    if down.ty.uses_q8_1_gpu() {
                        kernels.swiglu_and_q8_1(
                            cuda, scratch.ffn_gate.ptr, scratch.ffn_up.ptr,
                            scratch.ffn_mid_q8.ptr, gate.rows as i32, b_i32, stream,
                        )?;
                        kernels.gemv(
                            cuda, down.ty, down.buf.ptr, 0, scratch.ffn_mid_q8.ptr,
                            scratch.x.ptr, 0, down.rows as i32, down.cols as i32, b_i32, true, stream,
                        )?;
                    } else {
                        kernels.swiglu(cuda, scratch.ffn_gate.ptr, scratch.ffn_up.ptr, (batch * gate.rows) as i32, stream)?;
                        kernels.gemv(
                            cuda, down.ty, down.buf.ptr, scratch.ffn_gate.ptr, 0,
                            scratch.x.ptr, 0, down.rows as i32, down.cols as i32, b_i32, true, stream,
                        )?;
                    }
                }
                DeepSeekFfn::Moe {
                    router, exp_probs_b, gate_ty, up_ty, down_ty, expert_locs,
                    shexp_gate, shexp_up, shexp_down,
                } => {
                    // 1. Router logits -> pinned D2H
                    kernels.gemv(
                        cuda, router.ty, router.buf.ptr, scratch.x_norm.ptr, scratch.x_q8.ptr,
                        scratch.router_out.ptr, 0, router.rows as i32, router.cols as i32, b_i32, false, stream,
                    )?;
                    cuda.d2h_async(
                        scratch.h_router.ptr,
                        scratch.router_out.ptr,
                        batch * cfg.n_experts * 4,
                        stream,
                    )?;

                    // 2. Shared Expert (overlaps cleanly on GPU while router D2H finishes!)
                    if let (Some(sg), Some(su), Some(sd)) = (shexp_gate, shexp_up, shexp_down) {
                        kernels.gemv(
                            cuda, sg.ty, sg.buf.ptr, scratch.x_norm.ptr, scratch.x_q8.ptr,
                            scratch.ffn_gate.ptr, 0, sg.rows as i32, sg.cols as i32, b_i32, false, stream,
                        )?;
                        kernels.gemv(
                            cuda, su.ty, su.buf.ptr, scratch.x_norm.ptr, scratch.x_q8.ptr,
                            scratch.ffn_up.ptr, 0, su.rows as i32, su.cols as i32, b_i32, false, stream,
                        )?;
                        if sd.ty.uses_q8_1_gpu() {
                            kernels.swiglu_and_q8_1(
                                cuda, scratch.ffn_gate.ptr, scratch.ffn_up.ptr,
                                scratch.ffn_mid_q8.ptr, sg.rows as i32, b_i32, stream,
                            )?;
                            kernels.gemv(
                                cuda, sd.ty, sd.buf.ptr, 0, scratch.ffn_mid_q8.ptr,
                                scratch.x.ptr, 0, sd.rows as i32, sd.cols as i32, b_i32, true, stream,
                            )?;
                        } else {
                            kernels.swiglu(cuda, scratch.ffn_gate.ptr, scratch.ffn_up.ptr, (batch * sg.rows) as i32, stream)?;
                            kernels.gemv(
                                cuda, sd.ty, sd.buf.ptr, scratch.ffn_gate.ptr, 0,
                                scratch.x.ptr, 0, sd.rows as i32, sd.cols as i32, b_i32, true, stream,
                            )?;
                        }
                    }
                    cuda.sync_stream(stream)?;

                    // 3. Route top-K experts per token in batch
                    let r_logits = scratch.h_router.as_f32_slice();
                    let mut by_exp: BTreeMap<usize, Vec<(usize, f32)>> = BTreeMap::new();
                    for bi in 0..batch {
                        let row = &r_logits[bi * cfg.n_experts..(bi + 1) * cfg.n_experts];
                        let topk = deepseek_route_topk(
                            row,
                            exp_probs_b.as_deref(),
                            cfg.n_experts_used,
                            cfg.expert_gating_func,
                            cfg.expert_weights_norm,
                            cfg.expert_weights_scale,
                            cfg.n_expert_groups,
                            cfg.n_group_used,
                        );
                        for (e, w) in topk {
                            by_exp.entry(e).or_default().push((bi, w));
                        }
                    }

                    // 4. Partition into Tier 0 (VRAM) vs Tier 1 (RAM) vs Tier 2 (NVMe Direct I/O)
                    let vc = vram_cache.as_mut().unwrap();
                    let rc = ram_cache.as_mut().unwrap();
                    let nvme = nvme_reader.as_mut().unwrap();

                    let mut gpu_jobs: Vec<(u64, u64, u64, usize, f32)> = Vec::new();
                    let mut cpu_ram_jobs: Vec<(usize, usize, Vec<(usize, f32)>)> = Vec::new();
                    let mut nvme_misses: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
                    let mut protected_slots: Vec<usize> = Vec::new();

                    for (e, tok_ws) in by_exp {
                        let key = ExpertKey { layer: il as u16, expert: e as u16 };
                        vc.record_hit(key);
                        if let Some(ptrs) = vc.get(key) {
                            stats.tier0_vram_hits += tok_ws.len() as u64;
                            stats.vram_bytes_read += expert_locs[e].total_bytes() as u64;
                            for (bi, w) in tok_ws {
                                gpu_jobs.push((ptrs.gate, ptrs.up, ptrs.down, bi, w));
                            }
                        } else if let Some(slot) = rc.touch(key) {
                            stats.tier1_ram_hits += tok_ws.len() as u64;
                            stats.ram_bytes_read += expert_locs[e].total_bytes() as u64;
                            protected_slots.push(slot);
                            cpu_ram_jobs.push((e, slot, tok_ws));
                        } else {
                            stats.tier2_nvme_misses += tok_ws.len() as u64;
                            nvme_misses.push((e, tok_ws));
                        }
                    }

                    // 5. Execute Tier 0 VRAM experts on GPU (batched up to 16 jobs at a time!)
                    let effn = cfg.expert_ffn_dim as i32;
                    let dim_q8_rb = q8_1_row_bytes(dim);
                    let effn_q8_rb = q8_1_row_bytes(cfg.expert_ffn_dim);
                    let mut j0 = 0usize;
                    while j0 < gpu_jobs.len() {
                        let cnt = (gpu_jobs.len() - j0).min(16);
                        let mut gu = MoeGateUpArgs16 {
                            gate: [0; 16],
                            up: [0; 16],
                            tok_bi: [0; 16],
                            n_jobs: cnt as i32,
                            _pad: 0,
                        };
                        let mut dn = MoeDownArgs16 {
                            down: [0; 16],
                            weight: [0.0; 16],
                            tok_bi: [0; 16],
                            n_jobs: cnt as i32,
                            batch_b: b_i32,
                        };
                        for k in 0..cnt {
                            let (gp, up, dp, bi, w) = gpu_jobs[j0 + k];
                            gu.gate[k] = gp;
                            gu.up[k] = up;
                            gu.tok_bi[k] = bi as i32;
                            dn.down[k] = dp;
                            dn.weight[k] = w;
                            dn.tok_bi[k] = bi as i32;
                        }
                        let gu_ok = (*gate_ty == *up_ty)
                            && kernels.moe_batch_gate_up(
                                cuda, *gate_ty, gu, scratch.x_q8.ptr,
                                scratch.moe_gate.ptr, scratch.moe_up.ptr,
                                effn, dim as i32, stream,
                            )?;
                        if !gu_ok {
                            for k in 0..cnt {
                                let (gp, up, _, bi, _) = gpu_jobs[j0 + k];
                                let xf = scratch.x_norm.ptr + (bi * dim * 4) as u64;
                                let xq = scratch.x_q8.ptr + (bi * dim_q8_rb) as u64;
                                let og = scratch.moe_gate.ptr + (k * cfg.expert_ffn_dim * 4) as u64;
                                let ou = scratch.moe_up.ptr + (k * cfg.expert_ffn_dim * 4) as u64;
                                kernels.gemv(cuda, *gate_ty, gp, xf, xq, og, 0, effn, dim as i32, 1, false, stream)?;
                                kernels.gemv(cuda, *up_ty, up, xf, xq, ou, 0, effn, dim as i32, 1, false, stream)?;
                            }
                        }
                        if down_ty.uses_q8_1_gpu() {
                            kernels.swiglu_and_q8_1(
                                cuda, scratch.moe_gate.ptr, scratch.moe_up.ptr,
                                scratch.moe_mid_q8.ptr, effn, cnt as i32, stream,
                            )?;
                            let dn_ok = kernels.moe_batch_down_add(
                                cuda, *down_ty, dn, scratch.moe_mid_q8.ptr,
                                scratch.x.ptr, dim as i32, effn, stream,
                            )?;
                            if !dn_ok {
                                for k in 0..cnt {
                                    let (_, _, dp, bi, w) = gpu_jobs[j0 + k];
                                    let mq = scratch.moe_mid_q8.ptr + (k * effn_q8_rb) as u64;
                                    let tmp = scratch.moe_tmp.ptr;
                                    kernels.gemv(cuda, *down_ty, dp, 0, mq, tmp, 0, dim as i32, effn, 1, false, stream)?;
                                    let dst_x = scratch.x.ptr + (bi * dim * 4) as u64;
                                    kernels.vec_axpy(cuda, dst_x, tmp, w, dim as i32, stream)?;
                                }
                            }
                        } else {
                            kernels.swiglu(cuda, scratch.moe_gate.ptr, scratch.moe_up.ptr, (cnt * cfg.expert_ffn_dim) as i32, stream)?;
                            for k in 0..cnt {
                                let (_, _, dp, bi, w) = gpu_jobs[j0 + k];
                                let mf = scratch.moe_gate.ptr + (k * cfg.expert_ffn_dim * 4) as u64;
                                let tmp = scratch.moe_tmp.ptr;
                                kernels.gemv(cuda, *down_ty, dp, mf, 0, tmp, 0, dim as i32, effn, 1, false, stream)?;
                                let dst_x = scratch.x.ptr + (bi * dim * 4) as u64;
                                kernels.vec_axpy(cuda, dst_x, tmp, w, dim as i32, stream)?;
                            }
                        }
                        j0 += cnt;
                    }

                    // 6. Execute Tier 1 (RAM) & Tier 2 (NVMe Direct I/O -> RAM) experts on CPU!
                    if !cpu_ram_jobs.is_empty() || !nvme_misses.is_empty() {
                        // Download normalized x_norm for CPU dot products
                        let x_bytes = batch * dim * 4;
                        let x_dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                scratch.cpu_x_f32.as_mut_ptr() as *mut u8,
                                x_bytes,
                            )
                        };
                        cuda.d2h(x_dst, scratch.x_norm.ptr)?;
                        for bi in 0..batch {
                            quantize_f32_to_cpu_q8(
                                &scratch.cpu_x_f32[bi * dim..(bi + 1) * dim],
                                &mut scratch.cpu_q8_rows[bi],
                            );
                        }
                        scratch.cpu_delta[..batch * dim].fill(0.0);

                        let has_vnni = cpu_pool.has_vnni;
                        let effn_u = cfg.expert_ffn_dim;
                        let g_rb = gate_ty.row_bytes(dim);
                        let u_rb = up_ty.row_bytes(dim);
                        let d_rb = down_ty.row_bytes(effn_u);

                        // Helper closure to execute a batch of RAM-resident CPU experts + promote hot ones
                        // (Uses exact `ev_loc` from `layers[ev_key.layer]` on heterogeneous VRAM->RAM demotion!)
                        let run_and_promote = |jobs: &mut Vec<(usize, usize, Vec<(usize, f32)>)>,
                                               scratch: &mut DeepSeekScratch,
                                               vc: &mut VramExpertCache,
                                               rc: &mut RamExpertCache,
                                               stats: &mut RunStats|
                         -> Result<(), String> {
                            jobs.sort_by_key(|x| x.0);
                            let mut promote_list: Vec<(ExpertKey, usize, usize)> = Vec::with_capacity(jobs.len());
                            for (e, slot, tok_ws) in jobs.drain(..) {
                                let loc = expert_locs[e];
                                let (g_raw, u_raw, d_raw) = rc.slot_slices_sized(slot, loc.gate_bytes, loc.up_bytes, loc.down_bytes);
                                let nb = tok_ws.len();
                                let xs_f32: Vec<&[f32]> = tok_ws.iter().map(|&(bi, _)| &scratch.cpu_x_f32[bi * dim..(bi + 1) * dim]).collect();
                                let xs_q8: Vec<&[CpuQ8Block]> = tok_ws.iter().map(|&(bi, _)| scratch.cpu_q8_rows[bi].as_slice()).collect();

                                let gate_ptr = scratch.cpu_exp_gate.as_mut_ptr() as usize;
                                let up_ptr = scratch.cpu_exp_up.as_mut_ptr() as usize;
                                cpu_pool.parallel_for(|tid, nt| {
                                    let chunk = (effn_u + nt - 1) / nt;
                                    let r0 = (tid * chunk).min(effn_u);
                                    let r1 = (r0 + chunk).min(effn_u);
                                    let mut acc_g = vec![0.0f32; nb];
                                    let mut acc_u = vec![0.0f32; nb];
                                    for r in r0..r1 {
                                        vec_dot_quant_multi_dispatched(has_vnni, *gate_ty, &g_raw[r * g_rb..(r + 1) * g_rb], &xs_f32, &xs_q8, &mut acc_g);
                                        vec_dot_quant_multi_dispatched(has_vnni, *up_ty, &u_raw[r * u_rb..(r + 1) * u_rb], &xs_f32, &xs_q8, &mut acc_u);
                                        for k in 0..nb {
                                            unsafe {
                                                *(gate_ptr as *mut f32).add(k * effn_u + r) = acc_g[k];
                                                *(up_ptr as *mut f32).add(k * effn_u + r) = acc_u[k];
                                            }
                                        }
                                    }
                                });

                                let mut mid_q8s: Vec<Vec<CpuQ8Block>> = Vec::with_capacity(nb);
                                for k in 0..nb {
                                    let mut vq = Vec::with_capacity((effn_u + 31) / 32);
                                    for r in 0..effn_u {
                                        let g = scratch.cpu_exp_gate[k * effn_u + r];
                                        let u = scratch.cpu_exp_up[k * effn_u + r];
                                        scratch.cpu_exp_mid[k * effn_u + r] = (g / (1.0 + (-g).exp())) * u;
                                    }
                                    quantize_f32_to_cpu_q8(&scratch.cpu_exp_mid[k * effn_u..(k + 1) * effn_u], &mut vq);
                                    mid_q8s.push(vq);
                                }
                                let ms_f32: Vec<&[f32]> = (0..nb).map(|k| &scratch.cpu_exp_mid[k * effn_u..(k + 1) * effn_u]).collect();
                                let ms_q8: Vec<&[CpuQ8Block]> = mid_q8s.iter().map(|v| v.as_slice()).collect();
                                let delta_ptr = scratch.cpu_delta.as_mut_ptr() as usize;
                                cpu_pool.parallel_for(|tid, nt| {
                                    let chunk = (dim + nt - 1) / nt;
                                    let r0 = (tid * chunk).min(dim);
                                    let r1 = (r0 + chunk).min(dim);
                                    let mut acc = vec![0.0f32; nb];
                                    for r in r0..r1 {
                                        vec_dot_quant_multi_dispatched(has_vnni, *down_ty, &d_raw[r * d_rb..(r + 1) * d_rb], &ms_f32, &ms_q8, &mut acc);
                                        for k in 0..nb {
                                            let (bi, w) = tok_ws[k];
                                            unsafe {
                                                *(delta_ptr as *mut f32).add(bi * dim + r) += acc[k] * w;
                                            }
                                        }
                                    }
                                });

                                promote_list.push((ExpertKey { layer: il as u16, expert: e as u16 }, slot, e));
                            }

                            for (key, slot, e) in promote_list {
                                let loc = expert_locs[e];
                                let (g_raw, u_raw, d_raw) = rc.slot_slices_sized(slot, loc.gate_bytes, loc.up_bytes, loc.down_bytes);
                                let (promoted, evicted) = vc.maybe_promote_or_swap(cuda, key, g_raw, u_raw, d_raw)?;
                                if promoted {
                                    stats.vram_promotions += 1;
                                    if let Some(ev_key) = evicted {
                                        vc.sync_copy_stream(cuda)?;
                                        // CRITICAL FIX: use the EVICTED expert's layer byte sizes (NOT the promoted layer's `loc`!)
                                        // so heterogeneous-quant MoE GGUFs never truncate or corrupt demoted weights!
                                        let ev_loc = match &layers[ev_key.layer as usize].ffn {
                                            DeepSeekFfn::Moe { expert_locs: ev_locs, .. } => ev_locs[ev_key.expert as usize],
                                            DeepSeekFfn::Dense { .. } => unreachable!(),
                                        };
                                        let (eg, eu, ed) = vc.demote_slices(ev_loc.gate_bytes, ev_loc.up_bytes, ev_loc.down_bytes);
                                        rc.replace_slot_with_demoted(slot, key, ev_key, eg, eu, ed);
                                    } else {
                                        rc.remove(key);
                                    }
                                }
                            }
                            Ok(())
                        };

                        let ram_cap = rc.capacity_slots();
                        if ram_cap == 0 && !nvme_misses.is_empty() {
                            return Err("DeepSeek RAM expert cache has 0 slots; increase --ram-mb".into());
                        }

                        // If all active experts fit in RAM simultaneously (normal case), load all misses first
                        // so every CPU expert runs in one strictly expert-ID-sorted pass (cache-order-independent!).
                        // If a tiny --ram-mb + huge batch would exceed `ram_cap`, flush active RAM jobs between waves
                        // so we NEVER overwrite a protected RAM slot!
                        let fits_all = protected_slots.len() + nvme_misses.len() <= ram_cap;
                        if !fits_all && !cpu_ram_jobs.is_empty() {
                            run_and_promote(&mut cpu_ram_jobs, scratch, vc, rc, stats)?;
                            protected_slots.clear();
                        }

                        let mut miss_idx = 0usize;
                        while miss_idx < nvme_misses.len() {
                            let avail_slots = ram_cap.saturating_sub(protected_slots.len());
                            if avail_slots == 0 {
                                run_and_promote(&mut cpu_ram_jobs, scratch, vc, rc, stats)?;
                                protected_slots.clear();
                                continue;
                            }
                            let wave_exps = (nvme_misses.len() - miss_idx).min(10).min(avail_slots);
                            let mut raw_reqs: Vec<DirectReadRaw> = Vec::with_capacity(wave_exps * 3);
                            let mut allocd: Vec<(usize, usize)> = Vec::with_capacity(wave_exps);
                            for k in 0..wave_exps {
                                let (e, _) = &nvme_misses[miss_idx + k];
                                let key = ExpertKey { layer: il as u16, expert: *e as u16 };
                                let slot = rc
                                    .try_alloc_slot_lfu(key, &protected_slots, &vc.hit_counts, cfg.n_experts)
                                    .ok_or_else(|| "DeepSeek RAM expert cache exhausted during NVMe wave".to_string())?;
                                protected_slots.push(slot);
                                let loc = expert_locs[*e];
                                let (gp, gc, up, uc, dp, dc) = rc.slot_direct_raw_ptrs(slot);
                                raw_reqs.push(DirectReadRaw { file_offset: loc.gate_off, raw_dst: gp, raw_cap: gc, exact_len: loc.gate_bytes });
                                raw_reqs.push(DirectReadRaw { file_offset: loc.up_off, raw_dst: up, raw_cap: uc, exact_len: loc.up_bytes });
                                raw_reqs.push(DirectReadRaw { file_offset: loc.down_off, raw_dst: dp, raw_cap: dc, exact_len: loc.down_bytes });
                                allocd.push((*e, slot));
                            }
                            let (_sub, skips) = nvme.submit_direct_wave(&raw_reqs)?;
                            let nvme_bytes = nvme.finish_direct_wave()?;
                            stats.nvme_bytes_read += nvme_bytes as u64;
                            for (k, (e, slot)) in allocd.into_iter().enumerate() {
                                rc.set_head_skips(slot, [skips[k * 3], skips[k * 3 + 1], skips[k * 3 + 2]]);
                                let tok_ws = std::mem::take(&mut nvme_misses[miss_idx + k].1);
                                cpu_ram_jobs.push((e, slot, tok_ws));
                            }
                            miss_idx += wave_exps;
                            if !fits_all {
                                run_and_promote(&mut cpu_ram_jobs, scratch, vc, rc, stats)?;
                                protected_slots.clear();
                            }
                        }

                        if !cpu_ram_jobs.is_empty() {
                            run_and_promote(&mut cpu_ram_jobs, scratch, vc, rc, stats)?;
                        }

                        // Add accumulated CPU expert deltas into GPU residual x!
                        let delta_bytes = unsafe {
                            std::slice::from_raw_parts(
                                scratch.cpu_delta.as_ptr() as *const u8,
                                batch * dim * 4,
                            )
                        };
                        cuda.h2d(scratch.moe_tmp.ptr, delta_bytes)?;
                        kernels.vec_add(cuda, scratch.x.ptr, scratch.moe_tmp.ptr, (batch * dim) as i32, stream)?;
                    }
                }
            }
        }

        // 3. Final RMSNorm + LM Head for LAST token in batch
        let last_x_ptr = scratch.x.ptr + ((batch - 1) * dim * 4) as u64;
        kernels.rms_norm_and_q8_1(
            cuda, last_x_ptr, output_norm.ptr,
            scratch.x_norm.ptr, scratch.x_q8.ptr, dim as i32, eps, 1, stream,
        )?;
        kernels.gemv(
            cuda, output_weight.ty, output_weight.buf.ptr,
            scratch.x_norm.ptr, scratch.x_q8.ptr, scratch.logits.ptr, 0,
            output_weight.rows as i32, output_weight.cols as i32, 1, false, stream,
        )?;
        cuda.d2h_async(
            scratch.h_logits.ptr,
            scratch.logits.ptr,
            cfg.vocab_size * 4,
            stream,
        )?;
        cuda.sync_stream(stream)?;

        *kv_pos += batch;
        *peak_vram_bytes = (*peak_vram_bytes).max(cuda.peak_allocated_bytes());
        stats.peak_vram_bytes = stats.peak_vram_bytes.max(*peak_vram_bytes);
        let (_ws, peak_ram) = get_process_ram_bytes();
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
                eprintln!("[context] Reply reached the configured context limit.");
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

impl Drop for DeepSeekModel {
    fn drop(&mut self) {
        let _ = self.cuda.sync_stream(self.cuda.compute_stream);
        let _ = self.cuda.sync_stream(self.cuda.copy_stream);
        if let Some(ref mut vc) = self.vram_cache {
            vc.free_with(&self.cuda);
        }
        self.output_norm.free_with(&self.cuda);
        self.output_weight.buf.free_with(&self.cuda);
        for l in &mut self.layers {
            l.attn_norm.free_with(&self.cuda);
            match &mut l.q_proj {
                QProj::Direct(w) => w.buf.free_with(&self.cuda),
                QProj::LoRA { wq_a, q_a_norm, wq_b } => {
                    wq_a.buf.free_with(&self.cuda);
                    q_a_norm.free_with(&self.cuda);
                    wq_b.buf.free_with(&self.cuda);
                }
            }
            l.wkv_a_mqa.buf.free_with(&self.cuda);
            l.kv_a_norm.free_with(&self.cuda);
            match &mut l.kv_expand {
                KvExpand::Absorbed { wk_b, wv_b, .. } => {
                    wk_b.free_with(&self.cuda);
                    wv_b.free_with(&self.cuda);
                }
                KvExpand::Unabsorbed { wkv_b } => wkv_b.buf.free_with(&self.cuda),
            }
            l.wo.buf.free_with(&self.cuda);
            l.ffn_norm.free_with(&self.cuda);
            match &mut l.ffn {
                DeepSeekFfn::Dense { gate, up, down } => {
                    gate.buf.free_with(&self.cuda);
                    up.buf.free_with(&self.cuda);
                    down.buf.free_with(&self.cuda);
                }
                DeepSeekFfn::Moe { router, shexp_gate, shexp_up, shexp_down, .. } => {
                    router.buf.free_with(&self.cuda);
                    if let Some(w) = shexp_gate { w.buf.free_with(&self.cuda); }
                    if let Some(w) = shexp_up { w.buf.free_with(&self.cuda); }
                    if let Some(w) = shexp_down { w.buf.free_with(&self.cuda); }
                }
            }
        }
        for kc in &mut self.k_caches { kc.free_with(&self.cuda); }
        for vc in self.v_caches.iter_mut().flatten() { vc.free_with(&self.cuda); }
        self.scratch.x.free_with(&self.cuda);
        self.scratch.x_norm.free_with(&self.cuda);
        self.scratch.x_q8.free_with(&self.cuda);
        if let Some(ref mut b) = self.scratch.q_a { b.free_with(&self.cuda); }
        if let Some(ref mut b) = self.scratch.q_a_norm { b.free_with(&self.cuda); }
        if let Some(ref mut b) = self.scratch.q_a_q8 { b.free_with(&self.cuda); }
        self.scratch.q_full.free_with(&self.cuda);
        self.scratch.q_nope_hbd.free_with(&self.cuda);
        self.scratch.q_nope_q8.free_with(&self.cuda);
        self.scratch.q_abs_hbd.free_with(&self.cuda);
        self.scratch.q_pe_bhr.free_with(&self.cuda);
        self.scratch.q_cur.free_with(&self.cuda);
        self.scratch.kv_cmpr_pe.free_with(&self.cuda);
        self.scratch.kv_cmpr.free_with(&self.cuda);
        self.scratch.kv_cmpr_norm.free_with(&self.cuda);
        self.scratch.kv_cmpr_q8.free_with(&self.cuda);
        self.scratch.kv_expanded.free_with(&self.cuda);
        self.scratch.attn_latent_hbd.free_with(&self.cuda);
        self.scratch.attn_latent_q8.free_with(&self.cuda);
        self.scratch.attn_v_hbd.free_with(&self.cuda);
        self.scratch.attn_out.free_with(&self.cuda);
        self.scratch.attn_out_q8.free_with(&self.cuda);
        self.scratch.ffn_gate.free_with(&self.cuda);
        self.scratch.ffn_up.free_with(&self.cuda);
        self.scratch.ffn_mid_q8.free_with(&self.cuda);
        self.scratch.router_out.free_with(&self.cuda);
        self.scratch.h_router.free_with(&self.cuda);
        self.scratch.moe_gate.free_with(&self.cuda);
        self.scratch.moe_up.free_with(&self.cuda);
        self.scratch.moe_mid_q8.free_with(&self.cuda);
        self.scratch.moe_tmp.free_with(&self.cuda);
        self.scratch.logits.free_with(&self.cuda);
        self.scratch.h_logits.free_with(&self.cuda);
    }
}
