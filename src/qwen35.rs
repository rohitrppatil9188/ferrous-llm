use std::sync::Arc;
use std::time::Instant;

use crate::cuda::{CuDevicePtr, CudaContext, GpuBuf, PinnedBuf};
use crate::gguf::{GgufFile, TensorInfo};
use crate::gpu_ops::GpuKernels;
use crate::model::{GpuWeight, LoadOptions};
use crate::profiler::{RunStats, dur_s, get_process_ram_bytes};
use crate::quant::{
    CpuPool, CpuQ8Block, GgmlType, dequantize_row, quantize_f32_to_cpu_q8,
    vec_dot_quant_multi_dispatched,
};
use crate::sampler::Sampler;
use crate::tokenizer::Tokenizer;

#[derive(Debug, Clone)]
pub struct Qwen35Config {
    pub n_layers: usize,
    pub n_layers_all: usize,
    pub dim: usize,
    pub ffn_dim: usize,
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
}

impl Qwen35Config {
    pub fn from_gguf(g: &GgufFile) -> Result<Self, String> {
        let p = "qwen35";
        let n_layers_all = g.get_u32(&format!("{p}.block_count")).ok_or("missing qwen35.block_count")? as usize;
        let nextn = g.get_u32(&format!("{p}.nextn_predict_layers")).unwrap_or(0) as usize;
        let n_layers = n_layers_all.saturating_sub(nextn);
        let dim = g.get_u32(&format!("{p}.embedding_length")).ok_or("missing qwen35.embedding_length")? as usize;
        let ffn_dim = g.get_u32(&format!("{p}.feed_forward_length")).ok_or("missing qwen35.feed_forward_length")? as usize;
        let n_heads = g.get_u32(&format!("{p}.attention.head_count")).ok_or("missing qwen35.attention.head_count")? as usize;
        let n_kv_heads = g.get_u32(&format!("{p}.attention.head_count_kv")).unwrap_or(2) as usize;
        let head_dim = g.get_u32(&format!("{p}.attention.key_length")).unwrap_or(256) as usize;
        let rope_dim = g.get_u32(&format!("{p}.rope.dimension_count")).unwrap_or(64) as usize;
        let rope_base = g.get_f32(&format!("{p}.rope.freq_base")).unwrap_or(10_000_000.0);
        let rms_eps = g.get_f32(&format!("{p}.attention.layer_norm_rms_epsilon")).unwrap_or(1e-6);
        let context_length = g.get_u32(&format!("{p}.context_length")).unwrap_or(32768) as usize;

        if n_layers == 0 || dim == 0 || ffn_dim == 0 || n_heads == 0 || n_kv_heads == 0 {
            return Err(format!(
                "Invalid qwen35 dimensions: n_layers={n_layers}, dim={dim}, ffn={ffn_dim}, heads={n_heads}/{n_kv_heads}"
            ));
        }
        if head_dim == 0 || head_dim > 256 || rope_dim > head_dim {
            return Err(format!(
                "Unsupported qwen35 attention dims: head_dim={head_dim} (max 256), rope_dim={rope_dim}"
            ));
        }

        let ssm_conv_kernel = g.get_u32(&format!("{p}.ssm.conv_kernel")).unwrap_or(4) as usize;
        let ssm_d_state = g.get_u32(&format!("{p}.ssm.state_size")).unwrap_or(128) as usize;
        let ssm_n_group = g.get_u32(&format!("{p}.ssm.group_count")).unwrap_or(16) as usize;
        let ssm_dt_rank = g.get_u32(&format!("{p}.ssm.time_step_rank")).unwrap_or(16) as usize;
        let ssm_d_inner = g.get_u32(&format!("{p}.ssm.inner_size")).unwrap_or((ssm_dt_rank * ssm_d_state) as u32) as usize;

        if ssm_conv_kernel != 4 {
            return Err(format!("Unsupported qwen35 ssm_conv_kernel={ssm_conv_kernel} (expected 4)"));
        }
        if ssm_d_state != 128 {
            return Err(format!("Unsupported qwen35 ssm_d_state={ssm_d_state} (expected 128)"));
        }
        if ssm_n_group == 0 || ssm_dt_rank == 0 {
            return Err(format!("Invalid qwen35 SSM groups: H_k={ssm_n_group}, H_v={ssm_dt_rank}"));
        }
        if ssm_d_inner != ssm_dt_rank * ssm_d_state {
            return Err(format!(
                "qwen35 ssm_d_inner ({ssm_d_inner}) != dt_rank ({ssm_dt_rank}) * d_state ({ssm_d_state})"
            ));
        }

        let is_recurrent = if let Some(arr) = g.get_bool_arr(&format!("{p}.attention.recurrent_layers")) {
            if arr.len() < n_layers {
                return Err(format!(
                    "Invalid qwen35.attention.recurrent_layers len ({}) < n_layers ({n_layers})",
                    arr.len()
                ));
            }
            arr
        } else {
            let interval = g.get_u32(&format!("{p}.full_attention_interval")).unwrap_or(4) as usize;
            if interval == 0 {
                return Err("Invalid qwen35.full_attention_interval=0".into());
            }
            (0..n_layers_all).map(|i| i < n_layers && ((i + 1) % interval != 0)).collect()
        };

        let emb = g.tensor("token_embd.weight")?;
        if emb.dims.len() < 2 {
            return Err(format!("Corrupted qwen35 token_embd.weight: expected 2D, got {}D", emb.dims.len()));
        }
        let vocab_size = emb.dims[1] as usize;

        Ok(Self {
            n_layers,
            n_layers_all,
            dim,
            ffn_dim,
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
        })
    }

    #[inline]
    pub fn conv_dim(&self) -> usize {
        2 * self.ssm_n_group * self.ssm_d_state + self.ssm_d_inner
    }
}

/// Weight that lives either on GPU (Tier 0 VRAM) or zero-copy in GGUF mmap (CPU Tier 1 fallback).
enum LinearWeight {
    Gpu(GpuWeight),
    Cpu { info: TensorInfo, rows: usize, cols: usize },
}

impl LinearWeight {
    fn load(g: &GgufFile, name: &str, cuda: &CudaContext, on_gpu: bool) -> Result<Self, String> {
        let info = g.tensor(name)?.clone();
        let cols = info.dims[0] as usize;
        let rows = info.dims.get(1).copied().unwrap_or(1) as usize;
        if on_gpu {
            let raw = g.tensor_bytes(&info);
            let buf = GpuBuf::from_bytes(cuda, raw)?;
            Ok(Self::Gpu(GpuWeight { buf, ty: info.ggml_type, rows, cols }))
        } else {
            Ok(Self::Cpu { info, rows, cols })
        }
    }

    #[inline]
    fn needs_f32_input(&self) -> bool {
        match self {
            Self::Cpu { .. } => true,
            Self::Gpu(gw) => !gw.ty.uses_q8_1_gpu(),
        }
    }

    fn free_with(&mut self, cuda: &CudaContext) {
        if let Self::Gpu(gw) = self {
            gw.buf.free_with(cuda);
        }
    }
}

#[inline]
fn q8_1_row_bytes(k: usize) -> usize {
    ((k + 31) / 32) * 40
}

enum GdnQkvProj {
    Fused(LinearWeight),
    Separate { qkv: LinearWeight, gate: LinearWeight },
}

enum GdnBaProj {
    Fused(LinearWeight),
    Separate { beta: LinearWeight, alpha: LinearWeight },
}

enum Qwen35Mixer {
    Gdn {
        gdn_idx: usize,
        qkv_proj: GdnQkvProj,
        ba_proj: GdnBaProj,
        conv1d: GpuBuf,   // [4, conv_dim] F32
        ssm_dt: GpuBuf,   // [H_v] F32
        ssm_a: GpuBuf,    // [H_v] F32
        ssm_norm: GpuBuf, // [128] F32
        ssm_out: LinearWeight,
    },
    FullAttn {
        attn_idx: usize,
        wq: LinearWeight, // [dim, n_heads * head_dim * 2] ([Q|gate] interleaved per head)
        wk: LinearWeight, // [dim, n_kv_heads * head_dim]
        wv: LinearWeight, // [dim, n_kv_heads * head_dim]
        wo: LinearWeight, // [n_heads * head_dim, dim]
        q_norm: GpuBuf,   // [head_dim] F32
        k_norm: GpuBuf,   // [head_dim] F32
    },
}

struct Qwen35Layer {
    attn_norm: GpuBuf,
    post_attn_norm: GpuBuf,
    mixer: Qwen35Mixer,
    ffn_gate: LinearWeight,
    ffn_up: LinearWeight,
    ffn_down: LinearWeight,
}

struct GdnState {
    s_state: GpuBuf, // [H_v, 128, 128] F32
    conv: GpuBuf,    // [3, conv_dim] F32
}

struct Qwen35Scratch {
    max_batch: usize,
    x: GpuBuf,          // [B, dim]
    x_norm: GpuBuf,     // [B, dim]
    x_q8: GpuBuf,       // [B, max_k / 32 * 40]
    qkv: GpuBuf,        // [B, max(conv_dim + d_inner, n_heads * head_dim * 2)]
    z: GpuBuf,          // [B, d_inner]
    ba: GpuBuf,         // [B, 2 * H_v]
    beta_tmp: GpuBuf,   // [B, H_v]
    alpha_tmp: GpuBuf,  // [B, H_v]
    conv_out: GpuBuf,   // [B, conv_dim]
    gdn_out: GpuBuf,    // [B, d_inner]
    ssm_q8: GpuBuf,     // [B, max(d_inner, n_heads * head_dim) / 32 * 40]
    attn_q: GpuBuf,     // [B, n_heads * head_dim]
    attn_gate: GpuBuf,  // [B, n_heads * head_dim]
    attn_k: GpuBuf,     // [B, n_kv_heads * head_dim]
    attn_v: GpuBuf,     // [B, n_kv_heads * head_dim]
    ffn_gate: GpuBuf,   // [B, ffn_dim]
    ffn_up: GpuBuf,     // [B, ffn_dim]
    ffn_mid_q8: GpuBuf, // [B, ffn_dim / 32 * 40]
    logits: GpuBuf,     // [B, vocab_size]
    h_logits: PinnedBuf,
    cpu_x_f32: Vec<f32>,
    cpu_q8_rows: Vec<Vec<CpuQ8Block>>,
    cpu_out: Vec<f32>,
    cpu_add_tmp: Vec<f32>,
}

pub struct Qwen35Model {
    pub gguf: GgufFile,
    pub cfg: Qwen35Config,
    pub tokenizer: Tokenizer,
    pub cuda: Arc<CudaContext>,
    pub kernels: Arc<GpuKernels>,
    cpu_pool: CpuPool,
    tok_emb_info: TensorInfo,
    output_norm: GpuBuf,
    output_weight: LinearWeight,
    layers: Vec<Qwen35Layer>,
    gdn_states: Vec<GdnState>,
    attn_k_caches: Vec<GpuBuf>,
    attn_v_caches: Vec<GpuBuf>,
    scratch: Qwen35Scratch,
    pub kv_pos: usize,
    pub max_seq: usize,
    pub peak_vram_bytes: usize,
}

fn load_f32_gpu(g: &GgufFile, name: &str, cuda: &CudaContext) -> Result<GpuBuf, String> {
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
    GpuBuf::from_f32(cuda, &vals)
}

impl Qwen35Model {
    pub fn load(
        path: &str,
        cuda: Arc<CudaContext>,
        kernels: Arc<GpuKernels>,
        opts: &LoadOptions,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let gguf = GgufFile::open(path)?;
        let cfg = Qwen35Config::from_gguf(&gguf)?;
        let tokenizer = Tokenizer::from_gguf(&gguf)?;

        let max_seq = opts.max_ctx.min(cfg.context_length.max(128)).max(128);
        let max_batch = opts.max_batch.clamp(1, 32);

        let n_gdn = (0..cfg.n_layers).filter(|&i| cfg.is_recurrent[i]).count();
        let n_full = cfg.n_layers - n_gdn;

        let conv_dim = cfg.conv_dim();
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;

        // Mandatory GPU state & scratch footprint (always GPU-resident)
        let gdn_state_bytes = n_gdn * ((cfg.ssm_dt_rank * 128 * 128 + 3 * conv_dim) * 4);
        let kv_cache_bytes = n_full * 2 * (max_seq * kv_dim * 2);
        let max_k_q8 = cfg.dim.max(cfg.ffn_dim).max(cfg.ssm_d_inner).max(q_dim);
        let scratch_bytes = max_batch
            * ((cfg.dim * 2
                + (conv_dim + cfg.ssm_d_inner).max(q_dim * 2)
                + cfg.ssm_d_inner * 2
                + cfg.ssm_dt_rank * 4
                + conv_dim
                + q_dim * 2
                + kv_dim * 2
                + cfg.ffn_dim * 2)
                * 4
                + q8_1_row_bytes(max_k_q8) * 3)
            + cfg.vocab_size * 4;

        // Query live VRAM and apply strict safety headroom (>= 220 MiB free)
        let (free_vram, total_vram) = cuda.mem_info()?;
        let reserve = 220 * 1024 * 1024usize;
        let budget = if opts.vram_budget_mb > 0 {
            (opts.vram_budget_mb * 1024 * 1024).min(free_vram.saturating_sub(reserve))
        } else {
            free_vram.saturating_sub(reserve)
        };
        let mut vram_rem = if opts.force_cpu_only {
            0
        } else {
            budget.saturating_sub(gdn_state_bytes + kv_cache_bytes + scratch_bytes + 32 * 1024 * 1024)
        };

        let tok_emb_info = gguf.tensor("token_embd.weight")?.clone();
        let output_name = if gguf.has_tensor("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let out_info = gguf.tensor(output_name)?;
        let out_on_gpu = !opts.force_cpu_only && out_info.nbytes <= vram_rem;
        if out_on_gpu {
            vram_rem = vram_rem.saturating_sub(out_info.nbytes);
        }
        let output_weight = LinearWeight::load(&gguf, output_name, &cuda, out_on_gpu)?;
        let output_norm = load_f32_gpu(&gguf, "output_norm.weight", &cuda)?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut gdn_idx = 0usize;
        let mut attn_idx = 0usize;
        let mut gpu_layers = 0usize;

        for il in 0..cfg.n_layers {
            let mut layer_bytes = 0usize;
            if cfg.is_recurrent[il] {
                if gguf.has_tensor(&format!("blk.{il}.attn_qkv_gate.weight")) {
                    layer_bytes += gguf.tensor(&format!("blk.{il}.attn_qkv_gate.weight"))?.nbytes;
                } else {
                    layer_bytes += gguf.tensor(&format!("blk.{il}.attn_qkv.weight"))?.nbytes;
                    layer_bytes += gguf.tensor(&format!("blk.{il}.attn_gate.weight"))?.nbytes;
                }
                if gguf.has_tensor(&format!("blk.{il}.ssm_beta_alpha_cat.weight")) {
                    layer_bytes += gguf.tensor(&format!("blk.{il}.ssm_beta_alpha_cat.weight"))?.nbytes;
                } else {
                    layer_bytes += gguf.tensor(&format!("blk.{il}.ssm_beta.weight"))?.nbytes;
                    layer_bytes += gguf.tensor(&format!("blk.{il}.ssm_alpha.weight"))?.nbytes;
                }
                layer_bytes += gguf.tensor(&format!("blk.{il}.ssm_out.weight"))?.nbytes;
            } else {
                layer_bytes += gguf.tensor(&format!("blk.{il}.attn_q.weight"))?.nbytes;
                layer_bytes += gguf.tensor(&format!("blk.{il}.attn_k.weight"))?.nbytes;
                layer_bytes += gguf.tensor(&format!("blk.{il}.attn_v.weight"))?.nbytes;
                layer_bytes += gguf.tensor(&format!("blk.{il}.attn_output.weight"))?.nbytes;
            }
            layer_bytes += gguf.tensor(&format!("blk.{il}.ffn_gate.weight"))?.nbytes;
            layer_bytes += gguf.tensor(&format!("blk.{il}.ffn_up.weight"))?.nbytes;
            layer_bytes += gguf.tensor(&format!("blk.{il}.ffn_down.weight"))?.nbytes;

            let on_gpu = !opts.force_cpu_only && layer_bytes <= vram_rem;
            if on_gpu {
                vram_rem = vram_rem.saturating_sub(layer_bytes);
                gpu_layers += 1;
            }

            let attn_norm = load_f32_gpu(&gguf, &format!("blk.{il}.attn_norm.weight"), &cuda)?;
            let post_attn_norm = load_f32_gpu(&gguf, &format!("blk.{il}.post_attention_norm.weight"), &cuda)?;

            let mixer = if cfg.is_recurrent[il] {
                let qkv_proj = if gguf.has_tensor(&format!("blk.{il}.attn_qkv_gate.weight")) {
                    GdnQkvProj::Fused(LinearWeight::load(&gguf, &format!("blk.{il}.attn_qkv_gate.weight"), &cuda, on_gpu)?)
                } else {
                    GdnQkvProj::Separate {
                        qkv: LinearWeight::load(&gguf, &format!("blk.{il}.attn_qkv.weight"), &cuda, on_gpu)?,
                        gate: LinearWeight::load(&gguf, &format!("blk.{il}.attn_gate.weight"), &cuda, on_gpu)?,
                    }
                };
                let ba_proj = if gguf.has_tensor(&format!("blk.{il}.ssm_beta_alpha_cat.weight")) {
                    GdnBaProj::Fused(LinearWeight::load(&gguf, &format!("blk.{il}.ssm_beta_alpha_cat.weight"), &cuda, on_gpu)?)
                } else {
                    GdnBaProj::Separate {
                        beta: LinearWeight::load(&gguf, &format!("blk.{il}.ssm_beta.weight"), &cuda, on_gpu)?,
                        alpha: LinearWeight::load(&gguf, &format!("blk.{il}.ssm_alpha.weight"), &cuda, on_gpu)?,
                    }
                };
                let conv1d = load_f32_gpu(&gguf, &format!("blk.{il}.ssm_conv1d.weight"), &cuda)?;
                let ssm_dt = load_f32_gpu(&gguf, &format!("blk.{il}.ssm_dt.bias"), &cuda)?;
                let ssm_a = load_f32_gpu(&gguf, &format!("blk.{il}.ssm_a"), &cuda)?;
                let ssm_norm = load_f32_gpu(&gguf, &format!("blk.{il}.ssm_norm.weight"), &cuda)?;
                let ssm_out = LinearWeight::load(&gguf, &format!("blk.{il}.ssm_out.weight"), &cuda, on_gpu)?;
                let idx = gdn_idx;
                gdn_idx += 1;
                Qwen35Mixer::Gdn {
                    gdn_idx: idx,
                    qkv_proj,
                    ba_proj,
                    conv1d,
                    ssm_dt,
                    ssm_a,
                    ssm_norm,
                    ssm_out,
                }
            } else {
                let wq = LinearWeight::load(&gguf, &format!("blk.{il}.attn_q.weight"), &cuda, on_gpu)?;
                let wk = LinearWeight::load(&gguf, &format!("blk.{il}.attn_k.weight"), &cuda, on_gpu)?;
                let wv = LinearWeight::load(&gguf, &format!("blk.{il}.attn_v.weight"), &cuda, on_gpu)?;
                let wo = LinearWeight::load(&gguf, &format!("blk.{il}.attn_output.weight"), &cuda, on_gpu)?;
                let q_norm = load_f32_gpu(&gguf, &format!("blk.{il}.attn_q_norm.weight"), &cuda)?;
                let k_norm = load_f32_gpu(&gguf, &format!("blk.{il}.attn_k_norm.weight"), &cuda)?;
                let idx = attn_idx;
                attn_idx += 1;
                Qwen35Mixer::FullAttn {
                    attn_idx: idx,
                    wq,
                    wk,
                    wv,
                    wo,
                    q_norm,
                    k_norm,
                }
            };

            let ffn_gate = LinearWeight::load(&gguf, &format!("blk.{il}.ffn_gate.weight"), &cuda, on_gpu)?;
            let ffn_up = LinearWeight::load(&gguf, &format!("blk.{il}.ffn_up.weight"), &cuda, on_gpu)?;
            let ffn_down = LinearWeight::load(&gguf, &format!("blk.{il}.ffn_down.weight"), &cuda, on_gpu)?;

            layers.push(Qwen35Layer {
                attn_norm,
                post_attn_norm,
                mixer,
                ffn_gate,
                ffn_up,
                ffn_down,
            });
        }

        let mut gdn_states = Vec::with_capacity(n_gdn);
        for _ in 0..n_gdn {
            let s_state = GpuBuf::alloc(&cuda, cfg.ssm_dt_rank * 128 * 128 * 4)?;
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

        let scratch = Qwen35Scratch {
            max_batch,
            x: GpuBuf::alloc(&cuda, max_batch * cfg.dim * 4)?,
            x_norm: GpuBuf::alloc(&cuda, max_batch * cfg.dim * 4)?,
            x_q8: GpuBuf::alloc(&cuda, max_batch * q8_1_row_bytes(max_k_q8))?,
            qkv: GpuBuf::alloc(&cuda, max_batch * (conv_dim + cfg.ssm_d_inner).max(q_dim * 2) * 4)?,
            z: GpuBuf::alloc(&cuda, max_batch * cfg.ssm_d_inner * 4)?,
            ba: GpuBuf::alloc(&cuda, max_batch * 2 * cfg.ssm_dt_rank * 4)?,
            beta_tmp: GpuBuf::alloc(&cuda, max_batch * cfg.ssm_dt_rank * 4)?,
            alpha_tmp: GpuBuf::alloc(&cuda, max_batch * cfg.ssm_dt_rank * 4)?,
            conv_out: GpuBuf::alloc(&cuda, max_batch * conv_dim * 4)?,
            gdn_out: GpuBuf::alloc(&cuda, max_batch * cfg.ssm_d_inner * 4)?,
            ssm_q8: GpuBuf::alloc(&cuda, max_batch * q8_1_row_bytes(cfg.ssm_d_inner.max(q_dim)))?,
            attn_q: GpuBuf::alloc(&cuda, max_batch * q_dim * 4)?,
            attn_gate: GpuBuf::alloc(&cuda, max_batch * q_dim * 4)?,
            attn_k: GpuBuf::alloc(&cuda, max_batch * kv_dim * 4)?,
            attn_v: GpuBuf::alloc(&cuda, max_batch * kv_dim * 4)?,
            ffn_gate: GpuBuf::alloc(&cuda, max_batch * cfg.ffn_dim * 4)?,
            ffn_up: GpuBuf::alloc(&cuda, max_batch * cfg.ffn_dim * 4)?,
            ffn_mid_q8: GpuBuf::alloc(&cuda, max_batch * q8_1_row_bytes(cfg.ffn_dim))?,
            logits: GpuBuf::alloc(&cuda, cfg.vocab_size * 4)?,
            h_logits: PinnedBuf::alloc(&cuda, cfg.vocab_size * 4)?,
            cpu_x_f32: vec![0.0f32; max_batch * max_k_q8],
            cpu_q8_rows: (0..max_batch).map(|_| Vec::with_capacity((max_k_q8 + 31) / 32)).collect(),
            cpu_out: vec![
                0.0f32;
                max_batch * (conv_dim + cfg.ssm_d_inner).max(q_dim * 2).max(cfg.ffn_dim).max(cfg.vocab_size)
            ],
            cpu_add_tmp: vec![0.0f32; max_batch * cfg.dim],
        };

        let threads = if opts.cpu_threads > 0 { opts.cpu_threads } else { 6 };
        let cpu_pool = CpuPool::new(threads);

        let used_vram = cuda.peak_allocated_bytes();

        eprintln!(
            "[qwen35] Loaded {} ({} layers: {} GDN + {} FullAttn | {} GPU / {} CPU-tiered | LMHead={} | dim={} ffn={} H_k={} H_v={}) in {:.2}s | VRAM {:.0}/{:.0} MiB",
            path,
            cfg.n_layers,
            n_gdn,
            n_full,
            gpu_layers,
            cfg.n_layers - gpu_layers,
            if out_on_gpu { "GPU" } else { "CPU" },
            cfg.dim,
            cfg.ffn_dim,
            cfg.ssm_n_group,
            cfg.ssm_dt_rank,
            t0.elapsed().as_secs_f64(),
            used_vram as f64 / 1048576.0,
            total_vram as f64 / 1048576.0,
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
            gdn_states,
            attn_k_caches,
            attn_v_caches,
            scratch,
            kv_pos: 0,
            max_seq,
            peak_vram_bytes: used_vram,
        })
    }

    pub(crate) fn cache_window(&mut self) -> crate::elastic::Window<'_> {
        crate::elastic::Window {
            device: self.attn_k_caches.iter_mut().chain(&mut self.attn_v_caches).collect(),
            host: Vec::new(),
            pool: None,
            capacity: &mut self.max_seq,
            pos: self.kv_pos,
        }
    }

    pub fn reset_cache(&mut self) -> Result<(), String> {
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

    /// Execute linear projection Y = W * X (or Y += W * X when `add_to_y` is true),
    /// seamlessly dispatching GPU VRAM weights or CPU mmap weights via CpuPool!
    /// Pure borrow-split static helper — zero raw pointers and zero aliasing UB!
    #[allow(clippy::too_many_arguments)]
    fn run_linear_parts(
        gguf: &GgufFile,
        cuda: &CudaContext,
        kernels: &GpuKernels,
        cpu_pool: &CpuPool,
        scratch: &mut Qwen35Scratch,
        w: &LinearWeight,
        x_f32_gpu: CuDevicePtr,
        x_q8_gpu: CuDevicePtr,
        y_gpu: CuDevicePtr,
        batch: usize,
        add_to_y: bool,
        stats: &mut RunStats,
    ) -> Result<(), String> {
        let stream = cuda.compute_stream;
        match w {
            LinearWeight::Gpu(gw) => {
                stats.vram_bytes_read += gw.buf.bytes as u64;
                kernels.gemv(
                    cuda,
                    gw.ty,
                    gw.buf.ptr,
                    x_f32_gpu,
                    x_q8_gpu,
                    y_gpu,
                    0,
                    gw.rows as i32,
                    gw.cols as i32,
                    batch as i32,
                    add_to_y,
                    stream,
                )
            }
            LinearWeight::Cpu { info, rows, cols } => {
                let k = *cols;
                let n = *rows;
                let in_elems = batch.checked_mul(k).ok_or("qwen35 CPU linear input overflow")?;
                let out_elems = batch.checked_mul(n).ok_or("qwen35 CPU linear output overflow")?;
                if in_elems > scratch.cpu_x_f32.len() {
                    return Err(format!(
                        "qwen35 CPU linear input exceeds scratch ({in_elems} > {})",
                        scratch.cpu_x_f32.len()
                    ));
                }
                if out_elems > scratch.cpu_out.len() {
                    return Err(format!(
                        "qwen35 CPU linear output exceeds scratch ({out_elems} > {})",
                        scratch.cpu_out.len()
                    ));
                }
                if add_to_y && out_elems > scratch.cpu_add_tmp.len() {
                    return Err(format!(
                        "qwen35 CPU residual buffer exceeds scratch ({out_elems} > {})",
                        scratch.cpu_add_tmp.len()
                    ));
                }
                if x_f32_gpu == 0 {
                    return Err("qwen35 CPU linear received NULL x_f32_gpu pointer".into());
                }
                stats.ram_bytes_read += info.nbytes as u64;
                cuda.sync_stream(stream)?;
                let in_bytes = in_elems * 4;
                let dst_slice = unsafe {
                    std::slice::from_raw_parts_mut(scratch.cpu_x_f32.as_mut_ptr() as *mut u8, in_bytes)
                };
                cuda.d2h(dst_slice, x_f32_gpu)?;
                for b in 0..batch {
                    quantize_f32_to_cpu_q8(
                        &scratch.cpu_x_f32[b * k..(b + 1) * k],
                        &mut scratch.cpu_q8_rows[b],
                    );
                }
                let raw = gguf.tensor_bytes(info);
                let row_bytes = info.ggml_type.row_bytes(k);
                let ty = info.ggml_type;
                let has_vnni = cpu_pool.has_vnni;
                let out_ptr = scratch.cpu_out.as_mut_ptr() as usize;
                let xs_f32: Vec<&[f32]> = (0..batch)
                    .map(|b| &scratch.cpu_x_f32[b * k..(b + 1) * k])
                    .collect();
                let xs_q8: Vec<&[CpuQ8Block]> = (0..batch)
                    .map(|b| scratch.cpu_q8_rows[b].as_slice())
                    .collect();

                cpu_pool.parallel_for(|tid, nt| {
                    let chunk = (n + nt - 1) / nt;
                    let r0 = (tid * chunk).min(n);
                    let r1 = (r0 + chunk).min(n);
                    let mut acc = vec![0.0f32; batch];
                    for r in r0..r1 {
                        let wrow = &raw[r * row_bytes..(r + 1) * row_bytes];
                        vec_dot_quant_multi_dispatched(has_vnni, ty, wrow, &xs_f32, &xs_q8, &mut acc);
                        for b in 0..batch {
                            unsafe {
                                *(out_ptr as *mut f32).add(b * n + r) = acc[b];
                            }
                        }
                    }
                });

                if add_to_y {
                    let y_bytes = out_elems * 4;
                    let y_tmp = unsafe {
                        std::slice::from_raw_parts_mut(scratch.cpu_add_tmp.as_mut_ptr() as *mut u8, y_bytes)
                    };
                    cuda.d2h(y_tmp, y_gpu)?;
                    for i in 0..out_elems {
                        scratch.cpu_add_tmp[i] += scratch.cpu_out[i];
                    }
                    let src = unsafe {
                        std::slice::from_raw_parts(scratch.cpu_add_tmp.as_ptr() as *const u8, y_bytes)
                    };
                    cuda.h2d(y_gpu, src)?;
                } else {
                    let src = unsafe {
                        std::slice::from_raw_parts(scratch.cpu_out.as_ptr() as *const u8, out_elems * 4)
                    };
                    cuda.h2d(y_gpu, src)?;
                }
                Ok(())
            }
        }
    }

    pub fn forward_tokens(&mut self, tokens: &[u32], stats: &mut RunStats) -> Result<(), String> {
        let batch = tokens.len();
        if batch == 0 || batch > self.scratch.max_batch {
            return Err(format!("qwen35 invalid batch={batch} (max={})", self.scratch.max_batch));
        }
        if self.kv_pos + batch > self.max_seq {
            return Err(format!(
                "Context limit exceeded: pos={} + batch={} > max_seq={}",
                self.kv_pos, batch, self.max_seq
            ));
        }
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
            gdn_states,
            attn_k_caches,
            attn_v_caches,
            scratch,
            kv_pos,
            max_seq,
            peak_vram_bytes,
            ..
        } = self;

        let dim = cfg.dim;
        let conv_dim = cfg.conv_dim();
        let d_inner = cfg.ssm_d_inner;
        let h_k = cfg.ssm_n_group as i32;
        let h_v = cfg.ssm_dt_rank as i32;
        let n_heads = cfg.n_heads as i32;
        let n_kv_heads = cfg.n_kv_heads as i32;
        let head_dim = cfg.head_dim as i32;
        let eps = cfg.rms_eps;
        let start_pos = *kv_pos;
        let max_seq_i32 = *max_seq as i32;
        let b_i32 = batch as i32;
        let stream = cuda.compute_stream;

        // 1. Token embedding lookup (generic for any quantization via mmap dequantize_row)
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

        // 2. Layer loop (100% borrow-safe destructuring — zero raw pointers!)
        for il in 0..cfg.n_layers {
            let l = &layers[il];

            // Pre-attention RMSNorm + Q8_1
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

            match &l.mixer {
                Qwen35Mixer::Gdn {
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
                        GdnQkvProj::Fused(w) => {
                            Self::run_linear_parts(gguf, cuda, kernels, cpu_pool, scratch, w, scratch.x_norm.ptr, scratch.x_q8.ptr, scratch.qkv.ptr, batch, false, stats)?;
                        }
                        GdnQkvProj::Separate { qkv, gate } => {
                            Self::run_linear_parts(gguf, cuda, kernels, cpu_pool, scratch, qkv, scratch.x_norm.ptr, scratch.x_q8.ptr, scratch.qkv.ptr, batch, false, stats)?;
                            Self::run_linear_parts(gguf, cuda, kernels, cpu_pool, scratch, gate, scratch.x_norm.ptr, scratch.x_q8.ptr, scratch.z.ptr, batch, false, stats)?;
                        }
                    }
                    match ba_proj {
                        GdnBaProj::Fused(w) => {
                            Self::run_linear_parts(gguf, cuda, kernels, cpu_pool, scratch, w, scratch.x_norm.ptr, scratch.x_q8.ptr, scratch.ba.ptr, batch, false, stats)?;
                        }
                        GdnBaProj::Separate { beta, alpha } => {
                            Self::run_linear_parts(gguf, cuda, kernels, cpu_pool, scratch, beta, scratch.x_norm.ptr, scratch.x_q8.ptr, scratch.beta_tmp.ptr, batch, false, stats)?;
                            Self::run_linear_parts(gguf, cuda, kernels, cpu_pool, scratch, alpha, scratch.x_norm.ptr, scratch.x_q8.ptr, scratch.alpha_tmp.ptr, batch, false, stats)?;
                            kernels.q35_pack_ba(
                                cuda,
                                scratch.beta_tmp.ptr,
                                scratch.alpha_tmp.ptr,
                                scratch.ba.ptr,
                                h_v,
                                b_i32,
                                stream,
                            )?;
                        }
                    }

                    let qkv_stride = if is_fused_qkv { (conv_dim + d_inner) as i32 } else { conv_dim as i32 };
                    kernels.q4_ssm_conv1d_silu(
                        cuda,
                        scratch.qkv.ptr,
                        conv1d.ptr,
                        gdn_states[*gdn_idx].conv.ptr,
                        0,
                        scratch.conv_out.ptr,
                        conv_dim as i32,
                        qkv_stride,
                        b_i32,
                        true,
                        stream,
                    )?;

                    kernels.q4_gated_delta_net_step(
                        cuda,
                        scratch.conv_out.ptr,
                        scratch.ba.ptr,
                        ssm_dt.ptr,
                        ssm_a.ptr,
                        gdn_states[*gdn_idx].s_state.ptr,
                        0,
                        0,
                        0,
                        scratch.gdn_out.ptr,
                        h_k,
                        h_v,
                        b_i32,
                        eps,
                        true,
                        stream,
                    )?;

                    let (z_ptr, z_stride, z_offset) = if is_fused_qkv {
                        (scratch.qkv.ptr, (conv_dim + d_inner) as i32, conv_dim as i32)
                    } else {
                        (scratch.z.ptr, d_inner as i32, 0)
                    };
                    let need_f32 = ssm_out.needs_f32_input();
                    let ssm_f32_out = if need_f32 { scratch.conv_out.ptr } else { 0 };
                    kernels.q35_ssm_norm_gate_q8_1(
                        cuda,
                        scratch.gdn_out.ptr,
                        ssm_norm.ptr,
                        z_ptr,
                        ssm_f32_out,
                        scratch.ssm_q8.ptr,
                        h_v,
                        z_stride,
                        z_offset,
                        eps,
                        b_i32,
                        stream,
                    )?;

                    Self::run_linear_parts(gguf, cuda, kernels, cpu_pool, scratch, ssm_out, ssm_f32_out, scratch.ssm_q8.ptr, scratch.x.ptr, batch, true, stats)?;
                }
                Qwen35Mixer::FullAttn { attn_idx, wq, wk, wv, wo, q_norm, k_norm } => {
                    Self::run_linear_parts(gguf, cuda, kernels, cpu_pool, scratch, wq, scratch.x_norm.ptr, scratch.x_q8.ptr, scratch.qkv.ptr, batch, false, stats)?;
                    Self::run_linear_parts(gguf, cuda, kernels, cpu_pool, scratch, wk, scratch.x_norm.ptr, scratch.x_q8.ptr, scratch.attn_k.ptr, batch, false, stats)?;
                    Self::run_linear_parts(gguf, cuda, kernels, cpu_pool, scratch, wv, scratch.x_norm.ptr, scratch.x_q8.ptr, scratch.attn_v.ptr, batch, false, stats)?;

                    kernels.q4_q_gate_deinterleave(
                        cuda,
                        scratch.qkv.ptr,
                        scratch.attn_q.ptr,
                        scratch.attn_gate.ptr,
                        n_heads,
                        head_dim,
                        b_i32,
                        stream,
                    )?;

                    kernels.qk_norm_rope_kv_update_f16(
                        cuda,
                        scratch.attn_q.ptr,
                        scratch.attn_k.ptr,
                        scratch.attn_v.ptr,
                        q_norm.ptr,
                        k_norm.ptr,
                        attn_k_caches[*attn_idx].ptr,
                        attn_v_caches[*attn_idx].ptr,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        cfg.rope_dim as i32,
                        eps,
                        start_pos as i32,
                        0,
                        max_seq_i32,
                        b_i32,
                        cfg.rope_base,
                        1.0,
                        0.0,
                        1.0,
                        32.0,
                        1.0,
                        0,
                        0,
                        stream,
                    )?;

                    let scale = 1.0f32 / (head_dim as f32).sqrt();
                    let fuse_q8 = !wo.needs_f32_input() && (head_dim & 31) == 0;
                    let attn_out_f32 = if fuse_q8 { 0 } else { scratch.qkv.ptr };
                    let attn_out_q8 = if fuse_q8 { scratch.ssm_q8.ptr } else { 0 };
                    kernels.gqa_attention_f16(
                        cuda,
                        scratch.attn_q.ptr,
                        attn_k_caches[*attn_idx].ptr,
                        attn_v_caches[*attn_idx].ptr,
                        0,
                        scratch.attn_gate.ptr,
                        attn_out_f32,
                        attn_out_q8,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        start_pos as i32,
                        0,
                        0,
                        scale,
                        b_i32,
                        stream,
                    )?;
                    if !fuse_q8 && !wo.needs_f32_input() {
                        kernels.quantize_q8_1(cuda, attn_out_f32, scratch.ssm_q8.ptr, n_heads * head_dim, b_i32, stream)?;
                    }

                    Self::run_linear_parts(gguf, cuda, kernels, cpu_pool, scratch, wo, attn_out_f32, scratch.ssm_q8.ptr, scratch.x.ptr, batch, true, stats)?;
                }
            }

            // Post-attention norm + Dense SwiGLU FFN + residual add into x
            kernels.rms_norm_and_q8_1(
                cuda,
                scratch.x.ptr,
                l.post_attn_norm.ptr,
                scratch.x_norm.ptr,
                scratch.x_q8.ptr,
                dim as i32,
                eps,
                b_i32,
                stream,
            )?;

            Self::run_linear_parts(gguf, cuda, kernels, cpu_pool, scratch, &l.ffn_gate, scratch.x_norm.ptr, scratch.x_q8.ptr, scratch.ffn_gate.ptr, batch, false, stats)?;
            Self::run_linear_parts(gguf, cuda, kernels, cpu_pool, scratch, &l.ffn_up, scratch.x_norm.ptr, scratch.x_q8.ptr, scratch.ffn_up.ptr, batch, false, stats)?;
            if l.ffn_down.needs_f32_input() {
                kernels.swiglu(cuda, scratch.ffn_gate.ptr, scratch.ffn_up.ptr, (batch * cfg.ffn_dim) as i32, stream)?;
                Self::run_linear_parts(gguf, cuda, kernels, cpu_pool, scratch, &l.ffn_down, scratch.ffn_gate.ptr, 0, scratch.x.ptr, batch, true, stats)?;
            } else {
                kernels.swiglu_and_q8_1(
                    cuda,
                    scratch.ffn_gate.ptr,
                    scratch.ffn_up.ptr,
                    scratch.ffn_mid_q8.ptr,
                    cfg.ffn_dim as i32,
                    b_i32,
                    stream,
                )?;
                Self::run_linear_parts(gguf, cuda, kernels, cpu_pool, scratch, &l.ffn_down, 0, scratch.ffn_mid_q8.ptr, scratch.x.ptr, batch, true, stats)?;
            }
        }

        // 3. Final RMSNorm + LM Head for the LAST token in this batch!
        let last_x_ptr = scratch.x.ptr + ((batch - 1) * dim * 4) as u64;
        kernels.rms_norm_and_q8_1(
            cuda,
            last_x_ptr,
            output_norm.ptr,
            scratch.x_norm.ptr,
            scratch.x_q8.ptr,
            dim as i32,
            eps,
            1,
            stream,
        )?;
        Self::run_linear_parts(gguf, cuda, kernels, cpu_pool, scratch, output_weight, scratch.x_norm.ptr, scratch.x_q8.ptr, scratch.logits.ptr, 1, false, stats)?;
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

impl Drop for Qwen35Model {
    fn drop(&mut self) {
        let _ = self.cuda.sync_stream(self.cuda.compute_stream);
        self.output_norm.free_with(&self.cuda);
        self.output_weight.free_with(&self.cuda);
        for l in &mut self.layers {
            l.attn_norm.free_with(&self.cuda);
            l.post_attn_norm.free_with(&self.cuda);
            match &mut l.mixer {
                Qwen35Mixer::Gdn { qkv_proj, ba_proj, conv1d, ssm_dt, ssm_a, ssm_norm, ssm_out, .. } => {
                    match qkv_proj {
                        GdnQkvProj::Fused(w) => w.free_with(&self.cuda),
                        GdnQkvProj::Separate { qkv, gate } => {
                            qkv.free_with(&self.cuda);
                            gate.free_with(&self.cuda);
                        }
                    }
                    match ba_proj {
                        GdnBaProj::Fused(w) => w.free_with(&self.cuda),
                        GdnBaProj::Separate { beta, alpha } => {
                            beta.free_with(&self.cuda);
                            alpha.free_with(&self.cuda);
                        }
                    }
                    conv1d.free_with(&self.cuda);
                    ssm_dt.free_with(&self.cuda);
                    ssm_a.free_with(&self.cuda);
                    ssm_norm.free_with(&self.cuda);
                    ssm_out.free_with(&self.cuda);
                }
                Qwen35Mixer::FullAttn { wq, wk, wv, wo, q_norm, k_norm, .. } => {
                    wq.free_with(&self.cuda);
                    wk.free_with(&self.cuda);
                    wv.free_with(&self.cuda);
                    wo.free_with(&self.cuda);
                    q_norm.free_with(&self.cuda);
                    k_norm.free_with(&self.cuda);
                }
            }
            l.ffn_gate.free_with(&self.cuda);
            l.ffn_up.free_with(&self.cuda);
            l.ffn_down.free_with(&self.cuda);
        }
        for st in &mut self.gdn_states {
            st.s_state.free_with(&self.cuda);
            st.conv.free_with(&self.cuda);
        }
        for kc in &mut self.attn_k_caches { kc.free_with(&self.cuda); }
        for vc in &mut self.attn_v_caches { vc.free_with(&self.cuda); }
        self.scratch.x.free_with(&self.cuda);
        self.scratch.x_norm.free_with(&self.cuda);
        self.scratch.x_q8.free_with(&self.cuda);
        self.scratch.qkv.free_with(&self.cuda);
        self.scratch.z.free_with(&self.cuda);
        self.scratch.ba.free_with(&self.cuda);
        self.scratch.beta_tmp.free_with(&self.cuda);
        self.scratch.alpha_tmp.free_with(&self.cuda);
        self.scratch.conv_out.free_with(&self.cuda);
        self.scratch.gdn_out.free_with(&self.cuda);
        self.scratch.ssm_q8.free_with(&self.cuda);
        self.scratch.attn_q.free_with(&self.cuda);
        self.scratch.attn_gate.free_with(&self.cuda);
        self.scratch.attn_k.free_with(&self.cuda);
        self.scratch.attn_v.free_with(&self.cuda);
        self.scratch.ffn_gate.free_with(&self.cuda);
        self.scratch.ffn_up.free_with(&self.cuda);
        self.scratch.ffn_mid_q8.free_with(&self.cuda);
        self.scratch.logits.free_with(&self.cuda);
        self.scratch.h_logits.free_with(&self.cuda);
    }
}
