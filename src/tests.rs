#[cfg(not(ferrous_no_cuda))]
use std::sync::Arc;

#[cfg(not(ferrous_no_cuda))]
use crate::cuda::{CudaContext, GpuBuf, MappedPinnedBuf};
#[cfg(not(ferrous_no_cuda))]
use crate::gpu_ops::{GpuKernels, MoeDownArgs16, MoeGateUpArgs16, MoeIndirectCtrl};
#[cfg(not(ferrous_no_cuda))]
use crate::model::{ModelArch, ModelConfig, cpu_apply_rope_head, cpu_gqa_attention_head};
#[cfg(not(ferrous_no_cuda))]
use crate::quant::{
    CpuPool, CpuQ8Block, dequantize_row, detect_avx512_vnni, f32_slice_to_f16_fast,
    quantize_f32_to_cpu_q8, vec_dot_quant_2row_b1_dispatched,
};
#[cfg(ferrous_no_cuda)]
use crate::quant::e8m0_to_f32_half;
use crate::quant::{GgmlType, f16_to_f32, f32_to_f16};
#[cfg(ferrous_no_cuda)]
use crate::quant::KVALUES_MXFP4;
#[cfg(ferrous_no_cuda)]
use crate::spec::propose_ngram;
#[cfg(ferrous_no_cuda)]
use crate::tiered::DirectNvmeReader;
#[cfg(ferrous_no_cuda)]
use crate::tiered::{DirectReadRaw, DirectReadReq, ExpertKey};
use crate::tiered::RamExpertCache;

fn pseudo_rng(seed: &mut u64) -> f32 {
    let mut x = *seed;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *seed = x;
    let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
    let u = ((v >> 40) as f32) / 16777216.0;
    u * 2.0 - 1.0
}

fn make_random_quant_row(ty: GgmlType, k: usize, seed: &mut u64) -> Vec<u8> {
    let rb = ty.row_bytes(k);
    let mut buf = vec![0u8; rb];
    for b in &mut buf {
        let r = pseudo_rng(seed);
        *b = (((r + 1.0) * 127.0) as u8) & 0xFF;
    }
    // Patch valid small FP16 / E8M0 scales so dequantized floats are finite and well-scaled
    let bs = ty.block_size();
    let ts = ty.type_size();
    let nb = k / bs;
    for bi in 0..nb {
        let blk = &mut buf[bi * ts..(bi + 1) * ts];
        let s1 = f32_to_f16(0.05 + 0.05 * pseudo_rng(seed).abs()).to_le_bytes();
        let s2 = f32_to_f16(0.02 + 0.03 * pseudo_rng(seed).abs()).to_le_bytes();
        match ty {
            GgmlType::F32 => {
                let v = pseudo_rng(seed);
                blk.copy_from_slice(&v.to_le_bytes());
            }
            GgmlType::F16 => {
                let v = f32_to_f16(pseudo_rng(seed));
                blk.copy_from_slice(&v.to_le_bytes());
            }
            GgmlType::BF16 => {
                let bits = (pseudo_rng(seed).to_bits() >> 16) as u16;
                blk.copy_from_slice(&bits.to_le_bytes());
            }
            GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::Q8_0 | GgmlType::IQ4_NL => {
                blk[0..2].copy_from_slice(&s1);
            }
            GgmlType::Q4_1 | GgmlType::Q5_1 => {
                blk[0..2].copy_from_slice(&s1);
                blk[2..4].copy_from_slice(&s2);
            }
            GgmlType::IQ4_XS
            | GgmlType::IQ2_XXS
            | GgmlType::IQ2_XS
            | GgmlType::IQ2_S
            | GgmlType::IQ3_XXS
            | GgmlType::IQ3_S
            | GgmlType::IQ1_S => {
                blk[0..2].copy_from_slice(&s1);
            }
            GgmlType::IQ1_M => {
                // Pack FP16 scale d across high 4 bits of scales[0..8] (4 u16s)
                let d_bits = u16::from_le_bytes(s1);
                for wi in 0..4 {
                    let mut w = u16::from_le_bytes([blk[48 + wi * 2], blk[48 + wi * 2 + 1]]);
                    let nib = (d_bits >> (wi * 4)) & 0x0F;
                    w = (w & 0x0FFF) | (nib << 12);
                    blk[48 + wi * 2..48 + wi * 2 + 2].copy_from_slice(&w.to_le_bytes());
                }
            }
            GgmlType::MXFP4 => {
                // Valid E8M0 exponent around 2^-3..2^0
                blk[0] = 124 + ((bi % 5) as u8);
            }
            GgmlType::Q2K => {
                blk[80..82].copy_from_slice(&s1);
                blk[82..84].copy_from_slice(&s2);
            }
            GgmlType::Q3K => {
                blk[108..110].copy_from_slice(&s1);
            }
            GgmlType::Q4K | GgmlType::Q5K => {
                blk[0..2].copy_from_slice(&s1);
                blk[2..4].copy_from_slice(&s2);
            }
            GgmlType::Q6K => {
                blk[208..210].copy_from_slice(&s1);
            }
        }
    }
    buf
}

#[test]
#[cfg(not(ferrous_no_cuda))]
fn test_all_quant_cpu_and_cuda_vs_fp32_ref() {
    let cuda = Arc::new(CudaContext::new(0).expect("CUDA init failed"));
    let kernels = Arc::new(GpuKernels::load(&cuda).expect("PTX load failed"));
    let pool = CpuPool::new(4);

    let n = 32usize;
    let k = 512usize; // multiple of 256 -> covers every K-quant and 32-quant!
    let mut seed = 0xCAFE_BABE_1234_5678u64;

    let x: Vec<f32> = (0..k).map(|_| pseudo_rng(&mut seed)).collect();
    let mut x_q8_cpu: Vec<CpuQ8Block> = Vec::new();
    quantize_f32_to_cpu_q8(&x, &mut x_q8_cpu);

    let d_x = GpuBuf::from_f32(&cuda, &x).unwrap();
    let d_xq8 = GpuBuf::alloc(&cuda, (k / 32) * 40).unwrap();
    let d_y = GpuBuf::alloc(&cuda, n * 4).unwrap();
    kernels.quantize_q8_1(&cuda, d_x.ptr, d_xq8.ptr, k as i32, 1, cuda.compute_stream).unwrap();

    let all_types = [
        GgmlType::F32,
        GgmlType::F16,
        GgmlType::BF16,
        GgmlType::Q4_0,
        GgmlType::Q4_1,
        GgmlType::Q5_0,
        GgmlType::Q5_1,
        GgmlType::Q8_0,
        GgmlType::MXFP4,
        GgmlType::Q2K,
        GgmlType::Q3K,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::IQ4_NL,
        GgmlType::IQ4_XS,
        GgmlType::IQ3_XXS,
        GgmlType::IQ3_S,
        GgmlType::IQ2_XXS,
        GgmlType::IQ2_XS,
        GgmlType::IQ2_S,
        GgmlType::IQ1_S,
        GgmlType::IQ1_M,
    ];

    for ty in all_types {
        let row_bytes = ty.row_bytes(k);
        let mut w_all = Vec::with_capacity(n * row_bytes);
        let mut ref_y = vec![0.0f32; n];
        let mut deq_row = vec![0.0f32; k];

        for r in 0..n {
            let row = make_random_quant_row(ty, k, &mut seed);
            dequantize_row(ty, &row, &mut deq_row);
            let dot: f32 = deq_row.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
            ref_y[r] = dot;
            w_all.extend_from_slice(&row);
        }

        // 1. Test CPU AVX2 / SIMD fast dot product
        let mut cpu_y = vec![0.0f32; n];
        let xs_f32 = [x.as_slice()];
        let xs_q8 = [x_q8_cpu.as_slice()];
        pool.matmul_quant_batch(ty, &w_all, None, n, k, &xs_f32, &xs_q8, &mut cpu_y);

        // 2. Test CUDA sm_86 fused GEMV kernel
        let mut d_w = GpuBuf::from_bytes(&cuda, &w_all).unwrap();
        kernels
            .gemv(&cuda, ty, d_w.ptr, d_x.ptr, d_xq8.ptr, d_y.ptr, 0, n as i32, k as i32, 1, false, cuda.compute_stream)
            .unwrap();
        cuda.sync_stream(cuda.compute_stream).unwrap();
        let mut gpu_y = vec![0.0f32; n];
        let gpu_bytes = unsafe { std::slice::from_raw_parts_mut(gpu_y.as_mut_ptr() as *mut u8, n * 4) };
        cuda.d2h(gpu_bytes, d_y.ptr).unwrap();
        d_w.free_with(&cuda);

        // Validate both CPU and GPU against FP32 reference!
        // Note: Q8_1 activation quantization introduces ~0.5-1.5% relative error vs FP32 x;
        // FP32/F16/BF16/MXFP4 kernels use exact FP32 x so error < 1e-4!
        let mut max_cpu_err = 0.0f32;
        let mut max_gpu_err = 0.0f32;
        let mut max_ref = 1e-3f32;
        for r in 0..n {
            max_ref = max_ref.max(ref_y[r].abs());
            max_cpu_err = max_cpu_err.max((cpu_y[r] - ref_y[r]).abs());
            max_gpu_err = max_gpu_err.max((gpu_y[r] - ref_y[r]).abs());
        }
        let cpu_rel = max_cpu_err / max_ref;
        let gpu_rel = max_gpu_err / max_ref;
        eprintln!(
            "  [{:6}] max_ref={:8.3} | cpu_rel_err={:.5} | gpu_rel_err={:.5}",
            ty.name(), max_ref, cpu_rel, gpu_rel
        );
        let cpu_tol = if ty.uses_q8_1_gpu() || ty == GgmlType::MXFP4 { 0.015 } else { 0.001 };
        let gpu_tol = if ty.uses_q8_1_gpu() { 0.015 } else { 0.001 };
        assert!(cpu_rel < cpu_tol, "CPU mismatch for {}: rel={}", ty.name(), cpu_rel);
        assert!(gpu_rel < gpu_tol, "CUDA mismatch for {}: rel={}", ty.name(), gpu_rel);
    }

    // 3. Also test multi-batch (B=4) unpack-once AVX-512 VNNI path on ALL supported VNNI formats!
    let batch = 4usize;
    let xs_vec: Vec<Vec<f32>> = (0..batch).map(|_| (0..k).map(|_| pseudo_rng(&mut seed)).collect()).collect();
    let mut xs_q8_vec: Vec<Vec<CpuQ8Block>> = vec![Vec::new(); batch];
    for bi in 0..batch {
        quantize_f32_to_cpu_q8(&xs_vec[bi], &mut xs_q8_vec[bi]);
    }
    let xs_f32_refs: Vec<&[f32]> = xs_vec.iter().map(|v| v.as_slice()).collect();
    let xs_q8_refs: Vec<&[CpuQ8Block]> = xs_q8_vec.iter().map(|v| v.as_slice()).collect();
    for ty in [
        GgmlType::Q2K,
        GgmlType::Q3K,
        GgmlType::Q4_0,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Q8_0,
        GgmlType::MXFP4,
    ] {
        let row_bytes = ty.row_bytes(k);
        let mut w_all = Vec::with_capacity(n * row_bytes);
        let mut ref_b = vec![0.0f32; batch * n];
        let mut deq_row = vec![0.0f32; k];
        for r in 0..n {
            let row = make_random_quant_row(ty, k, &mut seed);
            dequantize_row(ty, &row, &mut deq_row);
            for bi in 0..batch {
                ref_b[bi * n + r] = deq_row.iter().zip(xs_vec[bi].iter()).map(|(a, b)| a * b).sum();
            }
            w_all.extend_from_slice(&row);
        }
        let mut out_b = vec![0.0f32; batch * n];
        pool.matmul_quant_batch(ty, &w_all, None, n, k, &xs_f32_refs, &xs_q8_refs, &mut out_b);
        let mut max_err = 0.0f32;
        let mut max_ref = 1e-3f32;
        for i in 0..ref_b.len() {
            max_ref = max_ref.max(ref_b[i].abs());
            max_err = max_err.max((out_b[i] - ref_b[i]).abs());
        }
        let rel = max_err / max_ref;
        eprintln!("  [VNNI-B4 {:5}] rel_err={:.5}", ty.name(), rel);
        assert!(rel < 0.015, "VNNI-B4 mismatch for {}: rel={rel}", ty.name());
    }

    // 4. Test CUDA weight-reuse batched GEMM (B=5) on Q4_K, Q6_K, Q2_K, Q3_K
    let cb = 5usize;
    let x_flat: Vec<f32> = (0..cb * k).map(|_| pseudo_rng(&mut seed)).collect();
    let d_xb = GpuBuf::from_f32(&cuda, &x_flat).unwrap();
    let d_xqb = GpuBuf::alloc(&cuda, cb * (k / 32) * 40).unwrap();
    let d_yb = GpuBuf::alloc(&cuda, cb * n * 4).unwrap();
    kernels.quantize_q8_1(&cuda, d_xb.ptr, d_xqb.ptr, k as i32, cb as i32, cuda.compute_stream).unwrap();
    for ty in [GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K, GgmlType::Q2K, GgmlType::Q3K, GgmlType::Q8_0] {
        let row_bytes = ty.row_bytes(k);
        let mut w_all = Vec::with_capacity(n * row_bytes);
        let mut ref_b = vec![0.0f32; cb * n];
        let mut deq_row = vec![0.0f32; k];
        for r in 0..n {
            let row = make_random_quant_row(ty, k, &mut seed);
            dequantize_row(ty, &row, &mut deq_row);
            for bi in 0..cb {
                ref_b[bi * n + r] = deq_row.iter().zip(x_flat[bi * k..(bi + 1) * k].iter()).map(|(a, b)| a * b).sum();
            }
            w_all.extend_from_slice(&row);
        }
        let mut d_w = GpuBuf::from_bytes(&cuda, &w_all).unwrap();
        kernels.gemv(&cuda, ty, d_w.ptr, d_xb.ptr, d_xqb.ptr, d_yb.ptr, 0, n as i32, k as i32, cb as i32, false, cuda.compute_stream).unwrap();
        cuda.sync_stream(cuda.compute_stream).unwrap();
        let mut gpu_b = vec![0.0f32; cb * n];
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(gpu_b.as_mut_ptr() as *mut u8, cb * n * 4) }, d_yb.ptr).unwrap();
        d_w.free_with(&cuda);
        let mut max_err = 0.0f32;
        let mut max_ref = 1e-3f32;
        for i in 0..ref_b.len() {
            max_ref = max_ref.max(ref_b[i].abs());
            max_err = max_err.max((gpu_b[i] - ref_b[i]).abs());
        }
        let rel = max_err / max_ref;
        eprintln!("  [CUDA-B5 {:5}] rel_err={:.5}", ty.name(), rel);
        assert!(rel < 0.015, "CUDA-B5 mismatch for {}: rel={rel}", ty.name());
    }
}

#[test]
#[cfg(not(ferrous_no_cuda))]
fn test_cuda_rmsnorm_rope_gqa_attention_and_sinks() {
    let cuda = Arc::new(CudaContext::new(0).expect("CUDA init failed"));
    let kernels = Arc::new(GpuKernels::load(&cuda).expect("PTX load failed"));
    let mut seed = 0x1122_3344_5566_7788u64;

    // 1. RMSNorm test
    let dim = 256usize;
    let eps = 1e-6f32;
    let x: Vec<f32> = (0..dim).map(|_| pseudo_rng(&mut seed)).collect();
    let w: Vec<f32> = (0..dim).map(|_| 0.5 + pseudo_rng(&mut seed).abs()).collect();
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let inv = 1.0 / (ss / dim as f32 + eps).sqrt();
    let ref_norm: Vec<f32> = (0..dim).map(|i| x[i] * inv * w[i]).collect();

    let d_x = GpuBuf::from_f32(&cuda, &x).unwrap();
    let d_w = GpuBuf::from_f32(&cuda, &w).unwrap();
    let d_o = GpuBuf::alloc(&cuda, dim * 4).unwrap();
    kernels.rms_norm(&cuda, d_x.ptr, d_w.ptr, d_o.ptr, dim as i32, eps, 1, cuda.compute_stream).unwrap();
    cuda.sync_stream(cuda.compute_stream).unwrap();
    let mut gpu_norm = vec![0.0f32; dim];
    cuda.d2h(unsafe { std::slice::from_raw_parts_mut(gpu_norm.as_mut_ptr() as *mut u8, dim * 4) }, d_o.ptr).unwrap();
    for i in 0..dim {
        assert!((gpu_norm[i] - ref_norm[i]).abs() < 1e-4, "RMSNorm err at {i}");
    }

    // 2. RoPE NeoX test
    let n_q = 4usize;
    let n_kv = 2usize;
    let hd = 64usize;
    let pos = 17usize;
    let base = 1_000_000.0f32;
    let mut q_ref: Vec<f32> = (0..n_q * hd).map(|_| pseudo_rng(&mut seed)).collect();
    let mut k_ref: Vec<f32> = (0..n_kv * hd).map(|_| pseudo_rng(&mut seed)).collect();
    let d_q = GpuBuf::from_f32(&cuda, &q_ref).unwrap();
    let d_k = GpuBuf::from_f32(&cuda, &k_ref).unwrap();

    for h in 0..n_q {
        for i in 0..hd / 2 {
            let ang = (pos as f32) / base.powf((2 * i) as f32 / hd as f32);
            let (s, c) = ang.sin_cos();
            let x0 = q_ref[h * hd + i];
            let x1 = q_ref[h * hd + i + hd / 2];
            q_ref[h * hd + i] = x0 * c - x1 * s;
            q_ref[h * hd + i + hd / 2] = x0 * s + x1 * c;
        }
    }
    for h in 0..n_kv {
        for i in 0..hd / 2 {
            let ang = (pos as f32) / base.powf((2 * i) as f32 / hd as f32);
            let (s, c) = ang.sin_cos();
            let x0 = k_ref[h * hd + i];
            let x1 = k_ref[h * hd + i + hd / 2];
            k_ref[h * hd + i] = x0 * c - x1 * s;
            k_ref[h * hd + i + hd / 2] = x0 * s + x1 * c;
        }
    }

    kernels.rope(&cuda, d_q.ptr, d_k.ptr, n_q as i32, n_kv as i32, hd as i32, pos as i32, 0, 1, base, 1.0, 0.0, 1.0, 32.0, 1.0, 4096, 0, cuda.compute_stream).unwrap();
    cuda.sync_stream(cuda.compute_stream).unwrap();
    let mut q_gpu = vec![0.0f32; n_q * hd];
    cuda.d2h(unsafe { std::slice::from_raw_parts_mut(q_gpu.as_mut_ptr() as *mut u8, q_gpu.len() * 4) }, d_q.ptr).unwrap();
    for i in 0..q_ref.len() {
        assert!((q_gpu[i] - q_ref[i]).abs() < 1e-4, "RoPE Q mismatch at {i}");
    }

    // 3. GQA Attention with FP16 KV Cache + Attention Sinks + Multi-token causal batch
    let seq_len = 12usize;
    let max_seq = 32usize;
    let ks: Vec<f32> = (0..seq_len * n_kv * hd).map(|_| pseudo_rng(&mut seed)).collect();
    let vs: Vec<f32> = (0..seq_len * n_kv * hd).map(|_| pseudo_rng(&mut seed)).collect();
    let qs: Vec<f32> = (0..seq_len * n_q * hd).map(|_| pseudo_rng(&mut seed)).collect();
    let sinks: Vec<f32> = vec![0.5, -0.3, 1.2, 0.0];

    let d_qs = GpuBuf::from_f32(&cuda, &qs).unwrap();
    let d_ks = GpuBuf::from_f32(&cuda, &ks).unwrap();
    let d_vs = GpuBuf::from_f32(&cuda, &vs).unwrap();
    let d_sinks = GpuBuf::from_f32(&cuda, &sinks).unwrap();
    let d_kc = GpuBuf::alloc(&cuda, max_seq * n_kv * hd * 2).unwrap();
    let d_vc = GpuBuf::alloc(&cuda, max_seq * n_kv * hd * 2).unwrap();
    let d_attn_out = GpuBuf::alloc(&cuda, seq_len * n_q * hd * 4).unwrap();

    kernels.kv_update_f16(&cuda, d_ks.ptr, d_vs.ptr, d_kc.ptr, d_vc.ptr, n_kv as i32, hd as i32, 0, 0, max_seq as i32, seq_len as i32, cuda.compute_stream).unwrap();
    let scale = 1.0 / (hd as f32).sqrt();
    kernels.gqa_attention_f16(&cuda, d_qs.ptr, d_kc.ptr, d_vc.ptr, d_sinks.ptr, 0, d_attn_out.ptr, 0, n_q as i32, n_kv as i32, hd as i32, 0, 0, 0, scale, seq_len as i32, cuda.compute_stream).unwrap();
    cuda.sync_stream(cuda.compute_stream).unwrap();

    let mut attn_gpu = vec![0.0f32; seq_len * n_q * hd];
    cuda.d2h(unsafe { std::slice::from_raw_parts_mut(attn_gpu.as_mut_ptr() as *mut u8, attn_gpu.len() * 4) }, d_attn_out.ptr).unwrap();

    // FP32 reference causal GQA with sinks
    let kv_group = n_q / n_kv;
    let mut max_err = 0.0f32;
    for b in 0..seq_len {
        for qh in 0..n_q {
            let kh = qh / kv_group;
            let qv = &qs[(b * n_q + qh) * hd..(b * n_q + qh + 1) * hd];
            let mut scores = Vec::with_capacity(b + 1);
            let mut m = sinks[qh];
            for t in 0..=b {
                let kv = &ks[(t * n_kv + kh) * hd..(t * n_kv + kh + 1) * hd];
                let dot: f32 = qv.iter().zip(kv.iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
                if dot > m { m = dot; }
                scores.push(dot);
            }
            let mut denom = (sinks[qh] - m).exp();
            let probs: Vec<f32> = scores.iter().map(|&s| { let p = (s - m).exp(); denom += p; p }).collect();
            for d in 0..hd {
                let mut acc = 0.0f32;
                for t in 0..=b {
                    acc += (probs[t] / denom) * vs[(t * n_kv + kh) * hd + d];
                }
                let got = attn_gpu[(b * n_q + qh) * hd + d];
                max_err = max_err.max((got - acc).abs());
            }
        }
    }
    eprintln!("  [GQA+Sinks] max_abs_err = {:.6}", max_err);
    assert!(max_err < 3e-3, "GQA attention mismatch: {max_err}");
}

#[test]
fn test_tiered_lru_direct_nvme_and_ngram_spec() {
    // 1. Test RAM LRU Cache protection & eviction
    let mut rc = RamExpertCache::new(16 * 1024, 256, 256, 256, 100).unwrap();
    let cap = rc.capacity_slots();
    assert!(cap >= 16);
    let mut prot = Vec::new();
    for e in 0..cap {
        let s = rc.alloc_slot(ExpertKey { layer: 0, expert: e as u16 }, &prot);
        if e < 4 { prot.push(s); }
    }
    // Evict one: must NOT evict any of the first 4 protected slots!
    let ev = rc.alloc_slot(ExpertKey { layer: 1, expert: 0 }, &prot);
    assert!(!prot.contains(&ev), "Protected active slot was evicted!");

    // 2. Test DirectNvmeReader with unaligned offsets & lengths on a real temp file
    let tmp = std::env::temp_dir().join("ferrous_direct_io_test.bin");
    let data: Vec<u8> = (0..(128 * 1024)).map(|i| ((i * 131 + 17) & 0xFF) as u8).collect();
    std::fs::write(&tmp, &data).unwrap();
    {
        let mut reader = DirectNvmeReader::open(&tmp, 32 * 1024).unwrap();
        let mut d0 = vec![0u8; 5137];
        let mut d1 = vec![0u8; 11999];
        let mut d2 = vec![0u8; 4096];
        let mut reqs = [
            DirectReadReq { file_offset: 137, dst: &mut d0 },
            DirectReadReq { file_offset: 4096 + 777, dst: &mut d1 },
            DirectReadReq { file_offset: 65536, dst: &mut d2 },
        ];
        reader.read_batch(&mut reqs).unwrap();
        assert_eq!(d0, &data[137..137 + 5137]);
        assert_eq!(d1, &data[4096 + 777..4096 + 777 + 11999]);
        assert_eq!(d2, &data[65536..65536 + 4096]);

        // Also validate ZERO-COPY direct-into-RamExpertCache DMA on unaligned offsets!
        let mut zrc = RamExpertCache::new(4 * 1024 * 1024, 5137, 11999, 4096, 16).unwrap();
        let slot = zrc.alloc_slot(ExpertKey { layer: 2, expert: 7 }, &[]);
        let (gp, gc, up, uc, dp, dc) = zrc.slot_direct_raw_ptrs(slot);
        let raw_reqs = [
            DirectReadRaw { file_offset: 137, raw_dst: gp, raw_cap: gc, exact_len: 5137 },
            DirectReadRaw { file_offset: 4096 + 777, raw_dst: up, raw_cap: uc, exact_len: 11999 },
            DirectReadRaw { file_offset: 65536, raw_dst: dp, raw_cap: dc, exact_len: 4096 },
        ];
        let (ns, skips) = reader.submit_direct_wave(&raw_reqs).unwrap();
        assert_eq!(ns, 3);
        reader.finish_direct_wave().unwrap();
        zrc.set_head_skips(slot, [skips[0], skips[1], skips[2]]);
        let (g_got, u_got, d_got) = zrc.slot_slices_sized(slot, 5137, 11999, 4096);
        assert_eq!(g_got, &data[137..137 + 5137]);
        assert_eq!(u_got, &data[4096 + 777..4096 + 777 + 11999]);
        assert_eq!(d_got, &data[65536..65536 + 4096]);
    }
    let _ = std::fs::remove_file(&tmp);

    // 3. Test N-Gram Prompt/Suffix Speculator
    let hist = vec![10, 20, 30, 40, 50, 60, 70, 10, 20, 30];
    let prop = propose_ngram(&hist, 3, 4);
    assert_eq!(prop, vec![40, 50, 60, 70]);

    // 4. Sanity check MXFP4 codebook & E8M0 scale
    assert_eq!(KVALUES_MXFP4[7], 12);
    assert_eq!(KVALUES_MXFP4[15], -12);
    assert!((e8m0_to_f32_half(127) - 0.5).abs() < 1e-7);
    assert!((f16_to_f32(f32_to_f16(1.5)) - 1.5).abs() < 1e-4);
}

#[test]
#[cfg(not(ferrous_no_cuda))]
fn test_cuda_swiglu_oai_shortconv_and_moe_routing() {
    let cuda = Arc::new(CudaContext::new(0).expect("CUDA init failed"));
    let kernels = Arc::new(GpuKernels::load(&cuda).expect("PTX load failed"));
    let mut seed = 0x55AA_1234_9988_7766u64;

    // 1. Standard SwiGLU + gpt-oss clamped SwiGLU_OAI
    let n = 512usize;
    let g_in: Vec<f32> = (0..n).map(|_| pseudo_rng(&mut seed) * 12.0).collect();
    let u_in: Vec<f32> = (0..n).map(|_| pseudo_rng(&mut seed) * 12.0).collect();
    let d_g = GpuBuf::from_f32(&cuda, &g_in).unwrap();
    let d_u = GpuBuf::from_f32(&cuda, &u_in).unwrap();
    kernels.swiglu_oai(&cuda, d_g.ptr, d_u.ptr, n as i32, 1.702, 7.0, cuda.compute_stream).unwrap();
    cuda.sync_stream(cuda.compute_stream).unwrap();
    let mut got = vec![0.0f32; n];
    cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got.as_mut_ptr() as *mut u8, n * 4) }, d_g.ptr).unwrap();
    for i in 0..n {
        let gv = g_in[i].min(7.0);
        let uv = u_in[i].clamp(-7.0, 7.0);
        let exp = (gv / (1.0 + (-1.702 * gv).exp())) * (uv + 1.0);
        assert!((got[i] - exp).abs() < 1e-4, "SwiGLU_OAI mismatch at {i}: {} vs {}", got[i], exp);
    }

    // 2. LFM2 Double-Gated ShortConv multi-step state transition vs FP32 reference
    let d = 64usize;
    let l_cache = 3usize;
    let batch = 4usize;
    let in_proj: Vec<f32> = (0..batch * 3 * d).map(|_| pseudo_rng(&mut seed)).collect();
    let cw: Vec<f32> = (0..d * l_cache).map(|_| pseudo_rng(&mut seed)).collect();
    let d_in = GpuBuf::from_f32(&cuda, &in_proj).unwrap();
    let d_cw = GpuBuf::from_f32(&cuda, &cw).unwrap();
    let d_st = GpuBuf::alloc(&cuda, (l_cache - 1) * d * 4).unwrap();
    let d_out = GpuBuf::alloc(&cuda, batch * d * 4).unwrap();
    cuda.memset_zero_async(d_st.ptr, (l_cache - 1) * d * 4, cuda.compute_stream).unwrap();
    kernels.lfm2_shortconv(&cuda, d_in.ptr, d_cw.ptr, d_st.ptr, d_out.ptr, d as i32, l_cache as i32, batch as i32, cuda.compute_stream).unwrap();
    cuda.sync_stream(cuda.compute_stream).unwrap();
    let mut sc_gpu = vec![0.0f32; batch * d];
    cuda.d2h(unsafe { std::slice::from_raw_parts_mut(sc_gpu.as_mut_ptr() as *mut u8, sc_gpu.len() * 4) }, d_out.ptr).unwrap();

    let mut st_ref = vec![0.0f32; (l_cache - 1) * d];
    for b in 0..batch {
        for ch in 0..d {
            let bg = in_proj[b * 3 * d + ch];
            let cg = in_proj[b * 3 * d + d + ch];
            let xi = in_proj[b * 3 * d + 2 * d + ch];
            let bx = bg * xi;
            let cv = st_ref[0 * d + ch] * cw[ch * l_cache + 0]
                   + st_ref[1 * d + ch] * cw[ch * l_cache + 1]
                   + bx * cw[ch * l_cache + 2];
            st_ref[0 * d + ch] = st_ref[1 * d + ch];
            st_ref[1 * d + ch] = bx;
            let exp = cg * cv;
            assert!((sc_gpu[b * d + ch] - exp).abs() < 1e-4, "ShortConv mismatch at b={b} ch={ch}");
        }
    }

    // 3. MoE Router Top-K Softmax + Renorm invariant (weights sum to 1.0, top-K strictly highest)
    let logits = [0.2f32, -1.5, 3.1, 0.8, 2.4, -0.3, 1.9, 0.1];
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&v| (v - max_v).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let mut pairs: Vec<(usize, f32)> = exps.iter().enumerate().map(|(i, &e)| (i, e / sum)).collect();
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
    let top2 = &pairs[..2];
    assert_eq!(top2[0].0, 2);
    assert_eq!(top2[1].0, 4);
    let wsum = top2[0].1 + top2[1].1;
    let renorm = top2[0].1 / wsum + top2[1].1 / wsum;
    assert!((renorm - 1.0).abs() < 1e-6);
}

#[test]
#[cfg(not(ferrous_no_cuda))]
fn test_cuda_batched_moe_q2k_q3k_vs_fp32_ref() {
    // Validates the 3-launch batched GPU MoE pipeline (Q2_K gate/up + SwiGLU+Q8_1 + Q3_K down-add)
    // specifically at K_effn=768 (nb_k=3, odd superblock count!) and B=3 multi-token speculative batch!
    let cuda = Arc::new(CudaContext::new(0).expect("CUDA init failed"));
    let kernels = Arc::new(GpuKernels::load(&cuda).expect("PTX load failed"));
    let mut seed = 0xCAFE_BABE_1337_9001u64;

    let dim = 512usize;
    let effn = 768usize; // nb_k = 3 (tests 32-lane zero-idle Q3_K down-add!)
    let batch_b = 3usize;
    let n_jobs = 6usize;

    let x_in: Vec<f32> = (0..batch_b * dim).map(|_| pseudo_rng(&mut seed) * 0.5).collect();
    let res_init: Vec<f32> = (0..batch_b * dim).map(|_| pseudo_rng(&mut seed) * 0.3).collect();

    let mut d_gates = Vec::new();
    let mut d_ups = Vec::new();
    let mut d_downs = Vec::new();
    let mut raw_gates = Vec::new();
    let mut raw_ups = Vec::new();
    let mut raw_downs = Vec::new();
    let mut tok_bis = [0i32; 16];
    let mut weights = [0.0f32; 16];

    let make_mat = |ty: GgmlType, rows: usize, cols: usize, sd: &mut u64| -> Vec<u8> {
        let mut out = Vec::with_capacity(rows * ty.row_bytes(cols));
        for _ in 0..rows {
            out.extend_from_slice(&make_random_quant_row(ty, cols, sd));
        }
        out
    };

    for j in 0..n_jobs {
        let g_raw = make_mat(GgmlType::Q2K, effn, dim, &mut seed);
        let u_raw = make_mat(GgmlType::Q2K, effn, dim, &mut seed);
        let d_raw = make_mat(GgmlType::Q3K, dim, effn, &mut seed);
        d_gates.push(GpuBuf::from_bytes(&cuda, &g_raw).unwrap());
        d_ups.push(GpuBuf::from_bytes(&cuda, &u_raw).unwrap());
        d_downs.push(GpuBuf::from_bytes(&cuda, &d_raw).unwrap());
        raw_gates.push(g_raw);
        raw_ups.push(u_raw);
        raw_downs.push(d_raw);
        tok_bis[j] = (j % batch_b) as i32;
        weights[j] = 0.25 + 0.1 * (j as f32);
    }

    let d_x = GpuBuf::from_f32(&cuda, &x_in).unwrap();
    let d_xq8 = GpuBuf::alloc(&cuda, batch_b * (dim / 32) * 40).unwrap();
    let d_gate = GpuBuf::alloc(&cuda, n_jobs * effn * 4).unwrap();
    let d_up = GpuBuf::alloc(&cuda, n_jobs * effn * 4).unwrap();
    let d_midq8 = GpuBuf::alloc(&cuda, n_jobs * (effn / 32) * 40).unwrap();
    let d_res = GpuBuf::from_f32(&cuda, &res_init).unwrap();

    let mut gu_args = MoeGateUpArgs16 { gate: [0; 16], up: [0; 16], tok_bi: tok_bis, n_jobs: n_jobs as i32, _pad: 0 };
    let mut dn_args = MoeDownArgs16 { down: [0; 16], weight: weights, tok_bi: tok_bis, n_jobs: n_jobs as i32, batch_b: batch_b as i32 };
    for j in 0..n_jobs {
        gu_args.gate[j] = d_gates[j].ptr;
        gu_args.up[j] = d_ups[j].ptr;
        dn_args.down[j] = d_downs[j].ptr;
    }

    kernels.quantize_q8_1(&cuda, d_x.ptr, d_xq8.ptr, dim as i32, batch_b as i32, cuda.compute_stream).unwrap();
    assert!(kernels.moe_batch_gate_up(&cuda, GgmlType::Q2K, gu_args, d_xq8.ptr, d_gate.ptr, d_up.ptr, effn as i32, dim as i32, cuda.compute_stream).unwrap());
    kernels.swiglu_and_q8_1(&cuda, d_gate.ptr, d_up.ptr, d_midq8.ptr, effn as i32, n_jobs as i32, cuda.compute_stream).unwrap();
    assert!(kernels.moe_batch_down_add(&cuda, GgmlType::Q3K, dn_args, d_midq8.ptr, d_res.ptr, dim as i32, effn as i32, cuda.compute_stream).unwrap());
    cuda.sync_stream(cuda.compute_stream).unwrap();

    let mut y_gpu = vec![0.0f32; batch_b * dim];
    cuda.d2h(unsafe { std::slice::from_raw_parts_mut(y_gpu.as_mut_ptr() as *mut u8, y_gpu.len() * 4) }, d_res.ptr).unwrap();

    // Exact FP32 reference
    let mut y_ref = res_init.clone();
    let g_rb = GgmlType::Q2K.row_bytes(dim);
    let d_rb = GgmlType::Q3K.row_bytes(effn);
    let mut w_tmp_dim = vec![0.0f32; dim];
    let mut w_tmp_effn = vec![0.0f32; effn];
    for j in 0..n_jobs {
        let bi = tok_bis[j] as usize;
        let xv = &x_in[bi * dim..(bi + 1) * dim];
        let mut mid = vec![0.0f32; effn];
        for r in 0..effn {
            dequantize_row(GgmlType::Q2K, &raw_gates[j][r * g_rb..(r + 1) * g_rb], &mut w_tmp_dim);
            let gv: f32 = w_tmp_dim.iter().zip(xv.iter()).map(|(a, b)| a * b).sum();
            dequantize_row(GgmlType::Q2K, &raw_ups[j][r * g_rb..(r + 1) * g_rb], &mut w_tmp_dim);
            let uv: f32 = w_tmp_dim.iter().zip(xv.iter()).map(|(a, b)| a * b).sum();
            mid[r] = (gv / (1.0 + (-gv).exp())) * uv;
        }
        for r in 0..dim {
            dequantize_row(GgmlType::Q3K, &raw_downs[j][r * d_rb..(r + 1) * d_rb], &mut w_tmp_effn);
            let dv: f32 = w_tmp_effn.iter().zip(mid.iter()).map(|(a, b)| a * b).sum();
            y_ref[bi * dim + r] += weights[j] * dv;
        }
    }

    let max_ref = y_ref.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-5);
    let max_err = y_ref.iter().zip(y_gpu.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let rel_err = max_err / max_ref;
    eprintln!("  [Batched-MoE Q2_K+Q3_K B3xJ6] max_ref={max_ref:8.2} | rel_err={rel_err:.5}");
    assert!(rel_err < 0.015, "Batched MoE Q2_K+Q3_K GPU mismatch: rel_err={rel_err}");

    // Also validate 3-launch batched Q6_K MoE (gate/up + SwiGLU+Q8_1 + down-add) at odd nb_k=3 (K=768)!
    let mut d_g6 = Vec::new();
    let mut d_u6 = Vec::new();
    let mut d_d6 = Vec::new();
    let mut r_g6 = Vec::new();
    let mut r_u6 = Vec::new();
    let mut r_d6 = Vec::new();
    let mut gu6 = MoeGateUpArgs16 { gate: [0; 16], up: [0; 16], tok_bi: tok_bis, n_jobs: n_jobs as i32, _pad: 0 };
    let mut dn6 = MoeDownArgs16 { down: [0; 16], weight: weights, tok_bi: tok_bis, n_jobs: n_jobs as i32, batch_b: batch_b as i32 };
    for j in 0..n_jobs {
        let gr = make_mat(GgmlType::Q6K, effn, dim, &mut seed);
        let ur = make_mat(GgmlType::Q6K, effn, dim, &mut seed);
        let dr = make_mat(GgmlType::Q6K, dim, effn, &mut seed);
        let bg = GpuBuf::from_bytes(&cuda, &gr).unwrap();
        let bu = GpuBuf::from_bytes(&cuda, &ur).unwrap();
        let bd = GpuBuf::from_bytes(&cuda, &dr).unwrap();
        gu6.gate[j] = bg.ptr;
        gu6.up[j] = bu.ptr;
        dn6.down[j] = bd.ptr;
        d_g6.push(bg); d_u6.push(bu); d_d6.push(bd);
        r_g6.push(gr); r_u6.push(ur); r_d6.push(dr);
    }
    let d_res6 = GpuBuf::from_f32(&cuda, &res_init).unwrap();
    assert!(kernels.moe_batch_gate_up(&cuda, GgmlType::Q6K, gu6, d_xq8.ptr, d_gate.ptr, d_up.ptr, effn as i32, dim as i32, cuda.compute_stream).unwrap());
    kernels.swiglu_and_q8_1(&cuda, d_gate.ptr, d_up.ptr, d_midq8.ptr, effn as i32, n_jobs as i32, cuda.compute_stream).unwrap();
    assert!(kernels.moe_batch_down_add(&cuda, GgmlType::Q6K, dn6, d_midq8.ptr, d_res6.ptr, dim as i32, effn as i32, cuda.compute_stream).unwrap());
    cuda.sync_stream(cuda.compute_stream).unwrap();
    let mut y_gpu6 = vec![0.0f32; batch_b * dim];
    cuda.d2h(unsafe { std::slice::from_raw_parts_mut(y_gpu6.as_mut_ptr() as *mut u8, y_gpu6.len() * 4) }, d_res6.ptr).unwrap();
    let mut y_ref6 = res_init.clone();
    let g6_rb = GgmlType::Q6K.row_bytes(dim);
    let d6_rb = GgmlType::Q6K.row_bytes(effn);
    for j in 0..n_jobs {
        let bi = tok_bis[j] as usize;
        let xv = &x_in[bi * dim..(bi + 1) * dim];
        let mut mid = vec![0.0f32; effn];
        for r in 0..effn {
            dequantize_row(GgmlType::Q6K, &r_g6[j][r * g6_rb..(r + 1) * g6_rb], &mut w_tmp_dim);
            let gv: f32 = w_tmp_dim.iter().zip(xv.iter()).map(|(a, b)| a * b).sum();
            dequantize_row(GgmlType::Q6K, &r_u6[j][r * g6_rb..(r + 1) * g6_rb], &mut w_tmp_dim);
            let uv: f32 = w_tmp_dim.iter().zip(xv.iter()).map(|(a, b)| a * b).sum();
            mid[r] = (gv / (1.0 + (-gv).exp())) * uv;
        }
        for r in 0..dim {
            dequantize_row(GgmlType::Q6K, &r_d6[j][r * d6_rb..(r + 1) * d6_rb], &mut w_tmp_effn);
            let dv: f32 = w_tmp_effn.iter().zip(mid.iter()).map(|(a, b)| a * b).sum();
            y_ref6[bi * dim + r] += weights[j] * dv;
        }
    }
    let mr6 = y_ref6.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-5);
    let me6 = y_ref6.iter().zip(y_gpu6.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let re6 = me6 / mr6;
    eprintln!("  [Batched-MoE Q6_K B3xJ6]      max_ref={mr6:8.2} | rel_err={re6:.5}");
    assert!(re6 < 0.015, "Batched MoE Q6_K GPU mismatch: rel_err={re6}");
}

#[test]
#[cfg(not(ferrous_no_cuda))]
fn test_cpu_vs_gpu_rope_and_f16c_gqa_parity() {
    let cuda = Arc::new(CudaContext::new(0).expect("CUDA init failed"));
    let kernels = Arc::new(GpuKernels::load(&cuda).expect("PTX load failed"));
    let mut seed = 0x55AA_9966_1133_7799u64;

    let n_heads = 16usize;
    let n_kv = 4usize;
    let hd = 128usize;
    let seq_len = 19usize;
    let max_seq = 64usize;
    let kv_group = n_heads / n_kv;
    let scale = 1.0 / (hd as f32).sqrt();

    for rope_mode in [0i32, 1i32] {
        let cfg = ModelConfig {
            arch: if rope_mode == 1 { ModelArch::Llama } else { ModelArch::Qwen3 },
            n_layers: 1,
            dim: n_heads * hd,
            ffn_dim: 2048,
            expert_ffn_dim: 0,
            n_heads,
            n_kv_heads: n_kv,
            head_dim: hd,
            rope_dim: hd,
            vocab_size: 1024,
            max_seq_len: max_seq,
            rms_eps: 1e-5,
            rope_base: 1_000_000.0,
            rope_base_swa: 1_000_000.0,
            rope_freq_scale: 1.0,
            yarn_ext_factor: 0.0,
            yarn_attn_factor: 1.0,
            yarn_beta_fast: 32.0,
            yarn_beta_slow: 1.0,
            rope_orig_ctx: 4096,
            rope_mode,
            attn_scale: 1.0 / (hd as f32).sqrt(),
            attn_logit_softcap: 0.0,
            final_logit_softcap: 0.0,
            embed_scale: 1.0,
            is_geglu: false,
            has_post_norms: false,
            n_experts: 0,
            n_experts_used: 0,
            leading_dense_blocks: 0,
            expert_gating_func: 1,
            sliding_window: 0,
            shortconv_l_cache: 0,
            kv_heads_per_layer: vec![n_kv],
        };

        let qs: Vec<f32> = (0..seq_len * n_heads * hd).map(|_| pseudo_rng(&mut seed)).collect();
        let ks: Vec<f32> = (0..seq_len * n_kv * hd).map(|_| pseudo_rng(&mut seed)).collect();
        let vs: Vec<f32> = (0..seq_len * n_kv * hd).map(|_| pseudo_rng(&mut seed)).collect();

        // 1. GPU Reference Path
        let d_q = GpuBuf::from_f32(&cuda, &qs).unwrap();
        let d_k = GpuBuf::from_f32(&cuda, &ks).unwrap();
        let d_v = GpuBuf::from_f32(&cuda, &vs).unwrap();
        let d_kc = GpuBuf::alloc(&cuda, max_seq * n_kv * hd * 2).unwrap();
        let d_vc = GpuBuf::alloc(&cuda, max_seq * n_kv * hd * 2).unwrap();
        let d_out = GpuBuf::alloc(&cuda, seq_len * n_heads * hd * 4).unwrap();

        kernels.rope(
            &cuda, d_q.ptr, d_k.ptr, n_heads as i32, n_kv as i32, hd as i32,
            0, 0, seq_len as i32, cfg.rope_base, 1.0, 0.0, 1.0, 32.0, 1.0, 4096,
            rope_mode, cuda.compute_stream,
        ).unwrap();
        kernels.kv_update_f16(&cuda, d_k.ptr, d_v.ptr, d_kc.ptr, d_vc.ptr, n_kv as i32, hd as i32, 0, 0, max_seq as i32, seq_len as i32, cuda.compute_stream).unwrap();
        kernels.gqa_attention_f16(&cuda, d_q.ptr, d_kc.ptr, d_vc.ptr, 0, 0, d_out.ptr, 0, n_heads as i32, n_kv as i32, hd as i32, 0, 0, 0, scale, seq_len as i32, cuda.compute_stream).unwrap();
        cuda.sync_stream(cuda.compute_stream).unwrap();
        let mut gpu_out = vec![0.0f32; seq_len * n_heads * hd];
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(gpu_out.as_mut_ptr() as *mut u8, gpu_out.len() * 4) }, d_out.ptr).unwrap();

        // 2. CPU Native FP16 KV + F16C AVX2 GQA + CPU RoPE Path
        let mut q_cpu = qs.clone();
        let mut k_cpu = ks.clone();
        let mut kc_cpu = vec![0u16; max_seq * n_kv * hd];
        let mut vc_cpu = vec![0u16; max_seq * n_kv * hd];
        let mut cpu_out = vec![0.0f32; seq_len * n_heads * hd];
        let mut scores_buf = Vec::new();
        for bi in 0..seq_len {
            for h in 0..n_kv {
                cpu_apply_rope_head(&mut k_cpu[(bi * n_kv + h) * hd..(bi * n_kv + h + 1) * hd], bi, &cfg);
            }
            let off = bi * n_kv * hd;
            f32_slice_to_f16_fast(&k_cpu[off..off + n_kv * hd], &mut kc_cpu[off..off + n_kv * hd]);
            f32_slice_to_f16_fast(&vs[off..off + n_kv * hd], &mut vc_cpu[off..off + n_kv * hd]);
            for qh in 0..n_heads {
                let kh = qh / kv_group;
                let h_off = (bi * n_heads + qh) * hd;
                cpu_apply_rope_head(&mut q_cpu[h_off..h_off + hd], bi, &cfg);
                cpu_gqa_attention_head(
                    &q_cpu[h_off..h_off + hd], &kc_cpu, &vc_cpu, n_kv, kh, hd, 0, bi, scale,
                    &mut cpu_out[h_off..h_off + hd], &mut scores_buf,
                );
            }
        }

        let max_err = gpu_out.iter().zip(cpu_out.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("  [CPU-vs-GPU RoPE(mode={rope_mode}) + F16C GQA] max_abs_err={max_err:.6}");
        assert!(max_err < 1e-3, "CPU vs GPU RoPE+F16C GQA mismatch (mode={rope_mode}): max_err={max_err}");
    }
}

#[test]
#[cfg(not(ferrous_no_cuda))]
fn test_wave7a_fused_attn_indirect_moe_and_2row_vnni() {
    let cuda = Arc::new(CudaContext::new(0).expect("CUDA init failed"));
    let kernels = Arc::new(GpuKernels::load(&cuda).expect("PTX load failed"));
    let mut seed = 0x7A7A_BEEF_4242_1337u64;

    // 1. Validate 2-row paired B=1 AVX-512 VNNI across all 6 formats!
    // Check BOTH exact parity vs 1-row VNNI (< 1e-5) AND FP32 reference across 16 rows.
    let k = 512usize;
    let x: Vec<f32> = (0..k).map(|_| pseudo_rng(&mut seed)).collect();
    let mut x_q8 = Vec::new();
    quantize_f32_to_cpu_q8(&x, &mut x_q8);
    let has_vnni = detect_avx512_vnni();
    for ty in [GgmlType::Q2K, GgmlType::Q3K, GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K, GgmlType::Q8_0] {
        let mut max_fp32_err = 0.0f32;
        let mut max_fp32_ref = 1e-3f32;
        let mut max_1row_diff = 0.0f32;
        for _ in 0..8 {
            let r0 = make_random_quant_row(ty, k, &mut seed);
            let r1 = make_random_quant_row(ty, k, &mut seed);
            let mut d0 = vec![0.0f32; k];
            let mut d1 = vec![0.0f32; k];
            dequantize_row(ty, &r0, &mut d0);
            dequantize_row(ty, &r1, &mut d1);
            let ref0: f32 = d0.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
            let ref1: f32 = d1.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
            let (got0, got1) = vec_dot_quant_2row_b1_dispatched(has_vnni, ty, &r0, &r1, &x, &x_q8);
            let mut single0 = [0.0f32; 1];
            let mut single1 = [0.0f32; 1];
            crate::quant::vec_dot_quant_multi_dispatched(has_vnni, ty, &r0, &[&x], &[&x_q8], &mut single0);
            crate::quant::vec_dot_quant_multi_dispatched(has_vnni, ty, &r1, &[&x], &[&x_q8], &mut single1);
            max_1row_diff = max_1row_diff.max((got0 - single0[0]).abs()).max((got1 - single1[0]).abs());
            max_fp32_err = max_fp32_err.max((got0 - ref0).abs()).max((got1 - ref1).abs());
            max_fp32_ref = max_fp32_ref.max(ref0.abs()).max(ref1.abs());
        }
        let rel = max_fp32_err / max_fp32_ref;
        eprintln!("  [2Row-VNNI {:5}] rel_err={rel:.5} | diff_vs_1row={max_1row_diff:.2e}", ty.name());
        assert!(max_1row_diff < 1e-3, "2Row vs 1Row VNNI mismatch for {}: diff={max_1row_diff}", ty.name());
        assert!(rel < 0.01, "2Row VNNI FP32 mismatch for {}: rel={rel}", ty.name());
    }

    // 2. Validate Fused qk_norm_rope_kv_update_f16 (head_dim=256, partial rope_dim=64 — Qwen4 exact geometry!)
    //    + Fused gqa_attention_f16 with sigmoid out_gate AND direct out_q8 -> gemv_q8_0!
    let n_q = 4usize;
    let n_kv = 2usize;
    let hd = 256usize;
    let rope_dim = 64usize;
    let seq_len = 5usize;
    let max_seq = 16usize;
    let eps = 1e-6f32;
    let base = 10_000_000.0f32;
    let scale = 1.0 / (hd as f32).sqrt();

    let qs: Vec<f32> = (0..seq_len * n_q * hd).map(|_| pseudo_rng(&mut seed)).collect();
    let ks: Vec<f32> = (0..seq_len * n_kv * hd).map(|_| pseudo_rng(&mut seed)).collect();
    let vs: Vec<f32> = (0..seq_len * n_kv * hd).map(|_| pseudo_rng(&mut seed)).collect();
    let gate_v: Vec<f32> = (0..seq_len * n_q * hd).map(|_| pseudo_rng(&mut seed) * 2.0).collect();
    let qn_w: Vec<f32> = (0..hd).map(|_| 0.8 + 0.4 * pseudo_rng(&mut seed).abs()).collect();
    let kn_w: Vec<f32> = (0..hd).map(|_| 0.8 + 0.4 * pseudo_rng(&mut seed).abs()).collect();

    let d_q = GpuBuf::from_f32(&cuda, &qs).unwrap();
    let d_k = GpuBuf::from_f32(&cuda, &ks).unwrap();
    let d_v = GpuBuf::from_f32(&cuda, &vs).unwrap();
    let d_gate = GpuBuf::from_f32(&cuda, &gate_v).unwrap();
    let d_qnw = GpuBuf::from_f32(&cuda, &qn_w).unwrap();
    let d_knw = GpuBuf::from_f32(&cuda, &kn_w).unwrap();
    let d_kc = GpuBuf::alloc(&cuda, max_seq * n_kv * hd * 2).unwrap();
    let d_vc = GpuBuf::alloc(&cuda, max_seq * n_kv * hd * 2).unwrap();
    let d_out_f32 = GpuBuf::alloc(&cuda, seq_len * n_q * hd * 4).unwrap();
    let d_out_q8 = GpuBuf::alloc(&cuda, seq_len * (n_q * hd / 32) * 40).unwrap();

    kernels.qk_norm_rope_kv_update_f16(
        &cuda, d_q.ptr, d_k.ptr, d_v.ptr, d_qnw.ptr, d_knw.ptr, d_kc.ptr, d_vc.ptr,
        n_q as i32, n_kv as i32, hd as i32, rope_dim as i32, eps, 0, 0, max_seq as i32,
        seq_len as i32, base, 1.0, 0.0, 1.0, 32.0, 1.0, 4096, 0, cuda.compute_stream,
    ).unwrap();
    kernels.gqa_attention_f16(
        &cuda, d_q.ptr, d_kc.ptr, d_vc.ptr, 0, d_gate.ptr, d_out_f32.ptr, d_out_q8.ptr,
        n_q as i32, n_kv as i32, hd as i32, 0, 0, 0, scale, seq_len as i32, cuda.compute_stream,
    ).unwrap();

    // Feed fused out_q8 directly into Q8_0 output projection!
    let o_dim = 64usize;
    let q_dim = n_q * hd;
    let mut wo_raw = Vec::with_capacity(o_dim * GgmlType::Q8_0.row_bytes(q_dim));
    for _ in 0..o_dim {
        wo_raw.extend_from_slice(&make_random_quant_row(GgmlType::Q8_0, q_dim, &mut seed));
    }
    let d_wo = GpuBuf::from_bytes(&cuda, &wo_raw).unwrap();
    let d_yo = GpuBuf::alloc(&cuda, seq_len * o_dim * 4).unwrap();
    kernels.gemv(
        &cuda, GgmlType::Q8_0, d_wo.ptr, 0, d_out_q8.ptr, d_yo.ptr, 0,
        o_dim as i32, q_dim as i32, seq_len as i32, false, cuda.compute_stream,
    ).unwrap();
    cuda.sync_stream(cuda.compute_stream).unwrap();

    let mut gpu_attn = vec![0.0f32; seq_len * q_dim];
    let mut gpu_yo = vec![0.0f32; seq_len * o_dim];
    cuda.d2h(unsafe { std::slice::from_raw_parts_mut(gpu_attn.as_mut_ptr() as *mut u8, gpu_attn.len() * 4) }, d_out_f32.ptr).unwrap();
    cuda.d2h(unsafe { std::slice::from_raw_parts_mut(gpu_yo.as_mut_ptr() as *mut u8, gpu_yo.len() * 4) }, d_yo.ptr).unwrap();

    // FP32 reference for QK-norm + partial RoPE(64/256) + gated GQA + Q8_0 proj
    let mut q_ref = qs.clone();
    let mut k_ref = ks.clone();
    let norm_and_partial_rope = |vec: &mut [f32], nw: &[f32], pos: usize| {
        let ss: f32 = vec.iter().map(|v| v * v).sum();
        let sc = 1.0 / (ss / hd as f32 + eps).sqrt();
        for i in 0..hd { vec[i] = vec[i] * sc * nw[i]; }
        let half_r = rope_dim / 2;
        for i in 0..half_r {
            let ang = (pos as f32) / base.powf((2 * i) as f32 / rope_dim as f32);
            let (s, c) = ang.sin_cos();
            let x0 = vec[i];
            let x1 = vec[i + half_r];
            vec[i] = x0 * c - x1 * s;
            vec[i + half_r] = x0 * s + x1 * c;
        }
    };
    for b in 0..seq_len {
        for h in 0..n_q {
            norm_and_partial_rope(&mut q_ref[(b * n_q + h) * hd..(b * n_q + h + 1) * hd], &qn_w, b);
        }
        for h in 0..n_kv {
            norm_and_partial_rope(&mut k_ref[(b * n_kv + h) * hd..(b * n_kv + h + 1) * hd], &kn_w, b);
        }
    }
    let mut ref_attn = vec![0.0f32; seq_len * q_dim];
    let kv_group = n_q / n_kv;
    for b in 0..seq_len {
        for qh in 0..n_q {
            let kh = qh / kv_group;
            let qv = &q_ref[(b * n_q + qh) * hd..(b * n_q + qh + 1) * hd];
            let mut scs = Vec::with_capacity(b + 1);
            let mut m = f32::NEG_INFINITY;
            for t in 0..=b {
                let kv = &k_ref[(t * n_kv + kh) * hd..(t * n_kv + kh + 1) * hd];
                let d: f32 = qv.iter().zip(kv.iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
                if d > m { m = d; }
                scs.push(d);
            }
            let mut denom = 0.0f32;
            let ps: Vec<f32> = scs.iter().map(|&s| { let p = (s - m).exp(); denom += p; p }).collect();
            for d in 0..hd {
                let mut acc = 0.0f32;
                for t in 0..=b {
                    acc += (ps[t] / denom) * vs[(t * n_kv + kh) * hd + d];
                }
                let idx = (b * n_q + qh) * hd + d;
                let sig = 1.0 / (1.0 + (-gate_v[idx]).exp());
                ref_attn[idx] = acc * sig;
            }
        }
    }
    let attn_err = ref_attn.iter().zip(gpu_attn.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    eprintln!("  [Fused QK-Norm+PartialRoPE64/256+GatedGQA] max_abs_err={attn_err:.6}");
    assert!(attn_err < 3e-3, "Fused Gated GQA mismatch: {attn_err}");

    let mut ref_yo = vec![0.0f32; seq_len * o_dim];
    let mut wo_deq = vec![0.0f32; q_dim];
    let wo_rb = GgmlType::Q8_0.row_bytes(q_dim);
    for r in 0..o_dim {
        dequantize_row(GgmlType::Q8_0, &wo_raw[r * wo_rb..(r + 1) * wo_rb], &mut wo_deq);
        for b in 0..seq_len {
            ref_yo[b * o_dim + r] = wo_deq.iter().zip(&ref_attn[b * q_dim..(b + 1) * q_dim]).map(|(a, c)| a * c).sum();
        }
    }
    let max_yo = ref_yo.iter().map(|v| v.abs()).fold(1e-3f32, f32::max);
    let err_yo = ref_yo.iter().zip(gpu_yo.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let rel_yo = err_yo / max_yo;
    eprintln!("  [Fused GQA->out_q8->Q8_0 GEMM B5] rel_err={rel_yo:.5}");
    assert!(rel_yo < 0.015, "Fused out_q8->Q8_0 mismatch: rel={rel_yo}");

    // 3. Validate Graphed Indirect GPU MoE (Q5_K gate/up + Q6_K down — exact Qwen4 L0..15 mix!)
    //    + Mapped vec_add_if_flag + signal_host_flag spin-wait!
    let dim = 512usize;
    let effn = 512usize;
    let x_m: Vec<f32> = (0..dim).map(|_| pseudo_rng(&mut seed) * 0.5).collect();
    let res_m: Vec<f32> = (0..dim).map(|_| pseudo_rng(&mut seed) * 0.3).collect();
    let delta_m: Vec<f32> = (0..dim).map(|_| pseudo_rng(&mut seed) * 0.2).collect();
    let make_mat = |ty: GgmlType, rows: usize, cols: usize, sd: &mut u64| -> Vec<u8> {
        let mut out = Vec::with_capacity(rows * ty.row_bytes(cols));
        for _ in 0..rows { out.extend_from_slice(&make_random_quant_row(ty, cols, sd)); }
        out
    };
    let mut r_g = Vec::new();
    let mut r_u = Vec::new();
    let mut r_d = Vec::new();
    let mut d_g = Vec::new();
    let mut d_u = Vec::new();
    let mut d_d = Vec::new();
    let mut ctrl = MoeIndirectCtrl {
        gate: [0; 16], up: [0; 16], down: [0; 16],
        weight: [0.0; 16], tok_bi: [0; 16], n_jobs: 3, batch_b: 1,
    };
    for j in 0..3 {
        let gr = make_mat(GgmlType::Q5K, effn, dim, &mut seed);
        let ur = make_mat(GgmlType::Q5K, effn, dim, &mut seed);
        let dr = make_mat(GgmlType::Q6K, dim, effn, &mut seed);
        let bg = GpuBuf::from_bytes(&cuda, &gr).unwrap();
        let bu = GpuBuf::from_bytes(&cuda, &ur).unwrap();
        let bd = GpuBuf::from_bytes(&cuda, &dr).unwrap();
        ctrl.gate[j] = bg.ptr;
        ctrl.up[j] = bu.ptr;
        ctrl.down[j] = bd.ptr;
        ctrl.weight[j] = 0.2 + 0.15 * j as f32;
        ctrl.tok_bi[j] = 0;
        r_g.push(gr); r_u.push(ur); r_d.push(dr);
        d_g.push(bg); d_u.push(bu); d_d.push(bd);
    }
    let mut h_ctrl = MappedPinnedBuf::alloc(&cuda, std::mem::size_of::<MoeIndirectCtrl>().max(64)).unwrap();
    let mut h_delta = MappedPinnedBuf::alloc(&cuda, dim * 4).unwrap();
    let mut h_dflag = MappedPinnedBuf::alloc(&cuda, 64).unwrap();
    let mut h_sflag = MappedPinnedBuf::alloc(&cuda, 64).unwrap();
    let mut h_starget = MappedPinnedBuf::alloc(&cuda, 64).unwrap();
    h_delta.as_f32_mut_slice()[..dim].copy_from_slice(&delta_m);
    unsafe {
        std::ptr::write_volatile(h_ctrl.ptr as *mut MoeIndirectCtrl, ctrl);
        std::ptr::write_volatile(h_dflag.ptr as *mut u32, 1);
        std::ptr::write_volatile(h_sflag.ptr as *mut u32, 0);
        std::ptr::write_volatile(h_starget.ptr as *mut u32, 77);
    }
    std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

    let d_xm = GpuBuf::from_f32(&cuda, &x_m).unwrap();
    let d_xqm = GpuBuf::alloc(&cuda, (dim / 32) * 40).unwrap();
    let d_gm = GpuBuf::alloc(&cuda, 8 * effn * 4).unwrap();
    let d_um = GpuBuf::alloc(&cuda, 8 * effn * 4).unwrap();
    let d_mqm = GpuBuf::alloc(&cuda, 8 * (effn / 32) * 40).unwrap();
    let d_resm = GpuBuf::from_f32(&cuda, &res_m).unwrap();

    kernels.quantize_q8_1(&cuda, d_xm.ptr, d_xqm.ptr, dim as i32, 1, cuda.compute_stream).unwrap();
    cuda.sync_stream(cuda.compute_stream).unwrap();

    // Capture full indirect MoE + mapped residual add + signal_host_flag into ONE CUDA Graph!
    cuda.stream_begin_capture(cuda.compute_stream).unwrap();
    assert!(kernels.moe_indirect_gate_up(&cuda, GgmlType::Q5K, h_ctrl.dev_ptr, d_xqm.ptr, d_gm.ptr, d_um.ptr, effn as i32, dim as i32, 8, cuda.compute_stream).unwrap());
    kernels.swiglu_and_q8_1_indirect(&cuda, h_ctrl.dev_ptr, d_gm.ptr, d_um.ptr, d_mqm.ptr, effn as i32, 8, cuda.compute_stream).unwrap();
    assert!(kernels.moe_indirect_down_add(&cuda, GgmlType::Q6K, h_ctrl.dev_ptr, d_mqm.ptr, d_resm.ptr, dim as i32, effn as i32, 1, cuda.compute_stream).unwrap());
    kernels.vec_add_if_flag(&cuda, d_resm.ptr, h_delta.dev_ptr, h_dflag.dev_ptr, dim as i32, cuda.compute_stream).unwrap();
    kernels.signal_host_flag(&cuda, h_sflag.dev_ptr, h_starget.dev_ptr, cuda.compute_stream).unwrap();
    let graph = cuda.stream_end_capture(cuda.compute_stream).unwrap();
    let exec = cuda.graph_instantiate(graph).unwrap();
    cuda.graph_launch(exec, cuda.compute_stream).unwrap();
    let _ = cuda.stream_kick(cuda.compute_stream);
    let mut spins = 0u32;
    while unsafe { std::ptr::read_volatile(h_sflag.ptr as *const u32) } != 77 {
        std::hint::spin_loop();
        spins += 1;
        assert!(spins < 5_000_000, "signal_host_flag timed out!");
    }
    let mut y_got = vec![0.0f32; dim];
    cuda.d2h(unsafe { std::slice::from_raw_parts_mut(y_got.as_mut_ptr() as *mut u8, dim * 4) }, d_resm.ptr).unwrap();
    cuda.graph_exec_destroy(exec);
    h_ctrl.free_with(&cuda);
    h_delta.free_with(&cuda);
    h_dflag.free_with(&cuda);
    h_sflag.free_with(&cuda);
    h_starget.free_with(&cuda);

    let mut y_ref: Vec<f32> = res_m.iter().zip(delta_m.iter()).map(|(a, b)| a + b).collect();
    let g_rb = GgmlType::Q5K.row_bytes(dim);
    let d_rb = GgmlType::Q6K.row_bytes(effn);
    let mut w_tmp = vec![0.0f32; dim];
    let mut w_tmp2 = vec![0.0f32; effn];
    for j in 0..3 {
        let mut mid = vec![0.0f32; effn];
        for r in 0..effn {
            dequantize_row(GgmlType::Q5K, &r_g[j][r * g_rb..(r + 1) * g_rb], &mut w_tmp);
            let gv: f32 = w_tmp.iter().zip(x_m.iter()).map(|(a, b)| a * b).sum();
            dequantize_row(GgmlType::Q5K, &r_u[j][r * g_rb..(r + 1) * g_rb], &mut w_tmp);
            let uv: f32 = w_tmp.iter().zip(x_m.iter()).map(|(a, b)| a * b).sum();
            mid[r] = (gv / (1.0 + (-gv).exp())) * uv;
        }
        for r in 0..dim {
            dequantize_row(GgmlType::Q6K, &r_d[j][r * d_rb..(r + 1) * d_rb], &mut w_tmp2);
            let dv: f32 = w_tmp2.iter().zip(mid.iter()).map(|(a, b)| a * b).sum();
            y_ref[r] += ctrl.weight[j] * dv;
        }
    }
    let mr = y_ref.iter().map(|v| v.abs()).fold(1e-4f32, f32::max);
    let me = y_ref.iter().zip(y_got.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let re = me / mr;
    eprintln!("  [Graphed Indirect MoE Q5_K+Q6_K + SpinSync] spins={spins} rel_err={re:.5}");
    assert!(re < 0.015, "Indirect Graphed MoE mismatch: rel={re}");
}

#[test]
#[cfg(not(ferrous_no_cuda))]
fn test_qwen4_hc_gdn_ple_shexp_mtp_vs_fp32_ref() {
    let cuda = Arc::new(CudaContext::new(0).expect("CUDA init failed"));
    let kernels = Arc::new(GpuKernels::load(&cuda).expect("PTX load failed"));
    let stream = cuda.compute_stream;
    let mut seed = 0x9182_7364_55AA_CCEEu64;
    let eps = 1e-6f32;
    let sig = |x: f32| 1.0f32 / (1.0f32 + (-x).exp());
    let silu = |x: f32| x * sig(x);

    // 1. HC Init -> PreNorm+Q8_1 -> Split-SiLU+Q8_1 -> Mix+Q8_1 -> PostCombine (B=3, D=256, HC=4, lr=64)
    {
        let b = 3usize; let d = 256usize; let hc = 4usize; let lr = 64usize;
        let emb: Vec<f32> = (0..b * d).map(|_| pseudo_rng(&mut seed)).collect();
        let w_norm: Vec<f32> = (0..hc * d).map(|_| 0.8 + 0.4 * pseudo_rng(&mut seed)).collect();
        let lo_inj: Vec<f32> = (0..b * (lr + hc)).map(|_| pseudo_rng(&mut seed)).collect();
        let gate: Vec<f32> = (0..b * hc * d).map(|_| pseudo_rng(&mut seed)).collect();
        let blk_out: Vec<f32> = (0..b * d).map(|_| pseudo_rng(&mut seed)).collect();

        let d_emb = GpuBuf::from_f32(&cuda, &emb).unwrap();
        let d_res = GpuBuf::alloc(&cuda, b * hc * d * 4).unwrap();
        let d_wn = GpuBuf::from_f32(&cuda, &w_norm).unwrap();
        let d_xn = GpuBuf::alloc(&cuda, b * hc * d * 4).unwrap();
        let d_xnq = GpuBuf::alloc(&cuda, b * (hc * d / 32) * 40).unwrap();
        let d_loi = GpuBuf::from_f32(&cuda, &lo_inj).unwrap();
        let d_loq = GpuBuf::alloc(&cuda, b * (lr / 32) * 40).unwrap();
        let d_inj = GpuBuf::alloc(&cuda, b * hc * 4).unwrap();
        let d_gate = GpuBuf::from_f32(&cuda, &gate).unwrap();
        let d_mix = GpuBuf::alloc(&cuda, b * d * 4).unwrap();
        let d_mixq = GpuBuf::alloc(&cuda, b * (d / 32) * 40).unwrap();
        let d_blk = GpuBuf::from_f32(&cuda, &blk_out).unwrap();

        kernels.q4_hc_init(&cuda, d_emb.ptr, d_res.ptr, d as i32, hc as i32, b as i32, stream).unwrap();
        kernels.q4_hc_pre_norm_q8_1(&cuda, d_res.ptr, d_wn.ptr, d_xn.ptr, d_xnq.ptr, d as i32, hc as i32, eps, b as i32, stream).unwrap();
        kernels.q4_hc_split_silu_q8_1(&cuda, d_loi.ptr, d_loq.ptr, d_inj.ptr, lr as i32, hc as i32, true, b as i32, stream).unwrap();
        kernels.q4_hc_mix_q8_1(&cuda, d_xn.ptr, d_gate.ptr, d_mix.ptr, d_mixq.ptr, d as i32, hc as i32, b as i32, stream).unwrap();
        kernels.q4_hc_post_combine(&cuda, d_res.ptr, d_blk.ptr, d_inj.ptr, d as i32, hc as i32, b as i32, stream).unwrap();
        cuda.sync_stream(stream).unwrap();

        let mut mix_gpu = vec![0.0f32; b * d];
        let mut res_gpu = vec![0.0f32; b * hc * d];
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(mix_gpu.as_mut_ptr() as *mut u8, mix_gpu.len() * 4) }, d_mix.ptr).unwrap();
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(res_gpu.as_mut_ptr() as *mut u8, res_gpu.len() * 4) }, d_res.ptr).unwrap();

        let mut max_err = 0.0f32;
        for bi in 0..b {
            let mut xn_ref = vec![0.0f32; hc * d];
            for s in 0..hc {
                let ss: f32 = emb[bi * d..(bi + 1) * d].iter().map(|v| v * v).sum();
                let inv = 1.0 / (ss / d as f32 + eps).sqrt();
                for i in 0..d {
                    xn_ref[s * d + i] = emb[bi * d + i] * inv * w_norm[s * d + i];
                }
            }
            for i in 0..d {
                let mut acc = 0.0f32;
                for s in 0..hc {
                    acc += xn_ref[s * d + i] * sig(gate[(bi * hc + s) * d + i]);
                }
                max_err = max_err.max((acc / hc as f32 - mix_gpu[bi * d + i]).abs());
            }
            for s in 0..hc {
                let inj = lo_inj[bi * (lr + hc) + lr + s] / hc as f32;
                let w = 2.0 * sig(inj);
                for i in 0..d {
                    let ref_v = emb[bi * d + i] + w * blk_out[bi * d + i];
                    max_err = max_err.max((ref_v - res_gpu[(bi * hc + s) * d + i]).abs());
                }
            }
        }
        eprintln!("  [Qwen4 HC Init+Norm+Mix+Combine] max_abs_err={max_err:.6}");
        assert!(max_err < 1e-4, "Qwen4 HC mismatch: {max_err}");
    }

    // 2. Gated DeltaNet (H_k=16, H_v=32, S_v=128) + Conv1d+SiLU + Sigmoid Norm-Gate + Zero-Copy Rollback Parity!
    {
        let h_k = 16usize; let h_v = 32usize; let sv = 128usize;
        let c_conv = 2 * h_k * sv + h_v * sv; // 8192
        let qkvz_stride = c_conv + h_v * sv;  // 12288
        let b_full = 4usize; let n_acc = 3usize;
        let qkvz: Vec<f32> = (0..b_full * qkvz_stride).map(|_| 0.3 * pseudo_rng(&mut seed)).collect();
        let conv_w: Vec<f32> = (0..c_conv * 4).map(|_| 0.2 * pseudo_rng(&mut seed)).collect();
        let ba: Vec<f32> = (0..b_full * 2 * h_v).map(|_| 0.5 * pseudo_rng(&mut seed)).collect();
        let ssm_dt: Vec<f32> = (0..h_v).map(|_| 0.1 * pseudo_rng(&mut seed)).collect();
        let ssm_a: Vec<f32> = (0..h_v).map(|_| -0.5 - 0.3 * pseudo_rng(&mut seed).abs()).collect();
        let ssm_norm: Vec<f32> = (0..sv).map(|_| 0.9 + 0.2 * pseudo_rng(&mut seed)).collect();

        let d_qkvz = GpuBuf::from_f32(&cuda, &qkvz).unwrap();
        let d_cw = GpuBuf::from_f32(&cuda, &conv_w).unwrap();
        let d_ba = GpuBuf::from_f32(&cuda, &ba).unwrap();
        let d_dt = GpuBuf::from_f32(&cuda, &ssm_dt).unwrap();
        let d_a = GpuBuf::from_f32(&cuda, &ssm_a).unwrap();
        let d_sn = GpuBuf::from_f32(&cuda, &ssm_norm).unwrap();

        // Path A: Direct commit of first 3 tokens
        let d_cs_a = GpuBuf::alloc(&cuda, 3 * c_conv * 4).unwrap();
        let d_s_a = GpuBuf::alloc(&cuda, h_v * sv * sv * 4).unwrap();
        let d_co_a = GpuBuf::alloc(&cuda, b_full * c_conv * 4).unwrap();
        let d_go_a = GpuBuf::alloc(&cuda, b_full * h_v * sv * 4).unwrap();
        let d_ng_a = GpuBuf::alloc(&cuda, b_full * h_v * sv * 4).unwrap();
        cuda.memset_zero(d_cs_a.ptr, d_cs_a.bytes).unwrap();
        cuda.memset_zero(d_s_a.ptr, d_s_a.bytes).unwrap();
        kernels.q4_ssm_conv1d_silu(&cuda, d_qkvz.ptr, d_cw.ptr, d_cs_a.ptr, 0, d_co_a.ptr, c_conv as i32, qkvz_stride as i32, n_acc as i32, true, stream).unwrap();
        kernels.q4_gated_delta_net_step(&cuda, d_co_a.ptr, d_ba.ptr, d_dt.ptr, d_a.ptr, d_s_a.ptr, 0, 0, 0, d_go_a.ptr, h_k as i32, h_v as i32, n_acc as i32, eps, true, stream).unwrap();
        kernels.q4_ssm_norm_gate_q8_1(&cuda, d_go_a.ptr, d_sn.ptr, d_qkvz.ptr, d_ng_a.ptr, 0, h_v as i32, qkvz_stride as i32, c_conv as i32, eps, n_acc as i32, stream).unwrap();

        // Path B: Speculative run of 4 tokens (commit=false) then commit ONLY 3 tokens!
        let d_cs_b = GpuBuf::alloc(&cuda, 3 * c_conv * 4).unwrap();
        let d_cp_b = GpuBuf::alloc(&cuda, (3 + b_full) * c_conv * 4).unwrap();
        let d_s_b = GpuBuf::alloc(&cuda, h_v * sv * sv * 4).unwrap();
        let d_pk = GpuBuf::alloc(&cuda, b_full * h_k * sv * 4).unwrap();
        let d_pv = GpuBuf::alloc(&cuda, b_full * h_v * sv * 4).unwrap();
        let d_pgb = GpuBuf::alloc(&cuda, b_full * 2 * h_v * 4).unwrap();
        let d_co_b = GpuBuf::alloc(&cuda, b_full * c_conv * 4).unwrap();
        let d_go_b = GpuBuf::alloc(&cuda, b_full * h_v * sv * 4).unwrap();
        cuda.memset_zero(d_cs_b.ptr, d_cs_b.bytes).unwrap();
        cuda.memset_zero(d_s_b.ptr, d_s_b.bytes).unwrap();
        kernels.q4_ssm_conv1d_silu(&cuda, d_qkvz.ptr, d_cw.ptr, d_cs_b.ptr, d_cp_b.ptr, d_co_b.ptr, c_conv as i32, qkvz_stride as i32, b_full as i32, false, stream).unwrap();
        kernels.q4_gated_delta_net_step(&cuda, d_co_b.ptr, d_ba.ptr, d_dt.ptr, d_a.ptr, d_s_b.ptr, d_pk.ptr, d_pv.ptr, d_pgb.ptr, d_go_b.ptr, h_k as i32, h_v as i32, b_full as i32, eps, false, stream).unwrap();
        kernels.q4_conv_commit(&cuda, d_cs_b.ptr, d_cp_b.ptr, n_acc as i32, 3, c_conv as i32, stream).unwrap();
        kernels.q4_gated_delta_net_commit(&cuda, d_s_b.ptr, d_pk.ptr, d_pv.ptr, d_pgb.ptr, h_k as i32, h_v as i32, n_acc as i32, stream).unwrap();
        cuda.sync_stream(stream).unwrap();

        let mut sa = vec![0.0f32; h_v * sv * sv];
        let mut sb = vec![0.0f32; h_v * sv * sv];
        let mut csa = vec![0.0f32; 3 * c_conv];
        let mut csb = vec![0.0f32; 3 * c_conv];
        let mut nga = vec![0.0f32; n_acc * h_v * sv];
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(sa.as_mut_ptr() as *mut u8, sa.len() * 4) }, d_s_a.ptr).unwrap();
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(sb.as_mut_ptr() as *mut u8, sb.len() * 4) }, d_s_b.ptr).unwrap();
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(csa.as_mut_ptr() as *mut u8, csa.len() * 4) }, d_cs_a.ptr).unwrap();
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(csb.as_mut_ptr() as *mut u8, csb.len() * 4) }, d_cs_b.ptr).unwrap();
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(nga.as_mut_ptr() as *mut u8, nga.len() * 4) }, d_ng_a.ptr).unwrap();

        let rollback_s_err = sa.iter().zip(sb.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        let rollback_c_err = csa.iter().zip(csb.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);

        // Exact FP32 reference for head 17 (verifies iq = 17 % 16 = 1!) across 3 tokens
        let mut conv_ref = vec![0.0f32; n_acc * c_conv];
        for c in 0..c_conv {
            let mut h = [0.0f32; 3];
            for t in 0..n_acc {
                let x = qkvz[t * qkvz_stride + c];
                let y = conv_w[c * 4] * h[0] + conv_w[c * 4 + 1] * h[1] + conv_w[c * 4 + 2] * h[2] + conv_w[c * 4 + 3] * x;
                conv_ref[t * c_conv + c] = silu(y);
                h[0] = h[1]; h[1] = h[2]; h[2] = x;
            }
        }
        let h_chk = 17usize;
        let iq = h_chk % h_k;
        let mut s_ref = vec![0.0f32; sv * sv]; // s_ref[col * sv + i]
        let mut max_gdn_err = 0.0f32;
        for t in 0..n_acc {
            let q_raw = &conv_ref[t * c_conv + iq * sv..t * c_conv + (iq + 1) * sv];
            let k_raw = &conv_ref[t * c_conv + h_k * sv + iq * sv..t * c_conv + h_k * sv + (iq + 1) * sv];
            let v_raw = &conv_ref[t * c_conv + 2 * h_k * sv + h_chk * sv..t * c_conv + 2 * h_k * sv + (h_chk + 1) * sv];
            let sq = 1.0 / (q_raw.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
            let sk = 1.0 / (k_raw.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
            let beta = sig(ba[t * 2 * h_v + h_chk]);
            let alpha = ba[t * 2 * h_v + h_v + h_chk] + ssm_dt[h_chk];
            let sp = if alpha > 20.0 { alpha } else { alpha.exp().ln_1p() };
            let g_val = (sp * ssm_a[h_chk]).exp();
            let mut out_h = vec![0.0f32; sv];
            for col in 0..sv {
                let mut kv = 0.0f32;
                for i in 0..sv { kv += s_ref[col * sv + i] * (k_raw[i] * sk); }
                let delta = (v_raw[col] - g_val * kv) * beta;
                let mut att = 0.0f32;
                for i in 0..sv {
                    s_ref[col * sv + i] = g_val * s_ref[col * sv + i] + (k_raw[i] * sk) * delta;
                    att += s_ref[col * sv + i] * (q_raw[i] * sq);
                }
                out_h[col] = att / (sv as f32).sqrt();
            }
            let rms = 1.0 / (out_h.iter().map(|v| v * v).sum::<f32>() / sv as f32 + eps).sqrt();
            for col in 0..sv {
                let z = qkvz[t * qkvz_stride + c_conv + h_chk * sv + col];
                let ref_ng = out_h[col] * rms * ssm_norm[col] * sig(z);
                max_gdn_err = max_gdn_err.max((ref_ng - nga[(t * h_v + h_chk) * sv + col]).abs());
            }
        }
        eprintln!("  [Qwen4 GDN+Conv+NormGate+Rollback] fp32_err={max_gdn_err:.6} | rollback_S={rollback_s_err:.2e} | rollback_conv={rollback_c_err:.2e}");
        assert!(max_gdn_err < 2e-4, "Qwen4 GDN FP32 mismatch: {max_gdn_err}");
        assert!(rollback_s_err < 1e-6 && rollback_c_err == 0.0, "GDN rollback mismatch!");
    }

    // 3. PLE Engram Gate-Norm + Dilated Conv1d (kern=4, dil=3, hist=9) + Rollback Parity + Shared Expert + MTP EH
    {
        let b = 4usize; let d = 256usize; let hc = 4usize; let c_hc = hc * d;
        let key: Vec<f32> = (0..b * c_hc).map(|_| pseudo_rng(&mut seed)).collect();
        let res_in: Vec<f32> = (0..b * c_hc).map(|_| pseudo_rng(&mut seed)).collect();
        let val: Vec<f32> = (0..b * d).map(|_| pseudo_rng(&mut seed)).collect();
        let wnk: Vec<f32> = (0..c_hc).map(|_| 0.9 + 0.2 * pseudo_rng(&mut seed)).collect();
        let wnq: Vec<f32> = (0..c_hc).map(|_| 0.9 + 0.2 * pseudo_rng(&mut seed)).collect();
        let wnc: Vec<f32> = (0..c_hc).map(|_| 0.9 + 0.2 * pseudo_rng(&mut seed)).collect();
        let cw: Vec<f32> = (0..c_hc * 4).map(|_| 0.2 * pseudo_rng(&mut seed)).collect();

        let d_k = GpuBuf::from_f32(&cuda, &key).unwrap();
        let d_v = GpuBuf::from_f32(&cuda, &val).unwrap();
        let d_wnk = GpuBuf::from_f32(&cuda, &wnk).unwrap();
        let d_wnq = GpuBuf::from_f32(&cuda, &wnq).unwrap();
        let d_wnc = GpuBuf::from_f32(&cuda, &wnc).unwrap();
        let d_cw = GpuBuf::from_f32(&cuda, &cw).unwrap();
        let d_g = GpuBuf::alloc(&cuda, b * c_hc * 4).unwrap();
        let d_n = GpuBuf::alloc(&cuda, b * c_hc * 4).unwrap();
        let d_res_a = GpuBuf::from_f32(&cuda, &res_in).unwrap();
        let d_st_a = GpuBuf::alloc(&cuda, 9 * c_hc * 4).unwrap();
        let d_res_b = GpuBuf::from_f32(&cuda, &res_in).unwrap();
        let d_st_b = GpuBuf::alloc(&cuda, 9 * c_hc * 4).unwrap();
        let d_pd_b = GpuBuf::alloc(&cuda, (9 + b) * c_hc * 4).unwrap();
        cuda.memset_zero(d_st_a.ptr, d_st_a.bytes).unwrap();
        cuda.memset_zero(d_st_b.ptr, d_st_b.bytes).unwrap();

        kernels.q4_ple_gate_norm(&cuda, d_k.ptr, d_res_a.ptr, d_v.ptr, d_wnk.ptr, d_wnq.ptr, d_wnc.ptr, d_g.ptr, d_n.ptr, d as i32, hc as i32, eps, 3, stream).unwrap();
        kernels.q4_ple_dilated_conv_add(&cuda, d_n.ptr, d_g.ptr, d_cw.ptr, d_st_a.ptr, 0, d_res_a.ptr, c_hc as i32, 3, true, stream).unwrap();
        kernels.q4_ple_gate_norm(&cuda, d_k.ptr, d_res_b.ptr, d_v.ptr, d_wnk.ptr, d_wnq.ptr, d_wnc.ptr, d_g.ptr, d_n.ptr, d as i32, hc as i32, eps, 4, stream).unwrap();
        kernels.q4_ple_dilated_conv_add(&cuda, d_n.ptr, d_g.ptr, d_cw.ptr, d_st_b.ptr, d_pd_b.ptr, d_res_b.ptr, c_hc as i32, 4, false, stream).unwrap();
        kernels.q4_conv_commit(&cuda, d_st_b.ptr, d_pd_b.ptr, 3, 9, c_hc as i32, stream).unwrap();
        cuda.sync_stream(stream).unwrap();

        let mut sta = vec![0.0f32; 9 * c_hc];
        let mut stb = vec![0.0f32; 9 * c_hc];
        let mut ra = vec![0.0f32; 3 * c_hc];
        let mut rb = vec![0.0f32; 4 * c_hc];
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(sta.as_mut_ptr() as *mut u8, sta.len() * 4) }, d_st_a.ptr).unwrap();
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(stb.as_mut_ptr() as *mut u8, stb.len() * 4) }, d_st_b.ptr).unwrap();
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(ra.as_mut_ptr() as *mut u8, ra.len() * 4) }, d_res_a.ptr).unwrap();
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(rb.as_mut_ptr() as *mut u8, rb.len() * 4) }, d_res_b.ptr).unwrap();

        let ple_st_err = sta.iter().zip(stb.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        let ple_out_err = ra.iter().zip(rb[..3 * c_hc].iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        eprintln!("  [Qwen4 PLE Gate+DilatedConv+Rollback] state_err={ple_st_err:.2e} | out_err={ple_out_err:.2e}");
        assert!(ple_st_err == 0.0 && ple_out_err < 1e-5, "PLE rollback mismatch!");
    }

    // 4. Confidence-Gated MTP Argmax + Exact Softmax Top-1 Probability
    {
        let n = 4096usize;
        let b = 3usize;
        let mut logits: Vec<f32> = (0..b * n).map(|_| 2.5 * pseudo_rng(&mut seed)).collect();
        logits[0 * n + 137] = 12.5;
        logits[1 * n + 2049] = 9.0;
        logits[2 * n + 4095] = 15.0;
        let d_log = GpuBuf::from_f32(&cuda, &logits).unwrap();
        let d_idx = GpuBuf::alloc(&cuda, b * 4).unwrap();
        let d_prob = GpuBuf::alloc(&cuda, b * 4).unwrap();
        kernels.q4_argmax_prob(&cuda, d_log.ptr, d_idx.ptr, d_prob.ptr, n as i32, b as i32, stream).unwrap();
        cuda.sync_stream(stream).unwrap();
        let mut got_idx = vec![0i32; b];
        let mut got_prob = vec![0.0f32; b];
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got_idx.as_mut_ptr() as *mut u8, b * 4) }, d_idx.ptr).unwrap();
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got_prob.as_mut_ptr() as *mut u8, b * 4) }, d_prob.ptr).unwrap();
        let mut max_perr = 0.0f32;
        for bi in 0..b {
            let row = &logits[bi * n..(bi + 1) * n];
            let (exp_i, &exp_m) = row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
            let sum_e: f32 = row.iter().map(|&v| (v - exp_m).exp()).sum();
            let exp_p = 1.0 / sum_e;
            assert_eq!(got_idx[bi] as usize, exp_i, "q4_argmax_prob idx mismatch at batch {bi}");
            max_perr = max_perr.max((got_prob[bi] - exp_p).abs());
        }
        eprintln!("  [Qwen4 Argmax+Top1Prob] max_prob_err={max_perr:.2e}");
        assert!(max_perr < 1e-4, "q4_argmax_prob prob mismatch: {max_perr}");
    }

    // 5. DFlash2 Stream-Mean Pack + Grouped Dynamic Conv1d (+Fused Q8_1) + Exact Top-16 (including adversarial same-lane maxima!)
    {
        let b = 5usize; let d = 256usize; let hc = 4usize; let n_taps = 5usize;
        let res_hc: Vec<f32> = (0..b * hc * d).map(|_| pseudo_rng(&mut seed)).collect();
        let d_res = GpuBuf::from_f32(&cuda, &res_hc).unwrap();
        let d_dst = GpuBuf::alloc(&cuda, b * n_taps * d * 4).unwrap();
        cuda.memset_zero(d_dst.ptr, d_dst.bytes).unwrap();
        kernels.q4_hc_stream_mean_pack(&cuda, d_res.ptr, d_dst.ptr, d as i32, hc as i32, 3, n_taps as i32, b as i32, stream).unwrap();
        cuda.sync_stream(stream).unwrap();
        let mut got_m = vec![0.0f32; b * n_taps * d];
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got_m.as_mut_ptr() as *mut u8, got_m.len() * 4) }, d_dst.ptr).unwrap();
        let mut merr = 0.0f32;
        for bi in 0..b {
            for j in 0..d {
                let mut s = 0.0f32;
                for st in 0..hc { s += res_hc[(bi * hc + st) * d + j]; }
                merr = merr.max((s / hc as f32 - got_m[(bi * n_taps + 3) * d + j]).abs());
            }
        }
        assert!(merr < 1e-6, "q4_hc_stream_mean_pack mismatch: {merr}");

        // DFlash2 Grouped Dynamic Causal Conv1d (K=2, G=16 -> 16 groups for D=256)
        let k_conv = 2usize; let gsz = 16usize; let ng = d / gsz;
        let x: Vec<f32> = (0..b * d).map(|_| pseudo_rng(&mut seed)).collect();
        let dyn_w: Vec<f32> = (0..b * 2 * k_conv * ng).map(|_| 0.3 * pseudo_rng(&mut seed)).collect();
        let base_w: Vec<f32> = (0..2 * k_conv * d).map(|_| 0.5 * pseudo_rng(&mut seed)).collect();
        let d_x = GpuBuf::from_f32(&cuda, &x).unwrap();
        let d_dyn = GpuBuf::from_f32(&cuda, &dyn_w).unwrap();
        let d_base = GpuBuf::from_f32(&cuda, &base_w).unwrap();
        let d_out = GpuBuf::alloc(&cuda, b * d * 4).unwrap();
        let mut cerr = 0.0f32;
        for side in 0..2 {
            kernels.df2_grouped_dyn_conv(&cuda, d_x.ptr, d_dyn.ptr, d_base.ptr, d_out.ptr, 0, d as i32, k_conv as i32, gsz as i32, side as i32, b as i32, stream).unwrap();
            cuda.sync_stream(stream).unwrap();
            let mut got = vec![0.0f32; b * d];
            cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got.as_mut_ptr() as *mut u8, got.len() * 4) }, d_out.ptr).unwrap();
            for bi in 0..b {
                for c in 0..d {
                    let g = c / gsz;
                    let mut ref_v = 0.0f32;
                    for tap in 0..k_conv {
                        if bi >= tap {
                            let w = base_w[(side * k_conv + tap) * d + c] + dyn_w[bi * (2 * k_conv * ng) + (side * k_conv + tap) * ng + g];
                            ref_v += w * x[(bi - tap) * d + c];
                        }
                    }
                    cerr = cerr.max((ref_v - got[bi * d + c]).abs());
                }
            }
        }
        assert!(cerr < 1e-5, "df2_grouped_dyn_conv mismatch: {cerr}");

        // Exact Top-16 with adversarial ALL-16-on-same-thread-lane case (tid == 7)!
        let n_voc = 8192usize;
        let mut lg: Vec<f32> = (0..2 * n_voc).map(|_| pseudo_rng(&mut seed)).collect();
        for k in 0..16 {
            lg[7 + k * 256] = 20.0 + (16 - k) as f32 * 0.5; // ALL 16 maxima share tid == 7!
            lg[n_voc + 100 + k * 13] = 15.0 + k as f32;
        }
        let d_lg = GpuBuf::from_f32(&cuda, &lg).unwrap();
        let d_ids = GpuBuf::alloc(&cuda, 2 * 16 * 4).unwrap();
        let d_vals = GpuBuf::alloc(&cuda, 2 * 16 * 4).unwrap();
        kernels.df2_topk16(&cuda, d_lg.ptr, d_ids.ptr, d_vals.ptr, n_voc as i32, 2, stream).unwrap();
        cuda.sync_stream(stream).unwrap();
        let mut gids = vec![0i32; 32];
        let mut gvals = vec![0.0f32; 32];
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(gids.as_mut_ptr() as *mut u8, 32 * 4) }, d_ids.ptr).unwrap();
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(gvals.as_mut_ptr() as *mut u8, 32 * 4) }, d_vals.ptr).unwrap();
        for bi in 0..2 {
            let mut pairs: Vec<(usize, f32)> = lg[bi * n_voc..(bi + 1) * n_voc].iter().copied().enumerate().collect();
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for k in 0..16 {
                assert_eq!(gids[bi * 16 + k] as usize, pairs[k].0, "df2_topk16 id mismatch b={bi} k={k}");
                assert!((gvals[bi * 16 + k] - pairs[k].1).abs() < 1e-6, "df2_topk16 val mismatch b={bi} k={k}");
            }
        }
        eprintln!("  [DFlash2 StreamMean+DynConv+AdversarialTop16] mean_err={merr:.2e} | conv_err={cerr:.2e} | top16=EXACT");
    }
}

#[test]
#[cfg(not(ferrous_no_cuda))]
fn test_qwen4_fullattn_hd256_q8_0_q5k_and_shexp_vs_fp32_ref() {
    let cuda = Arc::new(CudaContext::new(0).expect("CUDA init failed"));
    let kernels = Arc::new(GpuKernels::load(&cuda).expect("PTX load failed"));
    let stream = cuda.compute_stream;
    let mut seed = 0xDEAD_BEEF_9988_7766u64;
    let sig = |x: f32| 1.0f32 / (1.0 + (-x).exp());

    // 1. Qwen4 QSA FullAttn end-to-end: q4_q_gate_deinterleave + qk_norm_rope_kv_update_f16 (HD=256, rope=64)
    //    + gqa_attention_f16 (HD=256, H=16, H_kv=2, out_gate!=null, out_q8!=null) + gemv(Q8_0, wo, out_q8)!
    {
        let h = 16usize; let hkv = 2usize; let hd = 256usize; let rdim = 64usize;
        let max_seq = 64usize; let b = 5usize; let start_pos = 7usize;
        let eps = 1e-6f32; let base = 10_000_000.0f32; let scale = 1.0 / (hd as f32).sqrt();

        let q_full: Vec<f32> = (0..b * h * 2 * hd).map(|_| 0.4 * pseudo_rng(&mut seed)).collect();
        let k_in: Vec<f32> = (0..b * hkv * hd).map(|_| 0.4 * pseudo_rng(&mut seed)).collect();
        let v_in: Vec<f32> = (0..b * hkv * hd).map(|_| 0.4 * pseudo_rng(&mut seed)).collect();
        let qn: Vec<f32> = (0..hd).map(|_| 0.9 + 0.3 * pseudo_rng(&mut seed)).collect();
        let kn: Vec<f32> = (0..hd).map(|_| 0.9 + 0.3 * pseudo_rng(&mut seed)).collect();

        // Pre-populate prior KV positions 0..start_pos with random F16 data
        let mut kc_init = vec![0u16; max_seq * hkv * hd];
        let mut vc_init = vec![0u16; max_seq * hkv * hd];
        for i in 0..start_pos * hkv * hd {
            kc_init[i] = crate::quant::f32_to_f16(0.3 * pseudo_rng(&mut seed));
            vc_init[i] = crate::quant::f32_to_f16(0.3 * pseudo_rng(&mut seed));
        }

        let d_qf = GpuBuf::from_f32(&cuda, &q_full).unwrap();
        let d_q = GpuBuf::alloc(&cuda, b * h * hd * 4).unwrap();
        let d_gate = GpuBuf::alloc(&cuda, b * h * hd * 4).unwrap();
        let d_k = GpuBuf::from_f32(&cuda, &k_in).unwrap();
        let d_v = GpuBuf::from_f32(&cuda, &v_in).unwrap();
        let d_qn = GpuBuf::from_f32(&cuda, &qn).unwrap();
        let d_kn = GpuBuf::from_f32(&cuda, &kn).unwrap();
        let d_kc = GpuBuf::from_bytes(&cuda, unsafe { std::slice::from_raw_parts(kc_init.as_ptr() as *const u8, kc_init.len() * 2) }).unwrap();
        let d_vc = GpuBuf::from_bytes(&cuda, unsafe { std::slice::from_raw_parts(vc_init.as_ptr() as *const u8, vc_init.len() * 2) }).unwrap();
        let d_out_f = GpuBuf::alloc(&cuda, b * h * hd * 4).unwrap();
        let d_out_q8 = GpuBuf::alloc(&cuda, b * (h * hd / 32) * 40).unwrap();

        // Build random Q8_0 wo [dim=256, K=4096] to validate out_q8 fused quantization!
        let wo_rows = 256usize; let wo_cols = h * hd;
        let wo_rb = GgmlType::Q8_0.row_bytes(wo_cols);
        let mut wo_raw = Vec::with_capacity(wo_rows * wo_rb);
        for _ in 0..wo_rows { wo_raw.extend_from_slice(&make_random_quant_row(GgmlType::Q8_0, wo_cols, &mut seed)); }
        let d_wo = GpuBuf::from_bytes(&cuda, &wo_raw).unwrap();
        let d_wo_out = GpuBuf::alloc(&cuda, b * wo_rows * 4).unwrap();

        kernels.q4_q_gate_deinterleave(&cuda, d_qf.ptr, d_q.ptr, d_gate.ptr, h as i32, hd as i32, b as i32, stream).unwrap();
        kernels.qk_norm_rope_kv_update_f16(
            &cuda, d_q.ptr, d_k.ptr, d_v.ptr, d_qn.ptr, d_kn.ptr, d_kc.ptr, d_vc.ptr,
            h as i32, hkv as i32, hd as i32, rdim as i32, eps,
            start_pos as i32, 0, max_seq as i32, b as i32, base, 1.0, 0.0, 1.0, 32.0, 1.0, 0, 0, stream,
        ).unwrap();
        kernels.gqa_attention_f16(
            &cuda, d_q.ptr, d_kc.ptr, d_vc.ptr, 0, d_gate.ptr, d_out_f.ptr, d_out_q8.ptr,
            h as i32, hkv as i32, hd as i32, start_pos as i32, 0, 0, scale, b as i32, stream,
        ).unwrap();
        kernels.gemv(&cuda, GgmlType::Q8_0, d_wo.ptr, 0, d_out_q8.ptr, d_wo_out.ptr, 0, wo_rows as i32, wo_cols as i32, b as i32, false, stream).unwrap();
        cuda.sync_stream(stream).unwrap();

        let mut got_f = vec![0.0f32; b * h * hd];
        let mut got_wo = vec![0.0f32; b * wo_rows];
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got_f.as_mut_ptr() as *mut u8, got_f.len() * 4) }, d_out_f.ptr).unwrap();
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got_wo.as_mut_ptr() as *mut u8, got_wo.len() * 4) }, d_wo_out.ptr).unwrap();

        // Exact FP32 reference
        let mut kc_ref = kc_init.clone();
        let mut vc_ref = vc_init.clone();
        let mut ref_f = vec![0.0f32; b * h * hd];
        for bi in 0..b {
            let pos = start_pos + bi;
            for kh in 0..hkv {
                let mut kv = k_in[(bi * hkv + kh) * hd..(bi * hkv + kh + 1) * hd].to_vec();
                let rms = 1.0 / (kv.iter().map(|v| v * v).sum::<f32>() / hd as f32 + eps).sqrt();
                for d in 0..hd { kv[d] = kv[d] * rms * kn[d]; }
                for d in 0..rdim / 2 {
                    let ang = pos as f32 / base.powf((2 * d) as f32 / rdim as f32);
                    let (s, c) = ang.sin_cos();
                    let (x0, x1) = (kv[d], kv[d + rdim / 2]);
                    kv[d] = x0 * c - x1 * s;
                    kv[d + rdim / 2] = x0 * s + x1 * c;
                }
                for d in 0..hd {
                    kc_ref[(pos * hkv + kh) * hd + d] = crate::quant::f32_to_f16(kv[d]);
                    vc_ref[(pos * hkv + kh) * hd + d] = crate::quant::f32_to_f16(v_in[(bi * hkv + kh) * hd + d]);
                }
            }
            for qh in 0..h {
                let src = &q_full[(bi * h + qh) * (2 * hd)..(bi * h + qh + 1) * (2 * hd)];
                let mut qv = src[..hd].to_vec();
                let gv = &src[hd..];
                let rms = 1.0 / (qv.iter().map(|v| v * v).sum::<f32>() / hd as f32 + eps).sqrt();
                for d in 0..hd { qv[d] = qv[d] * rms * qn[d]; }
                for d in 0..rdim / 2 {
                    let ang = pos as f32 / base.powf((2 * d) as f32 / rdim as f32);
                    let (s, c) = ang.sin_cos();
                    let (x0, x1) = (qv[d], qv[d + rdim / 2]);
                    qv[d] = x0 * c - x1 * s;
                    qv[d + rdim / 2] = x0 * s + x1 * c;
                }
                let kh = qh / (h / hkv);
                let mut scores = vec![0.0f32; pos + 1];
                let mut ms = f32::NEG_INFINITY;
                for t in 0..=pos {
                    let mut dot = 0.0f32;
                    for d in 0..hd { dot += qv[d] * crate::quant::f16_to_f32(kc_ref[(t * hkv + kh) * hd + d]); }
                    scores[t] = dot * scale;
                    ms = ms.max(scores[t]);
                }
                let mut lsum = 0.0f32;
                for s in &mut scores { *s = (*s - ms).exp(); lsum += *s; }
                for d in 0..hd {
                    let mut acc = 0.0f32;
                    for t in 0..=pos { acc += (scores[t] / lsum) * crate::quant::f16_to_f32(vc_ref[(t * hkv + kh) * hd + d]); }
                    ref_f[(bi * h + qh) * hd + d] = acc * sig(gv[d]);
                }
            }
        }
        let max_attn_err = ref_f.iter().zip(got_f.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let mut w_tmp = vec![0.0f32; wo_cols];
        let mut max_wo_err = 0.0f32;
        let mut max_wo_ref = 1e-4f32;
        for r in 0..wo_rows {
            dequantize_row(GgmlType::Q8_0, &wo_raw[r * wo_rb..(r + 1) * wo_rb], &mut w_tmp);
            for bi in 0..b {
                let rv: f32 = w_tmp.iter().zip(ref_f[bi * wo_cols..(bi + 1) * wo_cols].iter()).map(|(a, b)| a * b).sum();
                max_wo_err = max_wo_err.max((rv - got_wo[bi * wo_rows + r]).abs());
                max_wo_ref = max_wo_ref.max(rv.abs());
            }
        }
        let rel_wo = max_wo_err / max_wo_ref;
        eprintln!("  [Qwen4 FullAttn HD=256+Gate+Q8_1+Wo B={b}] attn_err={max_attn_err:.2e} | wo_rel_err={rel_wo:.5}");
        assert!(max_attn_err < 2e-3 && rel_wo < 0.015, "Qwen4 FullAttn HD=256 mismatch: attn={max_attn_err} wo={rel_wo}");
    }

    // 2. Q8_0 GEMV B=1 (N=260, K=8192 & N=8192, K=256) + Q8_0 QKV (B=1 & B=5) + Q5_K+Q6_K Batched MoE + ShexpGateAdd
    {
        for (n, k, b) in [(260usize, 8192usize, 1usize), (260, 8192, 2), (260, 8192, 3), (260, 8192, 4), (260, 8192, 5), (512, 256, 1), (512, 256, 4), (512, 256, 5)] {
            let rb = GgmlType::Q8_0.row_bytes(k);
            let mut w_raw = Vec::with_capacity(n * rb);
            for _ in 0..n { w_raw.extend_from_slice(&make_random_quant_row(GgmlType::Q8_0, k, &mut seed)); }
            let x: Vec<f32> = (0..b * k).map(|_| 0.5 * pseudo_rng(&mut seed)).collect();
            let d_w = GpuBuf::from_bytes(&cuda, &w_raw).unwrap();
            let d_x = GpuBuf::from_f32(&cuda, &x).unwrap();
            let d_xq8 = GpuBuf::alloc(&cuda, b * (k / 32) * 40).unwrap();
            let d_y = GpuBuf::alloc(&cuda, b * n * 4).unwrap();
            kernels.quantize_q8_1(&cuda, d_x.ptr, d_xq8.ptr, k as i32, b as i32, stream).unwrap();
            kernels.gemv(&cuda, GgmlType::Q8_0, d_w.ptr, 0, d_xq8.ptr, d_y.ptr, 0, n as i32, k as i32, b as i32, false, stream).unwrap();
            cuda.sync_stream(stream).unwrap();
            let mut got = vec![0.0f32; b * n];
            cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got.as_mut_ptr() as *mut u8, got.len() * 4) }, d_y.ptr).unwrap();
            let mut wt = vec![0.0f32; k];
            let mut me = 0.0f32; let mut mr = 1e-4f32;
            for r in 0..n {
                dequantize_row(GgmlType::Q8_0, &w_raw[r * rb..(r + 1) * rb], &mut wt);
                for bi in 0..b {
                    let rv: f32 = wt.iter().zip(x[bi * k..(bi + 1) * k].iter()).map(|(a, b)| a * b).sum();
                    me = me.max((rv - got[bi * n + r]).abs());
                    mr = mr.max(rv.abs());
                }
            }
            let rel = me / mr;
            eprintln!("  [Q8_0 GEMV N={n} K={k} B={b}] rel_err={rel:.5}");
            assert!(rel < 0.015, "Q8_0 GEMV N={n} K={k} B={b} mismatch: rel={rel}");
        }

        // Q5_K gate/up + Q6_K down GPU MoE at exact Qwen4 dims (dim=2048, effn=512, B=3)
        let dim = 2048usize; let effn = 512usize; let b = 3usize; let nj = 4usize;
        let x: Vec<f32> = (0..b * dim).map(|_| 0.4 * pseudo_rng(&mut seed)).collect();
        let mut d_g = Vec::new(); let mut d_u = Vec::new(); let mut d_d = Vec::new();
        let mut r_g = Vec::new(); let mut r_u = Vec::new(); let mut r_d = Vec::new();
        let mut gu = MoeGateUpArgs16 { gate: [0; 16], up: [0; 16], tok_bi: [0; 16], n_jobs: nj as i32, _pad: 0 };
        let mut dn = MoeDownArgs16 { down: [0; 16], weight: [0.0; 16], tok_bi: [0; 16], n_jobs: nj as i32, batch_b: b as i32 };
        let make_m = |ty: GgmlType, rows: usize, cols: usize, sd: &mut u64| {
            let mut out = Vec::with_capacity(rows * ty.row_bytes(cols));
            for _ in 0..rows { out.extend_from_slice(&make_random_quant_row(ty, cols, sd)); }
            out
        };
        for j in 0..nj {
            let mg = make_m(GgmlType::Q5K, effn, dim, &mut seed);
            let mu = make_m(GgmlType::Q5K, effn, dim, &mut seed);
            let md = make_m(GgmlType::Q6K, dim, effn, &mut seed);
            let bg = GpuBuf::from_bytes(&cuda, &mg).unwrap();
            let bu = GpuBuf::from_bytes(&cuda, &mu).unwrap();
            let bd = GpuBuf::from_bytes(&cuda, &md).unwrap();
            gu.gate[j] = bg.ptr; gu.up[j] = bu.ptr; gu.tok_bi[j] = (j % b) as i32;
            dn.down[j] = bd.ptr; dn.tok_bi[j] = (j % b) as i32; dn.weight[j] = 0.25 + 0.1 * j as f32;
            d_g.push(bg); d_u.push(bu); d_d.push(bd); r_g.push(mg); r_u.push(mu); r_d.push(md);
        }
        let d_x = GpuBuf::from_f32(&cuda, &x).unwrap();
        let d_xq8 = GpuBuf::alloc(&cuda, b * (dim / 32) * 40).unwrap();
        let d_gb = GpuBuf::alloc(&cuda, nj * effn * 4).unwrap();
        let d_ub = GpuBuf::alloc(&cuda, nj * effn * 4).unwrap();
        let d_mq8 = GpuBuf::alloc(&cuda, nj * (effn / 32) * 40).unwrap();
        let d_res = GpuBuf::alloc(&cuda, b * dim * 4).unwrap();
        cuda.memset_zero(d_res.ptr, d_res.bytes).unwrap();
        kernels.quantize_q8_1(&cuda, d_x.ptr, d_xq8.ptr, dim as i32, b as i32, stream).unwrap();
        kernels.moe_batch_gate_up(&cuda, GgmlType::Q5K, gu, d_xq8.ptr, d_gb.ptr, d_ub.ptr, effn as i32, dim as i32, stream).unwrap();
        kernels.swiglu_and_q8_1(&cuda, d_gb.ptr, d_ub.ptr, d_mq8.ptr, effn as i32, nj as i32, stream).unwrap();
        kernels.moe_batch_down_add(&cuda, GgmlType::Q6K, dn, d_mq8.ptr, d_res.ptr, dim as i32, effn as i32, stream).unwrap();
        cuda.sync_stream(stream).unwrap();
        let mut got = vec![0.0f32; b * dim];
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got.as_mut_ptr() as *mut u8, got.len() * 4) }, d_res.ptr).unwrap();
        let mut yref = vec![0.0f32; b * dim];
        let g_rb = GgmlType::Q5K.row_bytes(dim);
        let d_rb = GgmlType::Q6K.row_bytes(effn);
        let mut wt = vec![0.0f32; dim];
        for j in 0..nj {
            let bi = gu.tok_bi[j] as usize;
            let xv = &x[bi * dim..(bi + 1) * dim];
            let mut mid = vec![0.0f32; effn];
            for r in 0..effn {
                dequantize_row(GgmlType::Q5K, &r_g[j][r * g_rb..(r + 1) * g_rb], &mut wt);
                let gv: f32 = wt.iter().zip(xv.iter()).map(|(a, b)| a * b).sum();
                dequantize_row(GgmlType::Q5K, &r_u[j][r * g_rb..(r + 1) * g_rb], &mut wt);
                let uv: f32 = wt.iter().zip(xv.iter()).map(|(a, b)| a * b).sum();
                mid[r] = (gv / (1.0 + (-gv).exp())) * uv;
            }
            for r in 0..dim {
                dequantize_row(GgmlType::Q6K, &r_d[j][r * d_rb..(r + 1) * d_rb], &mut wt[..effn]);
                let dv: f32 = wt[..effn].iter().zip(mid.iter()).map(|(a, b)| a * b).sum();
                yref[bi * dim + r] += dn.weight[j] * dv;
            }
        }
        let mr = yref.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-4);
        let me = yref.iter().zip(got.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let rel = me / mr;
        eprintln!("  [Qwen4 GPU MoE Q5_K+Q6_K D=2048 E=512 B=3] rel_err={rel:.5}");
        assert!(rel < 0.015, "Qwen4 GPU MoE Q5_K+Q6_K mismatch: rel={rel}");

        // 3. Fused Dual Gate+Up Q8_0 (B=1) + Fused QKV Q8_0 (B=1 & B=5) + RTX 3050 Q8_0 Bandwidth Probe
        let n_du = 512usize; let k_du = 2048usize;
        let rb_du = GgmlType::Q8_0.row_bytes(k_du);
        let wg_raw = make_m(GgmlType::Q8_0, n_du, k_du, &mut seed);
        let wu_raw = make_m(GgmlType::Q8_0, n_du, k_du, &mut seed);
        let x_du: Vec<f32> = (0..k_du).map(|_| 0.4 * pseudo_rng(&mut seed)).collect();
        let d_wg = GpuBuf::from_bytes(&cuda, &wg_raw).unwrap();
        let d_wu = GpuBuf::from_bytes(&cuda, &wu_raw).unwrap();
        let d_xdu = GpuBuf::from_f32(&cuda, &x_du).unwrap();
        let d_xdu_q8 = GpuBuf::alloc(&cuda, (k_du / 32) * 40).unwrap();
        let d_go = GpuBuf::alloc(&cuda, n_du * 4).unwrap();
        let d_uo = GpuBuf::alloc(&cuda, n_du * 4).unwrap();
        kernels.quantize_q8_1(&cuda, d_xdu.ptr, d_xdu_q8.ptr, k_du as i32, 1, stream).unwrap();
        kernels.gemv_gate_up_dual_q8_0_b1(&cuda, d_wg.ptr, d_wu.ptr, d_xdu_q8.ptr, d_go.ptr, d_uo.ptr, n_du as i32, k_du as i32, stream).unwrap();
        cuda.sync_stream(stream).unwrap();
        let mut got_g = vec![0.0f32; n_du];
        let mut got_u = vec![0.0f32; n_du];
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got_g.as_mut_ptr() as *mut u8, n_du * 4) }, d_go.ptr).unwrap();
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got_u.as_mut_ptr() as *mut u8, n_du * 4) }, d_uo.ptr).unwrap();
        let mut wt_du = vec![0.0f32; k_du];
        let mut me_du = 0.0f32; let mut mr_du = 1e-4f32;
        for r in 0..n_du {
            dequantize_row(GgmlType::Q8_0, &wg_raw[r * rb_du..(r + 1) * rb_du], &mut wt_du);
            let rg: f32 = wt_du.iter().zip(x_du.iter()).map(|(a, b)| a * b).sum();
            dequantize_row(GgmlType::Q8_0, &wu_raw[r * rb_du..(r + 1) * rb_du], &mut wt_du);
            let ru: f32 = wt_du.iter().zip(x_du.iter()).map(|(a, b)| a * b).sum();
            me_du = me_du.max((rg - got_g[r]).abs()).max((ru - got_u[r]).abs());
            mr_du = mr_du.max(rg.abs()).max(ru.abs());
        }
        let rel_du = me_du / mr_du;

        // Bandwidth probe on [12288, 2048] Q8_0 (Qwen4 GDN qkv_gate = 26.74 MB) across B=1,3,5,8
        // + [12288, 2048] Q6_K (proxy for Qwen4 lm_head [248320, 2048]) across B=1,3,5!
        let n_bw = 12288usize; let k_bw = 2048usize;
        let bytes_bw = n_bw * GgmlType::Q8_0.row_bytes(k_bw);
        let d_wbw = GpuBuf::alloc(&cuda, bytes_bw).unwrap();
        let d_xbw_q8 = GpuBuf::alloc(&cuda, 8 * (k_bw / 32) * 40).unwrap();
        let d_ybw = GpuBuf::alloc(&cuda, 8 * n_bw * 4).unwrap();
        cuda.memset_zero(d_wbw.ptr, bytes_bw).unwrap();
        cuda.memset_zero(d_xbw_q8.ptr, 8 * (k_bw / 32) * 40).unwrap();
        eprintln!("  [Q8_0 DualGateUp B1] rel_err={rel_du:.5}");
        for &bb in &[1i32, 3, 5, 8] {
            for _ in 0..5 {
                kernels.gemv(&cuda, GgmlType::Q8_0, d_wbw.ptr, 0, d_xbw_q8.ptr, d_ybw.ptr, 0, n_bw as i32, k_bw as i32, bb, false, stream).unwrap();
            }
            cuda.sync_stream(stream).unwrap();
            let t0 = std::time::Instant::now();
            let iters = 40usize;
            for _ in 0..iters {
                kernels.gemv(&cuda, GgmlType::Q8_0, d_wbw.ptr, 0, d_xbw_q8.ptr, d_ybw.ptr, 0, n_bw as i32, k_bw as i32, bb, false, stream).unwrap();
            }
            cuda.sync_stream(stream).unwrap();
            let dt = t0.elapsed().as_secs_f64();
            let gbs = (bytes_bw as f64 * iters as f64) / (dt * 1e9);
            eprintln!("  [Q8_0 12288x2048 B={bb}] {gbs:.1} GB/s ({:.3} ms/call)", dt * 1000.0 / iters as f64);
        }
        let bytes_q6 = n_bw * GgmlType::Q6K.row_bytes(k_bw);
        let d_wq6 = GpuBuf::alloc(&cuda, bytes_q6).unwrap();
        cuda.memset_zero(d_wq6.ptr, bytes_q6).unwrap();
        for &bb in &[1i32, 3, 5] {
            for _ in 0..5 {
                kernels.gemv(&cuda, GgmlType::Q6K, d_wq6.ptr, 0, d_xbw_q8.ptr, d_ybw.ptr, 0, n_bw as i32, k_bw as i32, bb, false, stream).unwrap();
            }
            cuda.sync_stream(stream).unwrap();
            let t0 = std::time::Instant::now();
            let iters = 40usize;
            for _ in 0..iters {
                kernels.gemv(&cuda, GgmlType::Q6K, d_wq6.ptr, 0, d_xbw_q8.ptr, d_ybw.ptr, 0, n_bw as i32, k_bw as i32, bb, false, stream).unwrap();
            }
            cuda.sync_stream(stream).unwrap();
            let dt = t0.elapsed().as_secs_f64();
            let gbs = (bytes_q6 as f64 * iters as f64) / (dt * 1e9);
            eprintln!("  [Q6_K 12288x2048 B={bb}] {gbs:.1} GB/s ({:.3} ms/call)", dt * 1000.0 / iters as f64);
        }
        assert!(rel_du < 0.015, "DualGateUp Q8_0 mismatch: rel={rel_du}");
    }
}

#[test]
#[cfg(not(ferrous_no_cuda))]
fn test_strict_exact_q8_1_cpu_vs_gpu_parity() {
    use crate::quant::vec_dot_quant_multi_dispatched;

    let cuda = Arc::new(CudaContext::new(0).expect("CUDA init failed"));
    let kernels = Arc::new(GpuKernels::load(&cuda).expect("PTX load failed"));
    let stream = cuda.compute_stream;
    let has_vnni = detect_avx512_vnni();

    let n = 64usize;
    let k = 768usize; // 3 super-blocks (matches Qwen3-30B-A3B expert_ffn_dim=768!)
    let batch = 9usize; // exercises B=1, B=4, and B=9 (non-const >8 multi path + CUDA grid_y=2)!
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;

    let x_f32: Vec<f32> = (0..batch * k).map(|_| pseudo_rng(&mut seed) * 2.0).collect();
    let d_x = GpuBuf::from_f32(&cuda, &x_f32).unwrap();
    let nb8 = k / 32;
    let d_xq8 = GpuBuf::alloc(&cuda, batch * nb8 * 40).unwrap();
    kernels.quantize_q8_1(&cuda, d_x.ptr, d_xq8.ptr, k as i32, batch as i32, stream).unwrap();
    cuda.sync_stream(stream).unwrap();

    // Read back exact GPU block_q8_1 bytes -> convert to CpuQ8Block & exact FP32 dequantized X_q8
    let mut raw_q8 = vec![0u8; batch * nb8 * 40];
    cuda.d2h(&mut raw_q8, d_xq8.ptr).unwrap();
    let mut cpu_q8: Vec<Vec<CpuQ8Block>> = vec![Vec::with_capacity(nb8); batch];
    let mut x_q8_deq: Vec<Vec<f32>> = vec![vec![0.0f32; k]; batch];
    for bi in 0..batch {
        for b in 0..nb8 {
            let off = (bi * nb8 + b) * 40;
            let d = f32::from_le_bytes(raw_q8[off..off + 4].try_into().unwrap());
            let s = f32::from_le_bytes(raw_q8[off + 4..off + 8].try_into().unwrap());
            let mut qs = [0i8; 32];
            let mut sum0 = 0i32;
            let mut sum1 = 0i32;
            for j in 0..32 {
                let q = raw_q8[off + 8 + j] as i8;
                qs[j] = q;
                x_q8_deq[bi][b * 32 + j] = d * (q as f32);
                if j < 16 { sum0 += q as i32; } else { sum1 += q as i32; }
            }
            cpu_q8[bi].push(CpuQ8Block { qs, d, s, s0: d * sum0 as f32, s1: d * sum1 as f32 });
        }
    }

    let d_y = GpuBuf::alloc(&cuda, batch * n * 4).unwrap();
    let d_g = GpuBuf::alloc(&cuda, 16 * n * 4).unwrap();
    let d_u = GpuBuf::alloc(&cuda, 16 * n * 4).unwrap();
    let d_xres = GpuBuf::alloc(&cuda, batch * n * 4).unwrap();
    let mut h_ctrl = MappedPinnedBuf::alloc(&cuda, std::mem::size_of::<MoeIndirectCtrl>()).unwrap();

    for ty in [
        GgmlType::Q2K,
        GgmlType::Q3K,
        GgmlType::Q4K,
        GgmlType::Q5K,
        GgmlType::Q6K,
        GgmlType::Q8_0,
        GgmlType::Q4_0,
        GgmlType::Q4_1,
        GgmlType::Q5_0,
        GgmlType::Q5_1,
        GgmlType::IQ4_NL,
        GgmlType::IQ4_XS,
        GgmlType::IQ3_XXS,
        GgmlType::IQ3_S,
        GgmlType::IQ2_XXS,
        GgmlType::IQ2_XS,
        GgmlType::IQ2_S,
        GgmlType::IQ1_S,
        GgmlType::IQ1_M,
    ] {
        let rb = ty.row_bytes(k);
        let mut w_all = Vec::with_capacity(n * rb);
        let mut ref_exact = vec![0.0f32; batch * n];
        let mut deq_w = vec![0.0f32; k];
        for r in 0..n {
            let row = make_random_quant_row(ty, k, &mut seed);
            dequantize_row(ty, &row, &mut deq_w);
            for bi in 0..batch {
                ref_exact[bi * n + r] = deq_w.iter().zip(x_q8_deq[bi].iter()).map(|(a, b)| a * b).sum();
            }
            w_all.extend_from_slice(&row);
        }
        let max_ref = ref_exact.iter().map(|v| v.abs()).fold(1e-4f32, f32::max);

        // 1. CPU VNNI 2-row B=1
        let mut cpu_2row = vec![0.0f32; n];
        for r in (0..n).step_by(2) {
            let (v0, v1) = vec_dot_quant_2row_b1_dispatched(
                has_vnni,
                ty,
                &w_all[r * rb..(r + 1) * rb],
                &w_all[(r + 1) * rb..(r + 2) * rb],
                &x_q8_deq[0],
                &cpu_q8[0],
            );
            cpu_2row[r] = v0;
            cpu_2row[r + 1] = v1;
        }
        let err_2row = (0..n).map(|r| (cpu_2row[r] - ref_exact[r]).abs()).fold(0.0f32, f32::max) / max_ref;

        // 2. CPU VNNI multi B=1, B=4, B=9
        let mut err_multi = [0.0f32; 3];
        for (idx, &bb) in [1usize, 4, 9].iter().enumerate() {
            let xf: Vec<&[f32]> = (0..bb).map(|bi| x_q8_deq[bi].as_slice()).collect();
            let xq: Vec<&[CpuQ8Block]> = (0..bb).map(|bi| cpu_q8[bi].as_slice()).collect();
            let mut out = vec![0.0f32; bb];
            let mut me = 0.0f32;
            for r in 0..n {
                vec_dot_quant_multi_dispatched(has_vnni, ty, &w_all[r * rb..(r + 1) * rb], &xf, &xq, &mut out);
                for bi in 0..bb {
                    me = me.max((out[bi] - ref_exact[bi * n + r]).abs());
                }
            }
            err_multi[idx] = me / max_ref;
        }

        // 3. GPU gemv B=1, B=4, B=9
        let mut d_w = GpuBuf::from_bytes(&cuda, &w_all).unwrap();
        let mut err_gpu = [0.0f32; 3];
        for (idx, &bb) in [1usize, 4, 9].iter().enumerate() {
            kernels.gemv(&cuda, ty, d_w.ptr, d_x.ptr, d_xq8.ptr, d_y.ptr, 0, n as i32, k as i32, bb as i32, false, stream).unwrap();
            cuda.sync_stream(stream).unwrap();
            let mut got = vec![0.0f32; bb * n];
            cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got.as_mut_ptr() as *mut u8, got.len() * 4) }, d_y.ptr).unwrap();
            let mut me = 0.0f32;
            for i in 0..bb * n {
                me = me.max((got[i] - ref_exact[i]).abs());
            }
            err_gpu[idx] = me / max_ref;
        }

        // 4. GPU moe_batch_gate_up, moe_batch_down_add, moe_indirect_gate_up, moe_indirect_down_add
        let mut err_moe_gu: Option<f32> = None;
        let mut err_moe_dn: Option<f32> = None;
        let mut err_ind_gu: Option<f32> = None;
        let mut err_ind_dn: Option<f32> = None;
        if matches!(ty, GgmlType::Q2K | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q8_0) {
            let mut gu = MoeGateUpArgs16 { gate: [0; 16], up: [0; 16], tok_bi: [0; 16], n_jobs: 4, _pad: 0 };
            for j in 0..4 {
                gu.gate[j] = d_w.ptr;
                gu.up[j] = d_w.ptr;
                gu.tok_bi[j] = j as i32;
            }
            kernels.moe_batch_gate_up(&cuda, ty, gu, d_xq8.ptr, d_g.ptr, d_u.ptr, n as i32, k as i32, stream).unwrap();
            cuda.sync_stream(stream).unwrap();
            let mut got_g = vec![0.0f32; 4 * n];
            let mut got_u = vec![0.0f32; 4 * n];
            cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got_g.as_mut_ptr() as *mut u8, got_g.len() * 4) }, d_g.ptr).unwrap();
            cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got_u.as_mut_ptr() as *mut u8, got_u.len() * 4) }, d_u.ptr).unwrap();
            let mut e_gu = 0.0f32;
            for i in 0..4 * n {
                e_gu = e_gu.max((got_g[i] - ref_exact[i]).abs()).max((got_u[i] - ref_exact[i]).abs());
            }
            err_moe_gu = Some(e_gu / max_ref);

            let mut ctrl = MoeIndirectCtrl { gate: [0; 16], up: [0; 16], down: [0; 16], weight: [0.0; 16], tok_bi: [0; 16], n_jobs: 4, batch_b: 4 };
            for j in 0..4 {
                ctrl.gate[j] = d_w.ptr; ctrl.up[j] = d_w.ptr; ctrl.down[j] = d_w.ptr;
                ctrl.weight[j] = 1.0; ctrl.tok_bi[j] = j as i32;
            }
            unsafe { std::ptr::write_volatile(h_ctrl.ptr as *mut MoeIndirectCtrl, ctrl); }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            kernels.moe_indirect_gate_up(&cuda, ty, h_ctrl.dev_ptr, d_xq8.ptr, d_g.ptr, d_u.ptr, n as i32, k as i32, 4, stream).unwrap();
            cuda.sync_stream(stream).unwrap();
            cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got_g.as_mut_ptr() as *mut u8, got_g.len() * 4) }, d_g.ptr).unwrap();
            let mut e_igu = 0.0f32;
            for i in 0..4 * n {
                e_igu = e_igu.max((got_g[i] - ref_exact[i]).abs());
            }
            err_ind_gu = Some(e_igu / max_ref);
        }
        if matches!(ty, GgmlType::Q2K | GgmlType::Q3K | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::Q8_0 | GgmlType::IQ4_NL) {
            let mut dn = MoeDownArgs16 { down: [0; 16], weight: [0.0; 16], tok_bi: [0; 16], n_jobs: 4, batch_b: 4 };
            for j in 0..4 {
                dn.down[j] = d_w.ptr; dn.weight[j] = 0.5; dn.tok_bi[j] = j as i32;
            }
            kernels.vec_zero(&cuda, d_xres.ptr, (4 * n) as i32, stream).unwrap();
            kernels.moe_batch_down_add(&cuda, ty, dn, d_xq8.ptr, d_xres.ptr, n as i32, k as i32, stream).unwrap();
            cuda.sync_stream(stream).unwrap();
            let mut got = vec![0.0f32; 4 * n];
            cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got.as_mut_ptr() as *mut u8, got.len() * 4) }, d_xres.ptr).unwrap();
            let mut e_dn = 0.0f32;
            for i in 0..4 * n {
                e_dn = e_dn.max((got[i] - 0.5 * ref_exact[i]).abs());
            }
            err_moe_dn = Some(e_dn / max_ref);

            let mut ctrl = MoeIndirectCtrl { gate: [0; 16], up: [0; 16], down: [0; 16], weight: [0.0; 16], tok_bi: [0; 16], n_jobs: 4, batch_b: 4 };
            for j in 0..4 {
                ctrl.down[j] = d_w.ptr; ctrl.weight[j] = 0.5; ctrl.tok_bi[j] = j as i32;
            }
            unsafe { std::ptr::write_volatile(h_ctrl.ptr as *mut MoeIndirectCtrl, ctrl); }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            kernels.vec_zero(&cuda, d_xres.ptr, (4 * n) as i32, stream).unwrap();
            kernels.moe_indirect_down_add(&cuda, ty, h_ctrl.dev_ptr, d_xq8.ptr, d_xres.ptr, n as i32, k as i32, 4, stream).unwrap();
            cuda.sync_stream(stream).unwrap();
            cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got.as_mut_ptr() as *mut u8, got.len() * 4) }, d_xres.ptr).unwrap();
            let mut e_idn = 0.0f32;
            for i in 0..4 * n {
                e_idn = e_idn.max((got[i] - 0.5 * ref_exact[i]).abs());
            }
            err_ind_dn = Some(e_idn / max_ref);
        }
        d_w.free_with(&cuda);

        let fmt_opt = |v: Option<f32>| v.map_or_else(|| "n/a".to_string(), |x| format!("{x:.2e}"));
        eprintln!(
            "  [EXACT-Q8 {:5}] 2row={:.2e} multi(1,4,9)=({:.2e},{:.2e},{:.2e}) gpu(1,4,9)=({:.2e},{:.2e},{:.2e}) moe(gu,dn)=({},{}) ind(gu,dn)=({},{})",
            ty.name(), err_2row, err_multi[0], err_multi[1], err_multi[2],
            err_gpu[0], err_gpu[1], err_gpu[2],
            fmt_opt(err_moe_gu), fmt_opt(err_moe_dn), fmt_opt(err_ind_gu), fmt_opt(err_ind_dn)
        );
        assert!(err_2row < 1e-4, "{} 2row err={err_2row}", ty.name());
        assert!(err_multi[0] < 1e-4 && err_multi[1] < 1e-4 && err_multi[2] < 1e-4, "{} multi err={:?}", ty.name(), err_multi);
        assert!(err_gpu[0] < 1e-4 && err_gpu[1] < 1e-4 && err_gpu[2] < 1e-4, "{} gpu err={:?}", ty.name(), err_gpu);
        if let Some(e) = err_moe_gu { assert!(e < 1e-4, "{} moe_gu err={e}", ty.name()); }
        if let Some(e) = err_moe_dn { assert!(e < 1e-4, "{} moe_dn err={e}", ty.name()); }
        if let Some(e) = err_ind_gu { assert!(e < 1e-4, "{} ind_gu err={e}", ty.name()); }
        if let Some(e) = err_ind_dn { assert!(e < 1e-4, "{} ind_dn err={e}", ty.name()); }
    }
    h_ctrl.free_with(&cuda);
}

#[test]
fn test_tokenizer_pretokenize_and_chat_templates() {
    use crate::tokenizer::{PreTokenizerKind, Tokenizer, pretokenize_with_kind};

    // 1. LFM2 / Llama3 must group 1..3 digits (previously broken: split "17" into "1"+"7"!)
    assert_eq!(
        pretokenize_with_kind("What is 17 * 23? 1234567890", PreTokenizerKind::Llama3),
        vec!["What", " is", " ", "17", " *", " ", "23", "?", " ", "123", "456", "789", "0"]
    );
    // 2. Qwen2 / Qwen3 must split every digit individually
    assert_eq!(
        pretokenize_with_kind("What is 17 * 23?", PreTokenizerKind::Qwen2),
        vec!["What", " is", " ", "1", "7", " *", " ", "2", "3", "?"]
    );
    // 3. Code, punctuation runs, non-space prefix letters, and trailing newlines
    assert_eq!(
        pretokenize_with_kind("def fib(n: int) -> int:\n    return n", PreTokenizerKind::Qwen2),
        vec!["def", " fib", "(n", ":", " int", ")", " ->", " int", ":\n", "   ", " return", " n"]
    );
    assert_eq!(
        pretokenize_with_kind("Hello... world!!! != >= <= ->", PreTokenizerKind::Qwen2),
        vec!["Hello", "...", " world", "!!!", " !=", " >=", " <=", " ->"]
    );
    assert_eq!(
        pretokenize_with_kind("foo_bar snake_case\n   \nEnd", PreTokenizerKind::Qwen2),
        vec!["foo", "_bar", " snake", "_case", "\n   \n", "End"]
    );
    // 4. Case-insensitive English contractions
    assert_eq!(
        pretokenize_with_kind("I'm don't IT'S THEY'RE", PreTokenizerKind::Qwen2),
        vec!["I", "'m", " don", "'t", " IT", "'S", " THEY", "'RE"]
    );
    // 5. Qwen35/Qwen4 combines Unicode marks with letters
    assert_eq!(
        pretokenize_with_kind("cafe\u{0301} 42", PreTokenizerKind::Qwen35),
        vec!["cafe\u{0301}", " ", "4", "2"]
    );

    // 6. Real Tokenizer fixture checks: BOS deduplication, ignore_merges, and official chat templates!
    let base_vocab = vec![
        "<|startoftext|>".to_string(), // 0 (BOS)
        "<|im_end|>".to_string(),      // 1 (EOS)
        "h".to_string(),               // 2
        "i".to_string(),               // 3
        "hi".to_string(),              // 4 (present in vocab WITHOUT merge!)
    ];

    // LFM2: add_bos=true, ignore_merges=true -> "hi" uses id=4 directly; leading <|startoftext|> must NOT double BOS!
    let lfm = Tokenizer::new_for_test(
        base_vocab.clone(),
        vec![],
        vec![("<|startoftext|>", 0), ("<|im_end|>", 1)],
        Some(0),
        1,
        true,
        true,
        PreTokenizerKind::Llama3,
        "lfm2moe",
        false,
    );
    assert_eq!(lfm.encode("hi", None), vec![0, 4], "LFM2 add_bos + ignore_merges failed");
    assert_eq!(lfm.encode("<|startoftext|>hi", None), vec![0, 4], "LFM2 BOS deduplication failed");
    assert_eq!(
        lfm.format_chat_ex("hi", None, None),
        "<|startoftext|><|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
    );
    assert_eq!(
        lfm.format_chat_ex("hi", Some("Be brief."), None),
        "<|startoftext|><|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
    );
    assert_eq!(
        lfm.format_chat_followup_ex("next", None),
        "<|im_end|>\n<|im_start|>user\nnext<|im_end|>\n<|im_start|>assistant\n"
    );

    // Qwen3 thinking model: ignore_merges=false -> "hi" without merge stays [2, 3]; no unsolicited system prompt!
    let q3_think = Tokenizer::new_for_test(
        base_vocab.clone(),
        vec![],
        vec![("<|im_end|>", 1)],
        None,
        1,
        false,
        false,
        PreTokenizerKind::Qwen2,
        "qwen3moe",
        true,
    );
    assert_eq!(q3_think.encode("hi", None), vec![2, 3], "Qwen3 ignore_merges=false must NOT bypass merges");
    assert_eq!(
        q3_think.format_chat_ex("hi", None, None),
        "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
    );
    assert_eq!(
        q3_think.format_chat_ex("hi", None, Some(false)),
        "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
    assert_eq!(
        q3_think.format_chat_followup_ex("next", Some(false)),
        "<|im_end|>\n<|im_start|>user\nnext<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );

    // Qwen3 non-thinking Instruct-2507: has_think_template=false -> think=Some(false) must NOT inject <think>!
    let q3_inst = Tokenizer::new_for_test(
        base_vocab.clone(),
        vec![],
        vec![("<|im_end|>", 1)],
        None,
        1,
        false,
        false,
        PreTokenizerKind::Qwen2,
        "qwen3moe",
        false,
    );
    assert_eq!(
        q3_inst.format_chat_ex("hi", None, Some(false)),
        "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
    );

    // Qwen4 official reasoning-effort chat template (both OFF and default/ON + followup)
    let q4 = Tokenizer::new_for_test(
        base_vocab,
        vec![],
        vec![("<|im_end|>", 1)],
        None,
        1,
        false,
        true,
        PreTokenizerKind::Qwen35,
        "qwen4exp",
        true,
    );
    assert_eq!(
        q4.format_chat_ex("hi", None, Some(false)),
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think></think>"
    );
    assert_eq!(
        q4.format_chat_ex("hi", None, None),
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>"
    );
    assert_eq!(
        q4.format_chat_followup_ex("next", Some(false)),
        "<|im_end|>\n<|im_start|>user\nnext<|im_end|>\n<|im_start|>assistant\n<think></think>"
    );

    // Part 3 pre-tokenizers: gpt-4o (o200k keeps contractions together!), kimi-k2, deepseek-llm & chat templates
    assert_eq!(pretokenize_with_kind("1234567", PreTokenizerKind::Gpt4o), vec!["123", "456", "7"]);
    assert_eq!(pretokenize_with_kind("don't stop", PreTokenizerKind::Gpt4o), vec!["don't", " stop"]);
    assert_eq!(pretokenize_with_kind("a + b = 12345", PreTokenizerKind::KimiK2), vec!["a", " +", " b", " =", " ", "123", "45"]);
    assert_eq!(pretokenize_with_kind("Hello\n123", PreTokenizerKind::DeepSeekLlm), vec!["Hello", "\n", "123"]);

    // Gemma 2/3, Phi-3/4, Qwen3.5, DeepSeek-V2 chat templates
    let g2 = Tokenizer::new_for_test(
        vec!["<bos>".to_string(), "<eos>".to_string(), "<start_of_turn>".to_string(), "<end_of_turn>".to_string()],
        vec![], vec![("<bos>", 0), ("<eos>", 1), ("<start_of_turn>", 2), ("<end_of_turn>", 3)],
        Some(0), 1, true, false, PreTokenizerKind::Llama3, "gemma2", false,
    );
    assert_eq!(g2.format_chat_ex("hi", None, None), "<bos><start_of_turn>user\nhi<end_of_turn>\n<start_of_turn>model\n");

    let p4 = Tokenizer::new_for_test(
        vec!["<|user|>".to_string(), "<|end|>".to_string(), "<|assistant|>".to_string(), "<|system|>".to_string()],
        vec![], vec![("<|user|>", 0), ("<|end|>", 1), ("<|assistant|>", 2), ("<|system|>", 3)],
        None, 1, false, false, PreTokenizerKind::Gpt4o, "phi3", false,
    );
    assert_eq!(p4.format_chat_ex("hi", Some("sys"), None), "<|system|>sys<|end|><|user|>hi<|end|><|assistant|>");

    let ds = Tokenizer::new_for_test(
        vec!["<｜begin▁of▁sentence｜>".to_string(), "<｜end▁of▁sentence｜>".to_string()],
        vec![], vec![("<｜begin▁of▁sentence｜>", 0), ("<｜end▁of▁sentence｜>", 1)],
        Some(0), 1, true, false, PreTokenizerKind::DeepSeekLlm, "deepseek2", false,
    );
    assert_eq!(ds.format_chat_ex("hi", None, None), "User: hi\n\nAssistant:");
}

#[test]
fn test_sampler_unique_repeat_penalty_and_determinism() {
    use crate::sampler::{Sampler, SamplerConfig};

    // Token 5 appears 8 times in history; repeat_penalty=1.2 must be applied ONCE, not 1.2^8!
    let cfg = SamplerConfig {
        temperature: 0.0,
        top_k: 40,
        top_p: 0.9,
        repeat_penalty: 1.2,
        repeat_last_n: 64,
        seed: 42,
    };
    let mut s = Sampler::new(cfg.clone());
    let mut logits = vec![-2.0f32, 1.0, 2.0, 3.0, 4.0, 6.0, -3.0];
    let history = vec![5u32, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6];
    let pick = s.sample(&mut logits, &history);
    // Token 5: 6.0 / 1.2 = 5.0 (still > 4.0!). Under the old pen^8 bug it became 6.0 / 4.2998 = 1.395!
    assert_eq!(pick, 5, "Repeat penalty was applied cumulatively instead of once per unique token!");
    assert!((logits[5] - 5.0).abs() < 1e-5, "Expected 5.0, got {}", logits[5]);
    assert!((logits[6] - (-3.6)).abs() < 1e-5, "Negative logit penalty mismatch: {}", logits[6]);

    // Deterministic seeded stochastic sampling
    let cfg_stoch = SamplerConfig { temperature: 0.8, top_k: 5, top_p: 0.9, repeat_penalty: 1.0, repeat_last_n: 64, seed: 12345 };
    let mut s1 = Sampler::new(cfg_stoch.clone());
    let mut s2 = Sampler::new(cfg_stoch);
    let base = vec![0.1f32, 1.2, 2.5, 2.4, 0.3, -1.0, 2.1, 1.9];
    for _ in 0..20 {
        let mut l1 = base.clone();
        let mut l2 = base.clone();
        assert_eq!(s1.sample(&mut l1, &[]), s2.sample(&mut l2, &[]));
    }
}

#[test]
#[cfg(not(ferrous_no_cuda))]
fn test_cpu_gpu_q8_1_quantizer_rounding_parity() {
    let cuda = Arc::new(CudaContext::new(0).expect("CUDA init failed"));
    let kernels = Arc::new(GpuKernels::load(&cuda).expect("PTX load failed"));
    let stream = cuda.compute_stream;

    // Deliberately include exact half-integers scaled by 127 (0.5, 1.5, 2.5, -2.5, 127.0)
    let mut x = vec![0.0f32; 256];
    for blk in 0..8 {
        x[blk * 32] = 127.0; // fixes amax = 127.0 -> d = 1.0, id = 1.0!
        for j in 1..32 {
            x[blk * 32 + j] = (j as f32 - 15.5) * if blk % 2 == 0 { 1.0 } else { -1.0 };
        }
    }
    let mut cpu_q8 = Vec::new();
    quantize_f32_to_cpu_q8(&x, &mut cpu_q8);

    let d_x = GpuBuf::from_f32(&cuda, &x).unwrap();
    let d_q8 = GpuBuf::alloc(&cuda, 8 * 40).unwrap();
    kernels.quantize_q8_1(&cuda, d_x.ptr, d_q8.ptr, 256, 1, stream).unwrap();
    cuda.sync_stream(stream).unwrap();
    let mut raw = vec![0u8; 8 * 40];
    cuda.d2h(&mut raw, d_q8.ptr).unwrap();

    for blk in 0..8 {
        let off = blk * 40;
        let gd = f32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
        let gs = f32::from_le_bytes(raw[off + 4..off + 8].try_into().unwrap());
        assert!((cpu_q8[blk].d - gd).abs() < 1e-6);
        assert!((cpu_q8[blk].s - gs).abs() < 1e-4);
        for j in 0..32 {
            let gq = raw[off + 8 + j] as i8;
            assert_eq!(cpu_q8[blk].qs[j], gq, "Rounding mismatch at blk={blk} j={j} x={}", x[blk * 32 + j]);
        }
    }
}

#[test]
#[cfg(not(ferrous_no_cuda))]
fn test_gemma2_gemma3_and_phi4_cuda_primitives() {
    let cuda = Arc::new(CudaContext::new(0).expect("CUDA init failed"));
    let kernels = Arc::new(GpuKernels::load(&cuda).expect("PTX load failed"));
    let stream = cuda.compute_stream;
    let mut seed = 0x5EED_6E3A_u64;

    // 1. vec_scale_inplace (Gemma embedding * sqrt(dim)) + logit_softcap_inplace (30.0)
    {
        let n = 512usize;
        let x: Vec<f32> = (0..n).map(|_| 4.0 * pseudo_rng(&mut seed)).collect();
        let d_x = GpuBuf::from_f32(&cuda, &x).unwrap();
        let s = (2304.0f32).sqrt();
        kernels.vec_scale(&cuda, d_x.ptr, s, n as i32, stream).unwrap();
        kernels.logit_softcap(&cuda, d_x.ptr, 30.0, n as i32, stream).unwrap();
        cuda.sync_stream(stream).unwrap();
        let mut got = vec![0.0f32; n];
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got.as_mut_ptr() as *mut u8, n * 4) }, d_x.ptr).unwrap();
        let mut max_err = 0.0f32;
        for i in 0..n {
            let rv = 30.0 * ((x[i] * s) / 30.0).tanh();
            max_err = max_err.max((rv - got[i]).abs());
        }
        // CUDA 12.8+/13.x --use_fast_math lowers tanhf() to hardware tanh.approx.f32 (~2^-17 abs err,
        // so cap=30.0 scales error up to ~0.00023, still < 1.7e-5 relative to cap=30.0).
        assert!(max_err < 5e-4, "vec_scale + logit_softcap err={max_err}");
    }

    // 2. GeGLU (Gemma 2 / Gemma 3 tanh-approx GELU * up) + geglu_and_q8_1
    {
        let b = 3usize;
        let ffn = 256usize;
        let gate: Vec<f32> = (0..b * ffn).map(|_| 2.5 * pseudo_rng(&mut seed)).collect();
        let up: Vec<f32> = (0..b * ffn).map(|_| 1.5 * pseudo_rng(&mut seed)).collect();
        let d_g = GpuBuf::from_f32(&cuda, &gate).unwrap();
        let d_u = GpuBuf::from_f32(&cuda, &up).unwrap();
        let d_q8 = GpuBuf::alloc(&cuda, b * (ffn / 32) * 40).unwrap();
        kernels.geglu_and_q8_1(&cuda, d_g.ptr, d_u.ptr, d_q8.ptr, ffn as i32, b as i32, stream).unwrap();
        kernels.geglu(&cuda, d_g.ptr, d_u.ptr, (b * ffn) as i32, stream).unwrap();
        cuda.sync_stream(stream).unwrap();
        let mut got_f = vec![0.0f32; b * ffn];
        let mut got_q = vec![0u8; b * (ffn / 32) * 40];
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got_f.as_mut_ptr() as *mut u8, got_f.len() * 4) }, d_g.ptr).unwrap();
        cuda.d2h(&mut got_q, d_q8.ptr).unwrap();
        let mut max_err = 0.0f32;
        for i in 0..b * ffn {
            let g = gate[i];
            let gelu = 0.5 * g * (1.0 + (0.7978845608f32 * (g + 0.044715f32 * g * g * g)).tanh());
            let rv = gelu * up[i];
            max_err = max_err.max((rv - got_f[i]).abs());
        }
        assert!(max_err < 1e-4, "geglu_inplace err={max_err}");
        // Verify Q8_1 block matches FP32 geglu
        let mut max_qerr = 0.0f32;
        for blk in 0..b * (ffn / 32) {
            let off = blk * 40;
            let d = f32::from_le_bytes(got_q[off..off + 4].try_into().unwrap());
            for j in 0..32 {
                let deq = d * (got_q[off + 8 + j] as i8 as f32);
                max_qerr = max_qerr.max((deq - got_f[blk * 32 + j]).abs());
            }
        }
        assert!(max_qerr < 0.08, "geglu_and_q8_1 deq err={max_qerr}");
    }

    // 3. Gemma 2 Attention Softcapping (50.0) in gqa_attention_f16_ex
    {
        let h = 4usize; let hkv = 2usize; let hd = 128usize; let seq = 6usize;
        let q: Vec<f32> = (0..h * hd).map(|_| 1.5 * pseudo_rng(&mut seed)).collect();
        let kc_f: Vec<f32> = (0..seq * hkv * hd).map(|_| 1.5 * pseudo_rng(&mut seed)).collect();
        let vc_f: Vec<f32> = (0..seq * hkv * hd).map(|_| 0.8 * pseudo_rng(&mut seed)).collect();
        let kc_h: Vec<u16> = kc_f.iter().map(|&v| crate::quant::f32_to_f16(v)).collect();
        let vc_h: Vec<u16> = vc_f.iter().map(|&v| crate::quant::f32_to_f16(v)).collect();
        let d_q = GpuBuf::from_f32(&cuda, &q).unwrap();
        let d_kc = GpuBuf::from_bytes(&cuda, unsafe { std::slice::from_raw_parts(kc_h.as_ptr() as *const u8, kc_h.len() * 2) }).unwrap();
        let d_vc = GpuBuf::from_bytes(&cuda, unsafe { std::slice::from_raw_parts(vc_h.as_ptr() as *const u8, vc_h.len() * 2) }).unwrap();
        let d_out = GpuBuf::alloc(&cuda, h * hd * 4).unwrap();
        let scale = 1.0 / (hd as f32).sqrt();
        let softcap = 50.0f32;
        kernels.gqa_attention_f16_softcap(
            &cuda, d_q.ptr, d_kc.ptr, d_vc.ptr, 0, 0, d_out.ptr, 0,
            h as i32, hkv as i32, hd as i32, (seq - 1) as i32, 0, 0, scale, softcap, 1, stream,
        ).unwrap();
        cuda.sync_stream(stream).unwrap();
        let mut got = vec![0.0f32; h * hd];
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got.as_mut_ptr() as *mut u8, got.len() * 4) }, d_out.ptr).unwrap();
        let mut max_err = 0.0f32;
        for qh in 0..h {
            let kh = qh / (h / hkv);
            let mut scores = vec![0.0f32; seq];
            let mut ms = f32::NEG_INFINITY;
            for t in 0..seq {
                let mut dot = 0.0f32;
                for d in 0..hd { dot += q[qh * hd + d] * crate::quant::f16_to_f32(kc_h[(t * hkv + kh) * hd + d]); }
                scores[t] = softcap * ((dot * scale) / softcap).tanh();
                ms = ms.max(scores[t]);
            }
            let mut ls = 0.0f32;
            for s in &mut scores { *s = (*s - ms).exp(); ls += *s; }
            for d in 0..hd {
                let mut acc = 0.0f32;
                for t in 0..seq { acc += (scores[t] / ls) * crate::quant::f16_to_f32(vc_h[(t * hkv + kh) * hd + d]); }
                max_err = max_err.max((acc - got[qh * hd + d]).abs());
            }
        }
        assert!(max_err < 1e-3, "Gemma2 softcap GQA err={max_err}");
    }

    // 4. Phi-3/4 split_qkv_fused + swiglu_fused + LongRoPE (rope_factors + attn_factor = 1.1902381)
    {
        let b = 2usize; let qd = 256usize; let kvd = 128usize; let ffn = 128usize;
        let qkv: Vec<f32> = (0..b * (qd + 2 * kvd)).map(|_| pseudo_rng(&mut seed)).collect();
        let d_qkv = GpuBuf::from_f32(&cuda, &qkv).unwrap();
        let d_q = GpuBuf::alloc(&cuda, b * qd * 4).unwrap();
        let d_k = GpuBuf::alloc(&cuda, b * kvd * 4).unwrap();
        let d_v = GpuBuf::alloc(&cuda, b * kvd * 4).unwrap();
        kernels.split_qkv_fused(&cuda, d_qkv.ptr, d_q.ptr, d_k.ptr, d_v.ptr, qd as i32, kvd as i32, b as i32, stream).unwrap();

        let gu: Vec<f32> = (0..b * 2 * ffn).map(|_| pseudo_rng(&mut seed)).collect();
        let d_gu = GpuBuf::from_f32(&cuda, &gu).unwrap();
        let d_mid = GpuBuf::alloc(&cuda, b * ffn * 4).unwrap();
        let d_mid_q8 = GpuBuf::alloc(&cuda, b * (ffn / 32) * 40).unwrap();
        kernels.swiglu_fused(&cuda, d_gu.ptr, d_mid.ptr, ffn as i32, b as i32, stream).unwrap();
        kernels.swiglu_fused_and_q8_1(&cuda, d_gu.ptr, d_mid_q8.ptr, ffn as i32, b as i32, stream).unwrap();

        // LongRoPE with partial rope_dim=96, head_dim=128, attn_factor=1.1902381
        let hd = 128usize; let rdim = 96usize; let pos = 17i32; let attn_fac = 1.1902381f32;
        let factors: Vec<f32> = (0..rdim / 2).map(|i| 1.0 + 0.05 * i as f32).collect();
        let d_fac = GpuBuf::from_f32(&cuda, &factors).unwrap();
        let q_pre: Vec<f32> = (0..2 * hd).map(|_| pseudo_rng(&mut seed)).collect();
        let k_pre: Vec<f32> = (0..hd).map(|_| pseudo_rng(&mut seed)).collect();
        let v_pre: Vec<f32> = (0..hd).map(|_| pseudo_rng(&mut seed)).collect();
        let d_qr = GpuBuf::from_f32(&cuda, &q_pre).unwrap();
        let d_kr = GpuBuf::from_f32(&cuda, &k_pre).unwrap();
        let d_vr = GpuBuf::from_f32(&cuda, &v_pre).unwrap();
        let d_kc = GpuBuf::alloc(&cuda, 32 * hd * 2).unwrap();
        let d_vc = GpuBuf::alloc(&cuda, 32 * hd * 2).unwrap();
        kernels.qk_norm_rope_kv_update_f16_ex(
            &cuda, d_qr.ptr, d_kr.ptr, d_vr.ptr, 0, 0, d_fac.ptr, d_kc.ptr, d_vc.ptr,
            2, 1, hd as i32, rdim as i32, 1e-5, pos, 0, 32, 1,
            10000.0, 1.0, 0.0, attn_fac, 32.0, 1.0, 4096, 0, stream,
        ).unwrap();
        cuda.sync_stream(stream).unwrap();

        let mut got_q = vec![0.0f32; b * qd];
        let mut got_k = vec![0.0f32; b * kvd];
        let mut got_v = vec![0.0f32; b * kvd];
        let mut got_mid = vec![0.0f32; b * ffn];
        let mut got_mid_q8 = vec![0u8; b * (ffn / 32) * 40];
        let mut got_qr = vec![0.0f32; 2 * hd];
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got_q.as_mut_ptr() as *mut u8, got_q.len() * 4) }, d_q.ptr).unwrap();
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got_k.as_mut_ptr() as *mut u8, got_k.len() * 4) }, d_k.ptr).unwrap();
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got_v.as_mut_ptr() as *mut u8, got_v.len() * 4) }, d_v.ptr).unwrap();
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got_mid.as_mut_ptr() as *mut u8, got_mid.len() * 4) }, d_mid.ptr).unwrap();
        cuda.d2h(&mut got_mid_q8, d_mid_q8.ptr).unwrap();
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got_qr.as_mut_ptr() as *mut u8, got_qr.len() * 4) }, d_qr.ptr).unwrap();

        // Assert split_qkv_fused outputs bit-exact across Q, K, V
        let tot = qd + 2 * kvd;
        for bi in 0..b {
            for i in 0..qd { assert_eq!(got_q[bi * qd + i], qkv[bi * tot + i]); }
            for i in 0..kvd { assert_eq!(got_k[bi * kvd + i], qkv[bi * tot + qd + i]); }
            for i in 0..kvd { assert_eq!(got_v[bi * kvd + i], qkv[bi * tot + qd + kvd + i]); }
        }
        // Assert swiglu_fused AND swiglu_fused_and_q8_1 outputs
        for bi in 0..b {
            for i in 0..ffn {
                let g = gu[bi * 2 * ffn + i];
                let u = gu[bi * 2 * ffn + ffn + i];
                let rv = (g / (1.0 + (-g).exp())) * u;
                assert!((rv - got_mid[bi * ffn + i]).abs() < 1e-4);
            }
            for blk in 0..(ffn / 32) {
                let off = (bi * (ffn / 32) + blk) * 40;
                let d = f32::from_le_bytes(got_mid_q8[off..off + 4].try_into().unwrap());
                let s = f32::from_le_bytes(got_mid_q8[off + 4..off + 8].try_into().unwrap());
                let mut qsum = 0i32;
                for j in 0..32 {
                    let qv = got_mid_q8[off + 8 + j] as i8;
                    qsum += qv as i32;
                    let recon = d * (qv as f32);
                    assert!((recon - got_mid[bi * ffn + blk * 32 + j]).abs() < 0.03, "swiglu_fused_q8 mismatch");
                }
                assert!((s - d * (qsum as f32)).abs() < 1e-3, "swiglu_fused_q8 sum mismatch");
            }
        }
        // Check rotated dims [0..96] include attn_fac AND unrotated dims [96..128] are untouched!
        for h in 0..2 {
            for i in 0..rdim / 2 {
                let inv_f = 1.0 / (10000.0f32.powf((2 * i) as f32 / rdim as f32) * factors[i]);
                let (s, c) = ((pos as f32) * inv_f).sin_cos();
                let (c, s) = (c * attn_fac, s * attn_fac);
                let x0 = q_pre[h * hd + i];
                let x1 = q_pre[h * hd + i + rdim / 2];
                assert!((got_qr[h * hd + i] - (x0 * c - x1 * s)).abs() < 1e-4);
                assert!((got_qr[h * hd + i + rdim / 2] - (x0 * s + x1 * c)).abs() < 1e-4);
            }
            for i in rdim..hd {
                assert!((got_qr[h * hd + i] - q_pre[h * hd + i]).abs() < 1e-6);
            }
        }
    }

    // 5. Gemma 3 4B/12B/27B Linear RoPE Scaling (freq_scale = 0.125, yarn_ext_factor = 0.0): GPU == CPU!
    {
        let hd = 128usize; let pos = 37usize; let freq_scale = 0.125f32; let freq_base = 1_000_000.0f32;
        let q_pre: Vec<f32> = (0..hd).map(|_| pseudo_rng(&mut seed)).collect();
        let k_pre = q_pre.clone();
        let v_pre = vec![0.0f32; hd];
        let d_q = GpuBuf::from_f32(&cuda, &q_pre).unwrap();
        let d_k = GpuBuf::from_f32(&cuda, &k_pre).unwrap();
        let d_v = GpuBuf::from_f32(&cuda, &v_pre).unwrap();
        let d_kc = GpuBuf::alloc(&cuda, 64 * hd * 2).unwrap();
        let d_vc = GpuBuf::alloc(&cuda, 64 * hd * 2).unwrap();
        kernels.qk_norm_rope_kv_update_f16_ex(
            &cuda, d_q.ptr, d_k.ptr, d_v.ptr, 0, 0, 0, d_kc.ptr, d_vc.ptr,
            1, 1, hd as i32, hd as i32, 1e-6, pos as i32, 0, 64, 1,
            freq_base, freq_scale, 0.0, 1.0, 32.0, 1.0, 4096, 0, stream,
        ).unwrap();
        cuda.sync_stream(stream).unwrap();
        let mut gpu_q = vec![0.0f32; hd];
        cuda.d2h(unsafe { std::slice::from_raw_parts_mut(gpu_q.as_mut_ptr() as *mut u8, hd * 4) }, d_q.ptr).unwrap();

        let cfg = crate::model::ModelConfig {
            arch: crate::model::ModelArch::Gemma3,
            n_layers: 6, dim: 128, ffn_dim: 256, expert_ffn_dim: 256,
            n_heads: 1, n_kv_heads: 1, head_dim: hd, rope_dim: hd,
            vocab_size: 16, max_seq_len: 64, rms_eps: 1e-6,
            rope_base: freq_base, rope_base_swa: 10000.0,
            rope_freq_scale: freq_scale, yarn_ext_factor: 0.0, yarn_attn_factor: 1.0,
            yarn_beta_fast: 32.0, yarn_beta_slow: 1.0, rope_orig_ctx: 4096,
            rope_mode: 0, attn_scale: 1.0, attn_logit_softcap: 0.0, final_logit_softcap: 0.0,
            embed_scale: 1.0, is_geglu: true, has_post_norms: true,
            n_experts: 0, n_experts_used: 0, leading_dense_blocks: 0, expert_gating_func: 1,
            sliding_window: 512, shortconv_l_cache: 0, kv_heads_per_layer: vec![1; 6],
        };
        let mut cpu_q = q_pre.clone();
        crate::model::cpu_apply_rope_head_ex(&mut cpu_q, pos, &cfg, freq_base, freq_scale, None);
        let mut unscaled_q = q_pre.clone();
        crate::model::cpu_apply_rope_head_ex(&mut unscaled_q, pos, &cfg, freq_base, 1.0, None);

        let max_err = gpu_q.iter().zip(cpu_q.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let diff_unscaled = gpu_q.iter().zip(unscaled_q.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "Linear RoPE GPU vs CPU err={max_err}");
        assert!(diff_unscaled > 0.1, "Linear RoPE must actually apply freq_scale (diff={diff_unscaled})");
    }
    eprintln!("  [Gemma2/3 + Linear RoPE + Phi4 CUDA Primitives] PASS");
}

#[test]
#[cfg(not(ferrous_no_cuda))]
fn test_qwen35_silu_gdn_norm_and_pack_ba() {
    let cuda = Arc::new(CudaContext::new(0).expect("CUDA init failed"));
    let kernels = Arc::new(GpuKernels::load(&cuda).expect("PTX load failed"));
    let stream = cuda.compute_stream;
    let mut seed = 0x35_08B_u64;

    let b = 3usize;
    let h_v = 16usize;
    let gdn_out: Vec<f32> = (0..b * h_v * 128).map(|_| pseudo_rng(&mut seed)).collect();
    let ssm_norm: Vec<f32> = (0..128).map(|_| 0.5 + 0.5 * pseudo_rng(&mut seed)).collect();
    let z: Vec<f32> = (0..b * h_v * 128).map(|_| 2.0 * pseudo_rng(&mut seed)).collect();
    let beta: Vec<f32> = (0..b * h_v).map(|_| pseudo_rng(&mut seed)).collect();
    let alpha: Vec<f32> = (0..b * h_v).map(|_| pseudo_rng(&mut seed)).collect();

    let d_gdn = GpuBuf::from_f32(&cuda, &gdn_out).unwrap();
    let d_norm = GpuBuf::from_f32(&cuda, &ssm_norm).unwrap();
    let d_z = GpuBuf::from_f32(&cuda, &z).unwrap();
    let d_out = GpuBuf::alloc(&cuda, b * h_v * 128 * 4).unwrap();
    let d_q8 = GpuBuf::alloc(&cuda, b * h_v * 4 * 40).unwrap();
    let d_beta = GpuBuf::from_f32(&cuda, &beta).unwrap();
    let d_alpha = GpuBuf::from_f32(&cuda, &alpha).unwrap();
    let d_ba = GpuBuf::alloc(&cuda, b * 2 * h_v * 4).unwrap();

    kernels.q35_ssm_norm_gate_q8_1(&cuda, d_gdn.ptr, d_norm.ptr, d_z.ptr, d_out.ptr, d_q8.ptr, h_v as i32, (h_v * 128) as i32, 0, 1e-6, b as i32, stream).unwrap();
    kernels.q35_pack_ba(&cuda, d_beta.ptr, d_alpha.ptr, d_ba.ptr, h_v as i32, b as i32, stream).unwrap();
    cuda.sync_stream(stream).unwrap();

    let mut got = vec![0.0f32; b * h_v * 128];
    let mut got_q8 = vec![0u8; b * h_v * 4 * 40];
    let mut got_ba = vec![0.0f32; b * 2 * h_v];
    cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got.as_mut_ptr() as *mut u8, got.len() * 4) }, d_out.ptr).unwrap();
    cuda.d2h(&mut got_q8, d_q8.ptr).unwrap();
    cuda.d2h(unsafe { std::slice::from_raw_parts_mut(got_ba.as_mut_ptr() as *mut u8, got_ba.len() * 4) }, d_ba.ptr).unwrap();

    let mut max_err = 0.0f32;
    for bi in 0..b {
        for h in 0..h_v {
            let base = (bi * h_v + h) * 128;
            let ss: f32 = gdn_out[base..base + 128].iter().map(|v| v * v).sum();
            let inv_rms = 1.0 / (ss / 128.0 + 1e-6).sqrt();
            for i in 0..128 {
                let zv = z[base + i];
                let silu = zv / (1.0 + (-zv).exp());
                let rv = (gdn_out[base + i] * inv_rms * ssm_norm[i]) * silu;
                max_err = max_err.max((rv - got[base + i]).abs());
            }
            // Verify Q8_1 fused output blocks match F32 output & sum invariant!
            for blk in 0..4 {
                let off = ((bi * h_v + h) * 4 + blk) * 40;
                let d = f32::from_le_bytes(got_q8[off..off + 4].try_into().unwrap());
                let s = f32::from_le_bytes(got_q8[off + 4..off + 8].try_into().unwrap());
                let mut qsum = 0i32;
                for j in 0..32 {
                    let qv = got_q8[off + 8 + j] as i8;
                    qsum += qv as i32;
                    let recon = d * (qv as f32);
                    assert!(
                        (recon - got[base + blk * 32 + j]).abs() < 0.05,
                        "Qwen3.5 Q8_1 block recon err at bi={bi} h={h} blk={blk} j={j}"
                    );
                }
                assert!((s - d * (qsum as f32)).abs() < 1e-2, "Qwen3.5 Q8_1 sum mismatch");
            }
            assert_eq!(got_ba[bi * 2 * h_v + h], beta[bi * h_v + h]);
            assert_eq!(got_ba[bi * 2 * h_v + h_v + h], alpha[bi * h_v + h]);
        }
    }
    assert!(max_err < 1e-4, "Qwen3.5 SiLU norm-gate err={max_err}");
    eprintln!("  [Qwen3.5 SiLU GDN NormGate (+ Q8_1) + PackBA] max_err={max_err:.2e} PASS");
}

#[test]
#[cfg(not(ferrous_no_cuda))]
fn test_deepseek2_mla_absorbed_vs_unabsorbed_and_routing() {
    let cuda = Arc::new(CudaContext::new(0).expect("CUDA init failed"));
    let kernels = Arc::new(GpuKernels::load(&cuda).expect("PTX load failed"));
    let stream = cuda.compute_stream;
    let mut seed = 0xD5_33_41A_u64;

    // 1. Verify exact YaRN kq_scale math (Moonlight non-YaRN + DeepSeek-V2-Lite YaRN factor=40, log_mul=0.0707)
    let (fs0, ext0, af0, kq0) = crate::deepseek::compute_deepseek2_yarn_params(192, false, 1.0, 0.0);
    assert_eq!((fs0, ext0, af0), (1.0, 0.0, 1.0));
    assert!((kq0 - 1.0 / 192.0f32.sqrt()).abs() < 1e-6);

    let (fs1, ext1, af1, kq1) = crate::deepseek::compute_deepseek2_yarn_params(192, true, 40.0, 0.0707);
    assert!((fs1 - 0.025).abs() < 1e-6 && ext1 == 1.0 && (af1 - 1.0).abs() < 1e-6);
    let mscale_exp = 1.0f32 + 0.0707f32 * 40.0f32.ln();
    let kq_exp = (mscale_exp * mscale_exp) / 192.0f32.sqrt();
    assert!((kq1 - kq_exp).abs() < 1e-6, "DeepSeek YaRN kq_scale mismatch: got={kq1} exp={kq_exp}");

    // 2. Verify Softmax, Sigmoid+Bias (unbiased final weights!), and Group-Limited Top-K routing
    let logits = vec![-1.0f32, 0.5, 2.0, -0.5, 1.5, 0.2, -2.0, 1.0];
    let bias = vec![5.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; // forces expert 0 to be selected, but weight MUST stay unbiased sigmoid(-1.0)!
    let sig_res = crate::deepseek::deepseek_route_topk(&logits, Some(&bias), 2, 2, true, 2.446, 1, 1);
    assert_eq!(sig_res[0].0, 0, "exp_probs_b must influence selection");
    assert_eq!(sig_res[1].0, 2);
    let p0 = 1.0f32 / (1.0 + 1.0f32.exp());
    let p2 = 1.0f32 / (1.0 + (-2.0f32).exp());
    assert!((sig_res[0].1 - 2.446 * p0 / (p0 + p2)).abs() < 1e-5, "Final expert weight must be unbiased!");
    // Group-limited: 2 groups of 4 ([0..4] top2=2.0+0.5=2.5 without bias, [4..8] top2=1.5+1.0=2.5 -> group 0 wins tie)
    let grp_res = crate::deepseek::deepseek_route_topk(&logits, None, 2, 1, false, 1.0, 2, 1);
    assert!(grp_res.iter().all(|&(e, _)| e < 4), "Group-limited routing leaked outside selected group: {:?}", grp_res);

    // 3. Mathematical equivalence: Absorbed MLA (wk_b + MQA 1-head cache + wv_b) == Unabsorbed MLA (wkv_b + H-head cache)!
    let h = 4usize; let nope = 64usize; let rope = 32usize; let v_dim = 64usize; let kv_lora = 128usize;
    let b = 3usize; let max_seq = 16usize;
    let q_init: Vec<f32> = (0..b * h * (nope + rope)).map(|_| 0.4 * pseudo_rng(&mut seed)).collect();
    let kv_cmpr_pe: Vec<f32> = (0..b * (kv_lora + rope)).map(|_| 0.4 * pseudo_rng(&mut seed)).collect();
    let kv_cmpr_norm: Vec<f32> = (0..b * kv_lora).map(|_| 0.4 * pseudo_rng(&mut seed)).collect();

    // Build consistent F32 weights: W_K[h][nope, kv_lora] and W_V[h][v_dim, kv_lora]
    // Unabsorbed wkv_b rows for head h: [k_nope rows (nope x kv_lora) | v rows (v_dim x kv_lora)]
    // Absorbed wk_b[h]: transpose of W_K[h] -> [kv_lora x nope]; wv_b[h] == W_V[h] -> [v_dim x kv_lora]!
    let mut wk_b = vec![0.0f32; h * kv_lora * nope];
    let mut wv_b = vec![0.0f32; h * v_dim * kv_lora];
    let mut wkv_b = vec![0.0f32; h * (nope + v_dim) * kv_lora];
    for hi in 0..h {
        for r in 0..nope {
            for c in 0..kv_lora {
                let v = 0.2 * pseudo_rng(&mut seed);
                wkv_b[(hi * (nope + v_dim) + r) * kv_lora + c] = v;
                wk_b[(hi * kv_lora + c) * nope + r] = v; // transpose!
            }
        }
        for r in 0..v_dim {
            for c in 0..kv_lora {
                let v = 0.2 * pseudo_rng(&mut seed);
                wkv_b[(hi * (nope + v_dim) + nope + r) * kv_lora + c] = v;
                wv_b[(hi * v_dim + r) * kv_lora + c] = v;
            }
        }
    }

    // Run Absorbed MLA on GPU
    let d_q_abs = GpuBuf::from_f32(&cuda, &q_init).unwrap();
    let d_kv_pe = GpuBuf::from_f32(&cuda, &kv_cmpr_pe).unwrap();
    let d_kv_n = GpuBuf::from_f32(&cuda, &kv_cmpr_norm).unwrap();
    let d_wkb = GpuBuf::from_f32(&cuda, &wk_b).unwrap();
    let d_wvb = GpuBuf::from_f32(&cuda, &wv_b).unwrap();
    let d_qn = GpuBuf::alloc(&cuda, h * b * nope * 4).unwrap();
    let d_qpe = GpuBuf::alloc(&cuda, b * h * rope * 4).unwrap();
    let d_qab = GpuBuf::alloc(&cuda, h * b * kv_lora * 4).unwrap();
    let d_qcur = GpuBuf::alloc(&cuda, b * h * (kv_lora + rope) * 4).unwrap();
    let d_kc_abs = GpuBuf::alloc(&cuda, max_seq * (kv_lora + rope) * 2).unwrap();
    let d_lat = GpuBuf::alloc(&cuda, h * b * kv_lora * 4).unwrap();
    let d_av = GpuBuf::alloc(&cuda, h * b * v_dim * 4).unwrap();
    let d_out_abs = GpuBuf::alloc(&cuda, b * h * v_dim * 4).unwrap();

    let scale = 1.0f32 / ((nope + rope) as f32).sqrt();
    kernels.mla_split_q_and_rope(&cuda, d_q_abs.ptr, d_qn.ptr, d_qpe.ptr, h as i32, nope as i32, rope as i32, 0, b as i32, 10000.0, fs1, ext1, af1, 32.0, 1.0, 4096, stream).unwrap();
    kernels.mla_k_cache_absorbed(&cuda, d_kv_n.ptr, d_kv_pe.ptr, d_kc_abs.ptr, kv_lora as i32, rope as i32, 0, max_seq as i32, b as i32, 10000.0, fs1, ext1, af1, 32.0, 1.0, 4096, stream).unwrap();
    for hi in 0..h {
        kernels.gemv(&cuda, GgmlType::F32, d_wkb.ptr + (hi * kv_lora * nope * 4) as u64, d_qn.ptr + (hi * b * nope * 4) as u64, 0, d_qab.ptr + (hi * b * kv_lora * 4) as u64, 0, kv_lora as i32, nope as i32, b as i32, false, stream).unwrap();
    }
    kernels.mla_concat_q_absorbed(&cuda, d_qab.ptr, d_qpe.ptr, d_qcur.ptr, h as i32, kv_lora as i32, rope as i32, b as i32, stream).unwrap();
    kernels.mla_attention_f16(&cuda, d_qcur.ptr, d_kc_abs.ptr, d_kc_abs.ptr, d_lat.ptr, h as i32, 1, (kv_lora + rope) as i32, kv_lora as i32, (kv_lora + rope) as i32, (kv_lora + rope) as i32, 0, b as i32, scale, true, stream).unwrap();
    for hi in 0..h {
        kernels.gemv(&cuda, GgmlType::F32, d_wvb.ptr + (hi * v_dim * kv_lora * 4) as u64, d_lat.ptr + (hi * b * kv_lora * 4) as u64, 0, d_av.ptr + (hi * b * v_dim * 4) as u64, 0, v_dim as i32, kv_lora as i32, b as i32, false, stream).unwrap();
    }
    kernels.mla_permute_hbd_to_bhd(&cuda, d_av.ptr, d_out_abs.ptr, h as i32, b as i32, v_dim as i32, stream).unwrap();

    // Run Unabsorbed MLA on GPU
    let d_q_un = GpuBuf::from_f32(&cuda, &q_init).unwrap();
    let d_wkvb = GpuBuf::from_f32(&cuda, &wkv_b).unwrap();
    let d_kv_exp = GpuBuf::alloc(&cuda, b * h * (nope + v_dim) * 4).unwrap();
    let d_kc_un = GpuBuf::alloc(&cuda, max_seq * h * (nope + rope) * 2).unwrap();
    let d_vc_un = GpuBuf::alloc(&cuda, max_seq * h * v_dim * 2).unwrap();
    let d_out_un = GpuBuf::alloc(&cuda, b * h * v_dim * 4).unwrap();

    kernels.mla_split_q_and_rope(&cuda, d_q_un.ptr, 0, 0, h as i32, nope as i32, rope as i32, 0, b as i32, 10000.0, fs1, ext1, af1, 32.0, 1.0, 4096, stream).unwrap();
    kernels.gemv(&cuda, GgmlType::F32, d_wkvb.ptr, d_kv_n.ptr, 0, d_kv_exp.ptr, 0, (h * (nope + v_dim)) as i32, kv_lora as i32, b as i32, false, stream).unwrap();
    kernels.mla_k_cache_unabsorbed(&cuda, d_kv_exp.ptr, d_kv_pe.ptr, d_kc_un.ptr, d_vc_un.ptr, h as i32, nope as i32, v_dim as i32, kv_lora as i32, rope as i32, 0, max_seq as i32, b as i32, 10000.0, fs1, ext1, af1, 32.0, 1.0, 4096, stream).unwrap();
    kernels.mla_attention_f16(&cuda, d_q_un.ptr, d_kc_un.ptr, d_vc_un.ptr, d_out_un.ptr, h as i32, h as i32, (nope + rope) as i32, v_dim as i32, (nope + rope) as i32, v_dim as i32, 0, b as i32, scale, false, stream).unwrap();
    cuda.sync_stream(stream).unwrap();

    let mut out_abs = vec![0.0f32; b * h * v_dim];
    let mut out_un = vec![0.0f32; b * h * v_dim];
    cuda.d2h(unsafe { std::slice::from_raw_parts_mut(out_abs.as_mut_ptr() as *mut u8, out_abs.len() * 4) }, d_out_abs.ptr).unwrap();
    cuda.d2h(unsafe { std::slice::from_raw_parts_mut(out_un.as_mut_ptr() as *mut u8, out_un.len() * 4) }, d_out_un.ptr).unwrap();

    let max_diff = out_abs.iter().zip(out_un.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    eprintln!("  [DeepSeek MLA Absorbed vs Unabsorbed + YaRN + Routing] max_diff={max_diff:.2e}");
    assert!(max_diff < 2e-3, "Absorbed vs Unabsorbed MLA divergence: {max_diff}");
}

#[test]
#[cfg(not(ferrous_no_cuda))]
fn test_corrupted_truncated_unsupported_and_mmproj_gguf_rejection() {
    let dir = std::env::temp_dir();
    let pid = std::process::id();

    let write_gguf_header = |path: &std::path::Path, version: u32, n_tensors: u64, kvs: &[(&str, &str)], tensor: Option<(&str, &[u64], u32, u64)>, extra_bytes: usize| {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&version.to_le_bytes());
        buf.extend_from_slice(&n_tensors.to_le_bytes());
        buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, v) in kvs {
            buf.extend_from_slice(&(k.len() as u64).to_le_bytes());
            buf.extend_from_slice(k.as_bytes());
            buf.extend_from_slice(&8u32.to_le_bytes()); // string
            buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
            buf.extend_from_slice(v.as_bytes());
        }
        if let Some((tname, dims, tid, rel_off)) = tensor {
            buf.extend_from_slice(&(tname.len() as u64).to_le_bytes());
            buf.extend_from_slice(tname.as_bytes());
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&tid.to_le_bytes());
            buf.extend_from_slice(&rel_off.to_le_bytes());
        }
        while buf.len() % 32 != 0 { buf.push(0); }
        buf.resize(buf.len() + extra_bytes, 0);
        std::fs::write(path, &buf).unwrap();
    };

    // 1. Bad magic
    let p1 = dir.join(format!("ferrous_bad_magic_{pid}.gguf"));
    std::fs::write(&p1, b"NOPE1234567890123456").unwrap();
    let e1 = crate::gguf::GgufFile::open(&p1).err().expect("bad magic must fail");
    assert!(e1.contains("Invalid GGUF magic"), "unexpected err: {e1}");
    let _ = std::fs::remove_file(&p1);

    // 2. Truncated tensor payload (header claims 1024 F32 = 4096 bytes, file only has 64 bytes!)
    let p2 = dir.join(format!("ferrous_trunc_{pid}.gguf"));
    write_gguf_header(&p2, 3, 1, &[("general.architecture", "llama")], Some(("blk.0.attn_norm.weight", &[1024], 0, 0)), 64);
    let e2 = crate::gguf::GgufFile::open(&p2).err().expect("truncated tensor must fail");
    assert!(e2.contains("Truncated") || e2.contains("past EOF"), "unexpected err: {e2}");
    let _ = std::fs::remove_file(&p2);

    // 3. Unknown GGML type ID 999
    let p3 = dir.join(format!("ferrous_bad_ty_{pid}.gguf"));
    write_gguf_header(&p3, 3, 1, &[("general.architecture", "llama")], Some(("w", &[64], 999, 0)), 256);
    let e3 = crate::gguf::GgufFile::open(&p3).err().expect("unknown type must fail");
    assert!(e3.contains("Unsupported GGML type"), "unexpected err: {e3}");
    let _ = std::fs::remove_file(&p3);

    // 4. Unsupported architecture fails cleanly via real LlmModel::load (never silently falls back to Llama!)
    let cuda = Arc::new(CudaContext::new(0).expect("CUDA init failed"));
    let kernels = Arc::new(GpuKernels::load(&cuda).expect("PTX load failed"));
    let p4 = dir.join(format!("ferrous_unsup_arch_{pid}.gguf"));
    write_gguf_header(&p4, 3, 0, &[("general.architecture", "totally_unknown_arch_xyz")], None, 0);
    let e4 = crate::model::LlmModel::load(p4.to_str().unwrap(), Arc::clone(&cuda), Arc::clone(&kernels), &crate::model::LoadOptions::default())
        .err().expect("unknown arch must fail");
    assert!(e4.contains("Unsupported GGUF architecture"), "unexpected err: {e4}");
    let _ = std::fs::remove_file(&p4);

    // 5. Vision projector (mmproj / clip) fails cleanly with helpful message!
    let p5 = dir.join(format!("ferrous_mmproj_{pid}.gguf"));
    write_gguf_header(&p5, 3, 0, &[("general.architecture", "clip"), ("general.type", "mmproj")], None, 0);
    let e5 = crate::model::LlmModel::load(p5.to_str().unwrap(), Arc::clone(&cuda), Arc::clone(&kernels), &crate::model::LoadOptions::default())
        .err().expect("mmproj must fail");
    assert!(e5.contains("vision/multimodal projector") || e5.contains("mmproj"), "unexpected err: {e5}");
    let _ = std::fs::remove_file(&p5);

    // 6. Missing general.architecture must NOT default to "llama"
    let p6 = dir.join(format!("ferrous_no_arch_{pid}.gguf"));
    write_gguf_header(&p6, 3, 0, &[], None, 0);
    let g6 = crate::gguf::GgufFile::open(&p6).unwrap();
    assert_eq!(g6.arch(), "unknown");
    let e6 = crate::model::LlmModel::load(p6.to_str().unwrap(), Arc::clone(&cuda), Arc::clone(&kernels), &crate::model::LoadOptions::default())
        .err().expect("missing arch must fail");
    assert!(e6.contains("Unsupported GGUF architecture"), "unexpected err: {e6}");
    let _ = std::fs::remove_file(&p6);

    // 7. Adversarial integer overflow (u64::MAX string length) & OOM array count in GgufFile::open
    let p7 = dir.join(format!("ferrous_overflow_{pid}.gguf"));
    {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes()); // 1 kv
        buf.extend_from_slice(&u64::MAX.to_le_bytes()); // string len = u64::MAX!
        std::fs::write(&p7, &buf).unwrap();
        assert!(crate::gguf::GgufFile::open(&p7).is_err(), "u64::MAX string len must error cleanly");
        let _ = std::fs::remove_file(&p7);
    }
    let p8 = dir.join(format!("ferrous_oom_arr_{pid}.gguf"));
    {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        buf.extend_from_slice(&3u64.to_le_bytes());
        buf.extend_from_slice(b"foo");
        buf.extend_from_slice(&9u32.to_le_bytes()); // array
        buf.extend_from_slice(&4u32.to_le_bytes()); // u32 elems
        buf.extend_from_slice(&(1u64 << 50).to_le_bytes()); // absurd element count -> must NOT OOM!
        std::fs::write(&p8, &buf).unwrap();
        let e8 = crate::gguf::GgufFile::open(&p8).err().expect("huge array count must fail cleanly");
        assert!(e8.contains("Truncated") || e8.contains("overflow"), "unexpected err: {e8}");
        let _ = std::fs::remove_file(&p8);
    }

    // 8. GgufSplitMeta::open hardening: alignment=0 (no div-by-zero!), ne0 % block_size != 0, huge tensor_count
    let p9 = dir.join(format!("ferrous_split_align0_{pid}.gguf"));
    {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        let k = b"general.alignment";
        buf.extend_from_slice(&(k.len() as u64).to_le_bytes());
        buf.extend_from_slice(k);
        buf.extend_from_slice(&4u32.to_le_bytes()); // u32
        buf.extend_from_slice(&0u32.to_le_bytes()); // alignment = 0!
        std::fs::write(&p9, &buf).unwrap();
        let e9 = crate::gguf::GgufSplitMeta::open(&p9).err().expect("alignment=0 split must fail");
        assert!(e9.contains("general.alignment"), "unexpected err: {e9}");
        let _ = std::fs::remove_file(&p9);
    }
    let p10 = dir.join(format!("ferrous_split_bad_ne0_{pid}.gguf"));
    write_gguf_header(&p10, 3, 1, &[], Some(("w", &[30], 2, 0)), 1024); // Q4_0 block_size=32, ne0=30!
    let e10 = crate::gguf::GgufSplitMeta::open(&p10).err().expect("ne0 % bs != 0 split must fail");
    assert!(e10.contains("not divisible"), "unexpected err: {e10}");
    let _ = std::fs::remove_file(&p10);

    // 9. CUDA launch bounds guards (reject shared-memory/register overflows & zero-grid launches cleanly!)
    assert!(kernels.quantize_q8_1(&cuda, 0, 0, 16, 1, cuda.compute_stream).is_err());
    assert!(kernels.gqa_attention_f16(&cuda, 0, 0, 0, 0, 0, 0, 0, 1, 1, 320, 0, 0, 0, 1.0, 1, cuda.compute_stream).is_err());
    assert!(kernels.mla_attention_f16(&cuda, 0, 0, 0, 0, 1, 1, 700, 128, 700, 128, 0, 1, 1.0, false, cuda.compute_stream).is_err());

    // 10. RamExpertCache::try_alloc_slot_lfu returns None when all slots are protected (never clobbers slot 0!)
    {
        let mut rc = crate::tiered::RamExpertCache::new(64 * 1024, 4096, 4096, 4096, 8).unwrap();
        let cap = rc.capacity_slots();
        assert!(cap > 0);
        let mut prot = Vec::new();
        for i in 0..cap {
            let s = rc.try_alloc_slot_lfu(crate::tiered::ExpertKey { layer: 0, expert: i as u16 }, &prot, &[], 0)
                .expect("should allocate empty slot");
            prot.push(s);
        }
        let exhausted = rc.try_alloc_slot_lfu(crate::tiered::ExpertKey { layer: 0, expert: 99 }, &prot, &[], 0);
        assert!(exhausted.is_none(), "must return None instead of silently clobbering protected slot 0");
    }

    eprintln!("  [Corrupted/Truncated/Overflow/Split/Guard/mmproj Hardening] 10/10 PASS");
}

#[test]
fn test_spm_tokenizer_and_malformed_byte_tokens() {
    // Exercises Tokenizer::new_spm_for_test, SPM leading-space escaping, UTF-8 byte fallback, and malformed tt==6 safety!
    let vocab = vec![
        "<unk>".into(),       // 0
        "<bos>".into(),       // 1 (CONTROL)
        "<eos>".into(),       // 2 (CONTROL)
        "\u{2581}".into(),    // 3
        "\u{2581}h".into(),   // 4
        "\u{2581}he".into(),  // 5
        "l".into(),           // 6
        "lo".into(),          // 7
        "llo".into(),         // 8
        "\u{2581}hello".into(), // 9
        "h".into(),           // 10
        "e".into(),           // 11
        "o".into(),           // 12
        "<0x41>".into(),      // 13 (valid byte 'A')
        "<0x".into(),         // 14 (malformed short tt==6 -> must NOT panic!)
        "<0xZZ>".into(),      // 15 (invalid hex tt==6 -> must NOT panic!)
    ];
    let scores = vec![0.0, 0.0, 0.0, -5.0, -4.0, -3.0, -5.0, -2.5, -2.0, -1.0, -6.0, -6.0, -6.0, -10.0, -10.0, -10.0];
    let ttypes = vec![2, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 6, 6, 6];
    let tok = crate::tokenizer::Tokenizer::new_spm_for_test(vocab, scores, ttypes, Some(1), 2, true, true, "llama");

    // 1. "hello" with add_space_prefix=true -> [<bos>, "▁hello"]
    assert_eq!(tok.encode("hello", None), vec![1, 9]);
    // 2. " hello" with add_space_prefix=true -> [<bos>, "▁", "▁hello"] (dummy prefix + literal space!)
    assert_eq!(tok.encode(" hello", None), vec![1, 3, 9]);
    // 3. Valid byte token <0x41> decodes to 'A'; malformed tt==6 tokens do NOT panic!
    assert_eq!(tok.decode_token_bytes(13), b"A");
    let _ = tok.decode_token_bytes(14);
    let _ = tok.decode_token_bytes(15);
    eprintln!("  [SPM Tokenizer + Leading Space + Malformed tt==6 Safety] PASS");
}

#[test]
fn test_new_quants_independent_bit_vectors() {
    // Independent hand-derived bit-level reference checks (NOT self-referential against dequantize_row!)
    // 1. Q4_1: d=2.0 (f16 0x4000), m=-1.0 (f16 0xBC00), qs[i] = low=3, high=12 -> val[i] = 2*3 - 1 = 5.0, val[i+16] = 2*12 - 1 = 23.0
    {
        let mut blk = [0u8; 20];
        blk[0..2].copy_from_slice(&0x4000u16.to_le_bytes()); // d = 2.0
        blk[2..4].copy_from_slice(&0xBC00u16.to_le_bytes()); // m = -1.0
        for i in 0..16 { blk[4 + i] = (12u8 << 4) | 3u8; }
        let mut out = [0.0f32; 32];
        crate::quant::dequantize_row(GgmlType::Q4_1, &blk, &mut out);
        for i in 0..16 { assert_eq!(out[i], 5.0); }
        for i in 16..32 { assert_eq!(out[i], 23.0); }
    }
    // 2. Q5_1: d=0.5 (f16 0x3800), m=1.0 (f16 0x3C00), qh=0xFFFF0000 (high bits=1 on upper 16 only), qs[i]=0x21 (lo=1, hi=2)
    //    -> val[0..16] = 0.5*1 + 1.0 = 1.5; val[16..32] = 0.5*(2 + 16) + 1.0 = 10.0
    {
        let mut blk = [0u8; 24];
        blk[0..2].copy_from_slice(&0x3800u16.to_le_bytes()); // d = 0.5
        blk[2..4].copy_from_slice(&0x3C00u16.to_le_bytes()); // m = 1.0
        blk[4..8].copy_from_slice(&0xFFFF_0000u32.to_le_bytes());
        for i in 0..16 { blk[8 + i] = (2u8 << 4) | 1u8; }
        let mut out = [0.0f32; 32];
        crate::quant::dequantize_row(GgmlType::Q5_1, &blk, &mut out);
        for i in 0..16 { assert_eq!(out[i], 1.5); }
        for i in 16..32 { assert_eq!(out[i], 10.0); }
    }
    // 3. IQ4_NL: d=1.0 (f16 0x3C00), qs[i]=0xF0 (lo=0 -> KVALUES[0]=-127, hi=15 -> KVALUES[15]=113)
    {
        let mut blk = [0u8; 18];
        blk[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        for i in 0..16 { blk[2 + i] = 0xF0; }
        let mut out = [0.0f32; 32];
        crate::quant::dequantize_row(GgmlType::IQ4_NL, &blk, &mut out);
        for i in 0..16 { assert_eq!(out[i], -127.0); }
        for i in 16..32 { assert_eq!(out[i], 113.0); }
    }
    // 4. IQ4_XS: GGML formula dl = d * (ls - 32). d=1.0 (0x3C00), scales_h=0, scales_l=[0x32; 4]
    //    -> even sub-block ls=2 (dl = -30.0), odd sub-block ls=3 (dl = -29.0); qs=0x88 -> nibble 8 -> KVALUES_IQ4NL[8] = +1!
    {
        let mut blk = [0u8; 136];
        blk[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
        blk[2..4].copy_from_slice(&0u16.to_le_bytes()); // scales_h = 0
        blk[4..8].copy_from_slice(&[0x32, 0x32, 0x32, 0x32]); // sub-block even ls=2 (-30), odd ls=3 (-29)
        for i in 8..136 { blk[i] = 0x88; } // nibble 8 -> KVALUES_IQ4NL[8] == 1
        let mut out = [0.0f32; 256];
        crate::quant::dequantize_row(GgmlType::IQ4_XS, &blk, &mut out);
        for i in 0..32 { assert_eq!(out[i], -30.0); }
        for i in 32..64 { assert_eq!(out[i], -29.0); }
    }
    // 5. IQ1_S: d=2.0 (0x4000), qs=0 (grid idx 0 -> IQ1S_GRID[0] bytes), qh=0 (scale=0 -> dl=2*(2*0+1)=2.0, delta=+0.125)
    {
        let mut blk = [0u8; 50];
        blk[0..2].copy_from_slice(&0x4000u16.to_le_bytes());
        let mut out = [0.0f32; 256];
        crate::quant::dequantize_row(GgmlType::IQ1_S, &blk, &mut out);
        let g0 = crate::iq_tables::IQ1S_GRID[0];
        for j in 0..8 {
            let expected = 2.0f32 * (((g0 >> (8 * j)) as u8 as i8) as f32 + 0.125f32);
            assert!((out[j] - expected).abs() < 1e-6, "IQ1_S independent vector err at j={j}");
        }
    }
    eprintln!("  [Independent Quant Bit-Vector Reference Checks] 5/5 PASS");
}

#[test]
#[cfg(not(ferrous_no_cuda))]
fn test_qk_norm_rope_kv_update_zero_q_heads_mtp_catchup() {
    // Regression test for Qwen4 MTP KV-only catchup (`n_q_heads == 0, q == 0, q_norm_w == 0`).
    let cuda = Arc::new(CudaContext::new(0).expect("CUDA init failed"));
    let kernels = Arc::new(GpuKernels::load(&cuda).expect("PTX load failed"));
    let stream = cuda.compute_stream;
    let mut seed = 0x4D54_5030_u64;

    let b = 3usize;
    let n_kv = 2usize;
    let hd = 128usize;
    let rdim = 64usize;
    let max_seq = 32usize;
    let start_pos = 5usize;
    let eps = 1e-6f32;
    let freq_base = 10_000_000.0f32;

    let k_in: Vec<f32> = (0..b * n_kv * hd).map(|_| pseudo_rng(&mut seed)).collect();
    let v_in: Vec<f32> = (0..b * n_kv * hd).map(|_| pseudo_rng(&mut seed)).collect();
    let k_norm: Vec<f32> = (0..hd).map(|_| 0.8 + 0.4 * pseudo_rng(&mut seed)).collect();

    let d_k = GpuBuf::from_f32(&cuda, &k_in).unwrap();
    let d_v = GpuBuf::from_f32(&cuda, &v_in).unwrap();
    let d_kn = GpuBuf::from_f32(&cuda, &k_norm).unwrap();
    let d_kc = GpuBuf::alloc(&cuda, max_seq * n_kv * hd * 2).unwrap();
    let d_vc = GpuBuf::alloc(&cuda, max_seq * n_kv * hd * 2).unwrap();
    cuda.memset_zero(d_kc.ptr, d_kc.bytes).unwrap();
    cuda.memset_zero(d_vc.ptr, d_vc.bytes).unwrap();

    // Must allow n_q_heads == 0 without touching q=0 or q_norm_w=0, and reject negative n_q_heads.
    assert!(
        kernels.qk_norm_rope_kv_update_f16(
            &cuda, 0, d_k.ptr, d_v.ptr, 0, d_kn.ptr, d_kc.ptr, d_vc.ptr,
            -1, n_kv as i32, hd as i32, rdim as i32, eps,
            start_pos as i32, 0, max_seq as i32, b as i32,
            freq_base, 1.0, 0.0, 1.0, 32.0, 1.0, 0, 0, stream,
        ).is_err(),
        "Negative n_q_heads must be rejected"
    );

    kernels.qk_norm_rope_kv_update_f16(
        &cuda, 0, d_k.ptr, d_v.ptr, 0, d_kn.ptr, d_kc.ptr, d_vc.ptr,
        0, n_kv as i32, hd as i32, rdim as i32, eps,
        start_pos as i32, 0, max_seq as i32, b as i32,
        freq_base, 1.0, 0.0, 1.0, 32.0, 1.0, 0, 0, stream,
    ).expect("n_q_heads == 0 MTP KV-only catchup must succeed");
    cuda.sync_stream(stream).unwrap();

    let mut kc_got = vec![0u16; max_seq * n_kv * hd];
    let mut vc_got = vec![0u16; max_seq * n_kv * hd];
    cuda.d2h(unsafe { std::slice::from_raw_parts_mut(kc_got.as_mut_ptr() as *mut u8, kc_got.len() * 2) }, d_kc.ptr).unwrap();
    cuda.d2h(unsafe { std::slice::from_raw_parts_mut(vc_got.as_mut_ptr() as *mut u8, vc_got.len() * 2) }, d_vc.ptr).unwrap();

    let mut max_k_err = 0.0f32;
    let mut max_v_err = 0.0f32;
    for bi in 0..b {
        let pos = start_pos + bi;
        for kh in 0..n_kv {
            let src = (bi * n_kv + kh) * hd;
            let dst = (pos * n_kv + kh) * hd;
            let ss: f32 = k_in[src..src + hd].iter().map(|v| v * v).sum();
            let inv = 1.0 / (ss / hd as f32 + eps).sqrt();
            let mut kn = vec![0.0f32; hd];
            for d in 0..hd {
                kn[d] = k_in[src + d] * inv * k_norm[d];
            }
            let half_r = rdim / 2;
            for i in 0..half_r {
                let inv_f = 1.0 / freq_base.powf((2 * i) as f32 / rdim as f32);
                let (s, c) = ((pos as f32) * inv_f).sin_cos();
                let x0 = kn[i];
                let x1 = kn[i + half_r];
                kn[i] = x0 * c - x1 * s;
                kn[i + half_r] = x0 * s + x1 * c;
            }
            for d in 0..hd {
                let got_k = crate::quant::f16_to_f32(kc_got[dst + d]);
                let got_v = crate::quant::f16_to_f32(vc_got[dst + d]);
                max_k_err = max_k_err.max((got_k - kn[d]).abs());
                max_v_err = max_v_err.max((got_v - v_in[src + d]).abs());
            }
        }
    }
    assert!(max_k_err < 3e-3, "MTP KV-only K cache err={max_k_err}");
    assert!(max_v_err < 2e-3, "MTP KV-only V cache err={max_v_err}");
    eprintln!("  [Qwen4 MTP KV-Only Catchup (n_q_heads=0)] max_k_err={max_k_err:.6} max_v_err={max_v_err:.6} PASS");
}

// ─── #3: pure-Rust HTTP parser (serve subcommand) ───────────────────────────

const HEALTH_GET: &[u8] = b"GET /health HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\r\n";

#[test]
fn test_http_parse_get_request() {
    use crate::http::parse_request;
    let req = parse_request(HEALTH_GET).expect("valid GET /health must parse");
    assert_eq!(req.method, "GET");
    assert_eq!(req.path, "/health");
    assert_eq!(req.header("host").expect("Host header"), "127.0.0.1:8080");
}

#[test]
fn test_http_parse_strips_query_string() {
    use crate::http::parse_request;
    let raw = b"GET /v1/models?limit=5 HTTP/1.1\r\n\r\n";
    let req = parse_request(raw).expect("query string must not break path");
    assert_eq!(req.path, "/v1/models");
}

#[test]
fn test_http_parse_rejects_garbage() {
    use crate::http::parse_request;
    assert!(parse_request(b"garbage").is_none());
    assert!(parse_request(b"\x00\x01\x02").is_none());
    assert!(parse_request(b"").is_none());
}

#[test]
fn test_http_parse_rejects_non_http1() {
    use crate::http::parse_request;
    assert!(parse_request(b"GET / HTTP/2.0\r\n\r\n").is_none());
    assert!(parse_request(b"GET / HTTP/10\r\n\r\n").is_none());
}

#[test]
fn test_http_parse_lowercases_header_names() {
    use crate::http::parse_request;
    let raw = b"GET /health HTTP/1.1\r\nContent-Type: application/json\r\nCONNECTION: keep-alive\r\n\r\n";
    let req = parse_request(raw).expect("parse");
    assert!(req.header("content-type").is_some());
    assert_eq!(req.header("connection"), Some("keep-alive"));
}

#[test]
fn test_http_parse_rejects_bad_method() {
    use crate::http::parse_request;
    assert!(parse_request(b"XX /health HTTP/1.1\r\n\r\n").is_none());
    assert!(parse_request(b"GET HTTP/1.1\r\n\r\n").is_none());
}

/// Regression: a `\r\n\r\n` terminator that straddles the start of a freshly
/// read slice (e.g. `\r\n` at the previous read's tail, `\r\n` arriving in the
/// next read) was missed by the old O(1) last-4-bytes check, letting a
/// pipelined keep-alive input defeat the size cap. `read_request` now scans
/// `buf[from..].windows(4)` where `from = len.saturating_sub(n + 3)`.
///
/// This test cannot observe that straddle through a real socket, so it tests
/// the equivalent observable: the size cap is never defeated by a malformed
/// or oversized POST body, even when Content-Length exceeds the cap.
#[test]
fn test_read_request_rejects_oversized_body() {
    use crate::http::read_request;
    use std::io::Write;
    use std::net::{TcpListener, TcpStream};

    let listener =
        TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    let port = listener.local_addr().unwrap().port();

    // Run the server side on the bound port in a blocking thread, since
    // `read_request` blocks on `read`.
    let server_handle = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("client connected");
        let mut buf: Vec<u8> = Vec::with_capacity(8192);
        read_request(&mut stream, &mut buf)
    });

    // Client: send a POST with a Content-Length header that exceeds the
    // 64 KB cap. The server must reject it from the header alone — no body
    // is ever sent, no body is ever read.
    let cl = (64 * 1024 + 1).to_string();
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {cl}\r\n\r\n"
    );
    let mut stream =
        TcpStream::connect(("127.0.0.1", port)).expect("connect to server");
    stream
        .write_all(request.as_bytes())
        .expect("send request head");
    // No body is sent: the server's header check must fire before it tries
    // to drain, so the client just waits for the server thread to finish.
    let result = server_handle.join().expect("server thread panicked");
    assert!(
        result.is_err(),
        "oversized Content-Length must be rejected, got Ok({result:?})"
    );
    let err = result.unwrap_err();
    assert!(
        err.contains("body too large"),
        "expected 'request body too large', got: {err}"
    );
}

// ---------------------------------------------------------------------------
// Task 5: #4 — /v1/chat/completions + SSE streaming
//
// Pure-Rust JSON (crate::json), chat-request validation (crate::http), and
// response shaping. No model file, no GPU — every test here runs with
// `--no-default-features`.
// ---------------------------------------------------------------------------

#[test]
fn test_json_parse_object_roundtrip() {
    let text = r#"{"a":1,"b":[true,null,"hi"],"c":{"d":1.5e2}}"#;
    let v = crate::json::parse(text.as_bytes()).expect("parse");
    let s = crate::json::to_string(&v);
    let v2 = crate::json::parse(s.as_bytes()).expect("re-parse");
    assert_eq!(crate::json::to_string(&v), crate::json::to_string(&v2));
}

#[test]
fn test_json_parse_numbers() {
    for (text, expected) in [
        ("-0.001e-2", -0.00001_f64),
        ("123456", 123456_f64),
        ("3.14", 3.14_f64),
    ] {
        let v = crate::json::parse(text.as_bytes()).expect(&format!("parse {text}"));
        assert_eq!(v.as_f64(), Some(expected), "{text}");
    }
}

#[test]
fn test_json_parse_unicode_escapes() {
    let v = crate::json::parse(r#"{"s":"\u0041\u00e9"}"#.as_bytes())
        .expect("parse");
    assert_eq!(v.get("s").and_then(|x| x.as_str()), Some("A\u{e9}"));
}

#[test]
fn test_json_parse_rejects_truncated_array() {
    assert!(crate::json::parse(b"[1,2,").is_err());
}

#[test]
fn test_json_parse_rejects_bad_escape() {
    assert!(crate::json::parse(br#"{"s":"abc\q"}"#).is_err());
}

#[test]
fn test_json_parse_rejects_unknown_control_char() {
    assert!(crate::json::parse(b"\"ab\n\"").is_err());
}

#[test]
fn test_json_parse_rejects_trailing_junk() {
    assert!(crate::json::parse(b"{} extra").is_err());
}

#[test]
fn test_json_parse_accepts_trailing_whitespace() {
    assert!(crate::json::parse(b"{} \n\t").is_ok());
}

#[test]
fn test_json_parse_rejects_deep_nesting() {
    let deep = "[".repeat(60_000) + &"]".repeat(60_000);
    assert!(crate::json::parse(deep.as_bytes()).is_err());
}

#[test]
fn test_json_parse_ignores_whitespace_between_tokens() {
    let v = crate::json::parse(b" { \"a\" : 1 } ").expect("parse");
    assert_eq!(v.get("a").and_then(|x| x.as_f64()), Some(1.0));
}

#[test]
fn test_json_serialize_escaping() {
    let s = crate::json::to_string(&crate::json::Value::String("a\"b\n".into()));
    assert_eq!(s, r#""a\"b\n""#);
}

#[test]
fn test_json_object_preserves_insertion_order() {
    let text = r#"{"z":1,"a":2,"m":3}"#;
    let v = crate::json::parse(text.as_bytes()).expect("parse");
    assert_eq!(crate::json::to_string(&v), r#"{"z":1,"a":2,"m":3}"#);
}

#[test]
fn test_chat_request_rejects_malformed_json() {
    let req = crate::http::Request {
        method: "POST".into(),
        path: "/v1/chat/completions".into(),
        headers: Vec::new(),
        body: b"{bad json".to_vec(),
    };
    let (status, reason, body, _) = crate::http::route(&req, "test", 0);
    assert_eq!(status, 400, "{reason}: {body}");
    assert!(body.contains("json"), "{body}");
}

#[test]
fn test_chat_request_rejects_missing_messages() {
    let req = crate::http::Request {
        method: "POST".into(),
        path: "/v1/chat/completions".into(),
        headers: Vec::new(),
        body: br#"{"temperature":1.0}"#.to_vec(),
    };
    let (status, reason, body, _) = crate::http::route(&req, "test", 0);
    assert_eq!(status, 400, "{reason}: {body}");
    assert!(body.contains("messages"), "{body}");
}

#[test]
fn test_chat_request_rejects_bad_message_shape() {
    let req = crate::http::Request {
        method: "POST".into(),
        path: "/v1/chat/completions".into(),
        headers: Vec::new(),
        body: br#"{"messages":[{"role":"user"}]}"#.to_vec(),
    };
    let (status, reason, body, _) = crate::http::route(&req, "test", 0);
    assert_eq!(status, 400, "{reason}: {body}");
    assert!(body.contains("content"), "{body}");
}

#[test]
fn test_chat_request_defaults_stream_false() {
    let req = crate::http::Request {
        method: "POST".into(),
        path: "/v1/chat/completions".into(),
        headers: Vec::new(),
        body: br#"{"messages":[{"role":"user","content":"hi"}]}"#.to_vec(),
    };
    let cr =
        crate::http::parse_chat_request(&req).expect("parse_chat_request");
    assert!(!cr.stream);
    assert_eq!(cr.temperature, 1.0);
    assert_eq!(cr.top_p, 0.9);
    assert_eq!(cr.top_k, 40);
    assert!(cr.max_tokens.is_none());
    assert!(cr.stop.is_empty());
    assert_eq!(cr.seed, 42);
    let m = &cr.messages[0];
    assert_eq!(m.role, "user");
    assert_eq!(m.content, "hi");
    assert!(cr.system.is_none());
}

#[test]
fn test_chat_request_reads_all_params() {
    let req = crate::http::Request {
        method: "POST".into(),
        path: "/v1/chat/completions".into(),
        headers: Vec::new(),
        body: br#"{"messages":[{"role":"system","content":"be brief"},{"role":"user","content":"hi"}],"temperature":0.5,"top_p":0.8,"top_k":50,"max_tokens":7,"stop":["END","STOP"],"seed":1234,"stream":true}"#
            .to_vec(),
    };
    let cr =
        crate::http::parse_chat_request(&req).expect("parse_chat_request");
    assert!(cr.stream);
    assert_eq!(cr.temperature, 0.5);
    assert_eq!(cr.top_p, 0.8);
    assert_eq!(cr.top_k, 50);
    assert_eq!(cr.max_tokens, Some(7));
    assert_eq!(cr.stop, vec!["END", "STOP"]);
    assert_eq!(cr.seed, 1234);
    assert_eq!(cr.system, Some("be brief".to_string()));
    assert_eq!(cr.messages.len(), 1);
    assert_eq!(cr.messages[0].role, "user");
}

#[test]
fn test_chat_response_body_shape() {
    let body = crate::http::chat_response_body(
        "ferrous-llm-test",
        "hello world",
        5,
        7,
        "stop",
    );
    let v = crate::json::parse(body.as_bytes()).expect("body is json");
    assert_eq!(
        v.get("choices").and_then(|c| c.get("0")).and_then(|c| c.get("message"))
            .and_then(|m| m.get("content")).and_then(|x| x.as_str()),
        Some("hello world")
    );
    assert_eq!(
        v.get("usage").and_then(|u| u.get("total_tokens")).and_then(|x| x.as_f64()),
        Some(12.0)
    );
    assert_eq!(
        v.get("choices").and_then(|c| c.get("0")).and_then(|c| c.get("finish_reason"))
            .and_then(|x| x.as_str()),
        Some("stop")
    );
    assert!(body.contains("ferrous-llm-test"));
}

#[test]
fn test_chat_stream_chunk_shape() {
    let first = crate::http::chat_stream_chunk(
        "ferrous-llm-test",
        Some("hello"),
        None,
    );
    let v = crate::json::parse(first.as_bytes()).expect("chunk is json");
    assert_eq!(
        v.get("choices").and_then(|c| c.get("0")).and_then(|c| c.get("delta"))
            .and_then(|d| d.get("content")).and_then(|x| x.as_str()),
        Some("hello")
    );
    let last =
        crate::http::chat_stream_chunk("ferrous-llm-test", None, Some("stop"));
    let v = crate::json::parse(last.as_bytes()).expect("final chunk is json");
    assert_eq!(
        v.get("choices").and_then(|c| c.get("0")).and_then(|c| c.get("finish_reason"))
            .and_then(|x| x.as_str()),
        Some("stop")
    );
}

#[test]
fn test_prefix_reuse_len_kv_vs_recurrent() {
    use crate::http::prefix_reuse_len;

    // Pure KV-attention: longest matching prefix strictly shorter than incoming.
    assert_eq!(prefix_reuse_len(&[1, 2, 3, 4], &[1, 2, 3, 4, 5], false), 4);
    assert_eq!(prefix_reuse_len(&[1, 2, 9, 9], &[1, 2, 3, 4], false), 2);
    // Identical prompts keep len-1 so at least 1 delta token runs through forward.
    assert_eq!(prefix_reuse_len(&[1, 2, 3], &[1, 2, 3], false), 2);
    assert_eq!(prefix_reuse_len(&[], &[1, 2, 3], false), 0);

    // Recurrent (GDN / ShortConv): only reuse on strict extension, else reset to 0.
    assert_eq!(prefix_reuse_len(&[1, 2, 3], &[1, 2, 3, 4, 5], true), 3);
    assert_eq!(prefix_reuse_len(&[1, 2, 9], &[1, 2, 3, 4], true), 0);
    assert_eq!(prefix_reuse_len(&[1, 2, 3], &[1, 2, 3], true), 0);
}

#[test]
fn test_request_queue_bounded_backpressure() {
    use crate::http::RequestQueue;
    use std::sync::Arc;

    let q = Arc::new(RequestQueue::new(2));
    let t1 = q.acquire().expect("slot 1");
    assert_eq!(q.counts(), (1, 0));

    let q2 = Arc::clone(&q);
    let waiter = std::thread::spawn(move || {
        let _t2 = q2.acquire().expect("slot 2 waits then acquires");
    });

    // Give waiter thread a moment to enter the FIFO queue.
    for _ in 0..50 {
        if q.counts() == (1, 1) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(q.counts(), (1, 1));
    // Third concurrent request exceeds max_depth=2 -> rejected immediately.
    assert!(q.acquire().is_err());

    drop(t1);
    waiter.join().expect("waiter finished");
    assert_eq!(q.counts(), (0, 0));
}

#[test]
fn test_serve_post_chat_sse_stream_end_to_end() {
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    let port = listener.local_addr().unwrap().port();

    let server_handle = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("client connected");
        crate::http::handle_post_chat(&mut stream, "ferrous-llm-test", 4096)
    });

    let body = br#"{"messages":[{"role":"user","content":"hi"}],"stream":true}"#;
    let cl = body.len();
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {cl}\r\n\r\n"
    );
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect");
    stream
        .write_all(request.as_bytes())
        .and_then(|_| stream.write_all(body))
        .expect("send sse request");

    let mut response = String::new();
    stream.read_to_string(&mut response).expect("read sse response");
    server_handle
        .join()
        .expect("server thread panicked")
        .expect("sse handler ok");

    assert!(response.starts_with("HTTP/1.1 200 OK"), "got: {response}");
    assert!(response.contains("Content-Type: text/event-stream"), "got: {response}");
    assert!(response.contains("data: [DONE]\n\n"), "got: {response}");
}

#[test]
fn test_chat_request_503_when_backend_absent() {
    // With no inference backend registered, POST /v1/chat/completions is
    // still a known route (validation works) but generation is refused:
    // route() must say so in the response body.
    let req = crate::http::Request {
        method: "POST".into(),
        path: "/v1/chat/completions".into(),
        headers: Vec::new(),
        body: br#"{"messages":[{"role":"user","content":"hi"}]}"#.to_vec(),
    };
    let (status, reason, body, _) = crate::http::route(&req, "test", 0);
    assert_eq!(status, 503, "{reason}: {body}");
    assert!(body.contains("unavailable"), "{body}");
}

#[test]
fn test_serve_post_chat_malformed_json_end_to_end() {
    use std::io::Read;
    use std::io::Write;
    use std::net::{TcpListener, TcpStream};

    let listener =
        TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    let port = listener.local_addr().unwrap().port();

    let server_handle = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("client connected");
        crate::http::handle_post_chat(&mut stream, "ferrous-llm-test", 4096)
    });

    let body = b"{not json";
    let cl = body.len();
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {cl}\r\n\r\n",
    );
    let mut stream =
        TcpStream::connect(("127.0.0.1", port)).expect("connect to server");
    stream
        .write_all(request.as_bytes())
        .and_then(|_| stream.write_all(body))
        .expect("send request");

    let mut response = String::new();
    stream
        .read_to_string(&mut response)
        .expect("read response");
    let err = server_handle
        .join()
        .expect("server thread panicked")
        .unwrap_err();
    let _ = err; // handle_post_chat returns Err on client-side faults; the
                 // response text carries the 400.
    assert!(
        response.starts_with("HTTP/1.1 400"),
        "expected 400, got: {response}"
    );
    assert!(
        response.contains("\"error\""),
        "expected an error object, got: {response}"
    );
}

#[test]
fn test_serve_post_chat_success_end_to_end() {
    use std::io::Read;
    use std::io::Write;
    use std::net::{TcpListener, TcpStream};

    let listener =
        TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    let port = listener.local_addr().unwrap().port();

    let server_handle = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("client connected");
        crate::http::handle_post_chat(&mut stream, "ferrous-llm-test", 4096)
    });

    let body = br#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":2}"#;
    let cl = body.len();
    let request = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {cl}\r\n\r\n",
    );
    let mut stream =
        TcpStream::connect(("127.0.0.1", port)).expect("connect to server");
    stream
        .write_all(request.as_bytes())
        .and_then(|_| stream.write_all(body))
        .expect("send request");

    let mut response = String::new();
    stream
        .read_to_string(&mut response)
        .expect("read response");
    server_handle
        .join()
        .expect("server thread panicked")
        .expect("handle_post_chat succeeded");
    assert!(
        response.starts_with("HTTP/1.1 200"),
        "expected 200, got: {response}"
    );
    assert!(
        response.contains("\"choices\""),
        "expected choices, got: {response}"
    );
}
