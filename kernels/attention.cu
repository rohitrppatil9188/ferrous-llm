#include "common.cuh"

// ============================================================================
// 1. Append K and V (FP32) into FP16 KV Cache
// K_cache / V_cache layout: [max_seq, n_kv_heads, head_dim] (half)
// Grid: (n_kv_heads, B, 1), Block: (head_dim, 1, 1)
// ============================================================================
extern "C" __global__ void kv_cache_update_f16(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    int n_kv_heads,
    int head_dim,
    int start_pos,
    const int* __restrict__ d_pos_ptr,
    int max_seq
) {
    int kh = blockIdx.x;
    int b = blockIdx.y;
    int d = threadIdx.x;
    if (d >= head_dim) return;
    int base_pos = (d_pos_ptr != nullptr) ? d_pos_ptr[0] : start_pos;
    int pos = base_pos + b;
    if (pos >= max_seq) return;

    size_t src_idx = ((size_t)b * n_kv_heads + kh) * head_dim + d;
    size_t dst_idx = ((size_t)pos * n_kv_heads + kh) * head_dim + d;
    k_cache[dst_idx] = __float2half(k_in[src_idx]);
    v_cache[dst_idx] = __float2half(v_in[src_idx]);
}

// ============================================================================
// 2. GQA Online-Softmax Attention (FlashDecoding-style single-pass)
// Supports:
//   - Arbitrary GQA ratio (n_q_heads / n_kv_heads)
//   - head_dim = 64, 128, or 256 (Qwen4!)
//   - Optional sliding window & attention sinks
//   - Optional FUSED Q8_1 direct output quantization (`out_q8 != nullptr`, eliminates quantize_q8_1 launch!)
//   - Optional output gate (`out_gate != nullptr`, Qwen4 gated attention: out *= sigmoid(out_gate)!)
// Grid: (n_q_heads, B, 1), Block: (128, 1, 1) -> 4 warps cooperate over sequence length
// ============================================================================
// Keep the four original, interleaved online softmax chains in exactly
// the same order. Fetch several independent rows before waiting on a dot
// product. The tail is scalar and cannot read beyond the causal boundary.
template<int R, int N>
__device__ __forceinline__ void gqa_rows(
    const __half* K, const __half* V, const float* Q, int start, int end,
    int lane, size_t stride, size_t off, float scale, float& m, float& l, float* acc
) {
    float query[R], sum[R];
    #pragma unroll
    for (int r=0;r<R;++r) { query[r]=Q[lane+32*r]; sum[r]=0.f; }
    int t=start;
    for (; t+4*(N-1)<=end; t+=4*N) {
        float keys[N][R], values[N][R];
        #pragma unroll
        for (int i=0;i<N;++i) {
            size_t row=(size_t)(t+4*i)*stride+off+lane;
            #pragma unroll
            for (int r=0;r<R;++r) {
                keys[i][r]=__half2float(K[row+32*r]);
                values[i][r]=__half2float(V[row+32*r]);
            }
        }
        #pragma unroll
        for (int i=0;i<N;++i) {
            float dot=0.f;
            #pragma unroll
            for (int r=0;r<R;++r) dot=fmaf(query[r],keys[i][r],dot);
            float score=__shfl_sync(0xffffffffu,warp_reduce_sum(dot),0)*scale;
            float top=fmaxf(m,score);
            float alpha=expf(m-top), p=expf(score-top);
            l=l*alpha+p;
            #pragma unroll
            for (int r=0;r<R;++r) sum[r]=fmaf(p,values[i][r],sum[r]*alpha);
            m=top;
        }
    }
    for (; t<=end;t+=4) {
        size_t row=(size_t)t*stride+off+lane;
        float dot=0.f;
        #pragma unroll
        for (int r=0;r<R;++r) dot=fmaf(query[r],__half2float(K[row+32*r]),dot);
        float score=__shfl_sync(0xffffffffu,warp_reduce_sum(dot),0)*scale;
        float top=fmaxf(m,score);
        float alpha=expf(m-top), p=expf(score-top);
        l=l*alpha+p;
        #pragma unroll
        for (int r=0;r<R;++r) sum[r]=fmaf(p,__half2float(V[row+32*r]),sum[r]*alpha);
        m=top;
    }
    #pragma unroll
    for (int r=0;r<R;++r) acc[r]=sum[r];
}

template<bool Tiled>
__device__ __forceinline__ void gqa_impl(
    const float* __restrict__ Q,         // [B, n_q_heads, head_dim]
    const __half* __restrict__ K_cache,  // [max_seq, n_kv_heads, head_dim]
    const __half* __restrict__ V_cache,  // [max_seq, n_kv_heads, head_dim]
    const float* __restrict__ sinks,     // optional [n_q_heads] or nullptr
    const float* __restrict__ out_gate,  // optional [B, n_q_heads, head_dim] (Qwen4 sigmoid gate!)
    float* __restrict__ out,             // [B, n_q_heads, head_dim] (optional if out_q8 != nullptr)
    block_q8_1* __restrict__ out_q8,     // optional [B, n_q_heads * (head_dim / 32)] fused Q8_1!
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int start_pos,
    const int* __restrict__ d_pos_ptr,
    int window_size,
    float scale,
    float softcap
) {
    int qh = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int base_pos = (d_pos_ptr != nullptr) ? d_pos_ptr[0] : start_pos;
    int cur_pos = base_pos + b;
    int t_start = 0;
    if (window_size > 0 && cur_pos + 1 > window_size) {
        t_start = cur_pos + 1 - window_size;
    }
    int kv_group = n_q_heads / n_kv_heads;
    int kh = qh / kv_group;

    // Load Q vector into shared memory (head_dim <= 256)
    __shared__ float s_q[256];
    const float* q_ptr = Q + ((size_t)b * n_q_heads + qh) * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        s_q[d] = q_ptr[d];
    }
    __syncthreads();

    // Each warp maintains its own online softmax state (supports head_dim up to 256 -> reps <= 8)
    float m_w = -1e30f;
    float l_w = 0.0f;
    float o_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int reps = (head_dim + 31) >> 5; // 2 for 64, 4 for 128, 8 for 256

    size_t kv_stride = (size_t)n_kv_heads * head_dim;
    size_t kh_off = (size_t)kh * head_dim;

    if (Tiled && head_dim==64 && softcap<=0.f) {
        gqa_rows<2,8>(K_cache,V_cache,s_q,t_start+warp_id,cur_pos,lane,kv_stride,kh_off,scale,m_w,l_w,o_reg);
    } else if (Tiled && head_dim==128 && softcap<=0.f) {
        gqa_rows<4,4>(K_cache,V_cache,s_q,t_start+warp_id,cur_pos,lane,kv_stride,kh_off,scale,m_w,l_w,o_reg);
    } else for (int t = t_start + warp_id; t <= cur_pos; t += 4) {
        const __half* k_ptr = K_cache + (size_t)t * kv_stride + kh_off;
        const __half* v_ptr = V_cache + (size_t)t * kv_stride + kh_off;

        float dot = 0.0f;
        for (int r = 0; r < reps; ++r) {
            int d = lane + (r << 5);
            if (d < head_dim) {
                dot = fmaf(s_q[d], __half2float(k_ptr[d]), dot);
            }
        }
        dot = warp_reduce_sum(dot);
        float score = __shfl_sync(0xffffffffu, dot, 0) * scale;
        if (softcap > 0.0f) {
            score = softcap * tanhf(score / softcap);
        }

        float m_new = fmaxf(m_w, score);
        float alpha = expf(m_w - m_new);
        float p = expf(score - m_new);
        l_w = l_w * alpha + p;
        for (int r = 0; r < reps; ++r) {
            int d = lane + (r << 5);
            if (d < head_dim) {
                o_reg[r] = fmaf(p, __half2float(v_ptr[d]), o_reg[r] * alpha);
            }
        }
        m_w = m_new;
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4 * 256];

    if (lane == 0) {
        s_m[warp_id] = m_w;
        s_l[warp_id] = l_w;
    }
    for (int r = 0; r < reps; ++r) {
        int d = lane + (r << 5);
        if (d < head_dim) {
            s_o[warp_id * 256 + d] = o_reg[r];
        }
    }
    __syncthreads();

    float m_global = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    float sink_val = (sinks != nullptr) ? sinks[qh] : -1e30f;
    if (sinks != nullptr) {
        m_global = fmaxf(m_global, sink_val);
    }

    float w0 = (s_l[0] > 0.0f) ? expf(s_m[0] - m_global) : 0.0f;
    float w1 = (s_l[1] > 0.0f) ? expf(s_m[1] - m_global) : 0.0f;
    float w2 = (s_l[2] > 0.0f) ? expf(s_m[2] - m_global) : 0.0f;
    float w3 = (s_l[3] > 0.0f) ? expf(s_m[3] - m_global) : 0.0f;
    float l_global = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
    if (sinks != nullptr) {
        l_global += expf(sink_val - m_global);
    }
    float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

    size_t head_base = ((size_t)b * n_q_heads + qh) * head_dim;
    const float* gate_ptr = (out_gate != nullptr) ? (out_gate + head_base) : nullptr;
    float* out_ptr = (out != nullptr) ? (out + head_base) : nullptr;

    // Each warp handles 32-elem Q8_1 sub-blocks in contiguous chunks (warp_id + 4*iter)
    int n_sub = head_dim >> 5; // 2 for 64, 4 for 128, 8 for 256
    for (int sb = warp_id; sb < n_sub; sb += 4) {
        int d = (sb << 5) + lane;
        float val = (s_o[0 * 256 + d] * w0
                   + s_o[1 * 256 + d] * w1
                   + s_o[2 * 256 + d] * w2
                   + s_o[3 * 256 + d] * w3) * inv_l;
        if (gate_ptr != nullptr) {
            float gv = gate_ptr[d];
            val *= 1.0f / (1.0f + expf(-gv));
        }
        if (out_ptr != nullptr) {
            out_ptr[d] = val;
        }
        if (out_q8 != nullptr) {
            float amax = warp_reduce_max(fabsf(val));
            amax = __shfl_sync(0xffffffffu, amax, 0);
            float q_d = amax / 127.0f;
            float inv_d = (q_d > 0.0f) ? (127.0f / amax) : 0.0f;
            int qi = __float2int_rn(val * inv_d);
            qi = max(-127, min(127, qi));
            int isum = warp_reduce_sum_i32(qi);
            block_q8_1* dst = out_q8 + ((size_t)b * n_q_heads + qh) * n_sub + sb;
            dst->qs[lane] = (int8_t)qi;
            if (lane == 0) {
                dst->ds = make_float2(q_d, q_d * (float)isum);
            }
        }
    }
}

extern "C" __global__ void gqa_attention_f16(
    const float* __restrict__ Q,         // [B, n_q_heads, head_dim]
    const __half* __restrict__ K_cache,  // [max_seq, n_kv_heads, head_dim]
    const __half* __restrict__ V_cache,  // [max_seq, n_kv_heads, head_dim]
    const float* __restrict__ sinks,     // optional [n_q_heads] or nullptr
    const float* __restrict__ out_gate,  // optional [B, n_q_heads, head_dim] (Qwen4 sigmoid gate!)
    float* __restrict__ out,             // [B, n_q_heads, head_dim] (optional if out_q8 != nullptr)
    block_q8_1* __restrict__ out_q8,     // optional [B, n_q_heads * (head_dim / 32)] fused Q8_1!
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int start_pos,
    const int* __restrict__ d_pos_ptr,
    int window_size,
    float scale,
    float softcap
) {
    gqa_impl<false>(Q,K_cache,V_cache,sinks,out_gate,out,out_q8,n_q_heads,n_kv_heads,
        head_dim,start_pos,d_pos_ptr,window_size,scale,softcap);
}

extern "C" __global__ void gqa_attention_f16_tiled(
    const float* __restrict__ Q,         // [B, n_q_heads, head_dim]
    const __half* __restrict__ K_cache,  // [max_seq, n_kv_heads, head_dim]
    const __half* __restrict__ V_cache,  // [max_seq, n_kv_heads, head_dim]
    const float* __restrict__ sinks,     // optional [n_q_heads] or nullptr
    const float* __restrict__ out_gate,  // optional [B, n_q_heads, head_dim] (Qwen4 sigmoid gate!)
    float* __restrict__ out,             // [B, n_q_heads, head_dim] (optional if out_q8 != nullptr)
    block_q8_1* __restrict__ out_q8,     // optional [B, n_q_heads * (head_dim / 32)] fused Q8_1!
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int start_pos,
    const int* __restrict__ d_pos_ptr,
    int window_size,
    float scale,
    float softcap
) {
    gqa_impl<true>(Q,K_cache,V_cache,sinks,out_gate,out,out_q8,n_q_heads,n_kv_heads,
        head_dim,start_pos,d_pos_ptr,window_size,scale,softcap);
}

// ============================================================================
// 3. DeepSeek-V2 / V3 / R1 / Moonlight Multi-Head Latent Attention (MLA) Kernels
//    Supports BOTH Absorbed MLA (attn_k_b/attn_v_b, 1-head 576-d KV cache)
//    AND Legacy Unabsorbed MLA (attn_kv_b, H-head 192-d K / 128-d V cache),
//    with exact interleaved YaRN RoPE (`mode = 1`)!
// ============================================================================
__device__ __forceinline__ void mla_yarn_sincos(
    int i,
    float pos,
    int rope_dim,
    float freq_base,
    float freq_scale,
    float yarn_ext_factor,
    float yarn_attn_factor,
    float yarn_beta_fast,
    float yarn_beta_slow,
    int orig_ctx,
    float& c_out,
    float& s_out
) {
    float inv_freq = 1.0f / powf(freq_base, (float)(2 * i) / (float)rope_dim);
    if (yarn_ext_factor > 0.0f && freq_scale < 1.0f) {
        float pi = 3.14159265358979323846f;
        float low = floorf((float)rope_dim * logf((float)orig_ctx / (yarn_beta_fast * 2.0f * pi)) / (2.0f * logf(freq_base)));
        float high = ceilf((float)rope_dim * logf((float)orig_ctx / (yarn_beta_slow * 2.0f * pi)) / (2.0f * logf(freq_base)));
        if (low < 0.0f) low = 0.0f;
        if (high > (float)(rope_dim - 1)) high = (float)(rope_dim - 1);
        float denom = fmaxf(0.001f, high - low);
        float ramp = ((float)i - low) / denom;
        if (ramp < 0.0f) ramp = 0.0f;
        if (ramp > 1.0f) ramp = 1.0f;
        float inv_interp = inv_freq * freq_scale;
        inv_freq = inv_interp * ramp + inv_freq * (1.0f - ramp);
    }
    float angle = pos * inv_freq;
    __sincosf(angle, &s_out, &c_out);
    c_out *= yarn_attn_factor;
    s_out *= yarn_attn_factor;
}

extern "C" __global__ void mla_extract_kv_cmpr_f32(
    const float* __restrict__ kv_cmpr_pe, // [B, kv_lora + rope_dim]
    float* __restrict__ kv_cmpr_out,      // [B, kv_lora]
    int kv_lora,
    int total_stride,
    int B
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * kv_lora;
    if (idx >= total) return;
    int b = idx / kv_lora;
    int d = idx - b * kv_lora;
    kv_cmpr_out[idx] = kv_cmpr_pe[(size_t)b * total_stride + d];
}

// Grid: (n_heads, B, 1), Block: (256, 1, 1)
extern "C" __global__ void mla_split_q_and_rope_f32(
    float* __restrict__ q_full,       // [B, n_heads, nope + rope]
    float* __restrict__ q_nope_hbd,   // [n_heads, B, nope] (nullptr for unabsorbed in-place!)
    float* __restrict__ q_pe_bhr,     // [B, n_heads, rope] (nullptr for unabsorbed in-place!)
    int n_heads,
    int nope,
    int rope_dim,
    int start_pos,
    int B,
    float freq_base,
    float freq_scale,
    float yarn_ext_factor,
    float yarn_attn_factor,
    float yarn_beta_fast,
    float yarn_beta_slow,
    int orig_ctx
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int head_dim_k = nope + rope_dim;
    float* q_src = q_full + ((size_t)b * n_heads + h) * head_dim_k;

    if (q_nope_hbd != nullptr) {
        float* dst_nope = q_nope_hbd + ((size_t)h * B + b) * nope;
        for (int d = tid; d < nope; d += blockDim.x) {
            dst_nope[d] = q_src[d];
        }
    }

    int half_r = rope_dim >> 1;
    if (tid < half_r) {
        float c, s;
        mla_yarn_sincos(
            tid, (float)(start_pos + b), rope_dim, freq_base, freq_scale,
            yarn_ext_factor, yarn_attn_factor, yarn_beta_fast, yarn_beta_slow, orig_ctx,
            c, s
        );
        float x0 = q_src[nope + 2 * tid];
        float x1 = q_src[nope + 2 * tid + 1];
        float y0 = x0 * c - x1 * s;
        float y1 = x0 * s + x1 * c;
        if (q_pe_bhr != nullptr) {
            float* dst_pe = q_pe_bhr + ((size_t)b * n_heads + h) * rope_dim;
            dst_pe[2 * tid] = y0;
            dst_pe[2 * tid + 1] = y1;
        } else {
            q_src[nope + 2 * tid] = y0;
            q_src[nope + 2 * tid + 1] = y1;
        }
    }
}

// Grid: (1, B, 1), Block: (256, 1, 1)
extern "C" __global__ void mla_k_pe_rope_and_cache_absorbed_f16(
    const float* __restrict__ kv_cmpr_norm, // [B, kv_lora]
    const float* __restrict__ kv_cmpr_pe,   // [B, kv_lora + rope_dim]
    __half* __restrict__ k_cache,           // [max_seq, 1, kv_lora + rope_dim]
    int kv_lora,
    int rope_dim,
    int start_pos,
    int max_seq,
    float freq_base,
    float freq_scale,
    float yarn_ext_factor,
    float yarn_attn_factor,
    float yarn_beta_fast,
    float yarn_beta_slow,
    int orig_ctx
) {
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int pos = start_pos + b;
    if (pos >= max_seq) return;
    int stride = kv_lora + rope_dim;
    __half* dst = k_cache + (size_t)pos * stride;
    const float* src_c = kv_cmpr_norm + (size_t)b * kv_lora;
    for (int d = tid; d < kv_lora; d += blockDim.x) {
        dst[d] = __float2half(src_c[d]);
    }
    int half_r = rope_dim >> 1;
    if (tid < half_r) {
        float c, s;
        mla_yarn_sincos(
            tid, (float)pos, rope_dim, freq_base, freq_scale,
            yarn_ext_factor, yarn_attn_factor, yarn_beta_fast, yarn_beta_slow, orig_ctx,
            c, s
        );
        const float* src_pe = kv_cmpr_pe + (size_t)b * stride + kv_lora;
        float x0 = src_pe[2 * tid];
        float x1 = src_pe[2 * tid + 1];
        dst[kv_lora + 2 * tid]     = __float2half(x0 * c - x1 * s);
        dst[kv_lora + 2 * tid + 1] = __float2half(x0 * s + x1 * c);
    }
}

// Grid: (n_heads, B, 1), Block: (256, 1, 1)
extern "C" __global__ void mla_k_pe_rope_and_cache_unabsorbed_f16(
    const float* __restrict__ kv_expanded, // [B, n_heads, nope + v_dim]
    const float* __restrict__ kv_cmpr_pe,  // [B, kv_lora + rope_dim]
    __half* __restrict__ k_cache,          // [max_seq, n_heads, nope + rope_dim]
    __half* __restrict__ v_cache,          // [max_seq, n_heads, v_dim]
    int n_heads,
    int nope,
    int v_dim,
    int kv_lora,
    int rope_dim,
    int start_pos,
    int max_seq,
    float freq_base,
    float freq_scale,
    float yarn_ext_factor,
    float yarn_attn_factor,
    float yarn_beta_fast,
    float yarn_beta_slow,
    int orig_ctx
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int pos = start_pos + b;
    if (pos >= max_seq) return;

    int exp_stride = nope + v_dim;
    int k_stride = nope + rope_dim;
    const float* src_kv = kv_expanded + ((size_t)b * n_heads + h) * exp_stride;
    __half* dst_k = k_cache + ((size_t)pos * n_heads + h) * k_stride;
    __half* dst_v = v_cache + ((size_t)pos * n_heads + h) * v_dim;

    for (int d = tid; d < nope; d += blockDim.x) {
        dst_k[d] = __float2half(src_kv[d]);
    }
    for (int d = tid; d < v_dim; d += blockDim.x) {
        dst_v[d] = __float2half(src_kv[nope + d]);
    }
    int half_r = rope_dim >> 1;
    if (tid < half_r) {
        float c, s;
        mla_yarn_sincos(
            tid, (float)pos, rope_dim, freq_base, freq_scale,
            yarn_ext_factor, yarn_attn_factor, yarn_beta_fast, yarn_beta_slow, orig_ctx,
            c, s
        );
        const float* src_pe = kv_cmpr_pe + (size_t)b * (kv_lora + rope_dim) + kv_lora;
        float x0 = src_pe[2 * tid];
        float x1 = src_pe[2 * tid + 1];
        dst_k[nope + 2 * tid]     = __float2half(x0 * c - x1 * s);
        dst_k[nope + 2 * tid + 1] = __float2half(x0 * s + x1 * c);
    }
}

// Grid: (n_heads, B, 1), Block: (256, 1, 1)
extern "C" __global__ void mla_concat_q_absorbed_f32(
    const float* __restrict__ q_abs_hbd, // [n_heads, B, kv_lora]
    const float* __restrict__ q_pe_bhr,  // [B, n_heads, rope_dim]
    float* __restrict__ q_cur_out,       // [B, n_heads, kv_lora + rope_dim]
    int n_heads,
    int kv_lora,
    int rope_dim,
    int B
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int total_d = kv_lora + rope_dim;
    const float* src_abs = q_abs_hbd + ((size_t)h * B + b) * kv_lora;
    const float* src_pe  = q_pe_bhr  + ((size_t)b * n_heads + h) * rope_dim;
    float* dst = q_cur_out + ((size_t)b * n_heads + h) * total_d;
    for (int d = tid; d < total_d; d += blockDim.x) {
        dst[d] = (d < kv_lora) ? src_abs[d] : src_pe[d - kv_lora];
    }
}

// Generalized MLA Online-Softmax FlashDecoding Attention (handles head_dim_k <= 640, head_dim_v <= 512)
// Grid: (n_q_heads, B, 1), Block: (128, 1, 1)
extern "C" __global__ void mla_attention_f16(
    const float* __restrict__ Q,        // [B, n_q_heads, head_dim_k]
    const __half* __restrict__ K_cache, // [max_seq, n_kv_heads, k_stride]
    const __half* __restrict__ V_cache, // [max_seq, n_kv_heads, v_stride]
    float* __restrict__ out,            // [n_q_heads, B, head_dim_v] if out_hbd else [B, n_q_heads, head_dim_v]
    int n_q_heads,
    int n_kv_heads,
    int head_dim_k,
    int head_dim_v,
    int k_stride,
    int v_stride,
    int start_pos,
    int B,
    float scale,
    int out_hbd
) {
    int qh = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int cur_pos = start_pos + b;
    int kv_group = n_q_heads / n_kv_heads;
    int kh = qh / kv_group;

    __shared__ float s_q[640];
    const float* q_ptr = Q + ((size_t)b * n_q_heads + qh) * head_dim_k;
    for (int d = tid; d < head_dim_k; d += blockDim.x) {
        s_q[d] = q_ptr[d];
    }
    __syncthreads();

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o_reg[16];
    int reps_k = (head_dim_k + 31) >> 5;
    int reps_v = (head_dim_v + 31) >> 5;
    for (int r = 0; r < reps_v; ++r) {
        o_reg[r] = 0.0f;
    }

    size_t k_row_stride = (size_t)n_kv_heads * k_stride;
    size_t v_row_stride = (size_t)n_kv_heads * v_stride;
    size_t kh_k_off = (size_t)kh * k_stride;
    size_t kh_v_off = (size_t)kh * v_stride;

    for (int t = warp_id; t <= cur_pos; t += 4) {
        const __half* k_ptr = K_cache + (size_t)t * k_row_stride + kh_k_off;
        const __half* v_ptr = V_cache + (size_t)t * v_row_stride + kh_v_off;

        float dot = 0.0f;
        for (int r = 0; r < reps_k; ++r) {
            int d = lane + (r << 5);
            if (d < head_dim_k) {
                dot = fmaf(s_q[d], __half2float(k_ptr[d]), dot);
            }
        }
        dot = warp_reduce_sum(dot);
        float score = __shfl_sync(0xffffffffu, dot, 0) * scale;

        float m_new = fmaxf(m_w, score);
        float alpha = expf(m_w - m_new);
        float p = expf(score - m_new);
        l_w = l_w * alpha + p;
        for (int r = 0; r < reps_v; ++r) {
            int d = lane + (r << 5);
            if (d < head_dim_v) {
                o_reg[r] = fmaf(p, __half2float(v_ptr[d]), o_reg[r] * alpha);
            }
        }
        m_w = m_new;
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4 * 512];

    if (lane == 0) {
        s_m[warp_id] = m_w;
        s_l[warp_id] = l_w;
    }
    for (int r = 0; r < reps_v; ++r) {
        int d = lane + (r << 5);
        if (d < head_dim_v) {
            s_o[warp_id * 512 + d] = o_reg[r];
        }
    }
    __syncthreads();

    float m_global = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    float w0 = (s_l[0] > 0.0f) ? expf(s_m[0] - m_global) : 0.0f;
    float w1 = (s_l[1] > 0.0f) ? expf(s_m[1] - m_global) : 0.0f;
    float w2 = (s_l[2] > 0.0f) ? expf(s_m[2] - m_global) : 0.0f;
    float w3 = (s_l[3] > 0.0f) ? expf(s_m[3] - m_global) : 0.0f;
    float l_global = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
    float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

    float* out_ptr = out_hbd
        ? (out + ((size_t)qh * B + b) * head_dim_v)
        : (out + ((size_t)b * n_q_heads + qh) * head_dim_v);

    for (int d = tid; d < head_dim_v; d += blockDim.x) {
        out_ptr[d] = (s_o[0 * 512 + d] * w0
                    + s_o[1 * 512 + d] * w1
                    + s_o[2 * 512 + d] * w2
                    + s_o[3 * 512 + d] * w3) * inv_l;
    }
}

extern "C" __global__ void mla_permute_hbd_to_bhd_f32(
    const float* __restrict__ src_hbd, // [H, B, D]
    float* __restrict__ dst_bhd,       // [B, H, D]
    int H,
    int B,
    int D
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * H * D;
    if (idx >= total) return;
    int d = idx % D;
    int bh = idx / D;
    int h = bh % H;
    int b = bh / H;
    dst_bhd[idx] = src_hbd[((size_t)h * B + b) * D + d];
}

