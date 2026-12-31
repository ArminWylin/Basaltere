// src/models/qwen4exp/kernels/qsa_tail.cu - the QSA tail correction's two kernels (qsa_tail.hpp).
//
// Block layout. One block per (query row, query head) for the merge, 256 threads = head_dim, thread t owning
// dimension t: the score pass splits the row's selected cells over the block's 8 warps (a warp holds 8 dimensions
// per lane, as the decode attention does), the statistics' two matrix-vector products are one row per thread, and
// the merge writes dimension t. The accumulation kernel is one block per (row tile, KV head).
#include "basalt/models/qwen4exp/kernels/qsa_tail.hpp"

#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/kernels/packed_byte.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>

namespace basalt::kernels {
namespace {

constexpr int HD = 256;   // the geometry the kernels are written for (the caller checks s.head_dim == 256)
constexpr int THREADS = HD;
constexpr int WARPS = THREADS / 32;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float bf16_at(const uint16_t* p, int64_t i) {
    const uint32_t bits = (uint32_t) p[i] << 16;
    return __uint_as_float(bits);
}

// 8 consecutive values of one K row, dimensions [d0, d0+8): fp16, int8 (+per-64 scale) or nvfp4 (E2M1 + E4M3/16).
template <int KV_MODE>
__device__ __forceinline__ void k_load8(const QsaAttnPools& p, long long row, int d0, float* out) {
    if constexpr (KV_MODE == 0) {
        const uint16_t* base = p.k_pool + row * HD + d0;
        const uint4 raw = *reinterpret_cast<const uint4*>(base);
        const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(h2[j]);
            out[2 * j] = f.x;
            out[2 * j + 1] = f.y;
        }
    } else if constexpr (KV_MODE == 1) {
        const int8_t* codes = p.k_q + row * HD + d0;
        const uint16_t sbits = p.k_scale[row * (HD / KV_Q8_GROUP) + d0 / KV_Q8_GROUP];
        const float sc0 = __half2float(__ushort_as_half(sbits));
        const float sc = isfinite(sc0) ? sc0 : 0.0f;
        const uint2 raw = *reinterpret_cast<const uint2*>(codes);
#pragma unroll
        for (int j = 0; j < 8; ++j) out[j] = (float) packed_s8(j < 4 ? raw.x : raw.y, j & 3) * sc;
    } else if constexpr (KV_MODE == 4) {
        constexpr int bytes_per_head = (HD / QK4_0) * (int) sizeof(block_q4_0);
        const int b = d0 / QK4_0, rem = d0 % QK4_0;
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.k_q4 + row * bytes_per_head) + b;
        const float d = kv4_e4m3_value(rem < 16 ? (blk->d & 0xffu) : (blk->d >> 8)) * 16384.0f;
        const uint8_t* bytes = blk->qs + ((rem == 0 || rem == 16) ? 0 : 8);
        if (rem < 16) {
#pragma unroll
            for (int k = 0; k < 8; ++k) out[k] = kv4_e2m1_value14(bytes[k] & 0x0Fu) * d;
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) out[k] = kv4_e2m1_value14(bytes[k] >> 4) * d;
        }
    }
}

// ---- accumulation: n, sum_k, sum_v (+ diag for var, + S_kk/S_kvT for gaussian) ----

template <bool DIAG>
__global__ void __launch_bounds__(THREADS) tail_accum_vec_kernel(float* __restrict__ stats, const void* __restrict__ k,
                                                                 const void* __restrict__ v, int64_t rows, int n_kv_heads,
                                                                 int64_t stride, bool bf16) {
    const int kvh = blockIdx.x, t = threadIdx.x;
    const uint16_t* kb = (const uint16_t*) k;
    const uint16_t* vb = (const uint16_t*) v;
    const float* kf = (const float*) k;
    const float* vf = (const float*) v;
    float sk = 0.0f, sv = 0.0f, kk = 0.0f, vk = 0.0f;
    for (int64_t i = 0; i < rows; ++i) {
        const int64_t at = (i * n_kv_heads + kvh) * HD + t;
        const float kx = bf16 ? bf16_at(kb, at) : kf[at];
        const float vx = bf16 ? bf16_at(vb, at) : vf[at];
        sk += kx;
        sv += vx;
        if constexpr (DIAG) {
            kk += kx * kx;
            vk += kx * vx;
        }
    }
    float* st = stats + (int64_t) kvh * stride;
    if (t == 0) st[0] += (float) rows;
    st[4 + t] += sk;
    st[4 + HD + t] += sv;
    if constexpr (DIAG) {
        st[4 + 2 * HD + t] += kk;
        st[4 + 3 * HD + t] += vk;
    }
}

// Gaussian: one block per (8-dimension tile of the matrices' row index, KV head); thread t is matrix column t.
// A tile owns rows [a0, a0+8) of both S_kk and S_kvT (S_kvT[row][col] = sum_i k_i[row] v_i[col], so the block's
// `a` index is the COLUMN of S_kvT and the row of S_kk; the memory written is 8 contiguous floats per thread).
__global__ void __launch_bounds__(THREADS) tail_accum_mat_kernel(float* __restrict__ stats, const void* __restrict__ k,
                                                                 const void* __restrict__ v, int64_t rows, int n_kv_heads,
                                                                 bool bf16) {
    const int kvh = blockIdx.y, tile = blockIdx.x, t = threadIdx.x;
    const int a0 = tile * 8;
    const uint16_t* kb = (const uint16_t*) k;
    const uint16_t* vb = (const uint16_t*) v;
    const float* kf = (const float*) k;
    const float* vf = (const float*) v;
    __shared__ float sk[HD], sv[HD];
    float acc_kk[8], acc_vk[8];
#pragma unroll
    for (int a = 0; a < 8; ++a) acc_kk[a] = acc_vk[a] = 0.0f;
    for (int64_t i = 0; i < rows; ++i) {
        const int64_t at = (i * n_kv_heads + kvh) * HD + t;
        sk[t] = bf16 ? bf16_at(kb, at) : kf[at];
        sv[t] = bf16 ? bf16_at(vb, at) : vf[at];
        __syncthreads();
        const float kt = sk[t];   // thread t is column t: k_i[t] for S_kk, and the "v" column for S_kvT
        const float vt = sv[t];
#pragma unroll
        for (int a = 0; a < 8; ++a) {
            acc_kk[a] += kt * sk[a0 + a];
            acc_vk[a] += vt * sk[a0 + a];
        }
        __syncthreads();
    }
    const int64_t stride = qsa_tail_head_stride(kQsaTailGaussian, HD);
    float* st = stats + (int64_t) kvh * stride;
    const int64_t kk0 = 4 + 2 * HD, vk0 = kk0 + (int64_t) HD * HD;
    // S_kk[a0+a][t] += sum_i k_i[a0+a] k_i[t];  S_kvT[a0+a][t] += sum_i k_i[a0+a] v_i[t]
#pragma unroll
    for (int a = 0; a < 8; ++a) {
        st[kk0 + (int64_t) (a0 + a) * HD + t] += acc_kk[a];
        st[vk0 + (int64_t) (a0 + a) * HD + t] += acc_vk[a];
    }
}

// ---- the merge: one block per (query row, KV head), the tail token for each of its query heads ----

// In-place 256-point orthonormal FWHT over shared memory (scratch `tmp`), one butterfly per thread per round.
__device__ __forceinline__ void fwht256_smem(float* x, float* tmp, int t) {
    constexpr float kScale = 0.0625f;   // 1 / sqrt(256)
    float* src = x;
    float* dst = tmp;
    for (int h = 1; h < HD; h <<= 1) {
        const float a = src[t], b = src[t ^ h];
        dst[t] = (t & h) ? (b - a) : (a + b);
        float* sw = src; src = dst; dst = sw;
        __syncthreads();
    }
    if (src != x) {
        x[t] = src[t] * kScale;
        __syncthreads();
    } else {
        x[t] *= kScale;
        __syncthreads();
    }
}

// One dimension of one stored K row (thread t reads dimension t), per KV format.
template <int KV_MODE>
__device__ __forceinline__ float k_load1(const QsaAttnPools& p, long long row, int t) {
    if constexpr (KV_MODE == 0) {
        return __half2float(__ushort_as_half(p.k_pool[row * HD + t]));
    } else if constexpr (KV_MODE == 1) {
        const float sc0 = __half2float(__ushort_as_half(p.k_scale[row * (HD / KV_Q8_GROUP) + t / KV_Q8_GROUP]));
        return (float) p.k_q[row * HD + t] * (isfinite(sc0) ? sc0 : 0.0f);
    } else {
        constexpr int bytes_per_head = (HD / QK4_0) * (int) sizeof(block_q4_0);
        const int b = t / QK4_0, rem = t % QK4_0;
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.k_q4 + row * bytes_per_head) + b;
        const float d = kv4_e4m3_value(rem < 16 ? (blk->d & 0xffu) : (blk->d >> 8)) * 16384.0f;
        const uint8_t byte = blk->qs[rem % 16];
        const uint32_t nib = rem < 16 ? (byte & 0x0Fu) : (byte >> 4);
        return kv4_e2m1_value14(nib) * d;
    }
}

constexpr int MAXG = 12;   // query heads per KV head (Flash-Next 24/2, Qwen4-35B-A3B 16/2)
constexpr int HBATCH = 8;  // selected cells staged per shared-memory round

// G is the compile-time query-heads-per-KV-head so every per-head accumulator stays in registers.
template <int KV_MODE, int G>
__global__ void __launch_bounds__(THREADS) tail_merge_kernel(QsaAttnPools p, const float* __restrict__ stats, int mode,
                                                             const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                                                             int64_t cap, const void* __restrict__ q,
                                                             const void* __restrict__ gate, void* __restrict__ attn,
                                                             bool out_f16, bool q_bf16, float* __restrict__ out_w,
                                                             float* __restrict__ out_bhat, int n_head, int n_kv_heads,
                                                             int page_size) {
    constexpr int NHW = (G + WARPS - 1) / WARPS;   // heads a warp owns (1, or 2 for 12 over 8 warps)
    const int64_t row = blockIdx.x;
    const int kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int h0 = kvh * G;
    const int n_kv = steps[row * kStepCount + kStepNKv];
    const int width = steps[row * kStepCount + kStepWidth];
    if (n_kv <= width) return;   // nothing skipped: exact no-op (no store)
    const int64_t stride = qsa_tail_head_stride(mode, HD);
    const float* st = stats + (int64_t) kvh * stride;
    const float n_far = st[0];
    if (!(n_far > 0.0f)) return;   // no statistics yet (the prefix was empty)

    __shared__ __align__(16) float sq[MAXG][HD];      // the KV head's queries, un-rotated
    __shared__ __align__(16) float sq_rot[MAXG][HD];  // their Hadamard image (NVFP4 pools only)
    __shared__ __align__(16) float sk[HBATCH][HD];    // the staged K rows of this round
    __shared__ __align__(16) float tmp[HD];
    __shared__ float s_head[3 * MAXG][WARPS];         // per (head, quantity) warp partials
    __shared__ float s_mu[MAXG], s_var[MAXG], s_sum[MAXG], s_cut[MAXG], s_lz[MAXG], s_kf[MAXG], s_w[MAXG];
    __shared__ float s_lzr[MAXG];

    // ---- the queries (and the gate later, read straight from global): one head per (warp, warp step) ----
    for (int hh = 0; hh < G; ++hh) {
        if (KV_MODE == 4) sq_rot[hh][t] = 0.0f;
    }
    {
        const int64_t base = (row * n_head + h0) * HD + t;
        for (int hh = 0; hh < G; ++hh) {
            const int64_t at = base + (int64_t) hh * HD;
            sq[hh][t] = q_bf16 ? bf16_at((const uint16_t*) q, at) : ((const float*) q)[at];
            if (KV_MODE == 4) sq_rot[hh][t] = sq[hh][t];
        }
    }
    __syncthreads();
    if (KV_MODE == 4)
        for (int hh = 0; hh < G; ++hh) fwht256_smem(sq_rot[hh], tmp, t);   // the stored NVFP4 keys are rotated

    // ---- the score pass over the row's selected cells: warp i*WARPS+warp owns one query head ----
    float m_reg[NHW], l_reg[NHW], min_reg[NHW];
#pragma unroll
    for (int i = 0; i < NHW; ++i) {
        m_reg[i] = -FLT_MAX;
        l_reg[i] = 0.0f;
        min_reg[i] = FLT_MAX;
    }
    const int32_t* rid = ids + row * cap;
    for (int c0 = 0; c0 < width; c0 += HBATCH) {
        const int nb = min(HBATCH, width - c0);
        // Unrolled to a compile-time bound so the batch's page-table and row loads issue together.
#pragma unroll
        for (int j = 0; j < HBATCH; ++j) {
            float v = 0.0f;
            if (j < nb) {   // thread t loads dimension t of cell c0 + j
                const long long r = kv_row_for_cell(p, rid[c0 + j], kvh, page_size, n_kv_heads);
                if (r >= 0 && !kv_row_in_host(r)) v = k_load1<KV_MODE>(p, kv_row_at(r), t);
            }
            sk[j][t] = v;
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < NHW; ++i) {
            const int hh = warp + i * WARPS;
            if (hh < G) {
                const float* qv = (KV_MODE == 4) ? sq_rot[hh] : sq[hh];
                const float4 qa = *reinterpret_cast<const float4*>(&qv[lane * 8]);
                const float4 qb = *reinterpret_cast<const float4*>(&qv[lane * 8 + 4]);
#pragma unroll
                for (int j = 0; j < HBATCH; ++j) {
                    if (j >= nb) break;
                    const float4 ka = *reinterpret_cast<const float4*>(&sk[j][lane * 8]);
                    const float4 kb = *reinterpret_cast<const float4*>(&sk[j][lane * 8 + 4]);
                    float s = ka.x * qa.x + ka.y * qa.y + ka.z * qa.z + ka.w * qa.w +
                              kb.x * qb.x + kb.y * qb.y + kb.z * qb.z + kb.w * qb.w;
                    s = warp_sum(s) * (1.0f / 16.0f);   // / sqrt(256)
                    const float mn = fmaxf(m_reg[i], s);
                    l_reg[i] = l_reg[i] * __expf(m_reg[i] - mn) + __expf(s - mn);
                    m_reg[i] = mn;
                    min_reg[i] = fminf(min_reg[i], s);
                }
            }
        }
        __syncthreads();
    }
    // the score pass's per-head log Z_read and cut (into shared, by the warp that owns the head)
#pragma unroll
    for (int i = 0; i < NHW; ++i) {
        const int hh = warp + i * WARPS;
        if (hh < G && lane == 0) {
            s_lzr[hh] = l_reg[i] > 0.0f ? m_reg[i] + logf(l_reg[i]) : -FLT_MAX;
            s_cut[hh] = min_reg[i];
        }
    }
    __syncthreads();

    // ---- the statistics: mean key, mean value, sigma^2 and kappa for every head of this KV head ----
    const float inv_n = 1.0f / n_far;
    const float kbar = st[4 + t] * inv_n;
    const float vbar = st[4 + HD + t] * inv_n;
    float qs[G], y[G], kw[G];
#pragma unroll
    for (int hh = 0; hh < G; ++hh) {
        qs[hh] = sq[hh][t] * 0.0625f;   // q / sqrt(256)
        y[hh] = 0.0f;
        kw[hh] = 0.0f;
    }
    if (mode == kQsaTailGaussian) {
        const float4* rkk = reinterpret_cast<const float4*>(st + 4 + 2 * HD + (int64_t) t * HD);
        const float4* rvk = reinterpret_cast<const float4*>(st + 4 + 2 * HD + (int64_t) HD * HD + (int64_t) t * HD);
        for (int b4 = 0; b4 < HD / 4; ++b4) {
            const float4 a = rkk[b4], c = rvk[b4];   // both matrices read ONCE for all G heads
#pragma unroll
            for (int hh = 0; hh < G; ++hh) {
                const float4 q4 = reinterpret_cast<const float4*>(sq[hh])[b4];
                y[hh] += (a.x * q4.x + a.y * q4.y + a.z * q4.z + a.w * q4.w) * 0.0625f;
                kw[hh] += (c.x * q4.x + c.y * q4.y + c.z * q4.z + c.w * q4.w) * 0.0625f;
            }
        }
    } else if (mode == kQsaTailVar) {
        const float dk = st[4 + 2 * HD + t] * inv_n - kbar * kbar;
        const float dv = st[4 + 3 * HD + t] * inv_n - vbar * kbar;
#pragma unroll
        for (int hh = 0; hh < G; ++hh) {
            y[hh] = dk * qs[hh] * qs[hh];
            kw[hh] = dv * qs[hh];
        }
    }
#pragma unroll
    for (int hh = 0; hh < G; ++hh) {
        const float mu_c = warp_sum(qs[hh] * kbar);
        const float var_c = warp_sum(mode == kQsaTailVar ? y[hh] : qs[hh] * y[hh] * inv_n);
        const float sv_c = warp_sum(qs[hh] * vbar);
        if (lane == 0) {
            s_head[hh * 3 + 0][warp] = mu_c;
            s_head[hh * 3 + 1][warp] = var_c;
            s_head[hh * 3 + 2][warp] = sv_c;
        }
    }
    __syncthreads();
    if (t < 3 * G) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) s += s_head[t][w];
        const int hh = t / 3, kind = t % 3;
        if (kind == 0) s_mu[hh] = s;
        else if (kind == 1) s_var[hh] = s;
        else s_sum[hh] = s;
    }
    __syncthreads();
    if (t < G) {   // the per-head moments and the merged weight
        const int hh = t;
        float mu = s_mu[hh];
        float var = fmaxf(mode == kQsaTailVar ? s_var[hh] : s_var[hh] - mu * mu, 0.0f);
        float lz = 0.0f, kf = 0.0f;
        qsa_tail_moments(mode, (float) (n_kv - width), n_far, mu, var, s_cut[hh], &lz, &kf);
        s_lz[hh] = lz;
        s_kf[hh] = kf;
        const float d = s_lzr[hh] - lz;
        s_w[hh] = d > 88.0f ? 0.0f : d < -88.0f ? 1.0f : 1.0f / (1.0f + expf(d));
    }
    __syncthreads();

    // ---- the merged rows: dimension t of every head of this KV head ----
#pragma unroll
    for (int hh = 0; hh < G; ++hh) {
        const float w = s_w[hh];
        const float kf = s_kf[hh], sum = s_sum[hh];
        float bhat;
        if (mode == kQsaTailMean) bhat = vbar;
        else if (mode == kQsaTailVar) bhat = vbar + (st[4 + 3 * HD + t] * inv_n - vbar * kbar) * qs[hh];
        else bhat = vbar + (kw[hh] * inv_n - kbar * sum) * kf;
        const int64_t at = (row * n_head + h0 + hh) * HD + t;
        if (out_bhat != nullptr) out_bhat[at] = bhat;
        if (out_w != nullptr && t == 0) out_w[row * n_head + h0 + hh] = w;
        if (!(w > 0.0f) || !isfinite(w)) continue;   // weight 0: leave the row bitwise as it was
        float g = 1.0f;
        if (gate != nullptr) {
            const float gv = q_bf16 ? bf16_at((const uint16_t*) gate, at) : ((const float*) gate)[at];
            g = 1.0f / (1.0f + expf(-gv));
        }
        const float a = out_f16 ? __half2float(__ushort_as_half(((uint16_t*) attn)[at])) : ((float*) attn)[at];
        float o = a + w * (g * bhat - a);
        if (!isfinite(o)) o = a;
        if (out_f16) ((uint16_t*) attn)[at] = (uint16_t) __half_as_ushort(__float2half(o));
        else ((float*) attn)[at] = o;
    }
}

int kv_mode_of(const QsaAttnPools& p) {
    if (p.k_pool != nullptr) return 0;
    if (p.k_q != nullptr) return 1;
    if (p.k_q4 != nullptr) return 4;
    return -1;
}

}  // namespace

void qsa_tail_accum(float* stats, int mode, const QsaShapes& s, const void* k, const void* v, int64_t rows, bool bf16,
                    void* stream) {
    if (stats == nullptr || mode == kQsaTailOff || rows <= 0 || s.head_dim != HD || s.n_head_kv <= 0) return;
    cudaStream_t cs = (cudaStream_t) stream;
    const int nkv = (int) s.n_head_kv;
    const int64_t stride = qsa_tail_head_stride(mode, HD);
    if (mode == kQsaTailGaussian) {   // the two matrices, plus the count and the two vectors the same head keeps
        dim3 g((unsigned) (HD / 8), (unsigned) nkv);
        tail_accum_mat_kernel<<<g, THREADS, 0, cs>>>(stats, k, v, rows, nkv, bf16);
        tail_accum_vec_kernel<false><<<(unsigned) nkv, THREADS, 0, cs>>>(stats, k, v, rows, nkv, stride, bf16);
    } else if (mode == kQsaTailVar) {
        tail_accum_vec_kernel<true><<<(unsigned) nkv, THREADS, 0, cs>>>(stats, k, v, rows, nkv, stride, bf16);
    } else if (mode == kQsaTailMean) {
        tail_accum_vec_kernel<false><<<(unsigned) nkv, THREADS, 0, cs>>>(stats, k, v, rows, nkv, stride, bf16);
    }
}

void qsa_tail_merge(const QsaAttnPools& pools, const float* stats, int mode, const QsaShapes& s, const int32_t* ids,
                    const int32_t* steps, int64_t cap, int64_t n_rows, const void* q, const void* gate, void* attn,
                    bool out_f16, bool q_bf16, void* stream, float* out_w, float* out_bhat) {
    if (stats == nullptr || mode == kQsaTailOff || n_rows <= 0 || cap <= 0 || s.head_dim != HD || s.n_head <= 0 ||
        s.n_head_kv <= 0 || pools.host_block0 > 0)
        return;
    const int kvm = kv_mode_of(pools);
    if (kvm < 0) return;
    const int nh = (int) s.n_head, nkv = (int) s.n_head_kv, ps = (int) s.page_size;
    if (nh % nkv != 0) return;
    const int g = nh / nkv;
    if (g != 8 && g != 12) return;   // the compiled query-heads-per-KV-head widths
    dim3 gr((unsigned) n_rows, (unsigned) nkv);
    cudaStream_t cs = (cudaStream_t) stream;
    const auto launch = [&](auto kern) {
        kern<<<gr, THREADS, 0, cs>>>(pools, stats, mode, ids, steps, cap, q, gate, attn, out_f16, q_bf16, out_w,
                                     out_bhat, nh, nkv, ps);
    };
    if (kvm == 0) {
        if (g == 8) launch(tail_merge_kernel<0, 8>); else launch(tail_merge_kernel<0, 12>);
    } else if (kvm == 1) {
        if (g == 8) launch(tail_merge_kernel<1, 8>); else launch(tail_merge_kernel<1, 12>);
    } else {
        if (g == 8) launch(tail_merge_kernel<4, 8>); else launch(tail_merge_kernel<4, 12>);
    }
}

}  // namespace basalt::kernels
