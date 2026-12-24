// src/kernels/cuda/iq_kernels_ada.cuh - the env-gated (BASALT_ADA_IMMA_U4_G64 / BASALT_ADA_LM31_ROT) rotated
// IMMA-U4-G64 and LM_31 W4A8 native expert decode kernels, included inside iq_kernels.cu's anonymous namespace.
// Ported from JeusChrit/Basalt-Adabess (7d561deac, 9da1dd59c, a76ad4132, abf66c2c5).
#pragma once

#include <cstdlib>

inline bool ada_imma_u4_g64_dec_on() {
    static const bool v = []() {
#ifdef _MSC_VER
        char* e = nullptr; size_t len = 0;
        bool on = (_dupenv_s(&e, &len, "BASALT_ADA_IMMA_U4_G64") == 0 && e != nullptr && e[0] != '\0' && e[0] != '0');
        std::free(e);
        return on;
#else
        const char* e = std::getenv("BASALT_ADA_IMMA_U4_G64");
        return e && e[0] != '\0' && e[0] != '0';
#endif
    }();
    return v;
}


// Exact q8_1 store for rotated u4 decode: stores d * sum(q8) in ds.y to eliminate zp cancellation mismatch (+8 dB).
__device__ __forceinline__ void imma_q8_1_store_exact(const float xi, block_q8_1* __restrict__ y, const long long i) {
    float amax = fabsf(xi);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = q8_1_finite(amax / 127.0f);
    const int8_t q = q8_1_quant(xi, d, amax);
    int qsum = (int) q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
    const long long ib = i / 32, iqs = i % 32;
    y[ib].qs[iqs] = q;
    if (iqs == 0) y[ib].ds = q8_1_ds(d, d * (float) qsum);
}

// Fused Rademacher H_2048 FWHT + q8_1_store (1 block of 512 threads per token, replaces quantize_q8_1_rows 1-for-1).
__global__ void __launch_bounds__(512) imma_fwht_2048_q8_1_kernel(const float* __restrict__ x, block_q8_1* __restrict__ y,
                                                                  int64_t n_rows) {
    const int64_t row = blockIdx.x;
    if (row >= n_rows) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, base = tid << 2;
    __shared__ float smem[2048];

    const float4 f4 = *reinterpret_cast<const float4*>(x + row * 2048 + base);
    float v0 = f4.x, v1 = f4.y, v2 = f4.z, v3 = f4.w;
    if ((uint32_t(base + 0) * 2654435761u) >> 31) v0 = -v0;
    if ((uint32_t(base + 1) * 2654435761u) >> 31) v1 = -v1;
    if ((uint32_t(base + 2) * 2654435761u) >> 31) v2 = -v2;
    if ((uint32_t(base + 3) * 2654435761u) >> 31) v3 = -v3;

    float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v2 = a0 - a2;
    v1 = a1 + a3; v3 = a1 - a3;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float q0 = __shfl_xor_sync(0xffffffffu, v0, mask);
        float q1 = __shfl_xor_sync(0xffffffffu, v1, mask);
        float q2 = __shfl_xor_sync(0xffffffffu, v2, mask);
        float q3 = __shfl_xor_sync(0xffffffffu, v3, mask);
        if (lane & mask) { v0 = q0 - v0; v1 = q1 - v1; v2 = q2 - v2; v3 = q3 - v3; }
        else             { v0 = v0 + q0; v1 = v1 + q1; v2 = v2 + q2; v3 = v3 + q3; }
    }
    smem[base + 0] = v0; smem[base + 1] = v1; smem[base + 2] = v2; smem[base + 3] = v3;
    __syncthreads();
#pragma unroll
    for (int stride = 128; stride < 2048; stride <<= 1) {
#pragma unroll
        for (int rep = 0; rep < 2; ++rep) {
            int p = tid + rep * 512;
            int blk = p / stride, off = p - blk * stride;
            int i0 = (blk << 1) * stride + off, i1 = i0 + stride;
            float x0 = smem[i0], x1 = smem[i1];
            smem[i0] = x0 + x1; smem[i1] = x0 - x1;
        }
        __syncthreads();
    }
    constexpr float inv_s = 0.02209708691207961f;  // 1 / sqrt(2048)
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int idx = (warp * 4 + b) * 32 + lane;
        imma_q8_1_store_exact(smem[idx] * inv_s, y, (long long) row * 2048 + idx);
    }
}

// Fused SwiGLU + Rademacher H_512 FWHT + q8_1_store (1 block of 128 threads per active entry).
__global__ void __launch_bounds__(128) imma_u4_g64_dec_swiglu_fwht_q8_kernel(
    const float* __restrict__ gate, const float* __restrict__ up,
    const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
    block_q8_1* __restrict__ hq
) {
    const int e0 = grp_start[0], e1 = grp_start[*n_groups];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, base = tid << 2;
    __shared__ float smem[512];

    for (int e = e0 + (int) blockIdx.x; e < e1; e += (int) gridDim.x) {
        const float4 gf = *reinterpret_cast<const float4*>(gate + (size_t) e * 512 + base);
        const float4 uf = *reinterpret_cast<const float4*>(up   + (size_t) e * 512 + base);
        float v0 = __fmul_rn(gf.x / (1.0f + __expf(-gf.x)), uf.x);
        float v1 = __fmul_rn(gf.y / (1.0f + __expf(-gf.y)), uf.y);
        float v2 = __fmul_rn(gf.z / (1.0f + __expf(-gf.z)), uf.z);
        float v3 = __fmul_rn(gf.w / (1.0f + __expf(-gf.w)), uf.w);
        if ((uint32_t(base + 0) * 2654435761u) >> 31) v0 = -v0;
        if ((uint32_t(base + 1) * 2654435761u) >> 31) v1 = -v1;
        if ((uint32_t(base + 2) * 2654435761u) >> 31) v2 = -v2;
        if ((uint32_t(base + 3) * 2654435761u) >> 31) v3 = -v3;

        float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
        v0 = a0 + a2; v2 = a0 - a2;
        v1 = a1 + a3; v3 = a1 - a3;
#pragma unroll
        for (int mask = 1; mask <= 16; mask <<= 1) {
            float q0 = __shfl_xor_sync(0xffffffffu, v0, mask);
            float q1 = __shfl_xor_sync(0xffffffffu, v1, mask);
            float q2 = __shfl_xor_sync(0xffffffffu, v2, mask);
            float q3 = __shfl_xor_sync(0xffffffffu, v3, mask);
            if (lane & mask) { v0 = q0 - v0; v1 = q1 - v1; v2 = q2 - v2; v3 = q3 - v3; }
            else             { v0 = v0 + q0; v1 = v1 + q1; v2 = v2 + q2; v3 = v3 + q3; }
        }
        smem[base + 0] = v0; smem[base + 1] = v1; smem[base + 2] = v2; smem[base + 3] = v3;
        __syncthreads();
#pragma unroll
        for (int stride = 128; stride < 512; stride <<= 1) {
#pragma unroll
            for (int rep = 0; rep < 2; ++rep) {
                int p = tid + rep * 128;
                int blk = p / stride, off = p - blk * stride;
                int i0 = (blk << 1) * stride + off, i1 = i0 + stride;
                float x0 = smem[i0], x1 = smem[i1];
                smem[i0] = x0 + x1; smem[i1] = x0 - x1;
            }
            __syncthreads();
        }
        constexpr float inv_s = 0.04419417382415922f;  // 1 / sqrt(512)
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int idx = (warp * 4 + b) * 32 + lane;
            imma_q8_1_store_exact(smem[idx] * inv_s, hq, (long long) e * 512 + idx);
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void imma_unpack_u4_32B(const uint4 q0, const uint4 q1, int (&w0)[8], int (&w1)[8]) {
    const uint32_t a[4] = { q0.x, q0.y, q0.z, q0.w };
    const uint32_t b[4] = { q1.x, q1.y, q1.z, q1.w };
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t ev0 = a[i] & 0x0F0F0F0Fu, od0 = (a[i] >> 4) & 0x0F0F0F0Fu;
        // Center u4 (0..15) -> s8 (-8..7) via zero-carry ((x + 0x78787878) ^ 0x80808080), cutting |zp| by 8.3x
        w0[2 * i + 0] = (int) ((__byte_perm(ev0, od0, 0x5140u) + 0x78787878u) ^ 0x80808080u);
        w0[2 * i + 1] = (int) ((__byte_perm(ev0, od0, 0x7362u) + 0x78787878u) ^ 0x80808080u);
        const uint32_t ev1 = b[i] & 0x0F0F0F0Fu, od1 = (b[i] >> 4) & 0x0F0F0F0Fu;
        w1[2 * i + 0] = (int) ((__byte_perm(ev1, od1, 0x5140u) + 0x78787878u) ^ 0x80808080u);
        w1[2 * i + 1] = (int) ((__byte_perm(ev1, od1, 0x7362u) + 0x78787878u) ^ 0x80808080u);
    }
}

__device__ __forceinline__ float imma_dot_u4_64_q8(const int (&w0)[8], const int (&w1)[8], float2 sz,
                                                   const block_q8_1* __restrict__ y0,
                                                   const block_q8_1* __restrict__ y1) {
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        sumi0 = ggml_cuda_dp4a(w0[j], get_int_b4(y0->qs, j), sumi0);
        sumi1 = ggml_cuda_dp4a(w1[j], get_int_b4(y1->qs, j), sumi1);
    }
    const float2 ds0 = __half22float2(y0->ds);
    const float2 ds1 = __half22float2(y1->ds);
    return fmaf(sz.x, fmaf(ds0.x, (float) sumi0, ds1.x * (float) sumi1), sz.y * (ds0.y + ds1.y));
}

// Loop-free native gate_up decode: 32 warp lanes = 32 groups of 64 weights (K=2048), 8 rows/CTA.
__global__ void __launch_bounds__(256) imma_u4_g64_dec_gu_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
    const block_q8_1* __restrict__ xq, float* __restrict__ gate, float* __restrict__ up
) {
    const int ng = *n_groups;
    if (blockIdx.y >= ng) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= 1024) return;
    const bool is_up = row >= 512;
    const int r = is_up ? row - 512 : row;
    const size_t mat_off = is_up ? 589824u : 0u;
    const size_t q_off = mat_off + (size_t) r * 1024u + (size_t) lane * 32u;
    const size_t sz_off = mat_off + 524288u + (size_t) r * 128u;
    float* dst = is_up ? up : gate;

    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        const uint4* wqp = reinterpret_cast<const uint4*>(blob + q_off);
        const uint4 q0 = wqp[0], q1 = wqp[1];
        float2 sz = __half22float2(reinterpret_cast<const __half2*>(blob + sz_off)[lane]);
        sz.y = fmaf(8.0f, sz.x, sz.y);
        int w0[8], w1[8];
        imma_unpack_u4_32B(q0, q1, w0, w1);

        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            if (n == 1) {
                const block_q8_1* x = xq + (size_t) ent_tok[e] * 64 + 2 * lane;
                const float s = warp_sum(imma_dot_u4_64_q8(w0, w1, sz, x, x + 1));
                if (lane == 0) dst[(size_t) e * 512 + r] = s;
            } else if (n == 2) {
                const block_q8_1* xa = xq + (size_t) ent_tok[e]     * 64 + 2 * lane;
                const block_q8_1* xb = xq + (size_t) ent_tok[e + 1] * 64 + 2 * lane;
                const float sa = warp_sum(imma_dot_u4_64_q8(w0, w1, sz, xa, xa + 1));
                const float sb = warp_sum(imma_dot_u4_64_q8(w0, w1, sz, xb, xb + 1));
                if (lane == 0) dst[(size_t) e * 512 + r] = sa;
                else if (lane == 1) dst[(size_t) (e + 1) * 512 + r] = sb;
            } else {
                float s[GRP_NC];
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c) {
                    if (c < n) {
                        const block_q8_1* xc = xq + (size_t) ent_tok[e + c] * 64 + 2 * lane;
                        s[c] = warp_sum(imma_dot_u4_64_q8(w0, w1, sz, xc, xc + 1));
                    }
                }
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n && lane == c) dst[(size_t) (e + c) * 512 + r] = s[c];
            }
        }
    }
}

// Loop-free native down decode: 8 sub-warp lanes/row = 8 groups of 64 weights (K=512), 32 rows/CTA.
__global__ void __launch_bounds__(256) imma_u4_g64_dec_down_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
    const block_q8_1* __restrict__ hq, float* __restrict__ out
) {
    const int ng = *n_groups;
    if (blockIdx.y >= ng) return;
    const int r = blockIdx.x * 32 + (threadIdx.x >> 3);
    const int t = threadIdx.x & 7;
    if (r >= 2048) return;
    constexpr size_t kDownOff = 1179648u;
    const size_t q_off = kDownOff + (size_t) r * 256u + (size_t) t * 32u;
    const size_t sz_off = kDownOff + 524288u + (size_t) r * 32u;

    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        const uint4* wqp = reinterpret_cast<const uint4*>(blob + q_off);
        const uint4 q0 = wqp[0], q1 = wqp[1];
        float2 sz = __half22float2(reinterpret_cast<const __half2*>(blob + sz_off)[t]);
        sz.y = fmaf(8.0f, sz.x, sz.y);
        int w0[8], w1[8];
        imma_unpack_u4_32B(q0, q1, w0, w1);

        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            if (n == 1) {
                const block_q8_1* x = hq + (size_t) e * 16 + 2 * t;
                float s = imma_dot_u4_64_q8(w0, w1, sz, x, x + 1);
#pragma unroll
                for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
                if (t == 0) out[(size_t) ent_dst[e] * 2048 + r] = s;
            } else if (n == 2) {
                const block_q8_1* xa = hq + (size_t) e * 16 + 2 * t;
                const block_q8_1* xb = hq + (size_t) (e + 1) * 16 + 2 * t;
                float sa = imma_dot_u4_64_q8(w0, w1, sz, xa, xa + 1);
                float sb = imma_dot_u4_64_q8(w0, w1, sz, xb, xb + 1);
#pragma unroll
                for (int o = 4; o > 0; o >>= 1) {
                    sa += __shfl_xor_sync(0xffffffffu, sa, o);
                    sb += __shfl_xor_sync(0xffffffffu, sb, o);
                }
                if (t == 0) out[(size_t) ent_dst[e] * 2048 + r] = sa;
                else if (t == 1) out[(size_t) ent_dst[e + 1] * 2048 + r] = sb;
            } else {
                float s[GRP_NC];
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c) {
                    if (c < n) {
                        const block_q8_1* xc = hq + (size_t) (e + c) * 16 + 2 * t;
                        float v = imma_dot_u4_64_q8(w0, w1, sz, xc, xc + 1);
#pragma unroll
                        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                        s[c] = v;
                    }
                }
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n && t == c) out[(size_t) ent_dst[e + c] * 2048 + r] = s[c];
            }
        }
    }
}

inline bool ada_lm31_rot_dec_on() {
    static const bool v = []() {
#ifdef _MSC_VER
        char* e = nullptr; size_t len = 0;
        bool on = (_dupenv_s(&e, &len, "BASALT_ADA_LM31_ROT") == 0 && e != nullptr && e[0] != '\0' && e[0] != '0');
        std::free(e); return on;
#else
        const char* e = std::getenv("BASALT_ADA_LM31_ROT");
        return e && e[0] != '\0' && e[0] != '0';
#endif
    }();
    return v;
}

__device__ __forceinline__ int lm31_dec4_lo(uint32_t w32) {
    const uint32_t sel = (w32 & 7u) | (((w32 >> 8) & 7u) << 4) | (((w32 >> 16) & 7u) << 8) | (((w32 >> 24) & 7u) << 12);
    const uint32_t mags = __byte_perm(0x0A070401u, 0x1F17120Eu, sel);
    const uint32_t s_lsb = (w32 >> 3) & 0x01010101u;
    return (int) ((mags ^ (s_lsb * 0xFFu)) + s_lsb);
}
__device__ __forceinline__ int lm31_dec4_hi(uint32_t w32) {
    const uint32_t sel = ((w32 >> 4) & 7u) | (((w32 >> 12) & 7u) << 4) | (((w32 >> 20) & 7u) << 8) | (((w32 >> 28) & 7u) << 12);
    const uint32_t mags = __byte_perm(0x0A070401u, 0x1F17120Eu, sel);
    const uint32_t s_lsb = (w32 >> 7) & 0x01010101u;
    return (int) ((mags ^ (s_lsb * 0xFFu)) + s_lsb);
}

__device__ __forceinline__ float ada_ue4m3_to_f32_sw(uint32_t c) {
    c &= 0x7Fu;
    if (c == 0x7Fu) return 0.0f;
    if (c < 8u) return (float) c * 0.001953125f;
    return __uint_as_float((c << 20) + 0x3C000000u);
}
__device__ __forceinline__ void lm31_unpack_block(const uint8_t* __restrict__ blk, int (&q)[4][4], float (&sc)[4]) {
    uint32_t sc4;
    memcpy(&sc4, blk, 4);
    sc4 &= 0x7F7F7F7Fu;
#if __CUDA_ARCH__ >= 890
    uint16_t lo = uint16_t(sc4 & 0xFFFFu), hi = uint16_t(sc4 >> 16);
    uint32_t h0, h1;
    asm("{ .reg .b32 z; mov.b32 z, 0; cvt.rn.f16x2.e4m3x2 %0, %1; max.f16x2 %0, %0, z; }" : "=r"(h0) : "h"(lo));
    asm("{ .reg .b32 z; mov.b32 z, 0; cvt.rn.f16x2.e4m3x2 %0, %1; max.f16x2 %0, %0, z; }" : "=r"(h1) : "h"(hi));
    float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    sc[0] = f01.x; sc[1] = f01.y; sc[2] = f23.x; sc[3] = f23.y;
#else
    sc[0] = ada_ue4m3_to_f32_sw(sc4);
    sc[1] = ada_ue4m3_to_f32_sw(sc4 >> 8);
    sc[2] = ada_ue4m3_to_f32_sw(sc4 >> 16);
    sc[3] = ada_ue4m3_to_f32_sw(sc4 >> 24);
#endif
#pragma unroll
    for (int sb = 0; sb < 4; ++sb) {
        uint32_t w0, w1;
        memcpy(&w0, blk + 4 + sb * 8, 4);
        memcpy(&w1, blk + 4 + sb * 8 + 4, 4);
        q[sb][0] = lm31_dec4_lo(w0);
        q[sb][1] = lm31_dec4_lo(w1);
        q[sb][2] = lm31_dec4_hi(w0);
        q[sb][3] = lm31_dec4_hi(w1);
    }
}

__device__ __forceinline__ float lm31_dot_64_q8(const int (&q)[4][4], const float (&sc)[4],
                                                 const block_q8_1* __restrict__ y0,
                                                 const block_q8_1* __restrict__ y1) {
    int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        s0 = ggml_cuda_dp4a(q[0][j], get_int_b4(y0->qs, j),     s0);
        s1 = ggml_cuda_dp4a(q[1][j], get_int_b4(y0->qs, j + 4), s1);
        s2 = ggml_cuda_dp4a(q[2][j], get_int_b4(y1->qs, j),     s2);
        s3 = ggml_cuda_dp4a(q[3][j], get_int_b4(y1->qs, j + 4), s3);
    }
    const float d0 = __low2float(y0->ds), d1 = __low2float(y1->ds);
    return fmaf(d0, fmaf(sc[0], (float) s0, sc[1] * (float) s1),
                d1 * fmaf(sc[2], (float) s2, sc[3] * (float) s3));
}

__global__ void __launch_bounds__(256) lm31_b16_dec_gu_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
    const block_q8_1* __restrict__ xq, float* __restrict__ gate, float* __restrict__ up
) {
    const int ng = *n_groups;
    if (blockIdx.y >= ng) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= 1024) return;
    const bool is_up = row >= 512;
    const int r = is_up ? row - 512 : row;
    const size_t blk_off = (is_up ? 589824u : 0u) + (size_t) r * 1152u + (size_t) lane * 36u;
    float* dst = is_up ? up : gate;

    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        const float gs = reinterpret_cast<const float*>(blob + 1769472u)[is_up ? 1 : 0];
        int q[4][4]; float sc[4];
        lm31_unpack_block(blob + blk_off, q, sc);
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            if (n == 1) {
                const block_q8_1* x = xq + (size_t) ent_tok[e] * 64 + 2 * lane;
                const float s = warp_sum(lm31_dot_64_q8(q, sc, x, x + 1)) * gs;
                if (lane == 0) dst[(size_t) e * 512 + r] = s;
            } else if (n == 2) {
                const block_q8_1* xa = xq + (size_t) ent_tok[e]     * 64 + 2 * lane;
                const block_q8_1* xb = xq + (size_t) ent_tok[e + 1] * 64 + 2 * lane;
                const float sa = warp_sum(lm31_dot_64_q8(q, sc, xa, xa + 1)) * gs;
                const float sb = warp_sum(lm31_dot_64_q8(q, sc, xb, xb + 1)) * gs;
                if (lane == 0) dst[(size_t) e * 512 + r] = sa;
                else if (lane == 1) dst[(size_t) (e + 1) * 512 + r] = sb;
            } else {
                float s[GRP_NC];
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n) {
                        const block_q8_1* xc = xq + (size_t) ent_tok[e + c] * 64 + 2 * lane;
                        s[c] = warp_sum(lm31_dot_64_q8(q, sc, xc, xc + 1)) * gs;
                    }
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n && lane == c) dst[(size_t) (e + c) * 512 + r] = s[c];
            }
        }
    }
}

__global__ void __launch_bounds__(256) lm31_b16_dec_down_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
    const block_q8_1* __restrict__ hq, float* __restrict__ out
) {
    const int ng = *n_groups;
    if (blockIdx.y >= ng) return;
    const int r = blockIdx.x * 32 + (threadIdx.x >> 3);
    const int t = threadIdx.x & 7;
    if (r >= 2048) return;
    const size_t blk_off = 1179648u + (size_t) r * 288u + (size_t) t * 36u;

    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        const float gs = reinterpret_cast<const float*>(blob + 1769472u)[2];
        int q[4][4]; float sc[4];
        lm31_unpack_block(blob + blk_off, q, sc);
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            if (n == 1) {
                const block_q8_1* x = hq + (size_t) e * 16 + 2 * t;
                float s = lm31_dot_64_q8(q, sc, x, x + 1);
#pragma unroll
                for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
                if (t == 0) out[(size_t) ent_dst[e] * 2048 + r] = s * gs;
            } else if (n == 2) {
                const block_q8_1* xa = hq + (size_t) e * 16 + 2 * t;
                const block_q8_1* xb = hq + (size_t) (e + 1) * 16 + 2 * t;
                float sa = lm31_dot_64_q8(q, sc, xa, xa + 1);
                float sb = lm31_dot_64_q8(q, sc, xb, xb + 1);
#pragma unroll
                for (int o = 4; o > 0; o >>= 1) {
                    sa += __shfl_xor_sync(0xffffffffu, sa, o);
                    sb += __shfl_xor_sync(0xffffffffu, sb, o);
                }
                if (t == 0) out[(size_t) ent_dst[e] * 2048 + r] = sa * gs;
                else if (t == 1) out[(size_t) ent_dst[e + 1] * 2048 + r] = sb * gs;
            } else {
                float s[GRP_NC];
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n) {
                        const block_q8_1* xc = hq + (size_t) (e + c) * 16 + 2 * t;
                        float v = lm31_dot_64_q8(q, sc, xc, xc + 1);
#pragma unroll
                        for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                        s[c] = v * gs;
                    }
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n && t == c) out[(size_t) ent_dst[e + c] * 2048 + r] = s[c];
            }
        }
    }
}

