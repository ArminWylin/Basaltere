// src/prefill/moe_fp4_ada_kernels.cuh - env-gated W4A8 k=64 IMMA.S8 and IMMA.16864.S4.U4 G=64 (LM_31) MoE prefill
// kernels of moe_fp4_ada.cuh (included inside basalt::prefill::fp4's anonymous namespace).
// Ported from JeusChrit/Basalt-Adabess (64228d7c7, a50e1b604, a76ad4132, abf66c2c5); kept opt-in on this fork.
#pragma once

// ============================================================================
// Ada W4A8 k=64 Fused-SwiGLU IMMA.16832.S8.S8 (NVFP4 & rotated NVINT4)
// Env flags: BASALT_ADA_W4A8=1, BASALT_ADA_NVINT4_ROT=1
// ============================================================================
inline bool ada_use_w4a8() {
    // opt-in on this fork: the W4A8 IMMA.S8 path is experimental on sm_86 (BASALT_ADA_W4A8=1)
    static const bool v = []() {
        const char* e = std::getenv("BASALT_ADA_W4A8");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    return v;
}
inline bool ada_use_nvint4_rot() {
    static const bool v = []() {
        const char* e = std::getenv("BASALT_ADA_NVINT4_ROT");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    return v;
}
inline bool ada_use_lm31_rot() {
    static const bool v = []() {
        const char* e = std::getenv("BASALT_ADA_LM31_ROT");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    return v;
}

inline bool ada_use_imma_u4_g64() {
    static const bool v = []() {
        const char* e = std::getenv("BASALT_ADA_IMMA_U4_G64");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    return v;
}
inline bool ada_imma_two_gu() {
    static const bool v = []() {
        const char* e = std::getenv("BASALT_ADA_IMMA_TWO_GU");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    return v;
}

// tile row -> weight row in the NVFP4 blob (a SwiGLU tile holds 64 gate rows then 64 up rows of the pair)
template <bool SWIGLU>
__device__ __forceinline__ int ada_b_row(int rb, int sr, int half) {
    return SWIGLU ? (sr < 64 ? rb * 64 + sr : half + rb * 64 + (sr - 64)) : rb * kAdaBR + sr;
}

// ============================================================================
// Ada Native IMMA.16864.S4.U4 G=64 Prefill (0x4B400000 seed, zero I2F, zero unpack)
// Supports 1-term (524 TOPS) and 2-term residual s4 (reusing W_q/W_sz/bf & iacc in-place)
// ============================================================================
constexpr int kImmaG64BM = 64;
constexpr int kImmaG64Smem    = 3 * (64 * 64 + 128 * 64 + 64 * 2 * 8 + 128 * 2 * 4);       // 43,008 B (ST=3, 2 CTAs/SM)
constexpr int kImmaG64TwoSmem = 2 * (2 * 64 * 64 + 128 * 64 + 2 * 64 * 2 * 8 + 128 * 2 * 4); // 38,912 B (ST=2, 2 CTAs/SM)

__device__ __forceinline__ void imma_cp16z(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr(dst)), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void imma_cp8z(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(smem_addr(dst)), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void imma_mma_s4u4(int (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                              unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.u4.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ int imma_sw64(int row, int byte) {
    return (row << 6) + (byte ^ (((row >> 1) & 3) << 4));
}

template <int K, bool FROM_F16, bool TWO>
__global__ void imma_fwht_quant_s4_g64_kernel(
    const void* __restrict__ src, int64_t ld,
    const int32_t* __restrict__ bounds, int n_exp,
    uint8_t* __restrict__ dst_s4, float2* __restrict__ dst_sz,
    uint8_t* __restrict__ dst_s4_2, float2* __restrict__ dst_sz_2, int64_t total_rows
) {
    constexpr int THREADS = K / 4;
    constexpr int GRP_LANES = 16;
    constexpr int NGRP = K / 64;
    const int64_t r0 = bounds ? (int64_t) bounds[0] : 0;
    const int64_t r1 = bounds ? (int64_t) bounds[n_exp] : total_rows;
    const int tid = threadIdx.x, lane = tid & 31, base = tid << 2;
    __shared__ float smem[K];

    for (int64_t row = r0 + (int64_t) blockIdx.x; row < r1; row += (int64_t) gridDim.x) {
        float v0, v1, v2, v3;
        if constexpr (FROM_F16) {
            const uint2 raw = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(src) + row * ld + base);
            const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
            float2 p0 = __half22float2(h2[0]), p1 = __half22float2(h2[1]);
            v0 = p0.x; v1 = p0.y; v2 = p1.x; v3 = p1.y;
        } else {
            const float4 f4 = *reinterpret_cast<const float4*>(static_cast<const float*>(src) + row * ld + base);
            v0 = f4.x; v1 = f4.y; v2 = f4.z; v3 = f4.w;
        }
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
        for (int stride = 128; stride < K; stride <<= 1) {
#pragma unroll
            for (int rep = 0; rep < 2; ++rep) {
                int p = tid + rep * THREADS;
                int blk = p / stride, off = p - blk * stride;
                int i0 = (blk << 1) * stride + off, i1 = i0 + stride;
                float x0 = smem[i0], x1 = smem[i1];
                smem[i0] = x0 + x1; smem[i1] = x0 - x1;
            }
            __syncthreads();
        }
        const float inv_sqrtK = (K == 512) ? 0.04419417382415922f : 0.02209708691207961f;
        v0 = smem[base + 0] * inv_sqrtK; v1 = smem[base + 1] * inv_sqrtK;
        v2 = smem[base + 2] * inv_sqrtK; v3 = smem[base + 3] * inv_sqrtK;

        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
        for (int o = GRP_LANES >> 1; o > 0; o >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));

        const float scale = amax > 0.0f ? (amax * (1.0f / 7.0f)) : 0.0f;
        const float inv_s = amax > 0.0f ? (7.0f / amax) : 0.0f;
        int q0 = max(-7, min(7, __float2int_rn(v0 * inv_s)));
        int q1 = max(-7, min(7, __float2int_rn(v1 * inv_s)));
        int q2 = max(-7, min(7, __float2int_rn(v2 * inv_s)));
        int q3 = max(-7, min(7, __float2int_rn(v3 * inv_s)));

        uint8_t b0 = (uint8_t) ((q0 & 0xF) | ((q1 & 0xF) << 4));
        uint8_t b1 = (uint8_t) ((q2 & 0xF) | ((q3 & 0xF) << 4));
        *reinterpret_cast<uint16_t*>(dst_s4 + row * (K / 2) + (tid << 1)) = (uint16_t) b0 | ((uint16_t) b1 << 8);

        int qsum = q0 + q1 + q2 + q3;
#pragma unroll
        for (int o = GRP_LANES >> 1; o > 0; o >>= 1)
            qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
        if ((tid & (GRP_LANES - 1)) == 0)
            dst_sz[row * NGRP + (tid / GRP_LANES)] = make_float2(scale, scale * (float) qsum);

        if constexpr (TWO) {
            const float r0v = v0 - (float) q0 * scale;
            const float r1v = v1 - (float) q1 * scale;
            const float r2v = v2 - (float) q2 * scale;
            const float r3v = v3 - (float) q3 * scale;
            float amax2 = fmaxf(fmaxf(fabsf(r0v), fabsf(r1v)), fmaxf(fabsf(r2v), fabsf(r3v)));
#pragma unroll
            for (int o = GRP_LANES >> 1; o > 0; o >>= 1)
                amax2 = fmaxf(amax2, __shfl_xor_sync(0xffffffffu, amax2, o));
            const float scale2 = amax2 > 0.0f ? (amax2 * (1.0f / 7.0f)) : 0.0f;
            const float inv_s2 = amax2 > 0.0f ? (7.0f / amax2) : 0.0f;
            int p0 = max(-7, min(7, __float2int_rn(r0v * inv_s2)));
            int p1 = max(-7, min(7, __float2int_rn(r1v * inv_s2)));
            int p2 = max(-7, min(7, __float2int_rn(r2v * inv_s2)));
            int p3 = max(-7, min(7, __float2int_rn(r3v * inv_s2)));
            uint8_t c0 = (uint8_t) ((p0 & 0xF) | ((p1 & 0xF) << 4));
            uint8_t c1 = (uint8_t) ((p2 & 0xF) | ((p3 & 0xF) << 4));
            *reinterpret_cast<uint16_t*>(dst_s4_2 + row * (K / 2) + (tid << 1)) = (uint16_t) c0 | ((uint16_t) c1 << 8);
            int qsum2 = p0 + p1 + p2 + p3;
#pragma unroll
            for (int o = GRP_LANES >> 1; o > 0; o >>= 1)
                qsum2 += __shfl_xor_sync(0xffffffffu, qsum2, o);
            if ((tid & (GRP_LANES - 1)) == 0)
                dst_sz_2[row * NGRP + (tid / GRP_LANES)] = make_float2(scale2, scale2 * (float) qsum2);
        }
        __syncthreads();
    }
}

struct ImmaU4Args {
    const uint8_t* blob[kMaxBatch];
    size_t w_off;
    const uint8_t* a_q;
    const float2*  a_sz;
    const uint8_t* a_q2;
    const float2*  a_sz2;
    const int32_t *bounds, *tile_off, *ids;
    float* dst;
    uint16_t* dst_f16;
    uint16_t* dst_bf16;
    int64_t ld_dst;
    int n, w_cols, half;
};

template <bool GATHER, bool SWIGLU, bool TWO>
__global__ __launch_bounds__(256, 2) void ada_imma_u4_g64_gemm_kernel(const ImmaU4Args a) {
    constexpr int BM = 64, BN = 128, ST = TWO ? 2 : 3;
    constexpr int WT = 2, WR = 4, WTOK = BM / WT, WROW = BN / WR;
    constexpr int MT = WTOK / 16, MR = WROW / 8;
    constexpr int A1_BYTES = BM * 64;             // 4,096 B
    constexpr int A_STAGE  = TWO ? (2 * A1_BYTES) : A1_BYTES;
    constexpr int W_STAGE  = BN * 64;             // 8,192 B
    constexpr int AS1_BYTES = BM * 2 * 8;         // 1,024 B
    constexpr int AS_STAGE = TWO ? (2 * AS1_BYTES) : AS1_BYTES;
    constexpr int WS_STAGE = BN * 2 * 4;          // 1,024 B
    constexpr int TOT_A = ST * A_STAGE;
    constexpr int TOT_W = ST * W_STAGE;
    constexpr int TOT_AS = ST * AS_STAGE;

    extern __shared__ __align__(128) uint8_t smem[];
    __shared__ int32_t tok_s[BM];

    int j, tp;
    if (a.tile_off) {
        const int y = a.tile_off[0] + (int) blockIdx.y;
        if (y >= a.tile_off[a.n]) return;
        int lo = 0, hi = a.n;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (a.tile_off[mid] <= y) lo = mid; else hi = mid;
        }
        j = lo;
        tp = y - a.tile_off[lo];
    } else {
        j = (int) blockIdx.z;
        tp = (int) blockIdx.y;
    }
    const int rb = (int) blockIdx.x;
    const int cnt = a.bounds[j + 1] - a.bounds[j], first = tp * BM;
    if (first >= cnt) return;

    const int brow0 = a.bounds[j] + first;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wtk = warp / WR, wrw = warp % WR;

    if constexpr (GATHER) {
        if (tid < BM) tok_s[tid] = a.ids[brow0 + (first + tid < cnt ? tid : 0)];
        __syncthreads();
    }

    uint8_t* const act_s = smem;
    uint8_t* const w_s   = smem + TOT_A;
    uint8_t* const as_s  = smem + TOT_A + TOT_W;
    uint8_t* const ws_s  = smem + TOT_A + TOT_W + TOT_AS;

    const int k_tiles = a.w_cols >> 7;
    const int k_bytes = a.w_cols >> 1;
    const int n_grp   = a.w_cols >> 6;
    const uint8_t* const blob = a.blob[j];

    const int c_off = (tid & 3) << 4;
    const int r0 = tid >> 2;
    const int soff0 = imma_sw64(r0, c_off);
    const int soff1 = imma_sw64(r0 + 64, c_off);

    const bool a_ok0 = (first + r0) < cnt;
    const int src_r0 = GATHER ? tok_s[r0] : (brow0 + (a_ok0 ? r0 : 0));
    const uint8_t* const gA0  = a.a_q  + (size_t) src_r0 * k_bytes + c_off;
    const uint8_t* const gA02 = TWO ? (a.a_q2 + (size_t) src_r0 * k_bytes + c_off) : nullptr;

    const bool as_ok = (tid < BM) && ((first + tid) < cnt);
    const int src_as = GATHER ? (tid < BM ? tok_s[tid] : 0) : (brow0 + (as_ok ? tid : 0));
    const float2* const gAs  = a.a_sz  + (size_t) src_as * n_grp;
    const float2* const gAs2 = TWO ? (a.a_sz2 + (size_t) src_as * n_grp) : nullptr;

    constexpr size_t kMatStride = 589824;
    constexpr size_t kSzOff     = 524288;
    const uint8_t* gW0;
    const uint8_t* gW1;
    const __half2* gWs = nullptr;
    if constexpr (SWIGLU) {
        const int gr = rb * 64 + r0;
        gW0 = blob + (size_t) gr * k_bytes + c_off;
        gW1 = blob + kMatStride + (size_t) gr * k_bytes + c_off;
        if (tid < 64)       gWs = reinterpret_cast<const __half2*>(blob + kSzOff) + (size_t) (rb * 64 + tid) * n_grp;
        else if (tid < 128) gWs = reinterpret_cast<const __half2*>(blob + kMatStride + kSzOff) + (size_t) (rb * 64 + (tid - 64)) * n_grp;
    } else {
        const uint8_t* const base_d = blob + a.w_off;
        gW0 = base_d + (size_t) (rb * 128 + r0) * k_bytes + c_off;
        gW1 = base_d + (size_t) (rb * 128 + r0 + 64) * k_bytes + c_off;
        if (tid < 128) gWs = reinterpret_cast<const __half2*>(base_d + kSzOff) + (size_t) (rb * 128 + tid) * n_grp;
    }

    auto issue_stage = [&](int kt, int st) {
        uint8_t* const as  = act_s + st * A_STAGE;
        uint8_t* const ws  = w_s   + st * W_STAGE;
        float2*  const asc = reinterpret_cast<float2*>(as_s + st * AS_STAGE);
        __half2* const wsc = reinterpret_cast<__half2*>(ws_s + st * WS_STAGE);
        const int kb = kt << 6;

        imma_cp16z(as + soff0, gA0 + kb, a_ok0 ? 16 : 0);
        if constexpr (TWO) imma_cp16z(as + A1_BYTES + soff0, gA02 + kb, a_ok0 ? 16 : 0);
        imma_cp16z(ws + soff0, gW0 + kb, 16);
        imma_cp16z(ws + soff1, gW1 + kb, 16);
        if (tid < BM) {
            imma_cp16z(asc + tid * 2, gAs + (kt << 1), as_ok ? 16 : 0);
            if constexpr (TWO) imma_cp16z(asc + BM * 2 + tid * 2, gAs2 + (kt << 1), as_ok ? 16 : 0);
        }
        if (tid < 128) imma_cp8z(wsc + tid * 2, gWs + (kt << 1), 8);
        cp_commit();
    };

    float facc[MT][MR][4] = {};
    const int am = lane >> 3;
    const int a_row = (lane & 7) + ((am & 1) << 3), a_col = (am >> 1) * 16;
    const int b_row = (lane & 7) + ((lane >> 4) << 3), b_col = ((lane >> 3) & 1) * 16;
    const int g = lane >> 2, c2 = (lane & 3) << 1;

    auto compute_stage = [&](int st) {
        const uint8_t* const as  = act_s + st * A_STAGE;
        const uint8_t* const ws  = w_s   + st * W_STAGE;
        const float2*  const asc = reinterpret_cast<const float2*>(as_s + st * AS_STAGE);
        const __half2* const wsc = reinterpret_cast<const __half2*>(ws_s + st * WS_STAGE);

        auto load_b = [&](int ks, unsigned (&bf)[MR][2]) {
            if constexpr (SWIGLU) {
                ldmatrix_x4(bf[0][0], bf[0][1], bf[1][0], bf[1][1],
                            smem_addr(ws + imma_sw64(wrw * 16 + b_row, (ks << 5) + b_col)));
                ldmatrix_x4(bf[2][0], bf[2][1], bf[3][0], bf[3][1],
                            smem_addr(ws + imma_sw64(64 + wrw * 16 + b_row, (ks << 5) + b_col)));
            } else {
#pragma unroll
                for (int mr = 0; mr < MR; mr += 2)
                    ldmatrix_x4(bf[mr][0], bf[mr][1], bf[mr + 1][0], bf[mr + 1][1],
                                smem_addr(ws + imma_sw64(wrw * WROW + mr * 8 + b_row, (ks << 5) + b_col)));
            }
        };
        auto run_term = [&](const uint8_t* a_buf, const float2* a_sc, int ks, const unsigned (&bf)[MR][2],
                            const float2 (&ws_r)[MR][2]) {
            unsigned af[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                ldmatrix_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                            smem_addr(a_buf + imma_sw64(wtk * WTOK + mt * 16 + a_row, (ks << 5) + a_col)));
            int iacc[MT][MR][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int mr = 0; mr < MR; ++mr)
#pragma unroll
                    for (int q = 0; q < 4; ++q) iacc[mt][mr][q] = 0x4B400000;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int mr = 0; mr < MR; ++mr)
                    imma_mma_s4u4(iacc[mt][mr], af[mt][0], af[mt][1], af[mt][2], af[mt][3], bf[mr][0], bf[mr][1]);

            float2 as_r[MT][2];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int r_a0 = wtk * WTOK + mt * 16 + g;
                as_r[mt][0] = a_sc[r_a0 * 2 + ks];
                as_r[mt][1] = a_sc[(r_a0 + 8) * 2 + ks];
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int mr = 0; mr < MR; ++mr)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const float d0 = __fadd_rn(__int_as_float(iacc[mt][mr][2 * h]),     -12582912.0f);
                        const float d1 = __fadd_rn(__int_as_float(iacc[mt][mr][2 * h + 1]), -12582912.0f);
                        facc[mt][mr][2 * h]     = fmaf(d0, as_r[mt][h].x * ws_r[mr][0].x,
                                                       fmaf(as_r[mt][h].y, ws_r[mr][0].y, facc[mt][mr][2 * h]));
                        facc[mt][mr][2 * h + 1] = fmaf(d1, as_r[mt][h].x * ws_r[mr][1].x,
                                                       fmaf(as_r[mt][h].y, ws_r[mr][1].y, facc[mt][mr][2 * h + 1]));
                    }
        };

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            unsigned bf[MR][2];
            load_b(ks, bf);
            float2 ws_r[MR][2];
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) {
                const int w_idx = SWIGLU ? ((mr < 2 ? 0 : 64) + wrw * 16 + (mr & 1) * 8 + c2)
                                         : (wrw * WROW + mr * 8 + c2);
                ws_r[mr][0] = __half22float2(wsc[w_idx * 2 + ks]);
                ws_r[mr][1] = __half22float2(wsc[(w_idx + 1) * 2 + ks]);
            }
            run_term(as, asc, ks, bf, ws_r);
            if constexpr (TWO) run_term(as + A1_BYTES, asc + BM * 2, ks, bf, ws_r);
        }
    };

    if constexpr (ST == 3) {
        if (k_tiles > 0) issue_stage(0, 0);
        if (k_tiles > 1) issue_stage(1, 1);
        for (int kt = 0; kt < k_tiles; ++kt) {
            if (kt + 1 < k_tiles) cp_wait<1>();
            else                  cp_wait<0>();
            __syncthreads();
            if (kt + 2 < k_tiles) issue_stage(kt + 2, (kt + 2) % 3);
            compute_stage(kt % 3);
        }
    } else {
        if (k_tiles > 0) issue_stage(0, 0);
        for (int kt = 0; kt < k_tiles; ++kt) {
            if (kt + 1 < k_tiles) {
                issue_stage(kt + 1, (kt + 1) & 1);
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
            __syncthreads();
            compute_stage(kt & 1);
            __syncthreads();
        }
    }

    const int base_m = wtk * WTOK + g;
    if constexpr (SWIGLU) {
        const float4 unit_tail = make_float4(1.0f, 1.0f, 1.0f, 0.0f);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = (int64_t) (brow0 + lr);
#pragma unroll
                for (int mr = 0; mr < 2; ++mr) {
                    const int col = rb * 64 + wrw * 16 + mr * 8 + c2;
                    const float v0 = ada_swiglu_plain(facc[mt][mr][2 * h],     facc[mt][mr + 2][2 * h],     unit_tail);
                    const float v1 = ada_swiglu_plain(facc[mt][mr][2 * h + 1], facc[mt][mr + 2][2 * h + 1], unit_tail);
                    *reinterpret_cast<__half2*>(a.dst_f16 + out_row * a.ld_dst + col) = __floats2half2_rn(v0, v1);
                }
            }
    } else {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = (int64_t) (brow0 + lr);
#pragma unroll
                for (int mr = 0; mr < MR; ++mr) {
                    const int col = rb * BN + wrw * WROW + mr * 8 + c2;
                    const float v0 = facc[mt][mr][2 * h], v1 = facc[mt][mr][2 * h + 1];
                    if (a.dst_bf16)
                        *reinterpret_cast<__nv_bfloat162*>(a.dst_bf16 + out_row * a.ld_dst + col) = __floats2bfloat162_rn(v0, v1);
                    else
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
                }
            }
    }
}

inline void ensure_imma_u4_g64_smem(int dev) {
    static std::atomic<bool> raised[64];
    if (raised[dev].load(std::memory_order_acquire)) return;
    auto opt = [](auto fn, int sm) {
        ck(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, sm), "imma u4 smem");
        ck(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100), "imma u4 carveout");
    };
    opt(ada_imma_u4_g64_gemm_kernel<true,  true,  false>, kImmaG64Smem);
    opt(ada_imma_u4_g64_gemm_kernel<true,  true,  true>,  kImmaG64TwoSmem);
    opt(ada_imma_u4_g64_gemm_kernel<false, false, false>, kImmaG64Smem);
    opt(ada_imma_u4_g64_gemm_kernel<false, false, true>,  kImmaG64TwoSmem);
    raised[dev].store(true, std::memory_order_release);
}

constexpr int kW4A8Smem = 2 * (128 * 64) + 2 * (128 * 48) + (128 * 64) + 128 * 4; // 37,376 B

__device__ __forceinline__ float w4a8_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float w4a8_i32_to_f32(int s) {
    // Exact for |s| < 2^22; subtract bias before FP32 multiply/accumulate.
    uint32_t bits = (uint32_t(s) & 0x007FFFFFu) ^ 0x4B400000u;
    return __uint_as_float(bits) - 12582912.0f;
}

__device__ __forceinline__ float ada_ue4m3_to_f32_sw(uint32_t c) {
    c &= 0x7Fu;
    if (c == 0x7Fu) return 0.0f;
    if (c < 8u) return (float) c * 0.001953125f;
    return __uint_as_float((c << 20) + 0x3C000000u);
}
__device__ __forceinline__ void w4a8_ue4m3x4(uint32_t sc4, float& s0, float& s1, float& s2, float& s3) {
    sc4 &= 0x7F7F7F7Fu;
#if __CUDA_ARCH__ >= 890
    uint16_t lo = uint16_t(sc4 & 0xFFFFu), hi = uint16_t(sc4 >> 16);
    uint32_t h0, h1;
    asm("{ .reg .b32 z; mov.b32 z, 0; cvt.rn.f16x2.e4m3x2 %0, %1; max.f16x2 %0, %0, z; }" : "=r"(h0) : "h"(lo));
    asm("{ .reg .b32 z; mov.b32 z, 0; cvt.rn.f16x2.e4m3x2 %0, %1; max.f16x2 %0, %0, z; }" : "=r"(h1) : "h"(hi));
    float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    s0 = f01.x; s1 = f01.y; s2 = f23.x; s3 = f23.y;
#else
    s0 = ada_ue4m3_to_f32_sw(sc4);
    s1 = ada_ue4m3_to_f32_sw(sc4 >> 8);
    s2 = ada_ue4m3_to_f32_sw(sc4 >> 16);
    s3 = ada_ue4m3_to_f32_sw(sc4 >> 24);
#endif
}

// WMODE: 0=NVINT4 (-7..7), 1=NVFP4 (E2M1*2), 2=LM_31 (+/-{1,4,7,10,14,18,23,31})
template <int WMODE>
__device__ __forceinline__ int w4a8_dec_nib(uint32_t nib) {
    if constexpr (WMODE == 1) {
        int pos = int((0xC8643210u >> ((nib & 7u) << 2)) & 0xFu);
        return (nib & 8u) ? -pos : pos;
    } else if constexpr (WMODE == 2) {
        int pos = int(__byte_perm(0x0A070401u, 0x1F17120Eu, nib & 7u) & 0xFFu);
        return (nib & 8u) ? -pos : pos;
    } else {
        return int(int8_t((nib & 0xFu) << 4) >> 4);
    }
}

template <int WMODE>
__device__ __forceinline__ uint32_t w4a8_unpack_lo4(uint32_t w32, int m8) {
    constexpr int SH = (WMODE == 2) ? 5 : 4;
    constexpr int RD = (WMODE == 2) ? 16 : 8;
    int q0 = (w4a8_dec_nib<WMODE>(w32)       * m8 + RD) >> SH;
    int q1 = (w4a8_dec_nib<WMODE>(w32 >> 8)  * m8 + RD) >> SH;
    int q2 = (w4a8_dec_nib<WMODE>(w32 >> 16) * m8 + RD) >> SH;
    int q3 = (w4a8_dec_nib<WMODE>(w32 >> 24) * m8 + RD) >> SH;
    return (uint32_t(q0 & 0xFF)) | (uint32_t(q1 & 0xFF) << 8) |
           (uint32_t(q2 & 0xFF) << 16) | (uint32_t(q3 & 0xFF) << 24);
}
template <int WMODE>
__device__ __forceinline__ uint32_t w4a8_unpack_hi4(uint32_t w32, int m8) {
    constexpr int SH = (WMODE == 2) ? 5 : 4;
    constexpr int RD = (WMODE == 2) ? 16 : 8;
    int q0 = (w4a8_dec_nib<WMODE>(w32 >> 4)  * m8 + RD) >> SH;
    int q1 = (w4a8_dec_nib<WMODE>(w32 >> 12) * m8 + RD) >> SH;
    int q2 = (w4a8_dec_nib<WMODE>(w32 >> 20) * m8 + RD) >> SH;
    int q3 = (w4a8_dec_nib<WMODE>(w32 >> 28) * m8 + RD) >> SH;
    return (uint32_t(q0 & 0xFF)) | (uint32_t(q1 & 0xFF) << 8) |
           (uint32_t(q2 & 0xFF) << 16) | (uint32_t(q3 & 0xFF) << 24);
}

template <int K, bool DO_ROT, bool FROM_F16>
__global__ void w4a8_quant_s8_kernel(
    const void* __restrict__ src, int64_t ld,
    const int32_t* __restrict__ bounds, int n_exp,
    int8_t* __restrict__ dst_s8, float* __restrict__ gs_out, int64_t total_rows
) {
    constexpr int THREADS = K / 4;
    constexpr int WARPS   = THREADS / 32;
    const int64_t r0 = bounds ? (int64_t) bounds[0] : 0;
    const int64_t r1 = bounds ? (int64_t) bounds[n_exp] : total_rows;
    const int64_t row = r0 + (int64_t) blockIdx.x;
    if (row >= r1) return;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, base = tid << 2;
    float v0, v1, v2, v3;
    if constexpr (FROM_F16) {
        const uint16_t* xr = static_cast<const uint16_t*>(src) + row * ld + base;
        uint2 raw = *reinterpret_cast<const uint2*>(xr);
        const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
        float2 p0 = __half22float2(h2[0]), p1 = __half22float2(h2[1]);
        v0 = p0.x; v1 = p0.y; v2 = p1.x; v3 = p1.y;
    } else {
        const float4 f4 = *reinterpret_cast<const float4*>(static_cast<const float*>(src) + row * ld + base);
        v0 = f4.x; v1 = f4.y; v2 = f4.z; v3 = f4.w;
    }

    __shared__ float s_max[WARPS];
    if constexpr (DO_ROT) {
        __shared__ float smem[K];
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
        for (int stride = 128; stride < K; stride <<= 1) {
#pragma unroll
            for (int rep = 0; rep < 2; ++rep) {
                int p = tid + rep * THREADS;
                int blk = p / stride, off = p - blk * stride;
                int i0 = (blk << 1) * stride + off, i1 = i0 + stride;
                float x0 = smem[i0], x1 = smem[i1];
                smem[i0] = x0 + x1; smem[i1] = x0 - x1;
            }
            __syncthreads();
        }
        const float inv_sqrtK = (K == 512) ? 0.04419417382415922f : 0.02209708691207961f;
        v0 = smem[base + 0] * inv_sqrtK; v1 = smem[base + 1] * inv_sqrtK;
        v2 = smem[base + 2] * inv_sqrtK; v3 = smem[base + 3] * inv_sqrtK;
    }

    float amax = w4a8_warp_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    if (lane == 0) s_max[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = w4a8_warp_max((lane < WARPS) ? s_max[lane] : 0.0f);
        if (lane == 0) s_max[0] = m;
    }
    __syncthreads();

    const float scale = s_max[0] > 0.0f ? (s_max[0] * (1.0f / 127.0f)) : 1.0f;
    const float inv_s = s_max[0] > 0.0f ? (127.0f / s_max[0]) : 0.0f;
    if (tid == 0 && gs_out) gs_out[row] = scale;

    int q0 = max(-127, min(127, __float2int_rn(v0 * inv_s)));
    int q1 = max(-127, min(127, __float2int_rn(v1 * inv_s)));
    int q2 = max(-127, min(127, __float2int_rn(v2 * inv_s)));
    int q3 = max(-127, min(127, __float2int_rn(v3 * inv_s)));
    *reinterpret_cast<uint32_t*>(dst_s8 + row * K + base) =
        (uint32_t(q0 & 0xFF)) | (uint32_t(q1 & 0xFF) << 8) |
        (uint32_t(q2 & 0xFF) << 16) | (uint32_t(q3 & 0xFF) << 24);
}

template <bool GATHER, bool SWIGLU, int WMODE>
__global__ __launch_bounds__(kAdaThreads, 2) void ada_w4a8_gemm_kernel(const AdaGemmArgs a) {
    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ int32_t tok_s[kAdaBT];

    int j, tp;
    if (a.blk_off) {
        const int y = a.blk_off[0] + (int) blockIdx.y;
        if (y >= a.blk_off[a.n]) return;
        int lo = 0, hi = a.n;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (a.blk_off[mid] <= y) lo = mid; else hi = mid;
        }
        j = lo;
        tp = y - a.blk_off[lo];
    } else {
        j = (int) blockIdx.z;
        tp = (int) blockIdx.y;
    }
    const int rb = (int) blockIdx.x;
    const int cnt = a.bounds[j + 1] - a.bounds[j], first = tp * kAdaBT;
    if (first >= cnt) return;
    const int ntiles = first + kTileTokens < cnt ? 2 : 1;
    const int nkt = a.w_cols >> 6;
    const size_t row_bytes = (size_t) nkt * kAdaBlockBytes;
    const uint8_t* blob = a.blob[j];
    const uint8_t* w_src = blob + a.w_off;
    const int brow0 = a.bounds[j] + first;
    const int8_t* a_s8 = reinterpret_cast<const int8_t*>(a.a16);

    if constexpr (GATHER) {
        if ((int) threadIdx.x < ntiles * kTileTokens)
            tok_s[threadIdx.x] = a.ids[brow0 + (first + (int) threadIdx.x < cnt ? (int) threadIdx.x : 0)];
        __syncthreads();
    }

    int8_t*  As     = reinterpret_cast<int8_t*>(smem);
    uint8_t* Bs_raw = smem + 16384;
    int8_t*  Bs     = reinterpret_cast<int8_t*>(smem + 28672);
    float*   B_sc   = reinterpret_cast<float*>(smem + 36864);

    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;
    const bool live = warp_m < ntiles;
    const int gid = lane >> 2, tig = lane & 3;
    const int a_lane_row = lane & 15, a_lane_c16 = lane >> 4;
    const int b_lane_row = lane & 7,  b_lane_c16 = (lane >> 3) & 1;

    const int a_r0 = tid >> 2, a_r1 = (tid + 256) >> 2, a_c16 = tid & 3;
    const int a_soff0 = (a_r0 << 6) + ((a_c16 ^ ((a_r0 >> 1) & 3)) << 4);
    const int a_soff1 = (a_r1 << 6) + ((a_c16 ^ ((a_r1 >> 1) & 3)) << 4);
    const int src_r0 = GATHER ? (a_r0 < ntiles * kTileTokens ? tok_s[a_r0] : tok_s[0])
                              : (brow0 + (first + a_r0 < cnt ? a_r0 : 0));
    const int src_r1 = GATHER ? (a_r1 < ntiles * kTileTokens ? tok_s[a_r1] : tok_s[0])
                              : (brow0 + (first + a_r1 < cnt ? a_r1 : 0));
    const int8_t* gA0 = a_s8 + (size_t) src_r0 * (size_t) a.w_cols + (a_c16 << 4);
    const int8_t* gA1 = a_s8 + (size_t) src_r1 * (size_t) a.w_cols + (a_c16 << 4);

    const int b_row = tid >> 1, half_k = tid & 1;
    const int b_glob_row = ada_b_row<SWIGLU>(rb, b_row, a.half);
    const uintptr_t b_base_addr = reinterpret_cast<uintptr_t>(w_src + (size_t) b_glob_row * row_bytes);
    const int b_soff0 = (b_row << 6) + ((((half_k << 1))     ^ ((b_row >> 1) & 3)) << 4);
    const int b_soff1 = (b_row << 6) + ((((half_k << 1) + 1) ^ ((b_row >> 1) & 3)) << 4);

    constexpr float MULT_S = (WMODE == 1) ? 168.0f : ((WMODE == 2) ? 128.0f : 288.0f);
    constexpr float INV_D  = (WMODE == 1) ? (1.0f / 21.0f) : ((WMODE == 2) ? 0.25f : (1.0f / 18.0f));

    auto load_stage = [&](int kt, int st) {
        const int kb = kt << 6;
        int8_t* as_st = As + st * 8192;
        uint8_t* br_st = Bs_raw + st * 6144;
        cp_async16(as_st + a_soff0, gA0 + kb);
        if (ntiles == 2) cp_async16(as_st + a_soff1, gA1 + kb);
        for (int i = tid; i < kAdaBR * 3; i += kAdaThreads) {
            const int row = i / 3, part = i - row * 3;
            const uint8_t* src_b = w_src + (size_t) ada_b_row<SWIGLU>(rb, row, a.half) * row_bytes + (size_t) kt * 36;
            const uint8_t* src_al = reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(src_b) & ~uintptr_t(15));
            cp_async16(br_st + row * 48 + (part << 4), src_al + (part << 4));
        }
        cp_commit();
    };

    auto unpack_b = [&](int kt, int st) {
        const int pad = int((b_base_addr + (size_t) kt * 36) & 15u);
        const uint8_t* blk = Bs_raw + st * 6144 + b_row * 48 + pad;
        const uint32_t sc4 = *reinterpret_cast<const uint32_t*>(blk);
        float s0, s1, s2, s3;
        w4a8_ue4m3x4(sc4, s0, s1, s2, s3);
        const float smax = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
        const float inv_smax = (smax > 0.0f) ? (MULT_S / smax) : 0.0f;
        if (half_k == 0) B_sc[b_row] = smax * INV_D;

        const float sa = (half_k == 0) ? s0 : s2;
        const float sb = (half_k == 0) ? s1 : s3;
        const int ma = __float2int_rn(sa * inv_smax);
        const int mb = __float2int_rn(sb * inv_smax);

        const uint32_t* wptr = reinterpret_cast<const uint32_t*>(blk + 4 + (half_k << 4));
        const uint32_t w0 = wptr[0], w1 = wptr[1], w2 = wptr[2], w3 = wptr[3];

        uint4 out0, out1;
        out0.x = w4a8_unpack_lo4<WMODE>(w0, ma);
        out0.y = w4a8_unpack_lo4<WMODE>(w1, ma);
        out0.z = w4a8_unpack_hi4<WMODE>(w0, ma);
        out0.w = w4a8_unpack_hi4<WMODE>(w1, ma);

        out1.x = w4a8_unpack_lo4<WMODE>(w2, mb);
        out1.y = w4a8_unpack_lo4<WMODE>(w3, mb);
        out1.z = w4a8_unpack_hi4<WMODE>(w2, mb);
        out1.w = w4a8_unpack_hi4<WMODE>(w3, mb);

        *reinterpret_cast<uint4*>(Bs + b_soff0) = out0;
        *reinterpret_cast<uint4*>(Bs + b_soff1) = out1;
    };

    float facc[4][4][4] = {};

    load_stage(0, 0);
    cp_wait<0>();
    __syncthreads();
    unpack_b(0, 0);
    if (nkt > 1) load_stage(1, 1);
    __syncthreads();

    for (int kt = 0; kt < nkt; ++kt) {
        const int st = kt & 1, nxt = st ^ 1;
        if (live) {
            const int8_t* as_st = As + st * 8192;
#pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                int iacc[2][4][4] = {};
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    unsigned ra[2][4], rb_reg[4][2];
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        const int ar = warp_m * 64 + (mh * 2 + mi) * 16 + a_lane_row;
                        const int ac = ((ks << 1) + a_lane_c16) ^ ((ar >> 1) & 3);
                        ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3],
                                    smem_addr(as_st + (ar << 6) + (ac << 4)));
                    }
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int br = ada_b_tile_row<SWIGLU>(warp_n, r) + b_lane_row;
                        const int bc = ((ks << 1) + b_lane_c16) ^ ((br >> 1) & 3);
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                            : "=r"(rb_reg[r][0]), "=r"(rb_reg[r][1]) : "r"(smem_addr(Bs + (br << 6) + (bc << 4))));
                    }
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                        for (int r = 0; r < 4; ++r)
                            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                : "+r"(iacc[mi][r][0]), "+r"(iacc[mi][r][1]),
                                  "+r"(iacc[mi][r][2]), "+r"(iacc[mi][r][3])
                                : "r"(ra[mi][0]), "r"(ra[mi][1]), "r"(ra[mi][2]), "r"(ra[mi][3]),
                                  "r"(rb_reg[r][0]), "r"(rb_reg[r][1]));
                }
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int sr0 = ada_b_tile_row<SWIGLU>(warp_n, r);
                    const float2 bsv = *reinterpret_cast<const float2*>(&B_sc[sr0 + (tig << 1)]);
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        const int mt = mh * 2 + mi;
                        facc[mt][r][0] = __fmaf_rn(w4a8_i32_to_f32(iacc[mi][r][0]), bsv.x, facc[mt][r][0]);
                        facc[mt][r][1] = __fmaf_rn(w4a8_i32_to_f32(iacc[mi][r][1]), bsv.y, facc[mt][r][1]);
                        facc[mt][r][2] = __fmaf_rn(w4a8_i32_to_f32(iacc[mi][r][2]), bsv.x, facc[mt][r][2]);
                        facc[mt][r][3] = __fmaf_rn(w4a8_i32_to_f32(iacc[mi][r][3]), bsv.y, facc[mt][r][3]);
                    }
                }
            }
        }
        if (kt + 1 < nkt) {
            cp_wait<0>();
            __syncthreads();
            unpack_b(kt + 1, nxt);
            if (kt + 2 < nkt) load_stage(kt + 2, st);
            __syncthreads();
        }
    }
    if (!live) return;

    const int base_m = warp_m * 64 + gid;
    if constexpr (SWIGLU) {
        const float4 tail = *reinterpret_cast<const float4*>(blob + a.tail_off);
#pragma unroll
        for (int mt = 0; mt < 4; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = (int64_t) (brow0 + lr);
                const int64_t sc_row  = GATHER ? (int64_t) tok_s[lr] : (int64_t) (brow0 + lr);
                const float gscale = a.gs ? a.gs[sc_row] : 1.0f;
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int col = rb * 64 + warp_n * 16 + r * 8 + 2 * tig;
                    const float g0 = facc[mt][r][2 * h] * gscale,     g1 = facc[mt][r][2 * h + 1] * gscale;
                    const float u0 = facc[mt][r + 2][2 * h] * gscale, u1 = facc[mt][r + 2][2 * h + 1] * gscale;
                    const float v0 = ada_swiglu_plain(g0, u0, tail);
                    const float v1 = ada_swiglu_plain(g1, u1, tail);
                    *reinterpret_cast<__half2*>(a.dst_f16 + out_row * a.ld_dst + col) = __floats2half2_rn(v0, v1);
                }
            }
    } else {
#pragma unroll
        for (int mt = 0; mt < 4; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = (int64_t) (brow0 + lr);
                const float gscale = a.gs ? a.gs[out_row] : 1.0f;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int col = rb * kAdaBR + warp_n * 32 + r * 8 + 2 * tig;
                    const float v0 = facc[mt][r][2 * h] * gscale, v1 = facc[mt][r][2 * h + 1] * gscale;
                    if (a.dst_bf16)
                        *reinterpret_cast<__nv_bfloat162*>(a.dst_bf16 + out_row * a.ld_dst + col) = __floats2bfloat162_rn(v0, v1);
                    else
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
                }
            }
    }
}

inline void ensure_w4a8_smem(int dev) {
    static std::atomic<bool> raised[64];
    if (raised[dev].load(std::memory_order_acquire)) return;
    auto opt = [](auto fn) {
        ck(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kW4A8Smem), "w4a8 smem");
        ck(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100), "w4a8 carveout");
    };
    opt(ada_w4a8_gemm_kernel<true, true, 1>);
    opt(ada_w4a8_gemm_kernel<false, false, 1>);
    opt(ada_w4a8_gemm_kernel<true, true, 0>);
    opt(ada_w4a8_gemm_kernel<false, false, 0>);
    opt(ada_w4a8_gemm_kernel<true, true, 2>);
    opt(ada_w4a8_gemm_kernel<false, false, 2>);
    raised[dev].store(true, std::memory_order_release);
}

