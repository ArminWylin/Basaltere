// src/kernels/cuda/nvint4_rot.cuh - the env-gated (BASALT_ADA_NVINT4_ROT) Rademacher H_2048 / H_512 FWHT helpers of
// the NVINT4-rotated tile decode (moe_tile.cu's gate_up/down and the peer layout path in moe_tile_peer.cu).
#pragma once

#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace basalt::kernels::moe {

inline bool dec_use_nvint4_rot() {
    static const bool v = []() {
        const char* e = std::getenv("BASALT_ADA_NVINT4_ROT");
        return e && e[0] != '\0' && e[0] != '0';
    }();
    return v;
}

// Rademacher H_2048 -> xh_pos pair layout (word g*8+j holds rotated values g*16+j and g*16+j+8)
static __global__ void fwht_rows_2048_kernel(const float* __restrict__ x, int rows, uint32_t* __restrict__ xh) {
    pdl_wait();
    pdl_launch_dependents();
    const int row = (int) blockIdx.x;
    if (row >= rows) return;
    constexpr int K = 2048, THREADS = 512;
    const int tid = threadIdx.x, lane = tid & 31, base = tid << 2;
    __shared__ float smem[K];

    const float4 f4 = *reinterpret_cast<const float4*>(x + (size_t) row * K + base);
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
    const float inv_s = 0.02209708691207961f; // 1/sqrt(2048)
    uint32_t* out_row = xh + (size_t) row * (K / 2);
#pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
        int w = tid + rep * THREADS; // 0..1023
        int g = w >> 3, j = w & 7;
        __half2 h2 = __floats2half2_rn(smem[g * 16 + j] * inv_s, smem[g * 16 + j + 8] * inv_s);
        out_row[w] = *reinterpret_cast<const uint32_t*>(&h2);
    }
}

// In-place Rademacher H_512 on h [pairs, 512] stored in xh_pos pair layout
static __global__ void fwht_h_inplace_512_kernel(uint32_t* __restrict__ h_u32, int pairs) {
    pdl_wait();
    pdl_launch_dependents();
    const int row = (int) blockIdx.x;
    if (row >= pairs) return;
    constexpr int K = 512, THREADS = 128;
    const int tid = threadIdx.x, lane = tid & 31, base = tid << 2;
    __shared__ float smem[K];

    uint32_t* row_u32 = h_u32 + (size_t) row * (K / 2);
#pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
        int w = tid + rep * THREADS; // 0..255
        int g = w >> 3, j = w & 7;
        uint32_t raw = row_u32[w];
        float2 f = __half22float2(*reinterpret_cast<const __half2*>(&raw));
        smem[g * 16 + j]     = f.x;
        smem[g * 16 + j + 8] = f.y;
    }
    __syncthreads();

    float v0 = smem[base + 0], v1 = smem[base + 1], v2 = smem[base + 2], v3 = smem[base + 3];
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
    const float inv_s = 0.04419417382415922f; // 1/sqrt(512)
#pragma unroll
    for (int rep = 0; rep < 2; ++rep) {
        int w = tid + rep * THREADS;
        int g = w >> 3, j = w & 7;
        __half2 h2 = __floats2half2_rn(smem[g * 16 + j] * inv_s, smem[g * 16 + j + 8] * inv_s);
        row_u32[w] = *reinterpret_cast<const uint32_t*>(&h2);
    }
}

}  // namespace basalt::kernels::moe
