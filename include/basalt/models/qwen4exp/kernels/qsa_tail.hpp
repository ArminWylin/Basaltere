// include/basalt/models/qwen4exp/kernels/qsa_tail.hpp - the QSA sparse-attention tail correction
// (`--qsa-tail-mode off|mean|var|gaussian`).
//
// QSA reads only the top-K cells of a query (`qsa_selection_width(n_kv, s)` of them). The skipped cells still hold
// attention weight, so one virtual "tail token" stands for all of them:
//
//     o = (Z_read * a + Zhat * bhat) / (Z_read + Zhat)
//
// `Z_read` and `a` are the sparse softmax's total weight (`sum exp(s_i)` over the cells read) and its weighted value,
// `Zhat` and `bhat` the tail token's weight and value (arXiv:2612.38347 "tail-token", Prop. 2 / Alg. 1; the value
// formula is the paper's). With `q_s = q / sqrt(head_dim)` (the softmax scale folded into the query):
//
//     mu = q_s . kbar          kbar  = mean key of the prefix
//     sigma^2 = q_s^T C_kk q_s C_kk  = covariance of the prefix keys
//     kappa = C_vk q_s         C_vk  = covariance between prefix values and keys
//     alpha = (c - mu - sigma^2) / sigma
//     log Zhat = log n_F + mu + sigma^2/2 + log Phi(alpha)
//     bhat = vbar + kappa * (1 - h(alpha)/sigma),   h = phi / Phi,   vbar = mean value of the prefix
//
// The cut `c` is the weakest EXACT attention logit `q.k_i/sqrt(d)` among the cells QSA read (computed by the merge
// kernel's own K-only pass over the ids, in the softmax's own absolute scale). The statistics are taken over every
// cell of the prefix, including the cells that were read (the paper's Section 3.3), from running sums no query
// depends on: `n`, `sum_k`, `sum_v` and, for `gaussian`, the two d x d FP32 product sums `S_kk` and `S_kvT`.
//
// Mode ladder:
//   mean      (`kQsaTailMean`, DemandKV-like): running mean only, O(d) state; log Zhat = log n_u + mu, bhat = vbar.
//   var       (`kQsaTailVar`, RetroInferV2-like): + the diagonal key variance and key-value covariance, O(d) state;
//             no cut correction (the complete-group formula): log Zhat = log n_u + mu + sigma_d^2/2, bhat = vbar+kd.
//   gaussian  (`kQsaTailGaussian`, the paper): the full d x d moments and the cut correction (O(d^2) state).
//
// State layout, per KV head (floats, `qsa_tail_head_stride`): [n, pad 3 | sum_k d | sum_v d | ...], where the trailing
// part is nothing (`mean`), `kk_diag d | vk_diag d` (`var`) or `S_kk d*d | S_kvT d*d` (`gaussian`). The three pad
// floats put the matrices on a 16-byte boundary for the kernel's float4 reads; `S_kvT[b][a]` is `sum_i k_i[b] v_i[a]`,
// so both are read row-contiguous from the per-dimension thread.
//
// The statistics are held in the UN-ROTATED post-RoPE basis: the Hadamard rotation NVFP4 applies to K and V is
// orthonormal, so `q_s^T C q_s` and the merged output are basis-invariant once the query is rotated back. The merge
// kernel rotates the query for its score pass (the stored rows are rotated) and leaves the statistics alone.
//
// Causal rule: the sums are updated AFTER a layer's attention step, so they cover exactly the prefix `[0, p0)` of a
// prefill chunk (a chunk's own rows are not in its own statistics) and `[0, n_kv)` for a decoded token. A row whose
// selection is the identity (`n_kv <= width`, nothing skipped) or whose statistics are empty is left BITWISE
// untouched (`off` and the pre-change path are the same code).
#pragma once

#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define BASALT_TAIL_HD __host__ __device__
#else
#define BASALT_TAIL_HD
#endif

namespace basalt::kernels {

/// Mode codes, matching `basalt::models::qwen4exp::QsaTailMode` (`options.hpp`).
inline constexpr int kQsaTailOff = 0, kQsaTailMean = 1, kQsaTailVar = 2, kQsaTailGaussian = 3;

/// Floats one KV head's statistics need: 0 when off.
BASALT_TAIL_HD inline int64_t qsa_tail_head_stride(int mode, int head_dim) {
    if (mode == kQsaTailMean) return 4 + 2 * (int64_t) head_dim;
    if (mode == kQsaTailVar) return 4 + 4 * (int64_t) head_dim;
    if (mode == kQsaTailGaussian) return 4 + 2 * (int64_t) head_dim + 2 * (int64_t) head_dim * head_dim;
    return 0;
}

/// Bytes one QSA layer's running sums need (0 when off).
inline uint64_t qsa_tail_layer_bytes(int mode, const QsaShapes& s) {
    return (uint64_t) s.n_head_kv * (uint64_t) qsa_tail_head_stride(mode, (int) s.head_dim) * sizeof(float);
}

// ---- the tail token's arithmetic, shared by the kernels and the CPU reference ----

/// log Phi(a) (standard normal CDF), branch-stable: erfc down to a = -8, the asymptotic series below that.
BASALT_TAIL_HD inline float qsa_tail_log_phi(float a) {
    if (a >= 8.0f) return 0.0f;
    if (a > -8.0f) {
        const float p = 0.5f * erfcf(-a * 0.70710678118654752f);
        if (p > 1e-30f) return logf(p);
    }
    const float t = 1.0f / (a * a);   // |a| > 8
    return -0.5f * a * a - logf(-a) - 0.91893853320467274f + (-t + 2.5f * t * t);
}

/// h(a) = phi(a) / Phi(a), the inverse Mills ratio: erfc branch down to a = -8, -a - 1/a + 2/a^3 below.
BASALT_TAIL_HD inline float qsa_tail_mills(float a) {
    if (a >= 8.0f) return 0.0f;
    if (a > -8.0f) {
        const float p = 0.5f * erfcf(-a * 0.70710678118654752f);
        if (p > 1e-30f) return 0.39894228040143268f * expf(-0.5f * a * a) / p;
    }
    const float t = 1.0f / a;
    return -a - t + 2.0f * t * t * t;
}

/// The virtual token from the statistics' moments: logits `logZ` and the multiplier `kf` on the covariance term.
/// `n_far` is the count the weight is estimated from (`n_u` for mean/var, all prefix cells for gaussian). `cut` is
/// the weakest selected attention logit (used by `gaussian` only). Both outputs stay finite for any finite input.
BASALT_TAIL_HD inline void qsa_tail_moments(int mode, float n_far, float n_far_gauss, float mu, float var, float cut,
                                            float* log_z, float* kf) {
    if (mode == kQsaTailGaussian) {
        const float sigma = fmaxf(sqrtf(fmaxf(var, 0.0f)), 1e-3f);
        float alpha = (cut - mu - var) / sigma;
        alpha = fminf(fmaxf(alpha, -30.0f), 30.0f);
        *log_z = logf(fmaxf(n_far_gauss, 1.0f)) + mu + 0.5f * var + qsa_tail_log_phi(alpha);
        const float ratio = qsa_tail_mills(alpha) / sigma;
        *kf = fminf(fmaxf(1.0f - ratio, 0.0f), 1.0f);
    } else if (mode == kQsaTailVar) {
        *log_z = logf(fmaxf(n_far, 1.0f)) + mu + 0.5f * fmaxf(var, 0.0f);
        *kf = 1.0f;
    } else {
        *log_z = logf(fmaxf(n_far, 1.0f)) + mu;
        *kf = 0.0f;
    }
}

// ---- device entry points (qsa_tail.cu) ----

/// Accumulate `rows` post-RoPE, UN-ROTATED K/V rows into a layer's statistics. `k`/`v` are
/// [rows][n_head_kv][head_dim], bf16 (u16) when `bf16`, else fp32. No-op for `mode == kQsaTailOff` or head_dim
/// other than 256.
void qsa_tail_accum(float* stats, int mode, const QsaShapes& s, const void* k, const void* v, int64_t rows,
                    bool bf16, void* stream);

/// The tail token merged into the layer's already-GATED attention rows (`attn`, [n_rows][n_head][head_dim], fp32 or
/// fp16 by `out_f16`), in place. `q` is the post-RoPE un-rotated query rows, `gate` the gate half of each head's
/// 2*head_dim query row (both [n_rows][n_head][head_dim], bf16 when `q_bf16`; `gate` null = no gate). `ids`/
/// `steps`/`cap` as the attention kernels take them (one step record per row). For each (row, head) the kernel
/// computes the sparse softmax's `log Z_read` and its cut over the row's selected cells, builds the tail token from
/// the layer's statistics, and writes `a + w * (sigmoid(gate) * bhat - a)` with `w = Zhat / (Z_read + Zhat)`.
/// A row whose `n_kv <= width` (nothing skipped) or whose statistics are empty is not written at all.
/// `out_w` ([n_rows][n_head]) and `out_bhat` ([n_rows][n_head][head_dim]) are optional diagnostics (tests).
void qsa_tail_merge(const QsaAttnPools& pools, const float* stats, int mode, const QsaShapes& s, const int32_t* ids,
                    const int32_t* steps, int64_t cap, int64_t n_rows, const void* q, const void* gate, void* attn,
                    bool out_f16, bool q_bf16, void* stream, float* out_w = nullptr, float* out_bhat = nullptr);

}  // namespace basalt::kernels
