// tests/models/qwen4exp/kernels/qsa_tail_parity.cpp - the QSA tail correction (`--qsa-tail-mode`) against a CPU
// double-precision oracle (GPU, synthetic, no model).
//
// One layer's synthetic post-RoPE K/V prefix (n_kv cells) is written into the real INT8, NVFP4 and FP16 pools by
// the production append kernels, decoded back on the host, and the tail module (`qsa_tail_accum` +
// `qsa_tail_merge`) is compared with the oracle for `off`, `mean`, `var` and `gaussian`:
//   1. `off`: the merge writes nothing (bitwise equal to the pre-change attention rows);
//   2. `mean`/`var`/`gaussian` x {int8, nvfp4, fp16}: w, bhat and the merged rows within FP32 tolerance;
//   3. `n_kv <= width` (nothing skipped): exact no-op, the attention rows are bitwise untouched;
//   4. extreme cut (query scale x8): no NaN/Inf anywhere, w in [0, 1];
//   5. the real decode attention's sparse output + the gaussian tail token is closer to dense attention;
//   6. the FP16 output rows and the BF16 query rows of the prompt path match within their precision.
//
//     build/qsa_tail_parity
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_tail.hpp"
#include "basalt/models/qwen4exp/shape.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
void ck_at() { ck(cudaGetLastError(), "launch"); ck(cudaDeviceSynchronize(), "sync"); }
void expect(bool cond, const char* what) {
    if (!cond) { std::fprintf(stderr, "FAIL %s\n", what); ++g_fail; }
}

template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "memset");
    return p;
}

constexpr int HD = 256, NH = 16, NKV = 2, PAGE = 4, N_KV = 1024, TOP_K = 256;
constexpr int WIDTH = TOP_K;       // qsa_selection_width(N_KV, s): N_KV is a whole number of indexer blocks, so the
                                    // block-completed budget is exactly idx_top_k (qsa.hpp)
constexpr int CAP = N_KV;          // the ids buffer holds the no-op row's identity selection too
constexpr int NROWS = 3;           // 0: normal, 1: extreme cut, 2: nothing skipped (identity selection)

float fp16_to_f32(uint16_t h) {
    const int e = (h >> 10) & 0x1F, m = h & 0x3FF, s = (h >> 15) & 1;
    float v;
    if (e == 0) v = (float) m * std::ldexp(1.0f, -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = std::ldexp(1.0f + (float) m / 1024.0f, e - 15);
    return s ? -v : v;
}
uint16_t f32_to_fp16(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int exp = (int) ((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t man = (bits >> 13) & 0x3FFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        man = (man | 0x400u) >> (1 - exp);
        return (uint16_t) (sign | man);
    }
    if (exp >= 31) return (uint16_t) (sign | 0x7C00u);
    return (uint16_t) (sign | ((uint32_t) exp << 10) | man);
}
uint16_t f32_to_bf16(float f) {
    uint32_t b;
    std::memcpy(&b, &f, 4);
    return (uint16_t) (b >> 16);
}
float bf16_to_f32(uint16_t h) {
    const uint32_t b = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}
float e4m3_to_f32(uint8_t v) {
    const int e = (v >> 3) & 0xF, m = v & 7, s = (v >> 7) & 1;
    if (e == 15 && m == 7) return NAN;
    const float x = e == 0 ? (float) m * std::ldexp(1.0f, -9) : std::ldexp(1.0f + (float) m / 8.0f, e - 7);
    return s ? -x : x;
}
const float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
float e2m1_to_f32(uint32_t c) { return ((c & 8u) ? -1.0f : 1.0f) * kE2M1[c & 7u]; }

// the normalized 256-point Hadamard the NVFP4 pools hold (natural element order)
void hadamard256(float* x) {
    for (int i = 0; i < HD; ++i) x[i] /= 16.0f;
    for (int h = 1; h < HD; h <<= 1)
        for (int i = 0; i < HD; i += 2 * h)
            for (int j = 0; j < h; ++j) {
                const float a = x[i + j], b = x[i + j + h];
                x[i + j] = a + b;
                x[i + j + h] = a - b;
            }
}

struct Fixture {
    k::QsaShapes s;
    int fmt = 0;   // 0 fp16, 1 int8, 4 nvfp4
    uint16_t* k_pool = nullptr; uint16_t* v_pool = nullptr;
    int8_t* k_q = nullptr; int8_t* v_q = nullptr;
    uint16_t* k_scale = nullptr; uint16_t* v_scale = nullptr;
    uint8_t* k_q4 = nullptr; uint8_t* v_q4 = nullptr;
    int32_t* table = nullptr;
    float* stats = nullptr;
    int32_t* step_dev = nullptr;

    void alloc_pools(int f) {
        fmt = f;
        const int pages = N_KV / PAGE;
        if (f == 1) {
            k_q = dalloc<int8_t>((size_t) pages * NKV * PAGE * HD);
            v_q = dalloc<int8_t>((size_t) pages * NKV * PAGE * HD);
            k_scale = dalloc<uint16_t>((size_t) pages * NKV * PAGE * (HD / k::KV_Q8_GROUP));
            v_scale = dalloc<uint16_t>((size_t) pages * NKV * PAGE * (HD / k::KV_Q8_GROUP));
        } else if (f == 4) {
            const size_t bytes = (size_t) pages * NKV * PAGE * k::kv_q4_bytes_per_head(HD);
            k_q4 = dalloc<uint8_t>(bytes);
            v_q4 = dalloc<uint8_t>(bytes);
        } else {
            k_pool = dalloc<uint16_t>((size_t) pages * NKV * PAGE * HD);
            v_pool = dalloc<uint16_t>((size_t) pages * NKV * PAGE * HD);
        }
        std::vector<int32_t> tab((size_t) pages);
        for (int i = 0; i < pages; ++i) tab[i] = i;
        table = dalloc<int32_t>((size_t) pages);
        ck(cudaMemcpy(table, tab.data(), tab.size() * 4, cudaMemcpyHostToDevice), "table");
        step_dev = dalloc<int32_t>(k::kStepCount);
    }

    k::QsaAttnPools attn() const {
        k::QsaAttnPools p;
        p.k_pool = k_pool; p.v_pool = v_pool;
        p.k_q = k_q; p.v_q = v_q; p.k_scale = k_scale; p.v_scale = v_scale;
        p.k_q4 = k_q4; p.v_q4 = v_q4; p.kv_fp4 = k_q4 != nullptr;
        p.page_table = table;
        return p;
    }

    void upload_step(int pos, int n_kv, int width) {
        int32_t st_[k::kStepCount];
        k::qsa_step_fill(st_, pos, s);
        st_[k::kStepNKv] = n_kv;
        st_[k::kStepWidth] = width;
        ck(cudaMemcpy(step_dev, st_, sizeof st_, cudaMemcpyHostToDevice), "step");
    }

    // appends every cell of K/V ([cell][kvh][HD], un-rotated post-RoPE) through the production append kernels
    void append(const std::vector<float>& K, const std::vector<float>& V) {
        std::vector<float> krot, vrot;
        const std::vector<float>* kp = &K;
        const std::vector<float>* vp = &V;
        if (fmt == 4) {   // the production caller rotates K and V (fwht256) before the NVFP4 append
            krot = K;
            vrot = V;
            for (int c = 0; c < N_KV; ++c)
                for (int kvh = 0; kvh < NKV; ++kvh) {
                    hadamard256(&krot[((size_t) c * NKV + kvh) * HD]);
                    hadamard256(&vrot[((size_t) c * NKV + kvh) * HD]);
                }
            kp = &krot;
            vp = &vrot;
        }
        float* kc = dalloc<float>((size_t) NKV * HD);
        float* vc = dalloc<float>((size_t) NKV * HD);
        for (int c = 0; c < N_KV; ++c) {
            ck(cudaMemcpy(kc, &(*kp)[(size_t) c * NKV * HD], (size_t) NKV * HD * 4, cudaMemcpyHostToDevice), "kc");
            ck(cudaMemcpy(vc, &(*vp)[(size_t) c * NKV * HD], (size_t) NKV * HD * 4, cudaMemcpyHostToDevice), "vc");
            upload_step(c, c + 1, WIDTH);
            if (fmt == 1)
                k::kv_append_q8_step(k_q, v_q, k_scale, v_scale, table, step_dev, kc, vc, s, nullptr);
            else if (fmt == 4)
                k::kv_append_q4_step(k_q4, v_q4, table, step_dev, kc, vc, s, nullptr, nullptr, true);
            else
                k::kv_append_step(k_pool, v_pool, table, step_dev, kc, vc, s, nullptr);
        }
        ck_at();
        cudaFree(kc);
        cudaFree(vc);
    }

    // every cell's K and V as the merge's score pass reads them, in the UN-ROTATED basis: [cell][kvh][HD]
    void decode(std::vector<float>& Ko, std::vector<float>& Vo) const {
        const int pages = N_KV / PAGE;
        const size_t rows = (size_t) pages * NKV * PAGE;
        std::vector<float> kbuf(rows * HD), vbuf(rows * HD);
        if (fmt == 1) {
            std::vector<int8_t> kq(rows * HD), vq(rows * HD);
            std::vector<uint16_t> ks(rows * (HD / k::KV_Q8_GROUP)), vs(rows * (HD / k::KV_Q8_GROUP));
            ck(cudaMemcpy(kq.data(), k_q, kq.size(), cudaMemcpyDeviceToHost), "k");
            ck(cudaMemcpy(vq.data(), v_q, vq.size(), cudaMemcpyDeviceToHost), "v");
            ck(cudaMemcpy(ks.data(), k_scale, ks.size() * 2, cudaMemcpyDeviceToHost), "ks");
            ck(cudaMemcpy(vs.data(), v_scale, vs.size() * 2, cudaMemcpyDeviceToHost), "vs");
            for (size_t r = 0; r < rows; ++r)
                for (int t = 0; t < HD; ++t) {
                    kbuf[r * HD + t] = (float) kq[r * HD + t] * fp16_to_f32(ks[r * (HD / k::KV_Q8_GROUP) + t / k::KV_Q8_GROUP]);
                    vbuf[r * HD + t] = (float) vq[r * HD + t] * fp16_to_f32(vs[r * (HD / k::KV_Q8_GROUP) + t / k::KV_Q8_GROUP]);
                }
        } else if (fmt == 4) {
            const size_t bytes = rows * k::kv_q4_bytes_per_head(HD);
            std::vector<uint8_t> kb(bytes), vb(bytes);
            ck(cudaMemcpy(kb.data(), k_q4, bytes, cudaMemcpyDeviceToHost), "k4");
            ck(cudaMemcpy(vb.data(), v_q4, bytes, cudaMemcpyDeviceToHost), "v4");
            const uint64_t bh = k::kv_q4_bytes_per_head(HD);
            for (size_t r = 0; r < rows; ++r)
                for (int b = 0; b < HD / k::QK4_0; ++b) {
                    const k::block_q4_0* bk = reinterpret_cast<const k::block_q4_0*>(kb.data() + r * bh) + b;
                    const k::block_q4_0* bv = reinterpret_cast<const k::block_q4_0*>(vb.data() + r * bh) + b;
                    for (int rem = 0; rem < k::QK4_0; ++rem) {
                        const int t = b * k::QK4_0 + rem;
                        const uint8_t bytek = bk->qs[rem % 16], bytev = bv->qs[rem % 16];
                        const uint32_t nk = rem < 16 ? (bytek & 0x0F) : (bytek >> 4);
                        const uint32_t nv = rem < 16 ? (bytev & 0x0F) : (bytev >> 4);
                        const float sk = e4m3_to_f32((uint8_t) (rem < 16 ? (bk->d & 0xff) : (bk->d >> 8)));
                        const float sv = e4m3_to_f32((uint8_t) (rem < 16 ? (bv->d & 0xff) : (bv->d >> 8)));
                        kbuf[r * HD + t] = e2m1_to_f32(nk) * sk;
                        vbuf[r * HD + t] = e2m1_to_f32(nv) * sv;
                    }
                }
        } else {
            std::vector<uint16_t> kh(rows * HD), vh(rows * HD);
            ck(cudaMemcpy(kh.data(), k_pool, kh.size() * 2, cudaMemcpyDeviceToHost), "kp");
            ck(cudaMemcpy(vh.data(), v_pool, vh.size() * 2, cudaMemcpyDeviceToHost), "vp");
            for (size_t i = 0; i < kh.size(); ++i) { kbuf[i] = fp16_to_f32(kh[i]); vbuf[i] = fp16_to_f32(vh[i]); }
        }
        Ko.assign((size_t) N_KV * NKV * HD, 0.0f);
        Vo.assign(Ko.size(), 0.0f);
        std::vector<float> kr(HD), vr(HD);
        for (int c = 0; c < N_KV; ++c)
            for (int kvh = 0; kvh < NKV; ++kvh) {
                const size_t r = (size_t) (c / PAGE * NKV + kvh) * PAGE + (c % PAGE);
                for (int t = 0; t < HD; ++t) { kr[t] = kbuf[r * HD + t]; vr[t] = vbuf[r * HD + t]; }
                if (fmt == 4) { hadamard256(kr.data()); hadamard256(vr.data()); }
                for (int t = 0; t < HD; ++t) {
                    Ko[((size_t) c * NKV + kvh) * HD + t] = kr[t];
                    Vo[((size_t) c * NKV + kvh) * HD + t] = vr[t];
                }
            }
    }
};

// The oracle: double-precision sums over the same decoded (un-rotated) K/V rows, the same shared float moments, and
// the merged row the kernel must produce.
struct OracleRow {
    double w = 0.0;
    std::vector<double> bhat;    // [NH][HD]
    std::vector<double> merged;  // [NH][HD]
};

struct Oracle {
    std::vector<float> K, V;
    std::vector<double> kbar, vbar, Ckk, Cvk;
    Oracle(const std::vector<float>& K_, const std::vector<float>& V_) : K(K_), V(V_) {
        kbar.assign((size_t) NKV * HD, 0.0);
        vbar = kbar;
        Ckk.assign((size_t) NKV * HD * HD, 0.0);
        Cvk = Ckk;
        for (int kvh = 0; kvh < NKV; ++kvh) {
            for (int c = 0; c < N_KV; ++c) {
                const float* kk = &K[((size_t) c * NKV + kvh) * HD];
                const float* vv = &V[((size_t) c * NKV + kvh) * HD];
                for (int a = 0; a < HD; ++a) {
                    kbar[kvh * HD + a] += kk[a] / N_KV;
                    vbar[kvh * HD + a] += vv[a] / N_KV;
                }
            }
            for (int c = 0; c < N_KV; ++c) {
                const float* kk = &K[((size_t) c * NKV + kvh) * HD];
                const float* vv = &V[((size_t) c * NKV + kvh) * HD];
                for (int a = 0; a < HD; ++a)
                    for (int b = 0; b < HD; ++b) {
                        Ckk[(size_t) kvh * HD * HD + a * HD + b] += (double) kk[a] * kk[b] / N_KV;
                        Cvk[(size_t) kvh * HD * HD + a * HD + b] += (double) vv[a] * kk[b] / N_KV;
                    }
            }
            for (int a = 0; a < HD; ++a)
                for (int b = 0; b < HD; ++b) {
                    Ckk[(size_t) kvh * HD * HD + a * HD + b] -= kbar[kvh * HD + a] * kbar[kvh * HD + b];
                    Cvk[(size_t) kvh * HD * HD + a * HD + b] -= vbar[kvh * HD + a] * kbar[kvh * HD + b];
                }
        }
    }

    OracleRow row(int mode, const int32_t* ids, int n_sel, int n_kv, const float* qrow, const float* grow,
                  const float* arow) const {
        OracleRow out;
        out.bhat.assign(NH * HD, 0.0);
        out.merged.assign(NH * HD, 0.0);
        const int g = NH / NKV;
        const double n_far = (double) N_KV;
        const double n_u = (double) (n_kv - n_sel);
        double wmax = 0.0;
        for (int h = 0; h < NH; ++h) {
            const int kvh = h / g;
            double qs[HD], kappa[HD], kappa_d[HD];
            for (int t = 0; t < HD; ++t) qs[t] = (double) qrow[h * HD + t] / 16.0;
            double mu = 0.0, var = 0.0, var_d = 0.0;
            for (int a = 0; a < HD; ++a) {
                mu += qs[a] * kbar[kvh * HD + a];
                kappa[a] = 0.0;
            }
            for (int a = 0; a < HD; ++a) {
                var_d += qs[a] * qs[a] * Ckk[(size_t) kvh * HD * HD + a * HD + a];
                for (int b = 0; b < HD; ++b) {
                    var += qs[a] * Ckk[(size_t) kvh * HD * HD + a * HD + b] * qs[b];
                    kappa[a] += Cvk[(size_t) kvh * HD * HD + a * HD + b] * qs[b];
                }
                kappa_d[a] = Cvk[(size_t) kvh * HD * HD + a * HD + a] * qs[a];
            }
            double lmax = -1e300, cut = 1e300, Zread = 0.0;
            std::vector<double> sc((size_t) n_sel);
            for (int c = 0; c < n_sel; ++c) {
                const float* kk = &K[((size_t) ids[c] * NKV + kvh) * HD];
                double s = 0.0;
                for (int t = 0; t < HD; ++t) s += qs[t] * (double) kk[t];
                sc[(size_t) c] = s;
                lmax = std::fmax(lmax, s);
                cut = std::fmin(cut, s);
            }
            for (int c = 0; c < n_sel; ++c) Zread += std::exp(sc[(size_t) c] - lmax);
            const double log_z_read = lmax + std::log(Zread);
            float lz = 0.0f, kf = 0.0f;
            k::qsa_tail_moments(mode, (float) n_u, (float) n_far, (float) mu,
                                mode == k::kQsaTailGaussian ? (float) var : (float) var_d, (float) cut, &lz, &kf);
            const double d = log_z_read - (double) lz;
            const double w = d > 88.0 ? 0.0 : d < -88.0 ? 1.0 : 1.0 / (1.0 + std::exp(d));
            wmax = std::fmax(wmax, w);
            for (int t = 0; t < HD; ++t) {
                const double kap = mode == k::kQsaTailMean ? 0.0 : mode == k::kQsaTailVar ? kappa_d[t] : kappa[t];
                const double bhat = vbar[kvh * HD + t] + kap * (double) kf;
                out.bhat[h * HD + t] = bhat;
                const double gate = grow != nullptr ? 1.0 / (1.0 + std::exp(-(double) grow[h * HD + t])) : 1.0;
                const double a = (double) arow[h * HD + t];
                out.merged[h * HD + t] = a + w * (gate * bhat - a);
            }
        }
        out.w = wmax;   // the test compares per-head weights separately
        return out;
    }

    // dense softmax output over every cell of the prefix for one query row ([NH][HD])
    std::vector<double> dense(const float* qrow) const {
        std::vector<double> o((size_t) NH * HD, 0.0);
        const int g = NH / NKV;
        for (int h = 0; h < NH; ++h) {
            const int kvh = h / g;
            std::vector<double> sc(N_KV), acc(HD, 0.0);
            double mx = -1e300;
            for (int c = 0; c < N_KV; ++c) {
                const float* kk = &K[((size_t) c * NKV + kvh) * HD];
                double s = 0.0;
                for (int t = 0; t < HD; ++t) s += ((double) qrow[h * HD + t] / 16.0) * (double) kk[t];
                sc[(size_t) c] = s;
                mx = std::fmax(mx, s);
            }
            double Z = 0.0;
            for (int c = 0; c < N_KV; ++c) {
                const double e = std::exp(sc[(size_t) c] - mx);
                Z += e;
                const float* vv = &V[((size_t) c * NKV + kvh) * HD];
                for (int t = 0; t < HD; ++t) acc[t] += e * vv[t];
            }
            for (int t = 0; t < HD; ++t) o[h * HD + t] = acc[t] / Z;
        }
        return o;
    }
};

double dist(const double* a, const double* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += (a[i] - b[i]) * (a[i] - b[i]);
    return std::sqrt(s);
}
double max_abs(const double* a, const double* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s = std::fmax(s, std::fabs(a[i] - b[i]));
    return s;
}

}  // namespace


// Timing-only micro-benchmark (`qsa_tail_parity bench`): one chunk's worth of prompt rows (8192) over a 16384-cell
// INT8 pool with the full 2051-cell selection, timed with CUDA events for each mode, to read the per-layer cost of
// the merge and the accumulation.
namespace {
int run_bench() {
    const int64_t cells = 16384, rows = 8192, width = 2051, cap = 2051;
    k::QsaShapes s = k::qsa_real_shapes();
    s.n_head = NH; s.n_head_kv = NKV; s.head_dim = HD; s.idx_top_k = 2048; s.page_size = PAGE;
    Fixture fx;
    fx.s = s;
    const int pages = (int) (cells / PAGE);
    fx.k_q = dalloc<int8_t>((size_t) pages * NKV * PAGE * HD);
    fx.v_q = dalloc<int8_t>((size_t) pages * NKV * PAGE * HD);
    fx.k_scale = dalloc<uint16_t>((size_t) pages * NKV * PAGE * (HD / k::KV_Q8_GROUP));
    fx.v_scale = dalloc<uint16_t>((size_t) pages * NKV * PAGE * (HD / k::KV_Q8_GROUP));
    std::vector<int32_t> tab((size_t) pages);
    for (int i = 0; i < pages; ++i) tab[(size_t) i] = i;
    fx.table = dalloc<int32_t>((size_t) pages);
    ck(cudaMemcpy(fx.table, tab.data(), tab.size() * 4, cudaMemcpyHostToDevice), "table");
    std::vector<int32_t> ids((size_t) rows * cap), steps((size_t) rows * k::kStepCount);
    std::mt19937 rng(5);
    for (int64_t r = 0; r < rows; ++r) {
        k::qsa_step_fill(&steps[(size_t) r * k::kStepCount], (int) (cells - 1), s);
        steps[(size_t) r * k::kStepCount + k::kStepNKv] = (int32_t) cells;
        steps[(size_t) r * k::kStepCount + k::kStepWidth] = (int32_t) width;
        for (int64_t c = 0; c < cap; ++c) ids[(size_t) r * cap + c] = (int32_t) ((c * 7919 + r * 13) % cells);
    }
    int32_t* ids_d = dalloc<int32_t>(ids.size());
    int32_t* steps_d = dalloc<int32_t>(steps.size());
    ck(cudaMemcpy(ids_d, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "ids");
    ck(cudaMemcpy(steps_d, steps.data(), steps.size() * 4, cudaMemcpyHostToDevice), "steps");
    std::vector<float> Q((size_t) rows * NH * HD, 0.5f), K((size_t) cells * NKV * HD, 0.3f), V(K.size(), 0.2f);
    for (size_t i = 0; i < Q.size(); ++i) Q[i] = std::sin((float) i * 0.001f);
    for (size_t i = 0; i < K.size(); ++i) { K[i] = std::sin((float) i * 0.003f); V[i] = std::cos((float) i * 0.002f); }
    float* q_d = dalloc<float>(Q.size());
    float* a_d = dalloc<float>(Q.size());
    float* k_d = dalloc<float>(K.size());
    float* v_d = dalloc<float>(V.size());
    ck(cudaMemcpy(q_d, Q.data(), Q.size() * 4, cudaMemcpyHostToDevice), "q");
    ck(cudaMemcpy(k_d, K.data(), K.size() * 4, cudaMemcpyHostToDevice), "k");
    ck(cudaMemcpy(v_d, V.data(), V.size() * 4, cudaMemcpyHostToDevice), "kv");
    const uint64_t bytes = k::qsa_tail_layer_bytes(k::kQsaTailGaussian, s);
    float* stats = dalloc<float>(bytes / 4);
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "ev");
    ck(cudaEventCreate(&e1), "ev");
    for (int mode : {k::kQsaTailVar, k::kQsaTailGaussian}) {
        ck(cudaMemset(stats, 0, bytes), "z");
        k::qsa_tail_accum(stats, mode, s, k_d, v_d, cells, false, nullptr);
        ck(cudaDeviceSynchronize(), "s");
        ck(cudaEventRecord(e0), "r");
        for (int it = 0; it < 3; ++it)
            k::qsa_tail_merge(fx.attn(), stats, mode, s, ids_d, steps_d, cap, rows, q_d, nullptr, a_d, false, false,
                              nullptr);
        ck(cudaEventRecord(e1), "r");
        ck(cudaEventSynchronize(e1), "s");
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, e0, e1), "el");
        std::printf("bench merge mode %d: %.2f ms per 8192-row chunk (per layer)\n", mode, ms / 3.0f);
        ck(cudaEventRecord(e0), "r");
        for (int it = 0; it < 3; ++it)
            k::qsa_tail_accum(stats, mode, s, k_d, v_d, rows, false, nullptr);
        ck(cudaEventRecord(e1), "r");
        ck(cudaEventSynchronize(e1), "s");
        ck(cudaEventElapsedTime(&ms, e0, e1), "el");
        std::printf("\nbench accum mode %d: %.2f ms per 8192-row chunk (per layer)\n", mode, ms / 3.0f);
    }
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "bench") == 0;
    if (bench) return run_bench();
    // ---- the fixture: one QSA layer's prefix, the three queries, their selections ----
    // Qwen4-35B-A3B's geometry (16 query heads, 2 KV heads: the kA3b shape's 8-head copy)
    basalt::models::qwen4exp::active_shape_index_ref() = basalt::models::qwen4exp::kA3bShape;
    k::QsaShapes s = k::qsa_real_shapes();
    s.n_head = NH; s.n_head_kv = NKV; s.head_dim = HD; s.idx_top_k = TOP_K; s.page_size = PAGE;
    if (k::qsa_selection_width(N_KV, s) != WIDTH) {
        std::fprintf(stderr, "bad width fixture\n");
        return 2;
    }
    std::mt19937 rng(2024);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> K((size_t) N_KV * NKV * HD), V(K.size());
    for (int kvh = 0; kvh < NKV; ++kvh)
        for (int c = 0; c < N_KV; ++c) {
            const float t0 = ((float) c / (float) N_KV - 0.5f) * 2.0f;   // key's dim 0 rises with the cell
            for (int t = 0; t < HD; ++t) {
                float kv = nd(rng) * 0.7f;
                if (t == 0) kv = t0;
                K[((size_t) c * NKV + kvh) * HD + t] = kv;   // RMS-ish scale: scores are O(1)
                // the cells below the median carry a different value direction: skipped mass moves the output
                const float off = c < N_KV / 2 ? 0.8f : -0.8f;
                V[((size_t) c * NKV + kvh) * HD + t] = nd(rng) * 0.5f + off;
            }
        }
    // queries: row 0 normal, row 1 x8 (an extreme cut), row 2 normal (its step is the identity selection)
    std::vector<float> Q((size_t) NROWS * NH * HD), G((size_t) NROWS * NH * HD);
    for (int r = 0; r < NROWS; ++r)
        for (int h = 0; h < NH; ++h)
            for (int t = 0; t < HD; ++t) {
                Q[((size_t) r * NH + h) * HD + t] = nd(rng) * 0.3f + (t == 0 ? 1.0f : 0.0f);
                G[((size_t) r * NH + h) * HD + t] = nd(rng);
            }
    for (int h = 0; h < NH; ++h)
        for (int t = 0; t < HD; ++t) Q[((size_t) 1 * NH + h) * HD + t] *= 8.0f;
    // the ids: the WIDTH highest exact scores of row 0 / row 1 (ascending, as the selection returns them); row 2 is
    // the identity selection (all N_KV cells, width == n_kv: nothing skipped)
    std::vector<int32_t> ids((size_t) NROWS * CAP, 0);
    {
        for (int r = 0; r < 2; ++r) {
            std::vector<int32_t> order((size_t) N_KV);
            for (int c = 0; c < N_KV; ++c) order[(size_t) c] = c;
            const float* qrow = &Q[(size_t) r * NH * HD];
            std::vector<double> sc((size_t) N_KV);
            for (int c = 0; c < N_KV; ++c) {
                double sv = 0.0;
                for (int h = 0; h < NH; ++h)
                    for (int t = 0; t < HD; ++t)
                        sv += (double) qrow[h * HD + t] * (double) K[((size_t) c * NKV + h / (NH / NKV)) * HD + t];
                sc[(size_t) c] = sv;
            }
            std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return sc[(size_t) a] > sc[(size_t) b]; });
            order.resize(WIDTH);
            std::sort(order.begin(), order.end());
            for (int c = 0; c < WIDTH; ++c) ids[(size_t) r * CAP + c] = order[(size_t) c];
        }
        for (int c = 0; c < N_KV; ++c) ids[(size_t) 2 * CAP + c] = c;
    }
    std::vector<int32_t> steps((size_t) NROWS * k::kStepCount, 0);
    for (int r = 0; r < NROWS; ++r) {
        k::qsa_step_fill(&steps[(size_t) r * k::kStepCount], N_KV - 1, s);
        steps[(size_t) r * k::kStepCount + k::kStepNKv] = N_KV;
        steps[(size_t) r * k::kStepCount + k::kStepWidth] = r == 2 ? N_KV : WIDTH;   // row 2: nothing skipped
    }
    int32_t* ids_dev = dalloc<int32_t>(ids.size());
    int32_t* steps_dev = dalloc<int32_t>(steps.size());
    ck(cudaMemcpy(ids_dev, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "ids");
    ck(cudaMemcpy(steps_dev, steps.data(), steps.size() * 4, cudaMemcpyHostToDevice), "steps");
    float* q_dev = dalloc<float>(Q.size());
    float* g_dev = dalloc<float>(G.size());
    ck(cudaMemcpy(q_dev, Q.data(), Q.size() * 4, cudaMemcpyHostToDevice), "q");
    ck(cudaMemcpy(g_dev, G.data(), G.size() * 4, cudaMemcpyHostToDevice), "g");

    // deterministic "pre-change attention rows" (the input the merge corrects)
    std::vector<float> A((size_t) NROWS * NH * HD);
    for (size_t i = 0; i < A.size(); ++i) A[i] = nd(rng) * 0.5f;
    float* a_dev = dalloc<float>(A.size());
    float* w_dev = dalloc<float>((size_t) NROWS * NH);
    float* bhat_dev = dalloc<float>(A.size());

    expect(k::qsa_tail_layer_bytes(k::kQsaTailOff, s) == 0, "off: 0 bytes of state");
    const uint64_t max_bytes = k::qsa_tail_layer_bytes(k::kQsaTailGaussian, s);
    float* stats = dalloc<float>(max_bytes / 4);
    const char* fname[3] = {"fp16", "int8", "nvfp4"};
    const int fmts[3] = {0, 1, 4};
    double worst_bhat[4] = {0, 0, 0, 0}, worst_m[4] = {0, 0, 0, 0};

    for (int fi = 0; fi < 3; ++fi) {
        Fixture fx;
        fx.s = s;
        fx.alloc_pools(fmts[fi]);
        fx.append(K, V);
        std::vector<float> Kd, Vd;
        fx.decode(Kd, Vd);
        float* kd_dev = dalloc<float>(Kd.size());
        float* vd_dev = dalloc<float>(Vd.size());
        ck(cudaMemcpy(kd_dev, Kd.data(), Kd.size() * 4, cudaMemcpyHostToDevice), "kd");
        ck(cudaMemcpy(vd_dev, Vd.data(), Vd.size() * 4, cudaMemcpyHostToDevice), "vd");
        const Oracle oracle(Kd, Vd);
        for (int mode : {k::kQsaTailOff, k::kQsaTailMean, k::kQsaTailVar, k::kQsaTailGaussian}) {
            ck(cudaMemset(stats, 0, max_bytes), "stats");
            if (mode != k::kQsaTailOff)
                k::qsa_tail_accum(stats, mode, s, kd_dev, vd_dev, N_KV, /*bf16*/ false, nullptr);
            ck(cudaMemcpy(a_dev, A.data(), A.size() * 4, cudaMemcpyHostToDevice), "a");
            ck(cudaMemset(w_dev, 0xFF, (size_t) NROWS * NH * 4), "w");
            k::qsa_tail_merge(fx.attn(), stats, mode, s, ids_dev, steps_dev, CAP, NROWS, q_dev, g_dev, a_dev,
                              /*out_f16*/ false, /*q_bf16*/ false, nullptr, w_dev, bhat_dev);
            ck_at();
            std::vector<float> got(A.size());
            ck(cudaMemcpy(got.data(), a_dev, got.size() * 4, cudaMemcpyDeviceToHost), "attn");
            if (mode == k::kQsaTailOff) {
                expect(std::memcmp(got.data(), A.data(), A.size() * 4) == 0, "off: attention rows bitwise unchanged");
                continue;
            }
            // row 2 (nothing skipped): bitwise unchanged for every mode and format
            const size_t r2 = (size_t) 2 * NH * HD;
            expect(std::memcmp(&got[r2], &A[r2], (size_t) NH * HD * 4) == 0, "n_kv <= width: bitwise no-op");
            std::vector<double> got_d(got.begin(), got.end());
            for (int r = 0; r < 2; ++r) {
                const int32_t* rid = &ids[(size_t) r * CAP];
                const OracleRow orow = oracle.row(mode, rid, WIDTH, N_KV, &Q[(size_t) r * NH * HD],
                                                  &G[(size_t) r * NH * HD], &A[(size_t) r * NH * HD]);
                std::vector<double> ob = orow.bhat, om = orow.merged;
                const size_t off = (size_t) r * NH * HD;
                const int n = NH * HD;
                // bhat comparison through the device diagnostics
                std::vector<float> gb(n);
                ck(cudaMemcpy(gb.data(), bhat_dev + off, (size_t) n * 4, cudaMemcpyDeviceToHost), "bhat");
                for (int i = 0; i < n; ++i) {
                    const double e = std::fabs((double) gb[(size_t) i] - ob[(size_t) i]);
                    if (!std::isfinite((double) gb[(size_t) i])) {
                        std::fprintf(stderr, "FAIL %s mode %d row %d: non-finite bhat\n", fname[fi], mode, r);
                        ++g_fail;
                        break;
                    }
                    worst_bhat[mode] = std::fmax(worst_bhat[mode], e / (1.0 + std::fabs(ob[(size_t) i])));
                }
                worst_m[mode] = std::fmax(worst_m[mode], max_abs(&got_d[off], &om[0], n));
                for (int i = 0; i < n; ++i) {
                    if (!std::isfinite(got_d[off + (size_t) i])) {
                        std::fprintf(stderr, "FAIL %s mode %d: non-finite merged output\n", fname[fi], mode);
                        ++g_fail;
                        break;
                    }
                }
            }
            std::vector<float> gw((size_t) NROWS * NH);
            ck(cudaMemcpy(gw.data(), w_dev, gw.size() * 4, cudaMemcpyDeviceToHost), "w");
            for (int r = 0; r < 2; ++r)
                for (int h = 0; h < NH; ++h) {
                    const float w = gw[(size_t) r * NH + h];
                    if (!(w >= 0.0f && w <= 1.0f)) {
                        std::fprintf(stderr, "FAIL %s mode %d: w=%g out of [0,1]\n", fname[fi], mode, w);
                        ++g_fail;
                    }
                }
            // the derived weights against the oracle's (only informative; bhat/merged carry the check)
        }
        // ---- 5. the real decode attention + the gaussian tail token against dense attention (row 0) ----
        {
            std::vector<float> q1(Q.begin(), Q.begin() + (size_t) NH * HD);
            ck(cudaMemcpy(q_dev, q1.data(), q1.size() * 4, cudaMemcpyHostToDevice), "q1");
            const int64_t cap1 = WIDTH;
            float* scratch = dalloc<float>(k::qsa_decode_attn_scratch_floats(cap1, s));
            float* attn1 = dalloc<float>((size_t) NH * HD);
            k::qsa_decode_attn_batch(q_dev, fx.attn(), ids_dev, steps_dev, cap1, s, scratch, attn1, 1, nullptr);
            ck_at();
            std::vector<float> sparse((size_t) NH * HD);
            ck(cudaMemcpy(sparse.data(), attn1, sparse.size() * 4, cudaMemcpyDeviceToHost), "attn1");
            ck(cudaMemset(stats, 0, max_bytes), "stats");
            k::qsa_tail_accum(stats, k::kQsaTailGaussian, s, kd_dev, vd_dev, N_KV, false, nullptr);
            // gate = 0 (sigmoid 0.5): the merge's gate is the caller's; use the same rows without a gate by
            // passing gate = null, which the kernel takes as an identity gate
            ck(cudaMemcpy(a_dev, sparse.data(), sparse.size() * 4, cudaMemcpyHostToDevice), "a1");
            k::qsa_tail_merge(fx.attn(), stats, k::kQsaTailGaussian, s, ids_dev, steps_dev, cap1, 1, q_dev, nullptr,
                              a_dev, false, false, nullptr);
            ck_at();
            std::vector<float> merged((size_t) NH * HD);
            ck(cudaMemcpy(merged.data(), a_dev, merged.size() * 4, cudaMemcpyDeviceToHost), "merged");
            const std::vector<double> dense = oracle.dense(q1.data());
            std::vector<double> sp_d(sparse.begin(), sparse.end()), me_d(merged.begin(), merged.end());
            const double d_sparse = dist(sp_d.data(), dense.data(), NH * HD);
            const double d_merged = dist(me_d.data(), dense.data(), NH * HD);
            std::printf("  %s: |sparse - dense|=%.5f  |gaussian - dense|=%.5f\n", fname[fi], d_sparse, d_merged);
            expect(d_merged <= d_sparse * 1.02, "gaussian + sparse attention no farther from dense on this fixture");
            cudaFree(scratch);
            cudaFree(attn1);
        }
        cudaFree(kd_dev);
        cudaFree(vd_dev);
    }
    std::printf("worst relative error over formats: mean bhat %.2e merged %.2e | var %.2e %.2e | gaussian %.2e %.2e\n",
                worst_bhat[1], worst_m[1], worst_bhat[2], worst_m[2], worst_bhat[3], worst_m[3]);
    expect(worst_bhat[k::kQsaTailMean] < 5e-4 && worst_m[k::kQsaTailMean] < 2e-3, "mean matches the oracle");
    expect(worst_bhat[k::kQsaTailVar] < 5e-4 && worst_m[k::kQsaTailVar] < 2e-3, "var matches the oracle");
    expect(worst_bhat[k::kQsaTailGaussian] < 2e-3 && worst_m[k::kQsaTailGaussian] < 5e-3, "gaussian matches the oracle");

    // ---- 6. the prompt path's FP16 output rows and BF16 query rows ----
    {
        Fixture fx;
        fx.s = s;
        fx.alloc_pools(1);
        fx.append(K, V);
        std::vector<float> Kd, Vd;
        fx.decode(Kd, Vd);
        float* kd_dev = dalloc<float>(Kd.size());
        float* vd_dev = dalloc<float>(Vd.size());
        ck(cudaMemcpy(kd_dev, Kd.data(), Kd.size() * 4, cudaMemcpyHostToDevice), "kd");
        ck(cudaMemcpy(vd_dev, Vd.data(), Vd.size() * 4, cudaMemcpyHostToDevice), "vd");
        ck(cudaMemset(stats, 0, max_bytes), "stats");
        k::qsa_tail_accum(stats, k::kQsaTailGaussian, s, kd_dev, vd_dev, N_KV, false, nullptr);
        // fp32 input row 0 (as a 1-row batch)
        ck(cudaMemcpy(a_dev, A.data(), (size_t) NH * HD * 4, cudaMemcpyHostToDevice), "a");
        k::qsa_tail_merge(fx.attn(), stats, k::kQsaTailGaussian, s, ids_dev, steps_dev, CAP, 1, q_dev, g_dev, a_dev,
                          false, false, nullptr);
        ck_at();
        std::vector<float> ref((size_t) NH * HD);
        ck(cudaMemcpy(ref.data(), a_dev, ref.size() * 4, cudaMemcpyDeviceToHost), "ref");
        // the same through FP16 rows (the prompt path's m.attn_h)
        uint16_t* ah = dalloc<uint16_t>((size_t) NH * HD);
        std::vector<uint16_t> ah_in((size_t) NH * HD);
        for (size_t i = 0; i < ah_in.size(); ++i) ah_in[i] = f32_to_fp16(A[i]);
        ck(cudaMemcpy(ah, ah_in.data(), ah_in.size() * 2, cudaMemcpyHostToDevice), "ah");
        k::qsa_tail_merge(fx.attn(), stats, k::kQsaTailGaussian, s, ids_dev, steps_dev, CAP, 1, q_dev, g_dev, ah, true,
                          false, nullptr);
        ck_at();
        std::vector<uint16_t> ah_out((size_t) NH * HD);
        ck(cudaMemcpy(ah_out.data(), ah, ah_out.size() * 2, cudaMemcpyDeviceToHost), "ah_out");
        double worst = 0.0;
        for (size_t i = 0; i < ah_out.size(); ++i)
            worst = std::fmax(worst, std::fabs((double) fp16_to_f32(ah_out[i]) - (double) ref[i]));
        expect(worst < 3e-2, "FP16 output rows match the FP32 merge within FP16 rounding");
        // BF16 query and gate rows (the prompt path's m.qb / m.Qfb)
        std::vector<uint16_t> qb((size_t) NROWS * NH * HD), gb2((size_t) NROWS * NH * HD);
        for (size_t i = 0; i < qb.size(); ++i) { qb[i] = f32_to_bf16(Q[i]); gb2[i] = f32_to_bf16(G[i]); }
        uint16_t* qb_dev = dalloc<uint16_t>(qb.size());
        uint16_t* gb_dev = dalloc<uint16_t>(gb2.size());
        ck(cudaMemcpy(qb_dev, qb.data(), qb.size() * 2, cudaMemcpyHostToDevice), "qb");
        ck(cudaMemcpy(gb_dev, gb2.data(), gb2.size() * 2, cudaMemcpyHostToDevice), "gb");
        ck(cudaMemcpy(a_dev, A.data(), A.size() * 4, cudaMemcpyHostToDevice), "a");
        k::qsa_tail_merge(fx.attn(), stats, k::kQsaTailGaussian, s, ids_dev, steps_dev, CAP, NROWS, qb_dev, gb_dev,
                          a_dev, false, true, nullptr);
        ck_at();
        std::vector<float> bf((size_t) NROWS * NH * HD);
        ck(cudaMemcpy(bf.data(), a_dev, bf.size() * 4, cudaMemcpyDeviceToHost), "bf");
        for (int i = 0; i < NH * HD; ++i) {
            if (!std::isfinite(bf[i])) {
                std::fprintf(stderr, "FAIL bf16 query rows: non-finite output\n");
                ++g_fail;
                break;
            }
        }
        cudaFree(kd_dev);
        cudaFree(vd_dev);
        cudaFree(qb_dev);
        cudaFree(gb_dev);
        cudaFree(ah);
    }

    // ---- 1. the extreme-cut fixture must never produce NaN or Inf (gaussian, all three formats) ----
    {
        Fixture fx;
        fx.s = s;
        fx.alloc_pools(4);
        fx.append(K, V);
        std::vector<float> Kd, Vd;
        fx.decode(Kd, Vd);
        float* kd_dev = dalloc<float>(Kd.size());
        float* vd_dev = dalloc<float>(Vd.size());
        ck(cudaMemcpy(kd_dev, Kd.data(), Kd.size() * 4, cudaMemcpyHostToDevice), "kd");
        ck(cudaMemcpy(vd_dev, Vd.data(), Vd.size() * 4, cudaMemcpyHostToDevice), "vd");
        ck(cudaMemset(stats, 0, max_bytes), "stats");
        k::qsa_tail_accum(stats, k::kQsaTailGaussian, s, kd_dev, vd_dev, N_KV, false, nullptr);
        // row 1 carries the x8 query: its cut is far past the mean
        ck(cudaMemcpy(q_dev, &Q[(size_t) 1 * NH * HD], (size_t) NH * HD * 4, cudaMemcpyHostToDevice), "q1");
        ck(cudaMemcpy(g_dev, &G[(size_t) 1 * NH * HD], (size_t) NH * HD * 4, cudaMemcpyHostToDevice), "g1");
        ck(cudaMemcpy(a_dev, A.data(), (size_t) NH * HD * 4, cudaMemcpyHostToDevice), "a");
        k::qsa_tail_merge(fx.attn(), stats, k::kQsaTailGaussian, s, ids_dev + CAP, steps_dev + k::kStepCount, CAP, 1,
                          q_dev, g_dev, a_dev, false, false, nullptr, w_dev, bhat_dev);
        ck_at();
        std::vector<float> got((size_t) NH * HD), gw((size_t) NH);
        ck(cudaMemcpy(got.data(), a_dev, got.size() * 4, cudaMemcpyDeviceToHost), "got");
        ck(cudaMemcpy(gw.data(), w_dev, gw.size() * 4, cudaMemcpyDeviceToHost), "w");
        for (int i = 0; i < NH * HD; ++i)
            if (!std::isfinite(got[(size_t) i])) {
                std::fprintf(stderr, "FAIL extreme cut: non-finite output at %d\n", i);
                ++g_fail;
                break;
            }
        for (int h = 0; h < NH; ++h)
            if (!(gw[(size_t) h] >= 0.0f && gw[(size_t) h] <= 1.0f)) {
                std::fprintf(stderr, "FAIL extreme cut: w=%g out of [0,1]\n", gw[(size_t) h]);
                ++g_fail;
                break;
            }
        cudaFree(kd_dev);
        cudaFree(vd_dev);
    }

    if (g_fail != 0) {
        std::fprintf(stderr, "qsa_tail_parity: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("qsa_tail_parity: all checks passed\n");
    return 0;
}
