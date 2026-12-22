#pragma once
// prefill_fp4_fallback_ref.hpp - the sm_86/sm_89 run of prefill_fp4_test.  Below sm_100 `moe_fp4.cu` includes
// `moe_fp4_ada.cuh` (the FP16-activation m16n8k16 fallback: fp16 rows with an optional per-row amax scale, fp16
// weights unpacked from the E2M1 codes times their UE4M3 scale, FP32 accumulation), not the sm_100+ W4A4 path.
// So this checks the fallback's own contract instead of the A4 token planes:
//   - quantize()'s per-expert rows and per-row scales equal quantize_tokens()'s for every row (bitwise);
//   - gate/up and H follow the same fp16-rounded inputs and weights in double (RMS 2e-3), the layer output follows
//     the fp16 reference (RMS 1e-2, tails folded in its fp16 weights), and the fused SwiGLU H equals the plain
//     gate/up product plus mmq::swiglu bitwise;
//   - the output does not depend on the token's row position in its expert (bitwise), and every run split of a
//     group (a row cap from one expert to none) equals the absolute-row sequence bitwise, guards clear;
//   - zero tokens stay exactly zero; 1e-30 / 1e30 edge activations stay finite;
//   - quantize_tokens_f16 and quantize_tokens give the same H.  Exit 77 without a CUDA device.

#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include "basalt/ggml/ggml.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fp4_fallback {
namespace mmq = basalt::prefill::mmq;
namespace fp4 = basalt::prefill::fp4;

constexpr int N = 2560, FF = 640, K = 10, GROUP = 16;
constexpr size_t GU_ROW = (size_t) N / 64 * 36, D_ROW = (size_t) FF / 64 * 36;
constexpr size_t UP_OFF = GU_ROW * FF, DOWN_OFF = 2 * UP_OFF, TAIL_OFF = DOWN_OFF + D_ROW * N, BYTES = TAIL_OFF + 16;

inline void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct Dev {
    void* p = nullptr;
    size_t bytes = 0;
    explicit Dev(size_t n) : bytes(n) { ck(cudaMalloc(&p, n), "cudaMalloc"); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    template <typename T> T* as() const { return (T*) p; }
};

inline float f16(float v) { return ggml_fp16_to_fp32(ggml_fp32_to_fp16(v)); }

inline std::vector<uint8_t> make_blob(std::mt19937& rng, float tail[3]) {
    const auto* tr = ggml_get_type_traits(GGML_TYPE_NVFP4);
    std::vector<uint8_t> b(BYTES);
    std::vector<float> row(N);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ex(-10.0f, 3.0f), ts(0.004f, 0.03f);
    auto fill = [&](uint8_t* dst, int rows, int cols, size_t row_bytes) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; c += 16) {
                const float m = std::exp2(ex(rng));
                for (int j = 0; j < 16; ++j) row[(size_t) (c + j)] = nd(rng) * m;
            }
            tr->from_float_ref(row.data(), dst + (size_t) r * row_bytes, cols);
        }
    };
    fill(b.data(), 2 * FF, N, GU_ROW);
    fill(b.data() + DOWN_OFF, N, FF, D_ROW);
    for (int i = 0; i < 3; ++i) tail[i] = ts(rng);
    const float t4[4] = {tail[0], tail[1], tail[2], 0.0f};
    std::memcpy(b.data() + TAIL_OFF, t4, 16);
    return b;
}

struct Layer {
    int T, E;
    std::vector<int32_t> cnt, off, src, order, bh;
};

inline Layer route(int T, int E, std::mt19937& rng, int hot) {
    Layer L{T, E, {}, {}, {}, {}, {}};
    std::vector<int32_t> ids((size_t) T * K);
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k) {
            int e;
            bool dup;
            do {
                e = (hot > 0 && k < 3 && rng() % 4 != 0) ? (int) (rng() % (unsigned) hot) : (int) (rng() % (unsigned) E);
                dup = false;
                for (int j = 0; j < k; ++j) dup |= ids[(size_t) t * K + j] == e;
            } while (dup);
            ids[(size_t) t * K + k] = e;
        }
    L.cnt.assign((size_t) E, 0);
    for (int32_t e : ids) ++L.cnt[(size_t) e];
    L.off.assign((size_t) E + 1, 0);
    for (int e = 0; e < E; ++e) L.off[(size_t) e + 1] = L.off[(size_t) e] + L.cnt[(size_t) e];
    std::vector<int32_t> fill(L.off.begin(), L.off.end() - 1);
    L.src.resize(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) L.src[(size_t) fill[(size_t) ids[i]]++] = (int32_t) (i / K);
    for (int e = 0; e < E; ++e) if (L.cnt[(size_t) e] > 0) L.order.push_back(e);
    const size_t n = L.order.size(), ng = (n + GROUP - 1) / GROUP;
    L.bh.assign(n + 1 + ng * (GROUP + 1), 0);
    for (size_t j = 0; j < n; ++j) L.bh[j] = L.off[(size_t) L.order[j]];
    L.bh[n] = (int32_t) ids.size();
    for (size_t g = 0; g < ng; ++g)
        for (size_t i = 0; i <= GROUP; ++i)
            L.bh[n + 1 + g * (GROUP + 1) + i] = L.bh[std::min(n, g * GROUP + i)] - L.bh[g * GROUP];
    return L;
}

inline std::vector<float> download(const Dev& d, size_t n) {
    std::vector<float> h(n);
    ck(cudaMemcpy(h.data(), d.p, n * 4, cudaMemcpyDeviceToHost), "download");
    return h;
}

inline double rel_rms(const std::vector<float>& a, const std::vector<float>& ref) {
    double e2 = 0, r2 = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i])) return 1e30;
        const double d = (double) a[i] - ref[i];
        e2 += d * d;
        r2 += (double) ref[i] * ref[i];
    }
    return r2 > 0 ? std::sqrt(e2 / r2) : (e2 > 0 ? 1e30 : 0);
}

// buffers of one layer, shared by the plain products and the group path
struct Buffers {
    Dev gu, h, dm, bounds, th, a4h, gsh;
    Buffers(int64_t rows, size_t nb)
        : gu((size_t) rows * 1280 * 4), h((size_t) rows * FF * 4), dm((size_t) rows * N * 4), bounds(nb * 4),
          th((size_t) 4 * GROUP * 4),   // tails: GROUP x float4; also the int tile offsets (2 x (GROUP + 1) ints)
          a4h(fp4::a4_bytes(rows, FF, GROUP)), gsh(fp4::scale_count(rows, GROUP) * 4) {}
};

struct Fb {
    Dev a4x, gsx, tox, a4h, gsh, toh;
    Fb(int64_t rows, size_t n)
        : a4x(fp4::a4_bytes(rows, N, (int) n)), gsx(fp4::scale_count(rows, (int) n) * 4), tox((n + 1) * 4),
          a4h(fp4::a4_bytes(rows, FF, GROUP)), gsh(fp4::scale_count(rows, GROUP) * 4), toh((GROUP + 1) * 4) {}
};

// the absolute-row sequence, one group of up to GROUP experts at a time
inline void run_abs(Fb& f, Buffers& b, const Layer& L, const float* x_dev, const int32_t* src_dev,
                    const std::vector<const uint8_t*>& blob, cudaStream_t s) {
    const int64_t rows = (int64_t) L.T * K;
    const size_t n = L.order.size();
    ck(cudaMemcpyAsync(b.bounds.p, L.bh.data(), L.bh.size() * 4, cudaMemcpyHostToDevice, s), "bounds");
    fp4::plan(b.bounds.as<int32_t>(), (int) n, f.tox.as<int32_t>(), s);
    fp4::quantize(x_dev, src_dev, b.bounds.as<int32_t>(), f.tox.as<int32_t>(), (int) n, f.a4x.p, f.gsx.as<float>(),
                  N, N, rows, s);
    for (size_t j0 = 0; j0 < n; j0 += GROUP) {
        const size_t j1 = std::min(n, j0 + GROUP), g = j0 / GROUP;
        const int ngx = (int) (j1 - j0);
        const int64_t r0 = L.bh[j0], nr = L.bh[j1] - r0;
        int64_t maxr = 0;
        for (size_t i = j0; i < j1; ++i) maxr = std::max<int64_t>(maxr, L.cnt[(size_t) L.order[i]]);
        const int32_t* rel = b.bounds.as<int32_t>() + n + 1 + g * (GROUP + 1);
        fp4::Product gu;
        for (int q = 0; q < ngx; ++q) gu.blob[q] = blob[(size_t) L.order[j0 + (size_t) q]];
        gu.w_off = 0; gu.w_rows = 1280; gu.w_cols = N; gu.n = ngx; gu.a4 = f.a4x.p; gu.gs = f.gsx.as<float>();
        gu.bounds = b.bounds.as<int32_t>() + j0; gu.tile_off = f.tox.as<int32_t>() + j0; gu.dst = b.gu.as<float>();
        gu.ld_dst = 1280; gu.max_rows = maxr;
        fp4::run(gu, s);
        fp4::gather_tails(gu, TAIL_OFF, b.th.as<float>(), s);
        mmq::swiglu(b.gu.as<float>() + r0 * 1280, b.h.as<float>() + r0 * FF, nr, FF, false, s, b.th.as<float>(), rel, ngx);
        fp4::plan(rel, ngx, f.toh.as<int32_t>(), s);
        fp4::quantize(b.h.as<float>() + r0 * FF, nullptr, rel, f.toh.as<int32_t>(), ngx, f.a4h.p, f.gsh.as<float>(),
                      FF, FF, nr, s);
        fp4::Product dn = gu;
        dn.w_off = DOWN_OFF; dn.w_rows = N; dn.w_cols = FF; dn.a4 = f.a4h.p; dn.gs = f.gsh.as<float>();
        dn.bounds = rel; dn.tile_off = f.toh.as<int32_t>();
        dn.dst = b.dm.as<float>() + r0 * N; dn.ld_dst = N;
        fp4::run(dn, s);
    }
}

// the production group path (fp4::run_group), H/a4h holding only a run's rows
inline int run_group_path(Fb& f, Buffers& b, const Layer& L, const float* x_dev, const int32_t* src_dev,
                          const std::vector<const uint8_t*>& blob, int64_t row_cap, cudaStream_t s) {
    const size_t n = L.order.size();
    ck(cudaMemcpyAsync(b.bounds.p, L.bh.data(), L.bh.size() * 4, cudaMemcpyHostToDevice, s), "bounds");
    fp4::quantize_tokens(x_dev, L.T, N, N, f.a4x.p, f.gsx.as<float>(), s);
    int runs = 0;
    for (size_t j0 = 0; j0 < n; j0 += GROUP) {
        const int ngx = (int) std::min<size_t>(GROUP, n - j0);
        fp4::Group g;
        g.n_embd = N; g.ff = FF; g.n = ngx;
        for (int q = 0; q < ngx; ++q) g.blob[q] = blob[(size_t) L.order[j0 + (size_t) q]];
        g.bounds_host = L.bh.data() + j0; g.bounds_dev = b.bounds.as<int32_t>() + j0;
        g.ids = src_dev; g.a4x = f.a4x.p; g.gsx = f.gsx.as<float>(); g.tokens = L.T;
        g.down_off = DOWN_OFF; g.tail_off = TAIL_OFF;
        g.h = b.h.as<float>(); g.dm = b.dm.as<float>();
        g.a4h = b.a4h.p; g.gsh = b.gsh.as<float>(); g.toh = b.th.as<int32_t>(); g.rel = g.toh + (GROUP + 1);
        runs += fp4::run_group(g, row_cap, s);
    }
    return runs;
}

inline int run(int argc, char** argv) {
    (void) argc;
    (void) argv;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    try {
        cudaStream_t s;
        ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
        constexpr int T = 160, E = 40;
        std::mt19937 rng(4040);
        std::vector<std::vector<uint8_t>> host((size_t) E);
        std::vector<std::array<float, 3>> tails((size_t) E);
        std::vector<std::unique_ptr<Dev>> devs;
        std::vector<const uint8_t*> blob((size_t) E);
        for (int e = 0; e < E; ++e) {
            host[(size_t) e] = make_blob(rng, tails[(size_t) e].data());
            devs.push_back(std::make_unique<Dev>(BYTES));
            ck(cudaMemcpy(devs.back()->p, host[(size_t) e].data(), BYTES, cudaMemcpyHostToDevice), "blob");
            blob[(size_t) e] = devs.back()->as<uint8_t>();
        }
        std::vector<float> x((size_t) T * N);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (float& v : x) v = nd(rng) * (rng() % 200 == 0 ? 12.0f : 1.0f);
        const int ZERO = 33;
        std::fill(x.begin() + (size_t) ZERO * N, x.begin() + (size_t) (ZERO + 1) * N, 0.0f);
        Layer L = route(T, E, rng, 2);
        const int64_t rows = (int64_t) T * K;
        std::printf("fallback: %d tokens, %d experts, %zu with rows, max rows per expert %d\n", T, E, L.order.size(),
                    *std::max_element(L.cnt.begin(), L.cnt.end()));
        Dev x_dev(x.size() * 4), src_dev((size_t) rows * 4);
        ck(cudaMemcpy(x_dev.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
        ck(cudaMemcpy(src_dev.p, L.src.data(), L.src.size() * 4, cudaMemcpyHostToDevice), "src");
        ck(cudaDeviceSynchronize(), "uploads");
        Buffers b(rows, L.bh.size());
        Fb f(rows, L.order.size());
        run_abs(f, b, L, x_dev.as<float>(), src_dev.as<int32_t>(), blob, s);
        ck(cudaStreamSynchronize(s), "sync");
        const std::vector<float> y = download(b.dm, (size_t) rows * N), ygu = download(b.gu, (size_t) rows * 1280),
                                 fh = download(b.h, (size_t) rows * FF);
        bool ok = true;

        // 1. quantize() rows and scales == quantize_tokens() for every row (bitwise)
        Dev a4t(fp4::token_bytes(T, N)), gst((size_t) T * 4);
        fp4::quantize_tokens(x_dev.as<float>(), T, N, N, a4t.p, gst.as<float>(), s);
        ck(cudaStreamSynchronize(s), "planes");
        std::vector<uint16_t> tiles((size_t) rows * N), tok((size_t) T * N);
        std::vector<float> gs((size_t) rows), gt((size_t) T);
        ck(cudaMemcpy(tiles.data(), f.a4x.p, tiles.size() * 2, cudaMemcpyDeviceToHost), "d");
        ck(cudaMemcpy(tok.data(), a4t.p, tok.size() * 2, cudaMemcpyDeviceToHost), "d");
        ck(cudaMemcpy(gs.data(), f.gsx.p, gs.size() * 4, cudaMemcpyDeviceToHost), "d");
        ck(cudaMemcpy(gt.data(), gst.p, gt.size() * 4, cudaMemcpyDeviceToHost), "d");
        int64_t bad = 0;
        for (int64_t r = 0; r < rows; ++r) {
            const int32_t t = L.src[(size_t) r];
            bad += std::memcmp(&gs[(size_t) r], &gt[(size_t) t], 4) != 0;
            bad += std::memcmp(tiles.data() + (size_t) r * N, tok.data() + (size_t) t * N, (size_t) N * 2) != 0;
        }
        std::printf("  token rows == the tiles' rows and scales (FP16 fallback, bitwise, %lld rows): %s\n",
                    (long long) rows, bad == 0 ? "yes" : "NO");
        ok &= bad == 0;

        // 2. fused SwiGLU H == plain gate/up product + mmq::swiglu (bitwise): run the plain product through fp4::run
        {
            Fb g2(rows, L.order.size());
            Dev h2((size_t) rows * FF * 4);
            ck(cudaMemcpyAsync(b.bounds.p, L.bh.data(), L.bh.size() * 4, cudaMemcpyHostToDevice, s), "bounds");
            fp4::quantize_tokens(x_dev.as<float>(), T, N, N, g2.a4x.p, g2.gsx.as<float>(), s);
            for (size_t j0 = 0; j0 < L.order.size(); j0 += GROUP) {
                const size_t j1 = std::min(L.order.size(), j0 + GROUP);
                int64_t maxr = 0;
                for (size_t i = j0; i < j1; ++i) maxr = std::max<int64_t>(maxr, L.cnt[(size_t) L.order[i]]);
                fp4::Product gu;
                for (size_t q = j0; q < j1; ++q) gu.blob[q - j0] = blob[(size_t) L.order[q]];
                gu.w_off = 0; gu.w_rows = 1280; gu.w_cols = N; gu.n = (int) (j1 - j0); gu.a4 = g2.a4x.p;
                gu.gs = g2.gsx.as<float>(); gu.bounds = b.bounds.as<int32_t>() + j0; gu.ids = src_dev.as<int32_t>();
                gu.tokens = T; gu.swiglu = true; gu.tail_off = TAIL_OFF; gu.dst = h2.as<float>();
                gu.ld_dst = FF; gu.max_rows = maxr;
                fp4::run(gu, s);
            }
            ck(cudaStreamSynchronize(s), "sync fused");
            const std::vector<float> hf = download(h2, (size_t) rows * FF);
            const bool same = std::memcmp(hf.data(), fh.data(), hf.size() * 4) == 0;
            std::printf("  fused SwiGLU H == plain gate/up product + mmq::swiglu (bitwise, %lld x %d): %s\n",
                        (long long) rows, FF, same ? "yes" : "NO");
            ok &= same;
        }

        // 3. references on the fp16-rounded inputs and weights
        std::vector<float> r_gu((size_t) rows * 1280), r_h((size_t) rows * FF), r_y((size_t) rows * N);
        {
            const auto* tr = ggml_get_type_traits(GGML_TYPE_NVFP4);
            std::mt19937 r2(99);
            (void) r2;
            for (int e = 0; e < E; ++e) {
                if (L.cnt[(size_t) e] == 0) continue;
                const float sg = tails[(size_t) e][0], su = tails[(size_t) e][1], sd = tails[(size_t) e][2];
                std::vector<float> wgu((size_t) 2 * FF * N), wd((size_t) N * FF), wgu16((size_t) 2 * FF * N),
                    wd16((size_t) N * FF), wgu_raw((size_t) 2 * FF * N);
                for (int r = 0; r < 2 * FF; ++r)
                    tr->to_float(host[(size_t) e].data() + (size_t) r * GU_ROW, wgu.data() + (size_t) r * N, N);
                for (int r = 0; r < N; ++r)
                    tr->to_float(host[(size_t) e].data() + DOWN_OFF + (size_t) r * D_ROW,
                                 wd.data() + (size_t) r * FF, FF);
                for (size_t i = 0; i < wgu.size(); ++i) {
                    wgu_raw[i] = f16(wgu[i]);
                    wgu16[i] = f16(wgu[i] * (i < (size_t) FF * N ? sg : su));
                }
                for (size_t i = 0; i < wd.size(); ++i) wd16[i] = f16(wd[i] * sd);
                std::vector<float> x16(N);
                for (int32_t p = L.off[(size_t) e]; p < L.off[(size_t) e + 1]; ++p) {
                    const float* xt = x.data() + (size_t) L.src[(size_t) p] * N;
                    for (int c = 0; c < N; ++c) x16[(size_t) c] = f16(xt[c]);
                    std::vector<float> h16(FF);
                    for (int k = 0; k < FF; ++k) {
                        double g = 0, u = 0, gr = 0, ur = 0;
                        const float* wg = wgu16.data() + (size_t) k * N;
                        const float* wgr = wgu_raw.data() + (size_t) k * N;
                        for (int c = 0; c < N; ++c) {
                            g += (double) wg[c] * x16[(size_t) c];
                            u += (double) wgu16[(size_t) (FF + k) * N + c] * x16[(size_t) c];
                            gr += (double) wgr[c] * x16[(size_t) c];
                            ur += (double) wgu_raw[(size_t) (FF + k) * N + c] * x16[(size_t) c];
                        }
                        r_gu[(size_t) p * 1280 + k] = (float) gr;
                        r_gu[(size_t) p * 1280 + FF + k] = (float) ur;
                        const double g1 = gr * sg, u1 = ur * su;
                        r_h[(size_t) p * FF + k] = (float) (g1 / (1.0 + std::exp(-g1)) * u1 * sd);
                        h16[(size_t) k] = f16((float) (g / (1.0 + std::exp(-g)) * u));
                    }
                    for (int o = 0; o < N; ++o) {
                        double a = 0;
                        for (int k = 0; k < FF; ++k) a += (double) wd16[(size_t) o * FF + k] * h16[(size_t) k];
                        r_y[(size_t) p * N + o] = (float) a;
                    }
                }
            }
        }
        const double gu_rms = rel_rms(ygu, r_gu), h_rms = rel_rms(fh, r_h), y_rms = rel_rms(y, r_y);
        std::printf("  fallback gate/up vs fp16 reference: rms %.3e (tol 2e-3);  H vs fp16 reference: rms %.3e (tol 2e-3)\n",
                    gu_rms, h_rms);
        std::printf("  fallback layer output vs fp16 reference: rms %.3e (tol 1e-2)\n", y_rms);
        ok &= gu_rms <= 2e-3 && h_rms <= 2e-3 && y_rms <= 1e-2;

        // 4. output independent of the token's row position in its expert (bitwise)
        {
            Layer L2 = L;
            for (int e = 0; e < E; ++e)
                std::reverse(L2.src.begin() + L.off[(size_t) e], L2.src.begin() + L.off[(size_t) e + 1]);
            Dev src2((size_t) rows * 4);
            ck(cudaMemcpyAsync(src2.p, L2.src.data(), L2.src.size() * 4, cudaMemcpyHostToDevice, s), "src2");
            ck(cudaMemsetAsync(b.dm.p, 0xff, (size_t) rows * N * 4, s), "clr");
            Fb f2(rows, L.order.size());
            run_abs(f2, b, L2, x_dev.as<float>(), src2.as<int32_t>(), blob, s);
            ck(cudaStreamSynchronize(s), "sync reversed");
            const std::vector<float> ry = download(b.dm, (size_t) rows * N);
            bool indep = true;
            for (int e = 0; e < E; ++e)
                for (int i = 0; i < L.cnt[(size_t) e]; ++i)
                    indep &= std::memcmp(y.data() + (size_t) (L.off[(size_t) e] + i) * N,
                                         ry.data() + (size_t) (L.off[(size_t) e] + L.cnt[(size_t) e] - 1 - i) * N,
                                         N * 4) == 0;
            std::printf("  fallback output independent of row position (bitwise): %s\n", indep ? "yes" : "NO");
            ok &= indep;
        }

        // 5. every row-cap split of a group equals the absolute-row sequence bitwise, guards clear
        for (int64_t cap : {(int64_t) 1 << 40, (int64_t) 129, (int64_t) 1}) {
            ck(cudaMemsetAsync(b.dm.p, 0xff, (size_t) rows * N * 4, s), "clr dm");
            const int runs = run_group_path(f, b, L, x_dev.as<float>(), src_dev.as<int32_t>(), blob, cap, s);
            ck(cudaStreamSynchronize(s), "sync group");
            const std::vector<float> gy = download(b.dm, (size_t) rows * N);
            const bool eq = std::memcmp(gy.data(), y.data(), gy.size() * 4) == 0;
            std::printf("  fallback group path cap %lld rows (%d runs) == absolute-row sequence (bitwise): %s\n",
                        (long long) cap, runs, eq ? "yes" : "NO");
            ok &= eq;
        }

        // 6. zero token exactly zero
        bool zero_ok = true;
        for (int64_t p = 0; p < rows; ++p)
            if (L.src[(size_t) p] == ZERO)
                for (int o = 0; o < N; ++o) zero_ok &= y[(size_t) p * N + o] == 0.0f;
        std::printf("  zero token exactly 0: %s\n", zero_ok ? "yes" : "NO");
        ok &= zero_ok;

        // 7. edge activations: 1e-30 and 1e30 rows stay finite through the quantizer and the gate/up product
        {
            constexpr int R = 3;
            std::vector<float> xe((size_t) R * N);
            std::normal_distribution<float> nd2(0.0f, 1.0f);
            for (int i = 0; i < R * N; ++i) xe[(size_t) i] = nd2(rng);
            for (int c = 0; c < N; ++c) {
                xe[(size_t) (1 * N + c)] *= 1e-30f;
                xe[(size_t) (2 * N + c)] *= 1e30f;
            }
            Dev xd(xe.size() * 4);
            ck(cudaMemcpyAsync(xd.p, xe.data(), xe.size() * 4, cudaMemcpyHostToDevice, s), "xe");
            Fb fe(R, 1);
            const int32_t bd[2] = {0, R};
            Dev bdv(8);
            ck(cudaMemcpyAsync(bdv.p, bd, 8, cudaMemcpyHostToDevice, s), "bd");
            fp4::plan(bdv.as<int32_t>(), 1, fe.tox.as<int32_t>(), s);
            fp4::quantize(xd.as<float>(), nullptr, bdv.as<int32_t>(), fe.tox.as<int32_t>(), 1, fe.a4x.p,
                          fe.gsx.as<float>(), N, N, R, s);
            Dev ge((size_t) R * 1280 * 4);
            ck(cudaMemsetAsync(ge.p, 0xff, ge.bytes, s), "clr gu");
            fp4::Product p;
            p.blob[0] = blob[0];
            p.w_off = 0; p.w_rows = 1280; p.w_cols = N; p.n = 1; p.a4 = fe.a4x.p; p.gs = fe.gsx.as<float>();
            p.bounds = bdv.as<int32_t>(); p.tile_off = fe.tox.as<int32_t>(); p.dst = ge.as<float>();
            p.ld_dst = 1280; p.max_rows = R;
            fp4::run(p, s);
            ck(cudaStreamSynchronize(s), "sync edge");
            const std::vector<float> ey = download(ge, (size_t) R * 1280);
            bool finite = true;
            for (float v : ey) finite &= std::isfinite(v);
            std::printf("  edge activations (1e-30 / 1e30 rows): finite %s\n", finite ? "yes" : "NO");
            ok &= finite;
        }

        // 8. quantize_tokens_f16 and quantize_tokens give the same H
        {
            std::vector<uint16_t> x16_h(x.size());
            for (size_t i = 0; i < x.size(); ++i) x16_h[i] = ggml_fp32_to_fp16(x[i]);
            Dev x16(x16_h.size() * 2), a4_16(fp4::token_bytes(T, N)), gs_16((size_t) T * 4),
                h_16((size_t) rows * FF * 4);
            ck(cudaMemcpyAsync(x16.p, x16_h.data(), x16.bytes, cudaMemcpyHostToDevice, s), "x16");
            ck(cudaMemsetAsync(gs_16.p, 0, gs_16.bytes, s), "clr gs16");
            fp4::quantize_tokens_f16(x16.as<uint16_t>(), T, N, N, a4_16.p, gs_16.as<float>(), s);
            ck(cudaMemcpyAsync(b.bounds.p, L.bh.data(), L.bh.size() * 4, cudaMemcpyHostToDevice, s), "bounds f16");
            for (size_t j0 = 0; j0 < L.order.size(); j0 += GROUP) {
                const size_t j1 = std::min(L.order.size(), j0 + GROUP);
                int64_t maxr = 0;
                for (size_t i = j0; i < j1; ++i) maxr = std::max<int64_t>(maxr, L.cnt[(size_t) L.order[i]]);
                fp4::Product gu;
                for (size_t q = j0; q < j1; ++q) gu.blob[q - j0] = blob[(size_t) L.order[q]];
                gu.w_off = 0; gu.w_rows = 1280; gu.w_cols = N; gu.n = (int) (j1 - j0);
                gu.a4 = a4_16.p; gu.gs = gs_16.as<float>(); gu.ids = src_dev.as<int32_t>(); gu.tokens = T;
                gu.bounds = b.bounds.as<int32_t>() + j0; gu.swiglu = true; gu.tail_off = TAIL_OFF;
                gu.dst = h_16.as<float>(); gu.ld_dst = FF; gu.max_rows = maxr;
                fp4::run(gu, s);
            }
            ck(cudaStreamSynchronize(s), "sync f16");
            const std::vector<float> hf16 = download(h_16, (size_t) rows * FF);
            const double r16 = rel_rms(hf16, fh);
            std::printf("  quantize_tokens_f16 vs quantize_tokens H: rms %.3e\n", r16);
            ok &= r16 <= 1e-3;
        }

        cudaStreamDestroy(s);
        std::printf("fallback parity: %s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "prefill_fp4_test (fallback): %s\n", ex.what());
        return 1;
    }
}

}  // namespace fp4_fallback
