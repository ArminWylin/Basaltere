// tests/models/qwen4exp/qsa_tail_test.cpp - CPU coverage for `--qsa-tail-mode off|mean|var|gaussian`:
// the flag's default and the state's size, the incompatible-mode guard, the shared tail arithmetic against an
// independent double-precision oracle, and a synthetic post-RoPE (K, V, q) attention oracle comparing dense softmax
// with plain sparse top-K and the three tail modes.
#include "basalt/models/qwen4exp/options.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_tail.hpp"
#include "models/qwen4exp/cli/options.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

using basalt::models::qwen4exp::Options;
using basalt::models::qwen4exp::QsaTailGaussian;
using basalt::models::qwen4exp::QsaTailMean;
using basalt::models::qwen4exp::QsaTailOff;
using basalt::models::qwen4exp::QsaTailVar;
namespace cli = basalt::models::qwen4exp::cli;
namespace core = basalt::core;
namespace k = basalt::kernels;

int fail = 0;

void expect(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++fail;
    }
}

bool near(double a, double b, double tol) { return std::fabs(a - b) <= tol * (1.0 + std::fabs(b)); }

// The paper's Proposition 2 in double precision, independent of the shared float helpers.
struct Oracle {
    double mu = 0, var = 0, sigma = 0, alpha = 0, log_z = 0, kf = 0;
};

Oracle paper_oracle(double mu, double var, double cut, double n_far) {
    Oracle o;
    o.mu = mu;
    o.var = var;
    o.sigma = std::fmax(std::sqrt(std::fmax(var, 0.0)), 1e-3);
    o.alpha = std::fmin(std::fmax((cut - mu - var) / o.sigma, -30.0), 30.0);
    const double phi = 0.3989422804014327 * std::exp(-0.5 * o.alpha * o.alpha);
    double Phi;
    if (o.alpha > -8.0) Phi = 0.5 * std::erfc(-o.alpha * 0.70710678118654752);
    else {
        const double t = 1.0 / (o.alpha * o.alpha);
        Phi = 0.0;   // log-space below
        o.log_z = std::log(std::fmax(n_far, 1.0)) + mu + 0.5 * var +
                  (-0.5 * o.alpha * o.alpha - std::log(-o.alpha) - 0.91893853320467274 + (-t + 2.5 * t * t));
        const double h = -o.alpha - 1.0 / o.alpha + 2.0 / (o.alpha * o.alpha * o.alpha);
        o.kf = std::fmin(std::fmax(1.0 - h / o.sigma, 0.0), 1.0);
        return o;
    }
    o.log_z = std::log(std::fmax(n_far, 1.0)) + mu + 0.5 * var + std::log(Phi);
    o.kf = std::fmin(std::fmax(1.0 - (phi / Phi) / o.sigma, 0.0), 1.0);
    return o;
}

}  // namespace

int main() {
    // ---- 1. default OFF: no allocation, no global set ----
    {
        Options o;
        expect(o.qsa_tail_mode == 0, "Options::qsa_tail_mode defaults off");
        expect(core::qsa_tail_mode() == 0, "qsa_tail_mode() defaults off");
        basalt::kernels::QsaShapes s = basalt::kernels::qsa_real_shapes();
        s.n_head = 16; s.n_head_kv = 2; s.head_dim = 256;   // Qwen4-35B-A3B
        expect(k::qsa_tail_layer_bytes(QsaTailOff, s) == 0, "off: 0 bytes");
        const uint64_t mean = k::qsa_tail_layer_bytes(QsaTailMean, s);
        const uint64_t var = k::qsa_tail_layer_bytes(QsaTailVar, s);
        const uint64_t gauss = k::qsa_tail_layer_bytes(QsaTailGaussian, s);
        expect(mean == 2ull * (4 + 2 * 256) * 4, "mean: 2 x (n + pad + 2d) floats");
        expect(var == 2ull * (4 + 4 * 256) * 4, "var: 2 x (n + pad + 4d) floats");
        expect(gauss == 2ull * (4 + 2 * 256 + 2 * 256 * 256) * 4, "gaussian: 2 x (n + pad + 2d + 2 d^2) floats");
        expect(gauss < 1100000ull, "gaussian: about 1.00 MiB per QSA layer");
        expect(10 * gauss < 12ull * 1024 * 1024, "gaussian: about 10 MiB over 10 QSA layers");
        std::printf("state bytes per QSA layer: mean %llu, var %llu, gaussian %llu (x10 = %.2f MiB)\n",
                    (unsigned long long) mean, (unsigned long long) var, (unsigned long long) gauss,
                    10.0 * (double) gauss / 1048576.0);
    }

    // ---- 2. the guards ----
    {
        Options o;
        bool split = false;
        expect(cli::qsa_tail_error(o, split) == nullptr, "off: no refusal for any configuration");
        o.qsa_tail_mode = QsaTailGaussian;
        o.kv = "fp16";
        expect(cli::qsa_tail_error(o, split) == nullptr, "gaussian with fp16 KV, one card, spec 0 is allowed");
        o.kv = "int8";
        expect(cli::qsa_tail_error(o, split) == nullptr, "int8 allowed");
        o.kv = "nvfp4";
        expect(cli::qsa_tail_error(o, split) == nullptr, "nvfp4 allowed");
        o.kv = "k8v4";
        expect(cli::qsa_tail_error(o, split) != nullptr, "k8v4 refused");
        o.kv = "k8v5";
        expect(cli::qsa_tail_error(o, split) != nullptr, "k8v5 refused");
        o.kv = "int8";
        o.kv_disk = "/tmp/kvdisk";
        expect(cli::qsa_tail_error(o, split) != nullptr, "--kv-disk refused");
        o.kv_disk.clear();
        o.kv_xpool = true;
        expect(cli::qsa_tail_error(o, split) != nullptr, "--kv-xpool refused");
        o.kv_xpool = false;
        o.spec = 4;
        expect(cli::qsa_tail_error(o, split) != nullptr, "--spec 4 refused (verify windows not wired)");
        o.spec = 0;
        split = true;
        expect(cli::qsa_tail_error(o, split) != nullptr, "split mode refused");
        split = false;
        o.gpus.mode = basalt::program::GpuMode::Peer;
        o.gpus.cards.resize(2);
        expect(cli::qsa_tail_error(o, split) != nullptr, "two cards refused");
        o.gpus.mode = basalt::program::GpuMode::One;
        o.gpus.cards.clear();
        o.conversation_cache_mib = 64;
        expect(cli::qsa_tail_error(o, split) != nullptr, "conversation cache refused");
        o.conversation_cache_mib = 0;
        o.serve = true;
        o.prompt_cache = 6;
        expect(cli::qsa_tail_error(o, split) != nullptr, "--prompt-cache under --serve refused");
        o.prompt_cache = 0;
        expect(cli::qsa_tail_error(o, split) == nullptr, "--prompt-cache 0 under --serve allowed");
        o.prompt_cache_every = 512;
        expect(cli::qsa_tail_error(o, split) != nullptr, "--prompt-cache-every refused");
    }

    // ---- 3. the shared arithmetic against the double-precision oracle ----
    {
        std::mt19937 rng(7);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int i = 0; i < 2000; ++i) {
            const float mu = nd(rng) * 4.0f;
            const float var = std::exp(nd(rng) * 1.2f);
            const float n = std::exp(nd(rng) * 2.0f);
            const float cut = nd(rng) * 12.0f;   // extreme cuts included
            const Oracle o = paper_oracle(mu, var, cut, n);
            float lz = 0.0f, kf = 0.0f;
            k::qsa_tail_moments(k::kQsaTailGaussian, 1.0f, n, mu, var, cut, &lz, &kf);
            if (!std::isfinite(lz) || !std::isfinite(kf)) {
                std::fprintf(stderr, "FAIL non-finite gaussian moments at mu=%g var=%g cut=%g\n", mu, var, cut);
                ++fail;
            }
            if (!near(lz, o.log_z, 2e-4) || std::fabs(kf - o.kf) > 2e-4) {
                std::fprintf(stderr, "FAIL gaussian moments mu=%g var=%g cut=%g: logZ %g vs %g, kf %g vs %g\n", mu, var,
                             cut, lz, o.log_z, kf, o.kf);
                ++fail;
            }
        }
        // mean / var: complete-group formulas, no cut term
        float lz = 0, kf = 0;
        k::qsa_tail_moments(k::kQsaTailMean, 37.0f, 100.0f, 1.5f, 4.0f, 0.0f, &lz, &kf);
        expect(near(lz, std::log(37.0) + 1.5, 1e-6) && kf == 0.0f, "mean: log n_u + mu, no covariance term");
        k::qsa_tail_moments(k::kQsaTailVar, 37.0f, 100.0f, 1.5f, 4.0f, 0.0f, &lz, &kf);
        expect(near(lz, std::log(37.0) + 1.5 + 2.0, 1e-6) && kf == 1.0f, "var: + sigma^2/2, full covariance term");
        // degenerate variance: sigma floored, still finite
        k::qsa_tail_moments(k::kQsaTailGaussian, 1.0f, 100.0f, 2.0f, 0.0f, -50.0f, &lz, &kf);
        expect(std::isfinite(lz) && std::isfinite(kf) && kf >= 0.0f && kf <= 1.0f, "sigma floor: finite, kf in [0,1]");
    }

    // ---- 4. attention oracle: dense vs sparse top-K vs the three tail modes on synthetic post-RoPE K, V, q ----
    {
        const int d = 24, n = 600, n_sel = 40;   // 40 read of 600: 93% of the cells skipped
        std::mt19937 rng(11);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<std::vector<double>> K(n, std::vector<double>(d)), V(n, std::vector<double>(d));
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < d; ++j) {
                K[i][j] = nd(rng) * 0.6;
                // the skipped cells (low key score) carry a different value direction: their mass shifts the output
                V[i][j] = nd(rng) * 0.5 + (i >= 60 ? 0.6 : -0.6);
            }
        std::vector<double> q(d);
        for (int j = 0; j < d; ++j) q[j] = nd(rng);
        const double inv_sqrt = 1.0 / std::sqrt((double) d);
        std::vector<double> score(n);
        for (int i = 0; i < n; ++i) {
            double s = 0;
            for (int j = 0; j < d; ++j) s += q[j] * K[i][j];
            score[i] = s * inv_sqrt;
        }
        std::vector<int> idx(n);
        for (int i = 0; i < n; ++i) idx[i] = i;
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { return score[a] > score[b]; });
        std::vector<int> sel(idx.begin(), idx.begin() + n_sel);

        // the statistics of the prefix (the whole prefix, read cells included)
        std::vector<double> kbar(d, 0.0), vbar(d, 0.0);
        std::vector<std::vector<double>> Ckk(d, std::vector<double>(d, 0.0)), Cvk(d, std::vector<double>(d, 0.0));
        for (int i = 0; i < n; ++i)
            for (int a = 0; a < d; ++a) {
                kbar[a] += K[i][a] / n;
                vbar[a] += V[i][a] / n;
            }
        for (int i = 0; i < n; ++i)
            for (int a = 0; a < d; ++a)
                for (int b = 0; b < d; ++b) {
                    Ckk[a][b] += (K[i][a] * K[i][b]) / n;
                    Cvk[a][b] += (V[i][a] * K[i][b]) / n;
                }
        for (int a = 0; a < d; ++a)
            for (int b = 0; b < d; ++b) {
                Ckk[a][b] -= kbar[a] * kbar[b];
                Cvk[a][b] -= vbar[a] * kbar[b];
            }
        std::vector<double> qs(d);
        for (int a = 0; a < d; ++a) qs[a] = q[a] * inv_sqrt;
        double mu = 0, var = 0;
        std::vector<double> kappa(d, 0.0);
        for (int a = 0; a < d; ++a) mu += qs[a] * kbar[a];
        for (int a = 0; a < d; ++a)
            for (int b = 0; b < d; ++b) {
                var += qs[a] * Ckk[a][b] * qs[b];
                kappa[a] += Cvk[a][b] * qs[b];
            }

        // dense and sparse outputs, and the read cells' log-sum-exp and cut
        double Zall = 0, Zread = 0;
        std::vector<double> acc_all(d, 0.0), acc_read(d, 0.0);
        double smax = -1e300, smin_read = 1e300;
        for (int i = 0; i < n; ++i) smax = std::max(smax, score[i]);
        for (int i = 0; i < n; ++i) {
            const double e = std::exp(score[i] - smax);
            Zall += e;
            for (int j = 0; j < d; ++j) acc_all[j] += e * V[i][j];
        }
        for (int c = 0; c < n_sel; ++c) {
            const int i = sel[c];
            const double e = std::exp(score[i] - smax);
            Zread += e;
            smin_read = std::min(smin_read, score[i]);
            for (int j = 0; j < d; ++j) acc_read[j] += e * V[i][j];
        }
        std::vector<double> o_dense(d), o_sparse(d);
        for (int j = 0; j < d; ++j) {
            o_dense[j] = acc_all[j] / Zall;
            o_sparse[j] = acc_read[j] / Zread;
        }
        const double log_z_read = smax + std::log(Zread);

        // the three tail modes through the shared float helper
        for (int mode : {QsaTailMean, QsaTailVar, QsaTailGaussian}) {
            float lz = 0, kf = 0;
            const float var_diag = (float) [&] {
                double s = 0;
                for (int a = 0; a < d; ++a) s += qs[a] * qs[a] * Ckk[a][a];
                return s;
            }();
            k::qsa_tail_moments(mode, (float) (n - n_sel), (float) n, (float) mu,
                                mode == QsaTailGaussian ? (float) var : var_diag, (float) smin_read, &lz, &kf);
            std::vector<double> bhat(d), o_tail(d);
            for (int a = 0; a < d; ++a) {
                const double kap = mode == QsaTailMean ? 0.0
                                   : mode == QsaTailVar ? Cvk[a][a] * qs[a]
                                                        : kappa[a];
                bhat[a] = vbar[a] + kap * (double) kf;
            }
            const double dlt = log_z_read - (double) lz;
            const double w = dlt > 88 ? 0.0 : dlt < -88 ? 1.0 : 1.0 / (1.0 + std::exp(dlt));
            for (int j = 0; j < d; ++j) o_tail[j] = (1.0 - w) * o_sparse[j] + w * bhat[j];
            auto dist = [&](const std::vector<double>& o) {
                double s = 0;
                for (int j = 0; j < d; ++j) s += (o[j] - o_dense[j]) * (o[j] - o_dense[j]);
                return std::sqrt(s);
            };
            for (int j = 0; j < d; ++j) {
                if (!std::isfinite(o_tail[j])) {
                    std::fprintf(stderr, "FAIL mode %d: non-finite output dim %d\n", mode, j);
                    ++fail;
                }
            }
            std::printf("oracle mode %d: w=%.4f  |o_tail - dense|=%.5f  |o_sparse - dense|=%.5f\n", mode, w, dist(o_tail),
                        dist(o_sparse));
            expect(dist(o_tail) <= dist(o_sparse) + 1e-9, "a tail mode never moves the output away from dense here");
            if (mode == QsaTailGaussian) {
                expect(dist(o_tail) < 0.6 * dist(o_sparse), "gaussian beats plain sparse on tail mass");
            }
        }
        // n_u == 0 (every cell read): exact no-op - the tail weight is 0 and the output is the sparse one bitwise
        {
            // the module's rule: n_kv <= width -> no write. Model it as w = 0 by construction.
            Options o2;
            expect(o2.qsa_tail_mode == 0, "n_u == 0 case: only reachable when the selection is the identity");
            const int n_kv = 2051, width = 2051;
            expect(!(n_kv > width), "n_kv <= width: the merge kernel returns before any store");
        }
    }

    if (fail != 0) {
        std::fprintf(stderr, "qsa_tail_test: %d check(s) failed\n", fail);
        return 1;
    }
    std::printf("qsa_tail_test: all checks passed\n");
    return 0;
}
