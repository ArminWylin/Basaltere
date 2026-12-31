// tests/models/qwen4exp/qsa_topk_test.cpp - CPU coverage for --qsa-top-k (experimental QSA selection budget hook).
// Default OFF: without the flag the model's own 2048-cell budget stays; an explicit value overrides it everywhere the
// QSA shapes are derived (decode and prefill), and 0 restores the model's own.
#include "basalt/models/qwen4exp/options.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "models/qwen4exp/decode/layer_internal.hpp"

#include <cstdio>

int main() {
    int fail = 0;
    using basalt::core::qsa_topk;
    using basalt::core::qsa_set_topk;

    // Default OFF: the flag's default is 0 (the model's own budget) and the process uses no override.
    if constexpr (basalt::model::flag_default::qsa_top_k != 0) {
        std::fprintf(stderr, "FAIL flag_default::qsa_top_k = %lld, want 0\n",
                     (long long) basalt::model::flag_default::qsa_top_k);
        ++fail;
    }
    basalt::models::qwen4exp::Options o;
    if (o.qsa_top_k != 0) {
        std::fprintf(stderr, "FAIL Options::qsa_top_k = %lld, want 0\n", (long long) o.qsa_top_k);
        ++fail;
    }
    if (qsa_topk() != 0) {
        std::fprintf(stderr, "FAIL qsa_topk() default = %lld, want 0\n", (long long) qsa_topk());
        ++fail;
    }

    // Baseline shapes keep the model's own 2048-cell budget and selection width 2048 at a block boundary.
    basalt::core::ModelGeometry g{};
    g.n_head = 24;
    g.n_head_kv = 2;
    g.head_dim = 256;
    g.idx_q_heads = 4;
    g.idx_key_dim = 128;
    g.idx_top_k = 2048;
    g.idx_block = 4;
    g.n_rot = 64;
    {
        const basalt::kernels::QsaShapes s = basalt::core::layer_detail::qsa_shapes(g);
        if (s.idx_top_k != 2048 || basalt::kernels::qsa_selection_width(100000, s) != 2048) {
            std::fprintf(stderr, "FAIL baseline shape: idx_top_k=%lld width=%lld\n", (long long) s.idx_top_k,
                         (long long) basalt::kernels::qsa_selection_width(100000, s));
            ++fail;
        }
    }

    // An explicit budget overrides the model's own; the selection width follows it.
    qsa_set_topk(1024);
    if (qsa_topk() != 1024) {
        std::fprintf(stderr, "FAIL qsa_set_topk(1024): got %lld\n", (long long) qsa_topk());
        ++fail;
    }
    {
        const basalt::kernels::QsaShapes s = basalt::core::layer_detail::qsa_shapes(g);
        if (s.idx_top_k != 1024 || basalt::kernels::qsa_selection_width(100000, s) != 1024) {
            std::fprintf(stderr, "FAIL override shape: idx_top_k=%lld width=%lld\n", (long long) s.idx_top_k,
                         (long long) basalt::kernels::qsa_selection_width(100000, s));
            ++fail;
        }
    }

    // A negative value turns the override off (the flag parser clamps below 0 to its minimum, 0).
    qsa_set_topk(-7);
    if (qsa_topk() != 0) {
        std::fprintf(stderr, "FAIL qsa_set_topk(-7): got %lld, want 0\n", (long long) qsa_topk());
        ++fail;
    }
    {
        const basalt::kernels::QsaShapes s = basalt::core::layer_detail::qsa_shapes(g);
        if (s.idx_top_k != 2048) {
            std::fprintf(stderr, "FAIL reset shape: idx_top_k=%lld, want 2048\n", (long long) s.idx_top_k);
            ++fail;
        }
    }

    if (fail != 0) {
        std::fprintf(stderr, "qsa_topk_test: %d check(s) failed\n", fail);
        return 1;
    }
    std::printf("qsa_topk_test: all checks passed\n");
    return 0;
}
