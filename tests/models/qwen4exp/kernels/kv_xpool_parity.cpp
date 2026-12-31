// tests/models/qwen4exp/kernels/kv_xpool_parity.cpp - prefix-biased host KV (--kv-xpool) against the legacy mode-1
// residency map (GPU, synthetic, no model).
//
// Builds the same K/V bytes in two streaming layouts and checks every reader/writer agrees:
//   legacy: VRAM slot pool (S pages) + pinned host copy of ALL P pages + CLOCK residency map (kv_stream_resolve);
//   xpool : VRAM pool = the prefix [0, S) (identity page table) + pinned host tail of P - S blocks (host_block0 = S).
// Checks, for INT8, NVFP4 and FP16:
//   1. single-token decode attention (`qsa_decode_attn_step`) is BITWISE equal over selections that stay in the
//      prefix, cross the q = S - 1 -> S boundary, and live in the tail (rows in the pinned host tail);
//   2. verify attention (`qsa_dec_attn`) is BITWISE equal for both compiled shapes (G = 12 chunk kernels and G = 8
//      tensor-core verify kernels, INT8 and NVFP4);
//   3. prompt staging (`kv_stage_from_host` and `kv_stage_selected` with the resident pools) stages the same bytes
//      as the reference pool, and `kv_save_to_host` writes the host tail and skips the resident prefix;
//   4. the append kernels write the prefix into VRAM and the tail into the host tail (bytewise against the legacy
//      host copy);
//   5. `qsa_state_init` with `qsa_set_kv_xpool(true)` allocates `pages - slots` host blocks, an identity-prefix
//      page table and no residency map; with XPool off the legacy allocation is unchanged.
//
//     build/kv_xpool_parity
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/shape.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <random>
#include <set>
#include <vector>

namespace k = basalt::kernels;
namespace core = basalt::core;

namespace {
int g_fail = 0;
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "memset");
    return p;
}
template <typename T> T* halloc(size_t n) {
    void* h = nullptr;
    void* d = nullptr;
    ck(cudaHostAlloc(&h, n * sizeof(T) + 64, cudaHostAllocMapped), "hostalloc");
    std::memset(h, 0, n * sizeof(T) + 64);
    ck(cudaHostGetDevicePointer(&d, h, 0), "devptr");
    return (T*) d;
}
const uint8_t* host_of(const void* dev) {
    cudaPointerAttributes a{};
    ck(cudaPointerGetAttributes(&a, dev), "pointer attributes");
    if (a.hostPointer == nullptr) { std::fprintf(stderr, "no host address\n"); std::exit(2); }
    return (const uint8_t*) a.hostPointer;
}

// The per-plane byte runs of one block, in the order k, v, (k_scale, v_scale).
int planes_of(int fmt, const k::QsaShapes& s, size_t* len) {
    const size_t rows = (size_t) (s.n_head_kv * s.page_size);
    if (fmt == k::kKvQ4) {
        const size_t n = rows * k::kv_q4_bytes_per_head((int) s.head_dim);
        len[0] = len[1] = n;
        return 2;
    }
    if (fmt == k::kKvInt8) {
        const size_t c = rows * (size_t) s.head_dim, sc = rows * (size_t) (s.head_dim / k::KV_Q8_GROUP) * 2;
        len[0] = len[1] = c;
        len[2] = len[3] = sc;
        return 4;
    }
    const size_t n = rows * (size_t) s.head_dim * 2;
    len[0] = len[1] = n;
    return 2;
}

// One KV pool set: device or pinned arrays, filled from per-plane host bytes.
struct Pool {
    k::KvHostPools p;
    void alloc(int64_t pages, const k::QsaShapes& s, int fmt, bool host) {
        size_t len[4] = {};
        const int np = planes_of(fmt, s, len);
        const size_t total = (size_t) pages * len[0];
        std::vector<uint8_t*> bufs;
        for (int i = 0; i < np; ++i) {
            const size_t bytes = (size_t) pages * len[i];
            uint8_t* m = host ? (uint8_t*) halloc<uint8_t>(bytes) : dalloc<uint8_t>(bytes);
            bufs.push_back(m);
        }
        if (fmt == k::kKvQ4) { p.k_q4 = bufs[0]; p.v_q4 = bufs[1]; }
        else if (fmt == k::kKvInt8) { p.k_q = (int8_t*) bufs[0]; p.v_q = (int8_t*) bufs[1]; p.k_scale = (uint16_t*) bufs[2]; p.v_scale = (uint16_t*) bufs[3]; }
        else { p.k_pool = (uint16_t*) bufs[0]; p.v_pool = (uint16_t*) bufs[1]; }
        (void) total;
    }
    // plane device pointers
    void plane_ptrs(int fmt, void** out, int& n) const {
        if (fmt == k::kKvQ4) { out[0] = p.k_q4; out[1] = p.v_q4; n = 2; }
        else if (fmt == k::kKvInt8) { out[0] = p.k_q; out[1] = p.v_q; out[2] = p.k_scale; out[3] = p.v_scale; n = 4; }
        else { out[0] = p.k_pool; out[1] = p.v_pool; n = 2; }
    }
    k::QsaAttnPools attn(const int32_t* table) const {
        k::QsaAttnPools a;
        a.k_pool = p.k_pool; a.v_pool = p.v_pool; a.k_q = p.k_q; a.v_q = p.v_q; a.k_scale = p.k_scale;
        a.v_scale = p.v_scale; a.k_q4 = p.k_q4; a.v_q4 = p.v_q4;
        a.page_table = table;
        a.kv_fp4 = p.k_q4 != nullptr;
        return a;
    }
    void release(bool host) {
        cudaPointerAttributes a{};
        auto drop = [&](void* ptr) {
            if (!ptr) return;
            if (host) {
                if (cudaPointerGetAttributes(&a, ptr) == cudaSuccess && a.hostPointer) cudaFreeHost(a.hostPointer);
            } else {
                cudaFree(ptr);
            }
        };
        drop(p.k_pool); drop(p.v_pool); drop(p.k_q); drop(p.v_q); drop(p.k_scale); drop(p.v_scale); drop(p.k_q4); drop(p.v_q4);
        p = k::KvHostPools{};
    }
};

// Random valid bytes for `pages` blocks, per plane, written to the CPU side of `pool` (host or mapped device).
void fill_random(Pool& pool, int64_t pages, const k::QsaShapes& s, int fmt, std::mt19937& rng, int64_t skip_blocks = 0) {
    size_t len[4] = {};
    const int np = planes_of(fmt, s, len);
    void* ptrs[4] = {};
    int n = 0;
    pool.plane_ptrs(fmt, ptrs, n);
    for (int i = 0; i < np; ++i) {
        const size_t bytes = (size_t) (pages - skip_blocks) * len[i];
        std::vector<uint8_t> v(bytes);
        if (fmt == k::kKvInt8 && i >= 2) {   // fp16 scales: positive, finite
            auto* u = reinterpret_cast<uint16_t*>(v.data());
            for (size_t e = 0; e < bytes / 2; ++e) u[e] = (uint16_t) (((1 + rng() % 30) << 10) | (rng() & 0x3FF));
        } else if (fmt == k::kKvF16) {        // finite fp16 values
            auto* u = reinterpret_cast<uint16_t*>(v.data());
            for (size_t e = 0; e < bytes / 2; ++e)
                u[e] = (uint16_t) ((rng() & 1u) << 15 | ((1 + rng() % 30) << 10) | (rng() & 0x3FF));
        } else if (fmt == k::kKvQ4) {         // 18-byte blocks: finite E4M3 scale bytes then random nibbles
            for (size_t e = 0; e < bytes; ++e) {
                const size_t in = e % 18;
                v[e] = in < 2 ? (uint8_t) (1 + rng() % 0x6E) : (uint8_t) (rng() & 0xFF);
            }
        } else {
            for (size_t e = 0; e < bytes; ++e) v[e] = (uint8_t) (rng() & 0xFF);   // int8 codes
        }
        // a device pool's CPU side: copy through a staging buffer (device) or the mapped host pointer
        cudaPointerAttributes at{};
        ck(cudaPointerGetAttributes(&at, ptrs[i]), "attrs");
        if (at.hostPointer != nullptr) {
            std::memcpy(at.hostPointer, v.data(), bytes);
        } else {
            ck(cudaMemcpy((uint8_t*) ptrs[i] + (size_t) skip_blocks * len[i], v.data(),
                          bytes, cudaMemcpyHostToDevice), "fill");
        }
    }
}

std::vector<int32_t> selection_boundary(int64_t n_kv, int64_t boundary_cell, int64_t width, std::mt19937& rng) {
    // exact `width` ascending cells: the blocks around the boundary S*ps always included (whole), the rest whole
    // random blocks (the last may be partial), plus the tail cells of the sequence.
    const int64_t n_bid = n_kv / 4, tail = n_kv - n_bid * 4;
    std::vector<int32_t> ids;
    int64_t left = width - tail;
    std::set<int64_t> used;
    const int64_t b0 = boundary_cell / 4;
    for (int64_t b = std::max<int64_t>(0, b0 - 2); b <= std::min<int64_t>(n_bid - 1, b0 + 2) && left > 0; ++b) {
        const int64_t take = std::min<int64_t>(4, left);
        for (int64_t j = 0; j < take; ++j) ids.push_back((int32_t) (b * 4 + j));
        left -= take;
        used.insert(b);
    }
    std::uniform_int_distribution<int64_t> any(0, n_bid - 1), recent(std::max<int64_t>(0, n_bid - 2048), n_bid - 1);
    while (left > 0) {
        const int64_t b = rng() % 2 ? recent(rng) : any(rng);
        if (!used.insert(b).second) continue;
        const int64_t take = std::min<int64_t>(4, left);
        for (int64_t j = 0; j < take; ++j) ids.push_back((int32_t) (b * 4 + j));
        left -= take;
    }
    for (int64_t c = n_bid * 4; c < n_kv; ++c) ids.push_back((int32_t) c);
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    return ids;
}

bool run_format(int fmt, const char* name);

bool run_format(int fmt, const char* name) {
    int bad = 0;
    k::QsaShapes s = k::qsa_real_shapes();
    const int64_t P = 1100, S = 1024;   // pages, slots (>= kKvStreamMinSlots so the legacy resolve runs)
    const int64_t ps = s.page_size, n_kv = P * ps, cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    const int64_t boundary = S * ps;    // first cell of block S (host tail)
    std::mt19937 rng(19 + fmt);

    Pool ref, vram_l, host_l, vram_x, host_x;
    ref.alloc(P, s, fmt, false);
    fill_random(ref, P, s, fmt, rng);
    vram_l.alloc(S, s, fmt, false);
    host_l.alloc(P, s, fmt, true);
    vram_x.alloc(S, s, fmt, false);
    host_x.alloc(P - S, s, fmt, true);
    size_t len[4] = {};
    const int np = planes_of(fmt, s, len);
    void *rp[4], *vl[4], *hl[4], *vx[4], *hx[4];
    int n1 = 0, n2 = 0, n3 = 0, n4 = 0, n5 = 0;
    ref.plane_ptrs(fmt, rp, n1); vram_l.plane_ptrs(fmt, vl, n2); host_l.plane_ptrs(fmt, hl, n3);
    vram_x.plane_ptrs(fmt, vx, n4); host_x.plane_ptrs(fmt, hx, n5);
    for (int a = 0; a < np; ++a) {
        const size_t bytes = (size_t) P * len[a];
        std::vector<uint8_t> hv(bytes);
        ck(cudaMemcpy(hv.data(), rp[a], bytes, cudaMemcpyDeviceToHost), "ref read");
        ck(cudaMemcpy(hl[a], hv.data(), bytes, cudaMemcpyHostToDevice), "host_l");
        ck(cudaMemcpy(hx[a], hv.data() + (size_t) S * len[a], (size_t) (P - S) * len[a], cudaMemcpyHostToDevice), "host_x");
        ck(cudaMemcpy(vx[a], hv.data(), (size_t) S * len[a], cudaMemcpyHostToDevice), "vram_x prefix");
    }
    host_x.p.host_block0 = S;
    host_l.p.host_block0 = 0;

    // page tables: legacy all -1 + CLOCK map; xpool prefix identity
    int32_t* table_l = dalloc<int32_t>(P);
    int32_t* table_x = dalloc<int32_t>(P);
    {
        std::vector<int32_t> t(P, -1);
        ck(cudaMemcpy(table_l, t.data(), P * 4, cudaMemcpyHostToDevice), "table_l");
        for (int64_t b = 0; b < P; ++b) t[(size_t) b] = b < S ? (int32_t) b : -1;
        ck(cudaMemcpy(table_x, t.data(), P * 4, cudaMemcpyHostToDevice), "table_x");
    }
    k::KvStreamMap m;
    m.page_table = table_l;
    m.slot_block = dalloc<int32_t>(S); m.slot_stamp = dalloc<int32_t>(S); m.slot_ref = dalloc<int32_t>(S);
    m.miss_block = dalloc<int32_t>(S); m.miss_slot = dalloc<int32_t>(S);
    m.ctl = dalloc<int32_t>(k::kKvCtlInts);
    m.n_blocks = P; m.n_slots = S;
    k::kv_stream_reset(m, nullptr);

    k::QsaAttnPools pl = vram_l.attn(table_l);
    pl.hk_pool = host_l.p.k_pool; pl.hv_pool = host_l.p.v_pool; pl.hk_q = host_l.p.k_q; pl.hv_q = host_l.p.v_q;
    pl.hk_scale = host_l.p.k_scale; pl.hv_scale = host_l.p.v_scale; pl.hk_q4 = host_l.p.k_q4; pl.hv_q4 = host_l.p.v_q4;
    pl.host_block0 = 0;
    k::QsaAttnPools px = vram_x.attn(table_x);
    px.hk_pool = host_x.p.k_pool; px.hv_pool = host_x.p.v_pool; px.hk_q = host_x.p.k_q; px.hv_q = host_x.p.v_q;
    px.hk_scale = host_x.p.k_scale; px.hv_scale = host_x.p.v_scale; px.hk_q4 = host_x.p.k_q4; px.hv_q4 = host_x.p.v_q4;
    px.host_block0 = S;

    int32_t* ids = dalloc<int32_t>(cap);
    int32_t* step = dalloc<int32_t>(k::kStepCount);
    float* q = dalloc<float>(s.n_head * (int64_t) s.head_dim);
    const uint64_t scr = k::qsa_decode_attn_scratch_floats(cap, s);
    float* scratch = dalloc<float>(scr);
    float* out_l = dalloc<float>(s.n_head * (int64_t) s.head_dim);
    float* out_x = dalloc<float>(s.n_head * (int64_t) s.head_dim);

    // identity table for the fully resident reference pool (what a non-streamed cache reads)
    int32_t* ident = dalloc<int32_t>(P);
    {
        std::vector<int32_t> t(P);
        for (int64_t i = 0; i < P; ++i) t[(size_t) i] = (int32_t) i;
        ck(cudaMemcpy(ident, t.data(), P * 4, cudaMemcpyHostToDevice), "ident");
    }

    // ---- 1 + 2. attention equality: xpool BITWISE equals the resident reference; legacy differs at most in a
    //             zero's sign (the legacy CLOCK path's own quirk) ----
    {
        const int64_t n_kv_q = P * ps;   // the whole sequence: prefix, the boundary blocks and the tail
        std::mt19937 rq(23 + fmt);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (int64_t qcase = 0; qcase < 6; ++qcase) {
            const int64_t width = std::min<int64_t>(n_kv_q, cap);
            std::vector<int32_t> sel = selection_boundary(n_kv_q, boundary, width, rq);
            if ((int64_t) sel.size() != width) { std::fprintf(stderr, "%s: selection size %zu != %lld\n", name, sel.size(), (long long) width); return false; }
            const int32_t hst[4] = {(int32_t) (n_kv_q - 1), (int32_t) n_kv_q, (int32_t) (n_kv_q / 4), (int32_t) width};
            ck(cudaMemcpy(ids, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice), "ids");
            ck(cudaMemcpy(step, hst, sizeof(hst), cudaMemcpyHostToDevice), "step");
            for (int leg = 0; leg < 2; ++leg) {   // 0: single-token decode kernel, 1: verify kernel (both shapes)
                if (leg == 0) {
                    std::vector<float> hq((size_t) s.n_head * s.head_dim);
                    for (auto& x : hq) x = nd(rq);
                    ck(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "q");
                    k::qsa_decode_attn_step(q, ref.attn(ident), ids, step, cap, s, scratch, out_x, nullptr);
                    k::qsa_decode_attn_step(q, px, ids, step, cap, s, scratch, out_l, nullptr);
                    ck(cudaDeviceSynchronize(), "step");
                    std::vector<float> r(hq.size()), x(hq.size());
                    ck(cudaMemcpy(r.data(), out_x, hq.size() * 4, cudaMemcpyDeviceToHost), "r");
                    ck(cudaMemcpy(x.data(), out_l, hq.size() * 4, cudaMemcpyDeviceToHost), "x");
                    if (std::memcmp(r.data(), x.data(), hq.size() * 4) != 0) {
                        if (bad++ < 4) std::fprintf(stderr, "  %s step case %lld: xpool decode attention differs from the resident pool\n", name, (long long) qcase);
                    }
                    k::kv_stream_resolve(m, vram_l.attn(table_l), host_l.p, fmt, ids, step, 1, cap, s, nullptr);
                    k::qsa_decode_attn_step(q, pl, ids, step, cap, s, scratch, out_l, nullptr);
                    ck(cudaDeviceSynchronize(), "step legacy");
                    ck(cudaMemcpy(x.data(), out_l, hq.size() * 4, cudaMemcpyDeviceToHost), "x");
                    size_t ndiff = 0;
                    for (size_t e = 0; e < r.size(); ++e) {
                        uint32_t a, b2; std::memcpy(&a, &r[e], 4); std::memcpy(&b2, &x[e], 4);
                        if (a != b2) {
                            // allowed only for a zero's sign: both values are zero (exponent and mantissa zero)
                            if ((a & 0x7fffffffu) != 0 || (b2 & 0x7fffffffu) != 0) ++ndiff;
                        }
                    }
                    if (ndiff != 0) {
                        if (bad++ < 4) std::fprintf(stderr, "  %s step case %lld: xpool and legacy differ in %zu values\n", name, (long long) qcase, ndiff);
                    }
                } else {
                    for (int sh = 0; sh < 2; ++sh) {
                        basalt::models::qwen4exp::active_shape_index_ref() =
                            sh == 0 ? basalt::models::qwen4exp::kFlashShape : basalt::models::qwen4exp::kA3bShape;
                        k::QsaShapes sv = s;
                        sv.n_head = sh == 0 ? 24 : 16;
                        if (!k::qsa_dec_attn_supported(pl, sv) || !k::qsa_dec_attn_supported(px, sv)) continue;
                        std::vector<float> hvq((size_t) sv.n_head * s.head_dim);
                        for (auto& x : hvq) x = nd(rq);
                        ck(cudaMemcpy(q, hvq.data(), hvq.size() * 4, cudaMemcpyHostToDevice), "q");
                        k::qsa_dec_attn(q, ref.attn(ident), ids, step, cap, sv, scratch, out_x, 1, nullptr);
                        k::qsa_dec_attn(q, px, ids, step, cap, sv, scratch, out_l, 1, nullptr);
                        ck(cudaDeviceSynchronize(), "dec");
                        std::vector<float> r(hvq.size()), x(hvq.size());
                        ck(cudaMemcpy(r.data(), out_x, hvq.size() * 4, cudaMemcpyDeviceToHost), "r");
                        ck(cudaMemcpy(x.data(), out_l, hvq.size() * 4, cudaMemcpyDeviceToHost), "x");
                        if (std::memcmp(r.data(), x.data(), hvq.size() * 4) != 0) {
                            if (bad++ < 4) std::fprintf(stderr, "  %s verify(shape %d) case %lld: xpool dec attention differs from the resident pool\n", name, sh, (long long) qcase);
                        }
                        k::kv_stream_resolve(m, vram_l.attn(table_l), host_l.p, fmt, ids, step, 1, cap, sv, nullptr);
                        k::qsa_dec_attn(q, pl, ids, step, cap, sv, scratch, out_l, 1, nullptr);
                        ck(cudaDeviceSynchronize(), "dec legacy");
                        ck(cudaMemcpy(x.data(), out_l, hvq.size() * 4, cudaMemcpyDeviceToHost), "x");
                        size_t ndiff = 0;
                        for (size_t e = 0; e < r.size(); ++e) {
                            uint32_t a2, b2; std::memcpy(&a2, &r[e], 4); std::memcpy(&b2, &x[e], 4);
                            if (a2 != b2 && ((a2 & 0x7fffffffu) != 0 || (b2 & 0x7fffffffu) != 0)) ++ndiff;
                        }
                        if (ndiff != 0) {
                            if (bad++ < 4) std::fprintf(stderr, "  %s verify(shape %d) case %lld: xpool and legacy differ in %zu values\n", name, sh, (long long) qcase, ndiff);
                        }
                    }
                    basalt::models::qwen4exp::active_shape_index_ref() = basalt::models::qwen4exp::kFlashShape;
                }
            }
        }
    }

// ---- 3. prompt staging: stage_from_host (prefix D2D + host tail) equals the reference pool; stage_selected equal ----
    {
        Pool stage_x, stage_l, stage_sel_x, stage_sel_l;
        stage_x.alloc(P, s, fmt, false);
        stage_l.alloc(P, s, fmt, false);
        stage_sel_x.alloc(P, s, fmt, false);
        stage_sel_l.alloc(P, s, fmt, false);
        k::QsaAttnPools sx = stage_x.attn(table_x), sl = stage_l.attn(table_x);
        // stage_from_host with the resident pools (the XPool prompt path)
        k::QsaAttnPools res_x = vram_x.attn(table_x);
        const bool ok_stage = k::kv_stage_from_host(sx, host_x.p, fmt, P, s, nullptr, &res_x);
        if (!ok_stage) { std::fprintf(stderr, "  %s kv_stage_from_host(xpool) failed\n", name); ++bad; }
        ck(cudaDeviceSynchronize(), "stage");
        void *st[4];
        int ns = 0;
        stage_x.plane_ptrs(fmt, st, ns);
        std::vector<uint8_t> hv, hs;
        for (int a = 0; a < ns && ok_stage; ++a) {
            const size_t bytes = (size_t) P * len[a];
            hv.resize(bytes); hs.resize(bytes);
            ck(cudaMemcpy(hv.data(), rp[a], bytes, cudaMemcpyDeviceToHost), "ref");
            ck(cudaMemcpy(hs.data(), st[a], bytes, cudaMemcpyDeviceToHost), "stage");
            if (std::memcmp(hv.data(), hs.data(), bytes) != 0) {
                if (bad++ < 4) std::fprintf(stderr, "  %s stage_from_host(xpool) plane %d differs from the reference\n", name, a);
            }
        }
        // stage_selected: same selection in legacy (host + resident prefix) and xpool (host tail + resident prefix)
        std::mt19937 rs(31 + fmt);
        const int64_t width = k::qsa_selection_width(k::kTopkMaxCells, s);
        std::vector<int32_t> sel = selection_boundary(n_kv, boundary, std::min<int64_t>(n_kv, width), rs);
        if ((int64_t) sel.size() != std::min<int64_t>(n_kv, width)) { std::fprintf(stderr, "%s: stage sel size\n", name); ++bad; }
        const int32_t hst[4] = {(int32_t) (n_kv - 1), (int32_t) n_kv, (int32_t) (n_kv / 4), (int32_t) sel.size()};
        ck(cudaMemcpy(ids, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(step, hst, sizeof(hst), cudaMemcpyHostToDevice), "step");
        uint32_t* mask = dalloc<uint32_t>((P + 31) / 32);
        k::QsaAttnPools res_l = vram_l.attn(table_l);
        k::kv_stream_reset(m, nullptr);   // legacy: no resident slots (all pages come from the host copy)
        {
            void *z1[4], *z2[4];
            int nz1 = 0, nz2 = 0;
            stage_x.plane_ptrs(fmt, z1, nz1);
            stage_l.plane_ptrs(fmt, z2, nz2);
            for (int a = 0; a < nz1; ++a) cudaMemset(z1[a], 0, (size_t) P * len[a]);
            for (int a = 0; a < nz2; ++a) cudaMemset(z2[a], 0, (size_t) P * len[a]);
            ck(cudaDeviceSynchronize(), "zero stage");
        }
        const bool ok_l = k::kv_stage_selected(sl, host_l.p, fmt, s, n_kv, 1, cap, ids, step, mask, nullptr, &res_l);
        const bool ok_x = k::kv_stage_selected(sx, host_x.p, fmt, s, n_kv, 1, cap, ids, step, mask, nullptr, &res_x);
        if (!ok_l || !ok_x) { std::fprintf(stderr, "  %s kv_stage_selected failed (l=%d x=%d)\n", name, (int) ok_l, (int) ok_x); ++bad; }
        ck(cudaDeviceSynchronize(), "stage sel");
        if (ok_l && ok_x) {
            void *pl2[4], *px2[4];
            int nl = 0, nx = 0;
            stage_l.plane_ptrs(fmt, pl2, nl);
            stage_x.plane_ptrs(fmt, px2, nx);
            for (int a = 0; a < nl; ++a) {
                const size_t bytes = (size_t) P * len[a];
                std::vector<uint8_t> hl(bytes), hx(bytes);
                ck(cudaMemcpy(hl.data(), pl2[a], bytes, cudaMemcpyDeviceToHost), "l");
                ck(cudaMemcpy(hx.data(), px2[a], bytes, cudaMemcpyDeviceToHost), "x");
                if (std::memcmp(hl.data(), hx.data(), bytes) != 0) {
                    if (bad++ < 4) std::fprintf(stderr, "  %s stage_selected(xpool) plane %d differs from legacy\n", name, a);
                }
            }
        }
        cudaFree(mask);
// kv_save_to_host: writes the tail block, skips a prefix block without touching the host tail
        {
            std::vector<uint8_t> before((size_t) (P - S) * len[0]);
            std::memcpy(before.data(), host_of(hx[0]), before.size());
            // stage block S+1 (host tail index 1) modified: copy the ref block S+1 into stage first
            ck(cudaMemcpy((uint8_t*) st[0] + (size_t) (S + 1) * len[0], (const uint8_t*) rp[0] + (size_t) (S + 1) * len[0],
                          len[0], cudaMemcpyDeviceToDevice), "prep save");
            k::kv_save_to_host(sx, host_x.p, fmt, S + 1, S + 2, s, nullptr);
            // a prefix block save must be a no-op (no host destination)
            k::kv_save_to_host(sx, host_x.p, fmt, 2, 3, s, nullptr);
            ck(cudaDeviceSynchronize(), "save");
            const uint8_t* after = host_of(hx[0]);
            std::vector<uint8_t> ref_blk(len[0]);
            ck(cudaMemcpy(ref_blk.data(), (const uint8_t*) rp[0] + (size_t) (S + 1) * len[0], len[0],
                          cudaMemcpyDeviceToHost), "ref blk");
            if (std::memcmp(after + (size_t) 1 * len[0], ref_blk.data(), len[0]) != 0) {
                if (bad++ < 4) std::fprintf(stderr, "  %s kv_save_to_host did not write host tail block 1\n", name);
            }
            if (std::memcmp(after + (size_t) 2 * len[0], before.data() + (size_t) 2 * len[0], (size_t) (P - S - 2) * len[0]) != 0) {
                if (bad++ < 4) std::fprintf(stderr, "  %s kv_save_to_host(prefix) touched the host tail\n", name);
            }
        }
        stage_x.release(false); stage_l.release(false); stage_sel_x.release(false); stage_sel_l.release(false);
    }

// ---- 4. append kernels: prefix -> VRAM slots, tail -> host tail (bytewise vs legacy's host copy) ----
    {
        const int64_t P2 = 8, S2 = 4;
        Pool rl, vl, hl, vx, hx2;
        rl.alloc(P2, s, fmt, false); vl.alloc(S2, s, fmt, false); hl.alloc(P2, s, fmt, true);
        vx.alloc(S2, s, fmt, false); hx2.alloc(P2 - S2, s, fmt, true);
        int32_t* tl = dalloc<int32_t>(P2);
        std::vector<int32_t> t(P2, -1);
        for (int64_t b = 0; b < S2; ++b) t[(size_t) b] = (int32_t) b;
        ck(cudaMemcpy(tl, t.data(), P2 * 4, cudaMemcpyHostToDevice), "tl");
        k::KvHostPools hxl = hl.p, hxx = hx2.p;
        hxl.host_block0 = 0;
        hxx.host_block0 = S2;
        const int64_t H = s.n_head_kv, D = s.head_dim, ps2 = s.page_size;
        float* kc = dalloc<float>(H * D);
        float* vc = dalloc<float>(H * D);
        int32_t* step2 = dalloc<int32_t>(k::kStepCount);
        std::mt19937 rq(41 + fmt);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> bk(H * D), bv(H * D);
        for (int64_t pos : {S2 * ps2 - 1, S2 * ps2, S2 * ps2 + 1, (P2 - 1) * ps2 + 2}) {   // last prefix cell, first/last tail
            for (auto& x : bk) x = nd(rq);
            for (auto& x : bv) x = nd(rq);
            ck(cudaMemcpy(kc, bk.data(), bk.size() * 4, cudaMemcpyHostToDevice), "k");
            ck(cudaMemcpy(vc, bv.data(), bv.size() * 4, cudaMemcpyHostToDevice), "v");
            int32_t hst[4] = {(int32_t) pos, (int32_t) (pos + 1), (int32_t) ((pos + 1) / ps2), 0};
            ck(cudaMemcpy(step2, hst, sizeof(hst), cudaMemcpyHostToDevice), "step");
            auto do_append = [&](Pool& pool, const k::KvHostPools* host) {
                if (fmt == k::kKvQ4) k::kv_append_q4_step(pool.p.k_q4, pool.p.v_q4, tl, step2, kc, vc, s, nullptr, host, true);
                else if (fmt == k::kKvInt8) k::kv_append_q8_step(pool.p.k_q, pool.p.v_q, pool.p.k_scale, pool.p.v_scale, tl, step2, kc, vc, s, nullptr, host);
                else k::kv_append_step(pool.p.k_pool, pool.p.v_pool, tl, step2, kc, vc, s, nullptr, host);
            };
            do_append(vl, &hxl);
            do_append(vx, &hxx);
        }
        ck(cudaDeviceSynchronize(), "append");
        void *al[4], *ax[4], *hla[4], *hxa[4];
        int na = 0, nb = 0, nc = 0, nd2 = 0;
        vl.plane_ptrs(fmt, al, na); vx.plane_ptrs(fmt, ax, nb); hl.plane_ptrs(fmt, hla, nc); hx2.plane_ptrs(fmt, hxa, nd2);
        for (int a = 0; a < na; ++a) {
            std::vector<uint8_t> l1((size_t) S2 * len[a]), x1((size_t) S2 * len[a]);
            ck(cudaMemcpy(l1.data(), al[a], l1.size(), cudaMemcpyDeviceToHost), "vr l");
            ck(cudaMemcpy(x1.data(), ax[a], x1.size(), cudaMemcpyDeviceToHost), "vr x");
            if (std::memcmp(l1.data(), x1.data(), l1.size()) != 0) {
                if (bad++ < 4) std::fprintf(stderr, "  %s append: VRAM prefix plane %d differs\n", name, a);
            }
            // legacy host blocks [S2, P2) vs xpool host tail blocks [0, P2 - S2)
            std::vector<uint8_t> lh((size_t) (P2 - S2) * len[a]), xh((size_t) (P2 - S2) * len[a]);
            std::memcpy(lh.data(), host_of(hla[a]) + (size_t) S2 * len[a], lh.size());
            std::memcpy(xh.data(), host_of(hxa[a]), xh.size());
            if (std::memcmp(lh.data(), xh.data(), lh.size()) != 0) {
                if (bad++ < 4) std::fprintf(stderr, "  %s append: host tail plane %d differs from legacy host copy\n", name, a);
            }
            // the host tail must hold only blocks >= S2: legacy's prefix host blocks are written, xpool has no rows for them
        }
        cudaFree(kc); cudaFree(vc); cudaFree(step2); cudaFree(tl);
        rl.release(false); vl.release(false); hl.release(true); vx.release(false); hx2.release(true);
    }

cudaFree(ids); cudaFree(step); cudaFree(q); cudaFree(scratch); cudaFree(out_l); cudaFree(out_x);
    cudaFree(table_l); cudaFree(table_x);
    cudaFree(m.slot_block); cudaFree(m.slot_stamp); cudaFree(m.slot_ref); cudaFree(m.miss_block); cudaFree(m.miss_slot);
    cudaFree(m.ctl);
    ref.release(false); vram_l.release(false); host_l.release(true); vram_x.release(false); host_x.release(true);
    std::printf("  %s: %s\n", name, bad == 0 ? "ok" : "FAILED");
    return bad == 0;
}

bool run_state() {
    int bad = 0;
    core::ModelGeometry g{};
    g.n_head = 24; g.n_head_kv = 2; g.head_dim = 256; g.idx_q_heads = 4; g.idx_key_dim = 128;
    g.idx_top_k = 2048; g.idx_block = 4; g.n_rot = 64;
    const int64_t max_cells = 40960;   // 10240 pages; --kv-resident 20480 -> 5120 slots
    core::qsa_set_kv_resident(20480);
    core::qsa_set_kv_int8(true);
    core::qsa_set_kv_fp4(false);
    core::qsa_set_kv_hybrid(false);
    core::qsa_set_kv_k8v5(false);
    core::qsa_set_kv_disk_dir("");
    core::qsa_set_kv_xpool(false);
    const uint64_t host_off = core::qsa_state_host_bytes(g, max_cells);
    const uint64_t st_off = core::qsa_state_bytes(g, max_cells, true, 0);
    core::qsa_set_kv_xpool(true);
    const uint64_t host_on = core::qsa_state_host_bytes(g, max_cells);
    const uint64_t st_on = core::qsa_state_bytes(g, max_cells, true, 0);
    if (!(host_on < host_off && st_on < st_off)) { std::fprintf(stderr, "  state: xpool sizes not smaller\n"); ++bad; }
    for (int xp = 0; xp < 2; ++xp) {
        core::qsa_set_kv_xpool(xp == 1);
        const uint64_t host_bytes = xp ? host_on : host_off;
        const uint64_t st_bytes = xp ? st_on : st_off;
        void* arena = nullptr;
        ck(cudaMalloc(&arena, st_bytes), "arena");
        ck(cudaMemset(arena, 0, st_bytes), "arena zero");
        core::QsaState st;
        const uint64_t used = core::qsa_state_init(g, max_cells, arena, st, nullptr, 0, nullptr, -1);
        if (used == 0) { std::fprintf(stderr, "  state init failed (xpool=%d)\n", xp); ++bad; cudaFree(arena); continue; }
        if (st.kv_mode != 1) { std::fprintf(stderr, "  state mode %d != 1\n", st.kv_mode); ++bad; }
        if ((int) (st.kv_xpool ? 1 : 0) != xp) { std::fprintf(stderr, "  state kv_xpool flag wrong (xpool=%d)\n", xp); ++bad; }
        const int64_t pages = (max_cells + 3) / 4, slots = st.n_slots;
        const int64_t want_block0 = xp ? slots : 0;
        if (st.host.host_block0 != want_block0) {
            std::fprintf(stderr, "  state host_block0 = %lld, want %lld (xpool=%d)\n", (long long) st.host.host_block0,
                         (long long) want_block0, xp);
            ++bad;
        }
        if (st.host.k_q == nullptr || st.host.k_scale == nullptr) { std::fprintf(stderr, "  state host pools missing\n"); ++bad; }
        // the pools the decode kernels read must carry the host tail (blocks [host_block0, n_pages))
        const basalt::kernels::QsaAttnPools pl = core::qsa_attn_pools(st);
        if (pl.host_block0 != want_block0 || pl.hk_q != (const int8_t*) st.host.k_q ||
            pl.hk_scale != st.host.k_scale || pl.hk_pool != (const uint16_t*) st.host.k_pool) {
            std::fprintf(stderr, "  state qsa_attn_pools host tail wrong (xpool=%d: host_block0 %lld, want %lld)\n",
                         xp, (long long) pl.host_block0, (long long) want_block0);
            ++bad;
        }
        if (xp && st.map.ctl != nullptr) { std::fprintf(stderr, "  state xpool still allocated the CLOCK map\n"); ++bad; }
        if (!xp && st.map.ctl == nullptr) { std::fprintf(stderr, "  state legacy lost the CLOCK map\n"); ++bad; }
        std::vector<int32_t> table((size_t) pages);
        ck(cudaMemcpy(table.data(), st.page_table, (size_t) pages * 4, cudaMemcpyDeviceToHost), "table readback");
        for (int64_t b = 0; b < pages; ++b) {
            const int32_t want = xp ? (b < slots ? (int32_t) b : -1) : -1;
            if (table[(size_t) b] != want) {
                std::fprintf(stderr, "  state page_table[%lld] = %d, want %d (xpool=%d)\n", (long long) b, table[(size_t) b], want, xp);
                ++bad;
                break;
            }
        }
        core::qsa_state_release(st);
        cudaFree(arena);
    }
    core::qsa_set_kv_resident(0);
    core::qsa_set_kv_int8(false);
    core::qsa_set_kv_xpool(false);
    std::printf("  state: %s\n", bad == 0 ? "ok" : "FAILED");
    return bad == 0;
}

}  // namespace

int main() {
    bool ok = true;
    ok = run_format(k::kKvInt8, "int8") && ok;
    ok = run_format(k::kKvQ4, "nvfp4") && ok;
    ok = run_format(k::kKvF16, "fp16") && ok;
    ok = run_state() && ok;
    if (!ok) { std::fprintf(stderr, "kv_xpool_parity: FAILED\n"); return 1; }
    std::printf("kv_xpool_parity: all checks passed\n");
    return 0;
}
