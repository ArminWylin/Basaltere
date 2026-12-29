// tests/models/qwen4exp/kernels/kv_stream_disk_parity.cpp - disk-backed INT8 KV streaming parity & failure tests (GPU).
//
// Compares disk-backed INT8 streaming (kv_stream_resolve_disk + KvDiskBacking) against a fully resident INT8 pool:
//   1. Sequential decode past ring wrap & VRAM eviction, attending 1..8 queries per batch: bitwise equal attention output,
//      map inversion invariants, zero overflow, non-zero disk reads & writes, un-flushed tail served from host ring.
//   2. Full verification window (n_q = 8 queries selecting >4096 distinct blocks) packed via flush_from_stage:
//      no dropped blocks, bitwise equal attention output, unpack roundtrip parity.
//   3. Prompt staging of the selected blocks: they equal the pool byte for byte, only the ones that are not resident and
//      the short gaps between them are read, the rest of the stage stays untouched, and a failed read is reported.
//   4. Failed disk read / out-of-range read error handling: latches error, sets wait_abort + doorbell->failed, and never
//      overwrites VRAM slots with zeroed/stale data.
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "basalt/models/qwen4exp/kernels/rope_scaling.hpp"
#include "basalt/models/qwen4exp/kernels/native_rope.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace k = basalt::kernels;

namespace {

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_stream_disk_parity: %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "cudaMalloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "cudaMemset");
    return p;
}

template <typename T>
void halloc_pair(size_t n, T** out_h, T** out_d) {
    void* h = nullptr;
    void* d = nullptr;
    ck(cudaHostAlloc(&h, n * sizeof(T) + 64, cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc");
    std::memset(h, 0, n * sizeof(T) + 64);
    ck(cudaHostGetDevicePointer(&d, h, 0), "cudaHostGetDevicePointer");
    *out_h = static_cast<T*>(h);
    *out_d = static_cast<T*>(d);
}

struct Int8Pools {
    k::KvHostPools dev{};
    int8_t* h_kq = nullptr;
    int8_t* h_vq = nullptr;
    uint16_t* h_ks = nullptr;
    uint16_t* h_vs = nullptr;
    bool is_host = false;

    void alloc(int64_t pages, const k::QsaShapes& s, bool host, int64_t ring_blocks = 0) {
        is_host = host;
        const size_t rows = (size_t) pages * (size_t) s.n_head_kv * (size_t) s.page_size;
        const size_t scale_elems = rows * (size_t) (s.head_dim / k::KV_Q8_GROUP);
        if (host) {
            halloc_pair<int8_t>(rows * (size_t) s.head_dim, &h_kq, &dev.k_q);
            halloc_pair<int8_t>(rows * (size_t) s.head_dim, &h_vq, &dev.v_q);
            halloc_pair<uint16_t>(scale_elems, &h_ks, &dev.k_scale);
            halloc_pair<uint16_t>(scale_elems, &h_vs, &dev.v_scale);
            dev.ring_blocks = ring_blocks;
        } else {
            dev.k_q = dalloc<int8_t>(rows * (size_t) s.head_dim);
            dev.v_q = dalloc<int8_t>(rows * (size_t) s.head_dim);
            dev.k_scale = dalloc<uint16_t>(scale_elems);
            dev.v_scale = dalloc<uint16_t>(scale_elems);
        }
    }

    void free_all() {
        if (is_host) {
            if (h_kq) cudaFreeHost(h_kq);
            if (h_vq) cudaFreeHost(h_vq);
            if (h_ks) cudaFreeHost(h_ks);
            if (h_vs) cudaFreeHost(h_vs);
        } else {
            if (dev.k_q) cudaFree(dev.k_q);
            if (dev.v_q) cudaFree(dev.v_q);
            if (dev.k_scale) cudaFree(dev.k_scale);
            if (dev.v_scale) cudaFree(dev.v_scale);
        }
        dev = k::KvHostPools{};
        h_kq = h_vq = nullptr;
        h_ks = h_vs = nullptr;
    }

    k::QsaAttnPools attn(const int32_t* table) const {
        k::QsaAttnPools a{};
        a.k_q = dev.k_q;
        a.v_q = dev.v_q;
        a.k_scale = dev.k_scale;
        a.v_scale = dev.v_scale;
        a.page_table = table;
        return a;
    }
};

k::KvStreamMap alloc_map(int64_t n_blocks, int64_t n_slots) {
    k::KvStreamMap m{};
    m.page_table = dalloc<int32_t>((size_t) n_blocks);
    m.slot_block = dalloc<int32_t>((size_t) n_slots);
    m.slot_stamp = dalloc<int32_t>((size_t) n_slots);
    m.slot_ref = dalloc<int32_t>((size_t) n_slots);
    m.miss_block = dalloc<int32_t>((size_t) n_slots);
    m.miss_slot = dalloc<int32_t>((size_t) n_slots);
    m.ctl = dalloc<int32_t>(k::kKvCtlInts);
    m.n_blocks = n_blocks;
    m.n_slots = n_slots;
    k::kv_stream_reset(m, nullptr);
    return m;
}

void free_map(k::KvStreamMap& m) {
    cudaFree(m.page_table);
    cudaFree(m.slot_block);
    cudaFree(m.slot_stamp);
    cudaFree(m.slot_ref);
    cudaFree(m.miss_block);
    cudaFree(m.miss_slot);
    cudaFree(m.ctl);
    m = k::KvStreamMap{};
}

std::vector<int32_t> selection(int64_t n_kv, int64_t width, std::mt19937& rng) {
    std::vector<int32_t> ids;
    if (n_kv <= width) {
        for (int64_t c = 0; c < n_kv; ++c) ids.push_back((int32_t) c);
        return ids;
    }
    const int64_t n_bid = n_kv / 4, tail = n_kv - n_bid * 4;
    std::set<int64_t> blocks;
    const int64_t want_full = (width - tail) / 4, part = (width - tail) % 4;
    std::uniform_int_distribution<int64_t> any(0, n_bid - 1), recent(std::max<int64_t>(0, n_bid - 2048), n_bid - 1);
    while ((int64_t) blocks.size() < want_full + (part ? 1 : 0)) blocks.insert(rng() % 2 ? recent(rng) : any(rng));
    int64_t partial_block = part ? *std::next(blocks.begin(), (long) (rng() % blocks.size())) : -1;
    for (int64_t b : blocks) {
        const int64_t take = b == partial_block ? part : 4;
        for (int64_t i = 0; i < take; ++i) ids.push_back((int32_t) (b * 4 + i));
    }
    for (int64_t c = n_bid * 4; c < n_kv; ++c) ids.push_back((int32_t) c);
    std::sort(ids.begin(), ids.end());
    return ids;
}

int test_decode_parity(const std::string& dir) {
    k::wait_abort_clear();
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t N = 28000, n_blocks = (N + 3) / 4, n_slots = 4608, ring_blocks = 512;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s), NQ = 8;
    const int64_t H = s.n_head_kv, D = s.head_dim, NH = s.n_head;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 1.f);

    Int8Pools ref, slots, host_ring;
    ref.alloc(n_blocks, s, false);
    slots.alloc(n_slots, s, false);
    host_ring.alloc(ring_blocks, s, true, ring_blocks);

    int32_t* ident = dalloc<int32_t>((size_t) n_blocks);
    {
        std::vector<int32_t> t((size_t) n_blocks);
        for (int64_t i = 0; i < n_blocks; ++i) t[(size_t) i] = (int32_t) i;
        ck(cudaMemcpy(ident, t.data(), (size_t) n_blocks * 4, cudaMemcpyHostToDevice), "ident");
    }
    k::KvStreamMap m = alloc_map(n_blocks, n_slots);

    k::KvDiskBacking disk;
    std::string err;
    if (!disk.init(dir, k::kKvInt8, 1, n_blocks, s, err, ring_blocks, k::kKvDiskMaxWindowBlocks) ||
        !disk.register_layer(0, host_ring.h_kq, host_ring.h_vq, host_ring.h_ks, host_ring.h_vs, err)) {
        std::fprintf(stderr, "disk init/register failed: %s\n", err.c_str());
        return 1;
    }

    float* kc = dalloc<float>((size_t) (H * D));
    float* vc = dalloc<float>((size_t) (H * D));
    int32_t* step = dalloc<int32_t>(k::kStepCount);
    int32_t* steps = dalloc<int32_t>((size_t) (NQ * k::kStepCount));
    int32_t* ids = dalloc<int32_t>((size_t) (NQ * cap));
    float* q = dalloc<float>((size_t) (NQ * NH * D));
    const uint64_t scr = k::qsa_decode_attn_scratch_floats(cap, s);
    float* scratch = dalloc<float>((size_t) (NQ * scr));
    float* out_ref = dalloc<float>((size_t) (NQ * NH * D));
    float* out_str = dalloc<float>((size_t) (NQ * NH * D));

    std::vector<float> hk((size_t) (H * D)), hv((size_t) (H * D)), hq((size_t) (NQ * NH * D));
    std::vector<float> a((size_t) (NQ * NH * D)), b2((size_t) (NQ * NH * D));
    std::vector<int32_t> pt((size_t) n_blocks), sb((size_t) n_slots);

    int batches = 0, bad = 0;
    for (int64_t pos = 0; pos < N; ++pos) {
        for (float& x : hk) x = nd(rng) * ((pos % 17 == 0) ? 25.f : 1.f);
        for (float& x : hv) x = nd(rng);
        const int32_t st[4] = {(int32_t) pos, (int32_t) (pos + 1), (int32_t) ((pos + 1) / 4), 0};
        ck(cudaMemcpy(kc, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice), "k");
        ck(cudaMemcpy(vc, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice), "v");
        ck(cudaMemcpy(step, st, sizeof(st), cudaMemcpyHostToDevice), "step");
        k::kv_append_q8_step(ref.dev.k_q, ref.dev.v_q, ref.dev.k_scale, ref.dev.v_scale, ident, step, kc, vc, s, nullptr,
                             nullptr);
        k::kv_append_q8_step(slots.dev.k_q, slots.dev.v_q, slots.dev.k_scale, slots.dev.v_scale, m.page_table, step, kc,
                             vc, s, nullptr, &host_ring.dev);

        // Flush completed blocks periodically while leaving the active tail + recent blocks in the RAM ring.
        const int64_t complete_blocks = (pos + 1) / 4;
        if (complete_blocks - disk.flushed_blocks(0) >= 64) {
            ck(cudaDeviceSynchronize(), "pre-flush sync");
            if (!disk.flush_committed(0, complete_blocks, err)) {
                std::fprintf(stderr, "flush_committed failed: %s\n", err.c_str());
                ++bad;
                break;
            }
        }

        if (pos % 131 != 130 && pos != N - 1) continue;

        const int n_q = 1 + (int) (rng() % NQ);
        std::vector<int32_t> hids((size_t) NQ * (size_t) cap, 0), hst((size_t) NQ * 4, 0);
        for (int t = 0; t < n_q; ++t) {
            const int64_t p = std::max<int64_t>(0, pos - (n_q - 1 - t)), n_kv = p + 1;
            const int64_t width = std::min<int64_t>(n_kv, cap);
            const std::vector<int32_t> sel = selection(n_kv, width, rng);
            std::copy(sel.begin(), sel.end(), hids.begin() + (size_t) t * (size_t) cap);
            hst[t * 4 + 0] = (int32_t) p;
            hst[t * 4 + 1] = (int32_t) n_kv;
            hst[t * 4 + 2] = (int32_t) (n_kv / 4);
            hst[t * 4 + 3] = (int32_t) width;
        }
        for (float& x : hq) x = nd(rng);
        ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "steps");
        ck(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "q");

        k::qsa_decode_attn_batch(q, ref.attn(ident), ids, steps, cap, s, scratch, out_ref, n_q, nullptr);
        k::kv_stream_resolve_disk(m, slots.attn(m.page_table), host_ring.dev, disk.dev_for_layer(0), 0, ids, steps,
                                  n_q, cap, s, nullptr);
        k::qsa_decode_attn_batch(q, slots.attn(m.page_table), ids, steps, cap, s, scratch, out_str, n_q, nullptr);
        ck(cudaDeviceSynchronize(), "batch sync");

        if (disk.has_error() || k::wait_abort_code() != 0) {
            std::fprintf(stderr, "unexpected disk error at pos %lld: %s (abort=%s)\n", (long long) pos,
                         disk.last_error().c_str(), k::wait_abort_text(k::wait_abort_code()).c_str());
            ++bad;
            break;
        }

        ck(cudaMemcpy(a.data(), out_ref, (size_t) n_q * (size_t) (NH * D) * 4, cudaMemcpyDeviceToHost), "a");
        ck(cudaMemcpy(b2.data(), out_str, (size_t) n_q * (size_t) (NH * D) * 4, cudaMemcpyDeviceToHost), "b2");
        if (std::memcmp(a.data(), b2.data(), (size_t) n_q * (size_t) (NH * D) * 4) != 0) {
            if (bad++ < 5) std::fprintf(stderr, "  decode parity mismatch at pos %lld (n_q=%d)\n", (long long) pos, n_q);
        }

        ck(cudaMemcpy(pt.data(), m.page_table, (size_t) n_blocks * 4, cudaMemcpyDeviceToHost), "pt");
        ck(cudaMemcpy(sb.data(), m.slot_block, (size_t) n_slots * 4, cudaMemcpyDeviceToHost), "sb");
        for (int64_t bk = 0; bk < n_blocks; ++bk) {
            if (pt[(size_t) bk] < -1 || pt[(size_t) bk] >= n_slots ||
                (pt[(size_t) bk] >= 0 && sb[(size_t) pt[(size_t) bk]] != bk)) {
                if (bad++ < 5) std::fprintf(stderr, "  map broken at block %lld\n", (long long) bk);
                break;
            }
        }
        ++batches;
    }

    const k::KvStreamCounters sc = k::kv_stream_counters(m);
    const k::KvDiskCounters dc = disk.counters();
    std::printf("  decode parity: %d batches, lookups=%llu misses=%llu, disk_reads=%llu disk_writes=%llu, "
                "bypasses_cache=%d, failures=%d\n",
                batches, (unsigned long long) sc.lookups, (unsigned long long) sc.misses,
                (unsigned long long) dc.disk_reads, (unsigned long long) dc.disk_writes, (int) disk.bypasses_cache(),
                bad);
    if (sc.overflow || sc.misses == 0 || dc.disk_reads == 0 || dc.disk_writes == 0) ++bad;

    disk.release();
    free_map(m);
    cudaFree(ident);
    cudaFree(kc);
    cudaFree(vc);
    cudaFree(step);
    cudaFree(steps);
    cudaFree(ids);
    cudaFree(q);
    cudaFree(scratch);
    cudaFree(out_ref);
    cudaFree(out_str);
    ref.free_all();
    slots.free_all();
    host_ring.free_all();
    return bad;
}

int test_verify_window_and_stage(const std::string& dir) {
    k::wait_abort_clear();
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t n_blocks = 8192, n_slots = 4608, ring_blocks = 256;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s), NQ = 8;
    const int64_t NH = s.n_head, D = s.head_dim;

    Int8Pools ref, slots, unpack_chk, host_ring;
    ref.alloc(n_blocks, s, false);
    slots.alloc(n_slots, s, false);
    unpack_chk.alloc(256, s, false);
    host_ring.alloc(ring_blocks, s, true, ring_blocks);

    // Fill `ref` with deterministic distinct block patterns so every block corruption or drop is immediately visible.
    const size_t code_bytes = (size_t) n_blocks * (size_t) s.n_head_kv * (size_t) s.page_size * (size_t) D;
    const size_t scale_elems = (size_t) n_blocks * (size_t) s.n_head_kv * (size_t) s.page_size * (size_t) (D / k::KV_Q8_GROUP);
    std::vector<int8_t> hk(code_bytes), hv(code_bytes);
    std::vector<uint16_t> hks(scale_elems), hvs(scale_elems);
    for (int64_t b = 0; b < n_blocks; ++b) {
        const size_t boff = (size_t) b * 2048;
        for (size_t i = 0; i < 2048; ++i) {
            hk[boff + i] = (int8_t) (((b * 7 + (int64_t) i) % 120) - 60);
            hv[boff + i] = (int8_t) (((b * 11 + (int64_t) i * 3) % 120) - 60);
        }
        const size_t soff = (size_t) b * 32;
        for (size_t i = 0; i < 32; ++i) {
            hks[soff + i] = 0x3C00;   // 1.0 in fp16
            hvs[soff + i] = 0x3800;   // 0.5 in fp16
        }
    }
    ck(cudaMemcpy(ref.dev.k_q, hk.data(), code_bytes, cudaMemcpyHostToDevice), "ref k");
    ck(cudaMemcpy(ref.dev.v_q, hv.data(), code_bytes, cudaMemcpyHostToDevice), "ref v");
    ck(cudaMemcpy(ref.dev.k_scale, hks.data(), scale_elems * 2, cudaMemcpyHostToDevice), "ref ks");
    ck(cudaMemcpy(ref.dev.v_scale, hvs.data(), scale_elems * 2, cudaMemcpyHostToDevice), "ref vs");

    k::KvDiskBacking disk;
    std::string err;
    if (!disk.init(dir, k::kKvInt8, 1, n_blocks, s, err, ring_blocks, k::kKvDiskMaxWindowBlocks) ||
        !disk.register_layer(0, host_ring.h_kq, host_ring.h_vq, host_ring.h_ks, host_ring.h_vs, err)) {
        std::fprintf(stderr, "verify disk init failed: %s\n", err.c_str());
        return 1;
    }

    int32_t* ident = dalloc<int32_t>((size_t) n_blocks);
    {
        std::vector<int32_t> t((size_t) n_blocks);
        for (int64_t i = 0; i < n_blocks; ++i) t[(size_t) i] = (int32_t) i;
        ck(cudaMemcpy(ident, t.data(), (size_t) n_blocks * 4, cudaMemcpyHostToDevice), "ident");
    }
    if (!disk.flush_from_stage(0, ref.attn(ident), 0, n_blocks, nullptr, err)) {
        std::fprintf(stderr, "flush_from_stage failed: %s\n", err.c_str());
        return 1;
    }

    // Verify unpack roundtrip from ref -> stage -> unpack_chk matches ref[0..256) byte-for-byte.
    k::kv_disk_pack_from_stage(ref.attn(ident), 0, 256, disk.dev_for_layer(0), nullptr);
    k::kv_disk_unpack_to_stage(unpack_chk.attn(ident), 0, 256, disk.dev_for_layer(0), nullptr);
    ck(cudaDeviceSynchronize(), "unpack sync");
    std::vector<int8_t> uk(256 * 2048);
    ck(cudaMemcpy(uk.data(), unpack_chk.dev.k_q, uk.size(), cudaMemcpyDeviceToHost), "unpack cmp");
    int bad = 0;
    if (std::memcmp(uk.data(), hk.data(), uk.size()) != 0) {
        std::fprintf(stderr, "  pack/unpack stage mismatch\n");
        ++bad;
    }

    // Build an 8-query verify window whose queries select >= 4096 DISTINCT blocks across [0, n_blocks).
    k::KvStreamMap m = alloc_map(n_blocks, n_slots);
    std::vector<int32_t> hids((size_t) NQ * (size_t) cap, 0), hst((size_t) NQ * 4, 0);
    std::set<int32_t> distinct_blocks;
    for (int t = 0; t < NQ; ++t) {
        const int64_t b_start = (int64_t) t * 512;
        int64_t idx = 0;
        for (int64_t b = 0; b < 512 && idx + 4 <= cap; ++b) {
            const int32_t bid = (int32_t) (b_start + b);
            distinct_blocks.insert(bid);
            for (int c = 0; c < 4; ++c) hids[(size_t) t * (size_t) cap + (size_t) idx++] = bid * 4 + c;
        }
        // Append up to 3 trailing cells from the next distinct block (total <= 513 blocks/query, ~4104 total).
        const int32_t extra_b = (int32_t) (4096 + t);
        distinct_blocks.insert(extra_b);
        for (int c = 0; c < 3 && idx < cap; ++c) hids[(size_t) t * (size_t) cap + (size_t) idx++] = extra_b * 4 + c;
        const int32_t p = extra_b * 4 + 2;
        hst[t * 4 + 0] = p;
        hst[t * 4 + 1] = p + 1;
        hst[t * 4 + 2] = (p + 1) / 4;
        hst[t * 4 + 3] = (int32_t) idx;
    }

    int32_t* ids = dalloc<int32_t>(hids.size());
    int32_t* steps = dalloc<int32_t>(hst.size());
    float* q = dalloc<float>((size_t) (NQ * NH * D));
    const uint64_t scr = k::qsa_decode_attn_scratch_floats(cap, s);
    float* scratch = dalloc<float>((size_t) (NQ * scr));
    float* out_ref = dalloc<float>((size_t) (NQ * NH * D));
    float* out_str = dalloc<float>((size_t) (NQ * NH * D));
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hq((size_t) (NQ * NH * D)), a((size_t) (NQ * NH * D)), b2((size_t) (NQ * NH * D));
    for (float& x : hq) x = nd(rng);
    ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
    ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "steps");
    ck(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "q");

    k::qsa_decode_attn_batch(q, ref.attn(ident), ids, steps, cap, s, scratch, out_ref, NQ, nullptr);
    k::kv_stream_resolve_disk(m, slots.attn(m.page_table), host_ring.dev, disk.dev_for_layer(0), 0, ids, steps, NQ,
                              cap, s, nullptr);
    k::qsa_decode_attn_batch(q, slots.attn(m.page_table), ids, steps, cap, s, scratch, out_str, NQ, nullptr);
    ck(cudaDeviceSynchronize(), "verify window sync");

    ck(cudaMemcpy(a.data(), out_ref, a.size() * 4, cudaMemcpyDeviceToHost), "a");
    ck(cudaMemcpy(b2.data(), out_str, b2.size() * 4, cudaMemcpyDeviceToHost), "b2");
    if (std::memcmp(a.data(), b2.data(), a.size() * 4) != 0) {
        std::fprintf(stderr, "  8-query 4104-block window attention DIFFERS!\n");
        ++bad;
    }

    const k::KvStreamCounters sc = k::kv_stream_counters(m);
    const k::KvDiskCounters dc = disk.counters();
    std::printf("  verify window (8q, %zu distinct blocks): misses=%llu disk_reads=%llu overflow=%d\n",
                distinct_blocks.size(), (unsigned long long) sc.misses, (unsigned long long) dc.disk_reads,
                (int) sc.overflow);
    if (sc.overflow || dc.disk_reads != distinct_blocks.size() || disk.has_error() || k::wait_abort_code() != 0) ++bad;

    disk.release();
    free_map(m);
    cudaFree(ident);
    cudaFree(ids);
    cudaFree(steps);
    cudaFree(q);
    cudaFree(scratch);
    cudaFree(out_ref);
    cudaFree(out_str);
    ref.free_all();
    slots.free_all();
    unpack_chk.free_all();
    host_ring.free_all();
    return bad;
}

int test_stage_selected(const std::string& dir) {
    k::wait_abort_clear();
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t n_blocks = 4099, past_blocks = 4001, n_slots = 1024, ring_blocks = 64, staging = 1024, rows = 24;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    const size_t code = 2048, scale = 64;   // bytes of one block's K (or V) codes and scales
    std::mt19937 rng(7);

    Int8Pools ref, slots, stage, host_ring;
    ref.alloc(n_blocks, s, false);
    slots.alloc(n_slots, s, false);
    stage.alloc(n_blocks, s, false);
    host_ring.alloc(ring_blocks, s, true, ring_blocks);
    std::vector<std::vector<uint8_t>> want(4);
    void* const ref_planes[4] = {ref.dev.k_q, ref.dev.v_q, ref.dev.k_scale, ref.dev.v_scale};
    void* const stage_planes[4] = {stage.dev.k_q, stage.dev.v_q, stage.dev.k_scale, stage.dev.v_scale};
    const size_t len[4] = {code, code, scale, scale};
    for (int a = 0; a < 4; ++a) {
        want[a].resize((size_t) n_blocks * len[a]);
        for (uint8_t& b : want[a]) b = (uint8_t) rng();
        ck(cudaMemcpy(ref_planes[a], want[a].data(), want[a].size(), cudaMemcpyHostToDevice), "ref plane");
    }

    k::KvDiskBacking disk;
    std::string err;
    int32_t* ident = dalloc<int32_t>((size_t) n_blocks);
    std::vector<int32_t> t((size_t) n_blocks);
    for (int64_t i = 0; i < n_blocks; ++i) t[(size_t) i] = (int32_t) i;
    ck(cudaMemcpy(ident, t.data(), t.size() * 4, cudaMemcpyHostToDevice), "ident");
    if (!disk.init(dir, k::kKvInt8, 1, n_blocks, s, err, ring_blocks, staging) ||
        !disk.register_layer(0, host_ring.h_kq, host_ring.h_vq, host_ring.h_ks, host_ring.h_vs, err) ||
        !disk.flush_from_stage(0, ref.attn(ident), 0, n_blocks, nullptr, err)) {
        std::fprintf(stderr, "stage_selected setup failed: %s\n", err.c_str());
        return 1;
    }

    // each row selects from its own context length, the longest past the staged range
    std::vector<int32_t> hids((size_t) (rows * cap), -1), hst((size_t) (rows * k::kStepCount), 0);
    std::set<int32_t> selected;
    for (int64_t r = 0; r < rows; ++r) {
        const std::vector<int32_t> sel = selection(r + 1 == rows ? n_blocks * 4 : 9000 + r * 300, cap - 3, rng);
        std::copy(sel.begin(), sel.end(), hids.begin() + r * cap);
        hst[(size_t) (r * k::kStepCount + k::kStepWidth)] = (int32_t) sel.size();
        for (int32_t c : sel)
            if (c / 4 < past_blocks) selected.insert(c / 4);
    }
    int32_t* ids = dalloc<int32_t>(hids.size());
    int32_t* steps = dalloc<int32_t>(hst.size());
    uint32_t* mask = dalloc<uint32_t>((size_t) ((past_blocks + 31) / 32));
    ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
    ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "steps");

    // the first row's blocks become resident
    k::KvStreamMap m = alloc_map(n_blocks, n_slots);
    k::kv_stream_resolve_disk(m, slots.attn(m.page_table), host_ring.dev, disk.dev_for_layer(0), 0, ids, steps, 1, cap, s,
                              nullptr);
    ck(cudaDeviceSynchronize(), "resident sync");
    std::vector<int32_t> table((size_t) n_blocks);
    ck(cudaMemcpy(table.data(), m.page_table, table.size() * 4, cudaMemcpyDeviceToHost), "table");
    size_t resident = 0;
    for (int32_t b : selected) resident += table[(size_t) b] >= 0;

    int bad = 0;
    auto run = [&](bool with_resident) {
        // what has to come from disk: the selected blocks that are not resident, and the short gaps between them
        std::set<int32_t> from_disk;
        int32_t last = -1;
        for (int32_t b : selected) {
            if (with_resident && table[(size_t) b] >= 0) continue;
            if (last >= 0 && b - last - 1 <= k::kKvDiskMaxGapBlocks)
                for (int32_t g = last + 1; g < b; ++g) from_disk.insert(g);
            from_disk.insert(b);
            last = b;
        }
        const size_t want_reads = from_disk.size();
        for (int a = 0; a < 4; ++a) ck(cudaMemset(stage_planes[a], 0x5A, want[a].size()), "stage sentinel");
        disk.reset_counters();
        if (!disk.stage_selected(0, stage.attn(ident), slots.attn(with_resident ? m.page_table : nullptr), past_blocks,
                                 rows, cap, ids, steps, mask, nullptr, err)) {
            std::fprintf(stderr, "  stage_selected failed: %s\n", err.c_str());
            ++bad;
            return;
        }
        size_t wrong = 0, touched = 0;
        for (int a = 0; a < 4; ++a) {
            std::vector<uint8_t> got(want[a].size());
            ck(cudaMemcpy(got.data(), stage_planes[a], got.size(), cudaMemcpyDeviceToHost), "stage read");
            for (int64_t b = 0; b < n_blocks; ++b) {
                const uint8_t* g = got.data() + (size_t) b * len[a];
                if (selected.count((int32_t) b) || from_disk.count((int32_t) b)) wrong += std::memcmp(g, want[a].data() + (size_t) b * len[a], len[a]) != 0;
                else touched += std::any_of(g, g + len[a], [](uint8_t v) { return v != 0x5A; });
            }
        }
        const uint64_t reads = disk.counters().disk_reads;
        std::printf("  stage selected (%zu of %lld blocks, resident %s): disk_reads=%llu (want %zu) wrong=%zu touched=%zu\n",
                    selected.size(), (long long) past_blocks, with_resident ? "used" : "off", (unsigned long long) reads,
                    want_reads, wrong, touched);
        if (wrong != 0 || touched != 0 || reads != want_reads) ++bad;
    };
    if (resident == 0 || selected.size() <= (size_t) staging || selected.size() == (size_t) past_blocks) ++bad;
    run(false);
    run(true);

    // more blocks than are on disk, then a read past the end of the file
    if (disk.stage_selected(0, stage.attn(ident), slots.attn(nullptr), n_blocks + 1, rows, cap, ids, steps, mask, nullptr, err))
        ++bad;
    if (!disk.truncate_backing_for_test(4096, err)) ++bad;
    err.clear();
    const bool failed = !disk.stage_selected(0, stage.attn(ident), slots.attn(nullptr), past_blocks, rows, cap, ids, steps,
                                             mask, nullptr, err);
    std::printf("  stage selected, truncated file: %s (%s)\n", failed ? "reported" : "NOT REPORTED", err.c_str());
    if (!failed || err.empty() || !disk.has_error()) ++bad;
    // the failure stays: a selection that needs no disk read is refused too
    const std::vector<int32_t> all_resident((size_t) n_blocks, 0);
    ck(cudaMemcpy(m.page_table, all_resident.data(), all_resident.size() * 4, cudaMemcpyHostToDevice), "table");
    if (disk.stage_selected(0, stage.attn(ident), slots.attn(m.page_table), past_blocks, rows, cap, ids, steps, mask, nullptr,
                            err)) {
        std::fprintf(stderr, "  stage_selected ran after a failed request\n");
        ++bad;
    }

    disk.release();
    free_map(m);
    for (void* p : {(void*) ident, (void*) ids, (void*) steps, (void*) mask}) cudaFree(p);
    ref.free_all();
    slots.free_all();
    stage.free_all();
    host_ring.free_all();
    return bad;
}

int test_scratch_file_safety(const std::string& dir) {
    const k::QsaShapes s = k::qsa_real_shapes();
    std::string err;
    int bad = 0;

    // 1. Collision: pre-create the exact path KvDiskBacking::init will construct; init must fail without
    //    overwriting or deleting the existing file.
    {
        k::KvDiskBacking d;
        char name_buf[128];
        std::snprintf(name_buf, sizeof(name_buf), "kv_disk_%lld_%llx.bin",
                      (long long) basalt::platform::process_id(),
                      (unsigned long long) reinterpret_cast<uintptr_t>(&d));
        const std::string collide_path = dir + "/" + name_buf;
        basalt::platform::remove_file(collide_path);

        void* raw = basalt::platform::DirectFile::alloc_aligned(k::kKvDiskPageBytes);
        std::memset(raw, 0xA5, k::kKvDiskPageBytes);
        basalt::platform::DirectFile pre;
        if (!pre.create_rw(collide_path, err, 1) || !pre.write_all(0, raw, k::kKvDiskPageBytes, err)) {
            std::fprintf(stderr, "collision pre-create failed: %s\n", err.c_str());
            basalt::platform::DirectFile::free_aligned(raw);
            return 1;
        }
        pre.close();

        err.clear();
        const bool ok = d.init(dir, k::kKvInt8, 1, 16, s, err, 8, 8);
        std::memset(raw, 0, k::kKvDiskPageBytes);
        basalt::platform::DirectFile chk;
        const bool survived = chk.open(collide_path, err, 1) && chk.read_all(0, raw, k::kKvDiskPageBytes, err);
        bool intact = survived;
        for (size_t i = 0; intact && i < k::kKvDiskPageBytes; ++i)
            intact = static_cast<uint8_t*>(raw)[i] == 0xA5;
        chk.close();
        basalt::platform::DirectFile::free_aligned(raw);
        basalt::platform::remove_file(collide_path);

        std::printf("  scratch collision: init_failed=%d survived=%d intact=%d\n", (int) !ok, (int) survived, (int) intact);
        if (ok || !intact) bad = 1;
    }

    // 2. Post-create allocation failure: init creates the exclusive file, fails cudaHostAlloc, and leaves no file.
    {
        k::KvDiskBacking d;
        char name_buf[128];
        std::snprintf(name_buf, sizeof(name_buf), "kv_disk_%lld_%llx.bin",
                      (long long) basalt::platform::process_id(),
                      (unsigned long long) reinterpret_cast<uintptr_t>(&d));
        const std::string fail_path = dir + "/" + name_buf;
        basalt::platform::remove_file(fail_path);

        err.clear();
        const bool ok = d.init(dir, k::kKvInt8, 1, 16, s, err, 8, 1ll << 40);
        (void) cudaGetLastError();   // clear the intentional cudaHostAlloc OOM before subsequent GPU tests
        bool gone = false;
        for (int i = 0; i < 50 && !gone; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            basalt::platform::DirectFile probe;
            gone = !probe.open(fail_path, err, 1);
        }
        basalt::platform::remove_file(fail_path);

        std::printf("  scratch failed-init cleanup: init_failed=%d gone=%d\n", (int) !ok, (int) gone);
        if (ok || !gone) bad = 1;
    }

    // 3. Replacement file survives release: on POSIX (where exclusive create unlinks on open), create a new
    //    marker file at the vacated path while the backing store is still open and confirm release() leaves it
    //    intact. On Windows (FILE_FLAG_DELETE_ON_CLOSE), confirm the open entry is removed on release().
    {
        k::KvDiskBacking d;
        err.clear();
        if (!d.init(dir, k::kKvInt8, 1, 16, s, err, 8, 8)) {
            std::fprintf(stderr, "replacement test init failed: %s\n", err.c_str());
            return 1;
        }
        const std::string saved_path = d.file_path();
        const size_t slash = saved_path.find_last_of("/\\");
        const std::string saved_name = slash == std::string::npos ? saved_path : saved_path.substr(slash + 1);
        auto in_dir = [&]() {
            std::vector<basalt::platform::DirFile> files;
            basalt::platform::list_files(dir, files);
            for (const auto& f : files)
                if (f.name == saved_name) return true;
            return false;
        };

        if (!in_dir()) {
            void* raw = basalt::platform::DirectFile::alloc_aligned(k::kKvDiskPageBytes);
            std::memset(raw, 0xC3, k::kKvDiskPageBytes);
            basalt::platform::DirectFile marker;
            const bool created = marker.create_rw(saved_path, err, 1) &&
                                 marker.write_all(0, raw, k::kKvDiskPageBytes, err);
            marker.close();
            d.release();

            std::memset(raw, 0, k::kKvDiskPageBytes);
            basalt::platform::DirectFile chk;
            const bool survived = created && chk.open(saved_path, err, 1) &&
                                  chk.read_all(0, raw, k::kKvDiskPageBytes, err);
            bool intact = survived;
            for (size_t i = 0; intact && i < k::kKvDiskPageBytes; ++i)
                intact = static_cast<uint8_t*>(raw)[i] == 0xC3;
            chk.close();
            basalt::platform::DirectFile::free_aligned(raw);
            basalt::platform::remove_file(saved_path);

            std::printf("  scratch replacement survives release (unlinked on open): created=%d survived=%d intact=%d\n",
                        (int) created, (int) survived, (int) intact);
            if (!intact) bad = 1;
        } else {
            d.release();
            bool gone = false;
            for (int i = 0; i < 50 && !gone; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                gone = !in_dir();
            }
            std::printf("  scratch release removes delete-on-close file: gone=%d\n", (int) gone);
            if (!gone) bad = 1;
        }
    }
    return bad;
}

int test_failed_read_aborts(const std::string& dir) {
    k::wait_abort_clear();
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t n_blocks = 2048, n_slots = 1024, ring_blocks = 64;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);

    Int8Pools stage, slots, host_ring;
    stage.alloc(4, s, false);
    slots.alloc(n_slots, s, false);
    host_ring.alloc(ring_blocks, s, true, ring_blocks);

    // Fill slots K codes with 0x5A sentinel so we verify failed disk reads never leave zeroed data over sentinel or continue.
    ck(cudaMemset(slots.dev.k_q, 0x5A, (size_t) n_slots * 2048), "sentinel");

    k::KvDiskBacking disk;
    std::string err;
    if (!disk.init(dir, k::kKvInt8, 1, n_blocks, s, err, ring_blocks, 1024) ||
        !disk.register_layer(0, host_ring.h_kq, host_ring.h_vq, host_ring.h_ks, host_ring.h_vs, err)) {
        std::fprintf(stderr, "fail test init failed: %s\n", err.c_str());
        return 1;
    }

    const k::KvDiskBytes plan = k::kv_disk_bytes(s, k::kKvInt8, 1, n_blocks, 1024);
    const k::KvDiskBytes actual = disk.actual_bytes();
    if (actual.pinned != plan.pinned || actual.pageable != plan.pageable || actual.vram != plan.vram) {
        std::fprintf(stderr, "kv_disk_bytes mismatch: plan=(%llu,%llu,%llu) actual=(%llu,%llu,%llu)\n",
                     (unsigned long long) plan.pinned, (unsigned long long) plan.pageable,
                     (unsigned long long) plan.vram, (unsigned long long) actual.pinned,
                     (unsigned long long) actual.pageable, (unsigned long long) actual.vram);
        return 1;
    }

    int32_t* ident = dalloc<int32_t>(4);
    const int32_t id_h[4] = {0, 1, 2, 3};
    ck(cudaMemcpy(ident, id_h, sizeof(id_h), cudaMemcpyHostToDevice), "id");
    // Flush blocks [0, 4) honestly, then truncate the open backing handle below block 1's offset.
    // flushed_blocks remains 4 on both host and GPU, so blocks 1..3 pass the range check and their real
    // DirectFile reads fail short at EOF.
    if (!disk.flush_from_stage(0, stage.attn(ident), 0, 4, nullptr, err)) {
        std::fprintf(stderr, "fail test flush failed: %s\n", err.c_str());
        return 1;
    }
    if (!disk.truncate_backing_for_test(4096, err)) {
        std::fprintf(stderr, "fail test truncate failed: %s\n", err.c_str());
        return 1;
    }

    k::KvStreamMap m = alloc_map(n_blocks, n_slots);
    std::vector<int32_t> hids((size_t) cap, 0);
    for (int i = 0; i < 16; ++i) hids[(size_t) i] = i;   // cells 0..15 -> flushed blocks 0..3 (1..3 are past truncated EOF)
    const int32_t hst[4] = {15, 16, 4, 16};
    int32_t* ids = dalloc<int32_t>((size_t) cap);
    int32_t* steps = dalloc<int32_t>(4);
    ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
    ck(cudaMemcpy(steps, hst, sizeof(hst), cudaMemcpyHostToDevice), "steps");

    k::kv_stream_resolve_disk(m, slots.attn(m.page_table), host_ring.dev, disk.dev_for_layer(0), 0, ids, steps, 1, cap, s, nullptr);
    ck(cudaDeviceSynchronize(), "fail resolve sync");

    const std::string last_err = disk.last_error();
    const bool short_read = last_err.find("short or failed disk read") != std::string::npos;
    const bool no_reads_counted = disk.counters().disk_reads == 0;
    const bool detected = disk.has_error() && k::wait_abort_code() != 0 && short_read && no_reads_counted;
    std::vector<uint8_t> check_slots((size_t) n_slots * 2048);
    ck(cudaMemcpy(check_slots.data(), slots.dev.k_q, check_slots.size(), cudaMemcpyDeviceToHost), "check sentinel");
    bool untouched = true;
    for (uint8_t b : check_slots) {
        if (b != 0x5A) {
            untouched = false;
            break;
        }
    }
    std::printf("  failed read detection: has_error=%d abort_word=%s short_read=%d reads=%llu sentinel_untouched=%d (%s)\n",
                (int) disk.has_error(), k::wait_abort_code() ? "set" : "clear", (int) short_read,
                (unsigned long long) disk.counters().disk_reads, (int) untouched, last_err.c_str());

    int bad = (detected && untouched) ? 0 : 1;
    k::wait_abort_clear();
    disk.release();
    free_map(m);
    cudaFree(ident);
    cudaFree(ids);
    cudaFree(steps);
    stage.free_all();
    slots.free_all();
    host_ring.free_all();
    return bad;
}

int test_failed_mixed_ring_and_disk_reuse(const std::string& dir) {
    k::wait_abort_clear();
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t n_blocks = 256, disk_blocks = 128, ring_blocks = 256, n_slots = 1024, staging_blocks = 1024;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    const int64_t half_codes = s.n_head_kv * s.page_size * s.head_dim;           // 2048
    const int64_t half_scales = s.n_head_kv * s.page_size * (s.head_dim / 64);   // 32

    Int8Pools stage, slots, host_ring;
    stage.alloc(disk_blocks, s, false);
    slots.alloc(n_slots, s, false);
    host_ring.alloc(ring_blocks, s, true, ring_blocks);

    std::vector<int8_t> hk((size_t) (n_blocks * half_codes)), hv((size_t) (n_blocks * half_codes));
    std::vector<uint16_t> hks((size_t) (n_blocks * half_scales)), hvs((size_t) (n_blocks * half_scales));
    for (int64_t b = 0; b < n_blocks; ++b) {
        for (int64_t i = 0; i < half_codes; ++i) {
            int8_t kc = (int8_t) (((b * 13 + i * 5) % 241) - 120);
            int8_t vc = (int8_t) (((b * 17 + i * 3 + 7) % 241) - 120);
            if ((uint8_t) kc == 0x5Au) kc = 0x5B;
            if ((uint8_t) vc == 0x5Au) vc = 0x5B;
            hk[(size_t) (b * half_codes + i)] = kc;
            hv[(size_t) (b * half_codes + i)] = vc;
        }
        for (int64_t i = 0; i < half_scales; ++i) {
            hks[(size_t) (b * half_scales + i)] = (uint16_t) (0x3800u + ((b * 7 + i) & 0x03FFu));
            hvs[(size_t) (b * half_scales + i)] = (uint16_t) (0x3400u + ((b * 11 + i * 3) & 0x03FFu));
        }
    }
    ck(cudaMemcpy(stage.dev.k_q, hk.data(), (size_t) (disk_blocks * half_codes), cudaMemcpyHostToDevice), "mix st k");
    ck(cudaMemcpy(stage.dev.v_q, hv.data(), (size_t) (disk_blocks * half_codes), cudaMemcpyHostToDevice), "mix st v");
    ck(cudaMemcpy(stage.dev.k_scale, hks.data(), (size_t) (disk_blocks * half_scales * 2), cudaMemcpyHostToDevice), "mix st ks");
    ck(cudaMemcpy(stage.dev.v_scale, hvs.data(), (size_t) (disk_blocks * half_scales * 2), cudaMemcpyHostToDevice), "mix st vs");
    for (int64_t b = disk_blocks; b < n_blocks; ++b) {
        std::memcpy(host_ring.h_kq + (size_t) (b * half_codes), hk.data() + (size_t) (b * half_codes), (size_t) half_codes);
        std::memcpy(host_ring.h_vq + (size_t) (b * half_codes), hv.data() + (size_t) (b * half_codes), (size_t) half_codes);
        std::memcpy(host_ring.h_ks + (size_t) (b * half_scales), hks.data() + (size_t) (b * half_scales), (size_t) (half_scales * 2));
        std::memcpy(host_ring.h_vs + (size_t) (b * half_scales), hvs.data() + (size_t) (b * half_scales), (size_t) (half_scales * 2));
    }

    int32_t* ident = dalloc<int32_t>((size_t) disk_blocks);
    std::vector<int32_t> idh((size_t) disk_blocks);
    for (int64_t i = 0; i < disk_blocks; ++i) idh[(size_t) i] = (int32_t) i;
    ck(cudaMemcpy(ident, idh.data(), idh.size() * 4, cudaMemcpyHostToDevice), "mix ident");

    // 64 disk misses [0, 64) + 128 ring hits [128, 256) (> 96 CTAs so every block enters the ring-copy loop).
    std::vector<int32_t> hids((size_t) cap, 0);
    int64_t n_sel = 0;
    for (int64_t b = 0; b < 64; ++b)
        for (int c = 0; c < 4; ++c) hids[(size_t) n_sel++] = (int32_t) (b * 4 + c);
    for (int64_t b = disk_blocks; b < n_blocks; ++b)
        for (int c = 0; c < 4; ++c) hids[(size_t) n_sel++] = (int32_t) (b * 4 + c);
    const int32_t hst[4] = {(int32_t) (255 * 4 + 3), (int32_t) (256 * 4), (int32_t) n_blocks, (int32_t) n_sel};

    int32_t *ids = dalloc<int32_t>((size_t) cap), *steps = dalloc<int32_t>(4);
    ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "mix ids");
    ck(cudaMemcpy(steps, hst, sizeof(hst), cudaMemcpyHostToDevice), "mix steps");

    k::KvDiskBacking disk;
    std::string err;
    if (!disk.init(dir, k::kKvInt8, 1, n_blocks, s, err, ring_blocks, staging_blocks) ||
        !disk.register_layer(0, host_ring.h_kq, host_ring.h_vq, host_ring.h_ks, host_ring.h_vs, err)) {
        std::fprintf(stderr, "  mixed fail test init failed: %s\n", err.c_str());
        return 1;
    }

    k::KvStreamMap m = alloc_map(n_blocks, n_slots);
    std::vector<int32_t> pt((size_t) n_blocks);
    std::vector<int8_t> sk((size_t) (n_slots * half_codes)), sv((size_t) (n_slots * half_codes));
    std::vector<uint16_t> sks((size_t) (n_slots * half_scales)), svs((size_t) (n_slots * half_scales));

    auto pull_slots = [&]() {
        ck(cudaMemcpy(pt.data(), m.page_table, pt.size() * 4, cudaMemcpyDeviceToHost), "mix pt");
        ck(cudaMemcpy(sk.data(), slots.dev.k_q, sk.size(), cudaMemcpyDeviceToHost), "mix sk");
        ck(cudaMemcpy(sv.data(), slots.dev.v_q, sv.size(), cudaMemcpyDeviceToHost), "mix sv");
        ck(cudaMemcpy(sks.data(), slots.dev.k_scale, sks.size() * 2, cudaMemcpyDeviceToHost), "mix sks");
        ck(cudaMemcpy(svs.data(), slots.dev.v_scale, svs.size() * 2, cudaMemcpyDeviceToHost), "mix svs");
    };
    auto check_slot_exact = [&](int64_t b) -> bool {
        const int32_t sl = pt[(size_t) b];
        if (sl < 0 || sl >= n_slots) return false;
        return std::memcmp(sk.data() + (size_t) sl * (size_t) half_codes, hk.data() + (size_t) b * (size_t) half_codes, (size_t) half_codes) == 0 &&
               std::memcmp(sv.data() + (size_t) sl * (size_t) half_codes, hv.data() + (size_t) b * (size_t) half_codes, (size_t) half_codes) == 0 &&
               std::memcmp(sks.data() + (size_t) sl * (size_t) half_scales, hks.data() + (size_t) b * (size_t) half_scales, (size_t) half_scales * 2) == 0 &&
               std::memcmp(svs.data() + (size_t) sl * (size_t) half_scales, hvs.data() + (size_t) b * (size_t) half_scales, (size_t) half_scales * 2) == 0;
    };
    auto check_slot_sentinel = [&](int64_t b) -> bool {
        const int32_t sl = pt[(size_t) b];
        if (sl < 0 || sl >= n_slots) return false;
        const uint8_t* p = reinterpret_cast<const uint8_t*>(sk.data() + (size_t) sl * (size_t) half_codes);
        for (int64_t i = 0; i < half_codes; ++i)
            if (p[i] != 0x5Au) return false;
        return true;
    };

    int bad = 0;
    for (int cycle = 0; cycle < 5 && bad == 0; ++cycle) {
        // 1. Injected mixed failure: 128 ring hits + 64 failing disk misses.
        k::wait_abort_clear();
        disk.reset_state();
        disk.reset_counters();
        k::kv_stream_reset(m, nullptr);
        ck(cudaMemset(slots.dev.k_q, 0x5A, sk.size()), "mix sentinel 1");
        if (!disk.flush_from_stage(0, stage.attn(ident), 0, disk_blocks, nullptr, err) ||
            !disk.truncate_backing_for_test(4096, err)) {
            std::fprintf(stderr, "  mixed cycle %d flush/truncate failed: %s\n", cycle, err.c_str());
            bad = 1;
            break;
        }
        disk.reset_counters();
        k::kv_stream_resolve_disk(m, slots.attn(m.page_table), host_ring.dev, disk.dev_for_layer(0), 0, ids, steps, 1, cap, s, nullptr);
        ck(cudaDeviceSynchronize(), "mix fail sync");
        pull_slots();
        const bool short_read = disk.last_error().find("short or failed disk read") != std::string::npos;
        bool step1_ok = disk.has_error() && k::wait_abort_code() != 0 && short_read && disk.counters().disk_reads == 0;
        for (int64_t b = 0; b < 64 && step1_ok; ++b) step1_ok = check_slot_sentinel(b);
        for (int64_t b = disk_blocks; b < n_blocks && step1_ok; ++b) step1_ok = check_slot_exact(b);
        if (!step1_ok) {
            std::fprintf(stderr, "  mixed cycle %d step 1 (injected failure) FAILED (err=%d abort=%d short=%d reads=%llu)\n",
                         cycle, (int) disk.has_error(), (int) (k::wait_abort_code() != 0), (int) short_read,
                         (unsigned long long) disk.counters().disk_reads);
            bad = 1;
            break;
        }

        // 2. Latched-error abort (prep_failed == 1): neither ring nor staging copied.
        k::wait_abort_clear();
        k::kv_stream_reset(m, nullptr);
        ck(cudaMemset(slots.dev.k_q, 0x5A, sk.size()), "mix sentinel 2");
        k::kv_stream_resolve_disk(m, slots.attn(m.page_table), host_ring.dev, disk.dev_for_layer(0), 0, ids, steps, 1, cap, s, nullptr);
        ck(cudaDeviceSynchronize(), "mix latched sync");
        ck(cudaMemcpy(sk.data(), slots.dev.k_q, sk.size(), cudaMemcpyDeviceToHost), "mix sk 2");
        bool step2_ok = disk.has_error() && k::wait_abort_code() != 0;
        for (int8_t v : sk) {
            if ((uint8_t) v != 0x5Au) {
                step2_ok = false;
                break;
            }
        }
        if (!step2_ok) {
            std::fprintf(stderr, "  mixed cycle %d step 2 (latched abort) FAILED\n", cycle);
            bad = 1;
            break;
        }

        // 3. Clean reuse after abort.
        k::wait_abort_clear();
        disk.reset_state();
        disk.reset_counters();
        k::kv_stream_reset(m, nullptr);
        ck(cudaMemset(slots.dev.k_q, 0x5A, sk.size()), "mix sentinel 3");
        bool step3_ok = !disk.has_error() && disk.last_error().empty() && disk.flushed_blocks(0) == 0 &&
                        k::wait_abort_code() == 0;
        if (step3_ok && !disk.flush_from_stage(0, stage.attn(ident), 0, disk_blocks, nullptr, err)) {
            std::fprintf(stderr, "  mixed cycle %d re-flush failed: %s\n", cycle, err.c_str());
            step3_ok = false;
        }
        if (step3_ok) {
            k::kv_stream_resolve_disk(m, slots.attn(m.page_table), host_ring.dev, disk.dev_for_layer(0), 0, ids, steps, 1, cap, s, nullptr);
            ck(cudaDeviceSynchronize(), "mix reuse sync");
            pull_slots();
            step3_ok = !disk.has_error() && k::wait_abort_code() == 0 && disk.counters().disk_reads == 64;
            for (int64_t b = 0; b < 64 && step3_ok; ++b) step3_ok = check_slot_exact(b);
            for (int64_t b = disk_blocks; b < n_blocks && step3_ok; ++b) step3_ok = check_slot_exact(b);
        }
        if (!step3_ok) {
            std::fprintf(stderr, "  mixed cycle %d step 3 (clean reuse) FAILED (err=%d abort=%d reads=%llu)\n",
                         cycle, (int) disk.has_error(), (int) (k::wait_abort_code() != 0),
                         (unsigned long long) disk.counters().disk_reads);
            bad = 1;
            break;
        }
    }
    std::printf("  mixed ring+disk failure/abort/reuse (5 cycles): %s\n", bad == 0 ? "PASS" : "FAIL");

    k::wait_abort_clear();
    disk.release();
    free_map(m);
    cudaFree(ident);
    cudaFree(ids);
    cudaFree(steps);
    stage.free_all();
    slots.free_all();
    host_ring.free_all();
    return bad;
}

// ---------------------------------------------------------------------------------------------------------------
// NVFP4 (--kv nvfp4 --kv-disk DIR): the disk page is one 4096-byte sector holding the packed blocks (1152 B of K,
// 1152 B of V, 1792 B of padding; the scales are inline, so there are no scale tables in RAM).
// ---------------------------------------------------------------------------------------------------------------

struct Nvfp4Pools {
    k::KvHostPools dev{};
    uint8_t* h_k4 = nullptr;
    uint8_t* h_v4 = nullptr;
    bool is_host = false;
    int64_t half_bytes = 0;

    void alloc(int64_t blocks, const k::QsaShapes& s, bool host, int64_t ring_blocks = 0) {
        is_host = host;
        const int64_t per_block = (int64_t) s.n_head_kv * s.page_size * (int64_t) k::kv_q4_bytes_per_head((int) s.head_dim);
        half_bytes = blocks * per_block;
        if (host) {
            halloc_pair<uint8_t>((size_t) half_bytes, &h_k4, &dev.k_q4);
            halloc_pair<uint8_t>((size_t) half_bytes, &h_v4, &dev.v_q4);
            dev.ring_blocks = ring_blocks;
        } else {
            dev.k_q4 = dalloc<uint8_t>((size_t) half_bytes);
            dev.v_q4 = dalloc<uint8_t>((size_t) half_bytes);
        }
    }

    void free_all() {
        if (is_host) {
            if (h_k4) cudaFreeHost(h_k4);
            if (h_v4) cudaFreeHost(h_v4);
        } else {
            if (dev.k_q4) cudaFree(dev.k_q4);
            if (dev.v_q4) cudaFree(dev.v_q4);
        }
        dev = k::KvHostPools{};
        h_k4 = h_v4 = nullptr;
    }

    k::QsaAttnPools attn(const int32_t* table) const {
        k::QsaAttnPools a{};
        a.k_q4 = dev.k_q4;
        a.v_q4 = dev.v_q4;
        a.kv_fp4 = true;
        a.page_table = table;
        return a;
    }
};

// Decode parity over 3 layers: ring wrap, VRAM eviction, disk reload, and NVFP4 attention through the streaming slots.
int test_nvfp4_decode_parity(const std::string& dir) {
    k::wait_abort_clear();
    const k::QsaShapes s = k::qsa_real_shapes();
    constexpr int L = 3;
    const int64_t N = 12000, n_blocks = (N + 3) / 4, n_slots = 2048, ring_blocks = 512;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s), NQ = 3;
    const int64_t H = s.n_head_kv, D = s.head_dim, NH = s.n_head;
    std::mt19937 rng(2024);
    std::normal_distribution<float> nd(0.f, 1.f);

    Nvfp4Pools ref[L], slots[L], ring[L];
    for (int l = 0; l < L; ++l) {
        ref[l].alloc(n_blocks, s, false);
        slots[l].alloc(n_slots, s, false);
        ring[l].alloc(ring_blocks, s, true, ring_blocks);
    }
    int32_t* ident = dalloc<int32_t>((size_t) n_blocks);
    {
        std::vector<int32_t> t((size_t) n_blocks);
        for (int64_t i = 0; i < n_blocks; ++i) t[(size_t) i] = (int32_t) i;
        ck(cudaMemcpy(ident, t.data(), t.size() * 4, cudaMemcpyHostToDevice), "ident");
    }
    k::KvStreamMap maps[L];
    for (int l = 0; l < L; ++l) maps[l] = alloc_map(n_blocks, n_slots);

    k::KvDiskBacking disk;
    std::string err;
    const int64_t staging = k::kKvDiskMaxWindowBlocks;
    int bad = 0;
    if (!disk.init(dir, k::kKvQ4, L, n_blocks, s, err, ring_blocks, staging)) {
        std::fprintf(stderr, "nvfp4 disk init failed: %s\n", err.c_str());
        return 1;
    }
    for (int l = 0; l < L; ++l) {
        if (!disk.register_layer(l, reinterpret_cast<int8_t*>(ring[l].h_k4), reinterpret_cast<int8_t*>(ring[l].h_v4),
                                 nullptr, nullptr, err)) {
            std::fprintf(stderr, "nvfp4 register_layer(%d) failed: %s\n", l, err.c_str());
            return 1;
        }
    }
    // The plan matches what the store allocates, and NVFP4 has neither scale staging nor scale tables.
    const k::KvDiskBytes plan = k::kv_disk_bytes(s, k::kKvQ4, L, n_blocks, staging);
    const k::KvDiskBytes actual = disk.actual_bytes();
    if (actual.pinned != plan.pinned || actual.pageable != plan.pageable || actual.vram != plan.vram) {
        std::fprintf(stderr, "nvfp4 kv_disk_bytes mismatch: plan=(%llu,%llu,%llu) actual=(%llu,%llu,%llu)\n",
                     (unsigned long long) plan.pinned, (unsigned long long) plan.pageable,
                     (unsigned long long) plan.vram, (unsigned long long) actual.pinned,
                     (unsigned long long) actual.pageable, (unsigned long long) actual.vram);
        ++bad;
    }
    if (plan.pageable != (uint64_t) k::kKvDiskFlushBatchBlocks * (uint64_t) k::kKvDiskPageBytes) {
        std::fprintf(stderr, "nvfp4 pageable %llu B is not the flush buffer alone\n", (unsigned long long) plan.pageable);
        ++bad;
    }

    float* kc = dalloc<float>((size_t) (H * D));
    float* vc = dalloc<float>((size_t) (H * D));
    int32_t* step = dalloc<int32_t>(k::kStepCount);
    int32_t* steps = dalloc<int32_t>((size_t) (NQ * k::kStepCount));
    int32_t* ids = dalloc<int32_t>((size_t) (NQ * cap));
    float* q = dalloc<float>((size_t) (NQ * NH * D));
    const uint64_t scr = k::qsa_decode_attn_scratch_floats(cap, s);
    float* scratch = dalloc<float>((size_t) (NQ * scr));
    float* out_ref = dalloc<float>((size_t) (NQ * NH * D));
    float* out_str = dalloc<float>((size_t) (NQ * NH * D));
    std::vector<float> hk((size_t) (H * D)), hv((size_t) (H * D)), hq((size_t) (NQ * NH * D));
    std::vector<float> a((size_t) (NQ * NH * D)), b2((size_t) (NQ * NH * D));

    int batches = 0;
    for (int64_t pos = 0; pos < N; ++pos) {
        const int32_t st[4] = {(int32_t) pos, (int32_t) (pos + 1), (int32_t) ((pos + 1) / 4), 0};
        ck(cudaMemcpy(step, st, sizeof(st), cudaMemcpyHostToDevice), "step");
        for (int l = 0; l < L; ++l) {
            for (float& x : hk) x = nd(rng) * ((pos % 13 == 0) ? 20.f : 1.f);
            for (float& x : hv) x = nd(rng);
            ck(cudaMemcpy(kc, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice), "k");
            ck(cudaMemcpy(vc, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice), "v");
            k::kv_append_q4_step(ref[l].dev.k_q4, ref[l].dev.v_q4, ident, step, kc, vc, s, nullptr, nullptr, true);
            k::kv_append_q4_step(slots[l].dev.k_q4, slots[l].dev.v_q4, maps[l].page_table, step, kc, vc, s, nullptr,
                                 &ring[l].dev, true);
            const int64_t complete = (pos + 1) / 4;
            if (complete - disk.flushed_blocks(l) >= 64) {
                ck(cudaDeviceSynchronize(), "pre-flush sync");
                if (!disk.flush_committed(l, complete, err)) {
                    std::fprintf(stderr, "nvfp4 flush_committed(%d) failed: %s\n", l, err.c_str());
                    ++bad;
                    break;
                }
            }
        }
        if (bad) break;
        if (pos % 149 != 148 && pos != N - 1) continue;

        const int n_q = 1 + (int) (rng() % NQ);
        std::vector<int32_t> hids((size_t) NQ * (size_t) cap, 0), hst((size_t) NQ * 4, 0);
        for (int t = 0; t < n_q; ++t) {
            const int64_t p = std::max<int64_t>(0, pos - (n_q - 1 - t)), n_kv = p + 1;
            const int64_t width = std::min<int64_t>(n_kv, cap);
            const std::vector<int32_t> sel = selection(n_kv, width, rng);
            std::copy(sel.begin(), sel.end(), hids.begin() + (size_t) t * (size_t) cap);
            hst[(size_t) (t * 4 + 0)] = (int32_t) p;
            hst[(size_t) (t * 4 + 1)] = (int32_t) n_kv;
            hst[(size_t) (t * 4 + 2)] = (int32_t) (n_kv / 4);
            hst[(size_t) (t * 4 + 3)] = (int32_t) width;
        }
        for (float& x : hq) x = nd(rng);
        ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "steps");
        ck(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "q");
        for (int l = 0; l < L; ++l) {
            k::qsa_decode_attn_batch(q, ref[l].attn(ident), ids, steps, cap, s, scratch, out_ref, n_q, nullptr);
            k::kv_stream_resolve_disk(maps[l], slots[l].attn(maps[l].page_table), ring[l].dev,
                                      disk.dev_for_layer(l), l, ids, steps, n_q, cap, s, nullptr);
            k::qsa_decode_attn_batch(q, slots[l].attn(maps[l].page_table), ids, steps, cap, s, scratch, out_str, n_q,
                                     nullptr);
            ck(cudaDeviceSynchronize(), "batch sync");
            if (disk.has_error() || k::wait_abort_code() != 0) {
                std::fprintf(stderr, "nvfp4 disk error at pos %lld layer %d: %s (abort=%s)\n", (long long) pos, l,
                             disk.last_error().c_str(), k::wait_abort_text(k::wait_abort_code()).c_str());
                bad++;
                break;
            }
            ck(cudaMemcpy(a.data(), out_ref, a.size() * 4, cudaMemcpyDeviceToHost), "a");
            ck(cudaMemcpy(b2.data(), out_str, b2.size() * 4, cudaMemcpyDeviceToHost), "b2");
            if (std::memcmp(a.data(), b2.data(), a.size() * 4) != 0) {
                if (bad++ < 5)
                    std::fprintf(stderr, "  nvfp4 decode parity mismatch at pos %lld layer %d (n_q=%d)\n", (long long) pos,
                                 l, n_q);
            }
        }
        if (bad) break;
        ++batches;
    }

    const k::KvDiskCounters dc = disk.counters();
    std::printf("  nvfp4 decode parity (%d layers): %d batches, disk_reads=%llu disk_writes=%llu, failures=%d\n", L,
                batches, (unsigned long long) dc.disk_reads, (unsigned long long) dc.disk_writes, bad);
    if (batches == 0 || dc.disk_reads == 0 || dc.disk_writes == 0) {
        std::fprintf(stderr, "  nvfp4 decode parity never exercised the disk store\n");
        ++bad;
    }

    disk.release();
    for (int l = 0; l < L; ++l) {
        free_map(maps[l]);
        ref[l].free_all();
        slots[l].free_all();
        ring[l].free_all();
    }
    cudaFree(ident);
    cudaFree(kc);
    cudaFree(vc);
    cudaFree(step);
    cudaFree(steps);
    cudaFree(ids);
    cudaFree(q);
    cudaFree(scratch);
    cudaFree(out_ref);
    cudaFree(out_str);
    return bad;
}

// NVFP4 prefill staging, partial-tail rewind, prefix reuse across a rewrite, and the selected-block staging path.
int test_nvfp4_prefill_and_prefix_reuse(const std::string& dir) {
    k::wait_abort_clear();
    const k::QsaShapes s = k::qsa_real_shapes();
    constexpr int L = 2;
    const int64_t n_blocks = 1024, n_slots = 1024, ring_blocks = 256, staging = 256;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    const int64_t H = s.n_head_kv, D = s.head_dim;
    const int64_t q4_row = (int64_t) k::kv_q4_bytes_per_head((int) s.head_dim);
    const int64_t half = (int64_t) s.n_head_kv * s.page_size * q4_row;   // 1152 B per K (or V) half of a block
    const int64_t cells = n_blocks * 4;
    const int64_t half_elements = cells * H * D;
    std::mt19937 rng(31);
    std::normal_distribution<float> nd(0.f, 1.f);

    Nvfp4Pools ref[L], chk[L], ring[L];
    for (int l = 0; l < L; ++l) {
        ref[l].alloc(n_blocks, s, false);
        chk[l].alloc(n_blocks, s, false);
        ring[l].alloc(ring_blocks, s, true, ring_blocks);
    }
    int32_t* ident = dalloc<int32_t>((size_t) n_blocks);
    {
        std::vector<int32_t> t((size_t) n_blocks);
        for (int64_t i = 0; i < n_blocks; ++i) t[(size_t) i] = (int32_t) i;
        ck(cudaMemcpy(ident, t.data(), t.size() * 4, cudaMemcpyHostToDevice), "ident");
    }

    k::KvDiskBacking disk;
    std::string err;
    int bad = 0;
    if (!disk.init(dir, k::kKvQ4, L, n_blocks, s, err, ring_blocks, staging)) {
        std::fprintf(stderr, "nvfp4 prefill disk init failed: %s\n", err.c_str());
        return 1;
    }
    for (int l = 0; l < L; ++l) {
        if (!disk.register_layer(l, reinterpret_cast<int8_t*>(ring[l].h_k4), reinterpret_cast<int8_t*>(ring[l].h_v4),
                                 nullptr, nullptr, err)) {
            std::fprintf(stderr, "nvfp4 prefill register_layer(%d) failed: %s\n", l, err.c_str());
            return 1;
        }
    }

    // Fill each layer's prompt pool through the batch NVFP4 append (identity layout, as the prefill stage is).
    std::vector<float> hkv((size_t) half_elements);
    float* dk = dalloc<float>((size_t) half_elements);
    float* dv = dalloc<float>((size_t) half_elements);
    auto append_range = [&](int l, int64_t pos0, int64_t T) {
        for (float& x : hkv) x = nd(rng);
        ck(cudaMemcpy(dk, hkv.data(), hkv.size() * 4, cudaMemcpyHostToDevice), "dk");
        for (float& x : hkv) x = nd(rng);
        ck(cudaMemcpy(dv, hkv.data(), hkv.size() * 4, cudaMemcpyHostToDevice), "dv");
        k::kv_append_q4(ref[l].dev.k_q4, ref[l].dev.v_q4, ident, pos0, T, dk, dv, s, nullptr, nullptr, nullptr, true);
        ck(cudaDeviceSynchronize(), "nvfp4 append sync");
    };
    for (int l = 0; l < L; ++l) append_range(l, 0, cells);
    std::vector<std::vector<uint8_t>> want(2 * L);
    auto pull = [&](int l, Nvfp4Pools& p, std::vector<std::vector<uint8_t>>& out) {
        if (out.size() < (size_t) (2 * L)) out.resize((size_t) (2 * L));
        for (int half_i = 0; half_i < 2; ++half_i) {
            std::vector<uint8_t>& dst = out[(size_t) (l * 2 + half_i)];
            dst.resize((size_t) p.half_bytes);
            ck(cudaMemcpy(dst.data(), half_i == 0 ? p.dev.k_q4 : p.dev.v_q4, dst.size(), cudaMemcpyDeviceToHost),
               "pull nvfp4 pool");
        }
    };

    // 1. flush_from_stage -> stage_to_device roundtrip, byte for byte, on both layers.
    for (int l = 0; l < L; ++l) {
        pull(l, ref[l], want);
        if (!disk.flush_from_stage(l, ref[l].attn(ident), 0, n_blocks, nullptr, err)) {
            std::fprintf(stderr, "nvfp4 flush_from_stage(%d) failed: %s\n", l, err.c_str());
            ++bad;
        }
        if (!disk.stage_to_device(l, chk[l].attn(ident), n_blocks, nullptr, err)) {
            std::fprintf(stderr, "nvfp4 stage_to_device(%d) failed: %s\n", l, err.c_str());
            ++bad;
        }
        std::vector<std::vector<uint8_t>> got;
        pull(l, chk[l], got);
        for (int half_i = 0; half_i < 2; ++half_i)
            if (got[(size_t) (l * 2 + half_i)] != want[(size_t) (l * 2 + half_i)]) {
                std::fprintf(stderr, "  nvfp4 stage roundtrip mismatch on layer %d half %d\n", l, half_i);
                ++bad;
            }
    }
    if (disk.flushed_blocks(0) != n_blocks) {
        std::fprintf(stderr, "  nvfp4 flush_from_stage left flushed_blocks %lld, want %lld\n",
                     (long long) disk.flushed_blocks(0), (long long) n_blocks);
        ++bad;
    }

    // 2. Partial tail block: prepare_decode_pos rewinds it to the ring, read back from the disk page.
    {
        const int64_t pos = (n_blocks - 2) * 4 + 2;   // inside block n_blocks - 2
        bool rewound = false;
        if (!disk.prepare_decode_pos(pos, s.page_size, rewound, err)) {
            std::fprintf(stderr, "nvfp4 prepare_decode_pos failed: %s\n", err.c_str());
            ++bad;
        }
        if (!rewound || disk.flushed_blocks(0) != n_blocks - 2 || disk.flushed_blocks(L - 1) != n_blocks - 2) {
            std::fprintf(stderr, "  nvfp4 prepare_decode_pos rewound=%d flushed=%lld/%lld\n", (int) rewound,
                         (long long) disk.flushed_blocks(0), (long long) disk.flushed_blocks(L - 1));
            ++bad;
        }
        const int64_t slot = k::kv_disk_ring_slot(n_blocks - 2, ring_blocks);
        for (int l = 0; l < L; ++l) {
            std::vector<uint8_t> rk((size_t) half), rv((size_t) half);
            std::memcpy(rk.data(), ring[l].h_k4 + (size_t) slot * (size_t) half, (size_t) half);
            std::memcpy(rv.data(), ring[l].h_v4 + (size_t) slot * (size_t) half, (size_t) half);
            const std::vector<uint8_t>& wk = want[(size_t) (l * 2)];
            const std::vector<uint8_t>& wv = want[(size_t) (l * 2 + 1)];
            if (std::memcmp(rk.data(), wk.data() + (size_t) (n_blocks - 2) * (size_t) half, (size_t) half) != 0 ||
                std::memcmp(rv.data(), wv.data() + (size_t) (n_blocks - 2) * (size_t) half, (size_t) half) != 0) {
                std::fprintf(stderr, "  nvfp4 partial tail block was not reloaded into the ring (layer %d)\n", l);
                ++bad;
            }
        }
    }

    // 3. Prefix reuse: rewrite blocks [b0, n_blocks) (a changed prompt tail), rewind the flushed count as the
    //    prefill path does, flush the new blocks from the stage, and read the whole history back.
    const int64_t b0 = n_blocks / 2;
    for (int l = 0; l < L; ++l) append_range(l, b0 * 4, cells - b0 * 4);
    for (int l = 0; l < L; ++l) {
        k::QsaAttnPools src = ref[l].attn(ident);
        src.k_q4 += b0 * half;
        src.v_q4 += b0 * half;
        if (b0 < disk.flushed_blocks(l)) disk.rewind_blocks(l, b0);
        if (!disk.flush_from_stage(l, src, b0, n_blocks - b0, nullptr, err)) {
            std::fprintf(stderr, "nvfp4 prefix-reuse flush_from_stage(%d) failed: %s\n", l, err.c_str());
            ++bad;
            continue;
        }
        ck(cudaMemset(chk[l].dev.k_q4, 0x5A, (size_t) chk[l].half_bytes), "chk sentinel k");
        ck(cudaMemset(chk[l].dev.v_q4, 0x5A, (size_t) chk[l].half_bytes), "chk sentinel v");
        if (!disk.stage_to_device(l, chk[l].attn(ident), n_blocks, nullptr, err)) {
            std::fprintf(stderr, "nvfp4 prefix-reuse stage_to_device(%d) failed: %s\n", l, err.c_str());
            ++bad;
            continue;
        }
        pull(l, chk[l], want);
        std::vector<std::vector<uint8_t>> expected;
        pull(l, ref[l], expected);
        for (int half_i = 0; half_i < 2; ++half_i)
            if (want[(size_t) (l * 2 + half_i)] != expected[(size_t) (l * 2 + half_i)]) {
                std::fprintf(stderr, "  nvfp4 prefix-reuse history mismatch on layer %d half %d\n", l, half_i);
                ++bad;
            }
        if (disk.flushed_blocks(l) != n_blocks) {
            std::fprintf(stderr, "  nvfp4 prefix-reuse flushed=%lld want %lld (layer %d)\n",
                         (long long) disk.flushed_blocks(l), (long long) n_blocks, l);
            ++bad;
        }
    }

    // 4. stage_selected over the NVFP4 staging path, with and without a resident slot pool.
    {
        Nvfp4Pools slots, stage;
        slots.alloc(n_slots, s, false);
        stage.alloc(n_blocks, s, false);
        k::KvStreamMap m = alloc_map(n_blocks, n_slots);
        std::vector<int32_t> hids((size_t) cap, -1), hst(k::kStepCount, 0);
        const std::vector<int32_t> sel = selection(cells, cap - 3, rng);
        std::copy(sel.begin(), sel.end(), hids.begin());
        hst[k::kStepWidth] = (int32_t) sel.size();
        int32_t* ids = dalloc<int32_t>((size_t) cap);
        int32_t* steps = dalloc<int32_t>(k::kStepCount);
        uint32_t* mask = dalloc<uint32_t>((size_t) ((n_blocks + 31) / 32));
        ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "steps");
        std::set<int32_t> selected;
        for (int32_t c : sel) selected.insert(c / 4);
        // resident pool: every block of layer 0, identity table (copied through the disk staging path)
        if (!disk.stage_to_device(0, slots.attn(ident), n_blocks, nullptr, err)) {
            std::fprintf(stderr, "nvfp4 resident fill failed: %s\n", err.c_str());
            ++bad;
        }
        pull(0, ref[0], want);
        for (int with_resident = 0; with_resident < 2; ++with_resident) {
            ck(cudaMemset(stage.dev.k_q4, 0x5A, (size_t) stage.half_bytes), "stage sentinel k");
            ck(cudaMemset(stage.dev.v_q4, 0x5A, (size_t) stage.half_bytes), "stage sentinel v");
            disk.reset_counters();
            if (!disk.stage_selected(0, stage.attn(ident), slots.attn(with_resident ? ident : nullptr), n_blocks, 1, cap,
                                     ids, steps, mask, nullptr, err)) {
                std::fprintf(stderr, "nvfp4 stage_selected failed: %s\n", err.c_str());
                ++bad;
                continue;
            }
            std::vector<uint8_t> gotk((size_t) stage.half_bytes), gotv((size_t) stage.half_bytes);
            ck(cudaMemcpy(gotk.data(), stage.dev.k_q4, gotk.size(), cudaMemcpyDeviceToHost), "stage k");
            ck(cudaMemcpy(gotv.data(), stage.dev.v_q4, gotv.size(), cudaMemcpyDeviceToHost), "stage v");
            // Blocks that must land in the stage: the selected ones, plus - when they come from disk - the short
            // gaps the read batches bridge between them (kv_disk's gap bridging). A resident block needs no read.
            std::set<int32_t> filled;
            if (with_resident) {
                filled = selected;
            } else {
                int32_t last = -1;
                for (int32_t b : selected) {
                    if (last >= 0 && b - last - 1 <= k::kKvDiskMaxGapBlocks)
                        for (int32_t g = last + 1; g < b; ++g) filled.insert(g);
                    filled.insert(b);
                    last = b;
                }
            }
            size_t wrong = 0, touched = 0;
            for (int64_t b = 0; b < n_blocks; ++b) {
                const uint8_t* gk = gotk.data() + (size_t) b * (size_t) half;
                const uint8_t* gv = gotv.data() + (size_t) b * (size_t) half;
                if (filled.count((int32_t) b)) {
                    wrong += std::memcmp(gk, want[0].data() + (size_t) b * (size_t) half, (size_t) half) != 0;
                    wrong += std::memcmp(gv, want[1].data() + (size_t) b * (size_t) half, (size_t) half) != 0;
                } else {
                    touched += std::any_of(gk, gk + half, [](uint8_t v) { return v != 0x5A; });
                    touched += std::any_of(gv, gv + half, [](uint8_t v) { return v != 0x5A; });
                }
            }
            const uint64_t reads = disk.counters().disk_reads;
            std::printf("  nvfp4 stage_selected (%zu blocks, resident %s): disk_reads=%llu wrong=%zu touched=%zu\n",
                        selected.size(), with_resident ? "used" : "off", (unsigned long long) reads, wrong, touched);
            if (wrong != 0 || touched != 0) ++bad;
            if (with_resident && reads != 0) ++bad;   // every selected block came from the resident slots
            if (!with_resident && (reads == 0 || reads > filled.size())) ++bad;   // and from disk when no slot holds it
        }
        free_map(m);
        cudaFree(ids);
        cudaFree(steps);
        cudaFree(mask);
        slots.free_all();
        stage.free_all();
    }

    disk.release();
    cudaFree(ident);
    cudaFree(dk);
    cudaFree(dv);
    for (int l = 0; l < L; ++l) {
        ref[l].free_all();
        chk[l].free_all();
        ring[l].free_all();
    }
    return bad;
}

// The live prompt path's NVFP4 disk tier: blocks written by flush_from_stage (from the staging pool), the partial
// tail block in the ring, then decode resolves that read those blocks back from disk into the VRAM slots.
int test_nvfp4_prompt_then_decode_parity(const std::string& dir) {
    k::wait_abort_clear();
    const k::QsaShapes s = k::qsa_real_shapes();
    constexpr int L = 2;
    const int64_t cells = 2046, n_blocks = 540, n_slots = 2048, ring_blocks = 256, staging = 2056;
    const int64_t b_complete = cells / 4;                 // 511 complete blocks, the tail block is partial
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s), NQ = 2;
    const int64_t H = s.n_head_kv, D = s.head_dim, NH = s.n_head;
    const int64_t q4_row = (int64_t) k::kv_q4_bytes_per_head((int) s.head_dim);
    const int64_t half = (int64_t) s.n_head_kv * s.page_size * q4_row;
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.f, 1.f);

    Nvfp4Pools ref[L], slots[L], ring[L];
    for (int l = 0; l < L; ++l) {
        ref[l].alloc(n_blocks, s, false);
        slots[l].alloc(n_slots, s, false);
        ring[l].alloc(ring_blocks, s, true, ring_blocks);
    }
    int32_t* ident = dalloc<int32_t>((size_t) n_blocks);
    {
        std::vector<int32_t> t((size_t) n_blocks);
        for (int64_t i = 0; i < n_blocks; ++i) t[(size_t) i] = (int32_t) i;
        ck(cudaMemcpy(ident, t.data(), t.size() * 4, cudaMemcpyHostToDevice), "ident");
    }
    k::KvStreamMap maps[L];
    for (int l = 0; l < L; ++l) maps[l] = alloc_map(n_blocks, n_slots);

    k::KvDiskBacking disk;
    std::string err;
    int bad = 0;
    if (!disk.init(dir, k::kKvQ4, L, n_blocks, s, err, ring_blocks, staging)) {
        std::fprintf(stderr, "nvfp4 prompt disk init failed: %s\n", err.c_str());
        return 1;
    }
    for (int l = 0; l < L; ++l)
        if (!disk.register_layer(l, reinterpret_cast<int8_t*>(ring[l].h_k4), reinterpret_cast<int8_t*>(ring[l].h_v4),
                                 nullptr, nullptr, err)) {
            std::fprintf(stderr, "nvfp4 prompt register_layer(%d) failed: %s\n", l, err.c_str());
            return 1;
        }

    // the prompt: cells [0, cells) appended into each layer's pool (identity layout, as the prefill stage is)
    std::vector<float> hkv((size_t) (cells * H * D));
    float* dk = dalloc<float>((size_t) (cells * H * D));
    float* dv = dalloc<float>((size_t) (cells * H * D));
    for (int l = 0; l < L; ++l) {
        for (float& x : hkv) x = nd(rng);
        ck(cudaMemcpy(dk, hkv.data(), hkv.size() * 4, cudaMemcpyHostToDevice), "dk");
        for (float& x : hkv) x = nd(rng);
        ck(cudaMemcpy(dv, hkv.data(), hkv.size() * 4, cudaMemcpyHostToDevice), "dv");
        k::kv_append_q4(ref[l].dev.k_q4, ref[l].dev.v_q4, ident, 0, cells, dk, dv, s, nullptr, nullptr, nullptr, true);
        ck(cudaDeviceSynchronize(), "prompt append sync");
        if (!disk.flush_from_stage(l, ref[l].attn(ident), 0, b_complete, nullptr, err)) {
            std::fprintf(stderr, "nvfp4 prompt flush_from_stage(%d) failed: %s\n", l, err.c_str());
            ++bad;
        }
        if (!disk.copy_tail_block_to_ring(l, ref[l].attn(ident), b_complete, nullptr, err)) {
            std::fprintf(stderr, "nvfp4 prompt copy_tail_block_to_ring(%d) failed: %s\n", l, err.c_str());
            ++bad;
        }
    }
    // the disk holds [0, b_complete); blocks before the tail must round-trip byte for byte
    for (int l = 0; l < L; ++l) {
        std::vector<uint8_t> got((size_t) ref[l].half_bytes);
        ck(cudaMemcpy(got.data(), ref[l].dev.k_q4, got.size(), cudaMemcpyDeviceToHost), "want k");
        Nvfp4Pools tmp;
        tmp.alloc(n_blocks, s, false);
        if (!disk.stage_to_device(l, tmp.attn(ident), b_complete, nullptr, err)) {
            std::fprintf(stderr, "nvfp4 prompt stage_to_device(%d) failed: %s\n", l, err.c_str());
            ++bad;
        }
        std::vector<uint8_t> got2((size_t) ref[l].half_bytes);
        ck(cudaMemcpy(got2.data(), tmp.dev.k_q4, got2.size(), cudaMemcpyDeviceToHost), "got k");
        for (int64_t b = 0; b < b_complete; ++b)
            if (std::memcmp(got.data() + (size_t) b * (size_t) half, got2.data() + (size_t) b * (size_t) half,
                            (size_t) half) != 0) {
                if (bad++ < 5) std::fprintf(stderr, "  nvfp4 prompt: disk block %lld differs\n", (long long) b);
            }
        tmp.free_all();
    }

    // decode: positions cells, cells + 1, ... appended to ref (no host) and to slots + ring; resolve through disk.
    float* kc = dalloc<float>((size_t) (H * D));
    float* vc = dalloc<float>((size_t) (H * D));
    int32_t* step = dalloc<int32_t>(k::kStepCount);
    int32_t* steps = dalloc<int32_t>((size_t) (NQ * k::kStepCount));
    int32_t* ids = dalloc<int32_t>((size_t) (NQ * cap));
    float* q = dalloc<float>((size_t) (NQ * NH * D));
    const uint64_t scr = k::qsa_decode_attn_scratch_floats(cap, s);
    float* scratch = dalloc<float>((size_t) (NQ * scr));
    float* out_ref = dalloc<float>((size_t) (NQ * NH * D));
    float* out_str = dalloc<float>((size_t) (NQ * NH * D));
    std::vector<float> hk((size_t) (H * D)), hv((size_t) (H * D)), hq((size_t) (NQ * NH * D));
    std::vector<float> a((size_t) (NQ * NH * D)), b2((size_t) (NQ * NH * D));
    std::vector<uint8_t> slot_bytes((size_t) slots[0].half_bytes), ref_bytes((size_t) ref[0].half_bytes);

    const int64_t N = 40;
    int batches = 0;
    for (int64_t pos = cells; pos < cells + N; ++pos) {
        if (pos % 7 == 0 || pos == cells) {
            bool rewound = false;
            if (!disk.prepare_decode_pos(pos, s.page_size, rewound, err)) {
                std::fprintf(stderr, "nvfp4 prompt prepare_decode_pos failed: %s\n", err.c_str());
                ++bad;
            }
            if (rewound) for (int l = 0; l < L; ++l) k::kv_stream_reset(maps[l], nullptr);
        }
        const int32_t st[4] = {(int32_t) pos, (int32_t) (pos + 1), (int32_t) ((pos + 1) / 4), 0};
        ck(cudaMemcpy(step, st, sizeof(st), cudaMemcpyHostToDevice), "step");
        for (int l = 0; l < L; ++l) {
            for (float& x : hk) x = nd(rng);
            for (float& x : hv) x = nd(rng);
            ck(cudaMemcpy(kc, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice), "k");
            ck(cudaMemcpy(vc, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice), "v");
            k::kv_append_q4_step(ref[l].dev.k_q4, ref[l].dev.v_q4, ident, step, kc, vc, s, nullptr, nullptr, true);
            k::kv_append_q4_step(slots[l].dev.k_q4, slots[l].dev.v_q4, maps[l].page_table, step, kc, vc, s, nullptr,
                                 &ring[l].dev, true);
        }
        if (pos % 5 != 0) continue;
        const int n_q = 1 + (int) (rng() % NQ);
        std::vector<int32_t> hids((size_t) NQ * (size_t) cap, 0), hst((size_t) NQ * 4, 0);
        for (int t = 0; t < n_q; ++t) {
            const int64_t p = pos - (n_q - 1 - t), n_kv = p + 1;
            const int64_t width = std::min<int64_t>(n_kv, cap);
            const std::vector<int32_t> sel = selection(n_kv, width, rng);
            std::copy(sel.begin(), sel.end(), hids.begin() + (size_t) t * (size_t) cap);
            hst[(size_t) (t * 4 + 0)] = (int32_t) p;
            hst[(size_t) (t * 4 + 1)] = (int32_t) n_kv;
            hst[(size_t) (t * 4 + 2)] = (int32_t) (n_kv / 4);
            hst[(size_t) (t * 4 + 3)] = (int32_t) width;
        }
        for (float& x : hq) x = nd(rng);
        ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "steps");
        ck(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "q");
        for (int l = 0; l < L; ++l) {
            k::qsa_decode_attn_batch(q, ref[l].attn(ident), ids, steps, cap, s, scratch, out_ref, n_q, nullptr);
            k::kv_stream_resolve_disk(maps[l], slots[l].attn(maps[l].page_table), ring[l].dev,
                                      disk.dev_for_layer(l), l, ids, steps, n_q, cap, s, nullptr);
            k::qsa_decode_attn_batch(q, slots[l].attn(maps[l].page_table), ids, steps, cap, s, scratch, out_str, n_q,
                                     nullptr);
            ck(cudaDeviceSynchronize(), "decode sync");
            if (disk.has_error() || k::wait_abort_code() != 0) {
                const k::KvStreamCounters cs = k::kv_stream_counters(maps[l]);
                std::fprintf(stderr, "nvfp4 prompt disk error at pos %lld layer %d: has_err=%d abort=%s (%llu) "
                             "overflow=%d misses=%llu lookups=%llu err='%s'\n", (long long) pos, l,
                             (int) disk.has_error(), k::wait_abort_text(k::wait_abort_code()),
                             (unsigned long long) k::wait_abort_code(), (int) cs.overflow,
                             (unsigned long long) cs.misses, (unsigned long long) cs.lookups,
                             disk.last_error().c_str());
                ++bad;
                break;
            }
            ck(cudaMemcpy(a.data(), out_ref, a.size() * 4, cudaMemcpyDeviceToHost), "a");
            ck(cudaMemcpy(b2.data(), out_str, b2.size() * 4, cudaMemcpyDeviceToHost), "b2");
            if (std::memcmp(a.data(), b2.data(), a.size() * 4) != 0) {
                if (bad++ < 3) std::fprintf(stderr, "  nvfp4 prompt decode mismatch at pos %lld layer %d\n",
                                            (long long) pos, l);
            }
            // the resolved slot bytes against the reference block bytes
            std::vector<int32_t> pt((size_t) n_blocks);
            ck(cudaMemcpy(pt.data(), maps[l].page_table, pt.size() * 4, cudaMemcpyDeviceToHost), "pt");
            ck(cudaMemcpy(slot_bytes.data(), slots[l].dev.k_q4, slot_bytes.size(), cudaMemcpyDeviceToHost), "slot k");
            ck(cudaMemcpy(ref_bytes.data(), ref[l].dev.k_q4, ref_bytes.size(), cudaMemcpyDeviceToHost), "ref k");
            for (int64_t b = 0; b < n_blocks; ++b) {
                const int32_t sl = pt[(size_t) b];
                if (sl < 0) continue;
                if (std::memcmp(slot_bytes.data() + (size_t) sl * (size_t) half,
                                ref_bytes.data() + (size_t) b * (size_t) half, (size_t) half) != 0) {
                    if (bad++ < 5)
                        std::fprintf(stderr, "  nvfp4 prompt: slot block mismatch: block %lld slot %d layer %d\n",
                                     (long long) b, sl, l);
                    break;
                }
            }
        }
        if (bad) break;
        ++batches;
    }
    std::printf("  nvfp4 prompt-then-decode (%d layers, %lld prompt cells): %d batches, failures=%d\n", L,
                (long long) cells, batches, bad);

    disk.release();
    for (int l = 0; l < L; ++l) {
        free_map(maps[l]);
        ref[l].free_all();
        slots[l].free_all();
        ring[l].free_all();
    }
    cudaFree(ident);
    cudaFree(dk);
    cudaFree(dv);
    cudaFree(kc);
    cudaFree(vc);
    cudaFree(step);
    cudaFree(steps);
    cudaFree(ids);
    cudaFree(q);
    cudaFree(scratch);
    cudaFree(out_ref);
    cudaFree(out_str);
    return bad;
}

// NVFP4 at the live engine's backing-store geometry: 10 layers, max_blocks 65536 (a 2.68 GB sparse file, layer 9 at
// 2.4 GB), 715 blocks written per layer: flush_from_stage then stage_to_device must round-trip byte for byte.
int test_nvfp4_large_stride(const std::string& dir) {
    k::wait_abort_clear();
    const k::QsaShapes s = k::qsa_real_shapes();
    constexpr int L = 10;
    const int64_t max_blocks = 65536, ring_blocks = 256, staging = 1024, n_written = 715;
    const int64_t q4_row = (int64_t) k::kv_q4_bytes_per_head((int) s.head_dim);
    const int64_t half = (int64_t) s.n_head_kv * s.page_size * q4_row;
    const int64_t rows = n_written * (int64_t) s.n_head_kv * s.page_size;
    std::mt19937 rng(99);
    int bad = 0;
    std::vector<int32_t> ident_h((size_t) n_written);
    for (int64_t i = 0; i < n_written; ++i) ident_h[(size_t) i] = (int32_t) i;
    int32_t* ident = dalloc<int32_t>((size_t) n_written);
    ck(cudaMemcpy(ident, ident_h.data(), ident_h.size() * 4, cudaMemcpyHostToDevice), "ident");

    k::KvDiskBacking disk;
    std::string err;
    if (!disk.init(dir, k::kKvQ4, L, max_blocks, s, err, ring_blocks, staging)) {
        std::fprintf(stderr, "nvfp4 large-stride init failed: %s\n", err.c_str());
        return 1;
    }
    Nvfp4Pools ring[L], stage, chk;
    for (int l = 0; l < L; ++l) ring[l].alloc(ring_blocks, s, true, ring_blocks);
    for (int l = 0; l < L; ++l)
        if (!disk.register_layer(l, reinterpret_cast<int8_t*>(ring[l].h_k4), reinterpret_cast<int8_t*>(ring[l].h_v4),
                                 nullptr, nullptr, err)) {
            std::fprintf(stderr, "nvfp4 large-stride register_layer(%d) failed: %s\n", l, err.c_str());
            return 1;
        }
    stage.alloc(n_written, s, false);
    chk.alloc(n_written, s, false);
    float* dk = dalloc<float>((size_t) (rows * s.head_dim));
    float* dv = dalloc<float>((size_t) (rows * s.head_dim));
    std::vector<float> hk((size_t) (rows * s.head_dim));
    std::vector<uint8_t> want_k((size_t) (n_written * half)), got_k((size_t) (n_written * half));
    for (int l = 0; l < L; ++l) {
        for (float& x : hk) x = std::normal_distribution<float>(0.f, 1.f)(rng);
        ck(cudaMemcpy(dk, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice), "dk");
        for (float& x : hk) x = std::normal_distribution<float>(0.f, 1.f)(rng);
        ck(cudaMemcpy(dv, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice), "dv");
        k::kv_append_q4(stage.dev.k_q4, stage.dev.v_q4, ident, 0, n_written * 4, dk, dv, s, nullptr, nullptr, nullptr, true);
        ck(cudaDeviceSynchronize(), "append sync");
        if (!disk.flush_from_stage(l, stage.attn(ident), 0, n_written, nullptr, err)) {
            std::fprintf(stderr, "nvfp4 large-stride flush_from_stage(%d) failed: %s\n", l, err.c_str());
            ++bad;
            continue;
        }
        ck(cudaMemcpy(want_k.data(), stage.dev.k_q4, want_k.size(), cudaMemcpyDeviceToHost), "want");
        ck(cudaMemset(chk.dev.k_q4, 0x11, (size_t) chk.half_bytes), "sentinel");
        if (!disk.stage_to_device(l, chk.attn(ident), n_written, nullptr, err)) {
            std::fprintf(stderr, "nvfp4 large-stride stage_to_device(%d) failed: %s\n", l, err.c_str());
            ++bad;
            continue;
        }
        ck(cudaMemcpy(got_k.data(), chk.dev.k_q4, got_k.size(), cudaMemcpyDeviceToHost), "got");
        if (want_k != got_k) {
            int64_t first = -1;
            for (int64_t b = 0; b < n_written && first < 0; ++b)
                if (std::memcmp(want_k.data() + (size_t) b * (size_t) half,
                                got_k.data() + (size_t) b * (size_t) half, (size_t) half) != 0) first = b;
            std::fprintf(stderr, "  nvfp4 large-stride layer %d: data differs (first block %lld)\n", l, (long long) first);
            ++bad;
        }
    }
    std::printf("  nvfp4 large store (%d layers, max_blocks 65536, %lld written): failures=%d\n", L,
                (long long) n_written, bad);
    disk.release();
    for (int l = 0; l < L; ++l) ring[l].free_all();
    stage.free_all();
    chk.free_all();
    cudaFree(ident);
    cudaFree(dk);
    cudaFree(dv);
    return bad;
}

// NVFP4 disk resolve inside a captured CUDA graph (the serve decode path captures the layer's verify window):
// launch the captured resolve a few times with rewritten selections and compare the resolved slots to the reference.
int test_nvfp4_captured_resolve(const std::string& dir) {
    k::wait_abort_clear();
    const k::QsaShapes s = k::qsa_real_shapes();
    constexpr int L = 2;
    const int64_t cells = 2046, n_blocks = 540, n_slots = 2048, ring_blocks = 256, staging = 2056;
    const int64_t b_complete = cells / 4;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    const int64_t H = s.n_head_kv, D = s.head_dim;
    const int64_t q4_row = (int64_t) k::kv_q4_bytes_per_head((int) s.head_dim);
    const int64_t half = (int64_t) s.n_head_kv * s.page_size * q4_row;
    const int64_t half_elems = cells * H * D;
    std::mt19937 rng(555);
    std::normal_distribution<float> nd(0.f, 1.f);

    Nvfp4Pools ref[L], slots[L], ring[L];
    for (int l = 0; l < L; ++l) {
        ref[l].alloc(n_blocks, s, false);
        slots[l].alloc(n_slots, s, false);
        ring[l].alloc(ring_blocks, s, true, ring_blocks);
    }
    int32_t* ident = dalloc<int32_t>((size_t) n_blocks);
    {
        std::vector<int32_t> t((size_t) n_blocks);
        for (int64_t i = 0; i < n_blocks; ++i) t[(size_t) i] = (int32_t) i;
        ck(cudaMemcpy(ident, t.data(), t.size() * 4, cudaMemcpyHostToDevice), "ident");
    }
    k::KvStreamMap maps[L];
    for (int l = 0; l < L; ++l) maps[l] = alloc_map(n_blocks, n_slots);

    k::KvDiskBacking disk;
    std::string err;
    int bad = 0;
    if (!disk.init(dir, k::kKvQ4, L, n_blocks, s, err, ring_blocks, staging)) {
        std::fprintf(stderr, "nvfp4 capture init failed: %s\n", err.c_str());
        return 1;
    }
    for (int l = 0; l < L; ++l)
        if (!disk.register_layer(l, reinterpret_cast<int8_t*>(ring[l].h_k4), reinterpret_cast<int8_t*>(ring[l].h_v4),
                                 nullptr, nullptr, err)) {
            std::fprintf(stderr, "nvfp4 capture register_layer(%d) failed: %s\n", l, err.c_str());
            return 1;
        }
    std::vector<float> hkv((size_t) half_elems);
    float* dk = dalloc<float>((size_t) half_elems);
    float* dv = dalloc<float>((size_t) half_elems);
    for (int l = 0; l < L; ++l) {
        for (float& x : hkv) x = nd(rng);
        ck(cudaMemcpy(dk, hkv.data(), hkv.size() * 4, cudaMemcpyHostToDevice), "dk");
        for (float& x : hkv) x = nd(rng);
        ck(cudaMemcpy(dv, hkv.data(), hkv.size() * 4, cudaMemcpyHostToDevice), "dv");
        k::kv_append_q4(ref[l].dev.k_q4, ref[l].dev.v_q4, ident, 0, cells, dk, dv, s, nullptr, nullptr, nullptr, true);
        ck(cudaDeviceSynchronize(), "append sync");
        if (!disk.flush_from_stage(l, ref[l].attn(ident), 0, b_complete, nullptr, err) ||
            !disk.copy_tail_block_to_ring(l, ref[l].attn(ident), b_complete, nullptr, err)) {
            std::fprintf(stderr, "nvfp4 capture flush failed: %s\n", err.c_str());
            ++bad;
        }
    }
    cudaStream_t cs = nullptr;
    ck(cudaStreamCreate(&cs), "stream create");
    int32_t* ids = dalloc<int32_t>((size_t) cap);
    int32_t* steps = dalloc<int32_t>(k::kStepCount);
    std::vector<int32_t> hst(k::kStepCount, 0);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    bool captured = false;
    std::vector<uint8_t> slot_k((size_t) slots[0].half_bytes), ref_k((size_t) ref[0].half_bytes);
    for (int round = 0; round < 6; ++round) {
        for (int l = 0; l < L; ++l) {
            std::vector<int32_t> hids((size_t) cap, 0);
            const int64_t n_kv = cells + round;
            const std::vector<int32_t> sel = selection(n_kv, std::min<int64_t>(n_kv, cap), rng);
            std::copy(sel.begin(), sel.end(), hids.begin());
            hst[k::kStepWidth] = (int32_t) sel.size();
            ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
            ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "steps");
            if (!captured && l == 0) {
                ck(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal), "begin capture");
                k::kv_stream_resolve_disk(maps[l], slots[l].attn(maps[l].page_table), ring[l].dev,
                                          disk.dev_for_layer(l), l, ids, steps, 1, cap, s, cs);
                ck(cudaStreamEndCapture(cs, &graph), "end capture");
                ck(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
                captured = true;
            } else if (l == 0) {
                k::kv_stream_resolve_disk(maps[l], slots[l].attn(maps[l].page_table), ring[l].dev,
                                          disk.dev_for_layer(l), l, ids, steps, 1, cap, s, cs);
            } else {
                ck(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal), "begin capture 1");
                k::kv_stream_resolve_disk(maps[l], slots[l].attn(maps[l].page_table), ring[l].dev,
                                          disk.dev_for_layer(l), l, ids, steps, 1, cap, s, cs);
                cudaGraph_t g1 = nullptr;
                ck(cudaStreamEndCapture(cs, &g1), "end capture 1");
                cudaGraphExec_t e1 = nullptr;
                ck(cudaGraphInstantiate(&e1, g1, 0), "instantiate 1");
                ck(cudaGraphLaunch(e1, cs), "launch 1");
                ck(cudaGraphExecDestroy(e1), "destroy 1");
                ck(cudaGraphDestroy(g1), "graph destroy 1");
            }
        }
        if (round == 0) ck(cudaGraphLaunch(exec, cs), "launch graph");
        ck(cudaStreamSynchronize(cs), "resolve sync");
        if (disk.has_error() || k::wait_abort_code() != 0) {
            std::fprintf(stderr, "nvfp4 capture round %d: disk error '%s'\n", round, disk.last_error().c_str());
            ++bad;
            break;
        }
        // compare the resolved slots of layer 0 against the reference blocks
        std::vector<int32_t> pt((size_t) n_blocks);
        ck(cudaMemcpy(pt.data(), maps[0].page_table, pt.size() * 4, cudaMemcpyDeviceToHost), "pt");
        ck(cudaMemcpy(slot_k.data(), slots[0].dev.k_q4, slot_k.size(), cudaMemcpyDeviceToHost), "slot");
        ck(cudaMemcpy(ref_k.data(), ref[0].dev.k_q4, ref_k.size(), cudaMemcpyDeviceToHost), "ref");
        for (int64_t b = 0; b < n_blocks; ++b) {
            const int32_t sl = pt[(size_t) b];
            if (sl < 0) continue;
            if (std::memcmp(slot_k.data() + (size_t) sl * (size_t) half,
                            ref_k.data() + (size_t) b * (size_t) half, (size_t) half) != 0) {
                if (bad++ < 5)
                    std::fprintf(stderr, "  nvfp4 capture round %d: block %lld slot %d differs\n", round, (long long) b,
                                 sl);
                break;
            }
        }
    }
    std::printf("  nvfp4 captured resolve (2 layers): failures=%d\n", bad);
    if (exec) cudaGraphExecDestroy(exec);
    if (graph) cudaGraphDestroy(graph);
    cudaStreamDestroy(cs);
    disk.release();
    for (int l = 0; l < L; ++l) {
        free_map(maps[l]);
        ref[l].free_all();
        slots[l].free_all();
        ring[l].free_all();
    }
    cudaFree(ident);
    cudaFree(dk);
    cudaFree(dv);
    cudaFree(ids);
    cudaFree(steps);
    return bad;
}

// The live engine's exact NVFP4 disk-tier geometry: 10 layers, max_blocks 65536, 8192 VRAM slots (--kv-resident
// 32768), 512-block ring, 4112-block staging, a 2862-cell prompt flushed and then decoded with the disk resolve.
int test_nvfp4_live_geometry(const std::string& dir) {
    k::wait_abort_clear();
    const k::QsaShapes s = k::qsa_real_shapes();
    constexpr int L = 10;
    const int64_t max_blocks = 65536, n_slots = 8192, ring_blocks = 512, staging = 4112;
    const int64_t cells = 2862, n_blocks = 800;
    const int64_t b_complete = cells / 4;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s), NQ = 2;
    const int64_t H = s.n_head_kv, D = s.head_dim, NH = s.n_head;
    const int64_t q4_row = (int64_t) k::kv_q4_bytes_per_head((int) s.head_dim);
    const int64_t half = (int64_t) s.n_head_kv * s.page_size * q4_row;
    const int64_t half_elems = cells * H * D;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.f, 1.f);

    Nvfp4Pools ref[L], slots[L], ring[L];
    for (int l = 0; l < L; ++l) {
        ref[l].alloc(n_blocks, s, false);
        slots[l].alloc(n_slots, s, false);
        ring[l].alloc(ring_blocks, s, true, ring_blocks);
    }
    int32_t* ident = dalloc<int32_t>((size_t) n_blocks);
    {
        std::vector<int32_t> t((size_t) n_blocks);
        for (int64_t i = 0; i < n_blocks; ++i) t[(size_t) i] = (int32_t) i;
        ck(cudaMemcpy(ident, t.data(), t.size() * 4, cudaMemcpyHostToDevice), "ident");
    }
    k::KvStreamMap maps[L];
    for (int l = 0; l < L; ++l) maps[l] = alloc_map(max_blocks, n_slots);

    k::KvDiskBacking disk;
    std::string err;
    int bad = 0;
    if (!disk.init(dir, k::kKvQ4, L, max_blocks, s, err, ring_blocks, staging)) {
        std::fprintf(stderr, "nvfp4 live geometry init failed: %s\n", err.c_str());
        return 1;
    }
    for (int l = 0; l < L; ++l)
        if (!disk.register_layer(l, reinterpret_cast<int8_t*>(ring[l].h_k4), reinterpret_cast<int8_t*>(ring[l].h_v4),
                                 nullptr, nullptr, err)) {
            std::fprintf(stderr, "nvfp4 live geometry register_layer(%d) failed: %s\n", l, err.c_str());
            return 1;
        }
    std::vector<float> hkv((size_t) half_elems);
    float* dk = dalloc<float>((size_t) half_elems);
    float* dv = dalloc<float>((size_t) half_elems);
    for (int l = 0; l < L; ++l) {
        for (float& x : hkv) x = nd(rng);
        ck(cudaMemcpy(dk, hkv.data(), hkv.size() * 4, cudaMemcpyHostToDevice), "dk");
        for (float& x : hkv) x = nd(rng);
        ck(cudaMemcpy(dv, hkv.data(), hkv.size() * 4, cudaMemcpyHostToDevice), "dv");
        k::kv_append_q4(ref[l].dev.k_q4, ref[l].dev.v_q4, ident, 0, cells, dk, dv, s, nullptr, nullptr, nullptr, true);
        ck(cudaDeviceSynchronize(), "prompt append sync");
        if (!disk.flush_from_stage(l, ref[l].attn(ident), 0, b_complete, nullptr, err) ||
            !disk.copy_tail_block_to_ring(l, ref[l].attn(ident), b_complete, nullptr, err)) {
            std::fprintf(stderr, "nvfp4 live geometry flush(%d) failed: %s\n", l, err.c_str());
            ++bad;
        }
    }

    float* kc = dalloc<float>((size_t) (H * D));
    float* vc = dalloc<float>((size_t) (H * D));
    int32_t* step = dalloc<int32_t>(k::kStepCount);
    int32_t* steps = dalloc<int32_t>((size_t) (NQ * k::kStepCount));
    int32_t* ids = dalloc<int32_t>((size_t) (NQ * cap));
    float* q = dalloc<float>((size_t) (NQ * NH * D));
    const uint64_t scr = k::qsa_decode_attn_scratch_floats(cap, s);
    float* scratch = dalloc<float>((size_t) (NQ * scr));
    float* out_ref = dalloc<float>((size_t) (NQ * NH * D));
    float* out_str = dalloc<float>((size_t) (NQ * NH * D));
    std::vector<float> hk((size_t) (H * D)), hv((size_t) (H * D)), hq((size_t) (NQ * NH * D));
    std::vector<float> a((size_t) (NQ * NH * D)), b2((size_t) (NQ * NH * D));
    std::vector<uint8_t> slot_k((size_t) slots[0].half_bytes), ref_k((size_t) ref[0].half_bytes);

    const int64_t N = 16;
    int batches = 0;
    for (int64_t pos = cells; pos < cells + N; ++pos) {
        if (pos == cells) {
            bool rewound = false;
            if (!disk.prepare_decode_pos(pos, s.page_size, rewound, err)) ++bad;
            if (rewound) for (int l = 0; l < L; ++l) k::kv_stream_reset(maps[l], nullptr);
        }
        const int32_t st[4] = {(int32_t) pos, (int32_t) (pos + 1), (int32_t) ((pos + 1) / 4), 0};
        ck(cudaMemcpy(step, st, sizeof(st), cudaMemcpyHostToDevice), "step");
        for (int l = 0; l < L; ++l) {
            for (float& x : hk) x = nd(rng);
            for (float& x : hv) x = nd(rng);
            ck(cudaMemcpy(kc, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice), "k");
            ck(cudaMemcpy(vc, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice), "v");
            k::kv_append_q4_step(ref[l].dev.k_q4, ref[l].dev.v_q4, ident, step, kc, vc, s, nullptr, nullptr, true);
            k::kv_append_q4_step(slots[l].dev.k_q4, slots[l].dev.v_q4, maps[l].page_table, step, kc, vc, s, nullptr,
                                 &ring[l].dev, true);
        }
        const int n_q = 1 + (int) (rng() % NQ);
        std::vector<int32_t> hids((size_t) NQ * (size_t) cap, 0), hst((size_t) NQ * 4, 0);
        for (int t = 0; t < n_q; ++t) {
            const int64_t p = pos - (n_q - 1 - t), n_kv = p + 1;
            const int64_t width = std::min<int64_t>(n_kv, cap);
            const std::vector<int32_t> sel = selection(n_kv, width, rng);
            std::copy(sel.begin(), sel.end(), hids.begin() + (size_t) t * (size_t) cap);
            hst[(size_t) (t * 4 + 0)] = (int32_t) p;
            hst[(size_t) (t * 4 + 1)] = (int32_t) n_kv;
            hst[(size_t) (t * 4 + 2)] = (int32_t) (n_kv / 4);
            hst[(size_t) (t * 4 + 3)] = (int32_t) width;
        }
        for (float& x : hq) x = nd(rng);
        ck(cudaMemcpy(ids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemcpy(steps, hst.data(), hst.size() * 4, cudaMemcpyHostToDevice), "steps");
        ck(cudaMemcpy(q, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice), "q");
        for (int l = 0; l < L; ++l) {
            if (l == 0) k::qsa_decode_attn_batch(q, ref[l].attn(ident), ids, steps, cap, s, scratch, out_ref, n_q, nullptr);
            k::kv_stream_resolve_disk(maps[l], slots[l].attn(maps[l].page_table), ring[l].dev,
                                      disk.dev_for_layer(l), l, ids, steps, n_q, cap, s, nullptr);
            if (l == 0) {
                k::qsa_decode_attn_batch(q, slots[l].attn(maps[l].page_table), ids, steps, cap, s, scratch, out_str,
                                         n_q, nullptr);
                ck(cudaDeviceSynchronize(), "decode sync");
                if (disk.has_error() || k::wait_abort_code() != 0) {
                    std::fprintf(stderr, "nvfp4 live geometry disk error at pos %lld: '%s'\n", (long long) pos,
                                 disk.last_error().c_str());
                    ++bad;
                    break;
                }
                ck(cudaMemcpy(a.data(), out_ref, a.size() * 4, cudaMemcpyDeviceToHost), "a");
                ck(cudaMemcpy(b2.data(), out_str, b2.size() * 4, cudaMemcpyDeviceToHost), "b2");
                if (std::memcmp(a.data(), b2.data(), a.size() * 4) != 0) {
                    if (bad++ < 3) std::fprintf(stderr, "  nvfp4 live geometry attention mismatch at pos %lld\n",
                                                (long long) pos);
                }
                std::vector<int32_t> pt((size_t) max_blocks);
                ck(cudaMemcpy(pt.data(), maps[l].page_table, pt.size() * 4, cudaMemcpyDeviceToHost), "pt");
                ck(cudaMemcpy(slot_k.data(), slots[l].dev.k_q4, slot_k.size(), cudaMemcpyDeviceToHost), "slot");
                ck(cudaMemcpy(ref_k.data(), ref[l].dev.k_q4, ref_k.size(), cudaMemcpyDeviceToHost), "ref");
                for (int64_t b = 0; b < n_blocks; ++b) {
                    const int32_t sl = pt[(size_t) b];
                    if (sl < 0) continue;
                    if (std::memcmp(slot_k.data() + (size_t) sl * (size_t) half,
                                    ref_k.data() + (size_t) b * (size_t) half, (size_t) half) != 0) {
                        if (bad++ < 5)
                            std::fprintf(stderr, "  nvfp4 live geometry: block %lld slot %d differs (pos %lld)\n",
                                         (long long) b, sl, (long long) pos);
                        break;
                    }
                }
            }
        }
        if (bad) break;
        ++batches;
    }
    std::printf("  nvfp4 live geometry (10 layers, 8192 slots, %lld prompt cells): %d batches, failures=%d\n",
                (long long) cells, batches, bad);
    disk.release();
    for (int l = 0; l < L; ++l) {
        free_map(maps[l]);
        ref[l].free_all();
        slots[l].free_all();
        ring[l].free_all();
    }
    cudaFree(ident);
    cudaFree(dk);
    cudaFree(dv);
    cudaFree(kc);
    cudaFree(vc);
    cudaFree(step);
    cudaFree(steps);
    cudaFree(ids);
    cudaFree(q);
    cudaFree(scratch);
    cudaFree(out_ref);
    cudaFree(out_str);
    return bad;
}

// The fused NVFP4 decode append (`qsa_dec_kv_post`) on a disk tier's host ring: the cell goes to ring block
// `block % ring_blocks`, never to the identity block, and never outside the ring's allocation.
int test_nvfp4_fused_post_ring() {
    const k::QsaShapes s = k::qsa_real_shapes();
    constexpr int64_t ring_blocks = 16, max_blocks = 200;
    const int64_t H = s.n_head_kv, D = s.head_dim;
    const int64_t q4_row = (int64_t) k::kv_q4_bytes_per_head((int) s.head_dim);
    const int64_t half = H * s.page_size * q4_row;          // bytes per K (or V) block
    const int64_t ring_half = ring_blocks * half;
    const size_t guard = 4096;
    std::mt19937 rng(808);
    std::normal_distribution<float> nd(0.f, 1.f);

    // guard-padded mapped host arrays: [guard][blocks][guard]
    auto alloc = [&](size_t payload, uint8_t** h_out, uint8_t** d_out) {
        uint8_t* h = nullptr; uint8_t* d = nullptr;
        ck(cudaHostAlloc((void**) &h, payload + 2 * guard, cudaHostAllocMapped | cudaHostAllocPortable), "ring alloc");
        std::memset(h, 0xA5, payload + 2 * guard);
        ck(cudaHostGetDevicePointer((void**) &d, h, 0), "ring devptr");
        *h_out = h; *d_out = d;
    };
    auto payload_at = [&](uint8_t* base) { return base + guard; };
    uint8_t *hk = nullptr, *dk = nullptr, *hv = nullptr, *dv = nullptr;
    alloc((size_t) ring_half, &hk, &dk);
    alloc((size_t) ring_half, &hv, &dv);
    k::KvHostPools host;
    host.k_q4 = payload_at(dk);
    host.v_q4 = payload_at(dv);
    host.ring_blocks = ring_blocks;

    // reference: the same cell through the per-token append kernel on a linear (non-ring) host copy
    uint8_t *rk = nullptr, *rdk = nullptr, *rv = nullptr, *rdv = nullptr;
    alloc((size_t) max_blocks * (size_t) half, &rk, &rdk);
    alloc((size_t) max_blocks * (size_t) half, &rv, &rdv);
    k::KvHostPools ref_host;
    ref_host.k_q4 = payload_at(rdk);
    ref_host.v_q4 = payload_at(rdv);
    ref_host.ring_blocks = 0;

    int32_t* neg = dalloc<int32_t>((size_t) max_blocks);
    {
        std::vector<int32_t> t((size_t) max_blocks, -1);   // nothing resident: the host copy is the only destination
        ck(cudaMemcpy(neg, t.data(), t.size() * 4, cudaMemcpyHostToDevice), "neg table");
    }
    uint8_t* dummy_k = dalloc<uint8_t>((size_t) max_blocks * (size_t) half);
    uint8_t* dummy_v = dalloc<uint8_t>((size_t) max_blocks * (size_t) half);
    float* knorm = dalloc<float>((size_t) D);
    float* kcur = dalloc<float>((size_t) (H * D));
    float* vcur = dalloc<float>((size_t) (H * D));
    int32_t* pos_k = dalloc<int32_t>((size_t) H);
    int32_t* steps = dalloc<int32_t>(k::kStepCount);
    std::vector<float> hkf((size_t) (H * D)), hvf((size_t) (H * D)), hn((size_t) D, 1.0f);
    ck(cudaMemcpy(knorm, hn.data(), hn.size() * 4, cudaMemcpyHostToDevice), "knorm");

    int bad = 0;
    const int64_t probe_blocks[] = {3, 19, 130, 131};
    for (int64_t blk : probe_blocks) {
        const int64_t pos = blk * s.page_size + 2;
        for (float& x : hkf) x = nd(rng);
        for (float& x : hvf) x = nd(rng);
        ck(cudaMemcpy(kcur, hkf.data(), hkf.size() * 4, cudaMemcpyHostToDevice), "kcur");
        ck(cudaMemcpy(vcur, hvf.data(), hvf.size() * 4, cudaMemcpyHostToDevice), "vcur");
        std::vector<int32_t> hpv((size_t) H, (int32_t) pos);
        ck(cudaMemcpy(pos_k, hpv.data(), hpv.size() * 4, cudaMemcpyHostToDevice), "pos_k");
        const int32_t st[4] = {(int32_t) pos, (int32_t) (pos + 1), (int32_t) (pos / s.page_size), 0};
        ck(cudaMemcpy(steps, st, sizeof(st), cudaMemcpyHostToDevice), "steps");

        // the fused decode append (K norm + RoPE + FWHT + pack, V FWHT + pack, one launch)
        k::QsaDecKvPost a;
        a.kcur = kcur; a.vcur = vcur; a.pos_k = pos_k; a.k_norm = knorm; a.steps = steps;
        a.k_q4 = dummy_k; a.v_q4 = dummy_v; a.kv_fp4 = true;
        a.page_table = neg;
        a.host = host;
        a.part = 1;   // the K/V rows only: this probe has no indexer buffers
        k::qsa_dec_kv_post(a, 1, s, k::rope_scaling(), nullptr);
        ck(cudaDeviceSynchronize(), "fused post sync");

        // the reference: the same launch into a linear (non-ring) host copy, where the cell lands at block `blk`
        k::QsaDecKvPost r = a;
        r.host = ref_host;
        ck(cudaMemcpy(kcur, hkf.data(), hkf.size() * 4, cudaMemcpyHostToDevice), "kcur ref");
        ck(cudaMemcpy(vcur, hvf.data(), hvf.size() * 4, cudaMemcpyHostToDevice), "vcur ref");
        k::qsa_dec_kv_post(r, 1, s, k::rope_scaling(), nullptr);
        ck(cudaDeviceSynchronize(), "ref post sync");

        const int64_t slot = k::kv_disk_ring_slot(blk, ring_blocks);
        std::vector<uint8_t> got_k((size_t) half), got_v((size_t) half), ref_k((size_t) half), ref_v((size_t) half);
        ck(cudaMemcpy(got_k.data(), payload_at(dk) + (size_t) slot * (size_t) half, (size_t) half,
                      cudaMemcpyDeviceToHost), "got k");
        ck(cudaMemcpy(got_v.data(), payload_at(dv) + (size_t) slot * (size_t) half, (size_t) half,
                      cudaMemcpyDeviceToHost), "got v");
        ck(cudaMemcpy(ref_k.data(), payload_at(rdk) + (size_t) blk * (size_t) half, (size_t) half,
                      cudaMemcpyDeviceToHost), "ref k");
        ck(cudaMemcpy(ref_v.data(), payload_at(rdv) + (size_t) blk * (size_t) half, (size_t) half,
                      cudaMemcpyDeviceToHost), "ref v");
        if (got_k != ref_k || got_v != ref_v) {
            std::fprintf(stderr, "  nvfp4 fused post: block %lld (ring slot %lld) does not hold the appended row\n",
                         (long long) blk, (long long) slot);
            ++bad;
        }
        // the guard regions must stay untouched (the ring is the whole host allocation a disk tier gives a layer)
        std::vector<uint8_t> g1(guard), g2(guard);
        ck(cudaMemcpy(g1.data(), hk, guard, cudaMemcpyDeviceToHost), "guard lo");
        ck(cudaMemcpy(g2.data(), hk + guard + ring_half, guard, cudaMemcpyDeviceToHost), "guard hi");
        for (uint8_t v : g1) bad += v != 0xA5;
        for (uint8_t v : g2) bad += v != 0xA5;
    }
    std::printf("  nvfp4 fused decode append on a %lld-block host ring: failures=%d\n", (long long) ring_blocks, bad);
    cudaFreeHost(hk); cudaFreeHost(hv); cudaFreeHost(rk); cudaFreeHost(rv);
    cudaFree(neg); cudaFree(dummy_k); cudaFree(dummy_v); cudaFree(knorm); cudaFree(kcur); cudaFree(vcur);
    cudaFree(pos_k); cudaFree(steps);
    return bad;
}

}  // namespace

int main() {
    k::wait_abort_clear();
    const std::string dir = basalt::platform::temp_dir() + "/basalt_kv_disk_parity";
    basalt::platform::make_dirs(dir);

    std::setvbuf(stdout, nullptr, _IONBF, 0);   // a crash still shows the case that got there
    int bad = 0;
    std::printf("kv_stream_disk_parity:\n");
    bad += test_decode_parity(dir);
    bad += test_verify_window_and_stage(dir);
    bad += test_stage_selected(dir);
    bad += test_scratch_file_safety(dir);
    bad += test_failed_read_aborts(dir);
    bad += test_failed_mixed_ring_and_disk_reuse(dir);
    bad += test_nvfp4_decode_parity(dir);
    bad += test_nvfp4_prefill_and_prefix_reuse(dir);
    bad += test_nvfp4_prompt_then_decode_parity(dir);
    bad += test_nvfp4_large_stride(dir);
    bad += test_nvfp4_captured_resolve(dir);
    bad += test_nvfp4_live_geometry(dir);
    bad += test_nvfp4_fused_post_ring();
    std::printf("%s\n", bad == 0 ? "PASS" : "FAIL");
    return bad == 0 ? 0 : 1;
}
