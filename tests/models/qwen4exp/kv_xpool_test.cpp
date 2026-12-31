// tests/models/qwen4exp/kv_xpool_test.cpp - CPU coverage for --kv-xpool (prefix-biased host KV): flag default off,
// the host-block formula and bias math, the kernel row resolver, and the incompatible-mode guard.
#include "basalt/models/qwen4exp/options.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "models/qwen4exp/cli/options.hpp"

#include <cstdio>
#include <string>

namespace {

using basalt::models::qwen4exp::Options;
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

struct GeometryFixture {
    core::ModelGeometry g{};
    GeometryFixture() {
        g.n_head = 24; g.n_head_kv = 2; g.head_dim = 256; g.idx_q_heads = 4; g.idx_key_dim = 128;
        g.idx_top_k = 2048; g.idx_block = 4; g.n_rot = 64;
    }
};

}  // namespace

int main() {
    // 1. Default OFF: the flag defaults to off, Options::kv_xpool is false, the process global is false.
    {
        Options o;
        expect(!o.kv_xpool, "Options::kv_xpool defaults off");
        expect(!core::qsa_kv_xpool(), "qsa_kv_xpool() defaults off");
        expect(core::kv_host_blocks(100, 20, false) == 100, "xpool off: host holds every page");
    }

    // 2. Host-block formula: pages - slots when XPool is on, pages otherwise; edge cases.
    {
        expect(core::kv_host_blocks(100, 20, true) == 80, "xpool on: pages - slots");
        expect(core::kv_host_blocks(20, 20, true) == 20, "pages == slots: whole pool stays host (no streaming)");
        expect(core::kv_host_blocks(10, 20, true) == 10, "pages < slots: host never negative");
        expect(core::kv_host_blocks(100, 0, true) == 100, "slots == 0: nothing resident, full host array");
        expect(core::kv_host_blocks(100, 20, false) == 100, "xpool off: unchanged");
    }

    // 3. Address-bias math: q = slots -> host block 0, slots+1 -> 1, pages-1 -> pages-1-slots; below -> -1.
    {
        const int64_t slots = 20, pages = 100;
        expect(core::kv_host_block_index(slots, slots) == 0, "q == slots maps to host block 0");
        expect(core::kv_host_block_index(slots + 1, slots) == 1, "q == slots + 1 maps to host block 1");
        expect(core::kv_host_block_index(pages - 1, slots) == pages - 1 - slots, "q == pages - 1 bias");
        expect(core::kv_host_block_index(slots - 1, slots) == -1, "q < slots has no host block");
        expect(core::kv_host_block_index(slots, 0) == slots, "legacy bias 0: identity");
    }

    // 4. State host bytes: off = pages * block, on = (pages - slots) * block; a context that fits is not streamed.
    {
        GeometryFixture gf;
        core::qsa_set_kv_resident(32768);   // >= the streaming minimum (20480 cells)
        core::qsa_set_kv_xpool(false);
        const int64_t max_cells = 262144;
        // pages = 65536, slots = 8192 (32768 cells / 4); fp16 block = 8192 B
        core::qsa_set_kv_int8(false);
        const uint64_t off_f16 = core::qsa_state_host_bytes(gf.g, max_cells);
        core::qsa_set_kv_xpool(true);
        const uint64_t on_f16 = core::qsa_state_host_bytes(gf.g, max_cells);
        expect(off_f16 == (uint64_t) (65536ull * 8192ull + 4 * 256), "host bytes off = pages * block + slack (fp16)");
        expect(on_f16 == (uint64_t) ((65536ull - 8192ull) * 8192ull + 4 * 256), "host bytes on = (pages - slots) * block + slack (fp16)");
        // int8 block = 4224 B
        core::qsa_set_kv_xpool(false);
        core::qsa_set_kv_int8(true);
        const uint64_t off = core::qsa_state_host_bytes(gf.g, max_cells);
        core::qsa_set_kv_xpool(true);
        const uint64_t on = core::qsa_state_host_bytes(gf.g, max_cells);
        expect(off == (uint64_t) (65536ull * 4224ull + 4 * 256), "host bytes off = pages * block + slack (int8)");
        expect(on == (uint64_t) ((65536ull - 8192ull) * 4224ull + 4 * 256), "host bytes on = (pages - slots) * block + slack (int8)");
        expect(on < off, "xpool saves the resident prefix's host copy");
        core::qsa_set_kv_int8(false);
        // A context at or below N cells is not streamed: either mode holds nothing in host.
        const uint64_t small_on = core::qsa_state_host_bytes(gf.g, 16384);
        core::qsa_set_kv_xpool(false);
        const uint64_t small_off = core::qsa_state_host_bytes(gf.g, 16384);
        expect(small_on == 0 && small_off == 0, "context <= N cells: not streamed, no host copy");
        // The state arena drops the residency-map arrays under XPool (the map is a fixed prefix table instead).
        core::qsa_set_kv_xpool(false);
        const uint64_t sbytes_off = core::qsa_state_bytes(gf.g, max_cells, true, 0);
        core::qsa_set_kv_xpool(true);
        const uint64_t sbytes_on = core::qsa_state_bytes(gf.g, max_cells, true, 0);
        expect(sbytes_on < sbytes_off, "xpool state arena is smaller (no CLOCK map arrays)");
        core::qsa_set_kv_resident(0);
        core::qsa_set_kv_xpool(false);
        core::qsa_set_kv_int8(false);
    }

    // 5. Kernel row resolver: VRAM prefix (page_table[b] == b), host tail (page_table == -1, bit set), masked legacy.
    {
        const int64_t pages = 16, slots = 4, n_kv = 2, ps = 4;
        int32_t table_x[16], table_l[16];
        for (int64_t b = 0; b < pages; ++b) {
            table_x[b] = b < slots ? (int32_t) b : -1;   // XPool prefix table
            table_l[b] = -1;                              // legacy miss (nothing resident)
        }
        k::QsaAttnPools px;
        px.page_table = table_x;
        px.host_block0 = slots;
        // cell 0..slots*ps-1 are in VRAM (slot = block); the first tail cell is cell slots*ps
        const long long r_prefix = k::kv_row_for_cell(px, 3, 1, (int) ps, (int) n_kv);
        expect(r_prefix >= 0 && !k::kv_row_in_host(r_prefix), "prefix cell is a VRAM row");
        expect(k::kv_row_at(r_prefix) == (0 * n_kv + 1) * ps + 3, "prefix row = (slot * kv + h) * ps + in_page");
        const long long c_tail = slots * ps;   // first cell of block == slots
        const long long r_tail = k::kv_row_for_cell(px, c_tail, 1, (int) ps, (int) n_kv);
        expect(r_tail >= 0 && k::kv_row_in_host(r_tail), "tail cell is a host row (host bit set)");
        expect(k::kv_row_at(r_tail) == (1 * ps) + 0, "tail row: host block (b - host_block0) * kv + h");
        const long long c_last = pages * ps - 1;
        const long long r_last = k::kv_row_for_cell(px, c_last, 0, (int) ps, (int) n_kv);
        expect(k::kv_row_at(r_last) == ((pages - 1 - slots) * n_kv + 0) * ps + (ps - 1), "last cell bias row");
        // legacy (host_block0 == 0): a page-table miss stays masked (-1), as before
        k::QsaAttnPools pl;
        pl.page_table = table_l;
        pl.host_block0 = 0;
        expect(k::kv_row_for_cell(pl, c_tail, 1, (int) ps, (int) n_kv) == -1, "legacy miss stays masked");
        // int encoding for the chunk/draft/verify kernels: bit 30 marks the host tail
        expect(k::kv_row_to_int(r_tail) >= 0 && k::kv_int_host(k::kv_row_to_int(r_tail)), "int row carries host bit");
        expect(k::kv_int_row(k::kv_row_to_int(r_tail)) == k::kv_row_at(r_tail), "int row low bits are the row");
    }

    // 6. CLI validation guard: needs positive --kv-resident, int8/nvfp4/fp16, one card, no --kv-disk / snapshots.
    {
        Options base;
        base.kv = "int8";
        base.kv_resident = 20480;
        base.kv_xpool = true;
        expect(cli::kv_xpool_error(base, false) == nullptr, "valid xpool configuration accepted");
        Options o = base;
        o.kv_xpool = false;
        expect(cli::kv_xpool_error(o, false) == nullptr, "xpool off always accepted");
        o = base;
        o.kv_resident = 0;
        expect(cli::kv_xpool_error(o, false) != nullptr, "xpool requires --kv-resident > 0");
        o = base;
        o.kv = "k8v4";
        expect(cli::kv_xpool_error(o, false) != nullptr, "xpool refuses k8v4");
        o = base;
        o.kv = "k8v5";
        expect(cli::kv_xpool_error(o, false) != nullptr, "xpool refuses k8v5");
        o = base;
        o.kv_disk = "/tmp/x";
        expect(cli::kv_xpool_error(o, false) != nullptr, "xpool refuses --kv-disk");
        o = base;
        o.gpus.mode = basalt::program::GpuMode::Split;
        expect(cli::kv_xpool_error(o, false) != nullptr, "xpool refuses layer split");
        o = base;
        o.conversation_cache_mib = 64;
        expect(cli::kv_xpool_error(o, false) != nullptr, "xpool refuses conversation cache");
        o = base;
        expect(cli::kv_xpool_error(o, true) != nullptr, "xpool refuses split_mode");
        o = base;
        o.kv = "nvfp4";
        expect(cli::kv_xpool_error(o, false) == nullptr, "nvfp4 accepted");
        o.kv = "fp16";
        expect(cli::kv_xpool_error(o, false) == nullptr, "fp16 accepted");
    }

    if (fail != 0) {
        std::fprintf(stderr, "kv_xpool_test: %d check(s) failed\n", fail);
        return 1;
    }
    std::printf("kv_xpool_test: all checks passed\n");
    return 0;
}
