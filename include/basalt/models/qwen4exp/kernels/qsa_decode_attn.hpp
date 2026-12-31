// include/basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp - split-K decode attention over the selected cells.
//
// A simple attention kernel runs one block per query head (24 blocks on a 48-SM part), reads each key row with one
// thread (uncoalesced) and walks every selected cell serially for the values, which is slow at long context.
// This one reads the KV POOLS directly through the page table and the
// selection ids (no gather copy), in chunks of CHUNK cells per block, and serves all `n_head / n_head_kv` query
// heads that share a KV head from one read of the chunk:
//
//     grid (ceil(cap / CHUNK), n_head_kv):  s = q.k * scale for 12 heads x CHUNK cells, chunk max m and sum l,
//                                           acc = p . V  ->  partials
//     grid (n_head):                        merge the chunks with the usual log-sum-exp rescale
//
// FP16 pools or INT8 pools (codes + fp16 scale per 64 values, `kv_q8.hpp`).  The grid is sized by the capacity;
// the real count comes from `step[kStepWidth]` as for every other capturable QSA kernel.
#pragma once

#include "basalt/models/qwen4exp/kernels/qsa.hpp"

#include <cstdint>

namespace basalt::kernels {

struct QsaAttnPools {
    const uint16_t* k_pool = nullptr;   ///< fp16 [page][kv_head][page_size][head_dim], or null when int8
    const uint16_t* v_pool = nullptr;
    const int8_t* k_q = nullptr;        ///< int8 codes, same layout
    const int8_t* v_q = nullptr;
    const uint16_t* k_scale = nullptr;  ///< fp16 [page][kv_head][page_size][head_dim / 64]
    const uint16_t* v_scale = nullptr;
    const uint8_t* k_q4 = nullptr;      ///< NVFP4 [page][kv_head][page_size][head_dim / 32 * 18]
    const uint8_t* v_q4 = nullptr;
    const uint8_t* k_q80 = nullptr;     ///< k8v5 Q8_0 K blocks [page][kv_head][page_size][head_dim / 32 * 34]
    const uint8_t* v_q51 = nullptr;     ///< k8v5 Q5_1 V blocks [page][kv_head][page_size][head_dim / 32 * 24]
    const int32_t* page_table = nullptr;
    bool kv_fp4 = false;                ///< when k_q4/v_q4 are non-null: NVFP4 (E2M1 + E4M3/16)
    // XPool (`--kv-xpool`): the pinned host tail, addressed as the same pools of blocks [host_block0, n_pages)
    // (host block index = block - host_block0). All null / 0 when off, and the kernels behave as before.
    const uint16_t* hk_pool = nullptr;
    const uint16_t* hv_pool = nullptr;
    const int8_t* hk_q = nullptr;
    const int8_t* hv_q = nullptr;
    const uint16_t* hk_scale = nullptr;
    const uint16_t* hv_scale = nullptr;
    const uint8_t* hk_q4 = nullptr;
    const uint8_t* hv_q4 = nullptr;
    const uint8_t* hk_q80 = nullptr;
    const uint8_t* hv_q51 = nullptr;
    int64_t host_block0 = 0;            ///< first block in the host tail; 0: XPool off
};

/// Encoded KV row as the decode kernels carry it: bit 62 marks a row in the host tail (`host_block0 > 0`),
/// the low bits are the row index in the selected array (VRAM slot row or host-tail row). -1: masked cell.
inline constexpr long long kKvHostRowBit = 1LL << 62;
#ifdef __CUDACC__
#define BASALT_KV_HD __host__ __device__
#else
#define BASALT_KV_HD
#endif
BASALT_KV_HD inline bool kv_row_in_host(long long r) { return (r & kKvHostRowBit) != 0; }
BASALT_KV_HD inline long long kv_row_at(long long r) { return r & ~kKvHostRowBit; }
/// Resolves a cell to its KV row of KV head `kvh`: VRAM page-table slot while resident, else the host tail when
/// XPool is on; -1 when the cell is masked (legacy streaming miss).
BASALT_KV_HD inline long long kv_row_for_cell(const QsaAttnPools& p, long long cell, int kvh, int page_size,
                                              int n_kv_heads) {
    const long long blk = cell / page_size;
    const long long page = (long long) p.page_table[blk];
    const long long in_page = cell - blk * page_size;
    if (page >= 0) return (page * n_kv_heads + kvh) * page_size + in_page;
    if (p.host_block0 > 0 && blk >= p.host_block0)
        return (((blk - p.host_block0) * n_kv_heads + kvh) * page_size + in_page) | kKvHostRowBit;
    return -1;
}
/// Whether the pools carry an XPool host tail.
BASALT_KV_HD inline bool kv_pools_xpool(const QsaAttnPools& p) { return p.host_block0 > 0; }
// Int-row form (the chunk, draft and verify kernels keep rows in `int` shared arrays): bit 30 marks the host tail.
inline constexpr int kKvHostRowBitInt = 1 << 30;
BASALT_KV_HD inline int kv_row_to_int(long long r) {
    return r < 0 ? -1 : (int) (kv_row_at(r) | (kv_row_in_host(r) ? (long long) kKvHostRowBitInt : 0LL));
}
BASALT_KV_HD inline bool kv_int_host(int r) { return (r & kKvHostRowBitInt) != 0; }
BASALT_KV_HD inline long long kv_int_row(int r) { return (long long) (r & ~kKvHostRowBitInt); }

/// Scratch floats for `cap` selected cells: partial accumulators, maxima and sums.
uint64_t qsa_decode_attn_scratch_floats(int64_t cap, const QsaShapes& s);

void qsa_decode_attn_step(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step,
                          int64_t cap, const QsaShapes& s, float* scratch, float* attn, void* stream);

/// `n_q` queries at once, each with its own selection: q [n_q, n_head, 256], ids [n_q, cap], steps
/// [n_q, kStepCount], attn [n_q, n_head, 256]; scratch is `n_q` times the single-query size.
void qsa_decode_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream);

}  // namespace basalt::kernels
