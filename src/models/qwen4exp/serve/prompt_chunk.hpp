// src/models/qwen4exp/serve/prompt_chunk.hpp - host-only helpers for a prompt read's elastic-KV reclaim.
//
// The active request's cells up to its prompt and window must stay backed; cells past that are spare and may go
// back to the expert cache.  Nothing here reads engine state, so the trim rules can be tested on CPU.
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>

namespace basalt::models::qwen4exp::serve {

/// One session's elastic KV as a prompt read sees it: cells backed, cells to keep, and whether the request is active.
struct PromptKvHold {
    int64_t backed = 0;
    int64_t keep = 0;
    bool active = false;
};

/// The keep target for a session: never past what is backed and never below the request's needed cells.
inline PromptKvHold prompt_kv_hold(int64_t backed, int64_t needed, bool active) {
    return {backed, std::min<int64_t>(backed, std::max<int64_t>(0, needed)), active};
}

/// The prompt loan's chunk for `live` cache slots, starting every time from the full-cache ceiling so a transient KV
/// shrink does not permanently lower it: returns the first slot the loan covers and writes its chunk.
inline int32_t plan_loan_chunk(int64_t live, int64_t ceiling, bool prefill_auto, int64_t auto_lend_pct,
                               const std::function<int64_t(int64_t)>& slots_for, int64_t& chunk) {
    auto fits = [&](int64_t c) {
        const int64_t k = slots_for(c);
        return k > 0 && k + 128 <= live && !(prefill_auto && k * 100 > auto_lend_pct * live);
    };
    // auto: the largest chunk on the start-up's 256-token grid, so a few slots lent away cost a few tokens
    // of chunk, not half of it.  `ceiling` is chunk_full: every relend starts there, so slots that come back
    // restore the full-cache chunk.
    int64_t c = ceiling;
    if (prefill_auto && !fits(c)) {
        int64_t lo = 1, hi = ceiling / 256, best = 0;
        while (lo <= hi) {
            const int64_t mid = lo + (hi - lo) / 2;
            if (mid * 256 <= ceiling && fits(mid * 256)) { best = mid * 256; lo = mid + 1; }
            else hi = mid - 1;
        }
        c = best > 0 ? best : 256;
    }
    while (c > 256 && !fits(c)) c = std::max<int64_t>(256, c / 2 / 256 * 256);
    chunk = c;
    return (int32_t) std::max<int64_t>(0, live - slots_for(c));
}

}  // namespace basalt::models::qwen4exp::serve
