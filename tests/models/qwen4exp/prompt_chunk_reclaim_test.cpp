// tests/models/qwen4exp/prompt_chunk_reclaim_test.cpp - a transient KV grow lowers the prompt chunk, spare KV cells trim
// back and the cache regrows to restore the full-cache chunk.  CPU only: the production loan planner and give-back order
// run on a model of the cache.
#include "prompt_chunk.hpp"
#include "basalt/program/image_loan.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <utility>
#include <vector>

using basalt::models::qwen4exp::serve::PromptKvHold;
using basalt::models::qwen4exp::serve::plan_loan_chunk;
using basalt::models::qwen4exp::serve::prompt_kv_hold;
using basalt::program::KvHold;
using basalt::program::kv_giveback_order;

static int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

int main() {
    // The prompt layout's slot need jumps with the ring: 4096 tokens borrow 1367 slots (the soak's startup line), 2048
    // borrow 684, and chunks between them stay on the larger ring and do not fit a 1489-slot cache.
    const auto slots_for = [](int64_t chunk) -> int64_t {
        return chunk <= 2048 ? (chunk * 684 + 2047) / 2048 : 1367;
    };
    auto plan = [&](int64_t live) {
        int64_t chunk = 0;
        plan_loan_chunk(live, 4096, false, 90, slots_for, chunk);
        return chunk;
    };
    // The soak's explicit prefill (8192 -> 4096): relend needs 1367 + 128 = 1495 live slots.  The transient KV shrink
    // to 1489 halves the chunk to 2048; reclaim regrows the cache to 1508 and relend restores 4096 from chunk_full.
    CHECK(plan(1606) == 4096);
    CHECK(plan(1508) == 4096);
    CHECK(plan(1495) == 4096);
    CHECK(plan(1494) == 2048);
    CHECK(plan(1489) == 2048);
    // With auto prefill the 90% share is the bound: 1508 slots pass for 1357 borrowed slots; 1489 pick the largest
    // grid chunk under the share (3840) rather than halving.
    {
        const auto slots_auto = [](int64_t chunk) -> int64_t { return (chunk * 1357 + 4095) / 4096; };
        int64_t chunk = 0;
        plan_loan_chunk(1606, 4096, true, 90, slots_auto, chunk);
        CHECK(chunk == 4096);
        plan_loan_chunk(1508, 4096, true, 90, slots_auto, chunk);
        CHECK(chunk == 4096);
        plan_loan_chunk(1489, 4096, true, 90, slots_auto, chunk);
        CHECK(chunk == 3840);
    }
    // Keep target: never below the active request's needed cells; an idle session's cells past keep are spare.
    {
        const PromptKvHold active = prompt_kv_hold(81912, 65528, true);
        CHECK(active.backed == 81912 && active.keep == 65528 && active.active);
        const PromptKvHold short_backed = prompt_kv_hold(50000, 65528, true);
        CHECK(short_backed.keep == 50000);   // fewer backed cells than needed: nothing to trim
        const auto order = kv_giveback_order({KvHold{active.backed, active.keep, true}}, 4096);
        CHECK(order.size() == 1 && order[0].second == 65528);
        const auto none = kv_giveback_order({KvHold{65528, 65528, true}}, 4096);
        CHECK(none.empty());
    }
    // The soak's shrink-then-recover path in one model: KV grow took 20 cache slots (1509 -> 1489) and 24 MiB left
    // VRAM with it; trimming the 16,384 spare cells (81912 -> 65528) gives that 24 MiB back.  A normal regrow keeps a
    // 64 MiB paged-driver cushion and cannot map the tail; the prompt reclaim skips the cushion and maps 19 slots back
    // to 1508 (the real log's 1489 -> 1508), restoring the 4096-token chunk (1495-slot floor).
    {
        constexpr int64_t mib = 1 << 20;
        const int64_t slot_bytes = 1400 * 1024;   // ~1.37 MiB per expert-cache slot
        const int64_t reserve = 256 * mib, headroom = 112 * mib, cushion = 64 * mib;
        int64_t free_after_trim = 394 * mib;
        int64_t live = 1489;
        const int64_t normal_room = free_after_trim - reserve - headroom - cushion;
        CHECK(normal_room <= 0);
        const int64_t reclaim_room = free_after_trim - reserve - headroom;
        live = std::min<int64_t>(1606, live + reclaim_room / slot_bytes);
        CHECK(live == 1508);
        CHECK(plan(live) == 4096);
        // At 1489 slots the same planner is what halved the chunk before the trim.
        CHECK(plan(1489) == 2048);
    }
    if (g_fail == 0) std::printf("prompt_chunk_reclaim_test: all passed\n");
    return g_fail == 0 ? 0 : 1;
}
