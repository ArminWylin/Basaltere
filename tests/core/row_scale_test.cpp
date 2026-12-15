// tests/core/row_scale_test.cpp - the conversion a 0.6/0.7 pack's dense_i8/head_i8 planes go through while they load.
//
// Four things must hold, because the loader applies this to 1.9 GiB of weights on every load of such a pack:
//   * the codes are copied unchanged (no re-quantization: the values must not move beyond the row scale's f16 rounding),
//   * every block of a row carries that row's scale, rounded to f16 exactly once,
//   * converting a row range equals converting the whole tensor and slicing it (the loader works in row pieces),
//   * the Q8_0 block layout is the engine's: f16 d, then 32 int8 codes, 34 bytes a block.
#include "basalt/core/row_scale.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

uint16_t f16_bits(float f) {   // the engine's own rounding, written out so the test does not import the loader
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int) ((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp >= 0x1F) return (uint16_t) (sign | 0x7C00u);
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        mant |= 0x800000u;
        const int shift = 14 - exp;
        uint32_t m = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (m & 1u))) ++m;
        return (uint16_t) (sign | m);
    }
    uint32_t m = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
        ++m;
        if (m == 0x400u) { m = 0; ++exp; }
    }
    return (uint16_t) (sign | ((uint32_t) exp << 10) | m);
}

float f16_to_f32(uint16_t h) {
    const int exp = (int) ((h >> 10) & 0x1Fu);
    const float frac = (float) (h & 0x3FFu) / 1024.0f;
    const float mag = exp == 0 ? frac * std::ldexp(1.0f, -14) : (1.0f + frac) * std::ldexp(1.0f, exp - 15);
    return (h & 0x8000u) ? -mag : mag;
}

// A deterministic plane: codes spread over the whole int8 range, scales over several binades and both signs.
std::vector<uint8_t> codes_for(uint64_t rows, uint64_t in) {
    std::vector<uint8_t> c((size_t) (rows * in));
    uint32_t s = 12345u;
    for (auto& v : c) {
        s = s * 1664525u + 1013904223u;
        v = (uint8_t) ((int8_t) ((s >> 24) & 0xFF));
    }
    return c;
}

std::vector<uint8_t> scales_for(uint64_t rows) {
    std::vector<uint8_t> b((size_t) rows * 4);
    for (uint64_t r = 0; r < rows; ++r) {
        const float scale = (r % 3 == 0 ? -1.0f : 1.0f) * std::ldexp(0.75f + 0.03f * (float) (r % 17), (int) (r % 11) - 5);
        std::memcpy(b.data() + r * 4, &scale, 4);
    }
    return b;
}

}  // namespace

int main() {
    using namespace basalt::core;
    const uint64_t rows = 64, in = 96;              // in is a whole number of 32 but not a power of two
    const uint64_t row_out = in / kRowScaleGroup * kQ8_0BlockBytes;
    const std::vector<uint8_t> codes = codes_for(rows, in), scales = scales_for(rows);
    std::vector<uint8_t> whole((size_t) (rows * row_out));

    row_scale_to_q8_0_many(codes.data(), scales.data(), rows, in, whole.data());

    // 1. the block layout, and the codes unchanged
    for (uint64_t r = 0; r < rows; ++r) {
        uint16_t want;
        std::memcpy(&want, &scales[(size_t) r * 4], 2);
        want = f16_bits([](const uint8_t* p) { float f; std::memcpy(&f, p, 4); return f; }(&scales[(size_t) r * 4]));
        for (uint64_t b = 0; b < in / kRowScaleGroup; ++b) {
            const uint8_t* blk = whole.data() + r * row_out + b * kQ8_0BlockBytes;
            uint16_t got;
            std::memcpy(&got, blk, 2);
            check(got == want, "a block's scale is the row's scale in f16");
            check(std::memcmp(blk + 2, codes.data() + r * in + b * kRowScaleGroup, kRowScaleGroup) == 0,
                  "a block's codes are the row's codes, unchanged");
        }
    }

    // 2. the values move only by the f16 rounding of the row scale
    double worst = 0.0;
    for (uint64_t r = 0; r < rows; r += 7) {
        float s;
        std::memcpy(&s, &scales[(size_t) r * 4], 4);
        const float back = f16_to_f32([](const uint8_t* p) { uint16_t h; std::memcpy(&h, p, 2); return h; }(
            whole.data() + r * row_out));
        const double rel = s != 0.0f ? std::fabs((double) back - (double) s) / std::fabs((double) s) : 0.0;
        worst = std::max(worst, rel);
    }
    check(worst <= 0.0005, "the scale's f16 rounding stays under 2^-11 relative");
    std::printf("row_scale: %llu x %llu, %llu B a row, worst scale rounding %.2e relative\n",
                (unsigned long long) rows, (unsigned long long) in, (unsigned long long) row_out, worst);

    // 3. the loader converts row pieces: any split of the rows must land the same bytes
    for (const uint64_t piece : {uint64_t{1}, uint64_t{3}, uint64_t{17}, rows}) {
        std::vector<uint8_t> split((size_t) (rows * row_out));
        for (uint64_t r = 0; r < rows; r += piece) {
            const uint64_t n = std::min(piece, rows - r);
            row_scale_to_q8_0_many(codes.data() + r * in, scales.data() + r * 4, n, in, split.data() + r * row_out);
        }
        check(std::memcmp(split.data(), whole.data(), whole.size()) == 0, "a row split converts to the same bytes");
    }

    // 4. the loader's own arithmetic: rows = bytes / row_out, and out_bytes is what the plan says
    RowScaleSource rs;
    rs.in = in;
    rs.rows = rows;
    rs.row_out = row_out;
    check(rs.out_bytes() == whole.size(), "out_bytes is rows x row_out");

    if (failures == 0) std::printf("row_scale_test: all checks pass\n");
    return failures == 0 ? 0 : 1;
}
