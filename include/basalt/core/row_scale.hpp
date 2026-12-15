// include/basalt/core/row_scale.hpp - a tensor a 0.6/0.7 pack holds as int8 codes with one FP32 scale a row.
//
// The engine's readers want Q8_0: 32 int8 codes a block, each block carrying its own f16 scale.  Such a pack's
// `dense_i8` / `head_i8` plane is the same codes with ONE scale a row, so the conversion is a pure widening: the codes
// are copied unchanged and the row's scale is rounded to f16 once a row (what `tools/convert` does to the same values).
//
// Doing it while the bytes are read — in `Loader` — is what lets such a pack load without a converted copy anywhere:
// no 1.9 GiB staging file and no 1.9 GiB in RAM.  The loader reads the codes and the scales of the rows a work item
// covers and converts them into the destination it was going to fill anyway.
#pragma once

#include <cstdint>

namespace basalt::core {

constexpr uint64_t kRowScaleGroup = 32;       ///< Q8_0's block: 32 values
constexpr uint64_t kQ8_0BlockBytes = 34;      ///< one f16 scale, then 32 int8 codes

/// Where a row-scale tensor lives in the pack and what it becomes.  `codes_off` and `scales_off` are absolute file
/// offsets (the section's own offset included), so the loader needs nothing but the file and this record.
struct RowScaleSource {
    uint64_t in = 0;          ///< columns a row: a whole number of 32
    uint64_t rows = 0;
    uint64_t codes_off = 0;   ///< rows x in int8 codes, row-major
    uint64_t scales_off = 0;  ///< one fp32 a row
    uint64_t row_out = 0;     ///< bytes one output row takes (in / 32 * 34)

    /// Bytes the whole tensor becomes.
    uint64_t out_bytes() const { return rows * row_out; }
};

/// Converts `rows` rows of int8 codes (rows x in) and their fp32 row scales (4 bytes a row, any `scales` alignment)
/// into Q8_0 (rows x in/32 blocks of 34 bytes).  The codes are copied unchanged; only the scale is rounded.
void row_scale_to_q8_0_many(const uint8_t* codes, const uint8_t* scales, uint64_t rows, uint64_t in, uint8_t* out);

}  // namespace basalt::core
