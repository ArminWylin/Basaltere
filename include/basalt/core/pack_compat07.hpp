// include/basalt/core/pack_compat07.hpp - read a 0.6/0.7 pack without repacking it.
//
// A 0.7 (Blackwell-line) pack carries four things this engine never wrote itself:
//
//   dense_i8    the dense projections as int8 codes with ONE FP32 scale a row (the `dense` rows have no bytes)
//   head_i8     the head the same way
//   hc_fp8      the hyper-connection down/up matrices as E4M3 codes with one BF16 scale a row
//   (no hc8)    this engine's 8-bit copies, which the GR mixer reads
//
// Everything else in such a pack is already the format this engine reads (dense.index v3, experts.layout v6,
// the `gguf` section, `mtp/*`).  These two functions materialize the missing forms IN MEMORY at open:
//
//   * Q8_0 tensors for the GGUF view.  A row-scale int8 row becomes per-32 blocks whose scale is the row's own
//     scale in f16: the codes are copied unchanged, so the values move by the f16 rounding of one number
//     (2^-11 relative), not by a re-quantization.
//   * the `hc8` table.  Each `hc_fp8` matrix is decoded (E4M3 code x BF16 row scale) and re-quantized per 32
//     values exactly as tools/convert/hc8.py does from a BF16 matrix.
//
// Nothing is written to the model file, and nothing here runs for a pack that already has these forms.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/row_scale.hpp"

namespace basalt::core {

/// True when the pack carries the 0.6/0.7 forms (`dense_i8`, `head_i8` or `hc_fp8`).
bool pack07_present(const ModelFile& mf);

/// Appends the TensorInfos the readers expect for what the pack holds only as row-scale int8: Q8_0 entries whose
/// `offset` is 0 because the bytes do not exist anywhere — `pack07_row_scale` says how to make them.  False with `err`
/// when a section is malformed or a record disagrees with its shape.
bool pack07_dense_tensors(const ModelFile& mf, std::vector<TensorInfo>& out, std::string& err);

/// How to get one of those tensors' bytes: its codes and its row scales in the pack, and the Q8_0 row it becomes.
/// nullptr for every tensor the pack holds as itself, and for a tensor of any other pack.  The loader converts while it reads (see row_scale.hpp), so a
/// 0.6/0.7 pack loads with nothing written to disk and no 1.9 GiB staging copy in RAM.
const RowScaleSource* pack07_row_scale(const std::string& pack_path, const std::string& tensor);

/// Reads the pack's `hc_fp8` into the process-wide `hc8` table, plus the hyper-connection injection matrices that
/// the pack holds as BF16 rows.  A pack with an `hc8` section is left alone.  False with `err`.
bool pack07_hc8(const ModelFile& mf, std::string& err);

/// The block-diffusion drafter of a 0.6/0.7 pack, in this engine's shape: its `meta["dflash2"]` with this engine's
/// key and tensor names, the section to read from, and the tensors that need converting (the norms widened to f32,
/// the two conv projections quantized to Q8_0, and the `fc.<j>.weight` column slices of the pack's single fc.weight).
struct Pack07Drafter {
    Json meta;                                        ///< meta["dflash2"] in this engine's form
    FileRange section;                                ///< the section its offsets are relative to
    std::map<std::string, std::vector<uint8_t>> blobs;   ///< tensors kept in RAM (offsets are 0)
};
/// nullptr when the pack has no 0.6/0.7 dflash2.  Built once per file, kept for the process's life.
const Pack07Drafter* pack07_drafter(const ModelFile& mf);

}  // namespace basalt::core
