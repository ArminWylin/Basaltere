// src/core/pack86.cpp - the 2048-wide shape's hyper-connection matrices on an Ampere (sm_86) build.
//
// A pack of the 0.7 line keeps those matrices in `hc_fp8` only: E4M3 codes with one BF16 scale a row, read by the FP8
// tensor cores of sm_89 and up.  Ampere has no FP8 tensor core, so this build reads the same values through the 8-bit
// copies (hc8) it carries for every other pack: the rows are decoded in RAM while the pack is read and quantized to
// per-32 int8 codes with an f16 scale, exactly as the pack's own BF16 matrices are (the model's hc8 verifier).  Nothing
// is written beside the pack, and the file's bytes are not modified: the codes are a view of them.
#include "basalt/core/model_file.hpp"

#include "basalt/log.hpp"

#if BASALT_CUDA_CC < 89

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace basalt::core {
namespace {

/// Whether this process's hc8 table was decoded from hc_fp8 (not read from the pack's own hc8 section): only then may
/// hc8_place_from_fp8 place copies, so a pack that carries them is never touched twice.
bool g_synthesized = false;

constexpr int kG32 = 32;   // hc8's group: one f16 scale per 32 values

/// E4M3 (bias 7, no infinities; 0x7F and 0xFF are NaN) as float32, built once.
const float* e4m3_table() {
    static float t[256];
    static bool built = false;
    if (!built) {
        for (int b = 0; b < 256; ++b) {
            const float sgn = (b & 0x80) ? -1.0f : 1.0f;
            const int e = (b >> 3) & 0xF, m = b & 0x7;
            float v;
            if (e == 0xF && m == 0x7) {
                v = std::nanf("");
            } else if (e == 0) {
                v = ((float) m / 8.0f) * std::ldexp(1.0f, -6);
            } else {
                v = (1.0f + (float) m / 8.0f) * std::ldexp(1.0f, e - 7);
            }
            t[b] = sgn * v;
        }
        built = true;
    }
    return t;
}

inline float bf16_to_f32(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/// The nearest f16 (round to nearest, ties to even): the engine stores these scales as f16.
uint16_t f32_to_f16(float f) {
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
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (m & 1u))) ++m;
        return (uint16_t) (sign | m);
    }
    uint32_t m = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
        ++m;
        if (m == 0x400u) {
            m = 0;
            ++exp;
        }
    }
    if (exp >= 0x1F) return (uint16_t) (sign | 0x7C00u);
    return (uint16_t) (sign | ((uint32_t) exp << 10) | m);
}

/// One matrix (f32 values, rows x cols) as hc8's copy: per-32 int8 codes, then `srow` f16 scales a row.
void quantize_hc8(const std::vector<float>& x, int64_t rows, int64_t cols, std::vector<uint8_t>& out) {
    const int64_t srow = ((cols / kG32) + 7) & ~int64_t(7);
    out.assign((size_t) (rows * cols + rows * srow * 2), 0);
    int8_t* q = (int8_t*) out.data();
    uint16_t* s = (uint16_t*) (out.data() + rows * cols);
    for (int64_t r = 0; r < rows; ++r) {
        const float* row = x.data() + r * cols;
        for (int64_t b = 0; b < cols / kG32; ++b) {
            const float* g = row + b * kG32;
            float amax = 0.0f;
            for (int i = 0; i < kG32; ++i) amax = std::max(amax, std::fabs(g[i]));
            const uint16_t h = f32_to_f16(amax / 127.0f);
            s[r * srow + b] = h;
            const float sc = amax > 0.0f ? amax / 127.0f : 0.0f;
            for (int i = 0; i < kG32; ++i) {
                float v = sc > 0.0f ? std::nearbyint(g[i] / sc) : 0.0f;
                v = std::min(127.0f, std::max(-127.0f, v));
                q[r * cols + b * kG32 + i] = (int8_t) v;
            }
        }
    }
}

bool json_u64(const Json* j, uint64_t& out) {
    if (j == nullptr || j->type != Json::Type::Int || j->neg) return false;
    out = j->u64();
    return true;
}

}  // namespace

bool hc8_synthesized() { return g_synthesized; }

/// The BF16 injection rows of `index_sec`/`data_sec` as hc8 copies: the names ending with `suffix` (the draft layer's
/// take the "mtp." prefix the reads use).  False with `err` on a malformed row.
bool add_inject_copies(const ModelFile& mf, const char* index_sec, const char* data_sec, const char* suffix,
                       const char* name_prefix, std::map<std::string, Hc8Copy>& table, std::string& err) {
    std::vector<uint8_t> text;
    std::string ierr;
    if (!mf.read(index_sec, text, ierr)) return true;   // a pack without that index: nothing to add
    const FileRange data = mf.range(data_sec);
    if (data.empty()) { err = mf.path() + ": " + data_sec + " is missing"; return false; }
    std::istringstream in(std::string((const char*) text.data(), text.size()));
    std::string line;
    std::vector<uint8_t> raw;
    std::vector<float> values;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        std::vector<std::string> tok;
        for (std::string t; ls >> t;) tok.push_back(std::move(t));
        std::string name;
        int kind = 0;
        int64_t ne0 = 0, ne1 = 0;
        uint64_t src_off = 0;
        if (tok.size() >= 9 && tok[1].find_first_not_of("0123456789") == std::string::npos) {
            // dense.index: name file kind src_off src_bytes dst_off dst_bytes ne0 ne1 ...
            name = tok[0];
            kind = std::stoi(tok[2]);
            src_off = std::stoull(tok[3]);
            ne0 = std::stoll(tok[7]);
            ne1 = std::stoll(tok[8]);
        } else if (tok.size() >= 6) {
            // mtp/dense.index: name type rows cols off bytes
            name = tok[0];
            kind = (tok[1] == "bf16" || tok[1] == "BF16") ? 4 : 0;
            ne1 = std::stoll(tok[2]);
            ne0 = std::stoll(tok[3]);
            src_off = std::stoull(tok[4]);
        } else {
            continue;
        }
        if (kind != 4) continue;   // BF16 rows only
        if (name.size() < std::strlen(suffix) ||
            name.compare(name.size() - std::strlen(suffix), std::strlen(suffix), suffix) != 0)
            continue;
        if (ne0 <= 0 || ne1 <= 0 || ne0 % kG32 || ne0 > 1 << 20 || ne1 > 1 << 20) continue;
        raw.resize((size_t) (ne0 * ne1 * 2));
        if (!read_range_at(data, src_off, raw.data(), raw.size(), err)) return false;
        values.resize((size_t) (ne0 * ne1));
        for (size_t i = 0; i < values.size(); ++i)
            values[i] = bf16_to_f32(((const uint16_t*) raw.data())[i]);
        Hc8Copy copy;
        copy.name = std::string(name_prefix) + name;
        copy.rows = (uint32_t) ne1;
        copy.cols = (uint32_t) ne0;
        copy.srow = (uint32_t) ((((uint64_t) ne0 / kG32) + 7) & ~uint64_t(7));
        quantize_hc8(values, ne1, ne0, copy.data);
        table.emplace(copy.name, std::move(copy));
    }
    return true;
}

bool hc_fp8_to_hc8_table(const ModelFile& mf, std::string& err) {
    const Json* rec = mf.meta().get("hc_fp8");
    if (rec == nullptr) return true;
    const Json* tensors = rec->get("tensors");
    if (tensors == nullptr || !tensors->is_object()) {
        err = mf.path() + ": meta.hc_fp8 has no tensors";
        return false;
    }
    const FileRange r = mf.range("hc_fp8");
    if (r.empty()) {
        err = mf.path() + ": meta.hc_fp8 without an hc_fp8 section";
        return false;
    }
    const float* e4 = e4m3_table();
    std::map<std::string, Hc8Copy> table;
    std::vector<float> values;
    for (const auto& [name, e] : tensors->members) {
        uint64_t rows = 0, cols = 0, coff = 0, soff = 0;
        if (!json_u64(e.get("rows"), rows) || !json_u64(e.get("cols"), cols) || !json_u64(e.get("codes"), coff) ||
            !json_u64(e.get("scales"), soff)) {
            err = mf.path() + ": meta.hc_fp8['" + name + "'] is malformed";
            return false;
        }
        if (cols == 0 || cols % kG32 || rows == 0 || rows > 1u << 20 || cols > 1u << 20) {
            err = mf.path() + ": meta.hc_fp8['" + name + "'] is " + std::to_string(rows) + " x " +
                  std::to_string(cols) + ", not a whole number of " + std::to_string(kG32) + " columns";
            return false;
        }
        std::vector<uint8_t> codes((size_t) (rows * cols));
        std::vector<uint16_t> scales((size_t) rows);
        if (!read_range_at(r, coff, codes.data(), codes.size(), err)) return false;
        if (!read_range_at(r, soff, scales.data(), rows * 2, err)) return false;
        values.resize((size_t) (rows * cols));
        for (uint64_t row = 0; row < rows; ++row) {
            const float s = bf16_to_f32(scales[(size_t) row]);
            const uint8_t* c = codes.data() + row * cols;
            float* w = values.data() + row * cols;
            for (uint64_t i = 0; i < cols; ++i) w[i] = e4[c[i]] * s;
        }
        Hc8Copy copy;
        copy.name = name;
        copy.rows = (uint32_t) rows;
        copy.cols = (uint32_t) cols;
        copy.srow = (uint32_t) (((cols / kG32) + 7) & ~uint64_t(7));
        quantize_hc8(values, (int64_t) rows, (int64_t) cols, copy.data);
        table.emplace(name, std::move(copy));
    }
    if (table.empty()) {
        err = mf.path() + ": meta.hc_fp8 lists no matrix";
        return false;
    }
    // The injection matrices stay BF16 in the dense arena, so their copies are quantized from their own rows in the
    // pack: the reads look them up by name in this table (hc8_table_adopt) and copy them from RAM beside the arena's
    // BF16 rows.  (Quantizing after the load instead would read the arena before its reads have landed.)
    if (!add_inject_copies(mf, "dense.index", "dense", "_inject.weight", "", table, err)) return false;
    if (!add_inject_copies(mf, "mtp/dense.index", "mtp/dense", "block_inject_weight.weight", "mtp.", table, err))
        return false;
    basalt::log::info("basalt hc8", "%zu hyper-connection matrices decoded from the hc_fp8 rows (%.0f MiB of 8-bit "
                       "copies), nothing written",
                       table.size(), (double) [&] {
                           size_t n = 0;
                           for (const auto& kv : table) n += kv.second.data.size();
                           return n;
                       }() / 1048576.0);
    hc8_set_table(std::move(table));
    g_synthesized = true;
    return true;
}

#else

namespace basalt::core {

// sm_89 and up read hc_fp8 through the FP8 tensor cores or the pack's own hc8 copies: nothing is synthesized in RAM.
bool hc8_synthesized() { return false; }

}  // namespace basalt::core

#endif  // BASALT_CUDA_CC < 89
