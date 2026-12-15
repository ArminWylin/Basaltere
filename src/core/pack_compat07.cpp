// src/core/pack_compat07.cpp - see include/basalt/core/pack_compat07.hpp.
#include "basalt/core/pack_compat07.hpp"

#include "basalt/log.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "basalt/platform/file.hpp"

#include <fstream>

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/model_file.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <map>
#include <sstream>

namespace basalt::core {
namespace {

constexpr int kG32 = 32;              // Q8_0's and hc8's group
constexpr int kQ8BlockBytes = 34;     // ggml block_q8_0: one f16 scale, then 32 int8 codes
constexpr uint32_t kGgmlQ8_0 = 8;

// ---- the two numeric tables -------------------------------------------------

/// E4M3FN (bias 7, no infinities; 0x7F and 0xFF are NaN) as float32, built once.
const float* e4m3_table() {
    static float t[256];
    static bool built = false;
    if (!built) {
        for (int b = 0; b < 256; ++b) {
            const float sgn = (b & 0x80) ? -1.0f : 1.0f;
            const int e = (b >> 3) & 0xF, m = b & 0x7;
            float v;
            if (e == 0xF && m == 0x7) v = std::nanf("");
            else if (e == 0) v = ((float) m / 8.0f) * std::ldexp(1.0f, -6);
            else v = (1.0f + (float) m / 8.0f) * std::ldexp(1.0f, e - 7);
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

/// An f16 (the engine's scale format) as float32.
inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    int exp = (int) ((h >> 10) & 0x1Fu);
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) return sign ? -0.0f : 0.0f;
        // subnormal: normalize it
        int e = -14;
        while ((mant & 0x400u) == 0) { mant <<= 1; --e; }
        mant &= 0x3FFu;
        bits = sign | ((uint32_t) (e + 127) << 23) | (mant << 13);
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((uint32_t) (exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

/// The nearest f16 (round to nearest, ties to even), for the scales the engine stores as f16.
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
        if (m == 0x400u) { m = 0; ++exp; }
    }
    if (exp >= 0x1F) return (uint16_t) (sign | 0x7C00u);
    return (uint16_t) (sign | ((uint32_t) exp << 10) | m);
}

// ---- reading ----------------------------------------------------------------

struct SectionReader {
    FileRange range;
    bool read_at(uint64_t off, void* dst, uint64_t n, std::string& err) const {
        return read_range_at(range, off, dst, n, err);
    }
};

bool json_u64(const Json* j, uint64_t& out) {
    if (j == nullptr || !j->is_number()) return false;
    out = j->u64();
    return true;
}

// ---- the synthesis ---------------------------------------------------------

/// One row-scale int8 row as Q8_0 blocks: the codes are copied, the block scale is the row's own scale in f16.
void row_scale_to_q8_0(const int8_t* codes, float row_scale, int64_t cols, uint8_t* out) {
    const uint16_t d = f32_to_f16(row_scale);
    for (int64_t b = 0; b < cols / kG32; ++b) {
        uint8_t* blk = out + b * kQ8BlockBytes;
        std::memcpy(blk, &d, 2);
        std::memcpy(blk + 2, codes + b * kG32, kG32);
    }
}

/// One matrix (f32 values, rows x cols) as hc8's copy: per-32 int8 codes, then `srow` f16 scales a row.
void quantize_hc8(const std::vector<float>& x, int64_t rows, int64_t cols, std::vector<uint8_t>& out) {
    const int64_t srow = ((cols / kG32) + 7) & ~7;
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
            const float sc = f16_to_f32(h);
            for (int i = 0; i < kG32; ++i) {
                float v = sc > 0.0f ? std::nearbyint(g[i] / sc) : 0.0f;
                v = std::min(127.0f, std::max(-127.0f, v));
                q[r * cols + b * kG32 + i] = (int8_t) v;
            }
        }
    }
}

/// One dense.index row: name, file, kind, src_off, ..., ne0, ne1.
struct IndexRow {
    std::string name;
    int kind = 0;
    uint64_t src_off = 0;
    int64_t ne0 = 0, ne1 = 0;
};

/// Both index layouts: `dense.index` (19 fields, the kind a number) and `mtp/dense.index` (name kind rows cols
/// off bytes, the kind a type name like "bf16").
bool parse_index(const std::vector<uint8_t>& text, std::vector<IndexRow>& out, std::string& err) {
    std::string s((const char*) text.data(), text.size());
    std::istringstream in(s);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        std::vector<std::string> tok;
        for (std::string t; ls >> t;) tok.push_back(std::move(t));
        IndexRow r;
        if (tok.size() >= 9 && tok[1].find_first_not_of("0123456789-") == std::string::npos) {
            // dense.index: name file kind src_off src_bytes dst_off dst_bytes ne0 ne1 ...
            r.name = tok[0];
            r.kind = std::stoi(tok[2]);
            r.src_off = std::stoull(tok[3]);
            r.ne0 = std::stoll(tok[7]);
            r.ne1 = std::stoll(tok[8]);
        } else if (tok.size() >= 6) {
            // mtp/dense.index: name kind rows cols off bytes (rows is ne1, cols is ne0)
            r.name = tok[0];
            r.kind = (tok[1] == "bf16" || tok[1] == "BF16") ? 4 : 0;
            r.ne1 = std::stoll(tok[2]);
            r.ne0 = std::stoll(tok[3]);
            r.src_off = std::stoull(tok[4]);
        } else {
            err = "dense index: a row does not parse: " + line.substr(0, 60);
            return false;
        }
        out.push_back(std::move(r));
    }
    return true;
}

const Json* member(const Json& obj, const char* k) { return obj.get(k); }

}  // namespace

bool pack07_present(const ModelFile& mf) {
    const Json& m = mf.meta();
    return member(m, "dense_i8") != nullptr || member(m, "head_i8") != nullptr || member(m, "hc_fp8") != nullptr;
}

namespace {
/// Per pack: the tensors it holds as row-scale int8, in the pack's own coordinates.  Filled once when the virtual GGUF
/// view is built; a loader asks here how to get a tensor's bytes and converts them while it reads them.
struct DenseSources {
    std::string path;                                   ///< the pack these belong to: another pack's tensors miss
    std::map<std::string, RowScaleSource> by_name;
};
DenseSources& sources_slot() {
    static DenseSources s;
    return s;
}

/// One dense tensor the pack holds as int8 with one fp32 scale a row: where its codes and scales are in the pack.
struct DenseEntry {
    std::string name;
    int64_t in = 0, out_rows = 0;
    uint64_t codes_off = 0, scales_off = 0;
    bool head = false;                 ///< the codes of the head start at its section's first byte
    uint64_t out_off = 0, out_bytes = 0;
};

/// The whole conversion of one such plane, in place: codes copied unchanged, the row's scale rounded to f16 once a row.
void row_scale_to_q8_0_rows(const uint8_t* codes, const uint8_t* scales, uint64_t rows, uint64_t in, uint8_t* out) {
    const uint64_t row_out = in / kG32 * kQ8BlockBytes;
    for (uint64_t r = 0; r < rows; ++r) {
        float s;
        std::memcpy(&s, scales + r * 4, 4);
        row_scale_to_q8_0(reinterpret_cast<const int8_t*>(codes) + r * in, s, (int64_t) in, out + r * row_out);
    }
}

}  // namespace

// The payload has no home of its own: the loader reads the pack's int8 plane and converts it as it goes (row_scale.hpp).
void row_scale_to_q8_0_many(const uint8_t* codes, const uint8_t* scales, uint64_t rows, uint64_t in, uint8_t* out) {
    row_scale_to_q8_0_rows(codes, scales, rows, in, out);
}

const RowScaleSource* pack07_row_scale(const std::string& pack_path, const std::string& tensor) {
    const DenseSources& s = sources_slot();
    if (s.path != pack_path) return nullptr;
    const auto hit = s.by_name.find(tensor);
    return hit == s.by_name.end() ? nullptr : &hit->second;
}


bool pack07_dense_tensors(const ModelFile& mf, std::vector<TensorInfo>& out, std::string& err) {
    const std::string tag = "pack07 dense: ";
    (void) tag;
    const Json& m = mf.meta();
    const Json* di8 = member(m, "dense_i8");
    const Json* hd8 = member(m, "head_i8");
    if (di8 == nullptr && hd8 == nullptr) return true;
    const ModelFile::Section* sec = mf.find("dense_i8");
    if (di8 != nullptr && sec == nullptr) { err = mf.path() + ": meta.dense_i8 without a dense_i8 section"; return false; }
    const FileRange range = mf.range("dense_i8");

    // The converted bytes are a *cache*, not a copy: the payload is a pure function of the pack's meta and its int8
    // planes, so it is built once at a deterministic path and reused.  Every open validates it against the pack's size,
    // its last write time and the plan below, and only a mismatch rebuilds it — a load that finds it valid writes
    // nothing at all.  It is mapped read-only, so the conversion costs page cache and never resident memory.
    std::vector<DenseEntry> entries;
    uint64_t payload = 0;
    auto plan = [&](std::string name, uint64_t in, uint64_t out_rows, uint64_t codes_off, uint64_t scales_off,
                    bool head) -> bool {
        if (in == 0 || out_rows == 0 || in % kG32) {
            err = name + ": " + std::to_string(in) + " columns are not a whole number of " + std::to_string(kG32);
            return false;
        }
        DenseEntry e;
        e.name = std::move(name);
        e.in = (int64_t) in;
        e.out_rows = (int64_t) out_rows;
        e.codes_off = codes_off;
        e.scales_off = scales_off;
        e.head = head;
        e.out_off = payload;
        e.out_bytes = in * out_rows / kG32 * kQ8BlockBytes;
        payload += e.out_bytes;
        entries.push_back(std::move(e));
        return true;
    };

    if (di8 != nullptr) {
        const Json* ts = member(*di8, "tensors");
        if (ts == nullptr || !ts->is_object()) { err = mf.path() + ": meta.dense_i8 has no tensors"; return false; }
        for (const auto& [name, rec] : ts->members) {
            uint64_t in = 0, out_rows = 0, off = 0, soff = 0;
            if (!json_u64(member(rec, "in"), in) || !json_u64(member(rec, "out"), out_rows) ||
                !json_u64(member(rec, "offset"), off) || !json_u64(member(rec, "scales_offset"), soff)) {
                err = mf.path() + ": meta.dense_i8['" + name + "'] is malformed";
                return false;
            }
            if (!plan(name, in, out_rows, off, soff, false)) return false;
        }
    }
    if (hd8 != nullptr) {
        uint64_t in = 0, out_rows = 0, soff = 0;
        if (!json_u64(member(*hd8, "in"), in) || !json_u64(member(*hd8, "out"), out_rows) ||
            !json_u64(member(*hd8, "scales_offset"), soff)) {
            err = mf.path() + ": meta.head_i8 is malformed";
            return false;
        }
        if (!plan("output.weight", in, out_rows, 0, soff, true)) return false;
    }
    if (entries.empty()) return true;

    // what the GGUF view serves: the converted plan, in plan order (offsets are the payload's)
    for (const DenseEntry& e : entries) {
        TensorInfo ti;
        ti.name = e.name;
        ti.shape = {(uint64_t) e.in, (uint64_t) e.out_rows};
        ti.type = kGgmlQ8_0;
        ti.offset = 0;   // made while loading: pack07_row_scale says how
        out.push_back(std::move(ti));
    }

    DenseSources& slot = sources_slot();
    slot.path = mf.path();
    slot.by_name.clear();
    for (const DenseEntry& e : entries) {
        const FileRange from = e.head ? mf.range("head_i8") : range;
        RowScaleSource rs;
        rs.in = (uint64_t) e.in;
        rs.rows = (uint64_t) e.out_rows;
        rs.codes_off = from.offset + e.codes_off;
        rs.scales_off = from.offset + e.scales_off;
        rs.row_out = rs.in / kG32 * kQ8BlockBytes;
        slot.by_name[e.name] = rs;
    }
    basalt::log::info("basalt pack07",
                      "%zu dense tensors load as Q8_0 straight from the pack (%.2f GiB), nothing written",
                      entries.size(), (double) payload / (1024.0 * 1024.0 * 1024.0));
    return true;
}

bool pack07_hc8(const ModelFile& mf, std::string& err) {
    const std::string tag = "pack07 hc8: ";
    if (mf.find("hc8") != nullptr) return true;                    // already this engine's form
    const Json& m = mf.meta();
    const Json* fp8 = member(m, "hc_fp8");
    if (fp8 == nullptr || mf.find("hc_fp8") == nullptr) return true;
    const Json* fts = member(*fp8, "tensors");
    if (fts == nullptr || !fts->is_object()) { err = mf.path() + ": meta.hc_fp8 has no tensors"; return false; }
    const float* e4 = e4m3_table();
    const FileRange fp8_range = mf.range("hc_fp8");

    std::map<std::string, Hc8Copy> table;
    std::vector<float> values;

    // -- the down/up matrices: E4M3 codes, one BF16 scale a row
    for (const auto& [name, rec] : fts->members) {
        uint64_t rows = 0, cols = 0, coff = 0, soff = 0;
        if (!json_u64(member(rec, "rows"), rows) || !json_u64(member(rec, "cols"), cols) ||
            !json_u64(member(rec, "codes"), coff) || !json_u64(member(rec, "scales"), soff)) {
            err = mf.path() + ": meta.hc_fp8['" + name + "'] is malformed";
            return false;
        }
        if (cols % kG32) { err = name + ": columns are not a whole number of " + std::to_string(kG32); return false; }
        std::vector<uint8_t> codes((size_t) (rows * cols));
        std::vector<uint16_t> scales((size_t) rows);
        if (!read_range_at(fp8_range, coff, codes.data(), codes.size(), err)) return false;
        if (!read_range_at(fp8_range, soff, scales.data(), rows * 2, err)) return false;
        values.resize((size_t) (rows * cols));
        for (uint64_t r = 0; r < rows; ++r) {
            const float s = bf16_to_f32(scales[(size_t) r]);
            const uint8_t* c = codes.data() + r * cols;
            float* w = values.data() + r * cols;
            for (uint64_t i = 0; i < cols; ++i) w[i] = e4[c[i]] * s;
        }
        Hc8Copy copy;
        copy.name = name;
        copy.rows = (uint32_t) rows;
        copy.cols = (uint32_t) cols;
        copy.srow = (uint32_t) (((cols / kG32) + 7) & ~7ull);
        quantize_hc8(values, (int64_t) rows, (int64_t) cols, copy.data);
        table.emplace(name, std::move(copy));
    }

    // -- the injection matrices: BF16 rows of `dense` (the layer ones) and of `mtp/dense` (the draft layer's)
    struct Source {
        const char* index = nullptr;
        const char* data = nullptr;
        const char* suffix = nullptr;
        bool prefix_mtp = false;
    };
    const Source sources[] = {{"dense.index", "dense", ".hc_attn_inject.weight", false},
                              {"dense.index", "dense", ".hc_ffn_inject.weight", false},
                              {"mtp/dense.index", "mtp/dense", ".block_inject_weight.weight", true}};
    for (const Source& src : sources) {
        std::vector<uint8_t> text;
        std::string ierr;
        if (!mf.read(src.index, text, ierr)) { err.clear(); continue; }              // no draft layer: not an error
        std::vector<IndexRow> rows_seen;
        if (!parse_index(text, rows_seen, err)) return false;
        for (const IndexRow& r : rows_seen) {
            if (r.kind != 4) continue;                             // BF16 rows only
            const bool suffix = r.name.size() >= std::strlen(src.suffix) &&
                                r.name.compare(r.name.size() - std::strlen(src.suffix), std::strlen(src.suffix),
                                               src.suffix) == 0;
            if (!suffix) continue;
            if (r.ne0 % kG32 || r.ne0 <= 0 || r.ne1 <= 0) continue;
            std::vector<uint16_t> raw((size_t) (r.ne0 * r.ne1));
            if (!read_range_at(mf.range(src.data), r.src_off, raw.data(), raw.size() * 2, err)) return false;
            values.resize(raw.size());
            for (size_t i = 0; i < raw.size(); ++i) values[i] = bf16_to_f32(raw[i]);
            Hc8Copy copy;
            // the draft layer's matrices are keyed "mtp." + their mtp/dense name (the index holds the short name)
            copy.name = (src.prefix_mtp ? std::string("mtp.") : std::string()) + r.name;
            copy.rows = (uint32_t) r.ne1;
            copy.cols = (uint32_t) r.ne0;
            copy.srow = (uint32_t) (((r.ne0 / kG32) + 7) & ~7ll);
            quantize_hc8(values, r.ne1, r.ne0, copy.data);
            table.emplace(copy.name, std::move(copy));
        }
    }
    if (table.empty()) { err = "pack07: no hyper-connection matrix could be built in " + mf.path(); return false; }
    hc8_set_table(std::move(table));
    return true;
}


// ---- the block-diffusion drafter -------------------------------------------------

namespace {

Json jint(int64_t v) {
    Json j;
    j.type = Json::Type::Int;
    j.neg = v < 0;
    j.u = (uint64_t) (v < 0 ? -v : v);
    return j;
}
Json jfloat(double v) {
    Json j;
    j.type = Json::Type::Float;
    j.f = v;
    return j;
}
Json jstr(std::string v) {
    Json j;
    j.type = Json::Type::String;
    j.s = std::move(v);
    return j;
}
Json jarr(const std::vector<int64_t>& v) {
    Json j;
    j.type = Json::Type::Array;
    j.count = v.size();
    for (int64_t x : v) j.items.push_back(jint(x));
    return j;
}

/// The engine's tensor name for one of the pack's, or empty when the pack has no such tensor.
std::string drafter_name(const std::string& engine_name) {
    static const std::pair<const char*, const char*> kFixed[] = {
        {"selector.hidden.weight", "candidate_selector.hidden_projection.weight"},
        {"selector.pred", "candidate_selector.predecessor_codebook"},
        {"selector.succ", "candidate_selector.successor_codebook"},
        {"hidden_norm.weight", "hidden_norm.weight"},
        {"norm.weight", "norm.weight"},
    };
    for (const auto& [a, b] : kFixed)
        if (engine_name == a) return b;
    static const std::pair<const char*, const char*> kLayer[] = {
        {"attn_q.weight", "self_attn.q_proj.weight"},
        {"attn_k.weight", "self_attn.k_proj.weight"},
        {"attn_v.weight", "self_attn.v_proj.weight"},
        {"attn_output.weight", "self_attn.o_proj.weight"},
        {"attn_norm.weight", "input_layernorm.weight"},
        {"ffn_norm.weight", "post_attention_layernorm.weight"},
        {"attn_q_norm.weight", "self_attn.q_norm.weight"},
        {"attn_k_norm.weight", "self_attn.k_norm.weight"},
        {"attn_conv.weight", "attention_conv.kernel_projection.weight"},
        {"attn_conv.base", "attention_conv.base_kernel"},
        {"ffn_conv.weight", "mlp_conv.kernel_projection.weight"},
        {"ffn_conv.base", "mlp_conv.base_kernel"},
        {"ffn_gate.weight", "mlp.gate_proj.weight"},
        {"ffn_up.weight", "mlp.up_proj.weight"},
        {"ffn_down.weight", "mlp.down_proj.weight"},
    };
    if (engine_name.rfind("blk.", 0) != 0) return {};
    const size_t dot = engine_name.find('.', 4);
    if (dot == std::string::npos) return {};
    const std::string layer = engine_name.substr(4, dot - 4), rest = engine_name.substr(dot + 1);
    for (const auto& [a, b] : kLayer)
        if (rest == a) return "layers." + layer + "." + b;
    return {};
}

}  // namespace

const Pack07Drafter* pack07_drafter(const ModelFile& mf) {
    static std::map<std::string, std::unique_ptr<Pack07Drafter>> cache;
    const auto hit = cache.find(mf.path());
    if (hit != cache.end()) return hit->second.get();
    const Json& m = mf.meta();
    const Json* df = m.get("dflash2");
    if (df == nullptr || !df->is_object() || mf.find("dflash2") == nullptr || mf.find("dflash2/data") != nullptr)
        return nullptr;                                        // no 0.7 drafter (or this engine's own form)
    const Json* ts = df->get("tensors");
    if (ts == nullptr || !ts->is_object()) return nullptr;

    auto out = std::make_unique<Pack07Drafter>();
    out->section = mf.range("dflash2");
    std::vector<uint8_t> sec_bytes;
    {
        std::string err;
        if (!mf.read("dflash2", sec_bytes, err)) return nullptr;
    }
    auto slice = [&](const Json* t) -> const uint8_t* {
        const Json* o = t->get("offset"), *n = t->get("bytes");
        if (o == nullptr || n == nullptr) return nullptr;
        return o->u64() + n->u64() <= sec_bytes.size() ? sec_bytes.data() + o->u64() : nullptr;
    };

    out->meta.type = Json::Type::Object;
    auto num = [&](const char* out_key, const char* in_key, double def = 0.0, bool is_int = true) {
        const Json* j = df->get(in_key);
        const double v = (j && j->is_number()) ? j->num() : def;
        out->meta.members[out_key] = is_int ? jint((int64_t) v) : jfloat(v);
    };
    num("n_layers", "layers");
    num("intermediate_size", "ff");
    num("n_head", "heads");
    num("n_head_kv", "kv_heads");
    num("head_dim", "head_dim");
    num("sliding_window", "window");
    num("block_size", "block");
    num("selector_rank", "rank");
    num("selector_top_k", "top_k");
    num("conv_group_size", "conv_group");
    num("mask_token_id", "mask_token_id");
    num("conv_kernel_size", "conv_kernel", 2);
    num("logit_softcap", "logit_softcap", 0.0, false);
    num("rms_norm_eps", "eps", 1e-6, false);
    num("rope_theta", "rope_theta", 1e7, false);
    {
        const Json* c = df->get("causal");
        out->meta.members["is_causal"] = jint(c && c->b ? 1 : 0);
    }
    {   // the hidden width: the pack's `layers` say nothing, its fc rows do
        const Json* fc = ts->get("fc.weight");
        const Json* sh = fc != nullptr ? fc->get("shape") : nullptr;
        out->meta.members["hidden_size"] = jint(sh != nullptr && sh->items.size() == 2 ? (int64_t) sh->items[0].u64() : 2048);
    }
    {
        const Json* tl = df->get("target_layers");
        std::vector<int64_t> v;
        if (tl != nullptr && tl->is_array())
            for (const Json& it : tl->items) v.push_back(it.i64());
        out->meta.members["target_layer_ids"] = jarr(v);
    }

    const int n_layers = (int) out->meta.get("n_layers")->i64();
    const int64_t hidden = out->meta.get("hidden_size")->i64();
    const int n_fc = (int) out->meta.get("target_layer_ids")->items.size();

    Json& table = out->meta.members["tensors"];
    table.type = Json::Type::Object;
    auto add = [&](const std::string& name, int64_t ne0, int64_t ne1, int type_id, std::vector<uint8_t> bytes) {
        Json e;
        e.type = Json::Type::Object;
        const char* tn = type_id == 8 ? "Q8_0" : type_id == 30 ? "BF16" : "F32";
        e.members["type"] = jstr(tn);
        e.members["type_id"] = jint(type_id);
        e.members["shape"] = jarr({ne0, ne1});
        e.members["bytes"] = jint((int64_t) bytes.size());
        e.members["offset"] = jint(0);
        out->blobs.emplace(name, std::move(bytes));
        table.members[name] = std::move(e);
    };
    // a BF16 row widened to the f32 the engine's norms and bases are
    auto widen = [](const uint8_t* src, uint64_t n) {
        std::vector<uint8_t> out(n * 4);
        for (uint64_t i = 0; i < n; ++i) {
            const float f = bf16_to_f32(((const uint16_t*) src)[i]);
            std::memcpy(out.data() + i * 4, &f, 4);
        }
        return out;
    };

    std::vector<std::string> engine_names;
    for (int l = 0; l < n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        for (const char* s : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "ffn_gate.weight",
                              "ffn_up.weight", "ffn_down.weight", "attn_conv.weight", "ffn_conv.weight", "attn_norm.weight",
                              "ffn_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight", "attn_conv.base", "ffn_conv.base"})
            engine_names.push_back(p + s);
    }
    for (const char* s : {"selector.hidden.weight", "selector.pred", "selector.succ", "hidden_norm.weight", "norm.weight"})
        engine_names.push_back(s);
    for (int j = 0; j < n_fc; ++j) engine_names.push_back("fc." + std::to_string(j) + ".weight");

    for (const std::string& en : engine_names) {
        bool fc_slice = en.rfind("fc.", 0) == 0 && en.size() > 8;
        const std::string pn = fc_slice ? std::string("fc.weight") : drafter_name(en);
        const Json* t = pn.empty() ? nullptr : ts->get(pn);
        if (t == nullptr) return nullptr;                      // not a pack we can read
        const Json* sh = t->get("shape");
        const Json* tp = t->get("type");
        const uint8_t* src = slice(t);
        if (sh == nullptr || tp == nullptr || src == nullptr) return nullptr;
        // a 2-D shape is a matrix; the pack's 1-D norms and its [2,2,hidden] conv bases are one vector
        int64_t rows = 1, cols = 1;
        if (sh->items.size() == 2) {
            rows = (int64_t) sh->items[0].u64();
            cols = (int64_t) sh->items[1].u64();
        } else {
            rows = 1;
            for (const Json& d : sh->items) rows *= (int64_t) d.u64();
            cols = 1;
        }
        const std::string type = tp->s;
        if (fc_slice) {
            // fc.<j>.weight is a 2048-wide column slice of the pack's single [rows][n_fc*hidden] fc.weight; in
            // Q8_0 each row is 34-byte blocks, so a slice is whole blocks per row and stays contiguous
            const int j = std::stoi(en.substr(3));
            const int64_t nb_row = cols / kG32 * kQ8BlockBytes, take = hidden / kG32 * kQ8BlockBytes;
            std::vector<uint8_t> slice_bytes((size_t) (rows * take));
            for (int64_t r = 0; r < rows; ++r)
                std::memcpy(slice_bytes.data() + r * take, src + r * nb_row + j * take, (size_t) take);
            add(en, hidden, rows, 8, std::move(slice_bytes));
        } else if (type == "Q8_0") {
            const uint64_t n = t->get("bytes")->u64();
            add(en, cols, rows, 8, std::vector<uint8_t>(src, src + n));
        } else if (type == "BF16" && cols == 1) {
            add(en, rows, 1, 2, widen(src, (uint64_t) rows));             // a norm or a conv base: f32
        } else if (type == "BF16" && en.find("_conv.weight") != std::string::npos) {
            std::vector<uint8_t> q8((size_t) (rows * cols / kG32 * kQ8BlockBytes));
            quantize_bf16_q8_0((const uint16_t*) src, (uint64_t) rows * cols, q8.data());
            add(en, cols, rows, 8, std::move(q8));                        // the conv projection: Q8_0
        } else if (type == "BF16") {
            const uint64_t n = t->get("bytes")->u64();
            add(en, cols, rows, 30, std::vector<uint8_t>(src, src + n));   // the codebooks: kept
        } else {
            return nullptr;
        }
    }
    cache[mf.path()] = std::move(out);
    return cache[mf.path()].get();
}

}  // namespace basalt::core
