// src/core/bf16_q8_0.cpp - bf16 -> ggml block_q8_0, the one conversion both the loader and the 0.6/0.7 pack reader
// (pack_compat07.cpp) need. Host only, so it lives in the host-only `model_file` library beside them: the loader is in
// `core`, which links `model_file`, and the pack reader cannot call back into it.
#include "basalt/core/loader.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "basalt/kernels/f16_bits.hpp"

namespace basalt::core {

void quantize_bf16_q8_0(const uint16_t* bf16, uint64_t n, uint8_t* blocks) {
    for (uint64_t b = 0; b < n / 32; ++b) {
        float x[32], amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const uint32_t u = (uint32_t) bf16[b * 32 + (uint64_t) i] << 16;
            std::memcpy(&x[i], &u, 4);
            amax = std::max(amax, std::fabs(x[i]));
        }
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        uint8_t* o = blocks + b * 34;
        const uint16_t dh = basalt::kernels::f16_from_f32(d);
        std::memcpy(o, &dh, 2);
        for (int i = 0; i < 32; ++i) o[2 + i] = (uint8_t) (int8_t) std::round(x[i] * id);
    }
}

}  // namespace basalt::core
