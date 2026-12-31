// src/models/qwen4exp/kernels/dec_moe_peer_exl3.cu - the peer window kernel for packs with EXL3/STQ experts (see dec_moe_peer.hpp).
#include "dec_moe_prelude.cuh"
#define DM_PEER_EXL3 1
#include "dec_moe_peer_exl3.cuh"
#include "dec_moe_peer.cuh"
#include "dec_moe_peer.hpp"

namespace basalt::kernels {
const void* dm_peer_fn_exl3() { return (const void*) dm_peer_kernel<true, false, true>; }
// the kernel's per-warp band staging (dec_moe_peer.cuh's exl_wsmem), taken from the dynamic shared memory
int dm_peer_exl_smem() { return 8 * 2 * 4 * 32 * (int) sizeof(uint32_t); }
}  // namespace basalt::kernels
