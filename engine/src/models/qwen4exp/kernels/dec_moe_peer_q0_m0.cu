// src/models/qwen4exp/kernels/dec_moe_peer_q0_m0.cu - the peer window kernel,
// Q2 = false, MIX = false (see dec_moe_peer.hpp).
// clang-format off
#include "dec_moe_prelude.cuh"
#include "dec_moe_peer.hpp"
#include "dec_moe_peer.cuh"
// clang-format on

namespace hosohoso::kernels {
const void *dm_peer_fn_q0_m0() {
  return (const void *)dm_peer_kernel<false, false>;
}
} // namespace hosohoso::kernels
