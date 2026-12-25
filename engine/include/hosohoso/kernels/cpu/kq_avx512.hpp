// include/hosohoso/kernels/cpu/kq_avx512.hpp - AVX-512 two-row multi-token Q4_K
// expert rows, bit-exact per token with the AVX-2 kernel and ggml-cpu's
// vec_dot.  See src/kernels/cpu/kq_avx512.cpp.
#pragma once

#include <cstddef>
#include <cstdint>

namespace hosohoso::kernels::cpu {

/// out[t][r] = w_r . a[t], rows [r0, r1), for Q4_K rows of n values (n a
/// multiple of 256).
void kq512_q4k_rows(const uint8_t *w, size_t row_bytes, int n,
                    const void *const *act, int nt, float *const *out, int r0,
                    int r1);

} // namespace hosohoso::kernels::cpu
