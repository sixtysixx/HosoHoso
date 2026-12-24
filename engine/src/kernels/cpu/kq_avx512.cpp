// src/kernels/cpu/kq_avx512.cpp - AVX-512 multi-token Q4_K expert rows, two rows per pass.  Each 512-bit lane pair
// widens the AVX-2 chain: the low 256 bits hold row r and the high 256 bits hold row r+1, so both rows do the same
// maddubs / madd integer work with one instruction and the activation load is shared.  Each row's lane order, block
// accumulation, float FMA and horizontal sum match q4k_dot in kq_avx2.cpp bit for bit.
#include "hosohoso/kernels/cpu/kq_avx512.hpp"

#include "hosohoso/ggml/ggml.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "hosohoso/ggml/ggml_common.h"

#include <immintrin.h>

#include <cstring>

namespace hosohoso::kernels::cpu {
namespace {

constexpr int MAXT = 8;

inline float h2f(ggml_half h) {
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) u)));
}
inline float half_at(const void* block, int i) {
    ggml_half h;
    std::memcpy(&h, (const uint8_t*) block + 2 * i, 2);
    return h2f(h);
}
inline float hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}
inline float hsum_float_4(__m128 m) {
    m = _mm_add_ps(m, _mm_movehl_ps(m, m));
    m = _mm_add_ss(m, _mm_movehdup_ps(m));
    return _mm_cvtss_f32(m);
}

inline __m512i combine256(__m256i lo, __m256i hi) {
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}
inline __m512 combine256_ps(__m256 lo, __m256 hi) {
    return _mm512_castsi512_ps(combine256(_mm256_castps_si256(lo), _mm256_castps_si256(hi)));
}

// one 16-byte lane of the scale shuffle mask for each of the 8 half-blocks
alignas(16) const uint8_t k_shuffle_k4_lane[8][16] = {
    {0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1},
    {2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3},
    {4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5},
    {6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7},
    {8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9},
    {10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11},
    {12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13},
    {14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15},
};
inline __m512i scales_shuffle(int i) {
    return _mm512_broadcast_i32x4(_mm_load_si128((const __m128i*) k_shuffle_k4_lane[i]));
}

// the scale and min decode of q4k_dot in kq_avx2.cpp
inline void q4k_scales(const block_q4_K& x, __m128i& mins, __m256i& scales) {
    static const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    uint32_t utmp[4];
    std::memcpy(utmp, x.scales, 12);
    utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    const uint32_t uaux = utmp[1] & kmask1;
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[2] = uaux;
    utmp[0] &= kmask1;
    const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32((int) utmp[3], (int) utmp[2],
                                                                       (int) utmp[1], (int) utmp[0]));
    mins = _mm256_extracti128_si256(mins_and_scales, 1);
    const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
    scales = _mm256_insertf128_si256(_mm256_castsi128_si256(sc128), sc128, 1);
}

template<int NT>
inline void q4k_pair_dot(const block_q4_K* xa, const block_q4_K* xb, int nb, const void* const* act, float* resa,
                         float* resb) {
    const __m512i m4 = _mm512_set1_epi8(0xF);
    __m512 acc[NT];
    __m256 acc_m[NT];
    for (int t = 0; t < NT; ++t) {
        acc[t] = _mm512_setzero_ps();
        acc_m[t] = _mm256_setzero_ps();
    }
    for (int i = 0; i < nb; ++i) {
        const float xda = half_at(&xa[i], 0), xdmina = half_at(&xa[i], 1);
        const float xdb = half_at(&xb[i], 0), xdminb = half_at(&xb[i], 1);
        __m128i minsa, minsb;
        __m256i scalesa, scalesb;
        q4k_scales(xa[i], minsa, scalesa);
        q4k_scales(xb[i], minsb, scalesb);
        const __m256i mins256 = _mm256_inserti128_si256(_mm256_castsi128_si256(minsa), minsb, 1);
        const __m512i scales512 = combine256(scalesa, scalesb);
        __m512i sumi[NT];
        for (int t = 0; t < NT; ++t) {
            const block_q8_K* y = (const block_q8_K*) act[t] + i;
            const float d = y->d;
            const __m256i q8sums = _mm256_loadu_si256((const __m256i*) y->bsums);
            const __m128i q8s =
                _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
            const __m256i q8s256 = _mm256_inserti128_si256(_mm256_castsi128_si256(q8s), q8s, 1);
            const __m256i prod = _mm256_madd_epi16(mins256, q8s256);
            const __m256 dmin = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_set1_ps(-d * xdmina)),
                                                      _mm_set1_ps(-d * xdminb), 1);
            acc_m[t] = _mm256_fmadd_ps(dmin, _mm256_cvtepi32_ps(prod), acc_m[t]);
            sumi[t] = _mm512_setzero_si512();
        }
        for (int j = 0; j < QK_K / 64; ++j) {
            const __m256i qa = _mm256_loadu_si256((const __m256i*) (xa[i].qs + j * 32));
            const __m256i qb = _mm256_loadu_si256((const __m256i*) (xb[i].qs + j * 32));
            const __m512i raw = combine256(qa, qb);
            {
                const __m512i q4l = _mm512_and_si512(raw, m4);
                const __m512i sc = _mm512_shuffle_epi8(scales512, scales_shuffle(2 * j));
                for (int t = 0; t < NT; ++t) {
                    const __m256i q8l = _mm256_loadu_si256(
                        (const __m256i*) (((const block_q8_K*) act[t] + i)->qs + j * 64));
                    sumi[t] = _mm512_add_epi32(
                        sumi[t], _mm512_madd_epi16(sc, _mm512_maddubs_epi16(q4l, _mm512_broadcast_i64x4(q8l))));
                }
            }
            {
                const __m512i q4h = _mm512_and_si512(_mm512_srli_epi16(raw, 4), m4);
                const __m512i sc = _mm512_shuffle_epi8(scales512, scales_shuffle(2 * j + 1));
                for (int t = 0; t < NT; ++t) {
                    const __m256i q8h = _mm256_loadu_si256(
                        (const __m256i*) (((const block_q8_K*) act[t] + i)->qs + j * 64 + 32));
                    sumi[t] = _mm512_add_epi32(
                        sumi[t], _mm512_madd_epi16(sc, _mm512_maddubs_epi16(q4h, _mm512_broadcast_i64x4(q8h))));
                }
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float d = ((const block_q8_K*) act[t] + i)->d;
            const __m512 dv = combine256_ps(_mm256_set1_ps(d * xda), _mm256_set1_ps(d * xdb));
            acc[t] = _mm512_fmadd_ps(dv, _mm512_cvtepi32_ps(sumi[t]), acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        const __m256 alo = _mm512_castps512_ps256(acc[t]);
        const __m256 ahi = _mm512_extractf32x8_ps(acc[t], 1);
        const __m128 mlo = _mm256_castps256_ps128(acc_m[t]);
        const __m128 mhi = _mm256_extractf128_ps(acc_m[t], 1);
        resa[t] = hsum_float_8(alo) + hsum_float_4(mlo);
        resb[t] = hsum_float_8(ahi) + hsum_float_4(mhi);
    }
}

template<int NT>
void q4k_rows_nt(const uint8_t* w, size_t row_bytes, int nb, const void* const* act, float* const* out, int r0,
                 int r1) {
    int r = r0;
    for (; r + 1 < r1; r += 2) {
        float sa[NT], sb[NT];
        q4k_pair_dot<NT>((const block_q4_K*) (w + (size_t) r * row_bytes),
                         (const block_q4_K*) (w + (size_t) (r + 1) * row_bytes), nb, act, sa, sb);
        for (int t = 0; t < NT; ++t) {
            out[t][r] = sa[t];
            out[t][r + 1] = sb[t];
        }
    }
    if (r < r1) {
        // an odd tail row runs as a pair with itself; only the first result is stored
        float sa[NT], sb[NT];
        const block_q4_K* row = (const block_q4_K*) (w + (size_t) r * row_bytes);
        q4k_pair_dot<NT>(row, row, nb, act, sa, sb);
        for (int t = 0; t < NT; ++t) out[t][r] = sa[t];
    }
}

}  // namespace

void kq512_q4k_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                    int r0, int r1) {
    if (nt <= 0 || r0 >= r1 || n <= 0 || n % QK_K != 0) return;
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt; t0 += MAXT) {
        const int m = nt - t0 < MAXT ? nt - t0 : MAXT;
        const void* const* a = act + t0;
        float* const* o = out + t0;
        switch (m) {
            case 1: q4k_rows_nt<1>(w, row_bytes, nb, a, o, r0, r1); break;
            case 2: q4k_rows_nt<2>(w, row_bytes, nb, a, o, r0, r1); break;
            case 3: q4k_rows_nt<3>(w, row_bytes, nb, a, o, r0, r1); break;
            case 4: q4k_rows_nt<4>(w, row_bytes, nb, a, o, r0, r1); break;
            case 5: q4k_rows_nt<5>(w, row_bytes, nb, a, o, r0, r1); break;
            case 6: q4k_rows_nt<6>(w, row_bytes, nb, a, o, r0, r1); break;
            case 7: q4k_rows_nt<7>(w, row_bytes, nb, a, o, r0, r1); break;
            case 8: q4k_rows_nt<8>(w, row_bytes, nb, a, o, r0, r1); break;
            default: break;
        }
    }
}

}  // namespace hosohoso::kernels::cpu
