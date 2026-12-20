/*
 * SoXR-Poikosoft | Fast32 AVX and Fast64 AVX polyphase FIR kernels.
 * AVX only: no FMA3, no AVX2 (multiply and add stay separate instructions).
 * LGPL v2.1, derived from the SoX Resampler Library polyphase FIR.
 */
#include <assert.h>
#include <stdint.h>
#include <string.h>
#include <immintrin.h>
#include "soxr-config.h"
#include "internal.h"
#include "cr.h"
#if defined(__clang__)
#pragma clang attribute push (__attribute__((target("avx"))), apply_to=function)
#endif

/* ---- Float32, AVX (8 lanes) ------------------------------------------- */
static __inline float f32_hsum(__m256 a) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  return _mm_cvtss_f32(s);
}
static __inline void f32_reduce4(__m256 a0, __m256 a1, __m256 a2, __m256 a3, float * out) {
  __m256 h01 = _mm256_hadd_ps(a0, a1), h23 = _mm256_hadd_ps(a2, a3);
  __m256 h = _mm256_hadd_ps(h01, h23);
  _mm_storeu_ps(out, _mm_add_ps(_mm256_castps256_ps128(h), _mm256_extractf128_ps(h, 1)));
}
#define FIR_T float
#define FIR_SYM(x) soxr_f32_##x##_avx
#define VT __m256
#define VW 8
#define V_ZERO() _mm256_setzero_ps()
#define V_LOAD(p) _mm256_load_ps(p)
#define V_LOADU(p) _mm256_loadu_ps(p)
#define V_SET1(x) _mm256_set1_ps(x)
#define V_ADD(a,b) _mm256_add_ps(a,b)
#define V_MADD(a,b,c) _mm256_add_ps(_mm256_mul_ps(a,b),c)
#define V_REDUCE1(a) f32_hsum(a)
#define V_REDUCE4(a,b,c,d,o) f32_reduce4(a,b,c,d,o)
#include "fir-kernels.h"
#undef FIR_T
#undef FIR_SYM
#undef VT
#undef VW
#undef V_ZERO
#undef V_LOAD
#undef V_LOADU
#undef V_SET1
#undef V_ADD
#undef V_MADD
#undef V_REDUCE1
#undef V_REDUCE4

/* ---- Float64, AVX (4 lanes) ------------------------------------------- */
static __inline double f64_hsum(__m256d a) {
  __m128d s = _mm_add_pd(_mm256_castpd256_pd128(a), _mm256_extractf128_pd(a, 1));
  return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
}
static __inline void f64_reduce4(__m256d a0, __m256d a1, __m256d a2, __m256d a3, double * out) {
  __m256d h01 = _mm256_hadd_pd(a0, a1), h23 = _mm256_hadd_pd(a2, a3);
  _mm256_storeu_pd(out, _mm256_add_pd(_mm256_permute2f128_pd(h01, h23, 0x20),
                                      _mm256_permute2f128_pd(h01, h23, 0x31)));
}
#define FIR_T double
#define FIR_SYM(x) soxr_f64_##x##_avx
#define VT __m256d
#define VW 4
#define V_ZERO() _mm256_setzero_pd()
#define V_LOAD(p) _mm256_load_pd(p)
#define V_LOADU(p) _mm256_loadu_pd(p)
#define V_SET1(x) _mm256_set1_pd(x)
#define V_ADD(a,b) _mm256_add_pd(a,b)
#define V_MADD(a,b,c) _mm256_add_pd(_mm256_mul_pd(a,b),c)
#define V_REDUCE1(a) f64_hsum(a)
#define V_REDUCE4(a,b,c,d,o) f64_reduce4(a,b,c,d,o)
#include "fir-kernels.h"
#undef FIR_T
#undef FIR_SYM
#undef VT
#undef VW
#undef V_ZERO
#undef V_LOAD
#undef V_LOADU
#undef V_SET1
#undef V_ADD
#undef V_MADD
#undef V_REDUCE1
#undef V_REDUCE4

#if defined(__clang__)
#pragma clang attribute pop
#endif
