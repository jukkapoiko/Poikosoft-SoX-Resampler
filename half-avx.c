/*
 * SoXR-Poikosoft | Fast32 AVX and Fast64 AVX half-band decimation kernels.
 * AVX only: no FMA3, no AVX2 (multiply and add stay separate instructions).
 * LGPL v2.1, derived from the SoX Resampler Library half-band decimator.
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
#define HF_T float
#define HF_SYM(x) soxr_f32_##x##_avx
#define VT __m256
#define VW 8
#define DW 4
#define V_LOADU(p) _mm256_loadu_ps(p)
#define V_STOREU(p,v) _mm256_storeu_ps(p,v)
#define V_SET1(x) _mm256_set1_ps(x)
#define V_ADD(a,b) _mm256_add_ps(a,b)
#define V_MUL(a,b) _mm256_mul_ps(a,b)
#define V_MADD(a,b,c) _mm256_add_ps(_mm256_mul_ps(a,b),c)
#define HF_DEINT(p,e,o) do { \
    __m128 a_ = _mm_loadu_ps(p), b_ = _mm_loadu_ps((p) + 4); \
    _mm_storeu_ps(e, _mm_shuffle_ps(a_, b_, _MM_SHUFFLE(2,0,2,0))); \
    _mm_storeu_ps(o, _mm_shuffle_ps(a_, b_, _MM_SHUFFLE(3,1,3,1))); } while(0)
#include "half-kernels.h"
#undef HF_T
#undef HF_SYM
#undef VT
#undef VW
#undef DW
#undef V_LOADU
#undef V_STOREU
#undef V_SET1
#undef V_ADD
#undef V_MUL
#undef V_MADD
#undef HF_DEINT

/* ---- Float64, AVX (4 lanes) ------------------------------------------- */
#define HF_T double
#define HF_SYM(x) soxr_f64_##x##_avx
#define VT __m256d
#define VW 4
#define DW 2
#define V_LOADU(p) _mm256_loadu_pd(p)
#define V_STOREU(p,v) _mm256_storeu_pd(p,v)
#define V_SET1(x) _mm256_set1_pd(x)
#define V_ADD(a,b) _mm256_add_pd(a,b)
#define V_MUL(a,b) _mm256_mul_pd(a,b)
#define V_MADD(a,b,c) _mm256_add_pd(_mm256_mul_pd(a,b),c)
#define HF_DEINT(p,e,o) do { \
    __m128d a_ = _mm_loadu_pd(p), b_ = _mm_loadu_pd((p) + 2); \
    _mm_storeu_pd(e, _mm_unpacklo_pd(a_, b_)); \
    _mm_storeu_pd(o, _mm_unpackhi_pd(a_, b_)); } while(0)
#include "half-kernels.h"
#undef HF_T
#undef HF_SYM
#undef VT
#undef VW
#undef DW
#undef V_LOADU
#undef V_STOREU
#undef V_SET1
#undef V_ADD
#undef V_MUL
#undef V_MADD
#undef HF_DEINT

#if defined(__clang__)
#pragma clang attribute pop
#endif
