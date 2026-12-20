/*
 * SoXR-Poikosoft | Extreme FFT convolution kernels, AVX2 + FMA3 instance.
 * 4 lanes; exact products by fused multiply-add (the only unit that may use
 * AVX2/FMA3 for the Extreme DFT).
 * LGPL v2.1.
 */
#include <immintrin.h>
#if defined(__clang__)
#pragma clang attribute push (__attribute__((target("avx2,fma"))), apply_to=function)
#endif
#define ISA_NAME avx2
#define ISA_NAME_STR "avx2"
#define ISA_FMA 1
#define ISA_W 4
#define ISA_VT __m256d
#define ISA_LOAD _mm256_load_pd
#define ISA_LOADU _mm256_loadu_pd
#define ISA_STORE _mm256_store_pd
#define ISA_STOREU _mm256_storeu_pd
#define ISA_SET1 _mm256_set1_pd
#define ISA_ZERO _mm256_setzero_pd
#define ISA_ADD _mm256_add_pd
#define ISA_SUB _mm256_sub_pd
#define ISA_MUL _mm256_mul_pd
#define ISA_FMA3 _mm256_fmadd_pd
#define ISA_FMS3 _mm256_fmsub_pd
#define ISA_FNMA3 _mm256_fnmadd_pd
#define ISA_TRANSPOSE(a, b, c, d) \
  do { \
    __m256d t0_ = _mm256_unpacklo_pd(a, b), t1_ = _mm256_unpackhi_pd(a, b); \
    __m256d t2_ = _mm256_unpacklo_pd(c, d), t3_ = _mm256_unpackhi_pd(c, d); \
    (a) = _mm256_permute2f128_pd(t0_, t2_, 0x20); \
    (b) = _mm256_permute2f128_pd(t1_, t3_, 0x20); \
    (c) = _mm256_permute2f128_pd(t0_, t2_, 0x31); \
    (d) = _mm256_permute2f128_pd(t1_, t3_, 0x31); \
  } while(0)
#define ISA_REVERSE(v) _mm256_permute4x64_pd((v), 0x1B)
#define ISA_PERM(k) ((k) == 1 ? 2 : (k) == 2 ? 1 : (k))
#define ISA_LOAD_DD(p, hi, lo) \
  do { __m256d a_ = _mm256_loadu_pd(p), b_ = _mm256_loadu_pd((p) + 4); \
       (hi) = _mm256_unpacklo_pd(a_, b_); (lo) = _mm256_unpackhi_pd(a_, b_); } while(0)
#include "ddx-kernels.h"
#if defined(__clang__)
#pragma clang attribute pop
#endif
