/*
 * SoXR-Poikosoft | Extreme FFT convolution kernels, SSE2 instance (2 lanes).
 * Baseline x86-64: SSE2 only, no FMA; products use Dekker/Veltkamp splitting.
 * LGPL v2.1.
 */
#include <emmintrin.h>
#define ISA_NAME sse2
#define ISA_NAME_STR "sse2"
#define ISA_FMA 0
#define ISA_W 2
#define ISA_VT __m128d
#define ISA_LOAD _mm_load_pd
#define ISA_LOADU _mm_loadu_pd
#define ISA_STORE _mm_store_pd
#define ISA_STOREU _mm_storeu_pd
#define ISA_SET1 _mm_set1_pd
#define ISA_ZERO _mm_setzero_pd
#define ISA_ADD _mm_add_pd
#define ISA_SUB _mm_sub_pd
#define ISA_MUL _mm_mul_pd
#define ISA_TRANSPOSE(a, b) \
  do { __m128d t_ = _mm_unpacklo_pd(a, b); (b) = _mm_unpackhi_pd(a, b); (a) = t_; } while(0)
#define ISA_REVERSE(v) _mm_shuffle_pd((v), (v), 1)
#define ISA_PERM(k) (k)
#define ISA_LOAD_DD(p, hi, lo) \
  do { __m128d a_ = _mm_loadu_pd(p), b_ = _mm_loadu_pd((p) + 2); \
       (hi) = _mm_unpacklo_pd(a_, b_); (lo) = _mm_unpackhi_pd(a_, b_); } while(0)
#include "ddx-kernels.h"
