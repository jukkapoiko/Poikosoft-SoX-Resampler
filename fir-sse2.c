/*
 * SoXR-Poikosoft | Fast32 SSE and Fast64 SSE2 polyphase FIR kernels.
 * Baseline x86-64 translation unit: SSE/SSE2 instructions only (no VEX, no FMA).
 * LGPL v2.1, derived from the SoX Resampler Library polyphase FIR.
 */
#include <assert.h>
#include <stdint.h>
#include <string.h>
#include <emmintrin.h>
#include "soxr-config.h"
#include "internal.h"
#include "cr.h"

/* ---- Float32, SSE (4 lanes) ------------------------------------------- */
static __inline float f32_hsum(__m128 b) {
  __m128 t = _mm_add_ps(_mm_movehl_ps(b, b), b);
  t = _mm_add_ss(t, _mm_shuffle_ps(t, t, 1));
  return _mm_cvtss_f32(t);
}
static __inline void f32_reduce4(__m128 s0, __m128 s1, __m128 s2, __m128 s3, float * out) {
  __m128 t0 = _mm_unpacklo_ps(s0, s1), t1 = _mm_unpackhi_ps(s0, s1);
  __m128 t2 = _mm_unpacklo_ps(s2, s3), t3 = _mm_unpackhi_ps(s2, s3);
  __m128 u0 = _mm_add_ps(t0, t1), u1 = _mm_add_ps(t2, t3);
  _mm_storeu_ps(out, _mm_add_ps(_mm_movelh_ps(u0, u1), _mm_movehl_ps(u1, u0)));
}
#define FIR_T float
#define FIR_SYM(x) soxr_f32_##x##_sse
#define VT __m128
#define VW 4
#define V_ZERO() _mm_setzero_ps()
#define V_LOAD(p) _mm_load_ps(p)
#define V_LOADU(p) _mm_loadu_ps(p)
#define V_SET1(x) _mm_set1_ps(x)
#define V_ADD(a,b) _mm_add_ps(a,b)
#define V_MADD(a,b,c) _mm_add_ps(_mm_mul_ps(a,b),c)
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

/* ---- Float64, SSE2 (2 lanes) ------------------------------------------ */
static __inline double f64_hsum(__m128d a) {
  return _mm_cvtsd_f64(_mm_add_sd(a, _mm_unpackhi_pd(a, a)));
}
static __inline void f64_reduce4(__m128d a0, __m128d a1, __m128d a2, __m128d a3, double * out) {
  _mm_storeu_pd(out,     _mm_add_pd(_mm_unpacklo_pd(a0, a1), _mm_unpackhi_pd(a0, a1)));
  _mm_storeu_pd(out + 2, _mm_add_pd(_mm_unpacklo_pd(a2, a3), _mm_unpackhi_pd(a2, a3)));
}
#define FIR_T double
#define FIR_SYM(x) soxr_f64_##x##_sse2
#define VT __m128d
#define VW 2
#define V_ZERO() _mm_setzero_pd()
#define V_LOAD(p) _mm_load_pd(p)
#define V_LOADU(p) _mm_loadu_pd(p)
#define V_SET1(x) _mm_set1_pd(x)
#define V_ADD(a,b) _mm_add_pd(a,b)
#define V_MADD(a,b,c) _mm_add_pd(_mm_mul_pd(a,b),c)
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
