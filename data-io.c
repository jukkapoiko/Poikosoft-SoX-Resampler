/* SoX Resampler Library      Copyright (c) 2007-16 robs@users.sourceforge.net
 * Licence for this file: LGPL v2.1                  See LICENCE for details. */

/*
 * SoXR-Poikosoft | Enhanced SoX Resampler Library
 *
 * Poikosoft integration and enhancements Copyright (c) 2026
 * Jukka Poikolainen / Poikosoft | https://www.poikosoft.com
 *
 * Module: Audio sample input and output
 * Features:
 *  - Sample-format conversion, interleaving and deinterleaving.
 *
 * Original third-party copyrights and license terms are preserved.
 */



#include <limits.h>
#include <math.h>
#include <string.h>

#include "data-io.h"
#include "internal.h"
#include "soxr-config.h"
#include "pffft-runtime.h"



/* Channel (de)interleaving.  These loops only move data or apply the same
 * exact C conversions as before ((double)int16, (float)double, ...), so the
 * results are bit-identical to the former element-by-element loops.  The loop
 * nests are specialised by channel count so that compilers can vectorise them
 * (stride-2 / stride-4 shuffles), and blocked for other channel counts so that
 * strided accesses stay inside the L1 cache. */
#define SOXR_IO_BLOCK 256u

#if defined _MSC_VER
  #define SOXR_RESTRICT __restrict
#elif defined __GNUC__
  #define SOXR_RESTRICT __restrict__
#else
  #define SOXR_RESTRICT
#endif

#define DEINTERLEAVE_FN(NAME, ST, DT, SAME) \
static void NAME(DT * const * dest, ST const * SOXR_RESTRICT src, size_t n, unsigned ch) \
{ \
  size_t j; unsigned i; \
  if(ch == 1) { \
    DT * SOXR_RESTRICT d0 = dest[0]; \
    if(SAME) memcpy(d0, src, n * sizeof(DT)); \
    else for(j = 0; j < n; ++j) d0[j] = (DT)src[j]; \
  } else if(ch == 2) { \
    DT * SOXR_RESTRICT d0 = dest[0]; DT * SOXR_RESTRICT d1 = dest[1]; \
    for(j = 0; j < n; ++j) { d0[j] = (DT)src[2 * j]; d1[j] = (DT)src[2 * j + 1]; } \
  } else if(ch == 4) { \
    DT * SOXR_RESTRICT d0 = dest[0]; DT * SOXR_RESTRICT d1 = dest[1]; \
    DT * SOXR_RESTRICT d2 = dest[2]; DT * SOXR_RESTRICT d3 = dest[3]; \
    for(j = 0; j < n; ++j) { \
      d0[j] = (DT)src[4 * j]; d1[j] = (DT)src[4 * j + 1]; \
      d2[j] = (DT)src[4 * j + 2]; d3[j] = (DT)src[4 * j + 3]; } \
  } else { \
    size_t b; \
    for(b = 0; b < n; b += SOXR_IO_BLOCK) { \
      size_t m = n - b < SOXR_IO_BLOCK ? n - b : SOXR_IO_BLOCK; \
      ST const * SOXR_RESTRICT s = src + b * ch; \
      for(i = 0; i < ch; ++i) { \
        DT * SOXR_RESTRICT d = dest[i] + b; \
        for(j = 0; j < m; ++j) d[j] = (DT)s[j * ch + i]; \
      } \
    } \
  } \
}

#define INTERLEAVE_FN(NAME, ST, DT, SAME) \
static void NAME(DT * SOXR_RESTRICT dest, ST const * const * src, size_t n, unsigned ch) \
{ \
  size_t j; unsigned i; \
  if(ch == 1) { \
    ST const * SOXR_RESTRICT s0 = src[0]; \
    if(SAME) memcpy(dest, s0, n * sizeof(DT)); \
    else for(j = 0; j < n; ++j) dest[j] = (DT)s0[j]; \
  } else if(ch == 2) { \
    ST const * SOXR_RESTRICT s0 = src[0]; ST const * SOXR_RESTRICT s1 = src[1]; \
    for(j = 0; j < n; ++j) { dest[2 * j] = (DT)s0[j]; dest[2 * j + 1] = (DT)s1[j]; } \
  } else if(ch == 4) { \
    ST const * SOXR_RESTRICT s0 = src[0]; ST const * SOXR_RESTRICT s1 = src[1]; \
    ST const * SOXR_RESTRICT s2 = src[2]; ST const * SOXR_RESTRICT s3 = src[3]; \
    for(j = 0; j < n; ++j) { \
      dest[4 * j] = (DT)s0[j]; dest[4 * j + 1] = (DT)s1[j]; \
      dest[4 * j + 2] = (DT)s2[j]; dest[4 * j + 3] = (DT)s3[j]; } \
  } else { \
    size_t b; \
    for(b = 0; b < n; b += SOXR_IO_BLOCK) { \
      size_t m = n - b < SOXR_IO_BLOCK ? n - b : SOXR_IO_BLOCK; \
      DT * SOXR_RESTRICT d = dest + b * ch; \
      for(i = 0; i < ch; ++i) { \
        ST const * SOXR_RESTRICT s = src[i] + b; \
        for(j = 0; j < m; ++j) d[j * ch + i] = (DT)s[j]; \
      } \
    } \
  } \
}

#if WITH_CR64
DEINTERLEAVE_FN(deint_f32_d, float,   double, 0)
DEINTERLEAVE_FN(deint_f64_d, double,  double, 1)
DEINTERLEAVE_FN(deint_i32_d, int32_t, double, 0)
DEINTERLEAVE_FN(deint_i16_d, int16_t, double, 0)

void _soxr_deinterleave(double * *dest, /* Round/clipping not needed here */
    soxr_datatype_t data_type, void const * *src0, size_t n, unsigned ch)
{
  if(!n) return;
  switch(data_type & 3) {
    case SOXR_FLOAT32: { float const * s = *src0; deint_f32_d(dest, s, n, ch); *src0 = s + n * ch; } break;
    case SOXR_FLOAT64: { double const * s = *src0; deint_f64_d(dest, s, n, ch); *src0 = s + n * ch; } break;
    case SOXR_INT32: { int32_t const * s = *src0; deint_i32_d(dest, s, n, ch); *src0 = s + n * ch; } break;
    case SOXR_INT16: { int16_t const * s = *src0; deint_i16_d(dest, s, n, ch); *src0 = s + n * ch; } break;
    default: break;
  }
}
#endif



#if WITH_CR32 || WITH_VR32
DEINTERLEAVE_FN(deint_f32_f, float,   float, 1)
DEINTERLEAVE_FN(deint_f64_f, double,  float, 0)
DEINTERLEAVE_FN(deint_i32_f, int32_t, float, 0)
DEINTERLEAVE_FN(deint_i16_f, int16_t, float, 0)

void _soxr_deinterleave_f(float * *dest, /* Round/clipping not needed here */
    soxr_datatype_t data_type, void const * *src0, size_t n, unsigned ch)
{
  if(!n) return;
  switch(data_type & 3) {
    case SOXR_FLOAT32: { float const * s = *src0; deint_f32_f(dest, s, n, ch); *src0 = s + n * ch; } break;
    case SOXR_FLOAT64: { double const * s = *src0; deint_f64_f(dest, s, n, ch); *src0 = s + n * ch; } break;
    case SOXR_INT32: { int32_t const * s = *src0; deint_i32_f(dest, s, n, ch); *src0 = s + n * ch; } break;
    case SOXR_INT16: { int16_t const * s = *src0; deint_i16_f(dest, s, n, ch); *src0 = s + n * ch; } break;
    default: break;
  }
}
#endif



#include "rint.h"



/* The scalar clip detection below reads the floating-point status flags (fe_test_invalid), so
 * the compiler must be told that the floating-point environment is accessed.  MSVC: /fp:strict
 * implies it, /fp:precise does not (the status registers may then not report current results),
 * hence the explicit pragma.  Other compilers: the C99 pragma. */
#if defined FE_INVALID && defined FPU_RINT32
  #if defined _MSC_VER && !defined __clang__
    #pragma fenv_access(on)
  #elif defined __STDC_VERSION__ && __STDC_VERSION__ >= 199901L
    #pragma STDC FENV_ACCESS ON
  #endif
#endif

#if WITH_CR64
#define FLOATX double

#define LSX_RINT_CLIP_2 lsx_rint32_clip_2
#define LSX_RINT_CLIP lsx_rint32_clip
#define RINT_CLIP rint32_clip
#define RINT rint32D
#if defined FPU_RINT32
  #define FPU_RINT
#endif
#define RINT_T int32_t
#define RINT_MAX 2147483647L
#include "rint-clip.h"

#define LSX_RINT_CLIP_2 lsx_rint16_clip_2
#define LSX_RINT_CLIP lsx_rint16_clip
#define RINT_CLIP rint16_clip
#define RINT rint16D
#if defined FPU_RINT16
  #define FPU_RINT
#endif
#define RINT_T int16_t
#define RINT_MAX 32767
#include "rint-clip.h"

#define LSX_RINT_CLIP_2 lsx_rint16_clip_2_dither
#define LSX_RINT_CLIP lsx_rint16_clip_dither
#define RINT_CLIP rint16_clip_dither
#define RINT rint16D
#if defined FPU_RINT16
  #define FPU_RINT
#endif
#define RINT_T int16_t
#define RINT_MAX 32767
#define DITHER
#include "rint-clip.h"

#undef FLOATX
#endif



#if WITH_CR32 || WITH_VR32
#define FLOATX float

#define LSX_RINT_CLIP_2 lsx_rint32_clip_2_f
#define LSX_RINT_CLIP lsx_rint32_clip_f
#define RINT_CLIP rint32_clip_f
#define RINT rint32F
#if defined FPU_RINT32
  #define FPU_RINT
#endif
#define RINT_T int32_t
#define RINT_MAX 2147483647L
#include "rint-clip.h"

#define LSX_RINT_CLIP_2 lsx_rint16_clip_2_f
#define LSX_RINT_CLIP lsx_rint16_clip_f
#define RINT_CLIP rint16_clip_f
#define RINT rint16F
#if defined FPU_RINT16
  #define FPU_RINT
#endif
#define RINT_T int16_t
#define RINT_MAX 32767
#include "rint-clip.h"

#define LSX_RINT_CLIP_2 lsx_rint16_clip_2_dither_f
#define LSX_RINT_CLIP lsx_rint16_clip_dither_f
#define RINT_CLIP rint16_clip_dither_f
#define RINT rint16D
#if defined FPU_RINT16
  #define FPU_RINT
#endif
#define RINT_T int16_t
#define RINT_MAX 32767
#define DITHER
#include "rint-clip.h"

#undef FLOATX
#endif

#if defined FE_INVALID && defined FPU_RINT32
  #if defined _MSC_VER && !defined __clang__
    #pragma fenv_access(off)
  #elif defined __STDC_VERSION__ && __STDC_VERSION__ >= 199901L
    #pragma STDC FENV_ACCESS OFF
  #endif
#endif



#if WITH_CR64
INTERLEAVE_FN(inter_d_f32, double, float,  0)
INTERLEAVE_FN(inter_d_f64, double, double, 1)
#endif
#if WITH_CR32 || WITH_VR32
INTERLEAVE_FN(inter_f_f32, float,  float,  1)
INTERLEAVE_FN(inter_f_f64, float,  double, 0)
#endif

#if WITH_CR64
size_t /* clips */ _soxr_interleave(soxr_datatype_t data_type, void * * dest0,
  double const * const * src, size_t n, unsigned ch, unsigned long * seed)
{
  if(!n) return 0;
  switch(data_type & 3) {
    case SOXR_FLOAT32: { float * d = *dest0; inter_d_f32(d, src, n, ch); *dest0 = d + n * ch; return 0; }
    case SOXR_FLOAT64: { double * d = *dest0; inter_d_f64(d, src, n, ch); *dest0 = d + n * ch; return 0; }

    case SOXR_INT32: if(ch == 1)
        return lsx_rint32_clip(dest0, src[0], n);
      return lsx_rint32_clip_2(dest0, src, ch, n);

    case SOXR_INT16: if(seed) {
      if(ch == 1)
        return lsx_rint16_clip_dither(dest0, src[0], n, seed);
      return lsx_rint16_clip_2_dither(dest0, src, ch, n, seed);
    }
    if(ch == 1)
        return lsx_rint16_clip(dest0, src[0], n);
      return lsx_rint16_clip_2(dest0, src, ch, n);
    default: break;
  }
  return 0;
}
#endif

#if WITH_CR32 || WITH_VR32
size_t /* clips */ _soxr_interleave_f(soxr_datatype_t data_type, void * * dest0,
  float const * const * src, size_t n, unsigned ch, unsigned long * seed)
{
  if(!n) return 0;
  switch(data_type & 3) {
    case SOXR_FLOAT32: { float * d = *dest0; inter_f_f32(d, src, n, ch); *dest0 = d + n * ch; return 0; }
    case SOXR_FLOAT64: { double * d = *dest0; inter_f_f64(d, src, n, ch); *dest0 = d + n * ch; return 0; }

    case SOXR_INT32: if(ch == 1)
        return lsx_rint32_clip_f(dest0, src[0], n);
      return lsx_rint32_clip_2_f(dest0, src, ch, n);

    case SOXR_INT16: if(seed) {
      if(ch == 1)
        return lsx_rint16_clip_dither_f(dest0, src[0], n, seed);
      return lsx_rint16_clip_2_dither_f(dest0, src, ch, n, seed);
    }
    if(ch == 1)
        return lsx_rint16_clip_f(dest0, src[0], n);
      return lsx_rint16_clip_2_f(dest0, src, ch, n);
    default: break;
  }
  return 0;
}
#endif



/* ---------------------------------------------------------------------- *
 * Converter tables: the portable code above plus the per-instruction-set
 * versions (data-io-simd.h) selected once per resampler in soxr_create().
 * ---------------------------------------------------------------------- */

static void gen_deinterleave_f(void * * dest, soxr_datatype_t type,
    void const * * src, size_t n, unsigned ch)
{
#if WITH_CR32 || WITH_VR32
  _soxr_deinterleave_f((float **) dest, type, src, n, ch);
#else
  (void) dest; (void) type; (void) src; (void) n; (void) ch;
#endif
}
static void gen_deinterleave_d(void * * dest, soxr_datatype_t type,
    void const * * src, size_t n, unsigned ch)
{
#if WITH_CR64
  _soxr_deinterleave((double **) dest, type, src, n, ch);
#else
  (void) dest; (void) type; (void) src; (void) n; (void) ch;
#endif
}
static size_t gen_interleave_f(soxr_datatype_t type, void * * dest,
    void const * const * src, size_t n, unsigned ch, unsigned long * seed)
{
#if WITH_CR32 || WITH_VR32
  return _soxr_interleave_f(type, dest, (float const * const *) src, n, ch, seed);
#else
  (void) type; (void) dest; (void) src; (void) n; (void) ch; (void) seed; return 0;
#endif
}
static size_t gen_interleave_d(soxr_datatype_t type, void * * dest,
    void const * const * src, size_t n, unsigned ch, unsigned long * seed)
{
#if WITH_CR64
  return _soxr_interleave(type, dest, (double const * const *) src, n, ch, seed);
#else
  (void) type; (void) dest; (void) src; (void) n; (void) ch; (void) seed; return 0;
#endif
}

soxr_io_ops_t const soxr_io_generic = {
  { gen_deinterleave_f, gen_deinterleave_d },
  { gen_interleave_f, gen_interleave_d }
};

soxr_io_ops_t const * soxr_io_select(int mode)
{
  /* SIMD_xxx and EXTREME_SIMD_xxx have the same values. */
  switch(mode) {
    case SIMD_DISABLE: return &soxr_io_generic;
    case SIMD_AUTO:
      if(soxr_cpu_has_avx2_fma3()) return &soxr_io_avx2;
      if(soxr_cpu_has_avx()) return &soxr_io_avx;
      if(soxr_cpu_has_sse2()) return &soxr_io_sse2;
      return &soxr_io_generic;
    case SIMD_AVX2: return soxr_cpu_has_avx2_fma3()? &soxr_io_avx2 : &soxr_io_generic;
    case SIMD_AVX: return soxr_cpu_has_avx()? &soxr_io_avx : &soxr_io_generic;
    case SIMD_SSE2: return soxr_cpu_has_sse2()? &soxr_io_sse2 : &soxr_io_generic;
    default: break;
  }
  return &soxr_io_generic;
}
