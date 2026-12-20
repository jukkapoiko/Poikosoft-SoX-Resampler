/*
 * SoXR-Poikosoft | Sample-format conversion, interleave and deinterleave
 * kernels for one instruction set (template).
 *
 * Included by data-io-sse2.c, data-io-avx.c and data-io-avx2.c, which define
 * IO_ISA (the instruction-set name token) and are compiled with the matching
 * compiler flags.  The results are identical to the portable code in data-io.c
 * (same rounding, clipping, clip counts, dither sequence and pointer advance);
 * only the way they are computed differs:
 *
 *  - float/double <-> float32/float64/int32/int16 copies and conversions use
 *    loops that let the compiler vectorize them with the instruction set of
 *    this translation unit.  One to four channels are unrolled, as are 5.0,
 *    5.1, 6.1 and 7.1 (5 to 8 channels) when interleaving, and when
 *    deinterleaving to float (see IO_WIDE_DEINT);
 *  - the integer outputs use SSE2 intrinsics (VEX encoded in the AVX units):
 *    round to nearest even, saturate, count clipped samples exactly like the
 *    x87 FIST based original;
 *  - integer outputs with more than two channels retain the portable path.
 *    Other channel counts use the general typed loops.
 *
 * LGPL v2.1.
 */

#include <emmintrin.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "soxr.h"
#include "data-io.h"

#define IO_CAT2(a, b) a##b
#define IO_CAT(a, b) IO_CAT2(a, b)
#define K(name) IO_CAT(IO_CAT(dio_, IO_ISA), IO_CAT(_, name))

#if defined(__GNUC__) || defined(__clang__) || defined(_MSC_VER)
  #define IO_R __restrict
#else
  #define IO_R
#endif

/*
 * Helpers for the unrolled N-channel cases below (N = 3..8).
 *   DP/SP: declare restrict pointer for channel k (dest / src side)
 *   DS/IS: copy one sample of channel k for frame j
 * The type is passed explicitly because these are expanded *inside* the
 * kernel macros, after their own parameters have been substituted.
 */
#define DP(TD, k)    TD * IO_R d##k = (TD *) dest[k];
#define DS(TD, N, k) d##k[j] = (TD) src[(N) * j + (k)];
#define SP(TS, k)    TS const * IO_R s##k = (TS const *) src[k];
#define IS(TD, N, k) dest[(N) * j + (k)] = (TD) s##k[j];

/*
 * Channel counts above 4 are only unrolled when the *destination* type is
 * float (see IO_WIDE_DEINT).  With double output SSE2 vectors hold just two
 * lanes, so the gain is small and eight live pointers cost registers and
 * code size.  Set IO_WIDE_DEINT to 1 to unroll for double as well, if a
 * benchmark on the target shows a win.
 */
#ifndef IO_WIDE_DEINT
  #ifdef __AVX__
    #define IO_WIDE_DEINT(TD) 1
  #else
    #define IO_WIDE_DEINT(TD) (sizeof(TD) == sizeof(float))
  #endif
#endif

/* ------------------------------------------------------------------ *
 * Deinterleave: interleaved source of type TS -> channel arrays of TD
 *   Unrolled: 1, 2, 3, 4 channels always; 5 (5.0), 6 (5.1), 7 (6.1) and
 *   8 (7.1) when IO_WIDE_DEINT(TD).  Anything else: generic loop.
 * ------------------------------------------------------------------ */
#define DEINT_KERNEL(NAME, TS, TD) \
static void NAME(void * * dest, void const * * src0, size_t n, unsigned ch) \
{ \
  TS const * IO_R src = (TS const *) *src0; \
  size_t j; unsigned i; \
  if(ch == 1) { \
    DP(TD,0) \
    for(j = 0; j < n; ++j) d0[j] = (TD) src[j]; \
    src += n; \
  } else if(ch == 2) { \
    DP(TD,0) DP(TD,1) \
    for(j = 0; j < n; ++j) { DS(TD,2,0) DS(TD,2,1) } \
    src += 2 * n; \
  } else if(ch == 3) { \
    DP(TD,0) DP(TD,1) DP(TD,2) \
    for(j = 0; j < n; ++j) { DS(TD,3,0) DS(TD,3,1) DS(TD,3,2) } \
    src += 3 * n; \
  } else if(ch == 4) { \
    DP(TD,0) DP(TD,1) DP(TD,2) DP(TD,3) \
    for(j = 0; j < n; ++j) { DS(TD,4,0) DS(TD,4,1) DS(TD,4,2) DS(TD,4,3) } \
    src += 4 * n; \
  } else if(ch == 5 && IO_WIDE_DEINT(TD)) { \
    DP(TD,0) DP(TD,1) DP(TD,2) DP(TD,3) DP(TD,4) \
    for(j = 0; j < n; ++j) { \
      DS(TD,5,0) DS(TD,5,1) DS(TD,5,2) DS(TD,5,3) DS(TD,5,4) } \
    src += 5 * n; \
  } else if(ch == 6 && IO_WIDE_DEINT(TD)) { \
    DP(TD,0) DP(TD,1) DP(TD,2) DP(TD,3) DP(TD,4) DP(TD,5) \
    for(j = 0; j < n; ++j) { \
      DS(TD,6,0) DS(TD,6,1) DS(TD,6,2) DS(TD,6,3) DS(TD,6,4) DS(TD,6,5) } \
    src += 6 * n; \
  } else if(ch == 7 && IO_WIDE_DEINT(TD)) { \
    DP(TD,0) DP(TD,1) DP(TD,2) DP(TD,3) DP(TD,4) DP(TD,5) DP(TD,6) \
    for(j = 0; j < n; ++j) { \
      DS(TD,7,0) DS(TD,7,1) DS(TD,7,2) DS(TD,7,3) DS(TD,7,4) DS(TD,7,5) \
      DS(TD,7,6) } \
    src += 7 * n; \
  } else if(ch == 8 && IO_WIDE_DEINT(TD)) { \
    DP(TD,0) DP(TD,1) DP(TD,2) DP(TD,3) DP(TD,4) DP(TD,5) DP(TD,6) DP(TD,7) \
    for(j = 0; j < n; ++j) { \
      DS(TD,8,0) DS(TD,8,1) DS(TD,8,2) DS(TD,8,3) DS(TD,8,4) DS(TD,8,5) \
      DS(TD,8,6) DS(TD,8,7) } \
    src += 8 * n; \
  } else { \
    for(j = 0; j < n; ++j) \
      for(i = 0; i < ch; ++i) ((TD *) dest[i])[j] = (TD) *src++; \
  } \
  *src0 = src; \
}

DEINT_KERNEL(K(dei_f_f32), float, float)
DEINT_KERNEL(K(dei_f_f64), double, float)
DEINT_KERNEL(K(dei_f_i32), int32_t, float)
DEINT_KERNEL(K(dei_f_i16), int16_t, float)
DEINT_KERNEL(K(dei_d_f32), float, double)
DEINT_KERNEL(K(dei_d_f64), double, double)
DEINT_KERNEL(K(dei_d_i32), int32_t, double)
DEINT_KERNEL(K(dei_d_i16), int16_t, double)
#undef DEINT_KERNEL

static void K(deinterleave_f)(void * * dest, soxr_datatype_t type,
    void const * * src0, size_t n, unsigned ch)
{
  if(!n) return;
  switch(type & 3) {
    case SOXR_FLOAT32: K(dei_f_f32)(dest, src0, n, ch); break;
    case SOXR_FLOAT64: K(dei_f_f64)(dest, src0, n, ch); break;
    case SOXR_INT32: K(dei_f_i32)(dest, src0, n, ch); break;
    case SOXR_INT16: K(dei_f_i16)(dest, src0, n, ch); break;
    default: break;
  }
}

static void K(deinterleave_d)(void * * dest, soxr_datatype_t type,
    void const * * src0, size_t n, unsigned ch)
{
  if(!n) return;
  switch(type & 3) {
    case SOXR_FLOAT32: K(dei_d_f32)(dest, src0, n, ch); break;
    case SOXR_FLOAT64: K(dei_d_f64)(dest, src0, n, ch); break;
    case SOXR_INT32: K(dei_d_i32)(dest, src0, n, ch); break;
    case SOXR_INT16: K(dei_d_i16)(dest, src0, n, ch); break;
    default: break;
  }
}

/* ------------------------------------------------------------------ *
 * Interleave to float32 / float64
 *   Unrolled: 1..8 channels (5.0 = 5, 5.1 = 6, 6.1 = 7, 7.1 = 8).
 *   Anything else: generic loop.
 * ------------------------------------------------------------------ */
#define INTER_KERNEL(NAME, TS, TD) \
static void NAME(void * * dest0, void const * const * src, size_t n, unsigned ch) \
{ \
  TD * IO_R dest = (TD *) *dest0; \
  size_t j; unsigned i; \
  if(ch == 1) { \
    SP(TS,0) \
    for(j = 0; j < n; ++j) dest[j] = (TD) s0[j]; \
    dest += n; \
  } else if(ch == 2) { \
    SP(TS,0) SP(TS,1) \
    for(j = 0; j < n; ++j) { IS(TD,2,0) IS(TD,2,1) } \
    dest += 2 * n; \
  } else if(ch == 3) { \
    SP(TS,0) SP(TS,1) SP(TS,2) \
    for(j = 0; j < n; ++j) { IS(TD,3,0) IS(TD,3,1) IS(TD,3,2) } \
    dest += 3 * n; \
  } else if(ch == 4) { \
    SP(TS,0) SP(TS,1) SP(TS,2) SP(TS,3) \
    for(j = 0; j < n; ++j) { IS(TD,4,0) IS(TD,4,1) IS(TD,4,2) IS(TD,4,3) } \
    dest += 4 * n; \
  } else if(ch == 5) { \
    SP(TS,0) SP(TS,1) SP(TS,2) SP(TS,3) SP(TS,4) \
    for(j = 0; j < n; ++j) { \
      IS(TD,5,0) IS(TD,5,1) IS(TD,5,2) IS(TD,5,3) IS(TD,5,4) } \
    dest += 5 * n; \
  } else if(ch == 6) { \
    SP(TS,0) SP(TS,1) SP(TS,2) SP(TS,3) SP(TS,4) SP(TS,5) \
    for(j = 0; j < n; ++j) { \
      IS(TD,6,0) IS(TD,6,1) IS(TD,6,2) IS(TD,6,3) IS(TD,6,4) IS(TD,6,5) } \
    dest += 6 * n; \
  } else if(ch == 7) { \
    SP(TS,0) SP(TS,1) SP(TS,2) SP(TS,3) SP(TS,4) SP(TS,5) SP(TS,6) \
    for(j = 0; j < n; ++j) { \
      IS(TD,7,0) IS(TD,7,1) IS(TD,7,2) IS(TD,7,3) IS(TD,7,4) IS(TD,7,5) \
      IS(TD,7,6) } \
    dest += 7 * n; \
  } else if(ch == 8) { \
    SP(TS,0) SP(TS,1) SP(TS,2) SP(TS,3) SP(TS,4) SP(TS,5) SP(TS,6) SP(TS,7) \
    for(j = 0; j < n; ++j) { \
      IS(TD,8,0) IS(TD,8,1) IS(TD,8,2) IS(TD,8,3) IS(TD,8,4) IS(TD,8,5) \
      IS(TD,8,6) IS(TD,8,7) } \
    dest += 8 * n; \
  } else { \
    for(j = 0; j < n; ++j) \
      for(i = 0; i < ch; ++i) *dest++ = (TD) ((TS const *) src[i])[j]; \
  } \
  *dest0 = dest; \
}

INTER_KERNEL(K(int_f_f32), float, float)
INTER_KERNEL(K(int_f_f64), float, double)
INTER_KERNEL(K(int_d_f32), double, float)
INTER_KERNEL(K(int_d_f64), double, double)
#undef INTER_KERNEL
#undef DP
#undef DS
#undef SP
#undef IS

/* ------------------------------------------------------------------ *
 * Interleave to int32 / int16: round to nearest even, saturate, count the
 * clipped samples (and NaN, which becomes the most negative value).
 * ------------------------------------------------------------------ */
#define IO_FLUSH_MASK 0xFFFFF /* lane counters are flushed every 2^20 iterations */

static size_t K(hsum)(__m128i cnt)
{
  uint32_t t[4];
  _mm_storeu_si128((__m128i *) t, cnt);
  return (size_t) t[0] + t[1] + t[2] + t[3];
}

/* Four floats -> four int32.  The conversion yields 0x80000000 for NaN and
 * everything out of range; flipping all bits where the input is above the range
 * turns that into INT_MAX. */
static __inline __m128i K(f4_i32)(__m128 d, __m128i * cnt)
{
  __m128 hi = _mm_cmpge_ps(d, _mm_set1_ps(2147483648.0f));
  __m128 bad = _mm_or_ps(_mm_or_ps(hi, _mm_cmplt_ps(d, _mm_set1_ps(-2147483648.0f))),
      _mm_cmpunord_ps(d, d));
  *cnt = _mm_sub_epi32(*cnt, _mm_castps_si128(bad));
  return _mm_xor_si128(_mm_cvtps_epi32(d), _mm_castps_si128(hi));
}

/* Two pairs of doubles -> four int32. */
static __inline __m128i K(d4_i32)(__m128d a, __m128d b, __m128i * cnt)
{
  __m128d const hiT = _mm_set1_pd(2147483647.5), loT = _mm_set1_pd(-2147483648.5);
  __m128d ha = _mm_cmpge_pd(a, hiT), hb = _mm_cmpge_pd(b, hiT);
  __m128d ba = _mm_or_pd(_mm_or_pd(ha, _mm_cmplt_pd(a, loT)), _mm_cmpunord_pd(a, a));
  __m128d bb = _mm_or_pd(_mm_or_pd(hb, _mm_cmplt_pd(b, loT)), _mm_cmpunord_pd(b, b));
  __m128i r = _mm_unpacklo_epi64(_mm_cvtpd_epi32(a), _mm_cvtpd_epi32(b));
  __m128 h4 = _mm_shuffle_ps(_mm_castpd_ps(ha), _mm_castpd_ps(hb), _MM_SHUFFLE(2, 0, 2, 0));
  __m128 b4 = _mm_shuffle_ps(_mm_castpd_ps(ba), _mm_castpd_ps(bb), _MM_SHUFFLE(2, 0, 2, 0));
  *cnt = _mm_sub_epi32(*cnt, _mm_castps_si128(b4));
  return _mm_xor_si128(r, _mm_castps_si128(h4));
}

/* Eight floats -> eight int16. */
static __inline __m128i K(f8_i16)(__m128 a, __m128 b, __m128i * cnt)
{
  __m128 const hiT = _mm_set1_ps(2147483648.0f), hiB = _mm_set1_ps(32767.5f),
      loB = _mm_set1_ps(-32768.5f);
  __m128 ha = _mm_cmpge_ps(a, hiT), hb = _mm_cmpge_ps(b, hiT);
  __m128 ba = _mm_or_ps(_mm_or_ps(_mm_cmpge_ps(a, hiB), _mm_cmplt_ps(a, loB)), _mm_cmpunord_ps(a, a));
  __m128 bb = _mm_or_ps(_mm_or_ps(_mm_cmpge_ps(b, hiB), _mm_cmplt_ps(b, loB)), _mm_cmpunord_ps(b, b));
  __m128i ra = _mm_xor_si128(_mm_cvtps_epi32(a), _mm_castps_si128(ha));
  __m128i rb = _mm_xor_si128(_mm_cvtps_epi32(b), _mm_castps_si128(hb));
  *cnt = _mm_sub_epi32(*cnt, _mm_castps_si128(ba));
  *cnt = _mm_sub_epi32(*cnt, _mm_castps_si128(bb));
  return _mm_packs_epi32(ra, rb);
}

/* Eight doubles (four pairs) -> eight int16. */
static __inline __m128i K(d8_i16)(__m128d a, __m128d b, __m128d c, __m128d d, __m128i * cnt)
{
  __m128d const hiT = _mm_set1_pd(2147483647.5), hiB = _mm_set1_pd(32767.5),
      loB = _mm_set1_pd(-32768.5);
  __m128d ha = _mm_cmpge_pd(a, hiT), hb = _mm_cmpge_pd(b, hiT);
  __m128d hc = _mm_cmpge_pd(c, hiT), hd = _mm_cmpge_pd(d, hiT);
  __m128d ba = _mm_or_pd(_mm_or_pd(_mm_cmpge_pd(a, hiB), _mm_cmplt_pd(a, loB)), _mm_cmpunord_pd(a, a));
  __m128d bb = _mm_or_pd(_mm_or_pd(_mm_cmpge_pd(b, hiB), _mm_cmplt_pd(b, loB)), _mm_cmpunord_pd(b, b));
  __m128d bc = _mm_or_pd(_mm_or_pd(_mm_cmpge_pd(c, hiB), _mm_cmplt_pd(c, loB)), _mm_cmpunord_pd(c, c));
  __m128d bd = _mm_or_pd(_mm_or_pd(_mm_cmpge_pd(d, hiB), _mm_cmplt_pd(d, loB)), _mm_cmpunord_pd(d, d));
  __m128i r0 = _mm_unpacklo_epi64(_mm_cvtpd_epi32(a), _mm_cvtpd_epi32(b));
  __m128i r1 = _mm_unpacklo_epi64(_mm_cvtpd_epi32(c), _mm_cvtpd_epi32(d));
  __m128 h0 = _mm_shuffle_ps(_mm_castpd_ps(ha), _mm_castpd_ps(hb), _MM_SHUFFLE(2, 0, 2, 0));
  __m128 h1 = _mm_shuffle_ps(_mm_castpd_ps(hc), _mm_castpd_ps(hd), _MM_SHUFFLE(2, 0, 2, 0));
  __m128 b0 = _mm_shuffle_ps(_mm_castpd_ps(ba), _mm_castpd_ps(bb), _MM_SHUFFLE(2, 0, 2, 0));
  __m128 b1 = _mm_shuffle_ps(_mm_castpd_ps(bc), _mm_castpd_ps(bd), _MM_SHUFFLE(2, 0, 2, 0));
  *cnt = _mm_sub_epi32(*cnt, _mm_castps_si128(b0));
  *cnt = _mm_sub_epi32(*cnt, _mm_castps_si128(b1));
  return _mm_packs_epi32(_mm_xor_si128(r0, _mm_castps_si128(h0)),
                         _mm_xor_si128(r1, _mm_castps_si128(h1)));
}

/* Source access: 8 samples starting at p as the arguments of the conversions. */
#define LD8F(p, a, b) do { a = _mm_loadu_ps(p); b = _mm_loadu_ps((p) + 4); } while(0)
#define LD8D(p, a, b, c, d) do { a = _mm_loadu_pd(p); b = _mm_loadu_pd((p) + 2); \
  c = _mm_loadu_pd((p) + 4); d = _mm_loadu_pd((p) + 6); } while(0)
/* Float samples promoted to double, plus the dither values. */
#define LD8FD(p, dv, a, b, c, d) do { \
  __m128 x_ = _mm_loadu_ps(p), y_ = _mm_loadu_ps((p) + 4); \
  a = _mm_add_pd(_mm_cvtps_pd(x_), _mm_loadu_pd(dv)); \
  b = _mm_add_pd(_mm_cvtps_pd(_mm_movehl_ps(x_, x_)), _mm_loadu_pd((dv) + 2)); \
  c = _mm_add_pd(_mm_cvtps_pd(y_), _mm_loadu_pd((dv) + 4)); \
  d = _mm_add_pd(_mm_cvtps_pd(_mm_movehl_ps(y_, y_)), _mm_loadu_pd((dv) + 6)); } while(0)
#define LD8DD(p, dv, a, b, c, d) do { \
  a = _mm_add_pd(_mm_loadu_pd(p), _mm_loadu_pd(dv)); \
  b = _mm_add_pd(_mm_loadu_pd((p) + 2), _mm_loadu_pd((dv) + 2)); \
  c = _mm_add_pd(_mm_loadu_pd((p) + 4), _mm_loadu_pd((dv) + 4)); \
  d = _mm_add_pd(_mm_loadu_pd((p) + 6), _mm_loadu_pd((dv) + 6)); } while(0)

/* int32 output, no dither. ch is 1 or 2. */
#define CLIP32_KERNEL(NAME, TS, LD4) \
static size_t NAME(int32_t * IO_R dest, TS const * IO_R const * src, size_t n, unsigned ch) \
{ \
  size_t j = 0, clips = 0, it = 0; \
  __m128i cnt = _mm_setzero_si128(); \
  for(; j + 4 <= n; j += 4, ++it) { \
    __m128i r0 = LD4(src[0] + j, &cnt); \
    if(ch == 1) _mm_storeu_si128((__m128i *)(dest + j), r0); \
    else { \
      __m128i r1 = LD4(src[1] + j, &cnt); \
      _mm_storeu_si128((__m128i *)(dest + 2 * j), _mm_unpacklo_epi32(r0, r1)); \
      _mm_storeu_si128((__m128i *)(dest + 2 * j + 4), _mm_unpackhi_epi32(r0, r1)); \
    } \
    if(!(it & IO_FLUSH_MASK)) { clips += K(hsum)(cnt); cnt = _mm_setzero_si128(); } \
  } \
  if(j < n) { /* at most three samples: zero padded vectors */ \
    TS t0[4] = {0, 0, 0, 0}, t1[4] = {0, 0, 0, 0}; \
    int32_t o[8]; \
    size_t m = n - j, c; \
    __m128i r0, r1; \
    memcpy(t0, src[0] + j, m * sizeof(TS)); \
    if(ch == 2) memcpy(t1, src[1] + j, m * sizeof(TS)); \
    r0 = LD4(t0, &cnt); \
    if(ch == 1) { _mm_storeu_si128((__m128i *) o, r0); memcpy(dest + j, o, m * sizeof(*o)); } \
    else { \
      r1 = LD4(t1, &cnt); \
      _mm_storeu_si128((__m128i *) o, _mm_unpacklo_epi32(r0, r1)); \
      _mm_storeu_si128((__m128i *)(o + 4), _mm_unpackhi_epi32(r0, r1)); \
      for(c = 0; c < 2 * m; ++c) dest[2 * j + c] = o[c]; \
    } \
  } \
  return clips + K(hsum)(cnt); \
}

static __inline __m128i K(ld4_i32_f)(float const * p, __m128i * cnt)
{ return K(f4_i32)(_mm_loadu_ps(p), cnt); }
static __inline __m128i K(ld4_i32_d)(double const * p, __m128i * cnt)
{ return K(d4_i32)(_mm_loadu_pd(p), _mm_loadu_pd(p + 2), cnt); }

CLIP32_KERNEL(K(clip32_f), float, K(ld4_i32_f))
CLIP32_KERNEL(K(clip32_d), double, K(ld4_i32_d))
#undef CLIP32_KERNEL

/* int16 output, no dither. */
static __inline __m128i K(ld8_i16_f)(float const * p, __m128i * cnt)
{ __m128 a, b; LD8F(p, a, b); return K(f8_i16)(a, b, cnt); }
static __inline __m128i K(ld8_i16_d)(double const * p, __m128i * cnt)
{ __m128d a, b, c, d; LD8D(p, a, b, c, d); return K(d8_i16)(a, b, c, d, cnt); }

#define CLIP16_KERNEL(NAME, TS, LD8) \
static size_t NAME(int16_t * IO_R dest, TS const * IO_R const * src, size_t n, unsigned ch) \
{ \
  size_t j = 0, clips = 0, it = 0; \
  __m128i cnt = _mm_setzero_si128(); \
  for(; j + 8 <= n; j += 8, ++it) { \
    __m128i r0 = LD8(src[0] + j, &cnt); \
    if(ch == 1) _mm_storeu_si128((__m128i *)(dest + j), r0); \
    else { \
      __m128i r1 = LD8(src[1] + j, &cnt); \
      _mm_storeu_si128((__m128i *)(dest + 2 * j), _mm_unpacklo_epi16(r0, r1)); \
      _mm_storeu_si128((__m128i *)(dest + 2 * j + 8), _mm_unpackhi_epi16(r0, r1)); \
    } \
    if(!(it & IO_FLUSH_MASK)) { clips += K(hsum)(cnt); cnt = _mm_setzero_si128(); } \
  } \
  if(j < n) { /* at most seven samples: zero padded vectors */ \
    TS t0[8] = {0, 0, 0, 0, 0, 0, 0, 0}, t1[8] = {0, 0, 0, 0, 0, 0, 0, 0}; \
    int16_t o[16]; \
    size_t m = n - j, c; \
    __m128i r0, r1; \
    memcpy(t0, src[0] + j, m * sizeof(TS)); \
    if(ch == 2) memcpy(t1, src[1] + j, m * sizeof(TS)); \
    r0 = LD8(t0, &cnt); \
    if(ch == 1) { _mm_storeu_si128((__m128i *) o, r0); memcpy(dest + j, o, m * sizeof(*o)); } \
    else { \
      r1 = LD8(t1, &cnt); \
      _mm_storeu_si128((__m128i *) o, _mm_unpacklo_epi16(r0, r1)); \
      _mm_storeu_si128((__m128i *)(o + 8), _mm_unpackhi_epi16(r0, r1)); \
      for(c = 0; c < 2 * m; ++c) dest[2 * j + c] = o[c]; \
    } \
  } \
  return clips + K(hsum)(cnt); \
}
CLIP16_KERNEL(K(clip16_f), float, K(ld8_i16_f))
CLIP16_KERNEL(K(clip16_d), double, K(ld8_i16_d))
#undef CLIP16_KERNEL

/* int16 output with dither.  The random sequence is the original's: for every
 * channel in turn, one pair of LCG draws per block of 16 samples and one more
 * pair for the (possibly empty) remainder; the values are the same
 * (1/32)*((r1 & 31) - (r2 & 31)) taken from successive 3-bit shifts. */
#define DITHER_STEP(seed) ((seed = 1664525UL * seed + 1013904223UL) >> 3)

/* Compose the LCG's affine step modulo ULONG_MAX + 1. Unsigned wrap is
 * intentional: this reproduces the original sequence on both LLP64 and LP64.
 * Only the starting state of channel 2 is skipped, never its output draws. */
static unsigned long K(dither_advance)(unsigned long state, size_t steps)
{
  unsigned long mul = 1664525UL, add = 1013904223UL;
  if(steps <= 16) {
    while(steps--) state = 1664525UL * state + 1013904223UL;
    return state;
  }
  while(steps) {
    if(steps & 1) state = mul * state + add;
    steps >>= 1;
    if(steps) {
      add *= mul + 1;
      mul *= mul;
    }
  }
  return state;
}

static __inline void K(dither16)(unsigned long * seed, double * dv)
{
  unsigned long s = *seed, ran1, ran2;
  int k;
  ran1 = DITHER_STEP(s);
  ran2 = DITHER_STEP(s);
  for(k = 0; k < 16; ++k) {
    ran1 >>= 3; ran2 >>= 3;
    dv[k] = (1. / 32) * (int)((ran1 & 31) - (ran2 & 31));
  }
  *seed = s;
}

static __inline __m128i K(ld8_i16_fdi)(float const * p, double const * dv, __m128i * cnt)
{ __m128d a, b, c, d; LD8FD(p, dv, a, b, c, d); return K(d8_i16)(a, b, c, d, cnt); }
static __inline __m128i K(ld8_i16_ddi)(double const * p, double const * dv, __m128i * cnt)
{ __m128d a, b, c, d; LD8DD(p, dv, a, b, c, d); return K(d8_i16)(a, b, c, d, cnt); }

#define CLIP16D_KERNEL(NAME, TS, LD8) \
static size_t NAME(int16_t * IO_R dest, TS const * IO_R const * src, size_t n, unsigned ch, \
    unsigned long * seed0) \
{ \
  unsigned long seed[2]; \
  size_t const blocks = n >> 4; \
  size_t j, b, clips = 0, c, it = 0; \
  unsigned h, k; \
  __m128i cnt = _mm_setzero_si128(); \
  double dv[2][16]; \
  seed[0] = *seed0; \
  if(ch == 2) { /* second channel's generator: after all draws of the first one */ \
    seed[1] = K(dither_advance)(seed[0], 2 * (blocks + 1)); \
  } \
  for(b = 0; b < blocks; ++b) { \
    j = b << 4; \
    for(h = 0; h < ch; ++h) K(dither16)(&seed[h], dv[h]); \
    for(k = 0; k < 16; k += 8) { \
      __m128i r0 = LD8(src[0] + j + k, dv[0] + k, &cnt); \
      if(ch == 1) _mm_storeu_si128((__m128i *)(dest + j + k), r0); \
      else { \
        __m128i r1 = LD8(src[1] + j + k, dv[1] + k, &cnt); \
        _mm_storeu_si128((__m128i *)(dest + 2 * (j + k)), _mm_unpacklo_epi16(r0, r1)); \
        _mm_storeu_si128((__m128i *)(dest + 2 * (j + k) + 8), _mm_unpackhi_epi16(r0, r1)); \
      } \
    } \
    if(!(++it & IO_FLUSH_MASK)) { clips += K(hsum)(cnt); cnt = _mm_setzero_si128(); } \
  } \
  j = blocks << 4; \
  { /* remainder: one more pair of draws per channel (even when it is empty) */ \
    size_t const m = n - j; \
    TS t[2][16]; \
    int16_t o[2][16]; \
    for(h = 0; h < ch; ++h) { \
      K(dither16)(&seed[h], dv[h]); \
      memset(t[h], 0, sizeof(t[h])); \
      memcpy(t[h], src[h] + j, m * sizeof(TS)); \
      for(k = 0; k < 16; k += 8) { \
        __m128i r = LD8(t[h] + k, dv[h] + k, &cnt); \
        _mm_storeu_si128((__m128i *)(o[h] + k), r); \
      } \
    } \
    if(ch == 1) memcpy(dest + j, o[0], m * sizeof(int16_t)); \
    else for(c = 0; c < m; ++c) { dest[2 * (j + c)] = o[0][c]; dest[2 * (j + c) + 1] = o[1][c]; } \
  } \
  *seed0 = seed[ch - 1]; \
  return clips + K(hsum)(cnt); \
}
CLIP16D_KERNEL(K(clip16d_f), float, K(ld8_i16_fdi))
CLIP16D_KERNEL(K(clip16d_d), double, K(ld8_i16_ddi))
#undef CLIP16D_KERNEL

/* Interleave entry points. */
#define INTERLEAVE_FN(SUF, TS, GENERIC) \
static size_t K(interleave_##SUF)(soxr_datatype_t type, void * * dest0, \
    void const * const * src, size_t n, unsigned ch, unsigned long * seed) \
{ \
  if(!n) return 0; \
  switch(type & 3) { \
    case SOXR_FLOAT32: K(int_##SUF##_f32)(dest0, src, n, ch); return 0; \
    case SOXR_FLOAT64: K(int_##SUF##_f64)(dest0, src, n, ch); return 0; \
    case SOXR_INT32: \
      if(ch <= 2) { \
        int32_t * dest = (int32_t *) *dest0; \
        size_t clips = K(clip32_##SUF)(dest, (TS const * const *) src, n, ch); \
        *dest0 = dest + n * ch; \
        return clips; \
      } \
      break; \
    case SOXR_INT16: \
      if(ch <= 2) { \
        int16_t * dest = (int16_t *) *dest0; \
        size_t clips = seed? K(clip16d_##SUF)(dest, (TS const * const *) src, n, ch, seed) : \
            K(clip16_##SUF)(dest, (TS const * const *) src, n, ch); \
        *dest0 = dest + n * ch; \
        return clips; \
      } \
      break; \
    default: return 0; \
  } \
  return GENERIC(type, dest0, src, n, ch, seed); \
}

static size_t K(generic_f)(soxr_datatype_t type, void * * dest0, void const * const * src,
    size_t n, unsigned ch, unsigned long * seed)
{ return soxr_io_generic.interleave[0](type, dest0, src, n, ch, seed); }
static size_t K(generic_d)(soxr_datatype_t type, void * * dest0, void const * const * src,
    size_t n, unsigned ch, unsigned long * seed)
{ return soxr_io_generic.interleave[1](type, dest0, src, n, ch, seed); }

INTERLEAVE_FN(f, float, K(generic_f))
INTERLEAVE_FN(d, double, K(generic_d))
#undef INTERLEAVE_FN

soxr_io_ops_t const IO_CAT(soxr_io_, IO_ISA) = {
  { K(deinterleave_f), K(deinterleave_d) },
  { K(interleave_f), K(interleave_d) }
};
