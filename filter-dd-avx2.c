/* SoX Resampler Library      Copyright (c) 2007-16 robs@users.sourceforge.net
 * Licence for this file: LGPL v2.1                  See LICENCE for details. */

/*
 * SoXR-Poikosoft | Enhanced SoX Resampler Library
 *
 * Module: AVX2/FMA3 double-double Kaiser-windowed-sinc coefficient generator
 *
 * This translation unit is compiled with AVX2 + FMA3 and is only ever
 * entered after a runtime CPU check (soxr_cpu_has_avx2_fma3()).
 *
 * BIT-EXACTNESS.  Every DD primitive below is the lane-wise image of the
 * scalar one in soxr-dd.h: the same IEEE-754 double operations in the same
 * order (TwoSum based soxr_dd_add, FMA based TwoProd, the same three-step
 * division and the same Newton square root).  Only independent coefficients
 * are evaluated side by side, so each lane reproduces the scalar value bit
 * for bit.  The data dependent early exits of the series (dd_sin, dd_i0) are
 * replicated per lane: a lane that would have left its loop is frozen by a
 * blend, and the loop ends when every lane has finished.
 *
 * Original third-party copyrights and license terms are preserved.
 */

#include <math.h>
#include <stddef.h>
#include <immintrin.h>
#include "soxr-config.h"
#include "filter-dd-avx2.h"
#include "soxr-dd-fft.h"

#if defined(__clang__)
  #pragma clang attribute push(__attribute__((target("avx2,fma"))), apply_to=function)
#endif

typedef struct { __m256d hi, lo; } dd4;

static inline dd4 dd4_make(__m256d hi, __m256d lo) { dd4 r; r.hi = hi; r.lo = lo; return r; }
static inline dd4 dd4_from(__m256d x) { return dd4_make(x, _mm256_setzero_pd()); }
static inline dd4 dd4_const(double x) { return dd4_from(_mm256_set1_pd(x)); }
static inline dd4 dd4_splat(soxr_dd_t a)
{ return dd4_make(_mm256_set1_pd(a.hi), _mm256_set1_pd(a.lo)); }

/* == soxr_dd_add() */
static inline dd4 dd4_add(dd4 a, dd4 b)
{
  __m256d s = _mm256_add_pd(a.hi, b.hi);
  __m256d v = _mm256_sub_pd(s, a.hi);
  __m256d e = _mm256_add_pd(_mm256_sub_pd(a.hi, _mm256_sub_pd(s, v)),
                            _mm256_sub_pd(b.hi, v));
  __m256d t = _mm256_add_pd(_mm256_add_pd(a.lo, b.lo), e);
  __m256d h = _mm256_add_pd(s, t);
  return dd4_make(h, _mm256_sub_pd(t, _mm256_sub_pd(h, s)));
}
/* == soxr_dd_neg() (sign-bit flip, as the unary minus of the scalar code) */
static inline dd4 dd4_neg(dd4 a)
{
  __m256d const sign = _mm256_set1_pd(-0.0);
  return dd4_make(_mm256_xor_pd(a.hi, sign), _mm256_xor_pd(a.lo, sign));
}
static inline dd4 dd4_sub(dd4 a, dd4 b) { return dd4_add(a, dd4_neg(b)); }
/* == soxr_dd_product(): fma(a, b, -p) is fmsub(a, b, p) */
static inline dd4 dd4_product(__m256d a, __m256d b)
{
  __m256d p = _mm256_mul_pd(a, b);
  return dd4_make(p, _mm256_fmsub_pd(a, b, p));
}
/* == soxr_dd_mul() */
static inline dd4 dd4_mul(dd4 a, dd4 b)
{
  dd4 p = dd4_product(a.hi, b.hi);
  p = dd4_add(p, dd4_product(a.hi, b.lo));
  p = dd4_add(p, dd4_product(a.lo, b.hi));
  return dd4_add(p, dd4_product(a.lo, b.lo));
}
/* == soxr_dd_div() */
static inline dd4 dd4_div(dd4 a, dd4 b)
{
  dd4 v = dd4_from(_mm256_div_pd(a.hi, b.hi));
  dd4 r = dd4_sub(a, dd4_mul(b, v));
  v = dd4_add(v, dd4_from(_mm256_div_pd(r.hi, b.hi)));
  r = dd4_sub(a, dd4_mul(b, v));
  return dd4_add(v, dd4_from(_mm256_div_pd(r.hi, b.hi)));
}
/* == soxr_dd_sqrt(): lanes with a.hi <= 0 give +0 (also for -0); NaN passes through */
static inline dd4 dd4_sqrt(dd4 a)
{
  __m256d const nonpos = _mm256_cmp_pd(a.hi, _mm256_setzero_pd(), _CMP_LE_OQ);
  dd4 v = dd4_from(_mm256_sqrt_pd(a.hi));
  dd4 r = dd4_add(v, dd4_div(dd4_sub(a, dd4_mul(v, v)), dd4_mul(v, dd4_const(2))));
  return dd4_make(_mm256_andnot_pd(nonpos, r.hi), _mm256_andnot_pd(nonpos, r.lo));
}
static inline dd4 dd4_select(__m256d mask, dd4 yes, dd4 no)
{
  return dd4_make(_mm256_blendv_pd(no.hi, yes.hi, mask),
                  _mm256_blendv_pd(no.lo, yes.lo, mask));
}
static inline __m256d dd4_abs_pd(__m256d x)
{ return _mm256_andnot_pd(_mm256_set1_pd(-0.0), x); }

/* == dd_sin() of filter.c */
static dd4 dd4_sin(dd4 x)
{
  dd4 const pi = dd4_make(_mm256_set1_pd(3.1415926535897931160),
                          _mm256_set1_pd(1.2246467991473532072e-16));
  dd4 const twopi = dd4_mul(pi, dd4_const(2));
  __m256d const n = _mm256_round_pd(
      _mm256_div_pd(x.hi, _mm256_set1_pd(2 * 3.14159265358979323846)),
      _MM_FROUND_CUR_DIRECTION | _MM_FROUND_NO_EXC); /* == nearbyint() */
  dd4 const r = dd4_sub(x, dd4_mul(twopi, dd4_from(n)));
  dd4 const nxx = dd4_neg(dd4_mul(r, r));
  dd4 term = r, sum = r;
  __m256d active = _mm256_castsi256_pd(_mm256_set1_epi32(-1));
  __m256d const tiny = _mm256_set1_pd(1e-35);
  int k;
  for(k = 1; k < 45; ++k) {
    dd4 nt = dd4_mul(term, dd4_div(nxx, dd4_const((double)(2 * k) * (2 * k + 1))));
    dd4 ns = dd4_add(sum, nt);
    term = dd4_select(active, nt, term);
    sum = dd4_select(active, ns, sum);
    /* scalar: if(fabs(term.hi) < 1e-35) break;  (tested after the update) */
    active = _mm256_andnot_pd(_mm256_cmp_pd(dd4_abs_pd(nt.hi), tiny, _CMP_LT_OQ), active);
    if(!_mm256_movemask_pd(active)) break;
  }
  return sum;
}

/* Reduce in units of pi before multiplying by pi. */
static dd4 dd4_sinpi(dd4 a)
{
  dd4 const pi = dd4_make(_mm256_set1_pd(3.1415926535897931160),
                          _mm256_set1_pd(1.2246467991473532072e-16));
  __m256d n = _mm256_round_pd(a.hi, _MM_FROUND_CUR_DIRECTION | _MM_FROUND_NO_EXC);
  __m256d h = _mm256_mul_pd(n, _mm256_set1_pd(.5));
  __m256d parity = _mm256_sub_pd(h, _mm256_floor_pd(h));
  __m256d odd = _mm256_cmp_pd(parity, _mm256_setzero_pd(), _CMP_NEQ_OQ);
  dd4 s = dd4_sin(dd4_mul(pi, dd4_sub(a, dd4_from(n))));
  return dd4_select(odd, dd4_neg(s), s);
}

/* == dd_i0() of filter.c */
static dd4 dd4_i0(dd4 x)
{
  dd4 const x2 = dd4_mul(dd4_mul(x, x), dd4_const(0.25));
  dd4 sum = dd4_const(1), term = sum;
  __m256d active = _mm256_castsi256_pd(_mm256_set1_epi32(-1));
  __m256d const eps = _mm256_set1_pd(2e-34);
  int k;
  for(k = 1; k < 150; ++k) {
    dd4 nt = dd4_mul(term, dd4_div(x2, dd4_const((double) k * k)));
    dd4 ns = dd4_add(sum, nt);
    term = dd4_select(active, nt, term);
    sum = dd4_select(active, ns, sum);
    /* scalar: if(fabs(term.hi) < fabs(sum.hi) * 2e-34) break; */
    active = _mm256_andnot_pd(_mm256_cmp_pd(dd4_abs_pd(nt.hi),
          _mm256_mul_pd(dd4_abs_pd(ns.hi), eps), _CMP_LT_OQ), active);
    if(!_mm256_movemask_pd(active)) break;
  }
  return sum;
}

int soxr_dd_design_kaiser_avx2(soxr_dd_t * h, int m, double beta,
    soxr_dd_t gain, soxr_dd_t inv, soxr_dd_t fcdd, double fc)
{
  int const last = m / 2; /* the scalar loop runs i = 0 .. last */
  dd4 const pi = dd4_make(_mm256_set1_pd(3.1415926535897931160),
                          _mm256_set1_pd(1.2246467991473532072e-16));
  dd4 const dgain = dd4_splat(gain), dinv = dd4_splat(inv), dfc = dd4_splat(fcdd);
  dd4 const dbeta = dd4_const(beta), one = dd4_const(1);
  __m256d const half_m = _mm256_set1_pd(0.5 * m);
  int i;

  for(i = 0; i + 3 <= last; i += 4) {
    double lane_hi[4], lane_lo[4];
    int l;
    /* z = (double)(i+l) - 0.5*m: exact for every lane */
    dd4 const z = dd4_from(_mm256_sub_pd(
          _mm256_setr_pd((double) i, (double)(i + 1), (double)(i + 2), (double)(i + 3)),
          half_m));
    dd4 const zt = dd4_mul(z, dinv);
    dd4 const window_arg = dd4_sub(one, dd4_mul(zt, zt));
    /* centre coefficient (z == 0): a harmless stand-in, replaced below */
    __m256d const centre = _mm256_cmp_pd(z.hi, _mm256_setzero_pd(), _CMP_EQ_OQ);
    dd4 const zs = dd4_select(centre, dd4_const(1), z);
    dd4 const sinc = dd4_select(centre, dfc,
        dd4_div(dd4_sinpi(dd4_mul(zs, dfc)), dd4_mul(pi, zs)));
    dd4 const window = dd4_i0(dd4_mul(dd4_sqrt(window_arg), dbeta));
    dd4 const v = dd4_mul(dd4_mul(sinc, window), dgain);
    _mm256_storeu_pd(lane_hi, v.hi);
    _mm256_storeu_pd(lane_lo, v.lo);
    for(l = 0; l < 4; ++l) {
      soxr_dd_t c = soxr_dd_make(lane_hi[l], lane_lo[l]);
      h[i + l] = c;
      h[m - (i + l)] = c;
    }
  }
  return i;
}

/* Four independent radix-2 butterflies, preserving every DD operation. */
static inline void dd4_transpose(__m256d a, __m256d b, __m256d c, __m256d d,
    __m256d * x, __m256d * y, __m256d * z, __m256d * w)
{
  __m256d ab0 = _mm256_unpacklo_pd(a, b), ab1 = _mm256_unpackhi_pd(a, b);
  __m256d cd0 = _mm256_unpacklo_pd(c, d), cd1 = _mm256_unpackhi_pd(c, d);
  *x = _mm256_permute2f128_pd(ab0, cd0, 0x20);
  *y = _mm256_permute2f128_pd(ab1, cd1, 0x20);
  *z = _mm256_permute2f128_pd(ab0, cd0, 0x31);
  *w = _mm256_permute2f128_pd(ab1, cd1, 0x31);
}
static inline void dd4_load_complex(soxr_dd_complex const * p, dd4 * re, dd4 * im)
{
  dd4_transpose(_mm256_loadu_pd(&p[0].re.hi), _mm256_loadu_pd(&p[1].re.hi),
      _mm256_loadu_pd(&p[2].re.hi), _mm256_loadu_pd(&p[3].re.hi),
      &re->hi, &re->lo, &im->hi, &im->lo);
}
static inline void dd4_store_complex(soxr_dd_complex * p, dd4 re, dd4 im)
{
  __m256d a, b, c, d;
  dd4_transpose(re.hi, re.lo, im.hi, im.lo, &a, &b, &c, &d);
  _mm256_storeu_pd(&p[0].re.hi, a); _mm256_storeu_pd(&p[1].re.hi, b);
  _mm256_storeu_pd(&p[2].re.hi, c); _mm256_storeu_pd(&p[3].re.hi, d);
}
void soxr_dd_fft_stage_avx2(soxr_dd_complex * a, size_t n, size_t len,
    soxr_dd_complex const * twiddles)
{
  size_t half = len / 2;
  for(size_t i = 0; i < n; i += len) {
    for(size_t j = 0; j < half; j += 4) {
      dd4 ur, ui, xr, xi, wr, wi, vr, vi;
      dd4_load_complex(a + i + j, &ur, &ui);
      dd4_load_complex(a + i + j + half, &xr, &xi);
      dd4_load_complex(twiddles + j, &wr, &wi);
      vr = dd4_sub(dd4_mul(xr, wr), dd4_mul(xi, wi));
      vi = dd4_add(dd4_mul(xr, wi), dd4_mul(xi, wr));
      dd4_store_complex(a + i + j, dd4_add(ur, vr), dd4_add(ui, vi));
      dd4_store_complex(a + i + j + half, dd4_sub(ur, vr), dd4_sub(ui, vi));
    }
  }
}

/* Four independent re-anchoring blocks, each with the original 32-step
 * recurrence. No reassociation or reuse of differently rounded roots. */
static void dd4_fft_sincos(dd4 x, dd4 * s, dd4 * c)
{
  dd4 xx = dd4_neg(dd4_mul(x, x));
  dd4 st = x, ct = dd4_const(1.);
  __m256d active = _mm256_castsi256_pd(_mm256_set1_epi32(-1));
  *s = st; *c = ct;
  for(int k = 1; k <= 45; ++k) {
    st = dd4_mul(st, dd4_div(xx, dd4_const((double)(2 * k) * (2 * k + 1))));
    ct = dd4_mul(ct, dd4_div(xx, dd4_const((double)(2 * k - 1) * (2 * k))));
    *s = dd4_select(active, dd4_add(*s, st), *s);
    *c = dd4_select(active, dd4_add(*c, ct), *c);
    active = _mm256_andnot_pd(_mm256_and_pd(
        _mm256_cmp_pd(st.hi, _mm256_setzero_pd(), _CMP_EQ_OQ),
        _mm256_cmp_pd(ct.hi, _mm256_setzero_pd(), _CMP_EQ_OQ)), active);
    if(!_mm256_movemask_pd(active)) break;
  }
}
void soxr_dd_fft_twiddles_avx2(soxr_dd_complex * out, size_t len, int inverse,
    soxr_dd_complex wlen)
{
  dd4 pi = dd4_make(_mm256_set1_pd(3.141592653589793116),
      _mm256_set1_pd(1.2246467991473532072e-16));
  dd4 wr = dd4_splat(wlen.re), wi = dd4_splat(wlen.im);
  __m256d quarter = _mm256_set1_pd((double)(len / 4));
  __m256d half = _mm256_set1_pd((double)(len / 2));
  for(size_t j = 0; j < len / 2; j += 128) {
    __m256d idx = _mm256_setr_pd((double)j, (double)(j+32),
        (double)(j+64), (double)(j+96));
    __m256d flip = _mm256_cmp_pd(idx, quarter, _CMP_GT_OQ);
    __m256d k = _mm256_blendv_pd(idx, _mm256_sub_pd(half, idx), flip);
    __m256d zero = _mm256_cmp_pd(k, _mm256_setzero_pd(), _CMP_EQ_OQ);
    __m256d quad = _mm256_cmp_pd(k, quarter, _CMP_EQ_OQ);
    dd4 r, im;
    dd4_fft_sincos(dd4_mul(pi, dd4_from(_mm256_div_pd(
        _mm256_mul_pd(_mm256_set1_pd(2.), k), _mm256_set1_pd((double)len)))), &im, &r);
    r = dd4_select(flip, dd4_neg(r), r);
    r = dd4_select(zero, dd4_select(flip, dd4_const(-1.), dd4_const(1.)), r);
    im = dd4_select(zero, dd4_const(0.), im);
    r = dd4_select(quad, dd4_const(0.), r);
    im = dd4_select(quad, dd4_const(1.), im);
    if(!inverse) im = dd4_neg(im);
    for(size_t t = 0; t < 32; ++t) {
      __m256d a, b, c, d;
      dd4_transpose(r.hi, r.lo, im.hi, im.lo, &a, &b, &c, &d);
      _mm256_storeu_pd(&out[j+t].re.hi, a);
      _mm256_storeu_pd(&out[j+t+32].re.hi, b);
      _mm256_storeu_pd(&out[j+t+64].re.hi, c);
      _mm256_storeu_pd(&out[j+t+96].re.hi, d);
      dd4 nr = dd4_sub(dd4_mul(r, wr), dd4_mul(im, wi));
      im = dd4_add(dd4_mul(r, wi), dd4_mul(im, wr));
      r = nr;
    }
  }
}

#if defined(__clang__)
  #pragma clang attribute pop
#endif
