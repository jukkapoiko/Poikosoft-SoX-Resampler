/*
 * SoXR-Poikosoft | Extreme FFT convolution kernels (template, no include guard).
 *
 * Instantiated by ddx-scalar.c, ddx-sse2.c, ddx-avx.c and ddx-avx2.c, each of
 * which defines the ISA_* macros below before including this file.
 *
 *   ISA_NAME  ISA_FMA (0|1)  ISA_W (1|2|4)  ISA_VT
 *   ISA_LOAD ISA_LOADU ISA_STORE ISA_STOREU ISA_SET1 ISA_ZERO ISA_ADD ISA_SUB ISA_MUL
 *   ISA_FMA3 ISA_FMS3 ISA_FNMA3          (only when ISA_FMA)
 *   ISA_TRANSPOSE(...)   W=4: (a,b,c,d) in place 4x4;  W=2: (a,b) in place 2x2
 *   ISA_REVERSE(v)       lane reversal (W>1)
 *
 * Mathematics (n real samples, nc = n/2, DFT convention e^{-2 pi i jk/N}):
 *   z[j] = x[2j] + i x[2j+1],  Z = FFT_nc(z)
 *   Z'[k] = a_k Z[k] + b_k conj(Z[nc-k])           (spectrum merge, see ddx-plan.c)
 *   F = FFT_nc(conj(Z') / nc)   =>   y[2j] = Re F[j],  y[2j+1] = -Im F[j]
 * where y is the circular convolution of x with the filter.  a_k, b_k fold the
 * real-signal split, the filter spectrum, the merge and the 1/nc scaling.
 *
 * The nc-point FFT with w lanes: lane c runs the m = nc/w point FFT of
 * z[w*j + c] (radix-4 DIT, input read in bit-reversed order, twiddles are
 * lane-broadcast), then one cross-lane pass applies e^{-2 pi i c k/nc} and the
 * w-point DFT across the lanes, writing natural order.
 *
 * LGPL v2.1.
 */

#include <assert.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "soxr-config.h"
#include "internal.h"
#include "cr.h"
#include "ddx.h"
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#include "pffft-backend-util.h"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#define DDX_FMA ISA_FMA

/* ---- scalar (plain double) primitives ----------------------------------- */
#define DDX_PFX s
#define DDX_VT double
#define DDX_LANES 1
#define OP_LOAD(p) (*(p))
#define OP_LOADU(p) (*(p))
#define OP_STORE(p, v) (*(p) = (v))
#define OP_STOREU(p, v) (*(p) = (v))
#define OP_SET1(x) (x)
#define OP_ZERO() (0.0)
#define OP_ADD(a, b) ((a) + (b))
#define OP_SUB(a, b) ((a) - (b))
#define OP_MUL(a, b) ((a) * (b))
#if ISA_FMA
#define OP_FMA(a, b, c) _mm_cvtsd_f64(_mm_fmadd_sd(_mm_set_sd(a), _mm_set_sd(b), _mm_set_sd(c)))
#define OP_FMS(a, b, c) _mm_cvtsd_f64(_mm_fmsub_sd(_mm_set_sd(a), _mm_set_sd(b), _mm_set_sd(c)))
#define OP_FNMA(a, b, c) _mm_cvtsd_f64(_mm_fnmadd_sd(_mm_set_sd(a), _mm_set_sd(b), _mm_set_sd(c)))
#endif
#include "ddx-prims.h"
#undef DDX_PFX
#undef DDX_VT
#undef DDX_LANES
#undef OP_LOAD
#undef OP_LOADU
#undef OP_STORE
#undef OP_STOREU
#undef OP_SET1
#undef OP_ZERO
#undef OP_ADD
#undef OP_SUB
#undef OP_MUL
#undef OP_FMA
#undef OP_FMS
#undef OP_FNMA

/* ---- native vector primitives -------------------------------------------- */
#if ISA_W > 1
#define DDX_PFX v
#define DDX_VT ISA_VT
#define DDX_LANES ISA_W
#define OP_LOAD ISA_LOAD
#define OP_LOADU ISA_LOADU
#define OP_STORE ISA_STORE
#define OP_STOREU ISA_STOREU
#define OP_SET1 ISA_SET1
#define OP_ZERO ISA_ZERO
#define OP_ADD ISA_ADD
#define OP_SUB ISA_SUB
#define OP_MUL ISA_MUL
#if ISA_FMA
#define OP_FMA ISA_FMA3
#define OP_FMS ISA_FMS3
#define OP_FNMA ISA_FNMA3
#endif
#include "ddx-prims.h"
#undef DDX_PFX
#undef DDX_VT
#undef DDX_LANES
#undef OP_LOAD
#undef OP_LOADU
#undef OP_STORE
#undef OP_STOREU
#undef OP_SET1
#undef OP_ZERO
#undef OP_ADD
#undef OP_SUB
#undef OP_MUL
#undef OP_FMA
#undef OP_FMS
#undef OP_FNMA
#define VX(x) ddxv_##x
#define VOP_LOAD ISA_LOAD
#define VOP_LOADU ISA_LOADU
#define VOP_SET1 ISA_SET1
#else
#define VX(x) ddxs_##x
#define VOP_LOAD(p) (*(p))
#define VOP_LOADU(p) (*(p))
#define VOP_SET1(x) (x)
#endif
#define SX(x) ddxs_##x

#define LW ISA_W
#define EL (4 * LW)
#define DDX_XCAT_(a, b) a##b
#define DDX_XCAT(a, b) DDX_XCAT_(a, b)
#define K(name) DDX_XCAT(DDX_XCAT(ddx_, ISA_NAME), DDX_XCAT(_, name))

typedef VX(zd) vzd;
typedef VX(zw) vzw;
typedef SX(zd) szd;
typedef SX(zw) szw;

/* Broadcast one twiddle (tws consecutive doubles) to all lanes. */
static inline vzw K(zw_bcast)(double const * t)
{
  vzw w;
  w.rh = VOP_SET1(t[0]); w.rl = VOP_SET1(t[1]);
  w.ih = VOP_SET1(t[2]); w.il = VOP_SET1(t[3]);
#if ISA_FMA
  w.rhh = w.rhl = w.ihh = w.ihl = VOP_SET1(0.0);
#else
  w.rhh = VOP_SET1(t[4]); w.rhl = VOP_SET1(t[5]);
  w.ihh = VOP_SET1(t[6]); w.ihl = VOP_SET1(t[7]);
#endif
  return w;
}
#if LW > 1
/* Per-lane twiddles: component arrays `stride` apart, LW consecutive entries. */
static inline vzw K(zw_vload)(double const * t, size_t stride)
{
  vzw w;
  w.rh = VOP_LOAD(t); w.rl = VOP_LOAD(t + stride);
  w.ih = VOP_LOAD(t + 2 * stride); w.il = VOP_LOAD(t + 3 * stride);
#if ISA_FMA
  w.rhh = w.rhl = w.ihh = w.ihl = VOP_SET1(0.0);
#else
  w.rhh = VOP_LOAD(t + 4 * stride); w.rhl = VOP_LOAD(t + 5 * stride);
  w.ihh = VOP_LOAD(t + 6 * stride); w.ihl = VOP_LOAD(t + 7 * stride);
#endif
  return w;
}
#endif

/* ---- radix-4 butterfly ---------------------------------------------------- */
#define BFLY_STORE(p0, p1, p2, p3, a0, t1, t2, t3) \
  do { \
    vzd u0_ = VX(z_add)(a0, t1), u1_ = VX(z_sub)(a0, t1); \
    vzd u2_ = VX(z_add)(t2, t3), u3_ = VX(z_sub)(t2, t3); \
    VX(z_store)(p0, VX(z_add)(u0_, u2_)); \
    VX(z_store)(p2, VX(z_sub)(u0_, u2_)); \
    VX(z_store)(p1, VX(z_sub_i)(u1_, u3_)); \
    VX(z_store)(p3, VX(z_add_i)(u1_, u3_)); \
  } while(0)

static inline void K(bfly)(double * p0, size_t h, double const * t, int tws)
{
  double * p1 = p0 + EL * h, * p2 = p1 + EL * h, * p3 = p2 + EL * h;
  vzd a0 = VX(z_load)(p0), a1 = VX(z_load)(p1), a2 = VX(z_load)(p2), a3 = VX(z_load)(p3);
  vzw v = K(zw_bcast)(t), v2 = K(zw_bcast)(t + tws), v3 = K(zw_bcast)(t + 2 * tws);
  vzd t1 = VX(z_mul)(a1, v2), t2 = VX(z_mul)(a2, v), t3 = VX(z_mul)(a3, v3);
  BFLY_STORE(p0, p1, p2, p3, a0, t1, t2, t3);
}
static inline void K(bfly_triv)(double * p0, size_t h)
{
  double * p1 = p0 + EL * h, * p2 = p1 + EL * h, * p3 = p2 + EL * h;
  vzd a0 = VX(z_load)(p0), a1 = VX(z_load)(p1), a2 = VX(z_load)(p2), a3 = VX(z_load)(p3);
  BFLY_STORE(p0, p1, p2, p3, a0, a1, a2, a3);
}

static void K(pass_r4)(double * b, size_t m, size_t h, double const * tw, int tws)
{
  size_t g, j;
  for(g = 0; g < m; g += 4 * h) {
    double * p = b + EL * g;
    K(bfly_triv)(p, h);
    for(j = 1; j < h; ++j) K(bfly)(p + EL * j, h, tw + 3 * (size_t) tws * j, tws);
  }
}

/* The first pass reads z in bit-reversed order.  The butterflies g, g + q/DDX_PG, ... (q = number of
 * butterflies) read the same 64-byte lines, because rev[g] differs only in its low log2(DDX_PG) bits
 * between them; they are run back to back, so that each line is fetched once instead of two, four
 * or eight times (the lines are touched by LW consecutive elements per vector load).  The lines
 * of the group DDX_P0_PD steps ahead are prefetched, since the hardware prefetchers cannot follow a
 * bit reversal.  The butterflies are independent, so the results are bit-identical to the plain
 * order; the gain is 7-10 % of the FFT time for 2^17-point and larger transforms (working set
 * above the L2 cache). */
#define DDX_PG (8 / LW)
#ifndef DDX_P0_PD
#define DDX_P0_PD 4
#endif
#if defined(__GNUC__) || defined(__clang__)
#define DDX_PREFETCH(p) __builtin_prefetch((p), 0, 2)
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <xmmintrin.h>
#define DDX_PREFETCH(p) _mm_prefetch((char const *)(p), _MM_HINT_T1)
#else
#define DDX_PREFETCH(p) ((void) 0)
#endif

/* First pass, even log2(m): radix-4 with trivial twiddles, bit-reversed gather. */
static void K(pass0_r4)(ddx_plan const * pl, double const * a, double * b)
{
  size_t q = pl->m >> 2, qg = q / DDX_PG, g0, j, sa = pl->sa;
  uint32_t const * rev = pl->rev;
  if(qg == 0) { qg = q; } /* too short to group: PG == 1 behaviour below */
  for(g0 = 0; g0 < qg; ++g0) {
    size_t gp = g0 + DDX_P0_PD < qg ? g0 + DDX_P0_PD : g0, rp = LW * (size_t) rev[gp], i;
    for(i = 0; i < 4; ++i) {
      double const * s = a + rp + LW * q * i;
      DDX_PREFETCH(s); DDX_PREFETCH(s + sa); DDX_PREFETCH(s + 2 * sa); DDX_PREFETCH(s + 3 * sa);
    }
    for(j = 0; j < (q / qg); ++j) {
      size_t g = g0 + j * qg, r = rev[g];
      vzd a0 = VX(zs_load)(a + LW * r, sa);
      vzd a1 = VX(zs_load)(a + LW * (r + 2 * q), sa);
      vzd a2 = VX(zs_load)(a + LW * (r + q), sa);
      vzd a3 = VX(zs_load)(a + LW * (r + 3 * q), sa);
      double * p = b + EL * 4 * g;
      BFLY_STORE(p, p + EL, p + 2 * EL, p + 3 * EL, a0, a1, a2, a3);
    }
  }
}
/* First stage, odd log2(m): radix-2 with trivial twiddles. */
static void K(pass0_r2)(ddx_plan const * pl, double const * a, double * b)
{
  size_t hm = pl->m >> 1, qg = hm / DDX_PG, g0, j, sa = pl->sa;
  uint32_t const * rev = pl->rev;
  if(qg == 0) { qg = hm; }
  for(g0 = 0; g0 < qg; ++g0) {
    size_t gp = g0 + DDX_P0_PD < qg ? g0 + DDX_P0_PD : g0, rp = LW * (size_t) rev[gp], i;
    for(i = 0; i < 2; ++i) {
      double const * s = a + rp + LW * hm * i;
      DDX_PREFETCH(s); DDX_PREFETCH(s + sa); DDX_PREFETCH(s + 2 * sa); DDX_PREFETCH(s + 3 * sa);
    }
    for(j = 0; j < (hm / qg); ++j) {
      size_t g = g0 + j * qg, r = rev[g];
      vzd a0 = VX(zs_load)(a + LW * r, sa), a1 = VX(zs_load)(a + LW * (r + hm), sa);
      double * p = b + EL * 2 * g;
      VX(z_store)(p, VX(z_add)(a0, a1));
      VX(z_store)(p + EL, VX(z_sub)(a0, a1));
    }
  }
}

/* ---- cross-lane pass: AoSoA b -> natural split a ---------------------------- */
#if LW == 4
static void K(cross)(ddx_plan const * pl, double const * b, double * a)
{
  size_t m = pl->m, sa = pl->sa, kb, ts = (size_t) pl->tws;
  double const * tx = pl->twx;
  for(kb = 0; kb < m; kb += 4, tx += 3 * ts * 4) {
    vzd e0 = VX(z_load)(b + EL * kb), e1 = VX(z_load)(b + EL * (kb + 1));
    vzd e2 = VX(z_load)(b + EL * (kb + 2)), e3 = VX(z_load)(b + EL * (kb + 3));
    vzd t0, t1, t2, t3, u0, u1, u2, u3, x0, x1, x2, x3;
    ISA_TRANSPOSE(e0.re.hi, e1.re.hi, e2.re.hi, e3.re.hi);
    ISA_TRANSPOSE(e0.re.lo, e1.re.lo, e2.re.lo, e3.re.lo);
    ISA_TRANSPOSE(e0.im.hi, e1.im.hi, e2.im.hi, e3.im.hi);
    ISA_TRANSPOSE(e0.im.lo, e1.im.lo, e2.im.lo, e3.im.lo);
    /* e_c now holds lane c's four consecutive k1 values */
    t0 = e0;
    t1 = VX(z_mul)(e1, K(zw_vload)(tx, 4));
    t2 = VX(z_mul)(e2, K(zw_vload)(tx + ts * 4, 4));
    t3 = VX(z_mul)(e3, K(zw_vload)(tx + 2 * ts * 4, 4));
    u0 = VX(z_add)(t0, t2); u1 = VX(z_sub)(t0, t2);
    u2 = VX(z_add)(t1, t3); u3 = VX(z_sub)(t1, t3);
    x0 = VX(z_add)(u0, u2); x2 = VX(z_sub)(u0, u2);
    x1 = VX(z_sub_i)(u1, u3); x3 = VX(z_add_i)(u1, u3);
    VX(zs_store)(a + kb, sa, x0);
    VX(zs_store)(a + kb + m, sa, x1);
    VX(zs_store)(a + kb + 2 * m, sa, x2);
    VX(zs_store)(a + kb + 3 * m, sa, x3);
  }
}
#elif LW == 2
static void K(cross)(ddx_plan const * pl, double const * b, double * a)
{
  size_t m = pl->m, sa = pl->sa, kb, ts = (size_t) pl->tws;
  double const * tx = pl->twx;
  for(kb = 0; kb < m; kb += 2, tx += ts * 2) {
    vzd e0 = VX(z_load)(b + EL * kb), e1 = VX(z_load)(b + EL * (kb + 1));
    vzd t1, x0, x1;
    ISA_TRANSPOSE(e0.re.hi, e1.re.hi);
    ISA_TRANSPOSE(e0.re.lo, e1.re.lo);
    ISA_TRANSPOSE(e0.im.hi, e1.im.hi);
    ISA_TRANSPOSE(e0.im.lo, e1.im.lo);
    t1 = VX(z_mul)(e1, K(zw_vload)(tx, 2));
    x0 = VX(z_add)(e0, t1); x1 = VX(z_sub)(e0, t1);
    VX(zs_store)(a + kb, sa, x0);
    VX(zs_store)(a + kb + m, sa, x1);
  }
}
#else
static void K(cross)(ddx_plan const * pl, double const * b, double * a)
{
  size_t m = pl->m, sa = pl->sa, e;
  for(e = 0; e < m; ++e) {
    a[e] = b[4 * e]; a[sa + e] = b[4 * e + 1];
    a[2 * sa + e] = b[4 * e + 2]; a[3 * sa + e] = b[4 * e + 3];
  }
}
#endif

/* Forward nc-point FFT: natural split a -> (scratch AoSoA b) -> natural split a. */
static void K(fft)(ddx_plan const * pl, double * a, double * b)
{
  int p;
  if(pl->first_r2) K(pass0_r2)(pl, a, b); else K(pass0_r4)(pl, a, b);
  for(p = 0; p < pl->npass; ++p)
    K(pass_r4)(b, pl->m, pl->pass_h[p], pl->tw + pl->pass_off[p], pl->tws);
  K(cross)(pl, b, a);
}

/* ---- spectrum merge ------------------------------------------------------------- */
/* Scalar handling of one bin pair (k, nc-k); self-paired when k == nc-k (mod nc). */
static void K(spec_s)(ddx_plan const * pl, double * a, size_t k)
{
  size_t nc = pl->nc, sa = pl->sa, kp = k ? nc - k : 0, ss = pl->spec_stride;
  double const * s = pl->spec;
  szd u = SX(zs_load)(a + k, sa), v = SX(zs_load)(a + kp, sa);
  szd a1 = SX(zs_load)(s + k, ss), b1 = SX(zs_load)(s + 4 * ss + k, ss);
  szd p1 = SX(z_add)(SX(z_mul)(u, SX(zw_make)(a1.re, a1.im)),
                     SX(z_mul)(SX(z_conj)(v), SX(zw_make)(b1.re, b1.im)));
  if(kp == k) {
    SX(zs_store)(a + k, sa, SX(z_conj)(p1));
  } else {
    szd a2 = SX(zs_load)(s + 8 * ss + k, ss), b2 = SX(zs_load)(s + 12 * ss + k, ss);
    szd p2 = SX(z_add)(SX(z_mul)(v, SX(zw_make)(a2.re, a2.im)),
                       SX(z_mul)(SX(z_conj)(u), SX(zw_make)(b2.re, b2.im)));
    SX(zs_store)(a + k, sa, SX(z_conj)(p1));
    SX(zs_store)(a + kp, sa, SX(z_conj)(p2));
  }
}

static void K(spec)(ddx_plan const * pl, double * a)
{
  size_t nc = pl->nc, sa = pl->sa, half = nc >> 1, ss = pl->spec_stride;
  size_t nv = (half - 1) / LW, t, k;
  double const * s = pl->spec;
  for(t = 0; t < nv; ++t) {
    size_t kk = 1 + LW * t, kp = nc - kk - (LW - 1);
    vzd u = VX(zs_loadu)(a + kk, sa), v = VX(zs_loadu)(a + kp, sa);
    vzd a1 = VX(zs_loadu)(s + kk, ss), b1 = VX(zs_loadu)(s + 4 * ss + kk, ss);
    vzd a2 = VX(zs_loadu)(s + 8 * ss + kk, ss), b2 = VX(zs_loadu)(s + 12 * ss + kk, ss);
    vzd p1, p2;
#if LW > 1
    v.re.hi = ISA_REVERSE(v.re.hi); v.re.lo = ISA_REVERSE(v.re.lo);
    v.im.hi = ISA_REVERSE(v.im.hi); v.im.lo = ISA_REVERSE(v.im.lo);
#endif
    p1 = VX(z_add)(VX(z_mul)(u, VX(zw_make)(a1.re, a1.im)),
                   VX(z_mul)(VX(z_conj)(v), VX(zw_make)(b1.re, b1.im)));
    p2 = VX(z_add)(VX(z_mul)(v, VX(zw_make)(a2.re, a2.im)),
                   VX(z_mul)(VX(z_conj)(u), VX(zw_make)(b2.re, b2.im)));
    p1 = VX(z_conj)(p1); p2 = VX(z_conj)(p2);
#if LW > 1
    p2.re.hi = ISA_REVERSE(p2.re.hi); p2.re.lo = ISA_REVERSE(p2.re.lo);
    p2.im.hi = ISA_REVERSE(p2.im.hi); p2.im.lo = ISA_REVERSE(p2.im.lo);
#endif
    VX(zs_storeu)(a + kk, sa, p1);
    VX(zs_storeu)(a + kp, sa, p2);
  }
  for(k = 1 + LW * nv; k < half; ++k) K(spec_s)(pl, a, k);
  K(spec_s)(pl, a, 0);
  K(spec_s)(pl, a, half);
}

/* One filtered block: a holds z (natural split) on entry and F on exit. */
static void K(block)(ddx_plan const * pl, double * a, double * b)
{
  K(fft)(pl, a, b);
  K(spec)(pl, a);
  K(fft)(pl, a, b);
}


/* ======================= polyphase FIR kernels (Extreme) ======================= *
 * Vectors run over the filter taps; four (two, one) outputs are computed per
 * iteration so that the horizontal reduction is a 4x4 (2x2) transpose plus
 * vector additions.  The dot product keeps the hi parts in a compensated
 * (TwoSum) accumulator and the error terms in a plain double accumulator.
 * Input samples are double-double AoS (hi, lo); ISA_LOAD_DD deinterleaves LW of
 * them into a hi vector and a lo vector in the lane order ISA_PERM(k).
 * Packed coefficients: [phase][group of LW taps][plane][PV vectors of LW lanes],
 * PV = 2 (hi, lo) with FMA, 4 (hi, lo, split of hi) without.  Plane 0 is the
 * highest power (Horner order); the rational (order 0) filter has one plane. */
#if ISA_W > 1
#define DVT ISA_VT
#define VO_LOAD ISA_LOAD
#define VO_LOADU ISA_LOADU
#define VO_STOREU ISA_STOREU
#define VO_SET1 ISA_SET1
#define VO_ZERO ISA_ZERO
#define VO_ADD ISA_ADD
#define VO_SUB ISA_SUB
#define VO_MUL ISA_MUL
#if ISA_FMA
#define VO_FMA ISA_FMA3
#define VO_FMS ISA_FMS3
#endif
#else
#define DVT double
#define VO_LOAD(p) (*(p))
#define VO_LOADU(p) (*(p))
#define VO_STOREU(p, v) (*(p) = (v))
#define VO_SET1(x) (x)
#define VO_ZERO() (0.0)
#define VO_ADD(a, b) ((a) + (b))
#define VO_SUB(a, b) ((a) - (b))
#define VO_MUL(a, b) ((a) * (b))
#endif
#define PV (ISA_FMA ? 2 : 4)
#define NOUT LW

typedef SX(dd) sdd;
typedef VX(dd) vdd;

/* s += x*c for LW taps; (sh, sl) running sum, x and c as (hi, lo) vectors. */
static inline void K(mac)(DVT * sh, DVT * sl, DVT xh, DVT xl, DVT ch, DVT cl, DVT chh, DVT chl)
{
  DVT p = VO_MUL(xh, ch), e, s, bb, t;
#if ISA_FMA
  e = VO_FMS(xh, ch, p);
  e = VO_FMA(xh, cl, e);
  e = VO_FMA(xl, ch, e);
  (void) chh; (void) chl;
#else
  { DVT xhh, xhl;
    VX(split)(xh, &xhh, &xhl);
    e = VO_SUB(VO_MUL(xhh, chh), p);
    e = VO_ADD(e, VO_MUL(xhh, chl));
    e = VO_ADD(e, VO_MUL(xhl, chh));
    e = VO_ADD(e, VO_MUL(xhl, chl));
    e = VO_ADD(e, VO_ADD(VO_MUL(xh, cl), VO_MUL(xl, ch)));
  }
#endif
  s = VO_ADD(*sh, p); bb = VO_SUB(s, *sh);
  t = VO_ADD(VO_SUB(*sh, VO_SUB(s, bb)), VO_SUB(p, bb));
  *sh = s; *sl = VO_ADD(*sl, VO_ADD(e, t));
}

#if ISA_FMA
#define CLOAD(c, a, b, hh, hl) \
  do { (a) = VO_LOAD(c); (b) = VO_LOAD((c) + LW); (hh) = (hl) = VO_ZERO(); } while(0)
#else
#define CLOAD(c, a, b, hh, hl) \
  do { (a) = VO_LOAD(c); (b) = VO_LOAD((c) + LW); \
       (hh) = VO_LOAD((c) + 2 * LW); (hl) = VO_LOAD((c) + 3 * LW); } while(0)
#endif

/* Sum of the LW lanes (hi parts, lo parts) as one double-double. */
static inline sdd K(hsum)(DVT sh, DVT sl)
{
  double th[LW], tl[LW];
  sdd a;
  int k;
  VO_STOREU(th, sh); VO_STOREU(tl, sl);
  a.hi = th[0]; a.lo = tl[0];
  for(k = 1; k < LW; ++k) { sdd b; b.hi = th[k]; b.lo = tl[k]; a = SX(dd_add)(a, b); }
  return a;
}

static int K(pack)(stage_t * p, int order)
{
  rate_shared_t * sh = p->shared;
  size_t const taps = (size_t) p->n, per = (size_t)(order + 1), ng = taps / LW;
  size_t const nph = order ? ((size_t)1 << p->phase_bits) : (size_t) p->L;
  size_t const gsz = per * PV * LW;
  soxr_dd_t const * src = sh ? sh->poly_dd : NULL;
  double * pk;
  size_t ph, g, q, k;
  if(!src || !taps || !nph) return -1;
  if(sh->extreme_pack) return 0;
  if(ng && nph > SIZE_MAX / sizeof(double) / ng / gsz) return -1;
  pk = soxr_pffft_aligned_calloc(nph * ng * gsz + 1, sizeof(double));
  if(!pk) return -1;
  for(ph = 0; ph < nph; ++ph) for(g = 0; g < ng; ++g) for(q = 0; q < per; ++q) {
    double * base = pk + ((ph * ng + g) * per + q) * PV * LW;
    for(k = 0; k < LW; ++k) {
      size_t const t = g * LW + (size_t) ISA_PERM(k);
      soxr_dd_t const c = src[taps * per * ph + per * t + q];
      base[k] = c.hi; base[LW + k] = c.lo;
      if(PV == 4) {
        double tt = 134217729.0 * c.hi, hh = tt - (tt - c.hi);
        base[2 * LW + k] = hh; base[3 * LW + k] = c.hi - hh;
      }
    }
  }
  sh->extreme_pack = pk;
  return 0;
}

/* Rational polyphase filter (order 0). */
static void K(poly0)(stage_t * p, fifo_t * output_fifo)
{
  int const num_in = min(stage_occupancy(p), p->input_size);
  if(num_in) {
    double const * const input = (double const *) fifo_read_ptr(&p->fifo) + 2 * (size_t) p->pre;
    int const L = p->L, step = p->step.integer, taps = p->n;
    int const ng = taps / LW, tail0 = ng * LW;
    int const sd = step / L, sr = step % L, lim = num_in * L;
    int at = p->at.integer, div = at / L, rem = at % L;
    int const nout = (lim - at + step - 1) / step;
    double * const output = (double *) fifo_reserve(output_fifo, nout);
    double const * const pk = p->shared->extreme_pack;
    soxr_dd_t const * const co = p->shared->poly_dd;
    size_t const gs = (size_t) PV * LW, ps = (size_t) ng * gs;
    int i = 0, g, o, t;
    if(!output || !pk || !co) { soxr_stage_oom(p); return; }
    for(; at + (NOUT - 1) * step < lim; i += NOUT, at += NOUT * step) {
      int d[NOUT], r[NOUT];
      DVT sh[NOUT], sl[NOUT];
      double th[LW], tl[LW];
      vdd res;
      d[0] = div; r[0] = rem;
      for(o = 1; o < NOUT; ++o) {
        d[o] = d[o - 1] + sd; r[o] = r[o - 1] + sr;
        if(r[o] >= L) { r[o] -= L; ++d[o]; }
      }
      for(o = 0; o < NOUT; ++o) { sh[o] = VO_ZERO(); sl[o] = VO_ZERO(); }
      for(g = 0; g < ng; ++g)
        for(o = 0; o < NOUT; ++o) {
          double const * c = pk + ps * (size_t) r[o] + gs * (size_t) g;
          DVT xh, xl, ch, cl, chh, chl;
          ISA_LOAD_DD(input + 2 * ((size_t) d[o] + (size_t) g * LW), xh, xl);
          CLOAD(c, ch, cl, chh, chl);
          K(mac)(&sh[o], &sl[o], xh, xl, ch, cl, chh, chl);
        }
#if LW == 4
      ISA_TRANSPOSE(sh[0], sh[1], sh[2], sh[3]);
      ISA_TRANSPOSE(sl[0], sl[1], sl[2], sl[3]);
      { vdd a, b, c2, d2;
        a.hi = sh[0]; a.lo = sl[0]; b.hi = sh[1]; b.lo = sl[1];
        c2.hi = sh[2]; c2.lo = sl[2]; d2.hi = sh[3]; d2.lo = sl[3];
        res = VX(dd_add)(VX(dd_add)(a, b), VX(dd_add)(c2, d2)); }
#elif LW == 2
      ISA_TRANSPOSE(sh[0], sh[1]);
      ISA_TRANSPOSE(sl[0], sl[1]);
      { vdd a, b;
        a.hi = sh[0]; a.lo = sl[0]; b.hi = sh[1]; b.lo = sl[1];
        res = VX(dd_add)(a, b); }
#else
      res.hi = sh[0]; res.lo = sl[0];
#endif
      VO_STOREU(th, res.hi); VO_STOREU(tl, res.lo);
      for(o = 0; o < NOUT; ++o) {
        sdd a;
        a.hi = th[o]; a.lo = tl[o];
        for(t = tail0; t < taps; ++t) {
          sdd x, c;
          x.hi = input[2 * ((size_t) d[o] + (size_t) t)];
          x.lo = input[2 * ((size_t) d[o] + (size_t) t) + 1];
          c.hi = co[(size_t) taps * (size_t) r[o] + (size_t) t].hi;
          c.lo = co[(size_t) taps * (size_t) r[o] + (size_t) t].lo;
          a = SX(dd_add)(a, SX(dd_mul)(x, c));
        }
        output[2 * (size_t)(i + o)] = a.hi; output[2 * (size_t)(i + o) + 1] = a.lo;
      }
      div = d[NOUT - 1] + sd; rem = r[NOUT - 1] + sr;
      if(rem >= L) { rem -= L; ++div; }
    }
    for(; at < lim; ++i, at += step) {
      double const * in = input + 2 * (size_t) div;
      DVT sh = VO_ZERO(), sl = VO_ZERO();
      sdd a;
      for(g = 0; g < ng; ++g) {
        double const * c = pk + ps * (size_t) rem + gs * (size_t) g;
        DVT xh, xl, ch, cl, chh, chl;
        ISA_LOAD_DD(in + 2 * (size_t) g * LW, xh, xl);
        CLOAD(c, ch, cl, chh, chl);
        K(mac)(&sh, &sl, xh, xl, ch, cl, chh, chl);
      }
      a = K(hsum)(sh, sl);
      for(t = tail0; t < taps; ++t) {
        sdd x, c;
        x.hi = in[2 * (size_t) t]; x.lo = in[2 * (size_t) t + 1];
        c.hi = co[(size_t) taps * (size_t) rem + (size_t) t].hi;
        c.lo = co[(size_t) taps * (size_t) rem + (size_t) t].lo;
        a = SX(dd_add)(a, SX(dd_mul)(x, c));
      }
      output[2 * (size_t) i] = a.hi; output[2 * (size_t) i + 1] = a.lo;
      div += sd; rem += sr;
      if(rem >= L) { rem -= L; ++div; }
    }
    assert(i == nout);
    fifo_read(&p->fifo, div, NULL);
    p->at.integer = rem;
  }
}

/* v*x + c for LW taps: v, c and x double-double; x is broadcast. */
static inline vdd K(horner)(vdd v, DVT X, DVT Xh, DVT Xl, DVT Xlo, DVT ch, DVT cl)
{
  DVT p = VO_MUL(v.hi, X), e, s;
  vdd a, b;
#if ISA_FMA
  e = VO_FMS(v.hi, X, p);
  e = VO_FMA(v.lo, X, e);
  (void) Xh; (void) Xl;
#else
  { DVT hh, hl;
    VX(split)(v.hi, &hh, &hl);
    e = VO_SUB(VO_MUL(hh, Xh), p);
    e = VO_ADD(e, VO_MUL(hh, Xl));
    e = VO_ADD(e, VO_MUL(hl, Xh));
    e = VO_ADD(e, VO_MUL(hl, Xl));
    e = VO_ADD(e, VO_MUL(v.lo, X));
  }
#endif
  e = VO_ADD(e, VO_MUL(v.hi, Xlo));
  s = VO_ADD(p, e);
  a.hi = s; a.lo = VO_SUB(e, VO_SUB(s, p));
  b.hi = ch; b.lo = cl;
  return VX(dd_add)(a, b);
}

#define POLY_INTERP_BODY(ORDER) \
{ \
  int const num_in = min(stage_occupancy(p), p->input_size); \
  int const max_out = 1 + (int)(num_in * p->out_in_ratio); \
  double const * const input = (double const *) fifo_read_ptr(&p->fifo) + 2 * (size_t) p->pre; \
  double * const output = (double *) fifo_reserve(output_fifo, max_out); \
  double const * const pk = p->shared->extreme_pack; \
  soxr_dd_t const * const co = p->shared->poly_dd; \
  int const bits = p->phase_bits, taps = p->n, ng = taps / LW, tail0 = ng * LW; \
  size_t const gs = (size_t)((ORDER) + 1) * PV * LW, ps = (size_t) ng * gs; \
  step_t at = p->at; \
  double const xs_scale = ldexp(1., bits - 64); \
  int i = 0, g, t, q; \
  if(!output || !pk || !co) { soxr_stage_oom(p); return; } \
  for(; at.integer < num_in; ++i) { \
    uint32_t const frac = at.fraction; \
    size_t const phase = (size_t)(frac >> (32 - bits)); \
    soxr_dd_t xs = soxr_dd_from((double)(frac << bits) * (1.0 / MULT32)); \
    if(p->use_hi_prec_clock) { \
      xs = soxr_dd_add(xs, soxr_dd_from((double)at.fix.ls.parts.ms * xs_scale)); \
      xs = soxr_dd_add(xs, soxr_dd_from((double)at.fix.ls.parts.ls * (xs_scale / MULT32))); \
    } \
    double const * const in = input + 2 * (size_t) at.integer; \
    DVT const X = VO_SET1(xs.hi), Xlo = VO_SET1(xs.lo); \
    DVT Xh, Xl, sh = VO_ZERO(), sl = VO_ZERO(); \
    sdd a; \
    VX(split)(X, &Xh, &Xl); \
    for(g = 0; g < ng; ++g) { \
      double const * c = pk + ps * phase + gs * (size_t) g; \
      vdd v, x; \
      DVT xh, xl, s, bb, tt, w; \
      v.hi = VO_LOAD(c); v.lo = VO_LOAD(c + LW); \
      for(q = 1; q <= (ORDER); ++q) { \
        double const * cq = c + (size_t) q * PV * LW; \
        v = K(horner)(v, X, Xh, Xl, Xlo, VO_LOAD(cq), VO_LOAD(cq + LW)); \
      } \
      ISA_LOAD_DD(in + 2 * (size_t) g * LW, xh, xl); \
      x.hi = xh; x.lo = xl; \
      v = VX(dd_mul)(v, x); \
      w = v.hi; \
      s = VO_ADD(sh, w); bb = VO_SUB(s, sh); \
      tt = VO_ADD(VO_SUB(sh, VO_SUB(s, bb)), VO_SUB(w, bb)); \
      sh = s; sl = VO_ADD(sl, VO_ADD(v.lo, tt)); \
    } \
    a = K(hsum)(sh, sl); \
    for(t = tail0; t < taps; ++t) { \
      sdd vv, xx, xd; \
      size_t const base = (size_t) taps * (size_t)((ORDER) + 1) * phase + (size_t)((ORDER) + 1) * (size_t) t; \
      vv.hi = co[base].hi; vv.lo = co[base].lo; \
      xd.hi = xs.hi; xd.lo = xs.lo; \
      for(q = 1; q <= (ORDER); ++q) { \
        sdd cc; \
        cc.hi = co[base + (size_t) q].hi; cc.lo = co[base + (size_t) q].lo; \
        vv = SX(dd_add)(SX(dd_mul)(vv, xd), cc); \
      } \
      xx.hi = in[2 * (size_t) t]; xx.lo = in[2 * (size_t) t + 1]; \
      a = SX(dd_add)(a, SX(dd_mul)(vv, xx)); \
    } \
    output[2 * (size_t) i] = a.hi; output[2 * (size_t) i + 1] = a.lo; \
    if(p->use_hi_prec_clock) { \
      uint64_t const was = at.fix.ls.all; \
      at.fix.ls.all += p->step.fix.ls.all; \
      at.whole += p->step.whole + (at.fix.ls.all < was); \
    } else at.whole += p->step.whole; \
  } \
  fifo_trim_by(output_fifo, max_out - i); \
  fifo_read(&p->fifo, at.integer, NULL); \
  p->at.whole = at.fraction; \
  if(p->use_hi_prec_clock) p->at.fix.ls = at.fix.ls; \
}

static void K(poly1)(stage_t * p, fifo_t * output_fifo) POLY_INTERP_BODY(1)
static void K(poly2)(stage_t * p, fifo_t * output_fifo) POLY_INTERP_BODY(2)
static void K(poly3)(stage_t * p, fifo_t * output_fifo) POLY_INTERP_BODY(3)
#undef POLY_INTERP_BODY

/* ======================= half-band decimation (Extreme) ======================= *
 *   out[i] = 0.5*E[i] + sum_{j<n} c[j] * (O[i-1-j] + O[i+j]),   E[s] = x[2s], O[s] = x[2s+1]
 * (double-double samples, double coefficients; identical to the original stage).
 * A chunk of the input is split once into planar hi/lo arrays; then LW
 * consecutive outputs are computed per vector (no horizontal sums), four
 * vectors at a time so that four independent accumulation chains are in flight.
 * The pair sum stays unnormalised, a+b = s + t with s + e = a.hi + b.hi exact and
 * t = e + a.lo + b.lo; c*(s + t) is formed from an exact product of s and c.  The
 * running sum keeps its hi part in a TwoSum accumulator and the corrections in a
 * plain double accumulator (error ~2^-104 of the sum of the magnitudes). */
#define XH_CHUNK 256
#define XH_MAXN  16

/* acc += c * (a + b); (ch, cl) = Veltkamp halves of c (unused with FMA). */
static inline void K(half_step)(DVT * ah, DVT * al, DVT a_h, DVT a_l, DVT b_h, DVT b_l,
    DVT c, DVT ch, DVT cl)
{
  DVT s, e, bb, t, p, ep, S, E;
  s = VO_ADD(a_h, b_h); bb = VO_SUB(s, a_h);
  e = VO_ADD(VO_SUB(a_h, VO_SUB(s, bb)), VO_SUB(b_h, bb));
  t = VO_ADD(VO_ADD(a_l, b_l), e);
  p = VO_MUL(s, c);
#if ISA_FMA
  ep = VO_FMS(s, c, p);
  ep = VO_FMA(t, c, ep);
  (void) ch; (void) cl;
#else
  { DVT sh, sl;
    VX(split)(s, &sh, &sl);
    ep = VO_SUB(VO_MUL(sh, ch), p);
    ep = VO_ADD(ep, VO_MUL(sh, cl));
    ep = VO_ADD(ep, VO_MUL(sl, ch));
    ep = VO_ADD(ep, VO_MUL(sl, cl));
    ep = VO_ADD(ep, VO_MUL(t, c));
  }
#endif
  S = VO_ADD(*ah, p); bb = VO_SUB(S, *ah);
  E = VO_ADD(VO_SUB(*ah, VO_SUB(S, bb)), VO_SUB(p, bb));
  *ah = S; *al = VO_ADD(*al, VO_ADD(ep, E));
}

/* Normalise (ah, al) and store the LW lanes (the first `cnt`) as AoS double-double. */
static inline void K(half_store)(double * out, DVT ah, DVT al, int cnt)
{
  DVT s, e;
  double th[LW], tl[LW];
  int k;
  VX(two_sum)(ah, al, &s, &e);
  VO_STOREU(th, s); VO_STOREU(tl, e);
  for(k = 0; k < cnt; ++k) { out[2 * k] = th[k]; out[2 * k + 1] = tl[k]; }
}

/* Portable double-double fallback for filter lengths the buffers do not cover. */
static void K(half_ref)(stage_t * p, fifo_t * output_fifo)
{
  double const * const c = (double const *) p->coefs;
  double const * in = (double const *) fifo_read_ptr(&p->fifo) + 2 * (size_t) p->pre;
  int const num_in = min(stage_occupancy(p), p->input_size);
  int const num_out = (num_in + 1) >> 1;
  double * const out = (double *) fifo_reserve(output_fifo, num_out);
  int i, j;
  if(!out) { soxr_stage_oom(p); return; }
  for(i = 0; i < num_out; ++i, in += 4) {
    sdd sum;
    sum.hi = .5 * in[0]; sum.lo = .5 * in[1];
    for(j = 0; j < p->n; ++j) {
      sdd a, b, cc;
      a.hi = in[-4 * (j + 1) + 2]; a.lo = in[-4 * (j + 1) + 3];  /* x[2i-(2j+1)] */
      b.hi = in[4 * j + 2]; b.lo = in[4 * j + 3];                /* x[2i+(2j+1)] */
      cc.hi = c[j]; cc.lo = 0;
      sum = SX(dd_add)(sum, SX(dd_mul)(SX(dd_add)(a, b), cc));
    }
    out[2 * i] = sum.hi; out[2 * i + 1] = sum.lo;
  }
  fifo_read(&p->fifo, 2 * num_out, NULL);
}

static void K(half)(stage_t * p, fifo_t * output_fifo)
{
  int const n = p->n;
  double const * const c = (double const *) p->coefs;
  double const * const x = (double const *) fifo_read_ptr(&p->fifo) + 2 * (size_t) p->pre;
  int const num_in = min(stage_occupancy(p), p->input_size);
  int const num_out = (num_in + 1) >> 1;
  double * out;
  double eh[XH_CHUNK + 2 * XH_MAXN + 4], el[XH_CHUNK + 2 * XH_MAXN + 4];
  double oh[XH_CHUNK + 2 * XH_MAXN + 4], ol[XH_CHUNK + 2 * XH_MAXN + 4];
  double ch[XH_MAXN], cl[XH_MAXN];
  int i0, j, t, k;
  if(n < 1 || n > XH_MAXN) { K(half_ref)(p, output_fifo); return; }
  out = (double *) fifo_reserve(output_fifo, num_out);
  if(!out) { soxr_stage_oom(p); return; }
  for(j = 0; j < n; ++j) {
    double const tt = 134217729.0 * c[j], hh = tt - (tt - c[j]);
    ch[j] = hh; cl[j] = c[j] - hh;
  }

  for(i0 = 0; i0 < num_out; i0 += XH_CHUNK) {
    int const m = min(XH_CHUNK, num_out - i0);
    int const np = m + 2 * n - 1;              /* pairs s = i0-n .. i0+m+n-2 */
    double const * const src = x + 4 * ((ptrdiff_t) i0 - n);
    for(t = 0; t < np; ++t) {
      eh[t] = src[4 * t]; el[t] = src[4 * t + 1];
      oh[t] = src[4 * t + 2]; ol[t] = src[4 * t + 3];
    }
    for(t = np; t < np + 4; ++t) eh[t] = el[t] = oh[t] = ol[t] = 0;

    for(k = 0; k + 4 * LW <= m; k += 4 * LW) {
      DVT const half = VO_SET1(.5);
      DVT ah0 = VO_MUL(half, VO_LOADU(eh + n + k)),          al0 = VO_MUL(half, VO_LOADU(el + n + k));
      DVT ah1 = VO_MUL(half, VO_LOADU(eh + n + k + LW)),     al1 = VO_MUL(half, VO_LOADU(el + n + k + LW));
      DVT ah2 = VO_MUL(half, VO_LOADU(eh + n + k + 2 * LW)), al2 = VO_MUL(half, VO_LOADU(el + n + k + 2 * LW));
      DVT ah3 = VO_MUL(half, VO_LOADU(eh + n + k + 3 * LW)), al3 = VO_MUL(half, VO_LOADU(el + n + k + 3 * LW));
      for(j = 0; j < n; ++j) {
        DVT const cj = VO_SET1(c[j]), cjh = VO_SET1(ch[j]), cjl = VO_SET1(cl[j]);
        int const lo = n - 1 - j + k, hi = n + j + k;
        K(half_step)(&ah0, &al0, VO_LOADU(oh + lo),          VO_LOADU(ol + lo),
                                 VO_LOADU(oh + hi),          VO_LOADU(ol + hi),          cj, cjh, cjl);
        K(half_step)(&ah1, &al1, VO_LOADU(oh + lo + LW),     VO_LOADU(ol + lo + LW),
                                 VO_LOADU(oh + hi + LW),     VO_LOADU(ol + hi + LW),     cj, cjh, cjl);
        K(half_step)(&ah2, &al2, VO_LOADU(oh + lo + 2 * LW), VO_LOADU(ol + lo + 2 * LW),
                                 VO_LOADU(oh + hi + 2 * LW), VO_LOADU(ol + hi + 2 * LW), cj, cjh, cjl);
        K(half_step)(&ah3, &al3, VO_LOADU(oh + lo + 3 * LW), VO_LOADU(ol + lo + 3 * LW),
                                 VO_LOADU(oh + hi + 3 * LW), VO_LOADU(ol + hi + 3 * LW), cj, cjh, cjl);
      }
      K(half_store)(out + 2 * ((size_t) i0 + k),            ah0, al0, LW);
      K(half_store)(out + 2 * ((size_t) i0 + k + LW),       ah1, al1, LW);
      K(half_store)(out + 2 * ((size_t) i0 + k + 2 * LW),   ah2, al2, LW);
      K(half_store)(out + 2 * ((size_t) i0 + k + 3 * LW),   ah3, al3, LW);
    }
    for(; k < m; k += LW) { /* the last vector may be partial (zero padded input) */
      DVT const half = VO_SET1(.5);
      DVT ah = VO_MUL(half, VO_LOADU(eh + n + k)), al = VO_MUL(half, VO_LOADU(el + n + k));
      for(j = 0; j < n; ++j) {
        int const lo = n - 1 - j + k, hi = n + j + k;
        K(half_step)(&ah, &al, VO_LOADU(oh + lo), VO_LOADU(ol + lo),
                               VO_LOADU(oh + hi), VO_LOADU(ol + hi),
                     VO_SET1(c[j]), VO_SET1(ch[j]), VO_SET1(cl[j]));
      }
      K(half_store)(out + 2 * ((size_t) i0 + k), ah, al, min(LW, m - k));
    }
  }
  fifo_read(&p->fifo, 2 * num_out, NULL);
}
#undef XH_CHUNK
#undef XH_MAXN

ddx_stage_ops_t const DDX_XCAT(soxr_ddx_stage_, ISA_NAME) = {
  K(poly0), K(poly1), K(poly2), K(poly3), K(pack), K(half)
};

ddx_ops_t const DDX_XCAT(soxr_ddx_, ISA_NAME) = { ISA_NAME_STR, ISA_W, !ISA_FMA, K(block) };
