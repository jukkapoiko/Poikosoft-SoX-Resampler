/*
 * SoXR-Poikosoft | Extreme (double-double) FFT convolution engine, internal API.
 *
 * The DFT stage of the Extreme engine convolves real blocks of n samples with
 * a fixed real filter.  It uses
 *   - the real-input trick: n real samples are one n/2-point complex FFT,
 *     followed by a fused "split / multiply by filter spectrum / merge" pass,
 *     followed by one more n/2-point complex FFT (the inverse transform is
 *     the forward kernel applied to conjugated data);
 *   - a lane-parallel decomposition: with w SIMD lanes the n/2-point FFT is
 *     w interleaved m = n/(2w)-point radix-4 FFTs run in lock step (twiddles
 *     are broadcasts, no shuffles in the butterflies) plus one cross-lane
 *     pass;
 *   - fast double-double arithmetic (FMA based on AVX2, Dekker/Veltkamp
 *     products elsewhere), see ddx-prims.h.
 *
 * Data layouts (all doubles):
 *   natural split : 4 component arrays (re.hi, re.lo, im.hi, im.lo) of nc
 *                   entries, `sa` doubles apart.  Entry k is complex number k.
 *   AoSoA         : element e = [re.hi|re.lo|im.hi|im.lo], w doubles each.
 *
 * LGPL v2.1.
 */
#ifndef SOXR_DDX_H
#define SOXR_DDX_H

#include <stddef.h>
#include <stdint.h>
#include "soxr-config.h"
#include "soxr-dd-fft.h"

typedef struct ddx_plan {
  size_t n;            /* real block length (power of 2) */
  size_t nc;           /* n / 2: complex FFT length */
  size_t sa;           /* stride (in doubles) of the natural split arrays */
  size_t m;            /* nc / w: length of each lane FFT */
  int w;               /* SIMD lanes: 1, 2 or 4 */
  int split;           /* twiddle tables carry Veltkamp halves (non-FMA ISAs) */
  int tws;             /* doubles per twiddle: 4 or 8 */
  int logm;
  int first_r2;        /* logm odd: leading radix-2 stage instead of radix-4 */
  int npass;           /* radix-4 passes with a twiddle table */
  uint32_t * rev;      /* bit reversal for the first pass */
  size_t * pass_h;     /* h of each twiddle pass */
  size_t * pass_off;   /* offset (doubles) of each pass table inside tw */
  double * tw;         /* [pass][j][v, v^2, v^3][tws] */
  double * twx;        /* [k1/w][(c-1)*tws + comp][k1%w]: one contiguous block per k1 group */
  double * spec;       /* [q*4 + comp][k], stride spec_stride, q: a_k b_k a_k' b_k' */
  size_t spec_stride;
} ddx_plan;

/* Natural-split workspace A: 4*sa doubles; AoSoA workspace B: 4*nc doubles. */
#define DDX_WS_A_DOUBLES(pl) (4 * (pl)->sa)
#define DDX_WS_B_DOUBLES(pl) (4 * (pl)->nc)

/* Builds the tables for filter spectrum h (n complex numbers, the full
 * spectrum of the real filter as computed by soxr_dd_fft).  w and split are
 * properties of the instruction set that will run the plan. */
ddx_plan * soxr_ddx_plan_create(size_t n, soxr_dd_complex const * h, int w, int split);
void soxr_ddx_plan_destroy(ddx_plan *);

/* One instruction set's kernels. */
typedef struct ddx_ops {
  char const * name;
  int w, split;
  /* In place on a (natural split): FFT, spectrum multiplication, FFT.  b is
   * scratch of DDX_WS_B_DOUBLES(plan) doubles.  Output y[2k] = re, y[2k+1] =
   * -im of entry k (the result is conjugated, see ddx-kernels.h). */
  void (*block)(ddx_plan const *, double * a, double * b);
} ddx_ops_t;

extern ddx_ops_t const soxr_ddx_scalar, soxr_ddx_sse2, soxr_ddx_avx, soxr_ddx_avx2;

#endif
