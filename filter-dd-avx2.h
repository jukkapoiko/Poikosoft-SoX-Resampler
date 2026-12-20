/* SoX Resampler Library      Copyright (c) 2007-16 robs@users.sourceforge.net
 * Licence for this file: LGPL v2.1                  See LICENCE for details. */

/*
 * SoXR-Poikosoft | Enhanced SoX Resampler Library
 *
 * Module: AVX2/FMA3 double-double Kaiser-windowed-sinc coefficient generator
 * Features:
 *  - Bit-exact 4-lane evaluation of the scalar DD design loops in filter.c.
 *
 * Original third-party copyrights and license terms are preserved.
 */

#if !defined soxr_filter_dd_avx2_included
#define soxr_filter_dd_avx2_included

#include "soxr-config.h"

/* Computes the leading coefficients i = 0 .. n-1 of the double-double
 * Kaiser-windowed-sinc design (the loop body of lsx_design_lpf_dd() and
 * lsx_design_lpf_extreme_dd()), writing both h[i] and its mirror h[m-i].
 * `inv` is 1/(m/2+rho), `gain` is phases/I0(beta), `fcdd` is the cut-off as a
 * double-double (the sine argument is pi*z*fcdd) and `fc` its double value
 * (used for the centre coefficient).  Every lane performs exactly the same
 * IEEE operations, in the same order, as the scalar code, so the result is
 * bit-identical.  Returns n, a multiple of 4 (possibly 0); the caller
 * computes the remaining coefficients n .. m/2 with the scalar code.
 * Requires AVX2 + FMA3: call only after soxr_cpu_has_avx2_fma3(). */
int soxr_dd_design_kaiser_avx2(soxr_dd_t * h, int m, double beta,
    soxr_dd_t gain, soxr_dd_t inv, soxr_dd_t fcdd, double fc);

#endif
