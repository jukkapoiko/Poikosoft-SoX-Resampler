/*
 * SoXR-Poikosoft | planar coefficient packing for the interpolating FIR.
 * Common scalar code, safe on every supported CPU.  The original
 * [phase][tap][order+1] coefficient array is kept unchanged (scalar fallback);
 * the SIMD kernels read an optional second copy laid out as
 *   [phase][group of vw taps][plane 0..order][vw lanes]
 * (plane 0 = highest polynomial degree).
 * Returns 1 when the packed copy is available, 0 when the filter cannot use the
 * SIMD kernel (the caller keeps the portable stage function) and -1 when the
 * allocation fails: that is reported as an error, so that running out of memory
 * can never silently change which code (and therefore which rounding) is used.
 * LGPL v2.1.
 */
#include <stdint.h>
#include <string.h>
#include "soxr-config.h"
#include "internal.h"
#include "cr.h"
#include "pffft-backend-util.h"

int soxr_poly_interp_pack(stage_t * p, int order, int vw, int is_double)
{
  rate_shared_t * const sh = p->shared;
  int const n = p->n, bits = p->phase_bits;
  size_t phases, count, pstride, gstride, esz = is_double ? sizeof(double) : sizeof(float);
  int phase, g, k, lane, groups;
  void * target;
  if(!sh->poly_fir_coefs || order < 1 || order > 3 || bits < 0 || bits > 16 ||
     vw < 1 || n <= 0 || n % vw)
    return 0;
  if(sh->poly_fir_simd_coefs)
    return sh->poly_fir_simd_vw == vw && sh->poly_fir_simd_order == order;
  phases = (size_t) 1 << bits;
  pstride = (size_t) n * (size_t)(order + 1);
  if(phases > SIZE_MAX / pstride) return 0;
  count = phases * pstride;
  if(count > SIZE_MAX / esz) return 0;
  target = soxr_pffft_aligned_calloc(count, esz);
  if(!target) return -1;
  groups = n / vw;
  gstride = (size_t)(order + 1) * (size_t) vw;
#define SOXR_PACK(T) do { \
    T const * const src = (T const *) sh->poly_fir_coefs; \
    T * const dst = (T *) target; \
    for(phase = 0; phase < (int) phases; ++phase) \
      for(g = 0; g < groups; ++g) \
        for(k = 0; k <= order; ++k) \
          for(lane = 0; lane < vw; ++lane) \
            dst[pstride * (size_t) phase + gstride * (size_t) g + (size_t)(order - k) * (size_t) vw + (size_t) lane] = \
              src[pstride * (size_t) phase + (size_t)(order + 1) * (size_t)(g * vw + lane) + (size_t)(order - k)]; \
  } while(0)
  if(is_double) SOXR_PACK(double); else SOXR_PACK(float);
#undef SOXR_PACK
  sh->poly_fir_simd_coefs = (real *) target;
  sh->poly_fir_simd_vw = vw;
  sh->poly_fir_simd_order = order;
  return 1;
}
