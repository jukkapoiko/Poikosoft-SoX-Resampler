/* SoXR-Poikosoft | Enhanced SoX Resampler Library
 * Burg LPC independent recurrence update (SSE2 target-only object).
 * Bit-exact relative to scalar IEEE binary64, when built without FP contraction
 * or arithmetic reassociation. No FMA intrinsics are used. */
#include <stddef.h>
#include <immintrin.h>
void soxr_lpc_burg_refine_sse2(double *f, double *b,
    size_t frames, size_t order, double km)
{
  size_t i = frames;
  const __m128d vk = _mm_set1_pd(km);
  while (i > order && (i - order) % 2 != 0) {
    double fi, bi;
    --i;
    fi = f[i]; bi = b[i-1];
    f[i] = fi + km*bi;
    b[i] = bi + km*fi;
  }
  while (i >= order + 2) {
    __m128d vf, vb;
    i -= 2;
    vf = _mm_loadu_pd(f+i);
    vb = _mm_loadu_pd(b+i-1);
    _mm_storeu_pd(f+i, _mm_add_pd(vf, _mm_mul_pd(vk, vb)));
    _mm_storeu_pd(b+i, _mm_add_pd(vb, _mm_mul_pd(vk, vf)));
  }
}
void soxr_lpc_burg_shift_sse2(double *bs, double const *k,
    double const *scratch, size_t order)
{
  size_t i = order - 1;
  while (i && i % 2 != 0) {
    bs[i] = bs[i-1] + k[i-1]*scratch[i-1];
    --i;
  }
  while (i >= 2) {
    __m128d old, vk, vs;
    i -= 2;
    old = _mm_loadu_pd(bs+i);
    vk = _mm_loadu_pd(k+i);
    vs = _mm_loadu_pd(scratch+i);
    _mm_storeu_pd(bs+i+1, _mm_add_pd(old, _mm_mul_pd(vk,vs)));
  }
}
