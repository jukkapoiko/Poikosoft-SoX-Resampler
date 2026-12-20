/* SoXR-Poikosoft | Enhanced SoX Resampler Library
 * Burg LPC independent recurrence update (AVX2 target-only object).
 * Bit-exact relative to scalar IEEE binary64, when built without FP contraction
 * or arithmetic reassociation. No FMA intrinsics are used. */
#include <stddef.h>
#include <immintrin.h>
#if defined(__clang__)
#pragma clang attribute push (__attribute__((target("avx2"))), apply_to=function)
#endif
void soxr_lpc_burg_refine_avx2(double *f, double *b,
    size_t frames, size_t order, double km)
{
  size_t i = frames;
  const __m256d vk = _mm256_set1_pd(km);
  while (i > order && (i - order) % 4 != 0) {
    double fi, bi;
    --i;
    fi = f[i]; bi = b[i-1];
    f[i] = fi + km*bi;
    b[i] = bi + km*fi;
  }
  while (i >= order + 4) {
    __m256d vf, vb;
    i -= 4;
    vf = _mm256_loadu_pd(f+i);
    vb = _mm256_loadu_pd(b+i-1);
    _mm256_storeu_pd(f+i, _mm256_add_pd(vf, _mm256_mul_pd(vk, vb)));
    _mm256_storeu_pd(b+i, _mm256_add_pd(vb, _mm256_mul_pd(vk, vf)));
  }
}
void soxr_lpc_burg_shift_avx2(double *bs, double const *k,
    double const *scratch, size_t order)
{
  size_t i = order - 1;
  while (i && i % 4 != 0) {
    bs[i] = bs[i-1] + k[i-1]*scratch[i-1];
    --i;
  }
  while (i >= 4) {
    __m256d old, vk, vs;
    i -= 4;
    old = _mm256_loadu_pd(bs+i);
    vk = _mm256_loadu_pd(k+i);
    vs = _mm256_loadu_pd(scratch+i);
    _mm256_storeu_pd(bs+i+1, _mm256_add_pd(old, _mm256_mul_pd(vk,vs)));
  }
}
#if defined(__clang__)
#pragma clang attribute pop
#endif