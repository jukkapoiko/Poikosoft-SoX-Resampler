/*
 * SoXR-Poikosoft | half-band decimation kernels (template, no include guard).
 *
 * Included by half-sse2.c / half-avx.c / half-avx2.c, once per sample type.
 * Stage semantics (identical to the portable h7..h13 functions in cr-core.c):
 *
 *   out[i] = 0.5 * x[2i] + sum_{j<n} c[j] * (x[2i-(2j+1)] + x[2i+(2j+1)])
 *
 * One deinterleave per chunk puts the even samples E[s] = x[2s] and the odd
 * samples O[s] = x[2s+1] in two small stack buffers.  Then
 *
 *   out[i] = 0.5 * E[i] + sum_j c[j] * (O[i-1-j] + O[i+j])
 *
 * is a plain FIR over consecutive outputs, vectorised across the outputs
 * (no horizontal sums, no shuffles in the inner loop).  Four vectors are
 * computed together so the coefficient broadcast is shared and four
 * independent accumulation chains hide the add/FMA latency.  The summation
 * order over j is the same as the portable code; only the AVX2 instantiation
 * (fused multiply-add) differs from it by rounding.
 *
 * Required macros:
 *   HF_T                sample type (float | double)
 *   HF_SYM(x)           symbol builder, e.g. soxr_f32_##x##_avx2
 *   VT / VW             vector type / lanes per vector
 *   DW                  pairs handled by one HF_DEINT step
 *   V_LOADU(p) V_STOREU(p,v) V_SET1(x) V_ADD(a,b) V_MUL(a,b)
 *   V_MADD(a,b,c)       a*b+c (fused only in the AVX2+FMA3 instantiation)
 *   HF_DEINT(p,e,o)     e[0..DW) = p[0],p[2],..  o[0..DW) = p[1],p[3],..
 * LGPL v2.1, derived from the SoX Resampler Library half-band decimator.
 */

#define HF_CHUNK 512 /* outputs per chunk */
#define HF_MAXN  16  /* longest supported half-band (the library uses 7..13) */

#if defined(__GNUC__) || defined(__clang__)
  #define HF_INLINE static __inline __attribute__((always_inline))
#elif defined(_MSC_VER)
  #define HF_INLINE static __forceinline
#else
  #define HF_INLINE static __inline
#endif

#if defined(__clang__)
  #define HF_UNROLL _Pragma("clang loop unroll(full)")
#elif defined(__GNUC__) && (__GNUC__ >= 8)
  #define HF_UNROLL _Pragma("GCC unroll 16")
#else
  #define HF_UNROLL
#endif

HF_INLINE void HF_SYM(half_run)(stage_t * p, fifo_t * output_fifo, int const n)
{
  HF_T const * const c = (HF_T const *) p->coefs;
  HF_T const * const x = (HF_T const *) fifo_read_ptr(&p->fifo) + p->pre;
  int const num_in = min(stage_occupancy(p), p->input_size);
  int const num_out = (num_in + 1) >> 1;
  HF_T * const out = (HF_T *) fifo_reserve(output_fifo, num_out);
  HF_T eb[HF_CHUNK + 2 * HF_MAXN], ob[HF_CHUNK + 2 * HF_MAXN];
  HF_T const half = (HF_T) 0.5;
  int i0;
  if(!out) { soxr_stage_oom(p); return; }

  for(i0 = 0; i0 < num_out; i0 += HF_CHUNK) {
    int const m = min(HF_CHUNK, num_out - i0);
    int const np = m + 2 * n - 1;           /* pairs s = i0-n .. i0+m+n-2 */
    HF_T const * const src = x + 2 * (i0 - n);
    HF_T * const o = out + i0;
    int t = 0, k = 0, j;

    for(; t + DW <= np; t += DW)
      HF_DEINT(src + 2 * t, eb + t, ob + t);
    for(; t < np; ++t) {
      eb[t] = src[2 * t];
      ob[t] = src[2 * t + 1];
    }

    for(; k + 4 * VW <= m; k += 4 * VW) {
      VT const h = V_SET1(half);
      VT a0 = V_MUL(h, V_LOADU(eb + n + k));
      VT a1 = V_MUL(h, V_LOADU(eb + n + k + VW));
      VT a2 = V_MUL(h, V_LOADU(eb + n + k + 2 * VW));
      VT a3 = V_MUL(h, V_LOADU(eb + n + k + 3 * VW));
      HF_UNROLL
      for(j = 0; j < n; ++j) {
        VT const cj = V_SET1(c[j]);
        HF_T const * const lo = ob + (n - 1 - j) + k;
        HF_T const * const hi = ob + (n + j) + k;
        a0 = V_MADD(cj, V_ADD(V_LOADU(lo),          V_LOADU(hi)),          a0);
        a1 = V_MADD(cj, V_ADD(V_LOADU(lo + VW),     V_LOADU(hi + VW)),     a1);
        a2 = V_MADD(cj, V_ADD(V_LOADU(lo + 2 * VW), V_LOADU(hi + 2 * VW)), a2);
        a3 = V_MADD(cj, V_ADD(V_LOADU(lo + 3 * VW), V_LOADU(hi + 3 * VW)), a3);
      }
      V_STOREU(o + k, a0);
      V_STOREU(o + k + VW, a1);
      V_STOREU(o + k + 2 * VW, a2);
      V_STOREU(o + k + 3 * VW, a3);
    }
    for(; k + VW <= m; k += VW) {
      VT a0 = V_MUL(V_SET1(half), V_LOADU(eb + n + k));
      HF_UNROLL
      for(j = 0; j < n; ++j)
        a0 = V_MADD(V_SET1(c[j]), V_ADD(V_LOADU(ob + (n - 1 - j) + k),
                                        V_LOADU(ob + (n + j) + k)), a0);
      V_STOREU(o + k, a0);
    }
    for(; k < m; ++k) {
      HF_T sum = eb[n + k] * half;
      for(j = 0; j < n; ++j)
        sum += (ob[(n - 1 - j) + k] + ob[(n + j) + k]) * c[j];
      o[k] = sum;
    }
  }
  fifo_read(&p->fifo, 2 * num_out, NULL);
}

/* Portable fallback for filter lengths the buffers do not cover. */
static void HF_SYM(half_ref)(stage_t * p, fifo_t * output_fifo)
{
  HF_T const * const c = (HF_T const *) p->coefs;
  HF_T const * input = (HF_T const *) fifo_read_ptr(&p->fifo) + p->pre;
  int const num_in = min(stage_occupancy(p), p->input_size);
  int const num_out = (num_in + 1) >> 1, n = p->n;
  HF_T * const out = (HF_T *) fifo_reserve(output_fifo, num_out);
  int i, j;
  if(!out) { soxr_stage_oom(p); return; }
  for(i = 0; i < num_out; ++i, input += 2) {
    HF_T sum = input[0] * (HF_T) 0.5;
    for(j = 0; j < n; ++j)
      sum += (input[-(2 * j + 1)] + input[2 * j + 1]) * c[j];
    out[i] = sum;
  }
  fifo_read(&p->fifo, 2 * num_out, NULL);
}

void HF_SYM(half)(stage_t * p, fifo_t * output_fifo)
{
  switch(p->n) {
    case 7:  HF_SYM(half_run)(p, output_fifo, 7);  break;
    case 8:  HF_SYM(half_run)(p, output_fifo, 8);  break;
    case 9:  HF_SYM(half_run)(p, output_fifo, 9);  break;
    case 10: HF_SYM(half_run)(p, output_fifo, 10); break;
    case 11: HF_SYM(half_run)(p, output_fifo, 11); break;
    case 12: HF_SYM(half_run)(p, output_fifo, 12); break;
    case 13: HF_SYM(half_run)(p, output_fifo, 13); break;
    default: HF_SYM(half_ref)(p, output_fifo);  /* the filter tables only use 7..13 */
  }
}

#undef HF_CHUNK
#undef HF_MAXN
#undef HF_INLINE
#undef HF_UNROLL
