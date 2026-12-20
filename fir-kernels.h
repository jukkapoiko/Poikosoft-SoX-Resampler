/*
 * SoXR-Poikosoft | polyphase FIR kernels (template, no include guard).
 *
 * Included several times by fir-sse2.c / fir-avx.c / fir-avx2.c.  Each
 * inclusion instantiates the rational (vpoly0) and the interpolating
 * (vpoly1/2/3) polyphase FIR for one sample type and one instruction set.
 *
 * The kernels vectorise across the filter taps and use several independent
 * accumulators, so the summation order differs from the scalar reference
 * (the result is equivalent to rounding error, not bit-identical).
 *
 * Required macros:
 *   FIR_T               sample type (float | double)
 *   FIR_SYM(x)          symbol builder, e.g. soxr_f32_##x##_avx2
 *   VT / VW             vector type / lanes per vector
 *   V_ZERO() V_LOAD(p) V_LOADU(p) V_SET1(x) V_ADD(a,b)
 *   V_MADD(a,b,c)       a*b+c (fused only in the AVX2+FMA3 instantiation)
 *   V_REDUCE1(a)        horizontal sum -> FIR_T
 *   V_REDUCE4(a,b,c,d,o)  o[0..3] = horizontal sums of a,b,c,d
 *
 * Contract: p->n is a multiple of VW (checked by the dispatcher).
 * LGPL v2.1, derived from the SoX Resampler Library polyphase FIR.
 */

/* ---------------------------------------------------------------------- */
/* Rational (non-interpolated) polyphase FIR: four outputs per iteration.  */
/* ---------------------------------------------------------------------- */
void FIR_SYM(vpoly0)(stage_t * p, fifo_t * output_fifo)
{
  int const num_in = min(stage_occupancy(p), p->input_size);
  if(num_in) {
    FIR_T const * const input = (FIR_T const *) fifo_read_ptr(&p->fifo) + p->pre;
    int const L = p->L, step = p->step.integer, taps = p->n;
    int const sd = step / L, sr = step % L;
    int const lim = num_in * L;
    int at = p->at.integer;
    int div = at / L, rem = at % L;
    int const nout = (lim - at + step - 1) / step;
    FIR_T * const output = (FIR_T *) fifo_reserve(output_fifo, nout);
    FIR_T const * const coefs = (FIR_T const *) p->shared->poly_fir_coefs;
    int i = 0, j;
    if(!output) { soxr_stage_oom(p); return; }

    for(; i <= nout - 4; i += 4) {
      int d1 = div + sd, r1 = rem + sr, d2, r2, d3, r3;
      if(r1 >= L) { r1 -= L; ++d1; }
      d2 = d1 + sd; r2 = r1 + sr; if(r2 >= L) { r2 -= L; ++d2; }
      d3 = d2 + sd; r3 = r2 + sr; if(r3 >= L) { r3 -= L; ++d3; }
      {
        FIR_T const * const h0 = coefs + (size_t) taps * (size_t) rem;
        FIR_T const * const h1 = coefs + (size_t) taps * (size_t) r1;
        FIR_T const * const h2 = coefs + (size_t) taps * (size_t) r2;
        FIR_T const * const h3 = coefs + (size_t) taps * (size_t) r3;
        FIR_T const * const x0 = input + div, * const x1 = input + d1;
        FIR_T const * const x2 = input + d2,  * const x3 = input + d3;
        VT a0 = V_ZERO(), a1 = V_ZERO(), a2 = V_ZERO(), a3 = V_ZERO();
        for(j = 0; j < taps; j += VW) {
          a0 = V_MADD(V_LOAD(h0 + j), V_LOADU(x0 + j), a0);
          a1 = V_MADD(V_LOAD(h1 + j), V_LOADU(x1 + j), a1);
          a2 = V_MADD(V_LOAD(h2 + j), V_LOADU(x2 + j), a2);
          a3 = V_MADD(V_LOAD(h3 + j), V_LOADU(x3 + j), a3);
        }
        V_REDUCE4(a0, a1, a2, a3, output + i);
      }
      div = d3 + sd; rem = r3 + sr; if(rem >= L) { rem -= L; ++div; }
    }
    for(; i < nout; ++i) {
      FIR_T const * const h = coefs + (size_t) taps * (size_t) rem;
      FIR_T const * const x = input + div;
      VT a = V_ZERO(), b = V_ZERO();
      for(j = 0; j + 2 * VW <= taps; j += 2 * VW) {
        a = V_MADD(V_LOAD(h + j), V_LOADU(x + j), a);
        b = V_MADD(V_LOAD(h + j + VW), V_LOADU(x + j + VW), b);
      }
      for(; j < taps; j += VW)
        a = V_MADD(V_LOAD(h + j), V_LOADU(x + j), a);
      output[i] = V_REDUCE1(V_ADD(a, b));
      div += sd; rem += sr; if(rem >= L) { rem -= L; ++div; }
    }
    assert(i == nout);
    fifo_read(&p->fifo, div, NULL);
    p->at.integer = rem;
  }
}

/* ---------------------------------------------------------------------- */
/* Interpolating polyphase FIR (coefficient polynomial of degree 1..3).    */
/* Coefficients are read from the planar packed copy                       */
/*   [phase][group of VW taps][plane 0..order][VW lanes]                   */
/* with plane 0 the highest degree (Horner order).                          */
/* ---------------------------------------------------------------------- */
#define FIR_HORNER1(c) V_MADD(V_LOAD(c), X, V_LOAD((c) + VW))
#define FIR_HORNER2(c) V_MADD(FIR_HORNER1(c), X, V_LOAD((c) + 2 * VW))
#define FIR_HORNER3(c) V_MADD(FIR_HORNER2(c), X, V_LOAD((c) + 3 * VW))

#define FIR_INTERP_BODY(ORDER, HORNER) \
{ \
  int const num_in = min(stage_occupancy(p), p->input_size); \
  int const max_num_out = 1 + (int)(num_in * p->out_in_ratio); \
  FIR_T const * const input = (FIR_T const *) fifo_read_ptr(&p->fifo) + p->pre; \
  FIR_T * const output = (FIR_T *) fifo_reserve(output_fifo, max_num_out); \
  FIR_T const * const coefs = (FIR_T const *) p->shared->poly_fir_simd_coefs; \
  int const bits = p->phase_bits, ngroups = p->n / VW; \
  size_t const gstride = (size_t)(ORDER + 1) * VW; \
  size_t const pstride = (size_t) p->n * (ORDER + 1); \
  int i = 0; \
  if(!output) { soxr_stage_oom(p); return; } \
  if(p->use_hi_prec_clock) { \
    step_t at; at.fix = p->at.fix; \
    for(; at.integer < num_in; ++i, \
        at.fix.ls.all += p->step.fix.ls.all, \
        at.whole += p->step.whole + (at.fix.ls.all < p->step.fix.ls.all)) { \
      FIR_T const * const in = input + at.integer; \
      uint32_t const frac = at.fraction; \
      FIR_T const * const cp = coefs + pstride * (size_t)(frac >> (32 - bits)); \
      FIR_T const xs = (sizeof(FIR_T) > sizeof(float))? \
          (FIR_T) soxr_clock_x53(frac, at.fix.ls.all, bits) : \
          (FIR_T)((frac << bits) * (1.0 / 4294967296.0)); \
      VT const X = V_SET1(xs); \
      VT s0 = V_ZERO(), s1 = V_ZERO(); \
      int g = 0; \
      for(; g + 2 <= ngroups; g += 2) { \
        s0 = V_MADD(HORNER(cp + (size_t) g * gstride), V_LOADU(in + g * VW), s0); \
        s1 = V_MADD(HORNER(cp + (size_t)(g + 1) * gstride), V_LOADU(in + (g + 1) * VW), s1); \
      } \
      if(g < ngroups) \
        s0 = V_MADD(HORNER(cp + (size_t) g * gstride), V_LOADU(in + g * VW), s0); \
      output[i] = V_REDUCE1(V_ADD(s0, s1)); \
    } \
    fifo_read(&p->fifo, at.integer, NULL); \
    p->at.whole = at.fraction; \
    p->at.fix.ls = at.fix.ls; \
  } else { \
    int64p_t at; at.all = p->at.whole; \
    for(; at.parts.ms < num_in; ++i, at.all += p->step.whole) { \
      FIR_T const * const in = input + at.parts.ms; \
      uint32_t const frac = at.parts.ls; \
      FIR_T const * const cp = coefs + pstride * (size_t)(frac >> (32 - bits)); \
      FIR_T const xs = (FIR_T)((frac << bits) * (1.0 / 4294967296.0)); \
      VT const X = V_SET1(xs); \
      VT s0 = V_ZERO(), s1 = V_ZERO(); \
      int g = 0; \
      for(; g + 2 <= ngroups; g += 2) { \
        s0 = V_MADD(HORNER(cp + (size_t) g * gstride), V_LOADU(in + g * VW), s0); \
        s1 = V_MADD(HORNER(cp + (size_t)(g + 1) * gstride), V_LOADU(in + (g + 1) * VW), s1); \
      } \
      if(g < ngroups) \
        s0 = V_MADD(HORNER(cp + (size_t) g * gstride), V_LOADU(in + g * VW), s0); \
      output[i] = V_REDUCE1(V_ADD(s0, s1)); \
    } \
    fifo_read(&p->fifo, at.parts.ms, NULL); \
    p->at.whole = at.parts.ls; \
  } \
  assert(max_num_out - i >= 0); \
  fifo_trim_by(output_fifo, max_num_out - i); \
}

void FIR_SYM(vpoly1)(stage_t * p, fifo_t * output_fifo)
  FIR_INTERP_BODY(1, FIR_HORNER1)
void FIR_SYM(vpoly2)(stage_t * p, fifo_t * output_fifo)
  FIR_INTERP_BODY(2, FIR_HORNER2)
void FIR_SYM(vpoly3)(stage_t * p, fifo_t * output_fifo)
  FIR_INTERP_BODY(3, FIR_HORNER3)

#undef FIR_INTERP_BODY
#undef FIR_HORNER1
#undef FIR_HORNER2
#undef FIR_HORNER3
