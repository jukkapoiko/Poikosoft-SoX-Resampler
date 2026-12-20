/* Poikosoft automatic LPC boundary extrapolation, 2026.
 * Standalone implementation include of soxr.c, C11 / MSVC compatible.
 * Adapted from the LPC approach in lvqcl's lpc.cpp:
 *
 * Copyright (c) 2013, 2018 lvqcl
 *
 * Permission to use, copy, modify, and distribute this software for any
 * purpose with or without fee is hereby granted, provided that the above
 * copyright notice and this permission notice appear in all copies.
 *
 * THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
 * WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
 * MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
 * ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
 * WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
 * ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
 * OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.
 *
 * Poikosoft additions: automatic streaming state, configurable LPC,
 * gamma^k bandwidth expansion, stable edge-hold fallback, bounded
 * rational-period padding, direct streaming output, fixed-memory boundary scratch, exact output-duration cropping.
 */
#ifndef SOXR_POIKOSOFT_LPC_EXTRAP_H
#define SOXR_POIKOSOFT_LPC_EXTRAP_H
#include <limits.h>
#include <stdint.h>
#include <float.h>

/* LPC analysis and padding defaults. Only the enable switch and memory
 * budget are configured in soxr-config.h. */
/* Bounds on each channel's single, initialization-time Burg workspace. */
#define SOXR_LPC_BURG_MAX_WINDOW 16384
#define SOXR_LPC_BURG_MAX_ORDER 1024

#define SOXR_LPC_ORDER 32
#define SOXR_LPC_GAMMA 0.999
#define SOXR_LPC_TARGET_WINDOW_MILLISECONDS 15
#define SOXR_LPC_PAD_MILLISECONDS 50

#if SOXR_LPC_MEMORY_LIMIT_MIB < 1 || SOXR_LPC_MEMORY_LIMIT_MIB > 4096
#error "SOXR_LPC_MEMORY_LIMIT_MIB must be between 1 and 4096"
#endif

#define SOXR_LPC_DISCARD_FRAMES 1024
#define SOXR_LPC_ERROR_ALLOC "malloc failed: LPC extrapolation buffers"
/* MSVC C exposes _finite rather than ISO isfinite on older toolsets. */
#if defined(_MSC_VER) && !defined(__clang__)
#define soxr_lpc_isfinite(x) (_finite(x) != 0)
#else
#define soxr_lpc_isfinite(x) isfinite(x)
#endif

struct soxr_lpc_state {
  size_t pre_n, post_n, prime_n, input_bytes, output_bytes;
  size_t nch, prime_used, tail_used, pre_pos, prime_pos, post_pos;
  size_t drop_front;
  size_t allocated_bytes, memory_limit_bytes;
  size_t real_in, total_out;
  double input_rate, output_rate;
#if defined(SOXR_LPC_BURG) && SOXR_LPC_BURG
  size_t burg_order;
  double *burg_work;
  double *burg_taper;
  void (*burg_refine)(double *f, double *b, size_t frames, size_t order, double km);
  void (*burg_shift)(double *bs, double const *k, double const *scratch, size_t order);
#endif
  int is_double_input;
  int phase; /* 0 primer, 1 prefix, 2 primer feed, 3 stream, 4 suffix, 5 flush, 6 done */
  int eof_requested;
  int suffix_ready;
  unsigned char *prime, *tail, *prefix, *raw, *work_mem;
  size_t prediction_n; /* Original LPC length, excluding outer alignment zeros. */
};

static int soxr_lpc_product(size_t a, size_t b, size_t *out)
{
  if (b && a > SIZE_MAX / b) return 0;
  *out = a*b; return 1;
}

static uint64_t soxr_lpc_gcd(uint64_t a, uint64_t b)
{
  while (b) { uint64_t t = a%b; a = b; b = t; }
  return a;
}

/* The target output sample rate determines the analysis window:
 *   output_window = floor_power_of_two(output_rate * window_ms / 1000)
 *   input_window   =  ceil(output_window * input_rate / output_rate)
 * The fit always uses input PCM frames (never raw DSD bits).
 * The padding budget is a separate parameter and may be raised by a
 * specified effective input-domain FIR support requirement. */
static int soxr_lpc_target_window(double out_hz, size_t *window)
{
  double desired = floor(out_hz * (double)SOXR_LPC_TARGET_WINDOW_MILLISECONDS / 1000.);
  size_t n = 1;
  if (!soxr_lpc_isfinite(desired) || desired < 1.) return 0;
  while (n <= SIZE_MAX/2 && (double)(n*2) <= desired) n*= 2;
  *window = n;
  return 1;
}

static int soxr_lpc_size_ceil(double n, size_t *out)
{
  if (!soxr_lpc_isfinite(n) || !(n >= 0.) || n >= (double)SIZE_MAX) return 0;
  *out = (size_t)ceil(n);
  return 1;
}

/* Compute padding in real input frames and its nearest output-frame count.
 * Prefer an exact integer-rate ratio period if its size is reasonable.
 * The memory budget limits padding and reports allocation errors. */
static int soxr_lpc_padding(double in_hz, double out_hz,
                            size_t target_window, size_t *pre, size_t *post)
{
  size_t want_out = target_window, want_in;
  uint64_t a, b, g, r1, r2, m;
  double ratio = in_hz/out_hz;
  double by_time = out_hz * (double)SOXR_LPC_PAD_MILLISECONDS/1000.;
  if (!soxr_lpc_isfinite(ratio) || ratio <= 0. || !soxr_lpc_isfinite(by_time)) return 0;
  if (!soxr_lpc_size_ceil(fmax((double)want_out, by_time), &want_out)) return 0;
  if (!soxr_lpc_size_ceil((double)want_out*ratio, &want_in)) return 0;
  if (!soxr_lpc_size_ceil((double)want_in/ratio, &want_out)) return 0;
  /* Exact integer-ratio padding avoids fractional initial trimming when
   * a complete ratio period can fit with <=25% over-padding. */
  if (in_hz >= 1. && out_hz >= 1. && in_hz <= UINT32_MAX && out_hz <= UINT32_MAX &&
     floor(in_hz) == in_hz && floor(out_hz) == out_hz) {
    a = (uint64_t)in_hz; b = (uint64_t)out_hz;
    g = soxr_lpc_gcd(a, b); r1 = a/g; r2 = b/g;
    m = (uint64_t)ceil(fmax((double)want_in/r1, (double)want_out/r2));
    if (m > 0 && m <= SIZE_MAX/r1 && m <= SIZE_MAX/r2 &&
       (double)r1*m <= 1.25*(double)want_in &&
       (double)r2*m <= 1.25*(double)want_out) {
      *pre = (size_t)(r1*m);*post = (size_t)(r2*m);return 1;
    }
  }
  /* When exact rate periods are too large, seek a small over-padding
   * whose converted duration is nearly an integer. This avoids phase
   * rounding at both boundaries without enormous rational-period pads. */
  {
    size_t best = want_in, k;
    double best_error = DBL_MAX;
    for (k = 0; k <= 256 && want_in <= SIZE_MAX-k; ++k) {
      size_t n = want_in+k;
      double scaled = (double)n/ratio;
      double error = fabs(scaled-floor(scaled+0.5));
      if (!soxr_lpc_isfinite(error))return 0;
      if (error < best_error) {best_error = error; best = n; }
      if (error < 0.001)break;
    }
    want_in = best;
  }
  *pre = want_in;
  if (!soxr_lpc_size_ceil(floor((double)want_in/ratio+0.5), post))return 0;
  if (!*pre || !*post)return 0;
  return 2; /* The bounded search may have rounded a fractional frame. */
}

/* Extend only the outer prefix, not the LPC prediction or its taper.
 * For integer sample rates the smallest exact period is in_hz / gcd.
 * At most one additional period is needed (less than one second).
 * Keep the original bounded padding if an exact extension cannot fit
 * the existing LPC memory budget or if the rates are not integral. */
static void soxr_lpc_align_padding(double in_hz, double out_hz,
    size_t max_extra, size_t *pre, size_t *post)
{
  uint64_t a, b, g, r1, r2, m;
  size_t aligned;
  if (in_hz < 1. || out_hz < 1. || in_hz > UINT32_MAX || out_hz > UINT32_MAX ||
      floor(in_hz) != in_hz || floor(out_hz) != out_hz)
    return;
  a = (uint64_t)in_hz; b = (uint64_t)out_hz;
  g = soxr_lpc_gcd(a, b); r1 = a/g; r2 = b/g;
  m = *pre/r1 + (*pre%r1 != 0);
  if (!m || m > SIZE_MAX/r1 || m > SIZE_MAX/r2)
    return;
  aligned = (size_t)(m*r1);
  if (aligned - *pre > max_extra)
    return;
  *pre = aligned;
  *post = (size_t)(m*r2);
}

static int soxr_lpc_memory_add(size_t frames, size_t stride, size_t *total)
{
  size_t n;
  if (!soxr_lpc_product(frames, stride, &n) || *total > SIZE_MAX-n) return 0;
  *total+= n;
  return 1;
}

static void soxr_lpc_free(struct soxr_lpc_state *s)
{
  if (!s) return;
  free(s->prime); free(s->tail); free(s->prefix);
  free(s->raw); free(s->work_mem);
#if defined(SOXR_LPC_BURG) && SOXR_LPC_BURG
  free(s->burg_work);
  free(s->burg_taper);
#endif
  free(s);
}

#if defined(SOXR_LPC_BURG) && SOXR_LPC_BURG
/* The backwards Burg update is elementwise independent. These kernels
 * perform precisely the original mul-then-add steps on IEEE binary64 data;
 * no FMA, no reassociation and no horizontal reduction. Prediction's ordered
 * recurrence and Burg numerator/denominator accumulation remain scalar. */
static void soxr_lpc_burg_refine_scalar(double *f, double *b,
    size_t frames, size_t order, double km)
{
  size_t i;
  for (i = frames; i-- > order;) {
    double fi = f[i], bi = b[i-1];
    f[i] = fi + km*bi;
    b[i] = bi + km*fi;
  }
}
static void soxr_lpc_burg_shift_scalar(double *bs, double const *k,
    double const *scratch, size_t order)
{
  size_t i;
  for (i = order - 1; i > 0; --i)
    bs[i] = bs[i-1] + k[i-1]*scratch[i-1];
}
void soxr_lpc_burg_refine_sse2(double*,double*,size_t,size_t,double);
void soxr_lpc_burg_refine_avx(double*,double*,size_t,size_t,double);
void soxr_lpc_burg_refine_avx2(double*,double*,size_t,size_t,double);
void soxr_lpc_burg_shift_sse2(double*,double const*,double const*,size_t);
void soxr_lpc_burg_shift_avx(double*,double const*,double const*,size_t);
void soxr_lpc_burg_shift_avx2(double*,double const*,double const*,size_t);
static int soxr_lpc_burg_workspace_count(size_t window, size_t order, size_t *count)
{
  size_t a, b;
  if (!soxr_lpc_product(window, 3, &a) ||
      !soxr_lpc_product(order, 3, &b) || a > SIZE_MAX - b)
    return 0;
  *count = a + b;
  return 1;
}
/* Reuse the baseline library's CPUID + XGETBV detection, once per instance. */
int soxr_cpu_has_sse2(void);
int soxr_cpu_has_avx(void);
int soxr_cpu_has_avx2_fma3(void);
static void soxr_lpc_burg_select_backend(struct soxr_lpc_state *s, soxr_t p)
{
  int requested = (p->q_spec.flags & SOXR_EXTREME) ? EXTREME_USE_SIMD : USE_SIMD;
  int backend = requested;
  s->burg_refine = soxr_lpc_burg_refine_scalar;
  s->burg_shift = soxr_lpc_burg_shift_scalar;
  if (requested == SIMD_AUTO)
    backend = soxr_cpu_has_avx2_fma3() ? SIMD_AVX2 :
              soxr_cpu_has_avx() ? SIMD_AVX :
              soxr_cpu_has_sse2() ? SIMD_SSE2 : SIMD_DISABLE;
  if (backend == SIMD_AVX2 && soxr_cpu_has_avx2_fma3()) {
    s->burg_refine = soxr_lpc_burg_refine_avx2;
    s->burg_shift = soxr_lpc_burg_shift_avx2;
  } else if (backend == SIMD_AVX && soxr_cpu_has_avx()) {
    s->burg_refine = soxr_lpc_burg_refine_avx;
    s->burg_shift = soxr_lpc_burg_shift_avx;
  } else if (backend == SIMD_SSE2 && soxr_cpu_has_sse2()) {
    s->burg_refine = soxr_lpc_burg_refine_sse2;
    s->burg_shift = soxr_lpc_burg_shift_sse2;
  }
}
#endif

static soxr_error_t soxr_lpc_new(soxr_t p, double inrate, double outrate)
{
  struct soxr_lpc_state *s;
  size_t n;
  soxr_error_t why = 0;
  if (!(s = (struct soxr_lpc_state*)calloc(1, sizeof (*s))))
    return "malloc failed: LPC state";
  if (!(SOXR_LPC_GAMMA > 0. && SOXR_LPC_GAMMA <= 1.) ||
      !soxr_lpc_isfinite((double)SOXR_LPC_GAMMA))
    {why = "invalid LPC gamma parameter";goto failed;}
  s->is_double_input = (p->io_spec.itype & 3) == SOXR_FLOAT64;
  s->nch = p->num_channels;
  if (!soxr_lpc_product(soxr_datatype_size(p->io_spec.itype), s->nch,
                       &s->input_bytes) ||
     !soxr_lpc_product(soxr_datatype_size(p->io_spec.otype), s->nch,
                       &s->output_bytes))
    {why = "LPC channel buffer size overflow";goto failed;}
  s->input_rate = inrate; s->output_rate = outrate;
  {
    size_t target_window, analysis, mem = 0;
#if defined(SOXR_LPC_BURG) && SOXR_LPC_BURG
    size_t burg_len = 0;
#endif
    double fit;
    int padding_status;
    if (!soxr_lpc_target_window(outrate, &target_window))
      {why = "LPC target-rate analysis window overflow";goto failed;}
    fit = (double)target_window * (inrate/outrate);
    if (!soxr_lpc_size_ceil(fit, &analysis))
      {why = "LPC input-rate analysis window overflow";goto failed;}
    s->prime_n = analysis < 2*SOXR_LPC_ORDER+1 ? 2*SOXR_LPC_ORDER+1 : analysis;
#if defined(SOXR_LPC_BURG) && SOXR_LPC_BURG
    {
      double scale = inrate / 44100.;
      double desired_window = floor(2048. * scale + 0.5);
      double desired_order = floor(256. * scale + 0.5);
      size_t burg_window;
      if (!soxr_lpc_isfinite(desired_window) || !soxr_lpc_isfinite(desired_order))
        {why = "LPC Burg sample rate overflow"; goto failed;}
      burg_window = desired_window < 256. ? 256 :
        desired_window > SOXR_LPC_BURG_MAX_WINDOW ? SOXR_LPC_BURG_MAX_WINDOW : (size_t)desired_window;
      s->burg_order = desired_order < 32. ? 32 :
        desired_order > SOXR_LPC_BURG_MAX_ORDER ? SOXR_LPC_BURG_MAX_ORDER : (size_t)desired_order;
      if (s->prime_n < burg_window) s->prime_n = burg_window;
      if (s->burg_order > s->prime_n / 2) s->burg_order = s->prime_n / 2;
    }
#endif
    padding_status = soxr_lpc_padding(inrate, outrate, target_window, &s->pre_n, &s->post_n);
    if (!padding_status)
      {why = "LPC target-rate padding length overflow";goto failed;}
    s->prediction_n = s->pre_n;
    /* Exactly one input history: the primer is transferred to the tail
     * when all primer frames have entered the raw resampler. Prefix and
     * suffix also share one buffer: they are never used concurrently.
     * Prediction work needs only the analysis window (32-frame LPC
     * recurrence is kept on the stack), not the 50-ms extrapolation. */
#if defined(SOXR_LPC_BURG) && SOXR_LPC_BURG
    if (!soxr_lpc_burg_workspace_count(s->prime_n, s->burg_order, &burg_len))
      {why = "LPC Burg workspace size overflow"; goto failed;}
#endif
    if (!soxr_lpc_memory_add(s->prime_n, s->input_bytes, &mem) ||
       !soxr_lpc_memory_add(s->pre_n, s->input_bytes, &mem) ||
       !soxr_lpc_memory_add(SOXR_LPC_DISCARD_FRAMES, s->output_bytes, &mem) ||
       !soxr_lpc_memory_add(s->prime_n, sizeof (double), &mem)
#if defined(SOXR_LPC_BURG) && SOXR_LPC_BURG
       || !soxr_lpc_memory_add(burg_len, sizeof (double), &mem)
       || !soxr_lpc_memory_add(s->pre_n, sizeof (double), &mem)
#endif
      )
      {why = "LPC extrapolation memory size overflow";goto failed;}
    if ((size_t)SOXR_LPC_MEMORY_LIMIT_MIB > SIZE_MAX / (1024u * 1024u))
      {why = "LPC memory budget size overflow";goto failed;}
    s->memory_limit_bytes = (size_t)SOXR_LPC_MEMORY_LIMIT_MIB * (size_t)(1024u*1024u);
    if (mem > s->memory_limit_bytes)
      {why = "LPC extrapolation memory budget exceeded";goto failed;}
    if (padding_status == 2) {
      soxr_lpc_align_padding(inrate, outrate,
        (s->memory_limit_bytes - mem)/s->input_bytes, &s->pre_n, &s->post_n);
      mem += (s->pre_n - s->prediction_n)*s->input_bytes;
    }
    s->drop_front = s->post_n;
    s->allocated_bytes = mem;
  }
  if (!soxr_lpc_product(s->prime_n, s->input_bytes, &n))
    {why = "LPC primer size overflow";goto failed;}
  if (!(s->prime = malloc(n))) {why = "malloc failed: LPC primer";goto failed;}
  if (!soxr_lpc_product(s->pre_n, s->input_bytes, &n))
    {why = "LPC extrapolation size overflow";goto failed;}
  if (!(s->prefix = malloc(n))) {why = "malloc failed: LPC prefix / suffix";goto failed;}
  if (!soxr_lpc_product(SOXR_LPC_DISCARD_FRAMES, s->output_bytes, &n))
    {why = "LPC output scratch size overflow";goto failed;}
  if (!(s->raw = malloc(n))) {why = "malloc failed: LPC prefix discard scratch";goto failed;}
  if (!soxr_lpc_product(s->prime_n, sizeof (double), &n))
    {why = "LPC workspace size overflow";goto failed;}
  if (!(s->work_mem = malloc(n))) {why = "malloc failed: LPC prediction workspace";goto failed;}
#if defined(SOXR_LPC_BURG) && SOXR_LPC_BURG
  if (!soxr_lpc_burg_workspace_count(s->prime_n, s->burg_order, &n) ||
      !soxr_lpc_product(n, sizeof (double), &n))
    {why = "LPC Burg workspace size overflow";goto failed;}
  if (!(s->burg_work = (double*)malloc(n)))
    {why = "malloc failed: LPC Burg workspace";goto failed;}
#endif
#if defined(SOXR_LPC_BURG) && SOXR_LPC_BURG
  if (!soxr_lpc_product(s->prediction_n, sizeof(double), &n))
    {why = "LPC Burg taper size overflow";goto failed;}
  if (!(s->burg_taper = (double*)malloc(n)))
    {why = "malloc failed: LPC Burg taper";goto failed;}
  {
    size_t i;
    for (i=0; i<s->prediction_n; ++i) {
      double phase = ((double)i + 0.5) / (double)s->prediction_n;
      s->burg_taper[i] = 0.5*(1. + cos(3.14159265358979323846*phase));
    }
  }
  soxr_lpc_burg_select_backend(s,p);
#endif
  p->lpc = s;
  return 0;
failed:
  soxr_lpc_free(s);
  return why?why:SOXR_LPC_ERROR_ALLOC;
}

static double soxr_lpc_read(void const *src, size_t i, int f64)
{
  return f64 ? ((double const*)src)[i] : ((float const*)src)[i];
}
static void soxr_lpc_write(void *dst, size_t i, double v, int f64)
{
  if (f64) ((double*)dst)[i] = v;
  else ((float*)dst)[i] = (float)v;
}

/* Continue the boundary value if an LPC model cannot be computed safely.
 * Unlike symmetric reflection, this does not introduce a reversed transient.
 * Zero input extends as zero, and constant input extends as a constant. */
static void soxr_lpc_edge_hold(struct soxr_lpc_state *s,
    unsigned char const *src, size_t frames, unsigned char *dst,
    size_t added, int backwards, size_t channel)
{
    size_t i;
    double edge = 0.0;

    if (frames) {

        size_t index = backwards ? 0 : frames - 1;
        edge = soxr_lpc_read(src, index * s->nch + channel, s->is_double_input);

        if (!soxr_lpc_isfinite(edge)) {

            edge = 0.0;
        }
    }

    for (i = 0; i < added; ++i) {

        soxr_lpc_write(dst, i * s->nch + channel, edge, s->is_double_input);
    }
}

static void soxr_lpc_predict_legacy(struct soxr_lpc_state *s,
    unsigned char const *src, size_t frames, unsigned char *dst,
    size_t added, int backwards)
{
    double *work = (double *)s->work_mem;
    size_t ch, i, j;
    unsigned order;

    if (!frames) {

        memset(dst, 0, added * s->input_bytes);
        return;
    }

    order = frames > SOXR_LPC_ORDER ? SOXR_LPC_ORDER : (unsigned)frames;

    for (ch = 0; ch < s->nch; ++ch) {

        double autoc[SOXR_LPC_ORDER + 1] = { 0 };
        double coeff[SOXR_LPC_ORDER] = { 0 };
        double peak = 0.0;
        double error, epsilon, damp, ceiling;
        /* Mirrored circular history keeps each logical window contiguous. */
        double history[2 * SOXR_LPC_ORDER];
        unsigned history_head = 0;
        unsigned used = order;
        int scale_exponent = 0;
        int fallback = 0;

        for (i = 0; i < frames; ++i) {

            double v = soxr_lpc_read(src, i * s->nch + ch, s->is_double_input);

            if (!soxr_lpc_isfinite(v)) {

                fallback = 1;
                v = 0.0;
            }

            work[i] = v;

            if (fabs(v) > peak) {

                peak = fabs(v);
            }
        }

        if (frames < 2 * SOXR_LPC_ORDER + 1 || peak == 0.0) {

            fallback = 1;
        }

        if (!fallback) {

            /* Normalize fitting data by a binary exponent. Actual source
             * samples and predicted output remain in their original scale. */
            frexp(peak, &scale_exponent);

            for (i = 0; i < frames; ++i) {

                double center = ((double)frames + 1.0) * 0.5;
                double k = ((double)i + 1.0 - center) / center;
                double window = 1.0 - k * k;   /* Welch window */

                work[i] = ldexp(work[i], -scale_exponent) * window;
            }

            /* Independent lag sums retain each lag's original sample order. */
            for (i = 0; i + 3 <= order; i += 4) {
                double a0 = 0.0, a1 = 0.0, a2 = 0.0, a3 = 0.0;
                for (j = i; j < i + 3; ++j) {
                    a0 += work[j] * work[j - i];
                    if (j > i) a1 += work[j] * work[j - i - 1];
                    if (j > i + 1) a2 += work[j] * work[j - i - 2];
                }
                for (; j < frames; ++j) {
                    a0 += work[j] * work[j - i];
                    a1 += work[j] * work[j - i - 1];
                    a2 += work[j] * work[j - i - 2];
                    a3 += work[j] * work[j - i - 3];
                }
                autoc[i] = a0; autoc[i + 1] = a1;
                autoc[i + 2] = a2; autoc[i + 3] = a3;
            }
            for (; i <= order; ++i) {
                for (j = i; j < frames; ++j)
                    autoc[i] += work[j] * work[j - i];
            }

            error = autoc[0] * (1.0 + 1e-10);
            epsilon = 1e-9 * autoc[0];
            /* The original wrapper used:
             *   epsilon = 1e-9 * raw_autoc[0] + 1e-10;
             * Preserve the absolute 1e-10 energy floor after binary-exponent
             * normalization of the LPC analysis signal. Since
             * raw_autoc = autoc * 2^(2*scale_exponent), the equivalent
             * normalized-domain threshold is 1e-10 * 2^(-2*scale_exponent).
             * An infinite threshold for an extremely small nonzero input
             * correctly selects the constant-edge fallback without ever
             * performing unstable Levinson-Durbin divisions. */
            epsilon += ldexp(1e-10, -2 * scale_exponent);

            for (i = 0; i < order; ++i) {

                double r;

                if (error <= epsilon || !(error > 0.0) || !soxr_lpc_isfinite(error)) {

                    used = (unsigned)i;
                    break;
                }

                r = -autoc[i + 1];

                for (j = 0; j < i; ++j) {

                    r -= coeff[j] * autoc[i - j];
                }

                r /= error;

                if (!soxr_lpc_isfinite(r) || fabs(r) >= 1.0) {

                    used = (unsigned)i;
                    break;
                }

                coeff[i] = r;

                for (j = 0; j < i / 2; ++j) {

                    double tmp = coeff[j];
                    coeff[j] += r * coeff[i - 1 - j];
                    coeff[i - 1 - j] += r * tmp;
                }

                if (i & 1) {

                    coeff[j] += coeff[j] * r;
                }

                error *= 1.0 - r * r;
            }

            if (used == 0) {

                fallback = 1;
            }

            damp = SOXR_LPC_GAMMA;

            for (j = 0; j < used; ++j) {

                coeff[j] *= damp;
                damp *= SOXR_LPC_GAMMA;
            }
        }

        if (!fallback) {

            ceiling = peak > DBL_MAX / 2.5 ? DBL_MAX : peak * 2.5;

            /* Only the last LPC_ORDER samples enter the recurrence.
             * The order of the floating-point sums is unchanged from
             * the reference implementation; no long extrapolation scratch
             * array is required. */
            for (j = 0; j < used; ++j) {

                history[j] = backwards
                    ? soxr_lpc_read(src, j * s->nch + ch, s->is_double_input)
                    : soxr_lpc_read(src, (frames - used + j) * s->nch + ch, s->is_double_input);
                history[j + used] = history[j];
            }

            for (i = 0; i < added; ++i) {

                double v = 0.0;
                double const *h = history + history_head;

                for (j = 0; j < used; ++j) {

                    v -= h[backwards ? used - 1 - j : j] * coeff[used - 1 - j];
                }

                if (!soxr_lpc_isfinite(v) || fabs(v) > ceiling) {

                    fallback = 1;
                    break;
                }

                soxr_lpc_write(dst, (backwards ? added - 1 - i : i) * s->nch + ch,
                    v, s->is_double_input);

                if (backwards) {
                    history_head = history_head ? history_head - 1 : used - 1;
                    history[history_head] = history[history_head + used] = v;
                } else {
                    history[history_head] = history[history_head + used] = v;
                    if (++history_head == used) history_head = 0;
                }
            }
        }

        if (fallback) {

            soxr_lpc_edge_hold(s, src, frames, dst, added, backwards, ch);
        }
    }
}

#if defined(SOXR_LPC_BURG) && SOXR_LPC_BURG
/* Burg/lattice design informed by ARDFTSRC (c) 2026 dBpoweramp, MIT.
 * See BURG-LPC-MIT-LICENSE.txt for the applicable reference notice.
 * Burg reflection coefficients and zero-excitation lattice extrapolation.
 * Retains the original SoXR boundary stream management and exact-length trim.
 * The algorithm follows the Burg method; no C++/Boost dependencies and no
 * allocations in soxr_process().  Analysis is unwindowed and scaled by a
 * binary exponent to avoid overflow/underflow in the energy sums. */
static void soxr_lpc_predict_burg(struct soxr_lpc_state *s,
    unsigned char const *src, size_t frames, unsigned char *dst,
    size_t added, int backwards)
{
  size_t ch, i, m, p;
  double *x = s->burg_work;
  double *f = x + s->prime_n;
  double *b = f + s->prime_n;
  double *k = b + s->prime_n;
  double *bs = k + s->burg_order;
  double *scratch = bs + s->burg_order;

  if (!frames || !added) {
    if (added) memset(dst, 0, added*s->input_bytes);
    return;
  }
  for (ch = 0; ch < s->nch; ++ch) {
    double peak = 0., limit;
    int exponent = 0, invalid = 0;
    p = s->burg_order;
    if (p > frames / 2) p = frames / 2;
    for (i = 0; i < frames; ++i) {
      size_t index = backwards ? (frames - 1 - i) : i;
      double value = soxr_lpc_read(src, index*s->nch + ch, s->is_double_input);
      if (!soxr_lpc_isfinite(value)) {invalid = 1; break;}
      x[i] = value;
      if (peak < fabs(value)) peak = fabs(value);
    }
    if (invalid) {
      soxr_lpc_edge_hold(s, src, frames, dst, added, backwards, ch);
      continue;
    }
    if (peak == 0.) {
      for (i=0; i<added; ++i)
        soxr_lpc_write(dst, i*s->nch+ch, 0., s->is_double_input);
      continue;
    }
    if (!p) {
      soxr_lpc_edge_hold(s, src, frames, dst, added, backwards, ch);
      continue;
    }
    frexp(peak, &exponent);
    for (i=0; i<frames; ++i)
      x[i] = f[i] = b[i] = ldexp(x[i], -exponent);
    {
      size_t used = 0;
      for (m = 1; m <= p; ++m) {
        double numerator = 0., denominator = 0., km;
        for (i = m; i < frames; ++i) {
          numerator += f[i]*b[i-1];
          denominator += f[i]*f[i] + b[i-1]*b[i-1];
        }
        if (!(denominator > 0.) || !soxr_lpc_isfinite(denominator)) break;
        km = -2.*numerator/denominator;
        if (!soxr_lpc_isfinite(km) || !(fabs(km) < 1.)) break;
        k[used++] = km;
        s->burg_refine(f, b, frames, m, km);
      }
      p = used;
    }
    if (!p) {
      soxr_lpc_edge_hold(s, src, frames, dst, added, backwards, ch);
      continue;
    }
    memset(bs, 0, p*sizeof (double));
    for (i=0; i<frames; ++i) {
      double fm = x[i], previous = x[i];
      for (m=1; m<=p; ++m) {
        double bprev = bs[m-1];
        double next_f = fm + k[m-1]*bprev;
        double next_b = bprev + k[m-1]*fm;
        bs[m-1] = previous;
        previous = next_b;
        fm = next_f;
      }
    }
    limit = peak > DBL_MAX/4. ? DBL_MAX : peak*4.;
    for (i=0; i<added; ++i) {
      double fm = 0., value;
      for (m=p; m>0; --m) {
        fm -= k[m-1]*bs[m-1];
        scratch[m-1] = fm;
      }
      value = ldexp(fm, exponent);
      if (!soxr_lpc_isfinite(value) || fabs(value) > limit) {
        invalid = 1;
        break;
      }
      s->burg_shift(bs, k, scratch, p);
      bs[0] = fm;
      value *= s->burg_taper[i];
      soxr_lpc_write(dst, (backwards ? added-1-i : i)*s->nch+ch,
                     value, s->is_double_input);
    }
    if (invalid) {
      soxr_lpc_edge_hold(s, src, frames, dst, added, backwards, ch);
    }
  }
}
#endif

static void soxr_lpc_predict(struct soxr_lpc_state *s,
    unsigned char const *src, size_t frames, unsigned char *dst,
    size_t added, int backwards)
{
  if (backwards && added > s->prediction_n) {
    size_t extra_bytes = (added - s->prediction_n)*s->input_bytes;
    memset(dst, 0, extra_bytes);
    dst += extra_bytes;
    added = s->prediction_n;
  }
#if defined(SOXR_LPC_BURG) && SOXR_LPC_BURG
  soxr_lpc_predict_burg(s, src, frames, dst, added, backwards);
#else
  soxr_lpc_predict_legacy(s, src, frames, dst, added, backwards);
#endif
}

static void soxr_lpc_push_tail(struct soxr_lpc_state *s,
                           void const *src, size_t frames)
{
  size_t rem;
  if (frames >= s->prime_n) {
    memcpy(s->tail, (unsigned char const*)src +
      (frames-s->prime_n)*s->input_bytes, s->prime_n*s->input_bytes);
    s->tail_used = s->prime_n; return;
  }
  rem = s->tail_used+frames;
  if (rem > s->prime_n) {
    size_t lost = rem-s->prime_n;
    memmove(s->tail, s->tail+lost*s->input_bytes, (s->tail_used-lost)*s->input_bytes);
    s->tail_used-= lost;
  }
  memcpy(s->tail+s->tail_used*s->input_bytes, src, frames*s->input_bytes);
  s->tail_used+= frames;
}

/* No LPC output queue is necessary in the normal path: the SoXR rate engine
 * already retains un-emitted output internally. This avoids recopying the
 * entire converted stream. The fixed scratch buffer is used only to discard
 * the synthetic prefix and (after final duration is reached) the suffix.
 *
 * On undersized output buffers, limit input consumption instead of allowing
 * an unbounded internal backlog. No LPC heap allocations occur in process. */
static size_t soxr_lpc_allowed_frames(struct soxr_lpc_state const *s, size_t real_frames)
{
  double count = (double)real_frames * s->output_rate / s->input_rate;
  double integral = s->eof_requested ? floor(count + 0.5) : floor(count);
  if (!soxr_lpc_isfinite(integral) || integral <= 0.) return 0;
  return integral >= (double)SIZE_MAX ? SIZE_MAX : (size_t)integral;
}

static size_t soxr_lpc_allowed_output(struct soxr_lpc_state const *s)
{
  return soxr_lpc_allowed_frames(s, s->real_in);
}

static size_t soxr_lpc_min(size_t a, size_t b)
{
  return a < b ? a : b;
}

/* Supply source frames to the raw resampler. With a sufficiently large caller
 * buffer, no intermediate output copies or fixed-size processing chunks exist.
 * Prefix trimming and the final excess tail use a small fixed scratch area.
 * Passing NULL for raw idone makes it accept the complete selected source
 * segment rather than restricting input using soxr_i_for_o(). */
static soxr_error_t soxr_lpc_transfer(soxr_t p, void const *source, size_t frames,
  size_t permitted, unsigned char *out, size_t out_frames,
  size_t *used, size_t *written)
{
  struct soxr_lpc_state *s = p->lpc;
  unsigned char *destination;
  size_t capacity;
  size_t produced = 0;
  soxr_error_t err;

  if (s->drop_front) {
    destination = s->raw;
    capacity = soxr_lpc_min(s->drop_front, (size_t)SOXR_LPC_DISCARD_FRAMES);
  } else if (s->total_out >= permitted) {
    destination = s->raw;
    /* The synthetic suffix beyond the exact output duration may be discarded
     * only when the end-of-stream is known. Earlier output remains buffered
     * inside the underlying rate engine until more real input arrives. */
    capacity = s->eof_requested ? SOXR_LPC_DISCARD_FRAMES : 0;
  } else {
    destination = out;
    capacity = soxr_lpc_min(out_frames, permitted - s->total_out);
  }

  /* A non-null input pointer with a zero length drains buffered output
   * without setting the raw resampler's flushing state. */
  err = soxr_process_raw(p, source, frames, NULL, destination, capacity, &produced);
  if (err) return err;

  *used = frames;
  *written = 0;
  if (s->drop_front) {
    s->drop_front -= produced;
  } else if (s->total_out < permitted) {
    s->total_out += produced;
    *written = produced;
  }
  return 0;
}

static soxr_error_t soxr_lpc_process(soxr_t p, void const *in, size_t in_frames,
  size_t *in_done, void *out, size_t out_frames, size_t *out_done)
{
  struct soxr_lpc_state *s = p->lpc;
  size_t consumed = 0, emitted = 0, iterations = 0;
  int final = !in;
  soxr_error_t err = 0;
  unsigned char zero = 0;

  if (!in) {
    in_frames = 0;
  } else if ((ptrdiff_t)in_frames < 0) {
    final = 1;
    in_frames = ~in_frames;
  }
  if (!out && out_frames) return "null output buffer pointer";
  if (in_frames && in_frames > SIZE_MAX / s->input_bytes)
    return "LPC input buffer byte size overflow";
  if (out_frames && out_frames > SIZE_MAX / s->output_bytes)
    return "LPC output buffer byte size overflow";
  if (in && in_frames && !in_done)
    return "LPC streaming requires idone to prevent lost input samples";
  if (in_done) *in_done = 0;
  if (out_done) *out_done = 0;
  if (s->phase == 6) return in_frames ? "input after LPC stream ended" : 0;
  if (s->eof_requested && in_frames) return "input after LPC end-of-input";
  if (final) s->eof_requested = 1;

  while (++iterations < 1000000) {
    size_t n = 0, used = 0, created = 0, allowed;
    void const *source = &zero;
    int input_external = 0;

    if (s->phase == 0) {
      n = s->prime_n - s->prime_used;
      n = soxr_lpc_min(n, in_frames - consumed);
      if (n) {
        if (n > SIZE_MAX - s->real_in) { err = "LPC input frame count overflow"; break; }
        memcpy(s->prime + s->prime_used * s->input_bytes,
          (unsigned char const *)in + consumed * s->input_bytes,
          n * s->input_bytes);
        s->prime_used += n;
        consumed += n;
        s->real_in += n;
      }
      if (s->prime_used < s->prime_n && !s->eof_requested) break;
      if (!s->prime_used && s->eof_requested) { s->phase = 6; break; }
      soxr_lpc_predict(s, s->prime, s->prime_used, s->prefix, s->pre_n, 1);
      s->phase = 1;
      continue;
    }

    if (s->phase == 1) {
      n = s->pre_n - s->pre_pos;
      if (!n) { s->phase = 2; continue; }
      source = s->prefix + s->pre_pos * s->input_bytes;
    } else if (s->phase == 2) {
      n = s->prime_used - s->prime_pos;
      if (!n) {
        s->tail = s->prime;
        s->prime = NULL;
        s->tail_used = s->prime_used;
        s->phase = 3;
        continue;
      }
      source = s->prime + s->prime_pos * s->input_bytes;
    } else if (s->phase == 3) {
      n = in_frames - consumed;
      if (n) {
        source = (unsigned char const *)in + consumed * s->input_bytes;
        input_external = 1;
      } else if (s->eof_requested) { s->phase = 4; continue; }
      /* With zero input, drain any real output buffered inside SoXR. */
    } else if (s->phase == 4) {
      if (!s->suffix_ready) {
        soxr_lpc_predict(s, s->tail, s->tail_used, s->prefix, s->prediction_n, 0);
        s->suffix_ready = 1;
      }
      n = s->prediction_n - s->post_pos;
      if (!n) { s->phase = 5; continue; }
      source = s->prefix + s->post_pos * s->input_bytes;
    } else if (s->phase == 5) {
      /* Flush the resampler after all synthetic suffix frames were sent. */
      size_t cap = 0;
      unsigned char *dest = s->raw;
      allowed = soxr_lpc_allowed_output(s);
      if (s->drop_front) cap = soxr_lpc_min(s->drop_front, (size_t)SOXR_LPC_DISCARD_FRAMES);
      else if (s->total_out < allowed) {
        cap = soxr_lpc_min(out_frames - emitted, allowed - s->total_out);
        dest = out ? (unsigned char *)out + emitted * s->output_bytes : NULL;
      } else cap = SOXR_LPC_DISCARD_FRAMES;
      if (!cap) break;
      err = soxr_process_raw(p, NULL, 0, &used, dest, cap, &created);
      if (err) break;
      if (s->drop_front) s->drop_front -= created;
      else if (s->total_out < allowed) { s->total_out += created; emitted += created; }
      if (!created) {
        if (s->total_out < allowed) err = "LPC final output tail unexpectedly short";
        else s->phase = 6;
        break;
      }
      continue;
    } else break;

    if (s->phase == 3 && !n && !s->eof_requested &&
        (emitted == out_frames || s->total_out >= soxr_lpc_allowed_output(s))) break;

    if (input_external && n > SIZE_MAX - s->real_in) {
      err = "LPC input frame count overflow";
      break;
    }

    if (s->phase == 3 && input_external) {
      /* With a large enough output buffer, consume the entire input block.
       * For small output buffers, bound the added input to the available
       * output budget, preserving the ordinary partial-idone contract. */
      size_t free_out = out_frames - emitted;
      double ratio = s->input_rate / s->output_rate;
      double max_frames = (double)free_out * ratio;
      size_t budget = max_frames >= (double)SIZE_MAX ? SIZE_MAX :
        max_frames >= 0. ? (size_t)max_frames : 0;
      size_t needed = soxr_lpc_allowed_frames(s, s->real_in + n);
      if (needed > s->total_out + free_out) {
        if (!free_out) break;
        if (budget < 1) budget = 1;
        if (budget < n) n = budget;
      }
    }

    allowed = soxr_lpc_allowed_frames(s, s->real_in + (input_external ? n : 0));
    err = soxr_lpc_transfer(p, source, n, allowed,
      out ? (unsigned char *)out + emitted * s->output_bytes : NULL,
      out_frames - emitted, &used, &created);
    if (err) break;
    emitted += created;
    if (s->phase == 1) s->pre_pos += used;
    else if (s->phase == 2) s->prime_pos += used;
    else if (s->phase == 4) s->post_pos += used;
    else if (input_external && used) {
      soxr_lpc_push_tail(s, source, used);
      consumed += used;
      s->real_in += used;
    }
    if (!used && !created) break;
    if (s->phase == 3 && consumed == in_frames && !s->eof_requested) {
      /* A zero-input output pass is needed when input was buffered
       * internally rather than fully drained in the previous call. */
      continue;
    }
  }

  if (in_done) *in_done = consumed;
  if (out_done) *out_done = emitted;
  return err;
}
#endif
