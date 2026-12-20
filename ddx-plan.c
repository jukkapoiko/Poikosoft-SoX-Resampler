/*
 * SoXR-Poikosoft | Extreme (double-double) FFT convolution engine: plans.
 *
 * Builds the immutable tables used by the instruction-set kernels in
 * ddx-kernels.h.  Runs once per resampler (not per block), so it uses the
 * plain portable double-double arithmetic of soxr-dd.h.  Twiddle factors are
 * computed directly (Taylor series on a reduced octant, then a two-level
 * product table), so there is no error build-up along the table.
 *
 * LGPL v2.1.
 */
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "ddx.h"
#include "pffft-backend-util.h"

typedef soxr_dd_t dd;
typedef soxr_dd_complex zdd;

static dd dd_two_pi(void)
{ return soxr_dd_make(6.283185307179586232, 2.4492935982947064144e-16); }

/* sin and cos of x, 0 <= x <= pi/4 (a little more is fine). */
static void dd_sincos_small(dd x, dd * s, dd * c)
{
  dd x2 = soxr_dd_mul(x, x), ts = x, tc = soxr_dd_from(1.);
  dd ss = x, sc = soxr_dd_from(1.);
  int i;
  for(i = 1; i < 30; ++i) {
    tc = soxr_dd_neg(soxr_dd_div(soxr_dd_mul(tc, x2),
         soxr_dd_from((double)(2 * i - 1) * (double)(2 * i))));
    ts = soxr_dd_neg(soxr_dd_div(soxr_dd_mul(ts, x2),
         soxr_dd_from((double)(2 * i) * (double)(2 * i + 1))));
    sc = soxr_dd_add(sc, tc);
    ss = soxr_dd_add(ss, ts);
    if(fabs(tc.hi) < 1e-40 && fabs(ts.hi) < 1e-40) break;
  }
  *s = ss; *c = sc;
}

/* e^{-2 pi i m / n} for 0 <= m < n, n a power of two >= 8. */
static zdd dd_root(size_t m, size_t n)
{
  size_t q = (4 * m) / n, m1 = m - q * (n / 4), m2;
  dd phi, s, c, cs, sn;
  zdd r;
  int swap = 0;
  if(m1 > n / 8) { m2 = n / 4 - m1; swap = 1; } else m2 = m1;
  phi = soxr_dd_mul(dd_two_pi(), soxr_dd_from((double) m2 / (double) n));
  dd_sincos_small(phi, &s, &c);
  if(swap) { cs = s; sn = c; } else { cs = c; sn = s; } /* cos, sin of (2 pi m1 / n) */
  if(m2 == 0) { cs = soxr_dd_from(swap ? 0. : 1.); sn = soxr_dd_from(swap ? 1. : 0.); }
  switch(q) { /* cos/sin of (q*pi/2 + phi1) */
    case 0: r.re = cs; r.im = soxr_dd_neg(sn); break;
    case 1: r.re = soxr_dd_neg(sn); r.im = soxr_dd_neg(cs); break;
    case 2: r.re = soxr_dd_neg(cs); r.im = sn; break;
    default: r.re = sn; r.im = cs; break;
  }
  /* r = cos(t) - i sin(t) with t = 2 pi m / n:  q=0: (c, -s); q=1: cos(pi/2+p) = -sin p,
     sin(pi/2+p) = cos p -> (-sn, -cs); q=2: (-cs, +sn); q=3: cos = sin p, sin = -cos p -> (sn, +cs). */
  return r;
}

static zdd zmul_dd(zdd a, zdd b)
{
  zdd r;
  r.re = soxr_dd_sub(soxr_dd_mul(a.re, b.re), soxr_dd_mul(a.im, b.im));
  r.im = soxr_dd_add(soxr_dd_mul(a.re, b.im), soxr_dd_mul(a.im, b.re));
  return r;
}

/* r[m] = e^{-2 pi i m / n}, m = 0..n-1 (two-level product table). */
static zdd * root_table(size_t n)
{
  size_t b = 1, m, nb;
  zdd * t0, * t1, * r;
  while(b * b < n) b <<= 1;
  nb = n / b;
  t0 = malloc(b * sizeof(*t0)); t1 = malloc(nb * sizeof(*t1)); r = malloc(n * sizeof(*r));
  if(!t0 || !t1 || !r) { free(t0); free(t1); free(r); return NULL; }
  for(m = 0; m < b; ++m) t0[m] = dd_root(m, n);
  for(m = 0; m < nb; ++m) t1[m] = dd_root(m * b, n);
  for(m = 0; m < n; ++m)
    r[m] = (m % b == 0) ? t1[m / b] : (m < b ? t0[m] : zmul_dd(t1[m / b], t0[m % b]));
  free(t0); free(t1);
  return r;
}

static void put_tw(double * d, zdd z, int split)
{
  d[0] = z.re.hi; d[1] = z.re.lo; d[2] = z.im.hi; d[3] = z.im.lo;
  if(split) {
    double t, h;
    t = 134217729.0 * z.re.hi; h = t - (t - z.re.hi); d[4] = h; d[5] = z.re.hi - h;
    t = 134217729.0 * z.im.hi; h = t - (t - z.im.hi); d[6] = h; d[7] = z.im.hi - h;
  }
}

static dd dd_scale(dd a, double s) { return soxr_dd_make(a.hi * s, a.lo * s); }

/* Merge coefficients: Z'[k] = a Z[k] + b conj(Z[nc-k]); see ddx-kernels.h. */
static void spec_coefs(size_t k, size_t nc, zdd const * h, zdd const * root,
                       double scale, zdd * a, zdd * b)
{
  zdd h0 = h[k], h1 = h[k + nc], hs, hd;
  dd cs = root[k].re, sn = soxr_dd_neg(root[k].im), t;
  hs.re = dd_scale(soxr_dd_add(h0.re, h1.re), .5);
  hs.im = dd_scale(soxr_dd_add(h0.im, h1.im), .5);
  hd.re = dd_scale(soxr_dd_sub(h0.re, h1.re), .5);
  hd.im = dd_scale(soxr_dd_sub(h0.im, h1.im), .5);
  a->re = dd_scale(soxr_dd_sub(hs.re, soxr_dd_mul(sn, hd.re)), scale);
  a->im = dd_scale(soxr_dd_sub(hs.im, soxr_dd_mul(sn, hd.im)), scale);
  t = cs;
  b->re = dd_scale(soxr_dd_neg(soxr_dd_mul(t, hd.im)), scale);
  b->im = dd_scale(soxr_dd_mul(t, hd.re), scale);
}

void soxr_ddx_plan_destroy(ddx_plan * pl)
{
  if(!pl) return;
  free(pl->rev); free(pl->pass_h); free(pl->pass_off);
  soxr_pffft_aligned_free(pl->tw);
  soxr_pffft_aligned_free(pl->twx);
  soxr_pffft_aligned_free(pl->spec);
  free(pl);
}

ddx_plan * soxr_ddx_plan_create(size_t n, soxr_dd_complex const * H, int w, int split)
{
  ddx_plan * pl;
  zdd * root = NULL;
  size_t nc, m, half, k, g, s, i, tw_total = 0, c, j;
  int L, comp, p;
  double scale;

  if(!H || n < 64 || (n & (n - 1)) || n > ((size_t)1 << 26)) return NULL;
  if(w != 1 && w != 2 && w != 4) return NULL;
  pl = calloc(1, sizeof(*pl));
  if(!pl) return NULL;
  nc = n / 2; m = nc / (size_t) w; half = nc / 2;
  pl->n = n; pl->nc = nc; pl->w = w; pl->split = !!split; pl->tws = split ? 8 : 4;
  pl->m = m; pl->sa = nc + 8;
  for(L = 0; ((size_t)1 << L) < m; ++L) ;
  pl->logm = L; pl->first_r2 = L & 1;
  root = root_table(n);
  if(!root) goto fail;

  /* bit reversal for the first pass (positions 4g.. or 2g.. of the reordered data) */
  {
    int rb = pl->first_r2 ? L - 1 : L - 2; /* bits reversed */
    size_t cnt = pl->first_r2 ? m / 2 : m / 4;
    pl->rev = malloc(cnt * sizeof(*pl->rev));
    if(!pl->rev) goto fail;
    for(g = 0; g < cnt; ++g) {
      size_t r = 0, x = g; int b;
      for(b = 0; b < rb; ++b) { r = (r << 1) | (x & 1); x >>= 1; }
      pl->rev[g] = (uint32_t) r;
    }
  }

  /* twiddle passes */
  pl->npass = pl->first_r2 ? (L - 1) / 2 : (L - 2) / 2;
  if(pl->npass < 0) pl->npass = 0;
  pl->pass_h = calloc((size_t) pl->npass + 1, sizeof(*pl->pass_h));
  pl->pass_off = calloc((size_t) pl->npass + 1, sizeof(*pl->pass_off));
  if(!pl->pass_h || !pl->pass_off) goto fail;
  for(p = 0, s = pl->first_r2 ? 2 : 3; p < pl->npass; ++p, s += 2) {
    size_t h = (size_t)1 << (s - 1);
    pl->pass_h[p] = h; pl->pass_off[p] = tw_total;
    tw_total += h * 3 * (size_t) pl->tws;
  }
  pl->tw = soxr_pffft_aligned_calloc(tw_total ? tw_total : 1, sizeof(double));
  if(!pl->tw) goto fail;
  for(p = 0; p < pl->npass; ++p) {
    size_t h = pl->pass_h[p], step = n / (4 * h);
    double * d = pl->tw + pl->pass_off[p];
    for(j = 0; j < h; ++j, d += 3 * pl->tws) {
      put_tw(d, root[j * step], split);
      put_tw(d + pl->tws, root[2 * j * step], split);
      put_tw(d + 2 * pl->tws, root[3 * j * step], split);
    }
  }

  /* cross-lane twiddles e^{-2 pi i c k1 / nc} */
  if(w > 1) {
    pl->twx = soxr_pffft_aligned_calloc((size_t)(w - 1) * (size_t) pl->tws * m, sizeof(double));
    if(!pl->twx) goto fail;
    for(c = 1; c < (size_t) w; ++c)
      for(k = 0; k < m; ++k) {
        double t8[8]; zdd z = root[2 * c * k];
        put_tw(t8, z, split);
        for(comp = 0; comp < pl->tws; ++comp)
          pl->twx[(k / (size_t) w) * ((size_t)(w - 1) * (size_t) pl->tws * (size_t) w)
                  + ((c - 1) * (size_t) pl->tws + (size_t) comp) * (size_t) w + k % (size_t) w] = t8[comp];
      }
  }

  /* spectrum merge coefficients */
  pl->spec_stride = ((half + 1 + 7) & ~(size_t)7) + 8;
  pl->spec = soxr_pffft_aligned_calloc(16 * pl->spec_stride, sizeof(double));
  if(!pl->spec) goto fail;
  scale = 1. / (double) nc;
  for(k = 0; k <= half; ++k) {
    zdd a, b;
    spec_coefs(k, nc, H, root, scale, &a, &b);
    {
      zdd q2[2]; q2[0] = a; q2[1] = b;
      for(i = 0; i < 2; ++i) {
        double * base = pl->spec + (size_t)(i * 4) * pl->spec_stride + k;
        base[0] = q2[i].re.hi; base[pl->spec_stride] = q2[i].re.lo;
        base[2 * pl->spec_stride] = q2[i].im.hi; base[3 * pl->spec_stride] = q2[i].im.lo;
      }
    }
    if(k >= 1 && k < half) {
      zdd a2, b2, q2[2];
      spec_coefs(nc - k, nc, H, root, scale, &a2, &b2);
      q2[0] = a2; q2[1] = b2;
      for(i = 0; i < 2; ++i) {
        double * base = pl->spec + (size_t)((2 + i) * 4) * pl->spec_stride + k;
        base[0] = q2[i].re.hi; base[pl->spec_stride] = q2[i].re.lo;
        base[2 * pl->spec_stride] = q2[i].im.hi; base[3 * pl->spec_stride] = q2[i].im.lo;
      }
    }
  }
  free(root);
  return pl;
fail:
  free(root);
  soxr_ddx_plan_destroy(pl);
  return NULL;
}
