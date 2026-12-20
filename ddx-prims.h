/*
 * SoXR-Poikosoft | Extreme double-double primitives (template, no include guard).
 *
 * Included by ddx-kernels.h once for plain double ("scalar", prefix s) and,
 * when the instruction set has vectors, once for the native vector type
 * (prefix v).  A "double-double" value is an unevaluated sum hi + lo.  All
 * routines assume strict IEEE-754 round-to-nearest evaluation (no fast-math,
 * no contraction); the build uses -ffp-contract=off and explicit intrinsics.
 *
 * Required macros (set by ddx-kernels.h):
 *   DDX_PFX         s | v
 *   DDX_VT          vector type            DDX_LANES   lanes per vector
 *   OP_LOAD OP_LOADU OP_STORE OP_STOREU OP_SET1 OP_ZERO
 *   OP_ADD OP_SUB OP_MUL
 *   OP_FMA(a,b,c)=a*b+c  OP_FMS(a,b,c)=a*b-c  OP_FNMA(a,b,c)=c-a*b   (DDX_FMA=1 only)
 *   DDX_FMA         1: fused multiply-add available (AVX2+FMA3 builds only)
 *
 * Accuracy: add/sub error <= ~2^-104 of |a|+|b|; complex multiply error
 * <= ~2^-102 of |x||w| (compare with 2^-106 for one double-double ulp).
 *
 * LGPL v2.1.
 */

#define DDX_CAT_(a, b) a##b
#define DDX_CAT(a, b) DDX_CAT_(a, b)
#define N_(x) DDX_CAT(DDX_CAT(ddx, DDX_PFX), DDX_CAT(_, x))
#define V DDX_VT

typedef struct { V hi, lo; } N_(dd);
typedef struct { N_(dd) re, im; } N_(zd);
/* Twiddle factor: complex double-double, plus (non-FMA builds) the Veltkamp
 * halves of the two hi parts so the Dekker products need no splitting. */
typedef struct { V rh, rl, ih, il, rhh, rhl, ihh, ihl; } N_(zw);

#define DD N_(dd)
#define ZD N_(zd)
#define ZW N_(zw)

/* ---- error-free transformations ---------------------------------------- */
static inline void N_(two_sum)(V a, V b, V * s, V * e)
{
  V x = OP_ADD(a, b), bb = OP_SUB(x, a);
  *e = OP_ADD(OP_SUB(a, OP_SUB(x, bb)), OP_SUB(b, bb));
  *s = x;
}
static inline void N_(two_diff)(V a, V b, V * s, V * e)
{
  V x = OP_SUB(a, b), bb = OP_SUB(x, a);
  *e = OP_SUB(OP_SUB(a, OP_SUB(x, bb)), OP_ADD(b, bb));
  *s = x;
}
static inline void N_(fast_two_sum)(V a, V b, V * s, V * e) /* |a| >= |b| */
{
  V x = OP_ADD(a, b);
  *e = OP_SUB(b, OP_SUB(x, a));
  *s = x;
}
/* Veltkamp split of a double into two 26-bit halves (a = h + l exactly). */
static inline void N_(split)(V a, V * h, V * l)
{
  V t = OP_MUL(OP_SET1(134217729.0), a);
  V hh = OP_SUB(t, OP_SUB(t, a));
  *h = hh;
  *l = OP_SUB(a, hh);
}

/* ---- double-double add / sub (11 operations) --------------------------- */
static inline DD N_(dd_add)(DD a, DD b)
{
  V s, e, t, h; DD r;
  N_(two_sum)(a.hi, b.hi, &s, &e);
  t = OP_ADD(OP_ADD(a.lo, b.lo), e);
  h = OP_ADD(s, t);
  r.hi = h; r.lo = OP_SUB(t, OP_SUB(h, s));
  return r;
}
static inline DD N_(dd_sub)(DD a, DD b)
{
  V s, e, t, h; DD r;
  N_(two_diff)(a.hi, b.hi, &s, &e);
  t = OP_ADD(OP_SUB(a.lo, b.lo), e);
  h = OP_ADD(s, t);
  r.hi = h; r.lo = OP_SUB(t, OP_SUB(h, s));
  return r;
}
static inline DD N_(dd_neg)(DD a)
{
  DD r; r.hi = OP_SUB(OP_ZERO(), a.hi); r.lo = OP_SUB(OP_ZERO(), a.lo); return r;
}
static inline ZD N_(z_add)(ZD a, ZD b)
{ ZD r; r.re = N_(dd_add)(a.re, b.re); r.im = N_(dd_add)(a.im, b.im); return r; }
static inline ZD N_(z_sub)(ZD a, ZD b)
{ ZD r; r.re = N_(dd_sub)(a.re, b.re); r.im = N_(dd_sub)(a.im, b.im); return r; }
static inline ZD N_(z_conj)(ZD a)
{ ZD r; r.re = a.re; r.im = N_(dd_neg)(a.im); return r; }
/* a + i*b and a - i*b (the multiplication by i is a free swap). */
static inline ZD N_(z_add_i)(ZD a, ZD b)
{ ZD r; r.re = N_(dd_sub)(a.re, b.im); r.im = N_(dd_add)(a.im, b.re); return r; }
static inline ZD N_(z_sub_i)(ZD a, ZD b)
{ ZD r; r.re = N_(dd_add)(a.re, b.im); r.im = N_(dd_sub)(a.im, b.re); return r; }

/* ---- complex multiplication ---------------------------------------------- */
static inline ZW N_(zw_make)(DD re, DD im)
{
  ZW w;
  w.rh = re.hi; w.rl = re.lo; w.ih = im.hi; w.il = im.lo;
#if DDX_FMA
  w.rhh = w.rhl = w.ihh = w.ihl = OP_ZERO();
#else
  N_(split)(re.hi, &w.rhh, &w.rhl);
  N_(split)(im.hi, &w.ihh, &w.ihl);
#endif
  return w;
}

#if DDX_FMA
/* x*w with x.hi*w.hi products made exact by FMA. */
#define DDX_PROD2(xa, wa_h, wa_hh, wa_hl, xs, p, e) \
  do { (p) = OP_MUL(xa, wa_h); (e) = OP_FMS(xa, wa_h, p); } while(0)
#else
#define DDX_PROD2(xa, wa_h, wa_hh, wa_hl, xs, p, e) \
  do { V xh_, xl_; N_(split)(xa, &xh_, &xl_); (void)(xs); \
       (p) = OP_MUL(xa, wa_h); \
       (e) = OP_SUB(OP_MUL(xh_, wa_hh), p); \
       (e) = OP_ADD(e, OP_MUL(xh_, wa_hl)); \
       (e) = OP_ADD(e, OP_MUL(xl_, wa_hh)); \
       (e) = OP_ADD(e, OP_MUL(xl_, wa_hl)); } while(0)
#endif

static inline ZD N_(z_mul)(ZD x, ZW w)
{
  ZD r;
  V p1, e1, p2, e2, p3, e3, p4, e4, c, s, bb, ee, lo, h;
  DDX_PROD2(x.re.hi, w.rh, w.rhh, w.rhl, 0, p1, e1);
  DDX_PROD2(x.im.hi, w.ih, w.ihh, w.ihl, 0, p2, e2);
  DDX_PROD2(x.re.hi, w.ih, w.ihh, w.ihl, 0, p3, e3);
  DDX_PROD2(x.im.hi, w.rh, w.rhh, w.rhl, 0, p4, e4);
#if DDX_FMA
  /* real part: xr*wr - xi*wi */
  c = OP_MUL(x.re.hi, w.rl);
  c = OP_FMA(x.re.lo, w.rh, c);
  c = OP_FNMA(x.im.hi, w.il, c);
  c = OP_FNMA(x.im.lo, w.ih, c);
#else
  c = OP_ADD(OP_MUL(x.re.hi, w.rl), OP_MUL(x.re.lo, w.rh));
  c = OP_SUB(c, OP_ADD(OP_MUL(x.im.hi, w.il), OP_MUL(x.im.lo, w.ih)));
#endif
  s = OP_SUB(p1, p2); bb = OP_SUB(s, p1);
  ee = OP_SUB(OP_SUB(p1, OP_SUB(s, bb)), OP_ADD(p2, bb));
  lo = OP_ADD(OP_ADD(OP_SUB(e1, e2), ee), c);
  h = OP_ADD(s, lo);
  r.re.hi = h; r.re.lo = OP_SUB(lo, OP_SUB(h, s));
  /* imaginary part: xr*wi + xi*wr */
#if DDX_FMA
  c = OP_MUL(x.re.hi, w.il);
  c = OP_FMA(x.re.lo, w.ih, c);
  c = OP_FMA(x.im.hi, w.rl, c);
  c = OP_FMA(x.im.lo, w.rh, c);
#else
  c = OP_ADD(OP_MUL(x.re.hi, w.il), OP_MUL(x.re.lo, w.ih));
  c = OP_ADD(c, OP_ADD(OP_MUL(x.im.hi, w.rl), OP_MUL(x.im.lo, w.rh)));
#endif
  s = OP_ADD(p3, p4); bb = OP_SUB(s, p3);
  ee = OP_ADD(OP_SUB(p3, OP_SUB(s, bb)), OP_SUB(p4, bb));
  lo = OP_ADD(OP_ADD(OP_ADD(e3, e4), ee), c);
  h = OP_ADD(s, lo);
  r.im.hi = h; r.im.lo = OP_SUB(lo, OP_SUB(h, s));
  return r;
}
#undef DDX_PROD2

/* Real double-double product a*b (for scalar helpers / dot products). */
static inline DD N_(dd_mul)(DD a, DD b)
{
  V p, e, h, l; DD r;
#if DDX_FMA
  p = OP_MUL(a.hi, b.hi); e = OP_FMS(a.hi, b.hi, p);
  e = OP_FMA(a.hi, b.lo, e);
  e = OP_FMA(a.lo, b.hi, e);
#else
  { V ah, al, bh, bl;
    N_(split)(a.hi, &ah, &al); N_(split)(b.hi, &bh, &bl);
    p = OP_MUL(a.hi, b.hi);
    e = OP_SUB(OP_MUL(ah, bh), p);
    e = OP_ADD(e, OP_MUL(ah, bl));
    e = OP_ADD(e, OP_MUL(al, bh));
    e = OP_ADD(e, OP_MUL(al, bl));
    e = OP_ADD(e, OP_ADD(OP_MUL(a.hi, b.lo), OP_MUL(a.lo, b.hi)));
  }
#endif
  h = OP_ADD(p, e);
  l = OP_SUB(e, OP_SUB(h, p));
  r.hi = h; r.lo = l;
  return r;
}

/* ---- loads / stores of double-double complex vectors -------------------- */
/* AoSoA element: [re.hi | re.lo | im.hi | im.lo], DDX_LANES doubles each. */
static inline ZD N_(z_load)(double const * p)
{
  ZD z;
  z.re.hi = OP_LOAD(p); z.re.lo = OP_LOAD(p + DDX_LANES);
  z.im.hi = OP_LOAD(p + 2 * DDX_LANES); z.im.lo = OP_LOAD(p + 3 * DDX_LANES);
  return z;
}
static inline void N_(z_store)(double * p, ZD z)
{
  OP_STORE(p, z.re.hi); OP_STORE(p + DDX_LANES, z.re.lo);
  OP_STORE(p + 2 * DDX_LANES, z.im.hi); OP_STORE(p + 3 * DDX_LANES, z.im.lo);
}
/* Natural split layout: four component arrays `stride` doubles apart. */
static inline ZD N_(zs_load)(double const * p, size_t stride)
{
  ZD z;
  z.re.hi = OP_LOAD(p); z.re.lo = OP_LOAD(p + stride);
  z.im.hi = OP_LOAD(p + 2 * stride); z.im.lo = OP_LOAD(p + 3 * stride);
  return z;
}
static inline ZD N_(zs_loadu)(double const * p, size_t stride)
{
  ZD z;
  z.re.hi = OP_LOADU(p); z.re.lo = OP_LOADU(p + stride);
  z.im.hi = OP_LOADU(p + 2 * stride); z.im.lo = OP_LOADU(p + 3 * stride);
  return z;
}
static inline void N_(zs_store)(double * p, size_t stride, ZD z)
{
  OP_STORE(p, z.re.hi); OP_STORE(p + stride, z.re.lo);
  OP_STORE(p + 2 * stride, z.im.hi); OP_STORE(p + 3 * stride, z.im.lo);
}
static inline void N_(zs_storeu)(double * p, size_t stride, ZD z)
{
  OP_STOREU(p, z.re.hi); OP_STOREU(p + stride, z.re.lo);
  OP_STOREU(p + 2 * stride, z.im.hi); OP_STOREU(p + 3 * stride, z.im.lo);
}

#undef DD
#undef ZD
#undef ZW
#undef V
#undef N_
#undef DDX_CAT
#undef DDX_CAT_
