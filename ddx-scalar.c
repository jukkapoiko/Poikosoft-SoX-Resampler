/*
 * SoXR-Poikosoft | Extreme FFT convolution kernels, scalar (no SIMD) instance.
 * Plain double arithmetic with Dekker/Veltkamp products: no FMA, no vectors.
 * LGPL v2.1.
 */
#define ISA_NAME scalar
#define ISA_NAME_STR "scalar"
#define ISA_FMA 0
#define ISA_W 1
#define ISA_VT double
#define ISA_PERM(k) (k)
#define ISA_LOAD_DD(p, hi, lo) do { (hi) = (p)[0]; (lo) = (p)[1]; } while(0)
#include "ddx-kernels.h"
