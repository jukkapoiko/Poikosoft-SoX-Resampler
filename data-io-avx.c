/*
 * SoXR-Poikosoft | Sample-format conversion and (de)interleave, AVX instance.
 * Built with -mavx -mno-avx2 -mno-fma: AVX (VEX/256-bit float) but no AVX2/FMA3.
 * LGPL v2.1.
 */
#include <immintrin.h>
#if defined(__clang__)
#pragma clang attribute push (__attribute__((target("avx"))), apply_to=function)
#endif
#define IO_ISA avx
#include "data-io-simd.h"
#if defined(__clang__)
#pragma clang attribute pop
#endif
