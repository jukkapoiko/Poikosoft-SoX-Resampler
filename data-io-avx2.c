/*
 * SoXR-Poikosoft | Sample-format conversion and (de)interleave, AVX2 instance.
 * Built with -mavx2 -mfma.
 * LGPL v2.1.
 */
#include <immintrin.h>
#if defined(__clang__)
#pragma clang attribute push (__attribute__((target("avx2,fma"))), apply_to=function)
#endif
#define IO_ISA avx2
#include "data-io-simd.h"
#if defined(__clang__)
#pragma clang attribute pop
#endif
