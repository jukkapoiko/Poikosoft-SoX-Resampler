/*
 * SoXR-Poikosoft | Enhanced SoX Resampler Library
 *
 * Poikosoft integration and enhancements Copyright (c) 2026
 * Jukka Poikolainen / Poikosoft | https://www.poikosoft.com
 *
 * Module: Extreme FFT declarations
 * Features:
 *  - Double-double complex type and internal FFT interface.
 *
 * Original third-party copyrights and license terms are preserved.
 */

#ifndef SOXR_DD_FFT_H
#define SOXR_DD_FFT_H
#include "soxr-config.h"
#include <stddef.h>
typedef struct { soxr_dd_t re, im; } soxr_dd_complex;
/* In-place radix-2 FFT, inverse != 0 means normalized inverse FFT.
 * Data remain hi/lo throughout. No double intermediate audio buffers.
 * Returns 0 on success, -1 on invalid n. */
int soxr_dd_fft(soxr_dd_complex * a, size_t n, int inverse);
int soxr_dd_fft_fast64(soxr_dd_complex * a, size_t n);
typedef struct soxr_dd_scalar_plan soxr_dd_scalar_plan;
soxr_dd_scalar_plan * soxr_dd_scalar_plan_create(size_t n);
size_t soxr_dd_scalar_plan_length(soxr_dd_scalar_plan const * plan);
soxr_dd_complex const * soxr_dd_scalar_plan_stage(soxr_dd_scalar_plan const * plan,
                                                  size_t stage, int inverse);
void soxr_dd_scalar_plan_destroy(soxr_dd_scalar_plan * plan);
int soxr_dd_fft_planned(soxr_dd_complex * a, size_t n, int inverse,
                         soxr_dd_scalar_plan const * plan);
/* Shared only within one resampler; all plans are immutable after creation. */
#endif
