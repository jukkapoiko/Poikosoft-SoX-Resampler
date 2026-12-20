/* SoX Resampler Library      Copyright (c) 2007-13 robs@users.sourceforge.net
 * Licence for this file: LGPL v2.1                  See LICENCE for details. */

/*
 * SoXR-Poikosoft | Enhanced SoX Resampler Library
 *
 * Poikosoft integration and enhancements Copyright (c) 2026
 * Jukka Poikolainen / Poikosoft | https://www.poikosoft.com
 *
 * Module: Audio I/O declarations
 * Features:
 *  - Internal input/output conversion interfaces.
 *
 * Original third-party copyrights and license terms are preserved.
 */



#if !defined soxr_data_io_included
#define soxr_data_io_included

#include "soxr.h"

void _soxr_deinterleave(
    double * *dest,
    soxr_datatype_t data_type,
    void const * *src0,
    size_t n,
    unsigned ch);

void _soxr_deinterleave_f(
    float * *dest,
    soxr_datatype_t data_type,
    void const * *src0,
    size_t n,
    unsigned ch);

size_t /* clips */ _soxr_interleave(
    soxr_datatype_t data_type,
    void * *dest,
    double const * const * src,
    size_t n,
    unsigned ch,
    unsigned long * seed);

size_t /* clips */ _soxr_interleave_f(
    soxr_datatype_t data_type,
    void * *dest,
    float const * const * src,
    size_t n,
    unsigned ch,
    unsigned long * seed);


/* Per-instruction-set (de)interleave / sample-format converters.  The tables are
 * indexed by the internal sample type: [0] = float (Fast32), [1] = double (Fast64
 * and Extreme).  `generic' is the portable C code above; the others are built in
 * their own translation units with the matching instruction-set flags
 * (data-io-sse2.c, data-io-avx.c, data-io-avx2.c). */
typedef void (*soxr_deinterleave_fn)(void * * dest, soxr_datatype_t data_type,
    void const * * src0, size_t n, unsigned ch);
typedef size_t (*soxr_interleave_fn)(soxr_datatype_t data_type, void * * dest,
    void const * const * src, size_t n, unsigned ch, unsigned long * seed);
typedef struct soxr_io_ops {
  soxr_deinterleave_fn deinterleave[2];
  soxr_interleave_fn interleave[2];
} soxr_io_ops_t;

extern soxr_io_ops_t const soxr_io_generic, soxr_io_sse2, soxr_io_avx, soxr_io_avx2;

/* `mode' is a USE_SIMD / EXTREME_USE_SIMD value (the two enums share their values).
 * Never fails: an unsupported forced mode yields the generic code (the engine
 * reports the error itself). */
soxr_io_ops_t const * soxr_io_select(int mode);

#endif
