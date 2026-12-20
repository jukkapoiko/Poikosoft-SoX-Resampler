# Poikosoft SoX Resampler v14.1

**A precision-focused, SIMD-optimized implementation of the SoX Resampler Library (libsoxr) for high-quality PCM sample-rate conversion.**

Developed and maintained by [Poikosoft](https://www.poikosoft.com), with substantial enhancements by Jukka Poikolainen. This project is based on the original open-source SoX Resampler, not a resampler written from scratch.

## Overview

The library provides fixed-ratio, single-threaded PCM sample-rate conversion using the established SoX multistage architecture. It supports interleaved and planar buffers with 16-bit and 32-bit integer samples and IEEE Float32 and Float64 samples. Linear-phase operation is the supported configuration of this modified release.

Three internal processing engines are available:

| Engine | Internal processing |
|---|---|
| Fast Float32 | Single-precision floating point, selected automatically for filter targets up to 20 bits unless double precision is requested |
| Fast Float64 | Double-precision floating point with high-precision filter design |
| EXTREME | Double-double filter coefficients, FIR and FFT signal processing |

The selectable 16-, 20-, 24-, 28-, 32-, 40-, 56- and 64-bit filter-rejection **design targets** are not floating-point word lengths or a guarantee of corresponding output signal-to-noise ratio. The recommended Fast profile constant, `SOXR_BITS`, selects a 56-bit filter target.

## What's new in v14.1

- Reworked SIMD polyphase FIR and half-band decimation kernels with padded coefficient layouts.
- Faster PFFFT processing with reduced intermediate copying and a cache-conscious Fast64 DFT-size selection.
- Redesigned EXTREME double-double FFT and FIR kernels, with independent scalar, SSE2, AVX and AVX2+FMA3 backends.
- SIMD-accelerated double-double filter design and sample-format conversion.
- Higher-precision Fast filter design: cutoff and transition-width calculations in double-double arithmetic and Fast64 DFT filter spectra calculated before rounding to Float64.
- Improved high-precision sample-clock step calculation using the original input and output rates.
- Burg lattice LPC with tapered boundary extrapolation, SIMD-assisted recurrence updates, preallocated workspace, and exact-period padding where feasible.
- Direction-specific passband selection and simplified quality recipes.

The changes affect both performance and numerical behavior. v14.1 is not intended to produce bit-identical output to v14.

## Filter quality and migration from v14

Use `SOXR_STEEP_99` or `SOXR_STEEP_997` for the nominal 99% and 99.7% profiles. Without either flag, the normal profile is selected. These are nominal bandwidth settings; actual `passband_end` is calculated from filter attenuation and conversion direction. Set `SOXR_UPSAMPLE` in the **flags** argument to `soxr_quality_spec()` for upsampling; it selects the wider upsampling passband. It is not inferred automatically by the quality-spec constructor.

The old Quick, Low and Medium recipes are no longer supported; the default quality of both `soxr_create()` and `soxr_oneshot()` is `SOXR_HQ` (20-bit target). The intermediate steepness recipes and legacy libsamplerate-style recipe constants have been removed.

For a 56-bit Fast64 or 64-bit EXTREME conversion, explicitly select the desired steepness. For example, 96 kHz to 44.1 kHz stereo:

```c
#include "soxr.h"

soxr_error_t error = 0;
soxr_io_spec_t io = soxr_io_spec(SOXR_FLOAT64_I, SOXR_FLOAT64_I);
soxr_quality_spec_t quality = soxr_quality_spec(
    SOXR_64_BITQ | SOXR_STEEP_997, SOXR_EXTREME);

soxr_t resampler = soxr_create(
    96000.0, 44100.0, 2, &error, &io, &quality, 0);

if (!resampler) {
    /* Handle the error string returned in error. */
}

/* Process audio with soxr_process(), then flush with NULL input. */
/* Release resources with soxr_delete(resampler). */
```

For the corresponding Fast64 processing mode, use `SOXR_56_BITQ | SOXR_STEEP_997` with flags set to 0. For an upsampling conversion, include `SOXR_UPSAMPLE` in flags along with any engine selection.

Honor both `idone` and `odone` when streaming; a call may consume part of its input or produce buffered output. Flush using `in == NULL` and drain all remaining output. See [soxr.h](soxr.h) for the API.

Automatic LPC boundary extrapolation is enabled by `SOXR_AUTO_LPC_EXTRAPOLATION` in [soxr-config.h](soxr-config.h) for fixed-rate interleaved floating-point input and output. Burg LPC is enabled by `SOXR_LPC_BURG`. With this feature active, application-supplied input callbacks and changing the conversion ratio are not supported.

## Building

This source package includes a CMake project targeting x86/x86-64 SIMD-capable toolchains. For example, build the shared library:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON
cmake --build build --config Release
```

Set `BUILD_SHARED_LIBS=OFF` for a static library. The source also supports integration in an existing Visual Studio project using the translation units and per-source instruction-set options in [CMakeLists.txt](CMakeLists.txt).

The Fast and EXTREME SIMD selectors are independent. CMake configuration options `SOXR_USE_SIMD` and `SOXR_EXTREME_USE_SIMD` accept `AUTO` (default), `DISABLE`, `SSE2`, `AVX` or `AVX2`. Forced instruction sets require CPU and OS support; AVX2 requires FMA3. Automatic dispatch selects a supported backend at initialization. Scalar Ooura FFTs are used for Fast engines when their explicit SIMD path is disabled; Fast SIMD FFTs use PFFFT.

Compile baseline units without global AVX/AVX2 requirements. Keep ISA-specific compiler options confined to the corresponding backend sources. Use strict floating-point arithmetic; fast-math and reassociation break double-double calculations. See CMakeLists.txt for configuration of strict evaluation and MSVC floating-point options.

This package provides the resampling library, not the full original SoX distribution or an audio file encoder/decoder.

**Versioning:** v14.1 is the Poikosoft release designation. The inherited `soxr_version()` API and `SOXR_THIS_VERSION` macros retain upstream libsoxr 0.1.3.

## Original project and acknowledgements

**Original:** [SoX Resampler Library](https://github.com/chirlu/soxr), copyright © 2007–2018 robs@users.sourceforge.net and other upstream contributors.

**Poikosoft modifications:** © 2026 Jukka Poikolainen / [Poikosoft](https://www.poikosoft.com).

The source contains third-party components with their own preserved notices, including PFFFT (Julien Pommier / FFTPACK lineage), Ooura FFT (Takuya Ooura), and LPC-derived material credited to lvqcl. Consult the license and copyright notices in the individual source files.

## License

The SoX Resampler-derived library and Poikosoft modifications are distributed under the **GNU Lesser General Public License, version 2.1 or (at your option) any later version** (LGPL-2.1-or-later). See [LICENSE](LICENSE). Existing third-party copyright and permission notices remain applicable to their respective files.

This is an independently maintained Poikosoft project, not an official release of the upstream SoX Resampler.
