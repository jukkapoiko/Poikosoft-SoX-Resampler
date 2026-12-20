# SoXR-Poikosoft | Enhanced SoX Resampler Library
# Poikosoft build integration (c) 2026 Jukka Poikolainen / Poikosoft
# https://www.poikosoft.com
# Module: Build configuration for scalar Ooura, SIMD PFFFT Fast and DD Extreme.
# Keep architecture-specific SIMD compilation flags local to backend files.
# The original source files and their license notices remain intact.

cmake_minimum_required(VERSION 3.18)
project(soxr LANGUAGES C)
option(BUILD_SHARED_LIBS "Shared library" ON)

# ---------------------------------------------------------------------------
# Build options.  Every option defaults to AUTO: nothing is defined, the defaults
# of soxr-config.h apply (runtime CPUID dispatch) and the result is identical to a
# build made without these options.
#
#   SOXR_USE_SIMD          -> USE_SIMD          Fast Float32/Float64 backend
#   SOXR_EXTREME_USE_SIMD  -> EXTREME_USE_SIMD  Extreme double-double backend
#                             AUTO | DISABLE | SSE2 | AVX | AVX2
#   SOXR_STRICT_FP_EVAL    -> SOXR_STRICT_FP_EVAL
#                             AUTO | ON | OFF
#
# A forced SSE2/AVX/AVX2 mode makes soxr_create() fail on a CPU that lacks that
# instruction set (AVX2 requires FMA3); use AUTO for binaries that must run on
# unknown CPUs.
#
# SOXR_STRICT_FP_EVAL controls the AVX2/FMA3 double-double filter-design generator
# (filter-dd-avx2.c; used by soxr_create() only, never per sample).  It replays the
# scalar design loops lane by lane and is bit-identical to them only if scalar
# arithmetic is strict IEEE binary64.
#   AUTO  soxr-config.h decides from FLT_EVAL_METHOD (x87 excess precision =>
#         the generator is compiled out).
#   OFF   always the scalar loops: slower soxr_create(), same coefficients on a
#         strict build.
#   ON    force the generator; on an x87 build the filter coefficients then depend
#         on the CPU (a warning is issued).
# ---------------------------------------------------------------------------
set(SOXR_USE_SIMD "AUTO" CACHE STRING "Fast engine SIMD backend: AUTO, DISABLE, SSE2, AVX or AVX2")
set(SOXR_EXTREME_USE_SIMD "AUTO" CACHE STRING "Extreme engine SIMD backend: AUTO, DISABLE, SSE2, AVX or AVX2")
set(SOXR_STRICT_FP_EVAL "AUTO" CACHE STRING "AVX2/FMA3 double-double filter-design generator: AUTO, ON or OFF")
set_property(CACHE SOXR_USE_SIMD PROPERTY STRINGS AUTO DISABLE SSE2 AVX AVX2)
set_property(CACHE SOXR_EXTREME_USE_SIMD PROPERTY STRINGS AUTO DISABLE SSE2 AVX AVX2)
set_property(CACHE SOXR_STRICT_FP_EVAL PROPERTY STRINGS AUTO ON OFF)

# SOXR_MSVC_FP_MODE (MSVC-style compilers: cl.exe, clang-cl, Intel oneAPI icx): STRICT
# (default) compiles with /fp:strict, PRECISE with /fp:precise; PRECISE needs a 64-bit build.
# What the library needs: no x87 excess precision (x64 computes in SSE2) and no
# reassociation.  /fp:precise does not reassociate; /fp:fast does and breaks the
# double-double arithmetic.  FMA contraction is not a problem in practice: with GCC 13 and
# clang 18, -ffp-contract=fast left the double-double units' object code, the design
# coefficients and the Extreme output unchanged.
# data-io.c enables fenv_access itself for the scalar converters that read the
# floating-point status flags (/fp:strict implies fenv_access, /fp:precise does not).
set(SOXR_MSVC_FP_MODE "STRICT" CACHE STRING "MSVC-style floating-point model: STRICT (/fp:strict) or PRECISE (/fp:precise, x64 only)")
set_property(CACHE SOXR_MSVC_FP_MODE PROPERTY STRINGS STRICT PRECISE)

set(SRC
  burg-lpc-sse2.c burg-lpc-avx.c burg-lpc-avx2.c
  soxr.c data-io.c data-io-sse2.c data-io-avx.c data-io-avx2.c dbesi0.c filter.c filter-dd-avx2.c cr.c cr32.c cr64.c cr64e.c fir-pack.c fir-sse2.c fir-avx.c fir-avx2.c half-sse2.c half-avx.c half-avx2.c soxr-dd-fft.c
  ddx-plan.c ddx-scalar.c ddx-sse2.c ddx-avx.c ddx-avx2.c
  fft4g32.c fft4g64.c pffft-runtime.c
  pffft-sse-f32.c pffft-sse2-f64.c pffft-avx-f32.c pffft-avx-f64.c
  pffft-avx2-f32.c pffft-avx2-f64.c)
add_library(soxr ${SRC})
target_compile_definitions(soxr PRIVATE SOXR_LIB=1)
target_include_directories(soxr PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(soxr PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED YES)

# Options -> compile definitions (AUTO defines nothing).
string(TOUPPER "${SOXR_USE_SIMD}" _soxr_simd)
string(TOUPPER "${SOXR_EXTREME_USE_SIMD}" _soxr_xsimd)
string(TOUPPER "${SOXR_STRICT_FP_EVAL}" _soxr_strict)
if(_soxr_strict MATCHES "^(1|TRUE|YES)$")
  set(_soxr_strict ON)
elseif(_soxr_strict MATCHES "^(0|FALSE|NO)$")
  set(_soxr_strict OFF)
endif()
if(NOT _soxr_simd MATCHES "^(AUTO|DISABLE|SSE2|AVX|AVX2)$")
  message(FATAL_ERROR "SOXR_USE_SIMD must be AUTO, DISABLE, SSE2, AVX or AVX2 (got '${SOXR_USE_SIMD}')")
endif()
if(NOT _soxr_xsimd MATCHES "^(AUTO|DISABLE|SSE2|AVX|AVX2)$")
  message(FATAL_ERROR "SOXR_EXTREME_USE_SIMD must be AUTO, DISABLE, SSE2, AVX or AVX2 (got '${SOXR_EXTREME_USE_SIMD}')")
endif()
if(NOT _soxr_strict MATCHES "^(AUTO|ON|OFF)$")
  message(FATAL_ERROR "SOXR_STRICT_FP_EVAL must be AUTO, ON or OFF (got '${SOXR_STRICT_FP_EVAL}')")
endif()
if(NOT _soxr_simd STREQUAL "AUTO")
  target_compile_definitions(soxr PRIVATE USE_SIMD=SIMD_${_soxr_simd})
endif()
if(NOT _soxr_xsimd STREQUAL "AUTO")
  target_compile_definitions(soxr PRIVATE EXTREME_USE_SIMD=EXTREME_SIMD_${_soxr_xsimd})
endif()
if(_soxr_strict STREQUAL "ON")
  include(CheckCSourceCompiles)
  unset(SOXR_FP_EVAL_IS_STRICT CACHE)  # depends on CMAKE_C_FLAGS: evaluate on every configure
  check_c_source_compiles("
    #include <float.h>
    #if defined(FLT_EVAL_METHOD) && (FLT_EVAL_METHOD != 0)
    #error x87 excess precision
    #endif
    int main(void) { return 0; }" SOXR_FP_EVAL_IS_STRICT)
  if(NOT SOXR_FP_EVAL_IS_STRICT)
    message(WARNING "SOXR_STRICT_FP_EVAL=ON, but this compiler/flag combination evaluates "
      "floating point with excess precision (FLT_EVAL_METHOD != 0, x87).  The AVX2 double-double "
      "filter design would then not reproduce the scalar one, and the filter coefficients would "
      "depend on the CPU.  Use SSE2 math (x86-64, or -msse2 -mfpmath=sse on 32-bit x86) or set "
      "SOXR_STRICT_FP_EVAL=AUTO or OFF.")
  endif()
  target_compile_definitions(soxr PRIVATE SOXR_STRICT_FP_EVAL=1)
elseif(_soxr_strict STREQUAL "OFF")
  target_compile_definitions(soxr PRIVATE SOXR_STRICT_FP_EVAL=0)
endif()
message(STATUS "soxr: SOXR_USE_SIMD=${_soxr_simd} SOXR_EXTREME_USE_SIMD=${_soxr_xsimd} SOXR_STRICT_FP_EVAL=${_soxr_strict}")

# Strict floating-point evaluation.  soxr-dd.h (double-double: two-sum, FMA
# two-product, Newton division and square root) is correct only when every
# intermediate is rounded to binary64, and the AVX2 design generator must reproduce
# the scalar loops bit for bit.  Hence no fast-math / reassociation (this is the real
# hazard: it destroys the double-double low parts) and, as a free extra safeguard, no FMA
# contraction (GCC's default in GNU C mode is -ffp-contract=fast; with GCC 13 and clang 18
# contraction measured harmless here, but switching it off costs nothing).  Target compile
# options follow CMAKE_C_FLAGS on the compile line, so these also win over a
# -ffast-math or -ffp-contract=fast given there.  Do not pass -march=native or -mavx*:
# the baseline units must stay baseline x86-64.  x87 excess precision is not a flag
# question: use SSE2 math (default on x86-64; -msse2 -mfpmath=sse on 32-bit x86);
# soxr-config.h detects it through FLT_EVAL_METHOD.  MSVC-style compilers: /fp:strict, or
# /fp:precise with SOXR_MSVC_FP_MODE=PRECISE (64-bit builds only; see the comment at the option).
# Never /fp:fast (reassociation); clang 18 even refuses to compile data-io.c with -ffast-math.
if(MSVC)
  if(CMAKE_SIZEOF_VOID_P EQUAL 4)
    set_source_files_properties(fir-sse2.c half-sse2.c pffft-sse2-f64.c PROPERTIES COMPILE_OPTIONS "/arch:SSE2")
  endif()
  string(TOUPPER "${SOXR_MSVC_FP_MODE}" _soxr_msvc_fp)
  if(_soxr_msvc_fp STREQUAL "STRICT")
    target_compile_options(soxr PRIVATE /fp:strict)
  elseif(_soxr_msvc_fp STREQUAL "PRECISE")
    if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
      message(FATAL_ERROR "SOXR_MSVC_FP_MODE=PRECISE requires a 64-bit (x64) build (32-bit x86 may evaluate with x87 excess precision); use STRICT")
    endif()
    if(NOT CMAKE_C_COMPILER_ID STREQUAL "MSVC")
      message(WARNING "SOXR_MSVC_FP_MODE=PRECISE with ${CMAKE_C_COMPILER_ID} (clang-cl / Intel oneAPI icx): /fp:precise does "
        "not reassociate, but it does not switch FMA contraction off here (the default is 'on' or 'fast'; /fp:strict "
        "switches it off).  Contraction left the library's coefficients unchanged in tests with GCC 13 and clang 18, but "
        "this compiler is not verified.")
    elseif(MSVC_VERSION LESS 1930)
      message(WARNING "SOXR_MSVC_FP_MODE=PRECISE with Visual Studio before 2022 17.0 (MSVC_VERSION ${MSVC_VERSION}): "
        "/fp:precise may generate vector FMA contractions there (Microsoft).  They left the library's coefficients "
        "unchanged in tests with GCC 13 and clang 18, but this compiler is not verified.")
    endif()
    target_compile_options(soxr PRIVATE /fp:precise)
  else()
    message(FATAL_ERROR "SOXR_MSVC_FP_MODE must be STRICT or PRECISE (got '${SOXR_MSVC_FP_MODE}')")
  endif()
  message(STATUS "soxr: SOXR_MSVC_FP_MODE=${_soxr_msvc_fp}")
else()
  if(CMAKE_SIZEOF_VOID_P EQUAL 4 AND CMAKE_SYSTEM_PROCESSOR MATCHES "i[3-6]86|x86")
    set_source_files_properties(fir-sse2.c half-sse2.c pffft-sse2-f64.c PROPERTIES COMPILE_OPTIONS "-msse2")
  endif()
  target_compile_options(soxr PRIVATE -fno-fast-math -ffp-contract=off)
  target_link_libraries(soxr PRIVATE m)
endif()
# GCC's intrinsics require per-file ISA flags (Clang/oneAPI use source targets).
if(CMAKE_C_COMPILER_ID STREQUAL "GNU")
  set_source_files_properties(pffft-avx-f32.c pffft-avx-f64.c PROPERTIES COMPILE_OPTIONS "-mavx")
  set_source_files_properties(pffft-avx2-f32.c pffft-avx2-f64.c PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
endif()

# MSVC requires an explicit ISA option for each PFFFT translation unit.
# Keep AVX/AVX2 instructions out of the baseline/scalar source files.
if(MSVC)
  set_source_files_properties(pffft-avx-f32.c pffft-avx-f64.c PROPERTIES COMPILE_OPTIONS "/arch:AVX")
  set_source_files_properties(pffft-avx2-f32.c pffft-avx2-f64.c PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
endif()

# Polyphase FIR kernels: one translation unit per instruction set, so the
# compiler can never leak a newer instruction into an older path.
# fir-sse2.c is baseline x86-64; fir-avx.c is AVX without FMA/AVX2;
# fir-avx2.c is the only FIR unit that may use AVX2 and FMA3.
if(MSVC)
  set_source_files_properties(fir-avx2.c PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  set_source_files_properties(fir-avx.c PROPERTIES COMPILE_OPTIONS "/arch:AVX")
elseif(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
  set_source_files_properties(fir-avx2.c PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
  set_source_files_properties(fir-avx.c PROPERTIES COMPILE_OPTIONS "-mavx;-mno-fma")
endif()

# Half-band decimation kernels (half-*.c): same one-unit-per-ISA rule as the
# FIR kernels.  half-sse2.c is baseline x86-64; half-avx.c is AVX without
# FMA/AVX2; half-avx2.c is the only half-band unit that may use AVX2 and FMA3.
if(MSVC)
  set_source_files_properties(half-avx.c PROPERTIES COMPILE_OPTIONS "/arch:AVX")
  set_source_files_properties(half-avx2.c PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
elseif(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
  set_source_files_properties(half-sse2.c PROPERTIES COMPILE_OPTIONS "-msse2")
  set_source_files_properties(half-avx.c PROPERTIES COMPILE_OPTIONS "-mavx;-mno-avx2;-mno-fma")
  set_source_files_properties(half-avx2.c PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
endif()

# Extreme DFT kernels (ddx-*.c): one translation unit per instruction set.
# ddx-scalar.c / ddx-plan.c are baseline; ddx-sse2.c is SSE2; ddx-avx.c is AVX
# without FMA/AVX2; ddx-avx2.c is the only unit that may use AVX2 and FMA3.
if(MSVC)
  set_source_files_properties(ddx-avx.c PROPERTIES COMPILE_OPTIONS "/arch:AVX")
  set_source_files_properties(ddx-avx2.c PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
elseif(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
  set_source_files_properties(ddx-sse2.c PROPERTIES COMPILE_OPTIONS "-msse2")
  set_source_files_properties(ddx-avx.c PROPERTIES COMPILE_OPTIONS "-mavx;-mno-avx2;-mno-fma")
  set_source_files_properties(ddx-avx2.c PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
endif()

# AVX2/FMA3 double-double filter-coefficient generator (runtime-dispatched from
# filter.c when USE_SIMD / EXTREME_USE_SIMD allow it; bit-identical to the scalar
# design loops).  Never a baseline requirement.
if(MSVC)
  set_source_files_properties(filter-dd-avx2.c PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
elseif(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
  set_source_files_properties(filter-dd-avx2.c PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
endif()

# Sample-format converters (data-io-*.c): one translation unit per instruction set.
# data-io-sse2.c is baseline x86-64; data-io-avx.c is AVX without FMA/AVX2;
# data-io-avx2.c is the only converter unit that may use AVX2 and FMA3.
if(MSVC)
  set_source_files_properties(data-io-avx.c PROPERTIES COMPILE_OPTIONS "/arch:AVX")
  set_source_files_properties(data-io-avx2.c PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
elseif(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
  set_source_files_properties(data-io-sse2.c PROPERTIES COMPILE_OPTIONS "-msse2")
  set_source_files_properties(data-io-avx.c PROPERTIES COMPILE_OPTIONS "-mavx;-mno-avx2;-mno-fma")
  set_source_files_properties(data-io-avx2.c PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
endif()

# Burg LPC SIMD kernels: separate compilation units, never enable AVX for
# soxr.c or the scalar backend. No FMA contraction is allowed for bit identity.
if(MSVC)
  if(CMAKE_SIZEOF_VOID_P EQUAL 4)
    set_source_files_properties(burg-lpc-sse2.c PROPERTIES COMPILE_OPTIONS "/arch:SSE2")
  endif()
  set_source_files_properties(burg-lpc-avx.c PROPERTIES COMPILE_OPTIONS "/arch:AVX")
  set_source_files_properties(burg-lpc-avx2.c PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
else()
  set_source_files_properties(burg-lpc-sse2.c PROPERTIES COMPILE_OPTIONS "-msse2;-ffp-contract=off")
  set_source_files_properties(burg-lpc-avx.c PROPERTIES COMPILE_OPTIONS "-mavx;-ffp-contract=off")
  set_source_files_properties(burg-lpc-avx2.c PROPERTIES COMPILE_OPTIONS "-mavx2;-ffp-contract=off")
endif()
