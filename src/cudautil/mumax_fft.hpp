#pragma once

#ifndef MUMAXPLUS_METAX
#include <cufft.h>
#else
#include <mc_runtime.h>
#include <mcComplex.h>
#if __has_include(<mcfft/mcfft.h>)
#include <mcfft/mcfft.h>
#else
#include <mcfft.h>
#endif

// Use the FFT library's own element types for the convolution buffers.
using cuComplex = mcfftComplex;
using cuDoubleComplex = mcfftDoubleComplex;
#define cuCaddf mcCaddf
#define cuCmulf mcCmulf
#define cuCadd mcCadd
#define cuCmul mcCmul

using cufftHandle = mcfftHandle;
using cufftType = mcfftType;
using cufftResult = mcfftResult;
constexpr auto CUFFT_SUCCESS = MCFFT_SUCCESS;
constexpr auto CUFFT_R2C = MCFFT_R2C;
constexpr auto CUFFT_C2R = MCFFT_C2R;
constexpr auto CUFFT_D2Z = MCFFT_D2Z;
constexpr auto CUFFT_Z2D = MCFFT_Z2D;

#define cufftPlan3d mcfftPlan3d
#define cufftPlanMany mcfftPlanMany
#define cufftSetStream mcfftSetStream
#define cufftDestroy mcfftDestroy
#define cufftExecR2C mcfftExecR2C
#define cufftExecC2R mcfftExecC2R
#define cufftExecD2Z mcfftExecD2Z
#define cufftExecZ2D mcfftExecZ2D
#endif
