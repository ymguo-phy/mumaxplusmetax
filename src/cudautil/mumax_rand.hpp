#pragma once

#include <stdexcept>
#include <string>

#ifndef MUMAXPLUS_METAX
#include <curand.h>
#else
#include <mc_runtime.h>
#if __has_include(<mcrand/mcrand.h>)
#include <mcrand/mcrand.h>
#else
#include <mcrand.h>
#endif

using curandGenerator_t = mcrandGenerator_t;
using curandStatus_t = mcrandStatus_t;
constexpr auto CURAND_STATUS_SUCCESS = MCRAND_STATUS_SUCCESS;
constexpr auto CURAND_RNG_PSEUDO_DEFAULT = MCRAND_RNG_PSEUDO_DEFAULT;

#define curandCreateGenerator mcrandCreateGenerator
#define curandDestroyGenerator mcrandDestroyGenerator
#define curandSetStream mcrandSetStream
#define curandSetPseudoRandomGeneratorSeed mcrandSetPseudoRandomGeneratorSeed
#define curandGenerateNormal mcrandGenerateNormal
#define curandGenerateNormalDouble mcrandGenerateNormalDouble
#endif

inline void checkRandResult(curandStatus_t status) {
  if (status != CURAND_STATUS_SUCCESS)
    throw std::runtime_error("GPU random generator failed, status " +
                             std::to_string(static_cast<int>(status)));
}
