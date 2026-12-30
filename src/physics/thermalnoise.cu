#include "mumax_rand.hpp"

#include "constants.hpp"
#include "cudalaunch.hpp"
#include "ferromagnet.hpp"
#include "field.hpp"
#include "gpubuffer.hpp"
#include "parameter.hpp"
#include "thermalnoise.hpp"
#include "world.hpp"

#if FP_PRECISION == SINGLE
const auto& generateRandNormal = curandGenerateNormal;
#elif FP_PRECISION == DOUBLE
const auto& generateRandNormal = curandGenerateNormalDouble;
#endif

bool thermalNoiseAssuredZero(const Ferromagnet* magnet) {
  return magnet->temperature.assuredZero();
}

__global__ void k_thermalNoise(CuField noiseField,
                               const CuParameter msat,
                               const CuParameter alpha,
                               const CuParameter gamma,
                               const CuParameter temperature,
                               real preFactor) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;

  if (!noiseField.cellInGrid(idx))
    return;

  // The output buffer already contains raw normal samples in every cell.
  if (!noiseField.cellInGeometry(idx) || msat.valueAt(idx) == 0) {
    noiseField.setVectorInCell(idx, real3{0, 0, 0});
    return;
  }

  real Ms = msat.valueAt(idx);
  real T = temperature.valueAt(idx);
  real a = alpha.valueAt(idx);
  real g = gamma.valueAt(idx);

  real3 noise = noiseField.vectorAt(idx);
  noise *= sqrt(preFactor * g * a * T / ((1 + a * a) * Ms));
  noiseField.setVectorInCell(idx, noise);
}

Field evalThermalNoise(const Ferromagnet* magnet) {
  Field noise(magnet->system(), 3);

  if (thermalNoiseAssuredZero(magnet)) {
    noise.makeZero();
    return noise;
  }

  int N = noise.grid().ncells();
  real mean = 0.0;
  real stddev = 1.0;

  // Normal generation needs an even number of samples.
  if (N % 2) {
    GpuBuffer<real> tmp(N + 1);
    for (int c = 0; c < 3; c++) {
      checkRandResult(generateRandNormal(magnet->randomGenerator, tmp.get(), N + 1,
                                         mean, stddev));
      checkCudaError(cudaMemcpyAsync(noise.device_ptr(c), tmp.get(), N * sizeof(real),
                                     cudaMemcpyDeviceToDevice, getCudaStream()));
    }
  } else {
    for (int c = 0; c < 3; c++)
      checkRandResult(generateRandNormal(magnet->randomGenerator, noise.device_ptr(c),
                                         N, mean, stddev));
  }

  auto msat = magnet->msat.cu();
  auto alpha = magnet->alpha.cu();
  auto gamma = magnet->gamma.cu();
  auto temp = magnet->temperature.cu();
  real cellVolume = magnet->world()->cellVolume();
  real preFactor = 2 * KB / cellVolume;
  cudaLaunch(N, k_thermalNoise, noise.cu(), msat, alpha, gamma, temp, preFactor);
  return noise;
}

FM_FieldQuantity thermalNoiseQuantity(const Ferromagnet* magnet) {
  return FM_FieldQuantity(magnet, evalThermalNoise, 3, "thermalNoise", "");
}
