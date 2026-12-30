// Small device test of the same point functions and launch path as MuMax+.
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>
#include "cudalaunch.hpp"
#include "spinops.hpp"

#ifdef MUMAXPLUS_METAX
constexpr const char* backend = "METAX";
#else
constexpr const char* backend = "CUDA";
#endif

// m = (cos(phi), sin(phi), 0) in a z-directed field. Two unequal sublattice
// moments, with m2 either opposed to m or along z. Include a tail block.
template <class T> struct Vec { T x, y, z; };
template <class T> struct Pair { Vec<T> torque, neel; };

template <class T>
__global__ void spinProbe(const Vec<T>* m, Pair<T>* result, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const Vec<T> z{0, 0, 1};
  Vec<T> m2 = (i % 2 == 0) ? Vec<T>{-m[i].x, -m[i].y, 0} : z;
  result[i].torque = spinops::llgTorque(m[i], z, T(0.05), T(2));
  result[i].neel = spinops::neelVector(m[i], m2, T(3), T(1));
}

template <class T>
bool verify() {
  const int n = 100003;
  const int capacity = ((n + BLOCKDIM - 1) / BLOCKDIM) * BLOCKDIM;
  std::vector<Vec<T>> input(n);
  std::vector<Pair<T>> output(capacity, Pair<T>{{7,7,7}, {7,7,7}});
  for (int i = 0; i < n; ++i) {
    const double phase = i * 0.0123;
    input[i] = Vec<T>{T(std::cos(phase)), T(std::sin(phase)), T(0)};
  }
  Vec<T>* m = nullptr;
  Pair<T>* result = nullptr;
  checkCudaError(cudaMalloc(reinterpret_cast<void**>(&m), input.size()*sizeof(Vec<T>)));
  checkCudaError(cudaMalloc(reinterpret_cast<void**>(&result), output.size()*sizeof(Pair<T>)));
  checkCudaError(cudaMemcpyAsync(m, input.data(), input.size()*sizeof(Vec<T>),
                                cudaMemcpyHostToDevice, getCudaStream()));
  checkCudaError(cudaMemcpyAsync(result, output.data(), output.size()*sizeof(Pair<T>),
                                cudaMemcpyHostToDevice, getCudaStream()));
  cudaLaunch(n, spinProbe<T>, static_cast<const Vec<T>*>(m), result, n);
  checkCudaError(cudaMemcpyAsync(output.data(), result, output.size()*sizeof(Pair<T>),
                                cudaMemcpyDeviceToHost, getCudaStream()));
  checkCudaError(cudaStreamSynchronize(getCudaStream()));
  checkCudaError(cudaFree(result));
  checkCudaError(cudaFree(m));

  // Independent analytic reference in double precision. Verify every component
  // and all six guard values in unused slots, including NaN/Inf rejection.
  double maxerr = 0;
  const double scale = 2.0 / (1.0 + 0.05*0.05);
  for (int i=0; i<capacity; ++i) {
    const auto& t = output[i].torque;
    const auto& l = output[i].neel;
    double got[6] = {double(t.x),double(t.y),double(t.z),double(l.x),double(l.y),double(l.z)};
    double expected[6] = {7,7,7,7,7,7};
    if (i < n) {
      const double x = input[i].x, y = input[i].y;
      const double weight = i % 2 == 0 ? 1.0 : 0.75;
      expected[0] = -scale*y;
      expected[1] = scale*x;
      expected[2] = scale*0.05*(x*x + y*y);
      expected[3] = weight*x;
      expected[4] = weight*y;
      expected[5] = i % 2 == 0 ? 0 : -0.25;
    }
    for (int j=0; j<6; ++j) {
      const double err = std::abs(got[j]-expected[j]);
      if (!std::isfinite(err) || err > (i<n ? 16*std::numeric_limits<T>::epsilon() : 0)) {
        std::fprintf(stderr, "FAIL %s fp%zu index=%d component=%d got=%.17g expected=%.17g\n",
                     backend, 8*sizeof(T), i, j, got[j], expected[j]);
        return false;
      }
      if (err > maxerr) maxerr = err;
    }
  }
  std::printf("PASS %s fp%zu N=%d guard=%d max_abs=%.5g\n",
              backend, 8*sizeof(T), n, capacity-n, maxerr);
  return true;
}

int main() {
  return verify<float>() && verify<double>() ? 0 : 1;
}
