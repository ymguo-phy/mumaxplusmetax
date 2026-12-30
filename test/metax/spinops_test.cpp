// g++ -std=c++17 -O2 test/metax/spinops_test.cpp -o spinops_test
#include "../../src/physics/spinops.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>

namespace {

template <typename T>
struct Vec {
  T x, y, z;
};

using Wide = long double;

template <typename T>
void check(const char* label, Wide value, Wide expected, Wide scale = 1) {
  const Wide tol = 32 * std::numeric_limits<T>::epsilon() * scale;
  if (!std::isfinite(value) || !std::isfinite(expected) || !std::isfinite(tol) ||
      std::abs(value - expected) > tol) {
    std::cerr.precision(20);
    std::cerr << label << " (" << sizeof(T) * 8 << " bit) got " << value
              << ", expected " << expected << ", tolerance " << tol << '\n';
    std::exit(EXIT_FAILURE);
  }
}

template <typename T>
void checkVec(const char* label, Vec<T> value, Vec<Wide> expected) {
  check<T>(label, value.x, expected.x);
  check<T>(label, value.y, expected.y);
  check<T>(label, value.z, expected.z);
}

template <typename T>
void checkAxes() {
  using V = Vec<T>;
  const V axes[] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  for (int i = 0; i < 3; ++i) {
    const V m = axes[i], h = axes[(i + 1) % 3], k = axes[(i + 2) % 3];
    const V neg{-m.x, -m.y, -m.z};
    checkVec("parallel", spinops::llgTorque(m, m, T(0.2), T(3)), {0, 0, 0});
    checkVec("antiparallel", spinops::llgTorque(m, neg, T(0.2), T(3)), {0, 0, 0});
    checkVec("precession", spinops::llgTorque(m, h, T(0), T(3)),
             {-3 * k.x, -3 * k.y, -3 * k.z});
    // alpha = 1/2, gamma = 5 gives +2 along h and -4 along m cross h.
    checkVec("damping", spinops::llgTorque(m, h, T(0.5), T(5)),
             {2 * h.x - 4 * k.x, 2 * h.y - 4 * k.y, 2 * h.z - 4 * k.z});
    checkVec("compensated AFM", spinops::neelVector(m, neg, T(7), T(7)),
             {m.x, m.y, m.z});
    checkVec("equal parallel", spinops::neelVector(m, m, T(7), T(7)), {0, 0, 0});
    checkVec("one zero weight", spinops::neelVector(m, h, T(0), T(7)),
             {-h.x, -h.y, -h.z});
    checkVec("unequal weights", spinops::neelVector(m, h, T(3), T(1)),
             {(3 * m.x - h.x) / 4, (3 * m.y - h.y) / 4, (3 * m.z - h.z) / 4});
  }
}

template <typename T>
void checkBatch() {
  std::mt19937 rng(42);
  std::uniform_real_distribution<T> sample(-1, 1);
  // An odd batch exercises non-axis-aligned inputs, including non-unit moments.
  for (int i = 0; i < 1003; ++i) {
    const Vec<T> m{sample(rng), sample(rng), sample(rng)};
    const Vec<T> h{sample(rng), sample(rng), sample(rng)};
    const T a = std::abs(sample(rng)), g = T(1.76e11);
    const auto t = spinops::llgTorque(m, h, a, g);
    const auto twice = spinops::llgTorque(m, h, a, 2 * g);
    const T ms1 = T(8e5) * (1 + sample(rng)), ms2 = T(3e5);
    const auto n = spinops::neelVector(m, h, ms1, ms2);

    // Independent reference using the vector triple product in wider precision.
    const Wide u[] = {m.x, m.y, m.z}, v[] = {h.x, h.y, h.z};
    const Wide tau[] = {t.x, t.y, t.z}, tau2[] = {twice.x, twice.y, twice.z};
    const Wide neel[] = {n.x, n.y, n.z};
    const Wide uu = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
    const Wide uv = u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
    const Wide w = ms1 / (Wide(ms1) + ms2);
    for (int j = 0; j < 3; ++j) {
      const int k = (j + 1) % 3, l = (j + 2) % 3;
      const Wide precession = u[k] * v[l] - u[l] * v[k];
      const Wide damping = u[j] * uv - v[j] * uu;
      const Wide expected = -(precession + a * damping) / (1 + Wide(a) * a);
      check<T>("LLG / gamma", tau[j] / g, expected);
      check<T>("gamma scaling", tau2[j] / (2 * g), tau[j] / g);
      check<T>("Neel", neel[j], w * u[j] - (1 - w) * v[j]);
    }
    check<T>("m dot torque", (u[0] * t.x + u[1] * t.y + u[2] * t.z) / g, 0);
  }
}

}  // namespace

int main() {
  checkAxes<float>();
  checkAxes<double>();
  checkBatch<float>();
  checkBatch<double>();
  std::cout << "PASS spinops CPU float and double, three axes and 1003 samples each\n";
}
