#include <climits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "cudalaunch.hpp"
#include "field.hpp"
#include "gpubuffer.hpp"
#include "grid.hpp"
#include "newell.hpp"
#include "newellasymptotic.hpp"
#include "strayfieldkernel.hpp"
#include "system.hpp"
#include "world.hpp"

StrayFieldKernel::StrayFieldKernel(Grid grid,
                                   const World* world,
                                   int order,
                                   double eps,
                                   double switchingradius)
    : order_(order), eps_(eps), switchingradius_(switchingradius) {
  if (order < 3 || order > 12) {
    throw std::invalid_argument("The order should be between 3 and 12.");
  }
  kernel_ = std::make_unique<Field>(std::make_shared<System>(world, grid), 6);
  compute();
}

StrayFieldKernel::StrayFieldKernel(Grid dst,
                                   Grid src,
                                   const World* world,
                                   int order,
                                   double eps,
                                   double switchingradius)
    : StrayFieldKernel(kernelGrid(dst, src), world, order, eps, switchingradius) {}

StrayFieldKernel::~StrayFieldKernel() {}

std::shared_ptr<const System> StrayFieldKernel::kernelSystem() const {
  return kernel_->system();
}

#ifdef MUMAXPLUS_V12
// Every positive displacement must have a negative counterpart. The reverse
// need not hold: an even transform or smooth padding extends the lower end.
static bool canReflect(Grid grid, int3 reps) {
  if (!(reps == int3{0, 0, 0}))
    return false;
  const int3 lo = grid.origin(), n = grid.size();
  auto covered = [](long long a, int length) {
    const long long b = a + length - 1;
    return b >= 0 && b <= -a;
  };
  return covered(lo.x, n.x) && covered(lo.y, n.y) && covered(lo.z, n.z);
}

__device__ inline void writeReflections(CuField kernel, int3 r, real xx,
                                       real yy, real zz, real xy, real xz, real yz) {
  const Grid grid = kernel.system.grid;
  const int3 o = grid.origin(), n = grid.size();
  const int fx = r.x < 0 && -r.x <= o.x + (n.x - 1);
  const int fy = r.y < 0 && -r.y <= o.y + (n.y - 1);
  const int fz = r.z < 0 && -r.z <= o.z + (n.z - 1);
  // No axis is reflected at zero. Each output has exactly one writer.
  for (int z = 0; z <= fz; ++z)
    for (int y = 0; y <= fy; ++y)
      for (int x = 0; x <= fx; ++x) {
        const int j = grid.coord2index({x ? -r.x : r.x, y ? -r.y : r.y,
                                        z ? -r.z : r.z});
        kernel.setValueInCell(j, 0, xx);
        kernel.setValueInCell(j, 1, yy);
        kernel.setValueInCell(j, 2, zz);
        kernel.setValueInCell(j, 3, x != y ? -xy : xy);
        kernel.setValueInCell(j, 4, x != z ? -xz : xz);
        kernel.setValueInCell(j, 5, y != z ? -yz : yz);
      }
}
#endif

__global__ void k_strayFieldKernel(CuField kernel,
#ifdef MUMAXPLUS_V12
                                   bool reflect,
#endif
                                   const Grid mastergrid,
                                   const int3 pbcRepetitions,
                                   int order,
                                   double eps,
                                   double switchingradius) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (!kernel.cellInGrid(idx))
    return;

  const real3 cellsize = kernel.system.cellsize;
  int3 coo = kernel.system.grid.index2coord(idx);
  real Nxx = 0, Nyy = 0, Nzz = 0, Nxy = 0, Nxz = 0, Nyz = 0;

  // pbcRepetitions.c should not be > 0 if mastergrid.size().c == 0
  // but no sanity check here, World should keep track of such things
  for (int i = -pbcRepetitions.x; i <= pbcRepetitions.x; i++) {
    for (int j = -pbcRepetitions.y; j <= pbcRepetitions.y; j++) {
      for (int k = -pbcRepetitions.z; k <= pbcRepetitions.z; k++) {
        int3 coo_ = coo + (int3{i, j, k} * mastergrid.size());

        /* Determine the switching the same way as in the OOMMF code.
        Assume the following errors on the analytical and asymptotic result
        E_analytic = eps R³/V
        E_asymptotic = V R²/(5(R²-dmax²)) dmax^(n-3)/R^(n)
        Here V is dx*dy*dz, dmax = max(dx,dy,dz), n is the order of asymptote
        and eps is a constant.
        Use the analytical model when
        E_analytic / E_asymptotic < 1
        */

        // Todo: switch to O(R⁻³) when far away?

        double x = coo_.x * cellsize.x;
        double y = coo_.y * cellsize.y;
        double z = coo_.z * cellsize.z;
        double R = sqrt(x * x + y * y + z * z);
        double V = cellsize.x * cellsize.y * cellsize.z;
        double h = fmax(cellsize.x, fmax(cellsize.y, cellsize.z));

        if (switchingradius < 0) {
          if (eps * (R * R - h * h) / (V * V) * pow(R, order + 1) / pow(h, order - 3) <
              1) {
            Nxx += calcNewellNxx(coo_, cellsize);
            Nyy += calcNewellNyy(coo_, cellsize);
            Nzz += calcNewellNzz(coo_, cellsize);
            Nxy += calcNewellNxy(coo_, cellsize);
            Nxz += calcNewellNxz(coo_, cellsize);
            Nyz += calcNewellNyz(coo_, cellsize);
          } else {
#ifdef MUMAXPLUS_V12
            // Only the far-field polynomial is reflected. Newell differences
            // in the near field keep their original summation order.
            if (reflect && (coo.x > 0 || coo.y > 0 || coo.z > 0))
              return;
#endif
            Nxx += calcAsymptoticNxx(coo_, cellsize, order);
            Nyy += calcAsymptoticNyy(coo_, cellsize, order);
            Nzz += calcAsymptoticNzz(coo_, cellsize, order);
            Nxy += calcAsymptoticNxy(coo_, cellsize, order);
            Nxz += calcAsymptoticNxz(coo_, cellsize, order);
            Nyz += calcAsymptoticNyz(coo_, cellsize, order);
#ifdef MUMAXPLUS_V12
            if (reflect) {
              writeReflections(kernel, coo, Nxx, Nyy, Nzz, Nxy, Nxz, Nyz);
              return;
            }
#endif
          }
        } else {
          if (R < switchingradius) {
            Nxx += calcNewellNxx(coo_, cellsize);
            Nyy += calcNewellNyy(coo_, cellsize);
            Nzz += calcNewellNzz(coo_, cellsize);
            Nxy += calcNewellNxy(coo_, cellsize);
            Nxz += calcNewellNxz(coo_, cellsize);
            Nyz += calcNewellNyz(coo_, cellsize);
          } else {
            Nxx += calcAsymptoticNxx(coo_, cellsize, order);
            Nyy += calcAsymptoticNyy(coo_, cellsize, order);
            Nzz += calcAsymptoticNzz(coo_, cellsize, order);
            Nxy += calcAsymptoticNxy(coo_, cellsize, order);
            Nxz += calcAsymptoticNxz(coo_, cellsize, order);
            Nyz += calcAsymptoticNyz(coo_, cellsize, order);
          }
        }
      }
    }
  }
  kernel.setValueInCell(idx, 0, Nxx);
  kernel.setValueInCell(idx, 1, Nyy);
  kernel.setValueInCell(idx, 2, Nzz);
  kernel.setValueInCell(idx, 3, Nxy);
  kernel.setValueInCell(idx, 4, Nxz);
  kernel.setValueInCell(idx, 5, Nyz);
}

void StrayFieldKernel::compute() {
  const Grid master = mastergrid();
  const int3 reps = pbcRepetitions();
  cudaLaunch(grid().ncells(), k_strayFieldKernel, kernel_->cu(),
#ifdef MUMAXPLUS_V12
             canReflect(grid(), reps),
#endif
             master, reps, order_, eps_, switchingradius_);
#ifdef MUMAXPLUS_V11
  period_ = master.size();
  repetitions_ = reps;
#endif
}

#ifdef MUMAXPLUS_V11
bool StrayFieldKernel::matchesBoundary() const {
  // Only the translation lengths enter the kernel, not the master origin.
  return period_ == mastergrid().size() && repetitions_ == pbcRepetitions();
}
#endif

Grid StrayFieldKernel::grid() const {
  return kernelSystem()->grid();
}
Grid StrayFieldKernel::mastergrid() const {
  return kernelSystem()->world()->mastergrid();
}
real3 StrayFieldKernel::cellsize() const {
  return kernelSystem()->cellsize();
}
const int3 StrayFieldKernel::pbcRepetitions() const {
  return kernelSystem()->world()->pbcRepetitions();
}
int StrayFieldKernel::order() const {
  return order_;
}
double StrayFieldKernel::eps() const {
  return eps_;
}
double StrayFieldKernel::switchingradius() const {
  return switchingradius_;
}
const Field& StrayFieldKernel::field() const {
  return *kernel_;
}

Grid StrayFieldKernel::kernelGrid(Grid dst, Grid src) {
  // Both Grid indices and the PlanMany distance are signed ints. Check
  // each factor before multiplication, including the FFT padding.
  int cells = 1;
  auto extent = [&cells](int a, int b) {
    long long n = static_cast<long long>(a) + b - 1;
    if (n > 5 && n % 2 == 1)
      ++n;
    if (n <= 0 || n > INT_MAX / cells)
      throw std::overflow_error("Stray-field grid exceeds the FFT index range");
    cells *= static_cast<int>(n);
    return static_cast<int>(n);
  };
  int3 size{extent(src.size().x, dst.size().x), extent(src.size().y, dst.size().y),
            extent(src.size().z, dst.size().z)};
  // Pad at the front so the last cell stays aligned with the destination.
#ifdef MUMAXPLUS_V07
  auto start = [](int target, int source, int n, int targetSize) {
    const long long first = static_cast<long long>(target) - source - (n - targetSize);
    if (first < INT_MIN || first + n - 1 > INT_MAX)
      throw std::overflow_error("Stray-field displacement exceeds the FFT index range");
    return static_cast<int>(first);
  };
  int3 origin{start(dst.origin().x, src.origin().x, size.x, dst.size().x),
              start(dst.origin().y, src.origin().y, size.y, dst.size().y),
              start(dst.origin().z, src.origin().z, size.z, dst.size().z)};
#else
  int3 origin = dst.origin() - src.origin() - (size - dst.size());
#endif
  return Grid(size, origin);
}
