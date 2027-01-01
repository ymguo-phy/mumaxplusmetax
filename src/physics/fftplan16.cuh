// Included once by strayfieldfft.cu after the FFT types and allocation helpers.
#include "fftplan16.hpp"

#include <algorithm>
#include <mutex>

#ifdef MUMAXPLUS_METAX
// The optional planner symbols are present in MACA 3.11. On Linux let
// older dynamic libraries fall back to the regular PlanMany interface.
#if defined(__linux__)
extern "C" {
mcfftResult mcfftCreate(mcfftHandle*) __attribute__((weak));
mcfftResult mcfftSetAutoAllocation(mcfftHandle, int) __attribute__((weak));
mcfftResult mcfftMakePlanMany(mcfftHandle, int, int*, int*, int, int, int*,
                              int, int, mcfftType, int, size_t*) __attribute__((weak));
mcfftResult mcfftSetWorkArea(mcfftHandle, void*) __attribute__((weak));
}
#endif
#endif

namespace fftplan16 {

static std::string mode() {
  const char* value = std::getenv("MUMAXPLUS_FFT_PLAN");
  if (!value) return "auto";
  if (!std::strcmp(value, "auto") || !std::strcmp(value, "off") ||
      !std::strcmp(value, "shared"))
    return value;
  throw std::invalid_argument("MUMAXPLUS_FFT_PLAN must be auto, shared or off");
}

struct Key {
  int device, rank;
  cudaStream_t stream;
  std::array<int, 3> dims;
  bool manual;

  // All users are contiguous, out-of-place batches of three. Precision is
  // fixed at build time and the packed dimensions follow from the real ones.
  bool operator==(const Key& b) const {
    return device == b.device && stream == b.stream && rank == b.rank &&
           dims == b.dims && manual == b.manual;
  }
};

struct Pair {
  std::mutex submit;
#ifdef MUMAXPLUS_V17
  // Owned by active executors, accessed only with this pair's submit lock.
  std::map<std::string, std::weak_ptr<fftsplit17::Plan>> splitPlans;
#endif
  cufftHandle forward{}, backward{};
  bool hasForward = false, hasBackward = false, manual = false;
  size_t forwardBytes = 0, backwardBytes = 0, spectrumBytes = 0;
  void* workspace = nullptr;
  complex* spectrum = nullptr;

  ~Pair() {
    if (hasBackward) cufftDestroy(backward);
    if (hasForward) cufftDestroy(forward);
    if (workspace) cudaFree(workspace);
    if (spectrum) cudaFree(spectrum);
  }

  bool initialize(const Key& key, int* dims, int* packed, int n, int m) {
    const int rank = key.rank;
    if (key.manual) {
#ifdef MUMAXPLUS_METAX
      const auto create = mcfftCreate;
      const auto autoAllocate = mcfftSetAutoAllocation;
      const auto make = mcfftMakePlanMany;
      const auto setArea = mcfftSetWorkArea;
#if defined(__linux__)
      if (!create || !autoAllocate || !make || !setArea) return false;
#endif
#else
      const auto create = cufftCreate;
      const auto autoAllocate = cufftSetAutoAllocation;
      const auto make = cufftMakePlanMany;
      const auto setArea = cufftSetWorkArea;
#endif
      hasForward = create(&forward) == CUFFT_SUCCESS;
      if (!hasForward || autoAllocate(forward, 0) != CUFFT_SUCCESS ||
          make(forward, rank, dims, dims, 1, n, packed, 1, m, FFT, 3,
               &forwardBytes) != CUFFT_SUCCESS)
        return false;
      hasBackward = create(&backward) == CUFFT_SUCCESS;
      if (!hasBackward || autoAllocate(backward, 0) != CUFFT_SUCCESS ||
          make(backward, rank, dims, packed, 1, m, dims, 1, n, IFFT, 3,
               &backwardBytes) != CUFFT_SUCCESS)
        return false;
      // Both directions enqueue onto the identical stream and never overlap.
      const size_t bytes = std::max(forwardBytes, backwardBytes);
      if (bytes) {
        const auto status = cudaMalloc(&workspace, bytes);
#ifdef MUMAXPLUS_METAX
        if (status == mcErrorMemoryAllocation) return false;
#else
        if (status == cudaErrorMemoryAllocation) return false;
#endif
        if (status != cudaSuccess)
          throw std::runtime_error(std::string("FFT workspace: ") + cudaGetErrorString(status));
        if ((forwardBytes && setArea(forward, workspace) != CUFFT_SUCCESS) ||
            (backwardBytes && setArea(backward, workspace) != CUFFT_SUCCESS))
          return false;
      }
      manual = true;
    } else {
      hasForward = cufftPlanMany(&forward, rank, dims, dims, 1, n, packed,
                                 1, m, FFT, 3) == CUFFT_SUCCESS;
      if (!hasForward) return false;
      hasBackward = cufftPlanMany(&backward, rank, dims, packed, 1, m, dims,
                                  1, n, IFFT, 3) == CUFFT_SUCCESS;
      if (!hasBackward) return false;
    }
    return cufftSetStream(forward, key.stream) == CUFFT_SUCCESS &&
           cufftSetStream(backward, key.stream) == CUFFT_SUCCESS;
  }
};

namespace {
struct Entry {
  Key key;
  std::weak_ptr<Pair> pair;
};
std::mutex registryLock;
std::vector<Entry> entries;
unsigned long long created = 0, hits = 0, fallbacks = 0;

void prune() {
  entries.erase(std::remove_if(entries.begin(), entries.end(),
                               [](const Entry& e) { return e.pair.expired(); }),
                entries.end());
}
}  // namespace

// Trials use their own buffers. They never displace or borrow a live pair.
// The V15 real-batch pool remains independent of the shared complex scratch.
static std::shared_ptr<Pair> acquire(int rank, int* dims, int* packed,
                                     int cells, int ncells, bool trial = false) {
  const auto policy = mode();
#ifdef MUMAXPLUS_V19
  // Share the full-sized spectrum and one work area in either precision.
  // Real tensors and the V15 real-batch pool remain independent.
  const bool eligible = rank >= 2 && policy != "off";
#else
  const bool eligible = sizeof(real) == 8 && rank >= 2 && policy != "off";
#endif
  if (!trial && !eligible) return {};
  Key key{-1, rank, getCudaStream(), {}, eligible && policy == "auto"};
  std::copy_n(dims, rank, key.dims.begin());
  std::unique_lock<std::mutex> guard(registryLock, std::defer_lock);
  if (!trial) {
#ifdef MUMAXPLUS_METAX
    const auto status = mcGetDevice(&key.device);
#else
    const auto status = cudaGetDevice(&key.device);
#endif
    if (status != cudaSuccess)
      throw std::runtime_error(std::string("FFT device: ") + cudaGetErrorString(status));
    guard.lock();
    prune();
    for (const auto& entry : entries)
      if (entry.key == key)
        if (auto pair = entry.pair.lock()) {
          ++hits;
          return pair;
        }
  }

  auto pair = std::make_shared<Pair>();
  Key attempt = key;
  if (key.manual && !pair->initialize(key, dims, packed, cells, ncells)) {
    pair.reset();
    // Clear a failed optional planning attempt only after checking for
    // outstanding errors from previous work on this stream.
    const auto status = cudaStreamSynchronize(key.stream);
    if (status != cudaSuccess)
      throw std::runtime_error(std::string("FFT stream: ") + cudaGetErrorString(status));
#ifdef MUMAXPLUS_METAX
    mcGetLastError();
#else
    cudaGetLastError();
#endif
    if (!trial) ++fallbacks;
    pair = std::make_shared<Pair>();
    attempt.manual = false;
  }
  if (!attempt.manual && !pair->initialize(attempt, dims, packed, cells, ncells)) {
    if (!trial) ++fallbacks;
    return {};
  }
  if (!trial) {
    pair->spectrum = allocateSpectrum(size_t(3) * ncells);
    pair->spectrumBytes = size_t(3) * ncells * sizeof(complex);
    entries.push_back({key, pair});
    ++created;
  }
  return pair;
}
}  // namespace fftplan16

std::map<std::string, unsigned long long> fftPlanInfo() {
  using namespace fftplan16;
  std::lock_guard<std::mutex> guard(registryLock);
  prune();
  std::map<std::string, unsigned long long> stats{
      {"created", created}, {"hits", hits}, {"fallbacks", fallbacks}, {"live", 0},
      {"users", 0}, {"explicit_live", 0}, {"requested_bytes", 0}, {"workspace_bytes", 0},
      {"spectrum_bytes", 0}, {"saved_bytes", 0}};
  for (const auto& entry : entries) {
    if (auto p = entry.pair.lock()) {
      const size_t users = p.use_count() - 1;
      if (!users) continue;
      const auto requested = p->forwardBytes + p->backwardBytes;
      const auto actual = std::max(p->forwardBytes, p->backwardBytes);
      ++stats["live"];
      stats["users"] += users;
      stats["explicit_live"] += p->manual;
      stats["requested_bytes"] += requested;
      stats["workspace_bytes"] += actual;
      stats["spectrum_bytes"] += p->spectrumBytes;
      stats["saved_bytes"] += (users - 1) * p->spectrumBytes + users * requested - actual;
    }
  }
  return stats;
}
