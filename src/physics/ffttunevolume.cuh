// Included inside ffttune.cuh's unnamed namespace (V16 only).
// Try at most two lengths on each axis, with a bounded volume expansion.
// Prioritize removing radix 7 over adding another nearby 7-smooth extent.
std::vector<int> volumeAxis(int minLength) {
  const int limit = minLength + minLength / 4;
  std::vector<int> lengths;
  int next = 0;
  for (int n = minLength; n <= limit; n += 2) {
    if (!smoothEven(n)) continue;
    if (lengths.empty()) {
      lengths.push_back(n);
    } else {
      if (!next) next = n;
      if (n % 7 != 0) {
        next = n;
        break;
      }
    }
  }
  if (next) lengths.push_back(next);
  return lengths;
}

fftcache::Grids volumeCandidates(int3 size) {
  const auto xs = volumeAxis(size.x), ys = volumeAxis(size.y), zs = volumeAxis(size.z);
  fftcache::Grids grids;
  const size_t cells = size_t(size.x) * size.y * size.z;
#ifndef MUMAXPLUS_METAX
  // CUDA can also benchmark an awkward original size. mcFFT probes
  // only 2/3/5/7-smooth extents on all three axes.
  grids.emplace_back(size.x, size.y, size.z);
#endif
  for (int x : xs)
    for (int y : ys)
      for (int z : zs) {
        if (4 * size_t(x) * y * z > 5 * cells) continue;
        if (!grids.empty() && grids.front().first == x && grids.front().second == y &&
            grids.front().depth == z) continue;
        grids.emplace_back(x, y, z);
      }
#ifdef MUMAXPLUS_METAX
  // Simultaneous padding of three awkward dimensions can take the
  // *smallest* smooth volume above the search cap. Do not then submit
  // the unsupported compact geometry to mcFFT. This is a single fallback,
  // not a competing candidate, so no probes or cache writes are needed.
  if (grids.empty()) {
    if (xs.empty() || ys.empty() || zs.empty())
      throw std::runtime_error("No compatible smooth mcFFT volume within axis limits");
    grids.emplace_back(xs.front(), ys.front(), zs.front());
  }
#endif
  return grids;
}

Grid tunedVolumeGrid(Grid base, int3 shape, bool full, const std::string& scope) {
  const auto size = base.size();
  auto grids = volumeCandidates(size);
  if (grids.empty()) return base;
  auto geometry = [&](int x, int y, int z) {
    // Preserve positive lags. Added padding belongs at the leading end.
    return Grid({x, y, z}, {shape.x-x, shape.y-y, shape.z-z});
  };
  const auto first = grids.front();
  const Grid fallback = geometry(first.first, first.second, first.depth);
  if (grids.size() == 1) return fallback;

  std::lock_guard<std::mutex> lock(tuneMutex);
  const auto start = TuneClock::now();
  int device = -1;
  size_t freeBytes = 0, total = 0;
#ifdef MUMAXPLUS_METAX
  checkProbe(mcGetDevice(&device));
  checkProbe(mcMemGetInfo(&freeBytes, &total));
#else
  checkProbe(cudaGetDevice(&device));
  checkProbe(cudaMemGetInfo(&freeBytes, &total));
#endif
  auto fits = [&](int x, int y, int z) {
    return size_t(x) * y * z * 32 * sizeof(real) <= freeBytes;
  };
  auto select = [&](FFTTuningInfo& r) {
    if (!fits(r.x, r.y, r.z)) {
      ++r.memoryBypasses;
      return fallback;
    }
    return geometry(r.x, r.y, r.z);
  };

  const auto planMode = fftplan16::mode();
  const bool fast = sizeof(real) == 4 && !full;
  const std::string policy = fast ? "volume-fast" : "volume-full";
  for (auto& r : rankings) {
    if (r.device == device && r.nx == shape.x && r.ny == shape.y && r.nz == shape.z &&
        r.cacheScope == scope && r.policy == policy && r.planMode == planMode) {
      ++r.hits;
      return select(r);
    }
  }
  std::string ignored;
  // Request full identity to bypass the special two-dimensional C550 policy.
  auto identity = fftIdentity(device, shape.x, shape.y, true, ignored);
  if (!identity.empty())
    identity = "v16.1|r3-b3-pairs|" + policy + "|" + planMode + "|" +
               identity + "x" + std::to_string(shape.z);
  FFTTuningInfo row{shape.x, shape.y, device, first.first, first.second, 0, 0, {}};
  row.nz = shape.z;
  row.z = first.depth;
  row.policy = policy;
  row.planMode = planMode;
  row.cacheScope = scope;
  if (fftcache::load(row, identity, grids)) {
    row.source = "disk";
    row.cacheStatus = "hit";
  } else {
    const auto probeStart = TuneClock::now();
    bool invalidRoundTrip = false;
    for (const auto& g : grids) {
      if (!fits(g.first, g.second, g.depth)) continue;
      const double ms = FFTProbe{}.measure(g.first, g.second, fast, g.depth);
      if (ms < 0) invalidRoundTrip = true;
      if (ms > 0 && std::isfinite(ms))
        row.trials.push_back({g.first, g.second, ms, g.depth});
    }
    if (row.trials.empty()) {
      if (invalidRoundTrip)
        throw std::runtime_error("No valid 3D FFT round trip on this device");
      return fallback;
    }
    fftcache::select(row);
    row.probeMs = std::chrono::duration<double, std::milli>(
        TuneClock::now()-probeStart).count();
    if (scope.empty()) row.cacheStatus = "off";
    else if (identity.empty()) row.cacheStatus = "version-unavailable";
    else if (row.trials.size() < grids.size()) row.cacheStatus = "partial";
    else row.cacheStatus = fftcache::save(row, identity) ? "saved" : "unavailable";
  }
  row.elapsedMs = std::chrono::duration<double, std::milli>(
      TuneClock::now()-start).count();
  // A partial ranking stays in memory only. This keeps a second live
  // executor on the same compatible shape, without suppressing a retry
  // in a new process where memory availability may differ.
  if (rankings.size() == 64) rankings.erase(rankings.begin());
  rankings.push_back(row);
  return select(rankings.back());
}
