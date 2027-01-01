#pragma once

// Device identity is available in strayfieldfft.cu. File handling lives in
// fftcache.cpp so that CUDA translation units can continue using C++14.
#include "fftsplit17.hpp"

namespace fftroute19 {
using Info = fftsplit17::Info;
inline std::string directory() { return fftcache::directory(); }

#ifndef MUMAX_ROUTE19_STORAGE

bool read(const std::string& dir, const std::string& key, Info& info);
void write(const std::string& dir, const std::string& key, Info& info);

inline std::string key(int3 physical, int3 padded) {
  int device = 0;
#ifdef MUMAXPLUS_METAX
  if (mcGetDevice(&device) != mcSuccess) return {};
#else
  if (cudaGetDevice(&device) != cudaSuccess) return {};
#endif
  // full=true obtains the complete GPU, precision, SDK, driver, runtime
  // and FFT library identity without any geometry-specific fast shortcut.
  std::string policy;
  auto id = fftIdentity(device, physical.x, physical.y, true, policy);
  if (id.empty()) return {};
  const char* plan = std::getenv("MUMAXPLUS_FFT_PLAN");
  const char* fft8 = std::getenv("MUMAXPLUS_FFT8");
#ifdef MUMAXPLUS_V21
  id = "split21.1|" + id + "x" + std::to_string(physical.z) +
#elif defined(MUMAXPLUS_V20)
  id = "split20.1|" + id + "x" + std::to_string(physical.z) +
#else
  id = "split19.1|" + id + "x" + std::to_string(physical.z) +
#endif
       "|pad=" + std::to_string(padded.x) + "x" + std::to_string(padded.y) +
       "x" + std::to_string(padded.z) + "|plan=" + (plan ? plan : "auto") +
       "|fft8=" + (fft8 ? fft8 : "auto");
#ifdef MUMAXPLUS_SYNC_LAUNCHES
  id += "|sync";
#endif
  return id;
}

#else  // MUMAX_ROUTE19_STORAGE

namespace fs = std::filesystem;
namespace {
fs::path target(const std::string& dir, const std::string& key) {
#ifdef MUMAXPLUS_V21
  return fs::u8path(dir) / ("route21-" + fftcache::checksum(key) + ".fft");
#elif defined(MUMAXPLUS_V20)
  return fs::u8path(dir) / ("route20-" + fftcache::checksum(key) + ".fft");
#else
  return fs::u8path(dir) / ("route19-" + fftcache::checksum(key) + ".fft");
#endif
}

// Reject partial probes. The names, transform lengths and ranking rule are
// supplied by the running build, never inferred from an external file.
bool valid(const Info& row) {
  const int depth = row.xyz[2];
  const bool fusion = depth == 16 || depth == 24 || depth == 32;
  const auto& trials = row.trials;
  if (trials.size() != (fusion ? 4u : 3u) || !trials.count("native") ||
      !trials.count("strided") || !trials.count("tiled") ||
      (fusion && !trials.count("fused")) || !fftcache::validTime(row.probeMs))
    return false;
  if (depth == 16 && row.selected == "fused") {
    if (row.fft8 != "auto" && row.fft8 != "legacy") return false;
    const char* mode = std::getenv("MUMAXPLUS_FFT8");
    if (mode && std::string(mode) == "legacy" && row.fft8 != "legacy") return false;
  } else if (row.fft8 != "none") return false;

#ifdef MUMAXPLUS_V20
  if (depth == 16) {
    const char* mode = std::getenv("MUMAXPLUS_FFT8");
    const bool both = !mode || std::string(mode) != "legacy";
    const auto& measured = row.fft8Trials;
    if (measured.size() != (both ? 2u : 1u) || !measured.count("legacy") ||
        (both && !measured.count("auto"))) return false;
    if (both ? (row.fft8Rounds != 6 && row.fft8Rounds != 10) : row.fft8Rounds != 0)
      return false;
    for (const auto& t : measured)
      if (!fftcache::validTime(t.second / 1000.0)) return false;
    const std::string layout = both && measured.at("auto") <
        fftsplit17::layoutBound(measured.at("legacy"))
                                   ? "auto" : "legacy";
    if (trials.at("fused") != measured.at(layout) ||
        (row.selected == "fused" && row.fft8 != layout)) return false;
  } else if (!row.fft8Trials.empty() || row.fft8Rounds != 0) return false;
#endif
  double bound = 0.95 * trials.at("native");
  std::string choice = "native";
  for (const auto& entry : trials) {
    if (!fftcache::validTime(entry.second / 1000.0)) return false;
    if (entry.second < bound) {
      choice = entry.first;
      bound = entry.second;
    }
  }
  return choice == row.selected;
}
}  // namespace

bool read(const std::string& dir, const std::string& key, Info& info) {
  info.cacheStatus = dir.empty() ? "off" : (key.empty() ? "unavailable" : "miss");
  if (dir.empty() || key.empty()) return false;
  try {
    const auto path = target(dir, key);
    if (!fs::is_regular_file(fs::symlink_status(path)) ||
        fs::file_size(path) > fftcache::maxBytes) return false;
    std::ifstream file(path, std::ios::binary);
    char bytes[fftcache::maxBytes + 1];
    file.read(bytes, sizeof(bytes));
    if (!file.eof() || file.bad() || file.gcount() <= 0) return false;
    const std::string data(bytes, static_cast<size_t>(file.gcount()));
    const auto nl = data.find('\n');
    if (nl == std::string::npos || data.back() != '\n' ||
        fftcache::checksum(data.substr(nl + 1)) != data.substr(0, nl)) return false;

    std::istringstream in(data.substr(nl + 1));
    in.imbue(std::locale::classic());
    Info row;
    row.xyz = info.xyz;
    std::string identity, label;
    if (!std::getline(in, identity) || identity != key ||
        !(in >> row.selected >> row.fft8 >> row.probeMs)) return false;
    while (in >> label) {
      double us;
      if (!(in >> us)) return false;
#ifdef MUMAXPLUS_V20
      if (label == "layout_legacy" || label == "layout_auto") {
        if (!row.fft8Trials.emplace(label.substr(7), us).second) return false;
        continue;
      }
      if (label == "layout_rounds") {
        if (row.fft8Rounds || (us != 6 && us != 10)) return false;
        row.fft8Rounds = static_cast<int>(us);
        continue;
      }
#endif
      if (!row.trials.emplace(label, us).second) return false;
    }
    if (!in.eof() || !valid(row)) return false;
#ifdef MUMAXPLUS_V20
    // Read timing records without changing their timestamp. A fresh process
    // challenges day-old decisions, or future dates from a displaced clock.
    const auto stamp = fs::last_write_time(path);
    const auto now = fs::file_time_type::clock::now();
    if (stamp <= now - std::chrono::hours(24) || stamp > now + std::chrono::minutes(5))
      info.recheck = "expired";
    info.fft8Trials = std::move(row.fft8Trials);
    info.fft8Rounds = row.fft8Rounds;
#endif
    info.selected = std::move(row.selected);
    info.fft8 = std::move(row.fft8);
    info.trials = std::move(row.trials);
    info.probeMs = row.probeMs;
    info.cacheStatus = "hit";
    return true;
  } catch (const std::exception&) {
    info.cacheStatus = "unavailable";
    return false;
  }
}

void write(const std::string& dir, const std::string& key, Info& info) {
  info.cacheStatus = dir.empty() ? "off" : "unavailable";
  if (dir.empty() || key.empty()) return;
  try {
    if (!valid(info)) {
      info.cacheStatus = "partial";
      return;
    }
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << key << '\n' << std::setprecision(std::numeric_limits<double>::max_digits10)
        << info.selected << ' ' << info.fft8 << ' ' << info.probeMs << '\n';
    for (const auto& t : info.trials) out << t.first << ' ' << t.second << '\n';
#ifdef MUMAXPLUS_V20
    for (const auto& t : info.fft8Trials)
      out << "layout_" << t.first << ' ' << t.second << '\n';
    if (info.fft8Rounds) out << "layout_rounds " << info.fft8Rounds << '\n';
#endif
    const auto data = fftcache::checksum(out.str()) + "\n" + out.str();
    if (data.size() > fftcache::maxBytes) return;
    const auto path = target(dir, key);
    fs::create_directories(path.parent_path());
    if (fs::is_symlink(fs::symlink_status(path))) return;

    // Exclusive creation and same-directory rename keep concurrent writers
    // independent. Never publish a partially written decision.
    static std::atomic<unsigned long long> seq{0};
    auto tmp = path;
    tmp += "." + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())
           + "-" + std::to_string(++seq) + ".tmp";
#ifdef _WIN32
    auto* file = _wfopen(tmp.c_str(), L"wbx");
#else
    auto* file = std::fopen(tmp.c_str(), "wbx");
#endif
    if (!file) return;
    const auto n = std::fwrite(data.data(), 1, data.size(), file);
    const bool complete = std::fclose(file) == 0 && n == data.size();
    std::error_code ec;
    if (complete) {
      fs::rename(tmp, path, ec);
      if (!ec) {
        info.cacheStatus = "saved";
        return;
      }
    }
    fs::remove(tmp, ec);
  } catch (const std::exception&) {
    // A failed write does not invalidate a measured decision.
  }
}
#endif
}  // namespace fftroute19
