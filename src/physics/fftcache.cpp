#include "fftcache.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>

namespace fftcache {
namespace fs = std::filesystem;
#ifdef MUMAXPLUS_METAX
const char* sdkId() { return MUMAXPLUS_FFT_SDK_ID; }
#endif
namespace {
constexpr std::size_t maxBytes = 8192;

// This is a checksum for truncated or accidentally edited text, not an
// authentication mechanism. The full device/configuration key must match.
std::string checksum(const std::string& text) {
  std::uint64_t h = 14695981039346656037ULL;
  for (unsigned char c : text)
    h = (h ^ c) * 1099511628211ULL;
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::hex << h;
  return out.str();
}

fs::path target(const FFTTuningInfo& row, const std::string& identity) {
  return fs::u8path(row.cacheScope) / ("grid-" + checksum(identity) + ".fft");
}

std::string absoluteEnv(const char* name) {
  const char* s = std::getenv(name);
  if (!s || !*s)
    return {};
  const auto path = fs::u8path(s);
  return path.is_absolute() ? path.u8string() : std::string{};
}

bool validTime(double ms) {
  return std::isfinite(ms) && ms > 0 && ms < 3600000;
}
}  // namespace

std::string directory() {
  try {
    // Explicit 'off' or any relative/empty path disables disk I/O.
    if (std::getenv("MUMAXPLUS_FFT_CACHE"))
      return absoluteEnv("MUMAXPLUS_FFT_CACHE");
#ifdef _WIN32
    auto base = absoluteEnv("LOCALAPPDATA");
#else
    auto base = absoluteEnv("XDG_CACHE_HOME");
    if (base.empty()) {
      base = absoluteEnv("HOME");
      if (!base.empty())
        base += "/.cache";
    }
#endif
    return base.empty() ? base : base + "/mumaxplus/fft-v14";
  } catch (const std::exception&) {
    return {};
  }
}

void select(FFTTuningInfo& row) {
  const auto& best = *std::min_element(
      row.trials.begin(), row.trials.end(),
      [](const FFTTrial& a, const FFTTrial& b) { return a.ms < b.ms; });
  const auto& first = row.trials.front();
#ifdef MUMAXPLUS_V16
  const double threshold = (row.policy == "fast" || row.policy == "volume-fast") ? 0.95 : 0.97;
  if (row.nz > 1) {
    // Compare with the first validated geometry. On mcFFT it may already
    // include protective padding to avoid a non-smooth compact transform.
    const auto& winner = best.ms < threshold * first.ms ? best : first;
    row.x = winner.x;
    row.y = winner.y;
    row.z = winner.z;
    return;
  }
#else
  const double threshold = row.policy == "fast" ? 0.95 : 0.97;
#endif
  if (first.x != row.x || first.y != row.y || best.ms < threshold * first.ms) {
    row.x = best.x;
    row.y = best.y;
  }
}

bool load(FFTTuningInfo& row, const std::string& identity, const Grids& grids) {
  if (row.cacheScope.empty() || identity.empty())
    return false;
  try {
    auto path = target(row, identity);
    if (!fs::is_regular_file(fs::symlink_status(path)) || fs::file_size(path) > maxBytes)
      return false;
    std::ifstream f(path, std::ios::binary);
    char buf[maxBytes + 1];
    f.read(buf, sizeof(buf));
    if (!f.eof() || f.bad() || f.gcount() <= 0 || f.gcount() > std::streamsize(maxBytes))
      return false;
    const std::string file(buf, static_cast<std::size_t>(f.gcount()));
    const auto nl = file.find('\n');
    if (nl == std::string::npos || checksum(file.substr(nl+1)) != file.substr(0, nl))
      return false;
    std::istringstream in(file.substr(nl+1));
    in.imbue(std::locale::classic());
    std::string key;
    double probeMs;
    if (!std::getline(in, key) || key != identity || !(in >> probeMs) || !validTime(probeMs))
      return false;
    std::vector<FFTTrial> trials;
    for (auto grid : grids) {
      FFTTrial t{};
      if (!(in >> t.x >> t.y) || grid.first != t.x || grid.second != t.y)
        return false;
#ifdef MUMAXPLUS_V16
      if (row.nz > 1 && (!(in >> t.z) || t.z != grid.depth))
        return false;
#endif
      if (!(in >> t.ms) || !validTime(t.ms))
        return false;
      trials.push_back(t);
    }
    in >> std::ws;
    if (!in.eof() || trials.empty())
      return false;
    row.trials = std::move(trials);
    row.probeMs = probeMs;
    select(row);
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

bool save(const FFTTuningInfo& row, const std::string& identity) {
  if (row.cacheScope.empty() || identity.empty())
    return false;
  try {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << identity << '\n' << std::setprecision(std::numeric_limits<double>::max_digits10)
        << row.probeMs << '\n';
    for (const auto& t : row.trials) {
      out << t.x << ' ' << t.y << ' ';
#ifdef MUMAXPLUS_V16
      if (row.nz > 1) out << t.z << ' ';
#endif
      out << t.ms << '\n';
    }
    const std::string content = checksum(out.str()) + "\n" + out.str();
    if (content.size() > maxBytes)
      return false;
    const auto path = target(row, identity);
    fs::create_directories(path.parent_path());
    if (fs::is_symlink(fs::symlink_status(path)))
      return false;

    // Exclusive temporary file in the same directory. Concurrent cold
    // workers may both measure, but readers only observe complete records.
    static std::atomic<unsigned long long> sequence{0};
    auto tmp = path;
    tmp += "." + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())
           + "-" + std::to_string(++sequence) + ".tmp";
#ifdef _WIN32
    auto* f = _wfopen(tmp.c_str(), L"wbx");
#else
    auto* f = std::fopen(tmp.c_str(), "wbx");
#endif
    if (!f)
      return false;
    const auto bytes = std::fwrite(content.data(), 1, content.size(), f);
    const bool complete = std::fclose(f) == 0 && bytes == content.size();
    std::error_code error;
    if (complete) {
      fs::rename(tmp, path, error);
      if (!error)
        return true;
    }
    fs::remove(tmp, error);
    return false;
  } catch (const std::exception&) {
    return false;  // Cache access is optional.
  }
}
}  // namespace fftcache

#ifdef MUMAXPLUS_V19
#define MUMAX_ROUTE19_STORAGE
#include "fftroute19.cuh"
#endif

#ifdef MUMAXPLUS_V21
#include "fftstep21.hpp"

namespace fftstep21 {
namespace fs = std::filesystem;
namespace {
thread_local std::shared_ptr<Info> recent;
fs::path target(const std::string& dir, const std::string& key) {
  return fs::u8path(dir) / ("step21-" + fftcache::checksum(key) + ".fft");
}
}  // namespace
Info last() { return recent ? *recent : Info{}; }
void clear() { recent.reset(); }
void publish(const std::shared_ptr<Info>& info) { recent = info; }

// A record carries measurements only. Never infer plan dimensions, device
// addresses or candidate names from a cache file.
bool read(const std::string& dir, const std::string& key, Info& result, bool expire) {
  if (dir.empty() || key.empty()) return false;
  try {
    const auto path = target(dir,key);
    if (!fs::is_regular_file(fs::symlink_status(path)) ||
        fs::file_size(path) > fftcache::maxBytes) return false;
    const auto stamp = fs::last_write_time(path);
    const auto now = fs::file_time_type::clock::now();
    if (expire && (stamp <= now - std::chrono::hours(24) ||
                   stamp > now + std::chrono::minutes(5))) return false;
    std::ifstream input(path,std::ios::binary);
    std::string bytes(fftcache::maxBytes+1, '\0');
    input.read(&bytes[0], bytes.size());
    if (!input.eof() || input.bad()) return false;
    bytes.resize(input.gcount());
    const auto pos = bytes.find('\n');
    if (pos == std::string::npos ||
        bytes.substr(0,pos) != fftcache::checksum(bytes.substr(pos+1))) return false;
    std::istringstream in(bytes.substr(pos+1));
    in.imbue(std::locale::classic());
    std::string word;
    if (!std::getline(in,word) || word != key) return false;
    Info candidate = result;
    for (auto& item : candidate.trials) {
      if (!(in >> word) || item.first != word) return false;
      item.second.resize(6);
      for (double& cost : item.second)
        if (!(in >> cost) || !fftcache::validTime(cost/1000.0)) return false;
    }
    if (in >> word || !in.eof()) return false;
    candidate.selected = choose(candidate);
    candidate.rounds = 6;
    candidate.source = "disk";
    candidate.cacheStatus = "hit";
    result = std::move(candidate);
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

void write(const std::string& dir, const std::string& key, Info& info) {
  if (dir.empty() || key.empty()) return;
  info.cacheStatus = "error";
  try {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << key << '\n' << std::setprecision(std::numeric_limits<double>::max_digits10);
    for (const auto& row : info.trials) {
      if (row.second.size() != 6) return;
      out << row.first;
      for (const double cost : row.second) out << ' ' << cost;
      out << '\n';
    }
    const auto bytes = fftcache::checksum(out.str()) + "\n" + out.str();
    if (bytes.size() > fftcache::maxBytes) return;
    const auto path = target(dir, key);
    fs::create_directories(path.parent_path());
    if (fs::is_symlink(fs::symlink_status(path))) return;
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
    const auto n = std::fwrite(bytes.data(), 1, bytes.size(), file);
    const bool complete = std::fclose(file)==0 && n==bytes.size();
    std::error_code ec;
    if (complete) {
      fs::rename(tmp,path,ec);
      if (!ec) { info.cacheStatus = "saved"; return; }
    }
    fs::remove(tmp,ec);
  } catch (const std::exception&) {
    // Preserve a valid in-memory choice even on a read-only filesystem.
  }
}
}  // namespace fftstep21
#endif
