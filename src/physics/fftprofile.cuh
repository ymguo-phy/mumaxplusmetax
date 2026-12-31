// Included only by strayfieldfft.cu. No device work at module import.
#pragma once

#include "fftprofile.hpp"
#include "cudastream.hpp"
#include "strayfieldkernel.hpp"

#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace fftprofile {
namespace {
#ifdef MUMAXPLUS_METAX
using Event = mcEvent_t;
cudaError_t create(Event* event) { return mcEventCreate(event); }
constexpr auto destroy = mcEventDestroy;
constexpr auto record = mcEventRecord;
constexpr auto elapsed = mcEventElapsedTime;
#else
using Event = cudaEvent_t;
cudaError_t create(Event* event) { return cudaEventCreate(event); }
constexpr auto destroy = cudaEventDestroy;
constexpr auto record = cudaEventRecord;
constexpr auto elapsed = cudaEventElapsedTime;
#endif

void check(cudaError_t status) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string("FFT profiling failed: ") +
                             cudaGetErrorString(status));
}

struct Trace {
  std::array<Event, 6> events{};
  Sample sample{};
};

struct Session {
  std::vector<Trace> traces;
  cudaStream_t stream{};
  size_t count = 0;
  int depth = 0;
  cudaError_t status = cudaSuccess;
  bool overflow = false;
  bool incomplete = false;

  ~Session() {
    for (auto& trace : traces)
      for (auto event : trace.events)
        if (event)
          destroy(event);
  }
};

thread_local std::unique_ptr<Session> active;

// Six timestamps share adjacent endpoints. Record on the same stream as
// both FFT plans and kernels, without waiting between any two stages.
class Call {
 public:
  Call(const StrayFieldKernel& kernel, const char* mode, bool exchange) : session_(active.get()) {
    if (!session_)
      return;
    if (session_->count == session_->traces.size()) {
      session_->overflow = true;
      return;
    }
    const auto shape = kernel.grid().size();
    trace_ = &session_->traces[session_->count++];
    ++session_->depth;
    trace_->sample.fftXYZ = {shape.x, shape.y, shape.z};
    trace_->sample.mode = mode;
    trace_->sample.fusedExchange = exchange;
    mark();
  }

  void mark() noexcept {
    if (trace_ && session_->status == cudaSuccess)
      session_->status = record(trace_->events[next_++], session_->stream);
  }

  // All crop paths return from transform, including fused LLG. Avoid
  // throwing during stack unwinding and report failures from stop instead.
  ~Call() {
    if (trace_) {
      --session_->depth;
      if (next_ == 5)
        mark();
      else
        session_->incomplete = true;
    }
  }

 private:
  Session* session_;
  Trace* trace_ = nullptr;
  int next_ = 0;
};
}  // namespace

void start(int maxCalls) {
  if (active)
    throw std::runtime_error("FFT profiling is already active on this thread");
  if (maxCalls < 1 || maxCalls > 1024)
    throw std::invalid_argument("FFT profiling max_calls must be in [1, 1024]");
  auto session = std::make_unique<Session>();
  session->traces.resize(maxCalls);
  // Preallocate outside the measured workload. The local session owns even
  // a partially created set if an allocation fails.
  for (auto& trace : session->traces)
    for (auto& event : trace.events)
      check(create(&event));
  session->stream = getCudaStream();
  active = std::move(session);
}

std::vector<Sample> stop() {
  if (!active)
    throw std::runtime_error("FFT profiling is not active on this thread");
  if (active->depth)
    throw std::runtime_error("Cannot stop profiling inside an FFT convolution");
  auto session = std::move(active);
  check(cudaStreamSynchronize(session->stream));
  check(session->status);
  if (session->overflow)
    throw std::runtime_error("FFT profiling exceeded max_calls");
  if (session->incomplete)
    throw std::runtime_error("Incomplete FFT profile");
  std::vector<Sample> samples;
  samples.reserve(session->count);
  for (size_t i = 0; i < session->count; ++i) {
    auto& trace = session->traces[i];
    for (size_t j = 0; j < trace.sample.us.size(); ++j) {
      float ms = 0;
      check(elapsed(&ms, trace.events[j], trace.events[j + 1]));
      if (!std::isfinite(ms) || ms < 0)
        throw std::runtime_error("Invalid FFT profile duration");
      trace.sample.us[j] = 1000.0 * ms;
    }
    samples.push_back(trace.sample);
  }
  return samples;
}

}  // namespace fftprofile
