// CUDA 12.8 CUPTI Activity API. One collector per process. No CUDA launch hooks.
#include <cupti.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace {
struct Event {
  uint64_t start, end;
  uint32_t kind;
};
constexpr size_t capacity = 4096;
Event events[capacity];
size_t count;
bool failed;
std::mutex lock;

void CUPTIAPI request(uint8_t** data, size_t* size, size_t* maxRecords) {
  *size = 4 * 1024 * 1024;
  *maxRecords = 0;
  *data = static_cast<uint8_t*>(std::malloc(*size));
  if (!*data) {
    std::lock_guard<std::mutex> guard(lock);
    *size = 0;
    failed = true;
  }
}

void CUPTIAPI complete(CUcontext context, uint32_t stream, uint8_t* data,
                       size_t, size_t valid) {
  CUpti_Activity* record = nullptr;
  CUptiResult status = CUPTI_SUCCESS;
  while (valid && (status = cuptiActivityGetNextRecord(data, valid, &record)) == CUPTI_SUCCESS) {
    if (record->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL)
      continue;
    auto* k = reinterpret_cast<const CUpti_ActivityKernel9*>(record);
    const char* name = k->name;
    uint32_t kind = 0;
    if (name && std::strstr(name, "k_pad_volume")) kind = 4;
    else if (name && std::strstr(name, "k_pad")) kind = 1;
    if (name && std::strstr(name, "k_apply_tensor")) kind = 2;
    if (name && std::strstr(name, "k_apply_volume")) kind = 5;
    if (name && std::strstr(name, "k_crop_field"))
      kind = std::strstr(name, "VolumeIndex") ? 6 : 3;
    if (!kind) continue;
    std::lock_guard<std::mutex> guard(lock);
    if (count == capacity || !k->start || k->end <= k->start)
      failed = true;
    else
      events[count++] = {k->start, k->end, kind};
  }
  size_t dropped = 0;
  if ((valid && status != CUPTI_ERROR_MAX_LIMIT_REACHED) ||
      cuptiActivityGetNumDroppedRecords(context, stream, &dropped) != CUPTI_SUCCESS ||
      dropped > 0) {
    std::lock_guard<std::mutex> guard(lock);
    failed = true;
  }
  std::free(data);
}
}  // namespace

extern "C" int activity_open() {
  auto rc = cuptiActivityRegisterCallbacks(request, complete);
  if (rc != CUPTI_SUCCESS) return rc;
  return cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
}

// Caller synchronizes its stream first. Call with no output to discard warmup.
extern "C" int activity_read(Event* dst, int limit) {
  auto rc = cuptiActivityFlushAll(0);
  if (rc != CUPTI_SUCCESS) return -static_cast<int>(rc);
  std::lock_guard<std::mutex> guard(lock);
  if (failed || (dst && count > static_cast<size_t>(limit))) return -10000;
  if (dst) std::memcpy(dst, events, count * sizeof(Event));
  int n = static_cast<int>(count);
  count = 0;
  return n;
}

extern "C" int activity_close() {
  return cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
}
