// CUDA 12.8 CUPTI Activity API. Read allocation identities only inside the
// profiling process. No allocation addresses or context IDs go into the CSV.
#include <cupti.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace {
struct Event {
  uint64_t timestamp, address, bytes;
  uint32_t context, op;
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
    if (record->kind != CUPTI_ACTIVITY_KIND_MEMORY2)
      continue;
    auto* m = reinterpret_cast<const CUpti_ActivityMemory4*>(record);
    if (m->memoryKind != CUPTI_ACTIVITY_MEMORY_KIND_DEVICE)
      continue;
    std::lock_guard<std::mutex> guard(lock);
    if (count == capacity || !m->timestamp || !m->address || m->isAsync)
      failed = true;
    else
      events[count++] = {m->timestamp, m->address, m->bytes, m->contextId,
                         static_cast<uint32_t>(m->memoryOperationType)};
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

extern "C" int memory_open() {
  auto rc = cuptiActivityRegisterCallbacks(request, complete);
  if (rc != CUPTI_SUCCESS) return rc;
  return cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMORY2);
}

extern "C" int memory_read(Event* dst, int limit) {
  auto rc = cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);
  if (rc != CUPTI_SUCCESS) return -static_cast<int>(rc);
  std::lock_guard<std::mutex> guard(lock);
  if (failed || count > static_cast<size_t>(limit)) return -10000;
  std::memcpy(dst, events, count * sizeof(Event));
  int n = static_cast<int>(count);
  count = 0;
  return n;
}

extern "C" int memory_close() {
  return cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMORY2);
}
