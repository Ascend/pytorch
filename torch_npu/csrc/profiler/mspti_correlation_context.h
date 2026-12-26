#pragma once

#include <atomic>
#include <cstdint>

#include "torch_npu/csrc/core/npu/QueueExecutionContext.h"

namespace torch_npu {
namespace profiler {

// Capture the producer's native MSPTI token and its recording session.
// The profiler maps that token back to Kineto's CPU ID during export.
// Zero token means no active correlation.
struct MsptiCorrelationSnapshot {
  uint64_t token = 0;
  uint64_t epoch = 0;
};

MsptiCorrelationSnapshot CurrentMsptiCorrelationSnapshot();
bool IsMsptiCorrelationEpochActive(uint64_t epoch);
namespace detail {
// Even epochs are inactive; odd epochs identify recording sessions.
// Keep the no-profiling test inline: it must not enter the TLS/native path.
extern std::atomic<uint64_t> msptiCorrelationEpoch;
} // namespace detail

inline bool IsMsptiCorrelationSessionActive() {
  return (detail::msptiCorrelationEpoch.load(std::memory_order_acquire) & 1U) != 0;
}

// Producer capture: never invokes native MSPTI API.
c10_npu::QueueExecutionContext CaptureQueueExecutionContext();

// Each successful native Push has a thread-local handle. Release marks the
// matching frame and only pops retired frames from the top of the native
// stack; a newer nested scope must never be popped by an older one.
uint64_t PushMsptiNativeCorrelationToken(uint64_t token);
void ReleaseMsptiNativeCorrelationScope(uint64_t handle);

// Profiler-owned native correlation scope; keep alive across a host CANN call.
class ScopedQueueExecutionContext {
 public:
  explicit ScopedQueueExecutionContext(const c10_npu::QueueExecutionContext& context);
  ~ScopedQueueExecutionContext();
  ScopedQueueExecutionContext(const ScopedQueueExecutionContext&) = delete;
  ScopedQueueExecutionContext& operator=(const ScopedQueueExecutionContext&) = delete;

 private:
  uint64_t handle_ = 0;
};

} // namespace profiler
} // namespace torch_npu
