#pragma once

#include <cstdint>

namespace c10_npu {

// Queue-slot metadata; the queue does not interpret profiler backend fields.
// The profiler maps its correlation ID and session epoch to this value.
struct QueueExecutionContext {
  uint64_t token = 0;
  uint64_t generation = 0;
};

} // namespace c10_npu
