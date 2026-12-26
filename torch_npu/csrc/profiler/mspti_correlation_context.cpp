#include "torch_npu/csrc/profiler/mspti_correlation_context.h"

#ifndef BUILD_LIBTORCH
#include <vector>

#include "torch_npu/csrc/framework/interface/MsptiInterface.h"
#include "torch_npu/csrc/core/npu/npu_log.h"

namespace torch_npu {
namespace profiler {

namespace {

struct NativeCorrelationFrame {
  uint64_t token;
  uint64_t handle;
  bool retired = false;
};

thread_local std::vector<NativeCorrelationFrame> g_nativeCorrelationStack;
thread_local uint64_t g_nextScopeHandle = 0;

void drainRetiredNativeFrames() {
  while (!g_nativeCorrelationStack.empty() && g_nativeCorrelationStack.back().retired) {
    const auto frame = g_nativeCorrelationStack.back();
    g_nativeCorrelationStack.pop_back();
    uint64_t popped = 0;
    if (!at_npu::native::MsptiActivityPopExternalCorrelationId(MSPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0, &popped)) {
      ASCEND_LOGW("mspti correlation pop failed for token %llu", static_cast<unsigned long long>(frame.token));
      break;
    }
    if (popped != frame.token) {
      ASCEND_LOGW(
          "mspti correlation mismatch: popped %llu, expected %llu",
          static_cast<unsigned long long>(popped),
          static_cast<unsigned long long>(frame.token));
      break;
    }
  }
}

} // namespace

uint64_t PushMsptiNativeCorrelationToken(uint64_t token) {
  if (token == 0) {
    return 0;
  }
  const auto handle = ++g_nextScopeHandle;
  // Allocate the bookkeeping frame before calling MSPTI.
  g_nativeCorrelationStack.push_back(NativeCorrelationFrame{token, handle, false});
  if (!at_npu::native::MsptiActivityPushExternalCorrelationId(MSPTI_EXTERNAL_CORRELATION_KIND_CUSTOM0, token)) {
    g_nativeCorrelationStack.pop_back();
    ASCEND_LOGW("mspti correlation push failed for token %llu", static_cast<unsigned long long>(token));
    return 0;
  }
  return handle;
}

void ReleaseMsptiNativeCorrelationScope(uint64_t handle) {
  if (handle == 0) {
    return;
  }
  for (auto it = g_nativeCorrelationStack.rbegin(); it != g_nativeCorrelationStack.rend(); ++it) {
    if (it->handle == handle) {
      it->retired = true;
      drainRetiredNativeFrames();
      return;
    }
  }
}

c10_npu::QueueExecutionContext CaptureQueueExecutionContext() {
  const auto snapshot = CurrentMsptiCorrelationSnapshot();
  c10_npu::QueueExecutionContext context;
  context.token = snapshot.token;
  context.generation = snapshot.epoch;
  return context;
}

ScopedQueueExecutionContext::ScopedQueueExecutionContext(const c10_npu::QueueExecutionContext& context) {
  // Requires MSPTI with thread-isolated external correlation stacks
  // (Ascend/mspti#94). No process-wide lock spans the host launch.
  if (context.token != 0 && IsMsptiCorrelationEpochActive(context.generation)) {
    handle_ = PushMsptiNativeCorrelationToken(context.token);
  }
}

ScopedQueueExecutionContext::~ScopedQueueExecutionContext() {
  ReleaseMsptiNativeCorrelationScope(handle_);
}

} // namespace profiler
} // namespace torch_npu
#endif // !BUILD_LIBTORCH
