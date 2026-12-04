#pragma once

#include <cstddef>
#include <optional>

#include <c10/core/Device.h>
#include "torch_npu/csrc/core/npu/NPUGraphsUtils.h"
#include "torch_npu/csrc/core/npu/NPUMacros.h"

namespace c10_npu::NPUGraphMemory {

struct CaptureRegistration {
  CaptureId_t capture_id{};
  std::optional<CaptureId_t> parent_capture_id;
  // Conditional captures only: the new child primary stream and the parent
  // stream on which its conditional node was inserted.
  aclrtStream primary_stream{nullptr};
  aclrtStream parent_dependency_stream{nullptr};
};

// Notify the active allocator of capture lifecycle changes. End returns the
// number of invalid conditional-scope frees observed during the capture.
C10_NPU_API void markCaptureBegin(c10::DeviceIndex device, const CaptureRegistration& registration);
C10_NPU_API size_t markCaptureEnd(c10::DeviceIndex device, CaptureId_t capture_id);

} // namespace c10_npu::NPUGraphMemory
