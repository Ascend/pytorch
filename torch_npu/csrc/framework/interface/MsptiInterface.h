#ifndef __TORCH_NPU_MSPTIINTERFACE__
#define __TORCH_NPU_MSPTIINTERFACE__

#include <third_party/mspti/mspti_activity.h>
#include "torch_npu/csrc/core/npu/NPUMacros.h"

namespace at_npu {
namespace native {

bool IsSupportMsptiFunc();

bool MsptiActivityIsEnabled(msptiActivityKind kind);

C10_NPU_API void MsptiActivityDisableMarkerDomain(const char* name);

} // namespace native
} // namespace at_npu

#endif
