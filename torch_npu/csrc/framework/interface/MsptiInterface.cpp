#include "torch_npu/csrc/framework/interface/MsptiInterface.h"

#include <exception>

#include "torch_npu/csrc/core/npu/NPUException.h"
#include "torch_npu/csrc/core/npu/npu_log.h"
#include "torch_npu/csrc/core/npu/register/FunctionLoader.h"
#include "torch_npu/csrc/toolkit/profiler/common/utils.h"

namespace at_npu {
namespace native {

#undef TORCH_NPU_LOAD_FUNC
#define TORCH_NPU_LOAD_FUNC(funcName) TORCH_NPU_REGISTER_FUNCTION(libmspti, funcName)

#undef TORCH_NPU_GET_FUNC

#define TORCH_NPU_GET_FUNC(funcName) TORCH_NPU_GET_FUNCTION(libmspti, funcName)

TORCH_NPU_REGISTER_LIBRARY(libmspti)
TORCH_NPU_LOAD_FUNC(msptiActivityIsEnabled)
TORCH_NPU_LOAD_FUNC(msptiActivityDisableMarkerDomain)
TORCH_NPU_LOAD_FUNC(msptiGetVersion)
TORCH_NPU_LOAD_FUNC(msptiActivityGetStructSize)
TORCH_NPU_LOAD_FUNC(msptiActivityEnable)
TORCH_NPU_LOAD_FUNC(msptiActivityDisable)
TORCH_NPU_LOAD_FUNC(msptiActivityRegisterCallbacks)
TORCH_NPU_LOAD_FUNC(msptiActivityFlushAll)
TORCH_NPU_LOAD_FUNC(msptiActivityGetNextRecord)
TORCH_NPU_LOAD_FUNC(msptiActivityPushExternalCorrelationId)
TORCH_NPU_LOAD_FUNC(msptiActivityPopExternalCorrelationId)
TORCH_NPU_LOAD_FUNC(msptiSubscribe)
TORCH_NPU_LOAD_FUNC(msptiUnsubscribe)

static bool IsSupportMsptiFuncImpl() {
  static auto checkSupport = []() -> bool {
    char* path = std::getenv("ASCEND_HOME_PATH");
    if (path != nullptr) {
      std::string soPath = std::string(path) + "/lib64/libmspti.so";
      soPath = torch_npu::toolkit::profiler::Utils::RealPath(soPath);
      return !soPath.empty();
    }
    return false;
  };
  return checkSupport();
}

bool IsSupportMsptiFunc() {
  static bool isSupport = IsSupportMsptiFuncImpl();
  return isSupport;
}

bool IsSupportMsptiOverhead() {
  // Older libraries may lack the query APIs or reject the OVERHEAD kind.
  static auto getVersion = (decltype(&msptiGetVersion))TORCH_NPU_GET_FUNC(msptiGetVersion);
  static auto getSize = (decltype(&msptiActivityGetStructSize))TORCH_NPU_GET_FUNC(msptiActivityGetStructSize);
  uint32_t version = 0;
  size_t size = 0;
  return getVersion && getSize && getVersion(&version) == MSPTI_SUCCESS &&
      getSize(MSPTI_ACTIVITY_KIND_OVERHEAD, version, &size) == MSPTI_SUCCESS && size == sizeof(msptiActivityOverhead);
}

template <typename Func>
static Func resolveMsptiFunc(const char* name) {
  void* address = c10_npu::option::register_function::FunctionRegister::GetInstance()->Get("libmspti", name);
  if (address == nullptr) {
    ASCEND_LOGW("Failed to get func %s", name);
  }
  return reinterpret_cast<Func>(address);
}

bool MsptiActivityIsEnabled(msptiActivityKind kind) {
  using Func = bool (*)(msptiActivityKind);
  static const auto func = resolveMsptiFunc<Func>("msptiActivityIsEnabled");
  if (func == nullptr) {
    return false;
  }
  return func(kind);
}

void MsptiActivityDisableMarkerDomain(const char* name) {
  // MSPTI is optional; disabling a default domain must not fail torch_npu import.
  try {
    using DisableMarkerDomainFunc = msptiResult (*)(const char*);
    static auto func = (DisableMarkerDomainFunc)TORCH_NPU_GET_FUNC(msptiActivityDisableMarkerDomain);
    if (func == nullptr) {
      ASCEND_LOGW("Failed to get func msptiActivityDisableMarkerDomain");
      return;
    }
    auto ret = func(name);
    if (ret != MSPTI_SUCCESS) {
      ASCEND_LOGW("Failed to disable MSPTI marker domain %s, error code: %d", name, static_cast<int>(ret));
    }
  } catch (const std::exception& error) {
    ASCEND_LOGW("Failed to disable MSPTI marker domain %s: %s", name, error.what());
  }
}

msptiResult MsptiActivityEnable(msptiActivityKind kind) {
  using Func = msptiResult (*)(msptiActivityKind);
  static const auto func = resolveMsptiFunc<Func>("msptiActivityEnable");
  if (func == nullptr) {
    return MSPTI_ERROR_INNER;
  }
  return func(kind);
}

msptiResult MsptiActivityDisable(msptiActivityKind kind) {
  using Func = msptiResult (*)(msptiActivityKind);
  static const auto func = resolveMsptiFunc<Func>("msptiActivityDisable");
  if (func == nullptr) {
    return MSPTI_ERROR_INNER;
  }
  return func(kind);
}

bool MsptiActivityRegisterCallbacks(
    msptiBuffersCallbackRequestFunc funcBufferRequested,
    msptiBuffersCallbackCompleteFunc funcBufferCompleted) {
  using Func = msptiResult (*)(msptiBuffersCallbackRequestFunc, msptiBuffersCallbackCompleteFunc);
  static const auto func = resolveMsptiFunc<Func>("msptiActivityRegisterCallbacks");
  if (func == nullptr) {
    return false;
  }
  return func(funcBufferRequested, funcBufferCompleted) == MSPTI_SUCCESS;
}

bool MsptiActivityFlushAll(uint32_t flag) {
  using Func = msptiResult (*)(uint32_t);
  static const auto func = resolveMsptiFunc<Func>("msptiActivityFlushAll");
  if (func == nullptr) {
    return false;
  }
  return func(flag) == MSPTI_SUCCESS;
}

bool MsptiActivityGetNextRecord(uint8_t* buffer, size_t validBufferSizeBytes, msptiActivity** record) {
  using Func = msptiResult (*)(uint8_t*, size_t, msptiActivity**);
  static const auto func = resolveMsptiFunc<Func>("msptiActivityGetNextRecord");
  if (func == nullptr) {
    return false;
  }
  return func(buffer, validBufferSizeBytes, record) == MSPTI_SUCCESS;
}

bool MsptiActivityPushExternalCorrelationId(msptiExternalCorrelationKind kind, uint64_t id) {
  using Func = msptiResult (*)(msptiExternalCorrelationKind, uint64_t);
  static const auto func = resolveMsptiFunc<Func>("msptiActivityPushExternalCorrelationId");
  if (func == nullptr) {
    return false;
  }
  return func(kind, id) == MSPTI_SUCCESS;
}

bool MsptiActivityPopExternalCorrelationId(msptiExternalCorrelationKind kind, uint64_t* lastId) {
  using Func = msptiResult (*)(msptiExternalCorrelationKind, uint64_t*);
  static const auto func = resolveMsptiFunc<Func>("msptiActivityPopExternalCorrelationId");
  if (func == nullptr) {
    return false;
  }
  return func(kind, lastId) == MSPTI_SUCCESS;
}

bool MsptiSubscribe(msptiSubscriberHandle* subscriber) {
  using Func = msptiResult (*)(msptiSubscriberHandle*, msptiCallbackFunc, void*);
  static const auto func = resolveMsptiFunc<Func>("msptiSubscribe");
  if (func == nullptr) {
    return false;
  }
  return func(subscriber, nullptr, nullptr) == MSPTI_SUCCESS;
}

bool MsptiUnsubscribe(msptiSubscriberHandle subscriber) {
  using Func = msptiResult (*)(msptiSubscriberHandle);
  static const auto func = resolveMsptiFunc<Func>("msptiUnsubscribe");
  if (func == nullptr) {
    return false;
  }
  return func(subscriber) == MSPTI_SUCCESS;
}

} // namespace native
} // namespace at_npu
