#include <atomic>
#include <mutex>

#include "torch_npu/csrc/core/npu/DeviceUtils.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/NPUException.h"
#include "torch_npu/csrc/core/npu/NPUFunctions.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/interface/AclInterface.h"
#include "torch_npu/csrc/core/npu/NPURecovery.h"

namespace c10_npu {
namespace {

std::atomic<bool> npu_data_unsafe_flag{false};
std::mutex flag_write_mutex;

} // namespace

bool get_npu_data_unsafe_flag() {
  return npu_data_unsafe_flag.load();
}

void set_npu_data_unsafe_flag(bool flag) {
  // Keep updates and their log messages in order without locking readers.
  std::lock_guard<std::mutex> lock(flag_write_mutex);
  npu_data_unsafe_flag.store(flag);
  ASCEND_LOGI("Set npu data unsafe flag to %d", flag);
  return;
}

void check_npu_tensor_is_safe(const at::Tensor& self) {
  if (!torch_npu::utils::is_npu(self)) {
    return;
  }
  bool is_safe = NPUCachingAllocator::checkBlockIsSafe(self.storage().data_ptr());
  TORCH_CHECK(is_safe, "There is unsafe data in the input tensor.", PTA_ERROR(ErrCode::VALUE));
  return;
}

void check_npu_tensor_is_safe(const c10::optional<at::Tensor>& self) {
  if (!self.has_value() or !torch_npu::utils::is_npu(self.value())) {
    return;
  }
  bool is_safe = NPUCachingAllocator::checkBlockIsSafe(self.value().storage().data_ptr());
  TORCH_CHECK(is_safe, "There is unsafe data in the input tensor.", PTA_ERROR(ErrCode::VALUE));
  return;
}

void check_npu_tensor_is_safe(const at::TensorList& self) {
  for (const auto& s : self) {
    check_npu_tensor_is_safe(s);
  }
  return;
}

void check_npu_tensor_is_safe(const at::ITensorListRef& self) {
  auto materialized = self.materialize();
  for (const auto& materialized_t : materialized) {
    check_npu_tensor_is_safe(materialized_t.get());
  }
  return;
}

void check_npu_tensor_is_safe(const c10::List<c10::optional<at::Tensor>>& self) {
  for (const auto& s : self) {
    check_npu_tensor_is_safe(s);
  }
  return;
}

void update_npu_tensor_is_safe(const at::Tensor& self) {
  if (!torch_npu::utils::is_npu(self)) {
    return;
  }
  return NPUCachingAllocator::updateBlockToSafe(self.storage().data_ptr());
}

void update_npu_tensor_is_safe(const at::TensorList& self) {
  for (const auto& s : self) {
    update_npu_tensor_is_safe(s);
  }
  return;
}

void check_and_update_npu_tensor_for_copy(const at::Tensor& dst, const at::Tensor& src) {
  check_npu_tensor_is_safe(src);
  update_npu_tensor_is_safe(dst);
  return;
}

void check_and_update_npu_tensor_for_copy(const at::TensorList& dsts, const at::TensorList& srcs) {
  check_npu_tensor_is_safe(srcs);
  update_npu_tensor_is_safe(dsts);
  return;
}

} // namespace c10_npu

extern "C" int torch_npu_set_device(int device_id) {
  try {
    int ret = c10_npu::SetDevice(device_id);
    ASCEND_LOGI("NPU set device, device is %d, ret is %d.", device_id, ret);
    return (ret == 0) ? 0 : 1;
  } catch (const std::exception& e) {
    ASCEND_LOGE("NPU set device failed, device is %d, error is %s.", device_id, e.what());
    return 1;
  }
}

extern "C" int torch_npu_stop_device(int device_id) {
  c10_npu::setDefaultStreamsStatus(device_id, c10_npu::RepoStatus::STOP_EXIT);
  ASCEND_LOGI("NPU stop device start, device is %d.", device_id);
  int ret = c10_npu::acl::AclrtDeviceTaskAbort(device_id);
  ASCEND_LOGI("NPU stop device end, device is %d, ret is %d.", device_id, ret);
  return (ret == 0) ? 0 : 1;
}
