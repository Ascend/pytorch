#include "NPUSHMEMSymmetricMemoryKernels.hpp"
#include <map>
#include <mutex>
#include "torch_npu/csrc/core/npu/NPUException.h"
#include "torch_npu/csrc/core/npu/interface/AclInterface.h"

extern "C" {
extern const unsigned char torch_npu_symm_image_start[];
extern const unsigned char torch_npu_symm_image_end[];
}

namespace {
int32_t launch_kernel(const char* name, void** arguments, void* stream) {
  TORCH_CHECK(
      c10_npu::acl::IsExistAclrtLaunchKernelWithArgsArray(),
      "Failed to find function aclrtLaunchKernelWithArgsArray",
      PTA_ERROR(ErrCode::NOT_FOUND));
  aclrtContext context = nullptr;
  auto error = aclrtGetCurrentContext(&context);
  if (error != ACL_SUCCESS) {
    return error;
  }
  aclrtBinHandle image = nullptr;
  {
    // Keep one registration per context alive for asynchronous streams until ACL teardown.
    static std::mutex mutex;
    static std::map<aclrtContext, aclrtBinHandle> images;
    std::lock_guard<std::mutex> lock(mutex);
    auto it = images.find(context);
    if (it == images.end()) {
      const size_t size = reinterpret_cast<uintptr_t>(torch_npu_symm_image_end) -
          reinterpret_cast<uintptr_t>(torch_npu_symm_image_start);
      error = c10_npu::acl::AclrtBinaryLoadFromData(torch_npu_symm_image_start, size, nullptr, &image);
      if (error != ACL_SUCCESS) {
        return error;
      }
      images.emplace(context, image);
    } else {
      image = it->second;
    }
  }
  aclrtFuncHandle function = nullptr;
  error = c10_npu::acl::AclrtBinaryGetFunction(image, name, &function);
  if (error != ACL_SUCCESS) {
    return error;
  }
  aclrtLaunchKernelAttr attribute{};
  attribute.id = ACL_RT_LAUNCH_KERNEL_ATTR_DYN_UBUF_SIZE;
  attribute.value.dynUBufSize = 0;
  aclrtLaunchKernelCfg config{&attribute, 1};
  return c10_npu::acl::AclrtLaunchKernelWithArgsArray(function, 1, stream, &config, arguments);
}
} // namespace

namespace c10d {
namespace symmetric_memory {

size_t get_npushmem_barrier_workspace_size(int world_size) {
  return static_cast<size_t>(world_size) * sizeof(PeerState);
}

int32_t launch_npushmem_put_signal(
    void* signal_pad,
    uint64_t signal_index,
    uint64_t timeout_ms,
    void* stream) {
  void* arguments[] = {&signal_pad, &signal_index, &timeout_ms};
  return launch_kernel("npushmem_put_signal", arguments, stream);
}

int32_t launch_npushmem_wait_signal(
    void* signal_pad,
    uint64_t signal_index,
    uint64_t timeout_ms,
    void* stream) {
  void* arguments[] = {&signal_pad, &signal_index, &timeout_ms};
  return launch_kernel("npushmem_wait_signal", arguments, stream);
}

int32_t launch_npushmem_barrier(
    void** signal_pads,
    void* peer_states,
    int channel,
    int rank,
    int world_size,
    uint64_t timeout_ms,
    void* stream) {
  void* arguments[] = {&signal_pads, &peer_states, &channel, &rank, &world_size, &timeout_ms};
  return launch_kernel("npushmem_barrier", arguments, stream);
}

const NPUSHMEMSignalKernels torch_npu_symm_signal_kernels{
    get_npushmem_barrier_workspace_size, launch_npushmem_put_signal, launch_npushmem_wait_signal, launch_npushmem_barrier};

} // namespace symmetric_memory
} // namespace c10d
