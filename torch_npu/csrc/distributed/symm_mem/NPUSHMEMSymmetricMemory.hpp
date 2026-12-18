#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <c10/core/Allocator.h>
#include <torch/csrc/distributed/c10d/symm_mem/SymmetricMemory.hpp>
#include "torch_npu/csrc/_compat/version.h"
#include "torch_npu/csrc/distributed/symm_mem/NPUSHMEMInterface.h"
#include "torch_npu/csrc/logging/LogContext.h"

namespace c10d {
namespace symmetric_memory {

inline std::shared_ptr<npu_logging::Logger>& GetSymmMemLogger() {
  static std::shared_ptr<npu_logging::Logger> logger = npu_logging::logging().getLogger("torch_npu.symmetric_memory");
  return logger;
}

#define TORCH_NPU_SYMMEM_LOGD(format, ...)                                             \
  do {                                                                                 \
    TORCH_NPU_LOGD(c10d::symmetric_memory::GetSymmMemLogger(), format, ##__VA_ARGS__); \
    ASCEND_LOGD(format, ##__VA_ARGS__);                                                \
  } while (0);

struct NPUSHMEMAllocation {
  // The signal pad starts at alloc_base; the user buffer starts at
  // alloc_base + buffer_offset. Only alloc_base may be passed to Aclshmem_free.
  void* alloc_base;
  size_t buffer_size;
  size_t buffer_offset;
  int device_idx;

  NPUSHMEMAllocation(void* alloc_base, size_t buffer_size, size_t buffer_offset, int device_idx)
      : alloc_base(alloc_base), buffer_size(buffer_size), buffer_offset(buffer_offset), device_idx(device_idx) {}

  bool contains(const void* ptr) const {
    auto ptr_int = reinterpret_cast<std::uintptr_t>(ptr);
    auto buffer_ptr = reinterpret_cast<std::uintptr_t>(alloc_base) + buffer_offset;
    // An empty buffer can still have a rendezvous cached at its base.
    return ptr_int == buffer_ptr || (ptr_int > buffer_ptr && ptr_int - buffer_ptr < buffer_size);
  }

  ~NPUSHMEMAllocation();
};

class NPUSHMEMSymmetricMemory : public SymmetricMemory {
 public:
  NPUSHMEMSymmetricMemory(std::shared_ptr<NPUSHMEMAllocation> allocation, const std::string& group_name);

  ~NPUSHMEMSymmetricMemory() override;

  std::vector<void*> get_buffer_ptrs() override;
  std::vector<void*> get_signal_pad_ptrs() override;
  void** get_buffer_ptrs_dev() override;
  void** get_signal_pad_ptrs_dev() override;
  size_t get_buffer_size() override;
  size_t get_offset() override;

  bool has_multicast_support() override;
  void* get_multicast_ptr() override;

  void barrier(int channel, size_t timeout_ms) override;
  void put_signal(int dst_rank, int channel, size_t timeout_ms) override;
  void wait_signal(int src_rank, int channel, size_t timeout_ms) override;

  int get_rank() override;
#if TORCH_NPU_VERSION_GE(2, 16)
  // COMPAT(>= 2.16): SymmetricMemory gained get_group_name() in PyTorch 2.16.
  // CAN REMOVE guard when MIN_SUPPORTED >= (2, 16).
  std::string get_group_name() override {
    return group_name_;
  }
#endif
  int get_world_size() override;
  c10::Device get_device() override;

  const std::vector<int>& get_rank_to_global_rank() override;

 private:
  std::shared_ptr<NPUSHMEMAllocation> allocation_;
  size_t buffer_size_;
  std::vector<void*> buffers_;
  std::vector<void*> signal_pads_;
  int device_idx_;
  int rank_;
  int world_size_;
  // Own only the device pointer tables, not the SHMEM block they reference.
  // The allocation synchronizes its device before releasing the SHMEM block.
  c10::DataPtr buffers_dev_owner_;
  c10::DataPtr signal_pads_dev_owner_;
  void** buffers_dev_ = nullptr;
  void** signal_pads_dev_ = nullptr;
  std::string group_name_;
};

class NPUSHMEMSymmetricMemoryAllocator : public SymmetricMemoryAllocator {
 public:
  void* alloc(size_t size, int device_idx, const std::optional<std::string>& group_name) override;

  void free(void* ptr) override;

  size_t get_alloc_size(void* ptr) override;

  c10::intrusive_ptr<SymmetricMemory> rendezvous(void* ptr, const std::optional<std::string>& group_name) override;

  bool has_multicast_support(int device_idx) override;

  c10::DeviceType supported_device_type() override;

  std::string name() override;

 private:
  std::mutex mutex_;
  std::unordered_map<void*, std::shared_ptr<NPUSHMEMAllocation>> allocations_;
  std::map<std::pair<void*, std::string>, c10::intrusive_ptr<SymmetricMemory>> symm_mems_;
};

} // namespace symmetric_memory
} // namespace c10d
