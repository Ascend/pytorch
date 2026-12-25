#include <atomic>
#include "torch_npu/csrc/core/NPUStorageImpl.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"

namespace torch_npu {

NPUStorageImpl::NPUStorageImpl(
    use_byte_size_t use_byte_size,
    size_t size_bytes,
    at::DataPtr data_ptr,
    at::Allocator* allocator,
    bool resizable)
    : c10::StorageImpl(use_byte_size, size_bytes, at::DataPtr(std::move(data_ptr)), allocator, resizable) {
  // All storage instances share this sequence. ID allocation needs only uniqueness.
  static std::atomic<uint64_t> next_id{0};
  unique_id_ = next_id.fetch_add(1, std::memory_order_relaxed);
}

void NPUStorageImpl::release_resources() {
  StorageImpl::release_resources();
}

c10::intrusive_ptr<c10::StorageImpl> make_npu_storage_impl(
    c10::StorageImpl::use_byte_size_t,
    c10::SymInt size_bytes,
    c10::DataPtr data_ptr,
    c10::Allocator* allocator,
    bool resizable) {
  int64_t size = size_bytes.as_int_unchecked();
  TORCH_CHECK(size >= 0, "Size bytes must be non-negative, but got ", size);

  if (data_ptr == nullptr) {
    if (size == 0 && allocator != nullptr) {
      data_ptr = allocator->allocate(size);
    } else if (size > 0 && allocator != nullptr) {
      data_ptr = allocator->allocate(size);
      TORCH_CHECK(data_ptr, "Get data_ptr failed", PTA_ERROR(ErrCode::PARAM));
    } else if (size > 0) {
      TORCH_CHECK(!resizable, "Unbacked npu storage must not be resizable", PTA_ERROR(ErrCode::PARAM));
      TORCH_CHECK(
          data_ptr.device().is_privateuseone(),
          "Unbacked npu storage must carry an npu device",
          PTA_ERROR(ErrCode::PARAM));
    }
  }

  // Correctly create NPUStorageImpl object.
  c10::intrusive_ptr<c10::StorageImpl> npu_storage_impl = c10::make_intrusive<NPUStorageImpl>(
      c10::StorageImpl::use_byte_size_t(), size_bytes.as_int_unchecked(), std::move(data_ptr), allocator, resizable);
  // There is no need to consider the NPUStorageDesc information, it will be
  // carried out in the subsequent processing.
  return npu_storage_impl;
}

} // namespace torch_npu
