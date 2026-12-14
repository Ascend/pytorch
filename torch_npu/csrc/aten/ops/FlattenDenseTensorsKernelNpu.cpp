#include <ATen/NativeFunctions.h>
#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
namespace at_npu {
namespace native {
namespace {
torch_npu::NPUStorageImpl* try_get_npu_storage(const at::Tensor& t) {
  if (t.key_set().has(c10::DispatchKey::Python) || !t.has_storage()) {
    return nullptr;
  }
  return dynamic_cast<torch_npu::NPUStorageImpl*>(t.storage().unsafeGetStorageImpl());
}
at::Tensor flatten_one(const at::Tensor& t) {
  auto* npu_storage = try_get_npu_storage(t);
  if (npu_storage == nullptr) {
    return at::native::flatten_dense_tensors(at::TensorList{t});
  }
  return custom_ops::npu_format_cast(t, npu_storage->npu_desc_.origin_format_).contiguous().view({-1});
}
} // namespace
at::Tensor NPUNativeFunctions::flatten_dense_tensors(at::TensorList tensors) {
  if (tensors.size() == 1) {
    return flatten_one(tensors[0]);
  }
  return at::cat(c10::fmap(tensors, flatten_one));
}
} // namespace native
} // namespace at_npu
