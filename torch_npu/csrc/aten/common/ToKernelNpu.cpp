#include <cstdlib>
#include <cstring>

#include <ATen/ATen.h>
#include <ATen/NativeFunctions.h>
#include <c10/core/MemoryFormat.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <c10/util/Optional.h>

#include <torch_npu/csrc/aten/CustomFunctions.h>
#include <torch_npu/csrc/aten/NPUNativeFunctions.h>
#include <torch_npu/csrc/framework/FormatHelper.h>
#include <torch_npu/csrc/framework/utils/OpAdapter.h>
#include <torch_npu/csrc/core/npu/NpuVariables.h>

namespace at_npu {
namespace native {

// Take a c10::Device that may not have device_index set (i.e., having it as -1
// representing the current device) and return the corresponding c10::Device
// according to the actual device at the time of this function call.  No-op
// if the device_index is set.
static inline c10::Device ensure_has_index(c10::Device device) {
  if (device.is_cpu() || device.has_index()) {
    return device;
  }
  const c10::impl::DeviceGuardImplInterface* impl = c10::impl::getDeviceGuardImpl(device.type());
  return impl->getDevice();
}

at::Tensor NPUNativeFunctions::_to_copy(
    const at::Tensor& self,
    c10::optional<at::ScalarType> dtype,
    c10::optional<c10::Layout> layout,
    c10::optional<c10::Device> device,
    c10::optional<bool> pin_memory,
    bool non_blocking,
    c10::optional<c10::MemoryFormat> optional_memory_format) {
  auto soc_version = c10_npu::GetSocVersion();
  // read the switch only once per process, following the FORCE_OVERFLOW_CHECK pattern
  static const bool enable_double = []() -> bool {
    const char* env_val = std::getenv("TORCH_NPU_ENABLE_DOUBLE");
    return env_val != nullptr && std::strcmp(env_val, "1") == 0;
  }();
  // converting double to float type is kept unless TORCH_NPU_ENABLE_DOUBLE=1
  // is set on Ascend950 and later devices
  if (!(enable_double && soc_version >= c10_npu::SocVersion::Ascend950)) {
    if (dtype.has_value() && !layout.has_value() && !device.has_value()) {
      // _to_copy is used by to(..., copy=True). Same dtype tensors must
      // still fall through to the existing copy path instead of returning self.
      if (self.dtype() != dtype) {
        if (dtype == at::ScalarType::Double) {
          TORCH_NPU_WARN_ONCE(
              "Device do not support double dtype now, "
              "dtype cast replace with float. "
              "Set env TORCH_NPU_ENABLE_DOUBLE=1 on Ascend950 and later "
              "devices to disable the downcast.");
        }
        dtype = (dtype == at::ScalarType::Double) ? at::ScalarType::Float : dtype;
      }
    }
  }

  c10::TensorOptions options_ = c10::TensorOptions().dtype(dtype).layout(layout).device(device);

  auto options = self.options().merge_in(options_);

  if (layout.has_value()) {
    TORCH_CHECK(
        self.layout() == layout.value(),
        "to(options) doesn't support converting to a different layout, "
        "but got self.layout being ",
        self.layout(),
        " and options.layout set as ",
        layout.value(),
        OPS_ERROR(ErrCode::NOT_SUPPORT));
  }

  if (device.has_value()) {
    options = options.device(ensure_has_index(device.value()));
  }

  if (optional_memory_format.has_value()) {
    TORCH_CHECK(
        optional_memory_format.value() == c10::MemoryFormat::Preserve ||
            optional_memory_format.value() == c10::MemoryFormat::Contiguous ||
            optional_memory_format.value() == c10::MemoryFormat::ChannelsLast ||
            optional_memory_format.value() == c10::MemoryFormat::ChannelsLast3d,
        "Only contiguous_format, preserve_format, channels_last or "
        "channels_last_3d is supported.",
        OPS_ERROR(ErrCode::NOT_SUPPORT));
    options = options.memory_format(optional_memory_format.value());
  } else {
    options = options.memory_format(c10::MemoryFormat::Preserve);
  }
  TORCH_CHECK(
      options.requires_grad_opt() == c10::nullopt,
      "to(options) expects unset requires_grad flag, but got "
      "options.requires_grad set as ",
      options.requires_grad(),
      OPS_ERROR(ErrCode::PARAM));

  bool pin_out = non_blocking && torch_npu::utils::is_npu(self) && options.device().is_cpu() &&
      (options.layout() == c10::kStrided);

  c10::MemoryFormat memory_format = options.memory_format_opt().value_or(c10::MemoryFormat::Contiguous);
  if (memory_format == c10::MemoryFormat::ChannelsLast) {
    TORCH_CHECK(self.dim() == 4, "required rank 4 tensor to use channels_last format", OPS_ERROR(ErrCode::PARAM));
    // channels_last is a stride contract on the logical NCHW view. Take the
    // canonical strides from c10 so degenerate size-1 and size-0 dimensions
    // match the CUDA/CPU result exactly; a permutation-built view collapses
    // those strides differently and breaks is_contiguous(channels_last).
    // See Note [Explicit nullopt MemoryFormat argument]
    auto strides = c10::get_channels_last_strides_2d(self.sizes());
    auto r = at::empty_strided(self.sizes(), strides, options.memory_format(c10::nullopt).pinned_memory(pin_out));
    if (self.numel() == 0) {
      // Nothing to move, and a copy_ over an empty tensor is pure overhead.
      return r;
    }
    r.copy_(self, non_blocking);
    return r;
  }
  if (memory_format == c10::MemoryFormat::ChannelsLast3d) {
    TORCH_CHECK(self.dim() == 5, "required rank 5 tensor to use channels_last_3d format", OPS_ERROR(ErrCode::PARAM));
    auto strides = c10::get_channels_last_strides_3d(self.sizes());
    auto r = at::empty_strided(self.sizes(), strides, options.memory_format(c10::nullopt).pinned_memory(pin_out));
    if (self.numel() == 0) {
      return r;
    }
    r.copy_(self, non_blocking);
    return r;
  }
  if (memory_format == c10::MemoryFormat::Preserve) {
    if (options.device().supports_as_strided()) {
      if (self.is_non_overlapping_and_dense()) {
        // Copy all strides
        auto r =
            at::empty_strided(self.sizes(), self.strides(), options.memory_format(c10::nullopt).pinned_memory(pin_out));
        // When source and destination share one dense non-overlapping
        // layout starting at offset 0, their element-to-address mapping is
        // identical, so the cast can run as a flat contiguous copy over the
        // storages instead of going through the strided path, which pays a
        // transpose into contiguous and a transpose back around the kernel.
        // The mapping only holds for strided, non-quantized tensors whose
        // physical layout is a base format on both sides: private formats
        // (e.g. NC1HWC0) hide a padded layout behind the logical strides.
        if (!self.is_contiguous() && self.storage_offset() == 0 && self.layout() == c10::kStrided &&
            !self.is_quantized() && FormatHelper::IsOpInputBaseFormat(self) && FormatHelper::IsOpInputBaseFormat(r)) {
          const auto numel = self.numel();
          if (numel == 0) {
            return r;
          }
          r.as_strided({numel}, {1}).copy_(self.as_strided({numel}, {1}), non_blocking);
          return r;
        }
        r.copy_(self, non_blocking);
        return r;
      } else if (!self.is_quantized() && self.layout() == c10::kStrided) {
        auto strides = at::infer_dense_strides(self.sizes(), self.strides());
        auto r = at::empty_strided(self.sizes(), strides, options.pinned_memory(pin_out));
        r.copy_(self, non_blocking);
        return r;
      } else {
        memory_format = self.suggest_memory_format();
      }
    } else {
      memory_format = self.suggest_memory_format();
    }
  }

  // See Note [Explicit nullopt c10::MemoryFormat argument]
  auto r = at::empty(self.sizes(), options.memory_format(memory_format).pinned_memory(pin_out), c10::nullopt);
  r.copy_(self, non_blocking);
  return r;
}

} // namespace native
} // namespace at_npu
