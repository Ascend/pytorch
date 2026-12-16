#pragma once

#include <array>
#include <filesystem>
#include <optional>

#include <torch/csrc/inductor/aoti_runtime/interface.h>
#include <torch_npu/csrc/inductor/aoti_runtime/model.h>

#include <c10/util/generic_math.h>
#include <torch/csrc/inductor/aoti_runtime/scalar_to_tensor.h>
using half = at::Half;
using bfloat16 = at::BFloat16;

// Round up to the nearest multiple of 64.
//
// Defined as a template so that a translation unit which also pulls torch's
// cpp_wrapper/<device>.h (and therefore torch's non-template
// `inline int64_t align(int64_t)`) does not end up with a redefinition: the
// template and the plain function are two different entities and both compute
// the same value, so whichever one the generated code resolves to is fine.
template <typename T>
constexpr int64_t align(T nbytes) {
  return (static_cast<int64_t>(nbytes) + 64 - 1) & -64;
}
