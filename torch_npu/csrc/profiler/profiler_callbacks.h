#pragma once

#include <string>

#include "torch_npu/csrc/core/npu/NPUMacros.h"

namespace torch_npu {
namespace profiler {

namespace python_tracer {

enum class Command { kStartOne = 0, kStartAll, kStop, kStopOne, kClear, kStartGC, kStopGC, kStartFlops, kStopFlops };
using CallFn = bool (*)(Command, const std::string&);
C10_NPU_API void registerFunctions(CallFn call);

bool call(Command c, const std::string& frameworkPath = {});

} // namespace python_tracer

} // namespace profiler
} // namespace torch_npu
