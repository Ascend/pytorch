#include <atomic>
#include <torch/csrc/python_headers.h>
#include <torch/csrc/utils/object_ptr.h>
#include <torch/csrc/Exceptions.h>
#include "torch_npu/csrc/utils/LazyInit.h"
#include "torch_npu/csrc/core/npu/PythonLazyInitBridge.h"

namespace torch_npu {
namespace utils {

static std::atomic<bool> npu_run_yet{false};

void npu_lazy_init() {
  if (npu_run_yet.load(std::memory_order_acquire)) {
    return;
  }

  pybind11::gil_scoped_acquire g;
  if (npu_run_yet.load(std::memory_order_acquire)) {
    return;
  }

  auto module = THPObjectPtr(PyImport_ImportModule("torch_npu.npu"));
  if (!module) {
    throw python_error();
  }
  auto res = THPObjectPtr(PyObject_CallMethod(module.get(), "_lazy_init", ""));
  if (!res) {
    throw python_error();
  }

  // A deferred callback can re-enter _lazy_init and return before the outer
  // call finishes. Only publish success once all callbacks have completed.
  auto initialized = THPObjectPtr(PyObject_CallMethod(module.get(), "is_initialized", ""));
  if (!initialized) {
    throw python_error();
  }
  if (initialized.get() == Py_True) {
    npu_run_yet.store(true, std::memory_order_release);
  }
}

void npu_set_run_yet_variable_to_false() {
  npu_run_yet.store(false, std::memory_order_release);
}

void initializePythonRuntimeAdapter() {
  c10_npu::impl::registerPythonLazyInit(&npu_lazy_init);
}

} // namespace utils
} // namespace torch_npu
