# Shared Libraries in the TorchNPU Installation Package

## Shared Libraries

The TorchNPU installation package contains the following major shared libraries:

- `libtorch_npu.so` provides the public C++ interface of TorchNPU.
- `libtorch_npu_python.so` provides the Python bindings and related adaptation functions of TorchNPU. You can use the Python interface of TorchNPU through `import torch_npu`.

## Project Configuration

When developing with TorchNPU, Python-related shared libraries are linked according to the following rules.

- When directly referencing symbols exported by PyTorch's `libtorch_python.so`, you need to explicitly link this library.
- When directly referencing symbols exported by TorchNPU's `libtorch_npu_python.so`, you need to explicitly link this library. This library depends on `libtorch_python.so` at runtime.

If an existing project relied on `libtorch_npu.so` to provide or indirectly introduce the preceding symbols before upgrading TorchNPU, you need to update the link configuration according to the preceding rules after the upgrade.
