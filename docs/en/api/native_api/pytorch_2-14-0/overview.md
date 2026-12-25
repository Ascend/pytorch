# Overview

This document describes the support status and constraints of the PyTorch 2.14.0 native APIs on Ascend NPU. For details on how to use the PyTorch 2.14.0 native APIs, see [PyTorch Community Documentation](https://pytorch.org/docs/2.14/).

> [!NOTE]
>
> - If an API has "Constraints & Notes", it means that the support level of the API on the Ascend NPU differs from the native version. Refer to the specific notes to ensure compatibility with the Ascend NPU platform.
> - Some APIs exist in the [PyTorch Community Documentation](https://pytorch.org/docs/2.14/) but are not included in this support list. These APIs have not been verified yet. Use them with caution. We will continue the verification work and update the document upon completion.
> - Product support scope: This document only provides verified product information. Unverified products are temporarily excluded.

## Version Inheritance and Compatibility Notes

The scope of this list is based on the APIs listed in the PyTorch 2.14.0 upstream documentation. The API support status of each product is determined based on the test results of this version on the corresponding Ascend NPU products. APIs that have been listed in the upstream documentation but are not included in this list have not yet been verified on Ascend NPUs.

- PyTorch 2.14 has removed the implementations of `torch.qr`, `torch.Tensor.qr`, `torch.cholesky`, and `torch.Tensor.cholesky`; calling them will report an error. This list removes the original `torch.qr` entry; use `torch.linalg.qr` or `torch.linalg.cholesky` instead. For `torch.linalg.qr`, `mode="reduced"` corresponds to the original `some=True`, and `mode="complete"` corresponds to the original `some=False`. The upper triangular result of Cholesky can be obtained through `torch.linalg.cholesky(A).mH`.
- `torch.profiler.profile` and `torch.autograd.profiler.profile` have removed the `use_cuda` parameter; use `activities` and `use_device` respectively to select the device. `with_modules` is used to record the module hierarchy in supported scenarios. `with_stack=True` records the call stack, which can be used to locate the calling position of an operator.

Version change basis: [PyTorch 2.14 Release Notes](https://github.com/pytorch/pytorch/releases/tag/v2.14.0).
