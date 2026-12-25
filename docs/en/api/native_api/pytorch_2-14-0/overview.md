# Overview

This document describes the support status and constraints of the PyTorch 2.14.0 native APIs on Ascend NPU. For details on how to use the PyTorch 2.14.0 native APIs, see [PyTorch Native Documentation](https://pytorch.org/docs/2.14/).

> [!NOTE]
>
> - If an API has "Constraints & Notes", it means that the support level of the API on the Ascend NPU differs from the native version. Refer to the specific notes to ensure compatibility with the Ascend NPU platform.
> - The scope of this support list is based on the [PyTorch Native Documentation](https://pytorch.org/docs/2.14/). APIs not listed in the native documentation are not covered by this list. APIs that exist in the native documentation but are not included in this list have not been verified yet; use them with caution. We will update the document once verification is complete.
> - Product support scope: This document only provides verified product information. Unverified products are temporarily excluded.

## Version Inheritance and Compatibility Notes

This support list is scoped to the APIs listed in the PyTorch 2.14.0 upstream documentation; the API support status for each product is determined by the test results of that version on the corresponding Ascend NPU product. APIs that are listed in the upstream documentation but not included in this list have not yet been verified on Ascend NPU.

- PyTorch 2.14 has removed the implementations of `torch.qr`, `torch.Tensor.qr`, `torch.cholesky`, and `torch.Tensor.cholesky`; calling them will report an error. This list removes the original `torch.qr` entry. Use `torch.linalg.qr` or `torch.linalg.cholesky` instead. `torch.linalg.qr` corresponds to the original `some=True` through `mode="reduced"` and to the original `some=False` through `mode="complete"`. The upper triangular result of Cholesky can be obtained through `torch.linalg.cholesky(A).mH`.
- `torch.profiler.profile` and `torch.autograd.profiler.profile` have removed the `use_cuda` parameter. Use `activities` and `use_device` respectively to select the device. `with_modules` is used to record the module hierarchy in supported scenarios. `with_stack=True` records the call stack, which can be used to locate the call position of an operator.

Version change basis: [PyTorch 2.14 Release Notes](https://github.com/pytorch/pytorch/releases/tag/v2.14.0).
