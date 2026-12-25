# Overview

This document describes the support status and restrictions of native APIs of PyTorch 2.10.0 on the Ascend NPU. For details about how to use native APIs of PyTorch 2.10.0, see the [PyTorch Community Documentation](https://pytorch.org/docs/2.10/).

> [!NOTE]
>
> - If an API has "Constraints & Notes", it means that the support level of the API on the Ascend NPU differs from the native version. Refer to the specific notes to ensure compatibility with the Ascend NPU platform.
> - Some APIs exist in the [PyTorch Community Documentation](https://pytorch.org/docs/2.10/) but are not included in this support list. These APIs have not been verified yet. Use them with caution. We will continue the verification work and update the document upon completion.
> - Product support scope: This document only provides verified product information. Unverified products are temporarily excluded.

## Version Inheritance and Compatibility Notes

The scope of this list is based on the APIs listed in the PyTorch 2.10.0 upstream documentation. The API support status of each product is determined based on the test results of this version on the corresponding Ascend NPU products. APIs that have been listed in the upstream documentation but are not included in this list have not yet been verified on Ascend NPUs.

- PyTorch 2.9 has removed the legacy ONNX export interfaces `torch.onnx.dynamo_export`, `ExportOptions`, `enable_fake_mode`, `OnnxRegistry`, `DiagnosticOptions`, and `is_onnxrt_backend_supported`, as well as the legacy verification interfaces in `torch.onnx.verification`. These interfaces are no longer listed in this document. For export, use `torch.onnx.export`; for verification, use `torch.onnx.verification.verify_onnx_program`.
- Since 2.9, `torch.onnx.export` uses `dynamo=True` by default. If the legacy TorchScript export behavior is required, set `dynamo=False` explicitly.
- PyTorch 2.10 has deprecated the `dynamic_axes` parameter of `torch.onnx.export`. When exporting with `dynamo=True`, you are advised to set dynamic dimensions through `dynamic_shapes`. When exporting with `dynamo=False` to retain TorchScript export, dynamic axes are still set through `dynamic_axes`. `torch.profiler._KinetoProfile.export_memory_timeline` has also been deprecated.

Basis of version changes: [PyTorch 2.9 Release Notes](https://github.com/pytorch/pytorch/releases/tag/v2.9.0) and [PyTorch 2.10 Release Notes](https://github.com/pytorch/pytorch/releases/tag/v2.10.0).
