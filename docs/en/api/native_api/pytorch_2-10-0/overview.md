# Overview

This document describes the support status and restrictions of native APIs of PyTorch 2.10.0 on the Ascend NPU. For details about how to use native APIs of PyTorch 2.10.0, see the [PyTorch Community Documentation](https://pytorch.org/docs/2.10/).

> [!NOTE]
>
> - If an API has "Constraints & Notes", it means that the support level of the API on the Ascend NPU differs from the native version. Refer to the specific notes to ensure compatibility with the Ascend NPU platform.
> - This support list is based on the [PyTorch Community Documentation](https://pytorch.org/docs/2.10/). Interfaces not listed in the community documentation are outside the scope of this list; APIs that exist in the community documentation but are not included in this list have not been verified. Use them with caution. We will update the document after verification is complete.
> - Product support scope: This document only provides verified product information. Unverified products are temporarily excluded.

## Version Compatibility Notes

This list is based on the APIs listed in the PyTorch 2.10.0 upstream documentation, and the API support status of each product is determined by the test results of this version on the corresponding Ascend NPU products. APIs listed in the upstream documentation but not included in this list have not been verified on the Ascend NPU.

- PyTorch 2.9 has removed the legacy ONNX export interfaces `torch.onnx.dynamo_export`, `ExportOptions`, `enable_fake_mode`, `OnnxRegistry`, `DiagnosticOptions`, and `is_onnxrt_backend_supported`, as well as the legacy verification interfaces in `torch.onnx.verification`. These interfaces are no longer listed in this document. For export, use `torch.onnx.export`; for verification, use `torch.onnx.verification.verify_onnx_program`.
- Since 2.9, `torch.onnx.export` uses `dynamo=True` by default. If the legacy TorchScript export behavior is required, set `dynamo=False` explicitly.
- PyTorch 2.10 has deprecated the `dynamic_axes` parameter of `torch.onnx.export`. When exporting with `dynamo=True`, set dynamic dimensions via `dynamic_shapes`. When using `dynamo=False` for TorchScript export, dynamic axes are still set via `dynamic_axes`. `torch.profiler._KinetoProfile.export_memory_timeline` is also deprecated.

Basis of version changes: [PyTorch 2.9 Release Notes](https://github.com/pytorch/pytorch/releases/tag/v2.9.0) and [PyTorch 2.10 Release Notes](https://github.com/pytorch/pytorch/releases/tag/v2.10.0).
