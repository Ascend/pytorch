# 概述

介绍PyTorch 2.10.0版本原生API在昇腾NPU上的支持情况与限制说明，PyTorch 2.10.0版本原生API具体使用方法请参考[PyTorch社区文档](https://pytorch.org/docs/2.10/)。

> [!NOTE]
>
> - 若API标注有“限制与说明”，表示该API在昇腾NPU上的支持度和原生版本存在差异，请务必查阅具体说明，以确保适配昇腾NPU平台。
> - 本支持清单的范围以[PyTorch社区文档](https://pytorch.org/docs/2.10/)为准，社区文档中未列出的接口不在本清单范围内；已在社区文档中存在但未收录于本清单的API尚未验证，请谨慎使用，我们将在验证完成后更新文档。
> - 产品支持范围说明：文档中仅提供已验证的产品信息，未经过验证的产品暂不纳入。

## 版本兼容性说明

本清单的收录范围以PyTorch 2.10.0上游文档中列出的API为准，各产品的API支持情况根据该版本在对应昇腾NPU产品上的测试结果确定。上游文档中已列出但本清单未收录的API尚未在昇腾NPU上验证。

- PyTorch 2.9已移除旧版ONNX导出接口`torch.onnx.dynamo_export`、`ExportOptions`、`enable_fake_mode`、`OnnxRegistry`、`DiagnosticOptions`和`is_onnxrt_backend_supported`，以及`torch.onnx.verification`中的旧验证接口。本清单不再列出这些接口；导出请使用`torch.onnx.export`，验证请使用`torch.onnx.verification.verify_onnx_program`。
- `torch.onnx.export`从2.9起默认使用`dynamo=True`；需要沿用旧TorchScript导出行为时应显式设置`dynamo=False`。
- PyTorch 2.10已将`torch.onnx.export`的`dynamic_axes`标记为弃用。使用`dynamo=True`导出时，建议通过`dynamic_shapes`设置动态维度。使用`dynamo=False`沿用TorchScript导出时，动态轴仍通过`dynamic_axes`设置。`torch.profiler._KinetoProfile.export_memory_timeline`也已弃用。

版本变更依据：[PyTorch 2.9发布说明](https://github.com/pytorch/pytorch/releases/tag/v2.9.0)、[PyTorch 2.10发布说明](https://github.com/pytorch/pytorch/releases/tag/v2.10.0)。
