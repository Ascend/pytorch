# 概述

本文档介绍PyTorch 2.14.0版本原生API在昇腾NPU上的支持情况与限制说明，PyTorch 2.14.0版本原生API具体使用方法请参考[PyTorch原生文档](https://pytorch.org/docs/2.14/)。

> [!NOTE]
>
> - 若API标注有“限制与说明”，表示该API在昇腾NPU上的支持度和原生版本存在差异，请务必查阅具体说明，以确保适配昇腾NPU平台。
> - 本支持清单的范围以[PyTorch原生文档](https://pytorch.org/docs/2.14/)为准，原生文档中未列出的接口不在本清单范围内；已在原生文档中存在但未收录于本清单的API尚未验证，请谨慎使用，我们将在验证完成后更新文档。
> - 产品支持范围说明：文档中仅提供已验证的产品信息，未经过验证的产品暂不纳入。

## 版本兼容性说明

本清单的收录范围以PyTorch 2.14.0上游文档中列出的API为准，各产品的API支持情况根据该版本在对应昇腾NPU产品上的测试结果确定。上游文档中已列出但本清单未收录的API尚未在昇腾NPU上验证。

- 2.14已移除`torch.qr`、`torch.Tensor.qr`、`torch.cholesky`和`torch.Tensor.cholesky`的实现，调用会报错。本清单移除原有的`torch.qr`条目；请使用`torch.linalg.qr`或`torch.linalg.cholesky`。`torch.linalg.qr`通过`mode="reduced"`对应原`some=True`，通过`mode="complete"`对应原`some=False`；Cholesky上三角结果可通过`torch.linalg.cholesky(A).mH`获取。
- `torch.profiler.profile`和`torch.autograd.profiler.profile`已移除`use_cuda`参数，分别使用`activities`和`use_device`选择设备；`with_modules`用于记录受支持场景下的模块层级。`with_stack=True`记录调用栈，可用来定位算子的调用位置。

版本变更依据：[PyTorch 2.14发布说明](https://github.com/pytorch/pytorch/releases/tag/v2.14.0)。
