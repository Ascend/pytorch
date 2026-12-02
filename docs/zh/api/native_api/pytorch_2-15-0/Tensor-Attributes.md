# Tensor Attributes

> [!NOTE]
>
> - 若API标注有“限制与说明”，表示该API在昇腾NPU上的支持度和原生版本存在差异，请务必查阅具体说明，以确保适配昇腾NPU平台。
> - 本支持清单的范围以[PyTorch社区文档](https://docs.pytorch.org/docs/2.15/)为准，社区文档中未列出的接口不在本清单范围内；已在社区文档中存在但未收录于本清单的API尚未验证，请谨慎使用，我们将在验证完成后更新文档。
> - 产品支持范围说明：文档中仅提供已验证的产品信息，未经过验证的产品暂不纳入。
> - 目录下罗列的模块和原生文档一致，对于模块的相关说明请查看原生文档[LINK](https://docs.pytorch.org/docs/2.15/tensor_attributes.html)。

<div style="border:1px solid #d1d5da;margin:10px 0;padding:16px 20px;background-color:#f3f4f5;border-radius:.25rem">
<div style="margin: 8px 0"><font size="5"><b>目录</b></font></div>

- [torch.dtype](#torchdtype)
- [torch.device](#torchdevice)
- [torch.layout](#torchlayout)
- [torch.memory_format](#torchmemory_format)

</div>

<div style="display:none;">

## &#8203;Tensor Attributes

</div>

## torch.dtype

### torch.dtype

<div style="margin-left: 2em">

**原生文档**：[torch.dtype](https://docs.pytorch.org/docs/2.15/tensor_attributes.html#torch.dtype)

**产品支持情况**：

<!-- npu="910b" id1 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2 -->
<!-- npu="950" id3 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id3 -->

</div>

## torch.device

### torch.device

<div style="margin-left: 2em">

**原生文档**：[torch.device](https://docs.pytorch.org/docs/2.15/tensor_attributes.html#torch.device)

**产品支持情况**：

<!-- npu="910b" id4 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id4 -->
<!-- npu="A3" id5 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id5 -->
<!-- npu="950" id6 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id6 -->

</div>

## torch.layout

### torch.layout

<div style="margin-left: 2em">

**原生文档**：[torch.layout](https://docs.pytorch.org/docs/2.15/tensor_attributes.html#torch.layout)

**产品支持情况**：

<!-- npu="910b" id7 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id7 -->
<!-- npu="A3" id8 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id8 -->
<!-- npu="950" id9 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id9 -->

</div>

## torch.memory_format

### <code><i>class</i></code> torch.memory_format

<div style="margin-left: 2em">

**原生文档**：[torch.memory_format](https://docs.pytorch.org/docs/2.15/tensor_attributes.html#torch.memory_format)

**产品支持情况**：

<!-- npu="910b" id10 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id10 -->
<!-- npu="A3" id11 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id11 -->
<!-- npu="950" id12 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id12 -->

**限制与说明**：

- NPU的memory_format仅支持`torch.contiguous_format`和`torch.preserve_format`；`torch.preserve_format`用于`clone`/`empty_like`等保留输入布局，不用于`torch.empty()`。
- `torch.channels_last`、`torch.channels_last_3d`在NPU上不支持。

</div>
