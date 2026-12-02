# torch.distributed.tensor.parallel

> [!NOTE]
>
> - 若API标注有“限制与说明”，表示该API在昇腾NPU上的支持度和原生版本存在差异，请务必查阅具体说明，以确保适配昇腾NPU平台。
> - 本支持清单的范围以[PyTorch社区文档](https://docs.pytorch.org/docs/2.15/)为准，社区文档中未列出的接口不在本清单范围内；已在社区文档中存在但未收录于本清单的API尚未验证，请谨慎使用，我们将在验证完成后更新文档。
> - 产品支持范围说明：文档中仅提供已验证的产品信息，未经过验证的产品暂不纳入。
> - 目录下罗列的模块和原生文档一致，对于模块的相关说明请查看原生文档[LINK](https://docs.pytorch.org/docs/2.15/distributed.tensor.parallel.html)。

<div style="display:none;">

## &#8203;torch.distributed.tensor.parallel

</div>

### torch.distributed.tensor.parallel.parallelize_module

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.tensor.parallel.parallelize_module](https://docs.pytorch.org/docs/2.15/distributed.tensor.parallel.html#torch.distributed.tensor.parallel.parallelize_module)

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

### <code><i>class</i></code> torch.distributed.tensor.parallel.ColwiseParallel

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.tensor.parallel.ColwiseParallel](https://docs.pytorch.org/docs/2.15/distributed.tensor.parallel.html#torch.distributed.tensor.parallel.ColwiseParallel)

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

**限制与说明**：`input`仅支持bf16，fp16，fp32

</div>

### <code><i>class</i></code> torch.distributed.tensor.parallel.RowwiseParallel

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.tensor.parallel.RowwiseParallel](https://docs.pytorch.org/docs/2.15/distributed.tensor.parallel.html#torch.distributed.tensor.parallel.RowwiseParallel)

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

### <code><i>class</i></code> torch.distributed.tensor.parallel.SequenceParallel

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.tensor.parallel.SequenceParallel](https://docs.pytorch.org/docs/2.15/distributed.tensor.parallel.html#torch.distributed.tensor.parallel.SequenceParallel)

**产品支持情况**：

<!-- npu="910b" id22 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id22 -->
<!-- npu="A3" id23 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id23 -->
<!-- npu="950" id24 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id24 -->

</div>

<!-- npu="950" id27 -->
### <code><i>class</i></code> torch.distributed.tensor.parallel.PrepareModuleInput

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.tensor.parallel.PrepareModuleInput](https://docs.pytorch.org/docs/2.15/distributed.tensor.parallel.html#torch.distributed.tensor.parallel.PrepareModuleInput)

**产品支持情况**：

<!-- npu="950" id26 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id26 -->

</div>

<!-- end id27 -->

### <code><i>class</i></code> torch.distributed.tensor.parallel.PrepareModuleOutput

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.tensor.parallel.PrepareModuleOutput](https://docs.pytorch.org/docs/2.15/distributed.tensor.parallel.html#torch.distributed.tensor.parallel.PrepareModuleOutput)

**产品支持情况**：

<!-- npu="910b" id13 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id13 -->
<!-- npu="A3" id14 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id14 -->
<!-- npu="950" id25 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id25 -->

</div>

### torch.distributed.tensor.parallel.loss_parallel

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.tensor.parallel.loss_parallel](https://docs.pytorch.org/docs/2.15/distributed.tensor.parallel.html#torch.distributed.tensor.parallel.loss_parallel)

**产品支持情况**：

<!-- npu="910b" id16 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id16 -->
<!-- npu="A3" id17 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id17 -->
<!-- npu="950" id18 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id18 -->

**限制与说明**：

- `input`仅支持bf16，fp16，fp32，int64

<!-- npu="950,A3,910b" id19 -->
- 针对<term>Ascend 950DT系列产品</term>，当logits数值特别大时，精度可能和<term>Atlas A2训练系列产品</term>/<term>Atlas A3训练系列产品</term>存在差异
<!-- end id19 -->

</div>
