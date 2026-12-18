# torch.distributed.functional_collectives

> [!NOTE]
>
> - 若API标注有“限制与说明”，表示该API在昇腾NPU上的支持度和原生版本存在差异，请务必查阅具体说明，以确保适配昇腾NPU平台。
> - 本支持清单的范围以[PyTorch社区文档](https://docs.pytorch.org/docs/2.16/)为准，社区文档中未列出的接口不在本清单范围内；已在社区文档中存在但未收录于本清单的API尚未验证，请谨慎使用，我们将在验证完成后更新文档。
> - 产品支持范围说明：文档中仅提供已验证的产品信息，未经过验证的产品暂不纳入。
> - 目录下罗列的模块和原生文档一致，对于模块的相关说明请查看原生文档[torch.distributed.functional_collectives](https://docs.pytorch.org/docs/2.16/distributed/functional_collectives.html)。

<div style="display:none;">

## &#8203;torch.distributed.functional_collectives

</div>

### torch.distributed.functional_collectives.all_reduce

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.functional_collectives.all_reduce](https://docs.pytorch.org/docs/2.16/distributed/functional_collectives.html#torch.distributed.functional_collectives.all_reduce)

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

### torch.distributed.functional_collectives.all_reduce_coalesced

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.functional_collectives.all_reduce_coalesced](https://docs.pytorch.org/docs/2.16/distributed/functional_collectives.html#torch.distributed.functional_collectives.all_reduce_coalesced)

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

### torch.distributed.functional_collectives.all_gather_single

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.functional_collectives.all_gather_single](https://docs.pytorch.org/docs/2.16/distributed/functional_collectives.html#torch.distributed.functional_collectives.all_gather_single)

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

### torch.distributed.functional_collectives.all_gather_single_coalesced

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.functional_collectives.all_gather_single_coalesced](https://docs.pytorch.org/docs/2.16/distributed/functional_collectives.html#torch.distributed.functional_collectives.all_gather_single_coalesced)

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

</div>

### torch.distributed.functional_collectives.reduce_scatter_single

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.functional_collectives.reduce_scatter_single](https://docs.pytorch.org/docs/2.16/distributed/functional_collectives.html#torch.distributed.functional_collectives.reduce_scatter_single)

**产品支持情况**：

<!-- npu="910b" id13 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id13 -->
<!-- npu="A3" id14 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id14 -->
<!-- npu="950" id15 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id15 -->

</div>

### torch.distributed.functional_collectives.reduce_scatter_single_coalesced

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.functional_collectives.reduce_scatter_single_coalesced](https://docs.pytorch.org/docs/2.16/distributed/functional_collectives.html#torch.distributed.functional_collectives.reduce_scatter_single_coalesced)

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

</div>

### torch.distributed.functional_collectives.all_to_all_single

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.functional_collectives.all_to_all_single](https://docs.pytorch.org/docs/2.16/distributed/functional_collectives.html#torch.distributed.functional_collectives.all_to_all_single)

**产品支持情况**：

<!-- npu="910b" id19 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id19 -->
<!-- npu="A3" id20 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id20 -->
<!-- npu="950" id21 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id21 -->

</div>

### torch.distributed.functional_collectives.broadcast

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.functional_collectives.broadcast](https://docs.pytorch.org/docs/2.16/distributed/functional_collectives.html#torch.distributed.functional_collectives.broadcast)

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

### torch.distributed.functional_collectives.permute_tensor

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.functional_collectives.permute_tensor](https://docs.pytorch.org/docs/2.16/distributed/functional_collectives.html#torch.distributed.functional_collectives.permute_tensor)

**产品支持情况**：

<!-- npu="910b" id25 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id25 -->
<!-- npu="A3" id26 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id26 -->
<!-- npu="950" id27 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id27 -->

</div>

### torch.distributed.functional_collectives.wait_tensor

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.functional_collectives.wait_tensor](https://docs.pytorch.org/docs/2.16/distributed/functional_collectives.html#torch.distributed.functional_collectives.wait_tensor)

**产品支持情况**：

<!-- npu="910b" id28 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id28 -->
<!-- npu="A3" id29 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id29 -->
<!-- npu="950" id30 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id30 -->

</div>

### torch.distributed.functional_collectives.wait_tensors

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.functional_collectives.wait_tensors](https://docs.pytorch.org/docs/2.16/distributed/functional_collectives.html#torch.distributed.functional_collectives.wait_tensors)

**产品支持情况**：

<!-- npu="910b" id31 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id31 -->
<!-- npu="A3" id32 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id32 -->
<!-- npu="950" id33 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id33 -->

</div>

### <code><i>class</i></code> torch.distributed.functional_collectives.AsyncCollectiveTensor

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.functional_collectives.AsyncCollectiveTensor](https://docs.pytorch.org/docs/2.16/distributed/functional_collectives.html#torch.distributed.functional_collectives.AsyncCollectiveTensor)

**产品支持情况**：

<!-- npu="910b" id34 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id34 -->
<!-- npu="A3" id35 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id35 -->
<!-- npu="950" id36 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id36 -->

<a class="method_anchor" id="torch_distributed_functional_collectives_AsyncCollectiveTensor_numpy"></a>

> <font size="3">numpy()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.functional_collectives.AsyncCollectiveTensor.numpy](https://docs.pytorch.org/docs/2.16/distributed/functional_collectives.html#torch.distributed.functional_collectives.AsyncCollectiveTensor.numpy)

**产品支持情况**：

<!-- npu="910b" id37 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id37 -->
<!-- npu="A3" id38 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id38 -->
<!-- npu="950" id39 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id39 -->

</div>

<a class="method_anchor" id="torch_distributed_functional_collectives_AsyncCollectiveTensor_tolist"></a>

> <font size="3">tolist()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.functional_collectives.AsyncCollectiveTensor.tolist](https://docs.pytorch.org/docs/2.16/distributed/functional_collectives.html#torch.distributed.functional_collectives.AsyncCollectiveTensor.tolist)

**产品支持情况**：

<!-- npu="910b" id40 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id40 -->
<!-- npu="A3" id41 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id41 -->
<!-- npu="950" id42 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id42 -->

</div>

<a class="method_anchor" id="torch_distributed_functional_collectives_AsyncCollectiveTensor_trigger_wait"></a>

> <font size="3">trigger_wait()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.functional_collectives.AsyncCollectiveTensor.trigger_wait](https://docs.pytorch.org/docs/2.16/distributed/functional_collectives.html#torch.distributed.functional_collectives.AsyncCollectiveTensor.trigger_wait)

**产品支持情况**：

<!-- npu="910b" id43 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id43 -->
<!-- npu="A3" id44 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id44 -->
<!-- npu="950" id45 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id45 -->

</div>

<a class="method_anchor" id="torch_distributed_functional_collectives_AsyncCollectiveTensor_wait"></a>

> <font size="3">wait()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.distributed.functional_collectives.AsyncCollectiveTensor.wait](https://docs.pytorch.org/docs/2.16/distributed/functional_collectives.html#torch.distributed.functional_collectives.AsyncCollectiveTensor.wait)

**产品支持情况**：

<!-- npu="910b" id46 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id46 -->
<!-- npu="A3" id47 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id47 -->
<!-- npu="950" id48 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id48 -->

</div>

</div>
