# torch.utils.checkpoint

> [!NOTE]
>
> - 若API标注有“限制与说明”，表示该API在昇腾NPU上的支持度和原生版本存在差异，请务必查阅具体说明，以确保适配昇腾NPU平台。
> - 本支持清单的范围以[PyTorch社区文档](https://docs.pytorch.org/docs/2.15/)为准，社区文档中未列出的接口不在本清单范围内；已在社区文档中存在但未收录于本清单的API尚未验证，请谨慎使用，我们将在验证完成后更新文档。
> - 产品支持范围说明：文档中仅提供已验证的产品信息，未经过验证的产品暂不纳入。
> - 目录下罗列的模块和原生文档一致，对于模块的相关说明请查看原生文档[LINK](https://docs.pytorch.org/docs/2.15/checkpoint.html)。

<div style="display:none;">

## &#8203;torch.utils.checkpoint

</div>

### torch.utils.checkpoint.checkpoint

<div style="margin-left: 2em">

**原生文档**：[torch.utils.checkpoint.checkpoint](https://docs.pytorch.org/docs/2.15/checkpoint.html#torch.utils.checkpoint.checkpoint)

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

### torch.utils.checkpoint.get_device_states

<div style="margin-left: 2em">

**原生文档**：[torch.utils.checkpoint.get_device_states](https://github.com/pytorch/pytorch/blob/v2.15.0/torch/utils/checkpoint.py#L178-L196)（上游源码）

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

### torch.utils.checkpoint.checkpoint_sequential

<div style="margin-left: 2em">

**原生文档**：[torch.utils.checkpoint.checkpoint_sequential](https://docs.pytorch.org/docs/2.15/checkpoint.html#torch.utils.checkpoint.checkpoint_sequential)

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

**限制与说明**：`input`仅支持fp32

</div>

### torch.utils.checkpoint.set_checkpoint_debug_enabled

<div style="margin-left: 2em">

**原生文档**：[torch.utils.checkpoint.set_checkpoint_debug_enabled](https://docs.pytorch.org/docs/2.15/checkpoint.html#torch.utils.checkpoint.set_checkpoint_debug_enabled)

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

### <code><i>class</i></code> torch.utils.checkpoint.CheckpointPolicy

<div style="margin-left: 2em">

**原生文档**：[torch.utils.checkpoint.CheckpointPolicy](https://docs.pytorch.org/docs/2.15/checkpoint.html#torch.utils.checkpoint.CheckpointPolicy)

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

<!-- npu="910b,A3" id25 -->
### <code><i>class</i></code> torch.utils.checkpoint.SelectiveCheckpointContext

<div style="margin-left: 2em">

**原生文档**：[torch.utils.checkpoint.SelectiveCheckpointContext](https://docs.pytorch.org/docs/2.15/checkpoint.html#torch.utils.checkpoint.SelectiveCheckpointContext)

**产品支持情况**：
<!-- end id25 -->

<!-- npu="910b" id10 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id10 -->
<!-- npu="A3" id11 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id11 -->

<!-- npu="910b,A3" id26 -->
</div>
<!-- end id26 -->

<!-- npu="910b,A3" id27 -->
### torch.utils.checkpoint.create_selective_checkpoint_contexts

<div style="margin-left: 2em">

**原生文档**：[torch.utils.checkpoint.create_selective_checkpoint_contexts](https://docs.pytorch.org/docs/2.15/checkpoint.html#torch.utils.checkpoint.create_selective_checkpoint_contexts)

**产品支持情况**：
<!-- end id27 -->

<!-- npu="910b" id13 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id13 -->
<!-- npu="A3" id14 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id14 -->

<!-- npu="910b,A3" id28 -->
</div>
<!-- end id28 -->

### torch.utils.checkpoint.set_device_states

<div style="margin-left: 2em">

**原生文档**：[torch.utils.checkpoint.set_device_states](https://docs.pytorch.org/docs/2.15/checkpoint.html#torch.utils.checkpoint.set_device_states)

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
