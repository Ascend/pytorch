# torch.cpu

> [!NOTE]
>
> - 若API标注有“限制与说明”，表示该API在昇腾NPU上的支持度和原生版本存在差异，请务必查阅具体说明，以确保适配昇腾NPU平台。
> - 本支持清单的范围以[PyTorch社区文档](https://docs.pytorch.org/docs/2.15/)为准，社区文档中未列出的接口不在本清单范围内；已在社区文档中存在但未收录于本清单的API尚未验证，请谨慎使用，我们将在验证完成后更新文档。
> - 产品支持范围说明：文档中仅提供已验证的产品信息，未经过验证产品暂不纳入。
> - 目录下罗列的模块和原生文档一致，对于模块的相关说明请查看原生文档[LINK](https://docs.pytorch.org/docs/2.15/cpu.html)。

<div style="border:1px solid #d1d5da;margin:10px 0;padding:16px 20px;background-color:#f3f4f5;border-radius:.25rem">
<div style="margin: 8px 0"><font size="5"><b>目录</b></font></div>

- [Streams and events](#streams-and-events)

</div>

<div style="display:none;">

## &#8203;torch.cpu

</div>

<!-- npu="910b,A3" id22 -->
### torch.cpu.current_stream

<div style="margin-left: 2em">

**原生文档**：[torch.cpu.current_stream](https://docs.pytorch.org/docs/2.15/generated/torch.cpu.current_stream.html)

**产品支持情况**：
<!-- end id22 -->

<!-- npu="910b" id1 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2 -->

<!-- npu="910b,A3" id23 -->
</div>
<!-- end id23 -->

<!-- npu="910b,A3" id24 -->
### torch.cpu.is_available

<div style="margin-left: 2em">

**原生文档**：[torch.cpu.is_available](https://docs.pytorch.org/docs/2.15/generated/torch.cpu.is_available.html)

**产品支持情况**：
<!-- end id24 -->

<!-- npu="910b" id4 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id4 -->
<!-- npu="A3" id5 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id5 -->

<!-- npu="910b,A3" id25 -->
</div>
<!-- end id25 -->

<!-- npu="910b,A3" id26 -->
### torch.cpu.synchronize

<div style="margin-left: 2em">

**原生文档**：[torch.cpu.synchronize](https://docs.pytorch.org/docs/2.15/generated/torch.cpu.synchronize.html)

**产品支持情况**：
<!-- end id26 -->

<!-- npu="910b" id7 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id7 -->
<!-- npu="A3" id8 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id8 -->

<!-- npu="910b,A3" id27 -->
</div>
<!-- end id27 -->

### torch.cpu.stream

<div style="margin-left: 2em">

**原生文档**：[torch.cpu.stream](https://docs.pytorch.org/docs/2.15/generated/torch.cpu.stream_function.html#torch.cpu.stream)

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

<!-- npu="910b,A3" id28 -->
### torch.cpu.device_count

<div style="margin-left: 2em">

**原生文档**：[torch.cpu.device_count](https://docs.pytorch.org/docs/2.15/generated/torch.cpu.device_count.html)

**产品支持情况**：
<!-- end id28 -->

<!-- npu="910b" id13 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id13 -->
<!-- npu="A3" id14 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id14 -->

<!-- npu="910b,A3" id29 -->
</div>
<!-- end id29 -->

### <code><i>class</i></code> torch.cpu.StreamContext

<div style="margin-left: 2em">

**原生文档**：[torch.cpu.StreamContext](https://docs.pytorch.org/docs/2.15/generated/torch.cpu.StreamContext.html)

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

## Streams and events

### <code><i>class</i></code> torch.cpu.Stream

<div style="margin-left: 2em">

**原生文档**：[torch.cpu.Stream](https://docs.pytorch.org/docs/2.15/generated/torch.cpu.Stream_class.html#torch.cpu.Stream)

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
