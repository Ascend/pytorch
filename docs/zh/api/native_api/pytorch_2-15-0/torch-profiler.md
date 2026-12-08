# torch.profiler

> [!NOTE]
>
> - 若API标注有“限制与说明”，表示该API在昇腾NPU上的支持度和原生版本存在差异，请务必查阅具体说明，以确保适配昇腾NPU平台。
> - 本支持清单的范围以[PyTorch社区文档](https://docs.pytorch.org/docs/2.15/)为准，社区文档中未列出的接口不在本清单范围内；已在社区文档中存在但未收录于本清单的API尚未验证，请谨慎使用，我们将在验证完成后更新文档。
> - 产品支持范围说明：文档中仅提供已验证的产品信息，未经过验证产品暂不纳入。
> - 在使用支持的profiler接口时，需要将API名称替换为**NPU形式名称**才能使用，已支持的NPU形式profiler接口如下所示。
> - 目录下罗列的模块和原生文档一致，对于模块的相关说明请查看原生文档[LINK](https://docs.pytorch.org/docs/2.15/profiler.html)。

<div style="border:1px solid #d1d5da;margin:10px 0;padding:16px 20px;background-color:#f3f4f5;border-radius:.25rem">
<div style="margin: 8px 0"><font size="5"><b>目录</b></font></div>

- [API Reference](#api-reference)

</div>

<div style="display:none;">

## &#8203;torch.profiler

</div>

## API Reference

<!-- npu="910b,A3" id60 -->
### torch.profiler.schedule

<div style="margin-left: 2em">

**原生文档**：[torch.profiler.schedule](https://docs.pytorch.org/docs/2.15/profiler.html#torch.profiler.profiler.schedule)

**NPU 形式名称**：torch_npu.profiler.schedule

**产品支持情况**：
<!-- end id60 -->

<!-- npu="910b" id37 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id37 -->
<!-- npu="A3" id38 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id38 -->

<!-- npu="910b,A3" id61 -->
</div>
<!-- end id61 -->

<!-- npu="910b,A3" id62 -->
### torch.profiler.tensorboard_trace_handler

<div style="margin-left: 2em">

**原生文档**：[torch.profiler.tensorboard_trace_handler](https://docs.pytorch.org/docs/2.15/profiler.html#torch.profiler.profiler.tensorboard_trace_handler)

**NPU 形式名称**：torch_npu.profiler.tensorboard_trace_handler

**产品支持情况**：
<!-- end id62 -->

<!-- npu="910b" id40 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id40 -->
<!-- npu="A3" id41 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id41 -->

<!-- npu="910b,A3" id63 -->
</div>
<!-- end id63 -->

<!-- npu="910b,A3" id52 -->
### torch.profiler.profile

<div style="margin-left: 2em">

**原生文档**：[torch.profiler.profile](https://docs.pytorch.org/docs/2.15/profiler.html#torch.profiler.profile)

**NPU 形式名称**：torch_npu.profiler.profile

**产品支持情况**：
<!-- end id52 -->

<!-- npu="910b" id22 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id22 -->
<!-- npu="A3" id23 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id23 -->

<!-- npu="910b,A3" id53 -->
</div>
<!-- end id53 -->

<!-- npu="910b,A3" id42 -->
### torch.profiler.profile.add_metadata

<div style="margin-left: 2em">

**原生文档**：[torch.profiler.profile.add_metadata](https://docs.pytorch.org/docs/2.15/profiler.html#torch.profiler.profile.add_metadata)

**NPU 形式名称**：torch_npu.profiler._KinetoProfile.add_metadata

**产品支持情况**：
<!-- end id42 -->

<!-- npu="910b" id1 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2 -->

<!-- npu="910b,A3" id43 -->
</div>
<!-- end id43 -->

<!-- npu="910b,A3" id44 -->
### torch.profiler.profile.add_metadata_json

<div style="margin-left: 2em">

**原生文档**：[torch.profiler.profile.add_metadata_json](https://docs.pytorch.org/docs/2.15/profiler.html#torch.profiler.profile.add_metadata_json)

**NPU 形式名称**：torch_npu.profiler._KinetoProfile.add_metadata_json

**产品支持情况**：
<!-- end id44 -->

<!-- npu="910b" id4 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id4 -->
<!-- npu="A3" id5 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id5 -->

<!-- npu="910b,A3" id45 -->
</div>
<!-- end id45 -->

<!-- npu="910b,A3" id46 -->
### torch.profiler.profile.export_chrome_trace

<div style="margin-left: 2em">

**原生文档**：[torch.profiler.profile.export_chrome_trace](https://docs.pytorch.org/docs/2.15/profiler.html#torch.profiler.profile.export_chrome_trace)

**NPU 形式名称**：torch_npu.profiler._KinetoProfile.export_chrome_trace

**产品支持情况**：
<!-- end id46 -->

<!-- npu="910b" id10 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id10 -->
<!-- npu="A3" id11 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id11 -->

<!-- npu="910b,A3" id47 -->
</div>
<!-- end id47 -->

<!-- npu="910b,A3" id48 -->
### torch.profiler.profile.export_memory_timeline

<div style="margin-left: 2em">

**原生文档**：[torch.profiler.profile.export_memory_timeline](https://docs.pytorch.org/docs/2.15/profiler.html#torch.profiler.profile.export_memory_timeline)

**NPU 形式名称**：torch_npu.profiler._KinetoProfile.export_memory_timeline

**产品支持情况**：
<!-- end id48 -->

<!-- npu="910b" id13 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id13 -->
<!-- npu="A3" id14 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id14 -->

<!-- npu="910b,A3" id49 -->
</div>
<!-- end id49 -->

<!-- npu="910b,A3" id50 -->
### torch.profiler.profile.export_stacks

<div style="margin-left: 2em">

**原生文档**：[torch.profiler.profile.export_stacks](https://docs.pytorch.org/docs/2.15/profiler.html#torch.profiler.profile.export_stacks)

**NPU 形式名称**：torch_npu.profiler._KinetoProfile.export_stacks

**产品支持情况**：
<!-- end id50 -->

<!-- npu="910b" id16 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id16 -->
<!-- npu="A3" id17 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id17 -->

<!-- npu="910b,A3" id51 -->
</div>
<!-- end id51 -->

<!-- npu="910b,A3" id58 -->
### <code><i>class</i></code> torch.profiler.ProfilerActivity
<!-- end id58 -->

<div style="margin-left: 2em">

<!-- npu="910b,A3" id59 -->
**原生文档**：[torch.profiler.ProfilerActivity](https://docs.pytorch.org/docs/2.15/profiler.html#torch.profiler.ProfilerActivity)

**NPU 形式名称**：torch_npu.profiler.ProfilerActivity

**产品支持情况**：
<!-- end id59 -->

<!-- npu="910b" id31 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id31 -->
<!-- npu="A3" id32 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id32 -->

</div>

<!-- npu="910b,A3" id54 -->
### torch.profiler.profile.step

<div style="margin-left: 2em">

**原生文档**：[torch.profiler.profile.step](https://docs.pytorch.org/docs/2.15/profiler.html#torch.profiler.profile.step)

**NPU 形式名称**：torch_npu.profiler.profile.step

**产品支持情况**：
<!-- end id54 -->

<!-- npu="910b" id25 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id25 -->
<!-- npu="A3" id26 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id26 -->

<!-- npu="910b,A3" id55 -->
</div>
<!-- end id55 -->

<!-- npu="910b,A3" id56 -->
### <code><i>class</i></code> torch.profiler.ProfilerAction

<div style="margin-left: 2em">

**原生文档**：[torch.profiler.ProfilerAction](https://docs.pytorch.org/docs/2.15/profiler.html#torch.profiler.ProfilerAction)

**NPU 形式名称**：torch_npu.profiler.ProfilerAction

**产品支持情况**：
<!-- end id56 -->

<!-- npu="910b" id28 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id28 -->
<!-- npu="A3" id29 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id29 -->

<!-- npu="910b,A3" id57 -->
</div>
<!-- end id57 -->

<!-- npu="950" id65 -->
### <code><i>class</i></code> torch.autograd.profiler.record\_function

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.profiler.record\_function](https://docs.pytorch.org/docs/2.15/generated/torch.autograd.profiler.record_function.html#torch.autograd.profiler.record_function)

**产品支持情况**：

<!-- npu="950" id64 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id64 -->

</div>

<!-- end id65 -->
