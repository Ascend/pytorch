# torch.distributed.pipelining

> [!NOTE]
>
> - If an API has "Constraints & Notes", it means that the support level of the API on the Ascend NPU differs from the native version. Refer to the specific notes to ensure compatibility with the Ascend NPU platform.
> - The scope of this support list is subject to the [PyTorch Community Documentation](https://pytorch.org/docs/2.13/). APIs not listed in the community documentation are outside the scope of this list. APIs that exist in the community documentation but are not included in this list have not been verified yet. Use them with caution. We will update the document after verification is complete.
> - Product support scope: This document only provides verified product information. Unverified products are temporarily excluded.
> - The modules listed in this directory are consistent with the native documentation. For module-related notes, refer to the native documentation [LINK](https://pytorch.org/docs/2.13/distributed.pipelining.html).

<div style="border:1px solid #d1d5da;margin:10px 0;padding:16px 20px;background-color:#f3f4f5;border-radius:.25rem">
<div style="margin: 8px 0"><font size="5"><b>Contents</b></font></div>

- [API Reference](#api-reference)

</div>

<div style="display:none;">

## &#8203;torch.distributed.pipelining

</div>

## API Reference

### <code><i>class</i></code> torch.distributed.pipelining.SplitPoint

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.pipelining.SplitPoint](https://pytorch.org/docs/2.13/distributed.pipelining.html#torch.distributed.pipelining.SplitPoint)

**Support Status**:

<!-- npu="910b" id49 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id49 -->
<!-- npu="A3" id50 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id50 -->
<!-- npu="950" id51 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id51 -->

</div>

### torch.distributed.pipelining.pipeline

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.pipelining.pipeline](https://pytorch.org/docs/2.13/distributed.pipelining.html#torch.distributed.pipelining.pipeline)

**Support Status**:

<!-- npu="910b" id1 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2 -->
<!-- npu="950" id3 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id3 -->

</div>

### <code><i>class</i></code> torch.distributed.pipelining.Pipe

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.pipelining.Pipe](https://pytorch.org/docs/2.13/distributed.pipelining.html#torch.distributed.pipelining.Pipe)

**Support Status**:

<!-- npu="910b" id4 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id4 -->
<!-- npu="A3" id5 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id5 -->
<!-- npu="950" id6 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id6 -->

</div>

### torch.distributed.pipelining.pipe_split

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.pipelining.pipe_split](https://pytorch.org/docs/2.13/distributed.pipelining.html#torch.distributed.pipelining.pipe_split)

**Support Status**:

<!-- npu="910b" id7 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id7 -->
<!-- npu="A3" id8 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id8 -->
<!-- npu="950" id9 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id9 -->

</div>

### <code><i>class</i></code> torch.distributed.pipelining.microbatch.TensorChunkSpec

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.pipelining.microbatch.TensorChunkSpec](https://pytorch.org/docs/2.13/distributed.pipelining.html#torch.distributed.pipelining.microbatch.TensorChunkSpec)

**Support Status**:

<!-- npu="910b" id52 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id52 -->
<!-- npu="A3" id53 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id53 -->
<!-- npu="950" id54 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id54 -->

</div>

### torch.distributed.pipelining.microbatch.split_args_kwargs_into_chunks

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.pipelining.microbatch.split_args_kwargs_into_chunks](https://pytorch.org/docs/2.13/distributed.pipelining.html#torch.distributed.pipelining.microbatch.split_args_kwargs_into_chunks)

**Support Status**:

<!-- npu="910b" id10 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id10 -->
<!-- npu="A3" id11 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id11 -->
<!-- npu="950" id12 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id12 -->

</div>

### torch.distributed.pipelining.microbatch.merge_chunks

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.pipelining.microbatch.merge_chunks](https://pytorch.org/docs/2.13/distributed.pipelining.html#torch.distributed.pipelining.microbatch.merge_chunks)

**Support Status**:

<!-- npu="910b" id13 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id13 -->
<!-- npu="A3" id14 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id14 -->
<!-- npu="950" id15 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id15 -->

</div>

### <code><i>class</i></code> torch.distributed.pipelining.stage.PipelineStage

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.pipelining.stage.PipelineStage](https://pytorch.org/docs/2.13/distributed.pipelining.html#torch.distributed.pipelining.stage.PipelineStage)

**Support Status**:

<!-- npu="910b" id16 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id16 -->
<!-- npu="A3" id17 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id17 -->
<!-- npu="950" id18 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id18 -->

</div>

### torch.distributed.pipelining.stage.build_stage

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.pipelining.stage.build_stage](https://pytorch.org/docs/2.13/distributed.pipelining.html#torch.distributed.pipelining.stage.build_stage)

**Support Status**:

<!-- npu="910b" id19 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id19 -->
<!-- npu="A3" id20 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id20 -->
<!-- npu="950" id21 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id21 -->

</div>

### <code><i>class</i></code> torch.distributed.pipelining.schedules.ScheduleGPipe

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.pipelining.schedules.ScheduleGPipe](https://pytorch.org/docs/2.13/distributed.pipelining.html#torch.distributed.pipelining.schedules.ScheduleGPipe)

**Support Status**:

<!-- npu="910b" id22 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id22 -->
<!-- npu="A3" id23 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id23 -->
<!-- npu="950" id24 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id24 -->

</div>

### <code><i>class</i></code> torch.distributed.pipelining.schedules.Schedule1F1B

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.pipelining.schedules.Schedule1F1B](https://pytorch.org/docs/2.13/distributed.pipelining.html#torch.distributed.pipelining.schedules.Schedule1F1B)

**Support Status**:

<!-- npu="910b" id25 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id25 -->
<!-- npu="A3" id26 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id26 -->
<!-- npu="950" id27 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id27 -->

</div>

### <code><i>class</i></code> torch.distributed.pipelining.schedules.ScheduleInterleaved1F1B

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.pipelining.schedules.ScheduleInterleaved1F1B](https://pytorch.org/docs/2.13/distributed.pipelining.html#torch.distributed.pipelining.schedules.ScheduleInterleaved1F1B)

**Support Status**:

<!-- npu="910b" id28 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id28 -->
<!-- npu="A3" id29 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id29 -->
<!-- npu="950" id30 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id30 -->

</div>

### <code><i>class</i></code> torch.distributed.pipelining.schedules.ScheduleLoopedBFS

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.pipelining.schedules.ScheduleLoopedBFS](https://pytorch.org/docs/2.13/distributed.pipelining.html#torch.distributed.pipelining.schedules.ScheduleLoopedBFS)

**Support Status**:

<!-- npu="910b" id31 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id31 -->
<!-- npu="A3" id32 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id32 -->
<!-- npu="950" id33 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id33 -->

</div>

### <code><i>class</i></code> torch.distributed.pipelining.schedules.ScheduleInterleavedZeroBubble

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.pipelining.schedules.ScheduleInterleavedZeroBubble](https://pytorch.org/docs/2.13/distributed.pipelining.html#torch.distributed.pipelining.schedules.ScheduleInterleavedZeroBubble)

**Support Status**:

<!-- npu="910b" id46 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id46 -->
<!-- npu="A3" id47 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id47 -->
<!-- npu="950" id48 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id48 -->

</div>

<!-- npu="950" id56 -->
### <code><i>class</i></code> torch.distributed.pipelining.schedules.ScheduleZBVZeroBubble

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.pipelining.schedules.ScheduleZBVZeroBubble](https://docs.pytorch.org/docs/2.13/distributed.pipelining.html#torch.distributed.pipelining.schedules.ScheduleZBVZeroBubble)

**Support Status**:

<!-- npu="950" id55 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id55 -->

</div>

<!-- end id56 -->

### <code><i>class</i></code> torch.distributed.pipelining.schedules.PipelineScheduleSingle

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.pipelining.schedules.PipelineScheduleSingle](https://pytorch.org/docs/2.13/distributed.pipelining.html#torch.distributed.pipelining.schedules.PipelineScheduleSingle)

**Support Status**:

<!-- npu="910b" id34 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id34 -->
<!-- npu="A3" id35 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id35 -->
<!-- npu="950" id36 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id36 -->

<a class="method_anchor" id="torch_distributed_pipelining_schedules_PipelineScheduleSingle_step"></a>

> <font size="3">step()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.pipelining.schedules.PipelineScheduleSingle.step](https://pytorch.org/docs/2.13/distributed.pipelining.html#torch.distributed.pipelining.schedules.PipelineScheduleSingle.step)

**Support Status**:

<!-- npu="910b" id37 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id37 -->
<!-- npu="A3" id38 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id38 -->
<!-- npu="950" id39 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id39 -->

</div>

</div>

### <code><i>class</i></code> torch.distributed.pipelining.schedules.PipelineScheduleMulti

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.pipelining.schedules.PipelineScheduleMulti](https://pytorch.org/docs/2.13/distributed.pipelining.html#torch.distributed.pipelining.schedules.PipelineScheduleMulti)

**Support Status**:

<!-- npu="910b" id40 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id40 -->
<!-- npu="A3" id41 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id41 -->
<!-- npu="950" id42 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id42 -->

<a class="method_anchor" id="torch_distributed_pipelining_schedules_PipelineScheduleMulti_step"></a>

> <font size="3">step()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.distributed.pipelining.schedules.PipelineScheduleMulti.step](https://pytorch.org/docs/2.13/distributed.pipelining.html#torch.distributed.pipelining.schedules.PipelineScheduleMulti.step)

**Support Status**:

<!-- npu="910b" id43 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id43 -->
<!-- npu="A3" id44 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id44 -->
<!-- npu="950" id45 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id45 -->

</div>

</div>
