# torch.utils.benchmark

> [!NOTE]
>
> - If an API has "Constraints & Notes", it means that the support level of the API on the Ascend NPU differs from the native version. Refer to the specific notes to ensure compatibility with the Ascend NPU platform.
> - The scope of this support list is subject to the [PyTorch Community Documentation](https://docs.pytorch.org/docs/2.15/). Interfaces not listed in the community documentation are outside the scope of this list. APIs that exist in the community documentation but are not included in this list have not been verified yet. Use them with caution. We will update the document after verification is complete.
> - Product support scope: This document only provides verified product information. Unverified products are temporarily excluded.
> - The modules listed in this directory are consistent with the native documentation. For module-related notes, refer to the native documentation [LINK](https://docs.pytorch.org/docs/2.15/benchmark_utils.html).

<div style="display:none;">

## &#8203;torch.utils.benchmark

</div>

### <code><i>class</i></code> torch.utils.benchmark.Timer

<div style="margin-left: 2em">

**Native Documentation**: [torch.utils.benchmark.Timer](https://docs.pytorch.org/docs/2.15/benchmark_utils.html#torch.utils.benchmark.Timer)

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

<a class="method_anchor" id="torch_utils_benchmark_Timer_adaptive_autorange"></a>

> <font size="3">adaptive_autorange()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.utils.benchmark.Timer.adaptive_autorange](https://docs.pytorch.org/docs/2.15/benchmark_utils.html#torch.utils.benchmark.Timer.adaptive_autorange)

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

<a class="method_anchor" id="torch_utils_benchmark_Timer_blocked_autorange"></a>

> <font size="3">blocked_autorange()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.utils.benchmark.Timer.blocked_autorange](https://docs.pytorch.org/docs/2.15/benchmark_utils.html#torch.utils.benchmark.Timer.blocked_autorange)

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

<a class="method_anchor" id="torch_utils_benchmark_Timer_collect_callgrind"></a>

> <font size="3">collect_callgrind()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.utils.benchmark.Timer.collect_callgrind](https://docs.pytorch.org/docs/2.15/benchmark_utils.html#torch.utils.benchmark.Timer.collect_callgrind)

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

<a class="method_anchor" id="torch_utils_benchmark_Timer_timeit"></a>

> <font size="3">timeit()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.utils.benchmark.Timer.timeit](https://docs.pytorch.org/docs/2.15/benchmark_utils.html#torch.utils.benchmark.Timer.timeit)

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

</div>

### <code><i>class</i></code> torch.utils.benchmark.Measurement

<div style="margin-left: 2em">

**Native Documentation**: [torch.utils.benchmark.Measurement](https://docs.pytorch.org/docs/2.15/benchmark_utils.html#torch.utils.benchmark.Measurement)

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

<a class="method_anchor" id="torch_utils_benchmark_Measurement_merge"></a>

> <font size="3">merge()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.utils.benchmark.Measurement.merge](https://docs.pytorch.org/docs/2.15/benchmark_utils.html#torch.utils.benchmark.Measurement.merge)

**Support Status**:

<!-- npu="910b" id55 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id55 -->
<!-- npu="A3" id56 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id56 -->
<!-- npu="950" id57 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id57 -->

</div>

<a class="method_anchor" id="torch_utils_benchmark_Measurement_significant_figures"></a>

> <font size="3">significant_figures</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.utils.benchmark.Measurement.significant\_figures](https://docs.pytorch.org/docs/2.15/benchmark_utils.html#torch.utils.benchmark.Measurement.significant_figures)

**Support Status**:

<!-- npu="910b" id58 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id58 -->
<!-- npu="A3" id59 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id59 -->
<!-- npu="950" id60 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id60 -->

</div>

</div>

### <code><i>class</i></code> torch.utils.benchmark.CallgrindStats

<div style="margin-left: 2em">

**Native Documentation**: [torch.utils.benchmark.CallgrindStats](https://docs.pytorch.org/docs/2.15/benchmark_utils.html#torch.utils.benchmark.CallgrindStats)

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

<a class="method_anchor" id="torch_utils_benchmark_CallgrindStats_as_standardized"></a>

> <font size="3">as_standardized()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.utils.benchmark.CallgrindStats.as_standardized](https://docs.pytorch.org/docs/2.15/benchmark_utils.html#torch.utils.benchmark.CallgrindStats.as_standardized)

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

<a class="method_anchor" id="torch_utils_benchmark_CallgrindStats_counts"></a>

> <font size="3">counts()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.utils.benchmark.CallgrindStats.counts](https://docs.pytorch.org/docs/2.15/benchmark_utils.html#torch.utils.benchmark.CallgrindStats.counts)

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

<a class="method_anchor" id="torch_utils_benchmark_CallgrindStats_delta"></a>

> <font size="3">delta()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.utils.benchmark.CallgrindStats.delta](https://docs.pytorch.org/docs/2.15/benchmark_utils.html#torch.utils.benchmark.CallgrindStats.delta)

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

<a class="method_anchor" id="torch_utils_benchmark_CallgrindStats_stats"></a>

> <font size="3">stats()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.utils.benchmark.CallgrindStats.stats](https://docs.pytorch.org/docs/2.15/benchmark_utils.html#torch.utils.benchmark.CallgrindStats.stats)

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

</div>

### <code><i>class</i></code> torch.utils.benchmark.FunctionCounts

<div style="margin-left: 2em">

**Native Documentation**: [torch.utils.benchmark.FunctionCounts](https://docs.pytorch.org/docs/2.15/benchmark_utils.html#torch.utils.benchmark.FunctionCounts)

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

<a class="method_anchor" id="torch_utils_benchmark_FunctionCounts_denoise"></a>

> <font size="3">denoise()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.utils.benchmark.FunctionCounts.denoise](https://docs.pytorch.org/docs/2.15/benchmark_utils.html#torch.utils.benchmark.FunctionCounts.denoise)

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

<a class="method_anchor" id="torch_utils_benchmark_FunctionCounts_filter"></a>

> <font size="3">filter()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.utils.benchmark.FunctionCounts.filter](https://docs.pytorch.org/docs/2.15/benchmark_utils.html#torch.utils.benchmark.FunctionCounts.filter)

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

</div>

<a class="method_anchor" id="torch_utils_benchmark_FunctionCounts_transform"></a>

> <font size="3">transform()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.utils.benchmark.FunctionCounts.transform](https://docs.pytorch.org/docs/2.15/benchmark_utils.html#torch.utils.benchmark.FunctionCounts.transform)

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

### <code><i>class</i></code> torch.utils.benchmark.Compare

<div style="margin-left: 2em">

**Native Documentation**: [torch.utils.benchmark.Compare](https://docs.pytorch.org/docs/2.15/benchmark_utils.html#torch.utils.benchmark.Compare)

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

<a class="method_anchor" id="torch_utils_benchmark_Compare_colorize"></a>

> <font size="3">colorize()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.utils.benchmark.Compare.colorize](https://docs.pytorch.org/docs/2.15/benchmark_utils.html#torch.utils.benchmark.Compare.colorize)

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

<a class="method_anchor" id="torch_utils_benchmark_Compare_extend_results"></a>

> <font size="3">extend_results()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.utils.benchmark.Compare.extend_results](https://docs.pytorch.org/docs/2.15/benchmark_utils.html#torch.utils.benchmark.Compare.extend_results)

**Support Status**:

<!-- npu="910b" id61 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id61 -->
<!-- npu="A3" id62 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id62 -->
<!-- npu="950" id63 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id63 -->

</div>

<a class="method_anchor" id="torch_utils_benchmark_Compare_highlight_warnings"></a>

> <font size="3">highlight_warnings()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.utils.benchmark.Compare.highlight_warnings](https://docs.pytorch.org/docs/2.15/benchmark_utils.html#torch.utils.benchmark.Compare.highlight_warnings)

**Support Status**:

<!-- npu="910b" id64 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id64 -->
<!-- npu="A3" id65 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id65 -->
<!-- npu="950" id66 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id66 -->

</div>

<a class="method_anchor" id="torch_utils_benchmark_Compare_print"></a>

> <font size="3">print()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.utils.benchmark.Compare.print](https://docs.pytorch.org/docs/2.15/benchmark_utils.html#torch.utils.benchmark.Compare.print)

**Support Status**:

<!-- npu="910b" id67 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id67 -->
<!-- npu="A3" id68 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id68 -->
<!-- npu="950" id69 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id69 -->

</div>

<a class="method_anchor" id="torch_utils_benchmark_Compare_trim_significant_figures"></a>

> <font size="3">trim_significant_figures()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.utils.benchmark.Compare.trim_significant_figures](https://docs.pytorch.org/docs/2.15/benchmark_utils.html#torch.utils.benchmark.Compare.trim_significant_figures)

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

</div>
