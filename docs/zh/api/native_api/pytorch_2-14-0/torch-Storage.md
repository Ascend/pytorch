# torch.Storage

> [!NOTE]
>
> - `TypedStorage`及各类有类型的Storage已废弃，请优先使用`torch.UntypedStorage`。
> - 若API标注有“限制与说明”，表示该API在昇腾NPU上的支持度和原生版本存在差异，请务必查阅具体说明，以确保适配昇腾NPU平台。
> - 本支持清单的范围以[PyTorch社区文档](https://pytorch.org/docs/2.14/)为准，社区文档中未列出的接口不在本清单范围内；已在社区文档中存在但未收录于本清单的API尚未验证，请谨慎使用，我们将在验证完成后更新文档。
> - 产品支持范围说明：文档中仅提供已验证的产品信息，未经过验证的产品暂不纳入。
> - 目录下罗列的模块和原生文档一致，对于模块的相关说明请查看原生文档[LINK](https://pytorch.org/docs/2.14/storage.html)。

<div style="border:1px solid #d1d5da;margin:10px 0;padding:16px 20px;background-color:#f3f4f5;border-radius:.25rem">
<div style="margin: 8px 0"><font size="5"><b>目录</b></font></div>

- [Special cases](#special-cases)
- [Legacy Typed Storage](#legacy-typed-storage)

</div>

<div style="display:none;">

## &#8203;torch.Storage

</div>

## Special cases

### <code><i>class</i></code> torch.UntypedStorage

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage)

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

<!-- npu="910b,A3" id376 -->
<a class="method_anchor" id="torch_UntypedStorage_bfloat16"></a>

> <font size="3">bfloat16()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.bfloat16](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.bfloat16)

**产品支持情况**：
<!-- end id376 -->

<!-- npu="910b" id4 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id4 -->
<!-- npu="A3" id5 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id5 -->

<!-- npu="910b,A3" id377 -->
</div>
<!-- end id377 -->

<a class="method_anchor" id="torch_UntypedStorage_bool"></a>

> <font size="3">bool()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.bool](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.bool)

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

<a class="method_anchor" id="torch_UntypedStorage_byte"></a>

> <font size="3">byte()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.byte](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.byte)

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

<!-- npu="910b,A3" id378 -->
<a class="method_anchor" id="torch_UntypedStorage_byteswap"></a>

> <font size="3">byteswap()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.byteswap](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.byteswap)

**产品支持情况**：
<!-- end id378 -->

<!-- npu="910b" id13 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id13 -->
<!-- npu="A3" id14 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id14 -->

<!-- npu="910b,A3" id379 -->
</div>
<!-- end id379 -->

<a class="method_anchor" id="torch_UntypedStorage_char"></a>

> <font size="3">char()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.char](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.char)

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

<a class="method_anchor" id="torch_UntypedStorage_clone"></a>

> <font size="3">clone()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.clone](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.clone)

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

<!-- npu="910b,A3" id380 -->
<a class="method_anchor" id="torch_UntypedStorage_complex_double"></a>

> <font size="3">complex_double()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.complex_double](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.complex_double)

**产品支持情况**：
<!-- end id380 -->

<!-- npu="910b" id22 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id22 -->
<!-- npu="A3" id23 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id23 -->

<!-- npu="910b,A3" id381 -->
</div>
<!-- end id381 -->

<!-- npu="910b,A3" id382 -->
<a class="method_anchor" id="torch_UntypedStorage_complex_float"></a>

> <font size="3">complex_float()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.complex_float](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.complex_float)

**产品支持情况**：
<!-- end id382 -->

<!-- npu="910b" id25 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id25 -->
<!-- npu="A3" id26 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id26 -->

<!-- npu="910b,A3" id383 -->
</div>
<!-- end id383 -->

<a class="method_anchor" id="torch_UntypedStorage_copy_"></a>

> <font size="3">copy_()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.copy_](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.copy_)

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

<a class="method_anchor" id="torch_UntypedStorage_cpu"></a>

> <font size="3">cpu()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.cpu](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.cpu)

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

<a class="method_anchor" id="torch_UntypedStorage_cuda"></a>

> <font size="3">cuda()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.cuda](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.cuda)

**产品支持情况**：

<!-- npu="910b" id34 -->
- <term>Atlas A2训练系列产品</term>：不支持
<!-- end id34 -->
<!-- npu="A3" id35 -->
- <term>Atlas A3训练系列产品</term>：不支持
<!-- end id35 -->
<!-- npu="950" id36 -->
- <term>Ascend 950DT系列产品</term>：不支持
<!-- end id36 -->

**限制与说明**：

- 原生`cuda()`将目标设备指定为CUDA，不会将存储迁移到NPU；在未编译CUDA支持的PyTorch中调用会报错。
- 将存储迁移到NPU时，请使用`storage.to(device=torch.device("npu:0"), non_blocking=...)`。
- 本版本已在CANN 9.2.0、CPU版PyTorch环境下，使用Ascend910B3、Ascend910_9382和Ascend950PR_9579验证上述行为；显式NPU迁移对照通过。

</div>

<a class="method_anchor" id="torch_UntypedStorage_data_ptr"></a>

> <font size="3">data_ptr()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.data_ptr](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.data_ptr)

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

<a class="method_anchor" id="torch_UntypedStorage_device"></a>

> <font size="3">device()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.device](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.device)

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

<a class="method_anchor" id="torch_UntypedStorage_double"></a>

> <font size="3">double()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.double](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.double)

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

<a class="method_anchor" id="torch_UntypedStorage_element_size"></a>

> <font size="3">element_size()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.element_size](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.element_size)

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

<a class="method_anchor" id="torch_UntypedStorage_filename"></a>

> <font size="3">filename()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.filename](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.filename)

**产品支持情况**：

<!-- npu="910b" id49 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id49 -->
<!-- npu="A3" id50 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id50 -->
<!-- npu="950" id51 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id51 -->

</div>

<a class="method_anchor" id="torch_UntypedStorage_fill_"></a>

> <font size="3">fill_()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.fill_](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.fill_)

**产品支持情况**：

<!-- npu="910b" id52 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id52 -->
<!-- npu="A3" id53 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id53 -->
<!-- npu="950" id54 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id54 -->

</div>

<a class="method_anchor" id="torch_UntypedStorage_float"></a>

> <font size="3">float()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.float](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.float)

**产品支持情况**：

<!-- npu="910b" id55 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id55 -->
<!-- npu="A3" id56 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id56 -->
<!-- npu="950" id57 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id57 -->

</div>

<a class="method_anchor" id="torch_UntypedStorage_from_buffer"></a>

> <font size="3">from_buffer()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.from_buffer](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.from_buffer)

**产品支持情况**：

<!-- npu="910b" id70 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id70 -->
<!-- npu="A3" id71 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id71 -->
<!-- npu="950" id72 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id72 -->

</div>

<a class="method_anchor" id="torch_UntypedStorage_from_file"></a>

> <font size="3">from_file()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.from_file](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.from_file)

**产品支持情况**：

<!-- npu="910b" id73 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id73 -->
<!-- npu="A3" id74 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id74 -->
<!-- npu="950" id75 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id75 -->

</div>

<a class="method_anchor" id="torch_UntypedStorage_get_device"></a>

> <font size="3">get_device()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.get_device](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.get_device)

**产品支持情况**：

<!-- npu="910b" id76 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id76 -->
<!-- npu="A3" id77 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id77 -->
<!-- npu="950" id78 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id78 -->

</div>

<a class="method_anchor" id="torch_UntypedStorage_half"></a>

> <font size="3">half()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.half](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.half)

**产品支持情况**：

<!-- npu="910b" id79 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id79 -->
<!-- npu="A3" id80 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id80 -->
<!-- npu="950" id81 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id81 -->

</div>

<a class="method_anchor" id="torch_UntypedStorage_int"></a>

> <font size="3">int()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.int](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.int)

**产品支持情况**：

<!-- npu="910b" id85 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id85 -->
<!-- npu="A3" id86 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id86 -->
<!-- npu="950" id87 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id87 -->

</div>

<a class="method_anchor" id="torch_UntypedStorage_is_cuda"></a>

> <font size="3">is_cuda()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.is_cuda](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.is_cuda)

**产品支持情况**：

<!-- npu="910b" id88 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id88 -->
<!-- npu="A3" id89 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id89 -->
<!-- npu="950" id90 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id90 -->

</div>

<a class="method_anchor" id="torch_UntypedStorage_is_pinned"></a>

> <font size="3">is_pinned()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.is_pinned](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.is_pinned)

**产品支持情况**：

<!-- npu="910b" id94 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id94 -->
<!-- npu="A3" id95 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id95 -->
<!-- npu="950" id96 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id96 -->

</div>

<!-- npu="910b,A3" id384 -->
<a class="method_anchor" id="torch_UntypedStorage_is_shared"></a>

> <font size="3">is_shared()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.is_shared](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.is_shared)

**产品支持情况**：
<!-- end id384 -->

<!-- npu="910b" id97 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id97 -->
<!-- npu="A3" id98 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id98 -->

<!-- npu="910b,A3" id385 -->
</div>
<!-- end id385 -->

<a class="method_anchor" id="torch_UntypedStorage_is_sparse"></a>

> <font size="3">is_sparse</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.is_sparse](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.is_sparse)

**产品支持情况**：

<!-- npu="910b" id100 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id100 -->
<!-- npu="A3" id101 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id101 -->
<!-- npu="950" id102 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id102 -->

</div>

<!-- npu="910b,A3" id388 -->
<a class="method_anchor" id="torch_UntypedStorage_is_sparse_csr"></a>

> <font size="3">is_sparse_csr()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.is_sparse_csr](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.is_sparse_csr)

**产品支持情况**：
<!-- end id388 -->

<!-- npu="910b" id103 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id103 -->
<!-- npu="A3" id104 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id104 -->

<!-- npu="910b,A3" id389 -->
</div>
<!-- end id389 -->

<a class="method_anchor" id="torch_UntypedStorage_long"></a>

> <font size="3">long()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.long](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.long)

**产品支持情况**：

<!-- npu="910b" id106 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id106 -->
<!-- npu="A3" id107 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id107 -->
<!-- npu="950" id108 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id108 -->

</div>

<a class="method_anchor" id="torch_UntypedStorage_nbytes"></a>

> <font size="3">nbytes()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.nbytes](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.nbytes)

**产品支持情况**：

<!-- npu="910b" id112 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id112 -->
<!-- npu="A3" id113 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id113 -->
<!-- npu="950" id114 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id114 -->

</div>

<a class="method_anchor" id="torch_UntypedStorage_new"></a>

> <font size="3">new()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.new](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.new)

**产品支持情况**：

<!-- npu="910b" id115 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id115 -->
<!-- npu="A3" id116 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id116 -->
<!-- npu="950" id117 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id117 -->

</div>

<a class="method_anchor" id="torch_UntypedStorage_pin_memory"></a>

> <font size="3">pin_memory()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.pin_memory](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.pin_memory)

**产品支持情况**：

<!-- npu="910b" id118 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id118 -->
<!-- npu="A3" id119 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id119 -->
<!-- npu="950" id120 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id120 -->

</div>

<a class="method_anchor" id="torch_UntypedStorage_resizable"></a>

> <font size="3">resizable()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.resizable](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.resizable)

**产品支持情况**：

<!-- npu="910b" id373 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id373 -->
<!-- npu="A3" id374 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id374 -->
<!-- npu="950" id375 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id375 -->

</div>

<a class="method_anchor" id="torch_UntypedStorage_resize_"></a>

> <font size="3">resize_()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.resize_](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.resize_)

**产品支持情况**：

<!-- npu="910b" id121 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id121 -->
<!-- npu="A3" id122 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id122 -->
<!-- npu="950" id123 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id123 -->

</div>

<a class="method_anchor" id="torch_UntypedStorage_share_memory_"></a>

> <font size="3">share_memory_()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.share_memory_](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.share_memory_)

**产品支持情况**：

<!-- npu="910b" id124 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id124 -->
<!-- npu="A3" id125 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id125 -->
<!-- npu="950" id126 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id126 -->

**限制与说明**： 昇腾NPU上调用该接口返回自身；950 产品上实测 `is_shared()` 返回 True，不保证与CPU一致的跨进程共享内存语义。

</div>

<a class="method_anchor" id="torch_UntypedStorage_short"></a>

> <font size="3">short()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.short](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.short)

**产品支持情况**：

<!-- npu="910b" id127 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id127 -->
<!-- npu="A3" id128 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id128 -->
<!-- npu="950" id129 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id129 -->

</div>

<a class="method_anchor" id="torch_UntypedStorage_size"></a>

> <font size="3">size()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.size](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.size)

**产品支持情况**：

<!-- npu="910b" id130 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id130 -->
<!-- npu="A3" id131 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id131 -->
<!-- npu="950" id132 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id132 -->

</div>

<a class="method_anchor" id="torch_UntypedStorage_to"></a>

> <font size="3">to()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.to](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.to)

**产品支持情况**：

<!-- npu="910b" id436 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id436 -->
<!-- npu="A3" id437 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id437 -->
<!-- npu="950" id438 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id438 -->

</div>

<!-- npu="910b,A3" id392 -->
<a class="method_anchor" id="torch_UntypedStorage_tolist"></a>

> <font size="3">tolist()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.tolist](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.tolist)

**产品支持情况**：
<!-- end id392 -->

<!-- npu="910b" id133 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id133 -->
<!-- npu="A3" id134 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id134 -->

<!-- npu="910b,A3" id393 -->
</div>
<!-- end id393 -->

<a class="method_anchor" id="torch_UntypedStorage_type"></a>

> <font size="3">type()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.type](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.type)

**产品支持情况**：

<!-- npu="910b" id136 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id136 -->
<!-- npu="A3" id137 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id137 -->
<!-- npu="950" id138 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id138 -->

</div>

<a class="method_anchor" id="torch_UntypedStorage_untyped"></a>

> <font size="3">untyped()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.untyped](https://pytorch.org/docs/2.14/storage.html#torch.UntypedStorage.untyped)

**产品支持情况**：

<!-- npu="910b" id139 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id139 -->
<!-- npu="A3" id140 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id140 -->
<!-- npu="950" id141 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id141 -->

</div>

</div>

## Legacy Typed Storage

### <code><i>class</i></code> torch.TypedStorage

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage)

**产品支持情况**：

<!-- npu="910b" id232 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id232 -->
<!-- npu="A3" id233 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id233 -->
<!-- npu="950" id234 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id234 -->

<!-- npu="910b,A3" id420 -->
<a class="method_anchor" id="torch_TypedStorage_bfloat16"></a>

> <font size="3">bfloat16()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.bfloat16](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.bfloat16)

**产品支持情况**：
<!-- end id420 -->

<!-- npu="910b" id235 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id235 -->
<!-- npu="A3" id236 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id236 -->

<!-- npu="910b,A3" id421 -->
</div>
<!-- end id421 -->

<a class="method_anchor" id="torch_TypedStorage_bool"></a>

> <font size="3">bool()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.bool](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.bool)

**产品支持情况**：

<!-- npu="910b" id238 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id238 -->
<!-- npu="A3" id239 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id239 -->
<!-- npu="950" id240 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id240 -->

</div>

<a class="method_anchor" id="torch_TypedStorage_byte"></a>

> <font size="3">byte()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.byte](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.byte)

**产品支持情况**：

<!-- npu="910b" id241 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id241 -->
<!-- npu="A3" id242 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id242 -->
<!-- npu="950" id243 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id243 -->

</div>

<a class="method_anchor" id="torch_TypedStorage_char"></a>

> <font size="3">char()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.char](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.char)

**产品支持情况**：

<!-- npu="910b" id244 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id244 -->
<!-- npu="A3" id245 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id245 -->
<!-- npu="950" id246 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id246 -->

</div>

<a class="method_anchor" id="torch_TypedStorage_clone"></a>

> <font size="3">clone()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.clone](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.clone)

**产品支持情况**：

<!-- npu="910b" id247 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id247 -->
<!-- npu="A3" id248 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id248 -->
<!-- npu="950" id249 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id249 -->

</div>

<a class="method_anchor" id="torch_TypedStorage_complex_double"></a>

> <font size="3">complex_double()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.complex_double](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.complex_double)

**产品支持情况**：

<!-- npu="910b" id250 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id250 -->
<!-- npu="A3" id251 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id251 -->
<!-- npu="950" id252 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id252 -->

</div>

<!-- npu="910b,A3" id424 -->
<a class="method_anchor" id="torch_TypedStorage_complex_float"></a>

> <font size="3">complex_float()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.complex_float](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.complex_float)

**产品支持情况**：
<!-- end id424 -->

<!-- npu="910b" id253 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id253 -->
<!-- npu="A3" id254 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id254 -->

<!-- npu="910b,A3" id425 -->
</div>
<!-- end id425 -->

<a class="method_anchor" id="torch_TypedStorage_copy_"></a>

> <font size="3">copy_()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.copy_](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.copy_)

**产品支持情况**：

<!-- npu="910b" id256 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id256 -->
<!-- npu="A3" id257 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id257 -->
<!-- npu="950" id258 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id258 -->

</div>

<a class="method_anchor" id="torch_TypedStorage_cpu"></a>

> <font size="3">cpu()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.cpu](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.cpu)

**产品支持情况**：

<!-- npu="910b" id259 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id259 -->
<!-- npu="A3" id260 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id260 -->
<!-- npu="950" id261 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id261 -->

</div>

<a class="method_anchor" id="torch_TypedStorage_cuda"></a>

> <font size="3">cuda()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.cuda](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.cuda)

**产品支持情况**：

<!-- npu="910b" id262 -->
- <term>Atlas A2训练系列产品</term>：不支持
<!-- end id262 -->
<!-- npu="A3" id263 -->
- <term>Atlas A3训练系列产品</term>：不支持
<!-- end id263 -->
<!-- npu="950" id264 -->
- <term>Ascend 950DT系列产品</term>：不支持
<!-- end id264 -->

**限制与说明**：

- TypedStorage已弃用；其`cuda()`将请求转发到底层`UntypedStorage.cuda()`，同样将目标设备指定为CUDA，不会将存储迁移到NPU。
- 将存储迁移到NPU时，请使用`storage.to(device=torch.device("npu:0"), non_blocking=...)`。

</div>

<a class="method_anchor" id="torch_TypedStorage_data_ptr"></a>

> <font size="3">data_ptr()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.data_ptr](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.data_ptr)

**产品支持情况**：

<!-- npu="910b" id265 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id265 -->
<!-- npu="A3" id266 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id266 -->
<!-- npu="950" id267 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id267 -->

</div>

<a class="method_anchor" id="torch_TypedStorage_device"></a>

> <font size="3">device()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.device](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.device)

**产品支持情况**：

<!-- npu="910b" id268 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id268 -->
<!-- npu="A3" id269 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id269 -->
<!-- npu="950" id270 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id270 -->

</div>

<a class="method_anchor" id="torch_TypedStorage_double"></a>

> <font size="3">double()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.double](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.double)

**产品支持情况**：

<!-- npu="910b" id271 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id271 -->
<!-- npu="A3" id272 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id272 -->
<!-- npu="950" id273 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id273 -->

</div>

<a class="method_anchor" id="torch_TypedStorage_dtype"></a>

> <font size="3">dtype()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.dtype](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.dtype)

**产品支持情况**：

<!-- npu="910b" id274 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id274 -->
<!-- npu="A3" id275 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id275 -->
<!-- npu="950" id276 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id276 -->

</div>

<a class="method_anchor" id="torch_TypedStorage_element_size"></a>

> <font size="3">element_size()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.element_size](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.element_size)

**产品支持情况**：

<!-- npu="910b" id277 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id277 -->
<!-- npu="A3" id278 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id278 -->
<!-- npu="950" id279 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id279 -->

</div>

<!-- npu="910b,A3" id426 -->
<a class="method_anchor" id="torch_TypedStorage_filename"></a>

> <font size="3">filename()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.filename](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.filename)

**产品支持情况**：
<!-- end id426 -->

<!-- npu="910b" id280 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id280 -->
<!-- npu="A3" id281 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id281 -->

<!-- npu="910b,A3" id427 -->
</div>
<!-- end id427 -->

<a class="method_anchor" id="torch_TypedStorage_fill_"></a>

> <font size="3">fill_()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.fill_](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.fill_)

**产品支持情况**：

<!-- npu="910b" id283 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id283 -->
<!-- npu="A3" id284 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id284 -->
<!-- npu="950" id285 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id285 -->

</div>

<a class="method_anchor" id="torch_TypedStorage_float"></a>

> <font size="3">float()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.float](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.float)

**产品支持情况**：

<!-- npu="910b" id286 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id286 -->
<!-- npu="A3" id287 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id287 -->
<!-- npu="950" id288 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id288 -->

</div>

<a class="method_anchor" id="torch_TypedStorage_from_buffer"></a>

> <font size="3">from_buffer()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.from_buffer](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.from_buffer)

**产品支持情况**：

<!-- npu="910b" id295 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id295 -->
<!-- npu="A3" id296 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id296 -->
<!-- npu="950" id297 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id297 -->

</div>

<a class="method_anchor" id="torch_TypedStorage_from_file"></a>

> <font size="3">from_file()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.from_file](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.from_file)

**产品支持情况**：

<!-- npu="910b" id298 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id298 -->
<!-- npu="A3" id299 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id299 -->
<!-- npu="950" id300 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id300 -->

</div>

<a class="method_anchor" id="torch_TypedStorage_get_device"></a>

> <font size="3">get_device()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.get_device](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.get_device)

**产品支持情况**：

<!-- npu="910b" id301 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id301 -->
<!-- npu="A3" id302 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id302 -->
<!-- npu="950" id303 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id303 -->

</div>

<a class="method_anchor" id="torch_TypedStorage_half"></a>

> <font size="3">half()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.half](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.half)

**产品支持情况**：

<!-- npu="910b" id304 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id304 -->
<!-- npu="A3" id305 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id305 -->
<!-- npu="950" id306 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id306 -->

</div>

<a class="method_anchor" id="torch_TypedStorage_int"></a>

> <font size="3">int()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.int](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.int)

**产品支持情况**：

<!-- npu="910b" id310 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id310 -->
<!-- npu="A3" id311 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id311 -->
<!-- npu="950" id312 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id312 -->

</div>

<a class="method_anchor" id="torch_TypedStorage_is_cuda"></a>

> <font size="3">is_cuda()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.is_cuda](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.is_cuda)

**产品支持情况**：

<!-- npu="910b" id313 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id313 -->
<!-- npu="A3" id314 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id314 -->
<!-- npu="950" id315 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id315 -->

</div>

<a class="method_anchor" id="torch_TypedStorage_is_hpu"></a>

> <font size="3"><code><i>property</i></code> is_hpu</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.is_hpu](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.is_hpu)

**产品支持情况**：

<!-- npu="910b" id316 -->
- <term>Atlas A2训练系列产品</term>：不支持
<!-- end id316 -->
<!-- npu="A3" id317 -->
- <term>Atlas A3训练系列产品</term>：不支持
<!-- end id317 -->
<!-- npu="950" id318 -->
- <term>Ascend 950DT系列产品</term>：不支持
<!-- end id318 -->

</div>

<a class="method_anchor" id="torch_TypedStorage_is_pinned"></a>

> <font size="3">is_pinned()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.is_pinned](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.is_pinned)

**产品支持情况**：

<!-- npu="910b" id319 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id319 -->
<!-- npu="A3" id320 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id320 -->
<!-- npu="950" id321 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id321 -->

</div>

<a class="method_anchor" id="torch_TypedStorage_is_shared"></a>

> <font size="3">is_shared()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.is_shared](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.is_shared)

**产品支持情况**：

<!-- npu="910b" id322 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id322 -->
<!-- npu="A3" id323 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id323 -->
<!-- npu="950" id324 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id324 -->

</div>

<a class="method_anchor" id="torch_TypedStorage_is_sparse"></a>

> <font size="3">is_sparse()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.is_sparse](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.is_sparse)

**产品支持情况**：

<!-- npu="910b" id325 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id325 -->
<!-- npu="A3" id326 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id326 -->
<!-- npu="950" id327 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id327 -->

</div>

<a class="method_anchor" id="torch_TypedStorage_long"></a>

> <font size="3">long()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.long](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.long)

**产品支持情况**：

<!-- npu="910b" id328 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id328 -->
<!-- npu="A3" id329 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id329 -->
<!-- npu="950" id330 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id330 -->

</div>

<a class="method_anchor" id="torch_TypedStorage_nbytes"></a>

> <font size="3">nbytes()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.nbytes](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.nbytes)

**产品支持情况**：

<!-- npu="910b" id331 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id331 -->
<!-- npu="A3" id332 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id332 -->
<!-- npu="950" id333 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id333 -->

</div>

<a class="method_anchor" id="torch_TypedStorage_pickle_storage_type"></a>

> <font size="3">pickle_storage_type()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.pickle_storage_type](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.pickle_storage_type)

**产品支持情况**：

<!-- npu="910b" id334 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id334 -->
<!-- npu="A3" id335 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id335 -->
<!-- npu="950" id336 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id336 -->

</div>

<a class="method_anchor" id="torch_TypedStorage_pin_memory"></a>

> <font size="3">pin_memory()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.pin_memory](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.pin_memory)

**产品支持情况**：

<!-- npu="910b" id337 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id337 -->
<!-- npu="A3" id338 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id338 -->
<!-- npu="950" id339 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id339 -->

</div>

<a class="method_anchor" id="torch_TypedStorage_resizable"></a>

> <font size="3">resizable()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.resizable](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.resizable)

**产品支持情况**：

<!-- npu="910b" id376 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id376 -->
<!-- npu="A3" id377 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id377 -->
<!-- npu="950" id378 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id378 -->

</div>

<a class="method_anchor" id="torch_TypedStorage_resize_"></a>

> <font size="3">resize_()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.resize_](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.resize_)

**产品支持情况**：

<!-- npu="910b" id340 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id340 -->
<!-- npu="A3" id341 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id341 -->
<!-- npu="950" id342 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id342 -->

</div>

<a class="method_anchor" id="torch_TypedStorage_short"></a>

> <font size="3">short()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.short](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.short)

**产品支持情况**：

<!-- npu="910b" id346 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id346 -->
<!-- npu="A3" id347 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id347 -->
<!-- npu="950" id348 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id348 -->

</div>

<a class="method_anchor" id="torch_TypedStorage_size"></a>

> <font size="3">size()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.size](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.size)

**产品支持情况**：

<!-- npu="910b" id349 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id349 -->
<!-- npu="A3" id350 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id350 -->
<!-- npu="950" id351 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id351 -->

</div>

<a class="method_anchor" id="torch_TypedStorage_tolist"></a>

> <font size="3">tolist()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.tolist](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.tolist)

**产品支持情况**：

<!-- npu="910b" id352 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id352 -->
<!-- npu="A3" id353 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id353 -->
<!-- npu="950" id354 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id354 -->

</div>

<a class="method_anchor" id="torch_TypedStorage_type"></a>

> <font size="3">type()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.type](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.type)

**产品支持情况**：

<!-- npu="910b" id355 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id355 -->
<!-- npu="A3" id356 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id356 -->
<!-- npu="950" id357 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id357 -->

</div>

<a class="method_anchor" id="torch_TypedStorage_untyped"></a>

> <font size="3">untyped()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.TypedStorage.untyped](https://pytorch.org/docs/2.14/storage.html#torch.TypedStorage.untyped)

**产品支持情况**：

<!-- npu="910b" id358 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id358 -->
<!-- npu="A3" id359 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id359 -->
<!-- npu="950" id360 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id360 -->

</div>

</div>

### <code><i>class</i></code> torch.DoubleStorage

<div style="margin-left: 2em">

**原生文档**：[torch.DoubleStorage](https://pytorch.org/docs/2.14/storage.html#torch.DoubleStorage)

**产品支持情况**：

<!-- npu="910b" id142 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id142 -->
<!-- npu="A3" id143 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id143 -->
<!-- npu="950" id144 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id144 -->

<a class="method_anchor" id="torch_DoubleStorage_dtype"></a>

> <font size="3">dtype()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.DoubleStorage.dtype](https://pytorch.org/docs/2.14/storage.html#torch.DoubleStorage.dtype)

**产品支持情况**：

<!-- npu="910b" id145 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id145 -->
<!-- npu="A3" id146 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id146 -->
<!-- npu="950" id147 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id147 -->

</div>

</div>

### <code><i>class</i></code> torch.FloatStorage

<div style="margin-left: 2em">

**原生文档**：[torch.FloatStorage](https://pytorch.org/docs/2.14/storage.html#torch.FloatStorage)

**产品支持情况**：

<!-- npu="910b" id361 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id361 -->
<!-- npu="A3" id362 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id362 -->
<!-- npu="950" id363 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id363 -->

<a class="method_anchor" id="torch_FloatStorage_dtype"></a>

> <font size="3">dtype()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.FloatStorage.dtype](https://pytorch.org/docs/2.14/storage.html#torch.FloatStorage.dtype)

**产品支持情况**：

<!-- npu="910b" id364 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id364 -->
<!-- npu="A3" id365 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id365 -->
<!-- npu="950" id366 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id366 -->

</div>

</div>

### <code><i>class</i></code> torch.HalfStorage

<div style="margin-left: 2em">

**原生文档**：[torch.HalfStorage](https://pytorch.org/docs/2.14/storage.html#torch.HalfStorage)

**产品支持情况**：

<!-- npu="910b" id148 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id148 -->
<!-- npu="A3" id149 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id149 -->
<!-- npu="950" id150 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id150 -->

<a class="method_anchor" id="torch_HalfStorage_dtype"></a>

> <font size="3">dtype()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.HalfStorage.dtype](https://pytorch.org/docs/2.14/storage.html#torch.HalfStorage.dtype)

**产品支持情况**：

<!-- npu="910b" id151 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id151 -->
<!-- npu="A3" id152 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id152 -->
<!-- npu="950" id153 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id153 -->

</div>

</div>

### <code><i>class</i></code> torch.LongStorage

<div style="margin-left: 2em">

**原生文档**：[torch.LongStorage](https://pytorch.org/docs/2.14/storage.html#torch.LongStorage)

**产品支持情况**：

<!-- npu="910b" id154 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id154 -->
<!-- npu="A3" id155 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id155 -->
<!-- npu="950" id156 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id156 -->

<a class="method_anchor" id="torch_LongStorage_dtype"></a>

> <font size="3">dtype()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.LongStorage.dtype](https://pytorch.org/docs/2.14/storage.html#torch.LongStorage.dtype)

**产品支持情况**：

<!-- npu="910b" id157 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id157 -->
<!-- npu="A3" id158 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id158 -->
<!-- npu="950" id159 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id159 -->

</div>

</div>

### <code><i>class</i></code> torch.IntStorage

<div style="margin-left: 2em">

**原生文档**：[torch.IntStorage](https://pytorch.org/docs/2.14/storage.html#torch.IntStorage)

**产品支持情况**：

<!-- npu="910b" id367 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id367 -->
<!-- npu="A3" id368 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id368 -->
<!-- npu="950" id369 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id369 -->

<a class="method_anchor" id="torch_IntStorage_dtype"></a>

> <font size="3">dtype()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.IntStorage.dtype](https://pytorch.org/docs/2.14/storage.html#torch.IntStorage.dtype)

**产品支持情况**：

<!-- npu="910b" id370 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id370 -->
<!-- npu="A3" id371 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id371 -->
<!-- npu="950" id372 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id372 -->

</div>

</div>

### <code><i>class</i></code> torch.ShortStorage

<div style="margin-left: 2em">

**原生文档**：[torch.ShortStorage](https://pytorch.org/docs/2.14/storage.html#torch.ShortStorage)

**产品支持情况**：

<!-- npu="910b" id160 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id160 -->
<!-- npu="A3" id161 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id161 -->
<!-- npu="950" id162 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id162 -->

<a class="method_anchor" id="torch_ShortStorage_dtype"></a>

> <font size="3">dtype()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.ShortStorage.dtype](https://pytorch.org/docs/2.14/storage.html#torch.ShortStorage.dtype)

**产品支持情况**：

<!-- npu="910b" id163 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id163 -->
<!-- npu="A3" id164 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id164 -->
<!-- npu="950" id165 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id165 -->

</div>

</div>

<!-- npu="910b,A3" id430 -->
<!-- npu="910b,A3" id394 -->
### <code><i>class</i></code> torch.BFloat16Storage
<!-- end id394 -->

<div style="margin-left: 2em">

<!-- npu="910b,A3" id395 -->
**原生文档**：[torch.BFloat16Storage](https://pytorch.org/docs/2.14/storage.html#torch.BFloat16Storage)

**产品支持情况**：
<!-- end id395 -->

<!-- npu="910b" id184 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id184 -->
<!-- npu="A3" id185 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id185 -->

<!-- npu="910b,A3" id396 -->
<a class="method_anchor" id="torch_BFloat16Storage_dtype"></a>

> <font size="3">dtype()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.BFloat16Storage.dtype](https://pytorch.org/docs/2.14/storage.html#torch.BFloat16Storage.dtype)

**产品支持情况**：
<!-- end id396 -->

<!-- npu="910b" id187 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id187 -->
<!-- npu="A3" id188 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id188 -->

<!-- npu="910b,A3" id397 -->
</div>
<!-- end id397 -->

</div>
<!-- end id430 -->

<!-- npu="910b,A3" id431 -->
<!-- npu="910b,A3" id398 -->
### <code><i>class</i></code> torch.ComplexDoubleStorage
<!-- end id398 -->

<div style="margin-left: 2em">

<!-- npu="910b,A3" id399 -->
**原生文档**：[torch.ComplexDoubleStorage](https://pytorch.org/docs/2.14/storage.html#torch.ComplexDoubleStorage)

**产品支持情况**：
<!-- end id399 -->

<!-- npu="910b" id190 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id190 -->
<!-- npu="A3" id191 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id191 -->

<!-- npu="910b,A3" id400 -->
<a class="method_anchor" id="torch_ComplexDoubleStorage_dtype"></a>

> <font size="3">dtype()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.ComplexDoubleStorage.dtype](https://pytorch.org/docs/2.14/storage.html#torch.ComplexDoubleStorage.dtype)

**产品支持情况**：
<!-- end id400 -->

<!-- npu="910b" id193 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id193 -->
<!-- npu="A3" id194 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id194 -->

<!-- npu="910b,A3" id401 -->
</div>
<!-- end id401 -->

</div>
<!-- end id431 -->

<!-- npu="910b,A3" id432 -->
<!-- npu="910b,A3" id402 -->
### <code><i>class</i></code> torch.ComplexFloatStorage
<!-- end id402 -->

<div style="margin-left: 2em">

<!-- npu="910b,A3" id403 -->
**原生文档**：[torch.ComplexFloatStorage](https://pytorch.org/docs/2.14/storage.html#torch.ComplexFloatStorage)

**产品支持情况**：
<!-- end id403 -->

<!-- npu="910b" id196 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id196 -->
<!-- npu="A3" id197 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id197 -->

<!-- npu="910b,A3" id404 -->
<a class="method_anchor" id="torch_ComplexFloatStorage_dtype"></a>

> <font size="3">dtype()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.ComplexFloatStorage.dtype](https://pytorch.org/docs/2.14/storage.html#torch.ComplexFloatStorage.dtype)

**产品支持情况**：
<!-- end id404 -->

<!-- npu="910b" id199 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id199 -->
<!-- npu="A3" id200 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id200 -->

<!-- npu="910b,A3" id405 -->
</div>
<!-- end id405 -->

</div>
<!-- end id432 -->

<!-- npu="910b,A3" id433 -->
<!-- npu="910b,A3" id406 -->
### <code><i>class</i></code> torch.QUInt8Storage
<!-- end id406 -->

<div style="margin-left: 2em">

<!-- npu="910b,A3" id407 -->
**原生文档**：[torch.QUInt8Storage](https://pytorch.org/docs/2.14/storage.html#torch.QUInt8Storage)

**产品支持情况**：
<!-- end id407 -->

<!-- npu="910b" id202 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id202 -->
<!-- npu="A3" id203 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id203 -->

<!-- npu="910b,A3" id408 -->
<a class="method_anchor" id="torch_QUInt8Storage_dtype"></a>

> <font size="3">dtype()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.QUInt8Storage.dtype](https://pytorch.org/docs/2.14/storage.html#torch.QUInt8Storage.dtype)

**产品支持情况**：
<!-- end id408 -->

<!-- npu="910b" id205 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id205 -->
<!-- npu="A3" id206 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id206 -->

<!-- npu="910b,A3" id409 -->
</div>
<!-- end id409 -->

**限制与说明**：`torch.QUInt8Storage.dtype`返回`torch.quint8`。

</div>
<!-- end id433 -->

<!-- npu="910b,A3" id434 -->
<!-- npu="910b,A3" id410 -->
### <code><i>class</i></code> torch.QInt8Storage
<!-- end id410 -->

<div style="margin-left: 2em">

<!-- npu="910b,A3" id411 -->
**原生文档**：[torch.QInt8Storage](https://pytorch.org/docs/2.14/storage.html#torch.QInt8Storage)

**产品支持情况**：
<!-- end id411 -->

<!-- npu="910b" id208 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id208 -->
<!-- npu="A3" id209 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id209 -->

<!-- npu="910b,A3" id412 -->
<a class="method_anchor" id="torch_QInt8Storage_dtype"></a>

> <font size="3">dtype()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.QInt8Storage.dtype](https://pytorch.org/docs/2.14/storage.html#torch.QInt8Storage.dtype)

**产品支持情况**：
<!-- end id412 -->

<!-- npu="910b" id211 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id211 -->
<!-- npu="A3" id212 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id212 -->

<!-- npu="910b,A3" id413 -->
**限制与说明**： `self`仅支持int8

</div>
<!-- end id413 -->

</div>
<!-- end id434 -->

### <code><i>class</i></code> torch.CharStorage

<div style="margin-left: 2em">

**原生文档**：[torch.CharStorage](https://pytorch.org/docs/2.14/storage.html#torch.CharStorage)

**产品支持情况**：

<!-- npu="910b" id166 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id166 -->
<!-- npu="A3" id167 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id167 -->
<!-- npu="950" id168 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id168 -->

<a class="method_anchor" id="torch_CharStorage_dtype"></a>

> <font size="3">dtype()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.CharStorage.dtype](https://pytorch.org/docs/2.14/storage.html#torch.CharStorage.dtype)

**产品支持情况**：

<!-- npu="910b" id169 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id169 -->
<!-- npu="A3" id170 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id170 -->
<!-- npu="950" id171 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id171 -->

</div>

</div>

### <code><i>class</i></code> torch.ByteStorage

<div style="margin-left: 2em">

**原生文档**：[torch.ByteStorage](https://pytorch.org/docs/2.14/storage.html#torch.ByteStorage)

**产品支持情况**：

<!-- npu="910b" id172 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id172 -->
<!-- npu="A3" id173 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id173 -->
<!-- npu="950" id174 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id174 -->

<a class="method_anchor" id="torch_ByteStorage_dtype"></a>

> <font size="3">dtype()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.ByteStorage.dtype](https://pytorch.org/docs/2.14/storage.html#torch.ByteStorage.dtype)

**产品支持情况**：

<!-- npu="910b" id175 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id175 -->
<!-- npu="A3" id176 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id176 -->
<!-- npu="950" id177 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id177 -->

</div>

</div>

### <code><i>class</i></code> torch.BoolStorage

<div style="margin-left: 2em">

**原生文档**：[torch.BoolStorage](https://pytorch.org/docs/2.14/storage.html#torch.BoolStorage)

**产品支持情况**：

<!-- npu="910b" id178 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id178 -->
<!-- npu="A3" id179 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id179 -->
<!-- npu="950" id180 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id180 -->

<a class="method_anchor" id="torch_BoolStorage_dtype"></a>

> <font size="3">dtype()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.BoolStorage.dtype](https://pytorch.org/docs/2.14/storage.html#torch.BoolStorage.dtype)

**产品支持情况**：

<!-- npu="910b" id181 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id181 -->
<!-- npu="A3" id182 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id182 -->
<!-- npu="950" id183 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id183 -->

</div>

</div>

<!-- npu="910b,A3" id435 -->
### <code><i>class</i></code> torch.QInt32Storage

<div style="margin-left: 2em">

**原生文档**：[torch.QInt32Storage](https://pytorch.org/docs/2.14/storage.html#torch.QInt32Storage)

<!-- npu="910b,A3" id414 -->
<a class="method_anchor" id="torch_QInt32Storage_dtype"></a>

> <font size="3">dtype()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.QInt32Storage.dtype](https://pytorch.org/docs/2.14/storage.html#torch.QInt32Storage.dtype)

**产品支持情况**：
<!-- end id414 -->

<!-- npu="910b" id217 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id217 -->
<!-- npu="A3" id218 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id218 -->

<!-- npu="910b,A3" id415 -->
**限制与说明**： `self`仅支持int32

</div>
<!-- end id415 -->

</div>
<!-- end id435 -->

### <code><i>class</i></code> torch.QUInt4x2Storage

<div style="margin-left: 2em">

**原生文档**：[torch.QUInt4x2Storage](https://pytorch.org/docs/2.14/storage.html#torch.QUInt4x2Storage)

**产品支持情况**：

<!-- npu="910b" id220 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id220 -->
<!-- npu="A3" id221 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id221 -->
<!-- npu="950" id222 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id222 -->

<!-- npu="910b,A3" id416 -->
<a class="method_anchor" id="torch_QUInt4x2Storage_dtype"></a>

> <font size="3">dtype()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.QUInt4x2Storage.dtype](https://pytorch.org/docs/2.14/storage.html#torch.QUInt4x2Storage.dtype)

**产品支持情况**：
<!-- end id416 -->

<!-- npu="910b" id223 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id223 -->
<!-- npu="A3" id224 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id224 -->

<!-- npu="910b,A3" id417 -->
**限制与说明**： `self`仅支持uint8

</div>
<!-- end id417 -->

</div>

### <code><i>class</i></code> torch.QUInt2x4Storage

<div style="margin-left: 2em">

**原生文档**：[torch.QUInt2x4Storage](https://pytorch.org/docs/2.14/storage.html#torch.QUInt2x4Storage)

**产品支持情况**：

<!-- npu="910b" id226 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id226 -->
<!-- npu="A3" id227 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id227 -->
<!-- npu="950" id228 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id228 -->

<!-- npu="910b,A3" id418 -->
<a class="method_anchor" id="torch_QUInt2x4Storage_dtype"></a>

> <font size="3">dtype()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.QUInt2x4Storage.dtype](https://pytorch.org/docs/2.14/storage.html#torch.QUInt2x4Storage.dtype)

**产品支持情况**：
<!-- end id418 -->

<!-- npu="910b" id229 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id229 -->
<!-- npu="A3" id230 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id230 -->

<!-- npu="910b,A3" id419 -->
**限制与说明**： `self`仅支持uint8

</div>
<!-- end id419 -->

</div>
