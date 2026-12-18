# torch.Storage

> [!NOTE]
>
> - 若API标注有“限制与说明”，表示该API在昇腾NPU上的支持度和原生版本存在差异，请务必查阅具体说明，以确保适配昇腾NPU平台。
> - 本支持清单的范围以[PyTorch社区文档](https://docs.pytorch.org/docs/2.16/)为准，社区文档中未列出的接口不在本清单范围内；已在社区文档中存在但未收录于本清单的API尚未验证，请谨慎使用，我们将在验证完成后更新文档。
> - 产品支持范围说明：文档中仅提供已验证的产品信息，未经过验证产品暂不纳入。
> - 目录下罗列的模块和原生文档一致，对于模块的相关说明请查看原生文档[LINK](https://docs.pytorch.org/docs/2.16/storage.html)。

<div style="border:1px solid #d1d5da;margin:10px 0;padding:16px 20px;background-color:#f3f4f5;border-radius:.25rem">
<div style="margin: 8px 0"><font size="5"><b>目录</b></font></div>

- [Special cases](#special-cases)

</div>

<div style="display:none;">

## &#8203;torch.Storage

</div>

## Special cases

### <code><i>class</i></code> torch.UntypedStorage

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage)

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

**原生文档**：[torch.UntypedStorage.bfloat16](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.bfloat16)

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

**原生文档**：[torch.UntypedStorage.bool](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.bool)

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

**原生文档**：[torch.UntypedStorage.byte](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.byte)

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

**原生文档**：[torch.UntypedStorage.byteswap](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.byteswap)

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

**原生文档**：[torch.UntypedStorage.char](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.char)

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

**原生文档**：[torch.UntypedStorage.clone](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.clone)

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

**原生文档**：[torch.UntypedStorage.complex_double](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.complex_double)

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

**原生文档**：[torch.UntypedStorage.complex_float](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.complex_float)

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

**原生文档**：[torch.UntypedStorage.copy_](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.copy_)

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

**原生文档**：[torch.UntypedStorage.cpu](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.cpu)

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

**原生文档**：[torch.UntypedStorage.cuda](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.cuda)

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

</div>

<a class="method_anchor" id="torch_UntypedStorage_data_ptr"></a>

> <font size="3">data_ptr()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.data_ptr](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.data_ptr)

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

**原生文档**：[torch.UntypedStorage.device](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.device)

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

**原生文档**：[torch.UntypedStorage.double](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.double)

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

**原生文档**：[torch.UntypedStorage.element_size](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.element_size)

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

**原生文档**：[torch.UntypedStorage.filename](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.filename)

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

**原生文档**：[torch.UntypedStorage.fill_](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.fill_)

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

**原生文档**：[torch.UntypedStorage.float](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.float)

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

**原生文档**：[torch.UntypedStorage.from_buffer](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.from_buffer)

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

**原生文档**：[torch.UntypedStorage.from_file](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.from_file)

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

**原生文档**：[torch.UntypedStorage.get_device](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.get_device)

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

**原生文档**：[torch.UntypedStorage.half](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.half)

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

**原生文档**：[torch.UntypedStorage.int](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.int)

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

**原生文档**：[torch.UntypedStorage.is_cuda](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.is_cuda)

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

**原生文档**：[torch.UntypedStorage.is_pinned](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.is_pinned)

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

**原生文档**：[torch.UntypedStorage.is_shared](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.is_shared)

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

<!-- npu="910b,A3" id386 -->
<a class="method_anchor" id="torch_UntypedStorage_is_sparse"></a>

> <font size="3">is_sparse()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.is_sparse](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.is_sparse)

**产品支持情况**：
<!-- end id386 -->

<!-- npu="910b" id100 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id100 -->
<!-- npu="A3" id101 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id101 -->

<!-- npu="910b,A3" id387 -->
</div>
<!-- end id387 -->

<!-- npu="910b,A3" id388 -->
<a class="method_anchor" id="torch_UntypedStorage_is_sparse_csr"></a>

> <font size="3">is_sparse_csr()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.is_sparse_csr](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.is_sparse_csr)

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

**原生文档**：[torch.UntypedStorage.long](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.long)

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

**原生文档**：[torch.UntypedStorage.nbytes](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.nbytes)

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

**原生文档**：[torch.UntypedStorage.new](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.new)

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

**原生文档**：[torch.UntypedStorage.pin_memory](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.pin_memory)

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

**原生文档**：[torch.UntypedStorage.resizable](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.resizable)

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

**原生文档**：[torch.UntypedStorage.resize_](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.resize_)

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

<!-- npu="910b,A3" id390 -->
<a class="method_anchor" id="torch_UntypedStorage_share_memory_"></a>

> <font size="3">share_memory_()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.share_memory_](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.share_memory_)

**产品支持情况**：
<!-- end id390 -->

<!-- npu="910b" id124 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id124 -->
<!-- npu="A3" id125 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id125 -->

<!-- npu="910b,A3" id391 -->
</div>
<!-- end id391 -->

<a class="method_anchor" id="torch_UntypedStorage_short"></a>

> <font size="3">short()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.UntypedStorage.short](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.short)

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

**原生文档**：[torch.UntypedStorage.size](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.size)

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

**原生文档**：[torch.UntypedStorage.to](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.to)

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

**原生文档**：[torch.UntypedStorage.tolist](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.tolist)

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

**原生文档**：[torch.UntypedStorage.type](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.type)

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

**原生文档**：[torch.UntypedStorage.untyped](https://docs.pytorch.org/docs/2.16/storage.html#torch.UntypedStorage.untyped)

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
