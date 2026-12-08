# torch.export

> [!NOTE]
>
> - 若API标注有“限制与说明”，表示该API在昇腾NPU上的支持度和原生版本存在差异，请务必查阅具体说明，以确保适配昇腾NPU平台。
> - 本支持清单的范围以[PyTorch社区文档](https://pytorch.org/docs/2.10/)为准，社区文档中未列出的接口不在本清单范围内；已在社区文档中存在但未收录于本清单的API尚未验证，请谨慎使用，我们将在验证完成后更新文档。
> - 产品支持范围说明：文档中仅提供已验证的产品信息，未经过验证产品暂不纳入。
> - 目录下罗列的模块和原生文档一致，对于模块的相关说明请查看原生文档[LINK](https://pytorch.org/docs/2.10/export.html)。

<div style="border:1px solid #d1d5da;margin:10px 0;padding:16px 20px;background-color:#f3f4f5;border-radius:.25rem">
<div style="margin: 8px 0"><font size="5"><b>目录</b></font></div>

- [API Reference](#api-reference)

</div>

<div style="display:none;">

## &#8203;torch.export

</div>

## API Reference

### <code><i>class</i></code> torch.export.dynamic_shapes.Dim

<div style="margin-left: 2em">

**原生文档**：[torch.export.dynamic_shapes.Dim](https://pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.dynamic_shapes.Dim)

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

### <code><i>class</i></code> torch.export.dynamic_shapes.ShapesCollection

<div style="margin-left: 2em">

**原生文档**：[torch.export.dynamic_shapes.ShapesCollection](https://pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.dynamic_shapes.ShapesCollection)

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

<a class="method_anchor" id="torch_export_dynamic_shapes_ShapesCollection_dynamic_shapes"></a>

> <font size="3">dynamic_shapes()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.export.dynamic_shapes.ShapesCollection.dynamic_shapes](https://pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.dynamic_shapes.ShapesCollection.dynamic_shapes)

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

</div>

### torch.export.dynamic_shapes.refine_dynamic_shapes_from_suggested_fixes

<div style="margin-left: 2em">

**原生文档**：[torch.export.dynamic_shapes.refine_dynamic_shapes_from_suggested_fixes](https://pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.dynamic_shapes.refine_dynamic_shapes_from_suggested_fixes)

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

### <code><i>class</i></code> torch.export.graph_signature.CustomObjArgument

<div style="margin-left: 2em">

**原生文档**：[torch.export.graph_signature.CustomObjArgument](https://pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.graph_signature.CustomObjArgument)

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

</div>

### <code><i>class</i></code> torch.export.graph_signature.ExportBackwardSignature

<div style="margin-left: 2em">

**原生文档**：[torch.export.graph_signature.ExportBackwardSignature](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.graph_signature.ExportBackwardSignature)

**产品支持情况**：

<!-- npu="910b" id91 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id91 -->
<!-- npu="A3" id92 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id92 -->
<!-- npu="950" id93 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id93 -->

</div>

### <code><i>class</i></code> torch.export.ModuleCallEntry

<div style="margin-left: 2em">

**原生文档**：[torch.export.ModuleCallEntry](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.exported_program.ModuleCallEntry)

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

### torch.export.export

<div style="margin-left: 2em">

**原生文档**：[torch.export.export](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.export)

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

### torch.export.save

<div style="margin-left: 2em">

**原生文档**：[torch.export.save](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.save)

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

### torch.export.load

<div style="margin-left: 2em">

**原生文档**：[torch.export.load](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.load)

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

### torch.export.register_dataclass

<div style="margin-left: 2em">

**原生文档**：[torch.export.register_dataclass](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.register_dataclass)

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

### <code><i>class</i></code> torch.export.decomp_utils.CustomDecompTable

<div style="margin-left: 2em">

**原生文档**：[torch.export.decomp_utils.CustomDecompTable](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.decomp_utils.CustomDecompTable)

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

<a class="method_anchor" id="torch_export_decomp_utils_CustomDecompTable_copy"></a>

> <font size="3">copy()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.export.decomp_utils.CustomDecompTable.copy](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.decomp_utils.CustomDecompTable.copy)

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

<a class="method_anchor" id="torch_export_decomp_utils_CustomDecompTable_items"></a>

> <font size="3">items()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.export.decomp_utils.CustomDecompTable.items](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.decomp_utils.CustomDecompTable.items)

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

<a class="method_anchor" id="torch_export_decomp_utils_CustomDecompTable_keys"></a>

> <font size="3">keys()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.export.decomp_utils.CustomDecompTable.keys](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.decomp_utils.CustomDecompTable.keys)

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

<a class="method_anchor" id="torch_export_decomp_utils_CustomDecompTable_materialize"></a>

> <font size="3">materialize()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.export.decomp_utils.CustomDecompTable.materialize](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.decomp_utils.CustomDecompTable.materialize)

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

<a class="method_anchor" id="torch_export_decomp_utils_CustomDecompTable_pop"></a>

> <font size="3">pop()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.export.decomp_utils.CustomDecompTable.pop](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.decomp_utils.CustomDecompTable.pop)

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

<a class="method_anchor" id="torch_export_decomp_utils_CustomDecompTable_update"></a>

> <font size="3">update()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.export.decomp_utils.CustomDecompTable.update](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.decomp_utils.CustomDecompTable.update)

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

</div>

### <code><i>class</i></code> torch.export.graph_signature.ExportGraphSignature

<div style="margin-left: 2em">

**原生文档**：[torch.export.graph_signature.ExportGraphSignature](https://pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.graph_signature.ExportGraphSignature)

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

<a class="method_anchor" id="torch_export_graph_signature_ExportGraphSignature_get_replace_hook"></a>

> <font size="3">get_replace_hook()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.export.graph_signature.ExportGraphSignature.get_replace_hook](https://pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.graph_signature.ExportGraphSignature.get_replace_hook)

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

<a class="method_anchor" id="torch_export_graph_signature_ExportGraphSignature_replace_all_uses"></a>

> <font size="3">replace_all_uses()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.export.graph_signature.ExportGraphSignature.replace_all_uses](https://pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.graph_signature.ExportGraphSignature.replace_all_uses)

**产品支持情况**：

<!-- npu="910b" id133 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id133 -->
<!-- npu="A3" id134 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id134 -->
<!-- npu="950" id135 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id135 -->

</div>

</div>

### <code><i>class</i></code> torch.export.graph_signature.InputKind

<div style="margin-left: 2em">

**原生文档**：[torch.export.graph_signature.InputKind](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.graph_signature.InputKind)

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

### <code><i>class</i></code> torch.export.graph_signature.InputSpec

<div style="margin-left: 2em">

**原生文档**：[torch.export.graph_signature.InputSpec](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.graph_signature.InputSpec)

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

### <code><i>class</i></code> torch.export.graph_signature.OutputKind

<div style="margin-left: 2em">

**原生文档**：[torch.export.graph_signature.OutputKind](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.graph_signature.OutputKind)

**产品支持情况**：

<!-- npu="910b" id58 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id58 -->
<!-- npu="A3" id59 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id59 -->
<!-- npu="950" id60 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id60 -->

</div>

### <code><i>class</i></code> torch.export.graph_signature.OutputSpec

<div style="margin-left: 2em">

**原生文档**：[torch.export.graph_signature.OutputSpec](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.graph_signature.OutputSpec)

**产品支持情况**：

<!-- npu="910b" id61 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id61 -->
<!-- npu="A3" id62 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id62 -->
<!-- npu="950" id63 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id63 -->

</div>

### <code><i>class</i></code> torch.export.graph_signature.SymBoolArgument

<div style="margin-left: 2em">

**原生文档**：[torch.export.graph_signature.SymBoolArgument](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.graph_signature.SymBoolArgument)

**产品支持情况**：

<!-- npu="910b" id64 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id64 -->
<!-- npu="A3" id65 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id65 -->
<!-- npu="950" id66 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id66 -->

</div>

### <code><i>class</i></code> torch.export.graph_signature.SymFloatArgument

<div style="margin-left: 2em">

**原生文档**：[torch.export.graph_signature.SymFloatArgument](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.graph_signature.SymFloatArgument)

**产品支持情况**：

<!-- npu="910b" id67 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id67 -->
<!-- npu="A3" id68 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id68 -->
<!-- npu="950" id69 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id69 -->

</div>

### <code><i>class</i></code> torch.export.graph_signature.SymIntArgument

<div style="margin-left: 2em">

**原生文档**：[torch.export.graph_signature.SymIntArgument](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.graph_signature.SymIntArgument)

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

### torch.export.passes.move_to_device_pass

<div style="margin-left: 2em">

**原生文档**：[torch.export.passes.move_to_device_pass](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.passes.move_to_device_pass)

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

### <code><i>class</i></code> torch.export.ExportedProgram

<div style="margin-left: 2em">

**原生文档**：[torch.export.ExportedProgram](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.ExportedProgram)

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

<a class="method_anchor" id="torch_export_ExportedProgram_buffers"></a>

> <font size="3">buffers()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.export.ExportedProgram.buffers](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.ExportedProgram.buffers)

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

<a class="method_anchor" id="torch_export_ExportedProgram_module"></a>

> <font size="3">module()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.export.ExportedProgram.module](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.ExportedProgram.module)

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

<a class="method_anchor" id="torch_export_ExportedProgram_named_buffers"></a>

> <font size="3">named_buffers()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.export.ExportedProgram.named_buffers](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.ExportedProgram.named_buffers)

**产品支持情况**：

<!-- npu="910b" id109 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id109 -->
<!-- npu="A3" id110 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id110 -->
<!-- npu="950" id111 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id111 -->

</div>

<a class="method_anchor" id="torch_export_ExportedProgram_named_parameters"></a>

> <font size="3">named_parameters()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.export.ExportedProgram.named_parameters](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.ExportedProgram.named_parameters)

**产品支持情况**：

<!-- npu="910b" id97 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id97 -->
<!-- npu="A3" id98 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id98 -->
<!-- npu="950" id99 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id99 -->

</div>

<a class="method_anchor" id="torch_export_ExportedProgram_parameters"></a>

> <font size="3">parameters()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.export.ExportedProgram.parameters](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.ExportedProgram.parameters)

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

<a class="method_anchor" id="torch_export_ExportedProgram_run_decompositions"></a>

> <font size="3">run_decompositions()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.export.ExportedProgram.run_decompositions](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.ExportedProgram.run_decompositions)

**产品支持情况**：

<!-- npu="910b" id103 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id103 -->
<!-- npu="A3" id104 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id104 -->
<!-- npu="950" id105 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id105 -->

</div>

</div>

### <code><i>class</i></code> torch.export.ModuleCallSignature

<div style="margin-left: 2em">

**原生文档**：[torch.export.ModuleCallSignature](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.exported_program.ModuleCallSignature)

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

### <code><i>class</i></code> torch.export.unflatten.FlatArgsAdapter

<div style="margin-left: 2em">

**原生文档**：[torch.export.unflatten.FlatArgsAdapter](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.unflatten.FlatArgsAdapter)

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

<a class="method_anchor" id="torch_export_unflatten_FlatArgsAdapter_adapt"></a>

> <font size="3">adapt()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.export.unflatten.FlatArgsAdapter.adapt](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.unflatten.FlatArgsAdapter.adapt)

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

</div>

### <code><i>class</i></code> torch.export.unflatten.InterpreterModule

<div style="margin-left: 2em">

**原生文档**：[torch.export.unflatten.InterpreterModule](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.unflatten.InterpreterModule)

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

### <code><i>class</i></code> torch.export.unflatten.InterpreterModuleDispatcher

<div style="margin-left: 2em">

**原生文档**：[torch.export.unflatten.InterpreterModuleDispatcher](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.unflatten.InterpreterModuleDispatcher)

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

### torch.export.unflatten.unflatten

<div style="margin-left: 2em">

**原生文档**：[torch.export.unflatten.unflatten](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.unflatten.unflatten)

**产品支持情况**：

<!-- npu="910b" id82 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id82 -->
<!-- npu="A3" id83 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id83 -->
<!-- npu="950" id84 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id84 -->

</div>

### torch.export.exported_program.default_decompositions

<div style="margin-left: 2em">

**原生文档**：[torch.export.exported_program.default_decompositions](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.exported_program.default_decompositions)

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
