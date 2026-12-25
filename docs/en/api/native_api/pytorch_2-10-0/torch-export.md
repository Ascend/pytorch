# torch.export

> [!NOTE]
>
> - If an API has "Constraints & Notes", it means that the support level of the API on the Ascend NPU differs from the native version. Refer to the specific notes to ensure compatibility with the Ascend NPU platform.
> - This support list is based on the [PyTorch Community Documentation](https://pytorch.org/docs/2.10/). Interfaces not listed in the community documentation are outside the scope of this list; APIs that exist in the community documentation but are not included in this list have not been verified. Use them with caution. We will update the document after verification is complete.
> - Product support scope: This document only provides verified product information. Unverified products are temporarily excluded.
> - The modules listed in this directory are consistent with the native documentation. For module-related notes, refer to the native documentation [LINK](https://pytorch.org/docs/2.10/export.html).

<div style="border:1px solid #d1d5da;margin:10px 0;padding:16px 20px;background-color:#f3f4f5;border-radius:.25rem">
<div style="margin: 8px 0"><font size="5"><b>Contents</b></font></div>

- [API Reference](#api-reference)

</div>

<div style="display:none;">

## &#8203;torch.export

</div>

## API Reference

### <code><i>class</i></code> torch.export.dynamic_shapes.Dim

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.dynamic_shapes.Dim](https://pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.dynamic_shapes.Dim)

**Support Status**:

<!-- npu="910b" id112 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id112 -->
<!-- npu="A3" id113 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id113 -->
<!-- npu="950" id114 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id114 -->

</div>

### <code><i>class</i></code> torch.export.dynamic_shapes.ShapesCollection

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.dynamic_shapes.ShapesCollection](https://pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.dynamic_shapes.ShapesCollection)

**Support Status**:

<!-- npu="910b" id115 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id115 -->
<!-- npu="A3" id116 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id116 -->
<!-- npu="950" id117 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id117 -->

<a class="method_anchor" id="torch_export_dynamic_shapes_ShapesCollection_dynamic_shapes"></a>

> <font size="3">dynamic_shapes()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.dynamic_shapes.ShapesCollection.dynamic_shapes](https://pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.dynamic_shapes.ShapesCollection.dynamic_shapes)

**Support Status**:

<!-- npu="910b" id118 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id118 -->
<!-- npu="A3" id119 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id119 -->
<!-- npu="950" id120 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id120 -->

</div>

</div>

### torch.export.dynamic_shapes.refine_dynamic_shapes_from_suggested_fixes

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.dynamic_shapes.refine_dynamic_shapes_from_suggested_fixes](https://pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.dynamic_shapes.refine_dynamic_shapes_from_suggested_fixes)

**Support Status**:

<!-- npu="910b" id121 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id121 -->
<!-- npu="A3" id122 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id122 -->
<!-- npu="950" id123 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id123 -->

</div>

### <code><i>class</i></code> torch.export.graph_signature.CustomObjArgument

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.graph_signature.CustomObjArgument](https://pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.graph_signature.CustomObjArgument)

**Support Status**:

<!-- npu="910b" id124 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id124 -->
<!-- npu="A3" id125 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id125 -->
<!-- npu="950" id126 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id126 -->

</div>

### <code><i>class</i></code> torch.export.graph_signature.ExportBackwardSignature

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.graph_signature.ExportBackwardSignature](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.graph_signature.ExportBackwardSignature)

**Support Status**:

<!-- npu="910b" id91 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id91 -->
<!-- npu="A3" id92 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id92 -->
<!-- npu="950" id93 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id93 -->

</div>

### <code><i>class</i></code> torch.export.ModuleCallEntry

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.ModuleCallEntry](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.exported_program.ModuleCallEntry)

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

### torch.export.export

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.export](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.export)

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

### torch.export.save

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.save](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.save)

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

### torch.export.load

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.load](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.load)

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

### torch.export.register_dataclass

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.register_dataclass](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.register_dataclass)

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

### <code><i>class</i></code> torch.export.decomp_utils.CustomDecompTable

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.decomp_utils.CustomDecompTable](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.decomp_utils.CustomDecompTable)

**Support Status**:

<!-- npu="910b" id85 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id85 -->
<!-- npu="A3" id86 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id86 -->
<!-- npu="950" id87 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id87 -->

<a class="method_anchor" id="torch_export_decomp_utils_CustomDecompTable_copy"></a>

> <font size="3">copy()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.decomp_utils.CustomDecompTable.copy](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.decomp_utils.CustomDecompTable.copy)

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

</div>

<a class="method_anchor" id="torch_export_decomp_utils_CustomDecompTable_items"></a>

> <font size="3">items()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.decomp_utils.CustomDecompTable.items](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.decomp_utils.CustomDecompTable.items)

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

<a class="method_anchor" id="torch_export_decomp_utils_CustomDecompTable_keys"></a>

> <font size="3">keys()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.decomp_utils.CustomDecompTable.keys](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.decomp_utils.CustomDecompTable.keys)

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

<a class="method_anchor" id="torch_export_decomp_utils_CustomDecompTable_materialize"></a>

> <font size="3">materialize()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.decomp_utils.CustomDecompTable.materialize](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.decomp_utils.CustomDecompTable.materialize)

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

<a class="method_anchor" id="torch_export_decomp_utils_CustomDecompTable_pop"></a>

> <font size="3">pop()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.decomp_utils.CustomDecompTable.pop](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.decomp_utils.CustomDecompTable.pop)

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

<a class="method_anchor" id="torch_export_decomp_utils_CustomDecompTable_update"></a>

> <font size="3">update()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.decomp_utils.CustomDecompTable.update](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.decomp_utils.CustomDecompTable.update)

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

</div>

### <code><i>class</i></code> torch.export.graph_signature.ExportGraphSignature

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.graph_signature.ExportGraphSignature](https://pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.graph_signature.ExportGraphSignature)

**Support Status**:

<!-- npu="910b" id127 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id127 -->
<!-- npu="A3" id128 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id128 -->
<!-- npu="950" id129 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id129 -->

<a class="method_anchor" id="torch_export_graph_signature_ExportGraphSignature_get_replace_hook"></a>

> <font size="3">get_replace_hook()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.graph_signature.ExportGraphSignature.get_replace_hook](https://pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.graph_signature.ExportGraphSignature.get_replace_hook)

**Support Status**:

<!-- npu="910b" id130 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id130 -->
<!-- npu="A3" id131 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id131 -->
<!-- npu="950" id132 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id132 -->

</div>

<a class="method_anchor" id="torch_export_graph_signature_ExportGraphSignature_replace_all_uses"></a>

> <font size="3">replace_all_uses()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.graph_signature.ExportGraphSignature.replace_all_uses](https://pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.graph_signature.ExportGraphSignature.replace_all_uses)

**Support Status**:

<!-- npu="910b" id133 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id133 -->
<!-- npu="A3" id134 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id134 -->
<!-- npu="950" id135 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id135 -->

</div>

</div>

### <code><i>class</i></code> torch.export.graph_signature.InputKind

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.graph_signature.InputKind](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.graph_signature.InputKind)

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

### <code><i>class</i></code> torch.export.graph_signature.InputSpec

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.graph_signature.InputSpec](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.graph_signature.InputSpec)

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

### <code><i>class</i></code> torch.export.graph_signature.OutputKind

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.graph_signature.OutputKind](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.graph_signature.OutputKind)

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

### <code><i>class</i></code> torch.export.graph_signature.OutputSpec

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.graph_signature.OutputSpec](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.graph_signature.OutputSpec)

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

### <code><i>class</i></code> torch.export.graph_signature.SymBoolArgument

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.graph_signature.SymBoolArgument](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.graph_signature.SymBoolArgument)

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

### <code><i>class</i></code> torch.export.graph_signature.SymFloatArgument

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.graph_signature.SymFloatArgument](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.graph_signature.SymFloatArgument)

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

### <code><i>class</i></code> torch.export.graph_signature.SymIntArgument

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.graph_signature.SymIntArgument](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.graph_signature.SymIntArgument)

**Support Status**:

<!-- npu="910b" id70 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id70 -->
<!-- npu="A3" id71 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id71 -->
<!-- npu="950" id72 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id72 -->

</div>

### torch.export.passes.move_to_device_pass

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.passes.move_to_device_pass](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.passes.move_to_device_pass)

**Support Status**:

<!-- npu="910b" id73 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id73 -->
<!-- npu="A3" id74 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id74 -->
<!-- npu="950" id75 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id75 -->

</div>

### <code><i>class</i></code> torch.export.ExportedProgram

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.ExportedProgram](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.ExportedProgram)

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

<a class="method_anchor" id="torch_export_ExportedProgram_buffers"></a>

> <font size="3">buffers()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.ExportedProgram.buffers](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.ExportedProgram.buffers)

**Support Status**:

<!-- npu="910b" id106 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id106 -->
<!-- npu="A3" id107 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id107 -->
<!-- npu="950" id108 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id108 -->

</div>

<a class="method_anchor" id="torch_export_ExportedProgram_module"></a>

> <font size="3">module()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.ExportedProgram.module](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.ExportedProgram.module)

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

<a class="method_anchor" id="torch_export_ExportedProgram_named_buffers"></a>

> <font size="3">named_buffers()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.ExportedProgram.named_buffers](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.ExportedProgram.named_buffers)

**Support Status**:

<!-- npu="910b" id109 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id109 -->
<!-- npu="A3" id110 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id110 -->
<!-- npu="950" id111 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id111 -->

</div>

<a class="method_anchor" id="torch_export_ExportedProgram_named_parameters"></a>

> <font size="3">named_parameters()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.ExportedProgram.named_parameters](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.ExportedProgram.named_parameters)

**Support Status**:

<!-- npu="910b" id97 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id97 -->
<!-- npu="A3" id98 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id98 -->
<!-- npu="950" id99 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id99 -->

</div>

<a class="method_anchor" id="torch_export_ExportedProgram_parameters"></a>

> <font size="3">parameters()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.ExportedProgram.parameters](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.ExportedProgram.parameters)

**Support Status**:

<!-- npu="910b" id100 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id100 -->
<!-- npu="A3" id101 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id101 -->
<!-- npu="950" id102 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id102 -->

</div>

<a class="method_anchor" id="torch_export_ExportedProgram_run_decompositions"></a>

> <font size="3">run_decompositions()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.ExportedProgram.run_decompositions](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.ExportedProgram.run_decompositions)

**Support Status**:

<!-- npu="910b" id103 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id103 -->
<!-- npu="A3" id104 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id104 -->
<!-- npu="950" id105 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id105 -->

</div>

</div>

### <code><i>class</i></code> torch.export.ModuleCallSignature

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.ModuleCallSignature](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.exported_program.ModuleCallSignature)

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

### <code><i>class</i></code> torch.export.unflatten.FlatArgsAdapter

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.unflatten.FlatArgsAdapter](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.unflatten.FlatArgsAdapter)

**Support Status**:

<!-- npu="910b" id88 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id88 -->
<!-- npu="A3" id89 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id89 -->
<!-- npu="950" id90 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id90 -->

<a class="method_anchor" id="torch_export_unflatten_FlatArgsAdapter_adapt"></a>

> <font size="3">adapt()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.unflatten.FlatArgsAdapter.adapt](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.unflatten.FlatArgsAdapter.adapt)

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

### <code><i>class</i></code> torch.export.unflatten.InterpreterModule

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.unflatten.InterpreterModule](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.unflatten.InterpreterModule)

**Support Status**:

<!-- npu="910b" id76 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id76 -->
<!-- npu="A3" id77 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id77 -->
<!-- npu="950" id78 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id78 -->

</div>

### <code><i>class</i></code> torch.export.unflatten.InterpreterModuleDispatcher

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.unflatten.InterpreterModuleDispatcher](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.unflatten.InterpreterModuleDispatcher)

**Support Status**:

<!-- npu="910b" id79 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id79 -->
<!-- npu="A3" id80 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id80 -->
<!-- npu="950" id81 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id81 -->

</div>

### torch.export.unflatten.unflatten

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.unflatten.unflatten](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.unflatten.unflatten)

**Support Status**:

<!-- npu="910b" id82 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id82 -->
<!-- npu="A3" id83 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id83 -->
<!-- npu="950" id84 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id84 -->

</div>

### torch.export.exported_program.default_decompositions

<div style="margin-left: 2em">

**Native Documentation**: [torch.export.exported_program.default_decompositions](https://docs.pytorch.org/docs/2.10/user_guide/torch_compiler/export/api_reference.html#torch.export.exported_program.default_decompositions)

**Support Status**:

<!-- npu="910b" id94 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id94 -->
<!-- npu="A3" id95 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id95 -->
<!-- npu="950" id96 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id96 -->

</div>
