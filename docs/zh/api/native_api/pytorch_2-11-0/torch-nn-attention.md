# torch.nn.attention

> [!NOTE]
>
> - 若API标注有“限制与说明”，表示该API在昇腾NPU上的支持度和原生版本存在差异，请务必查阅具体说明，以确保适配昇腾NPU平台。
> - 本支持清单的范围以[PyTorch社区文档](https://pytorch.org/docs/2.11/)为准，社区文档中未列出的接口不在本清单范围内；已在社区文档中存在但未收录于本清单的API尚未验证，请谨慎使用，我们将在验证完成后更新文档。
> - 产品支持范围说明：文档中仅提供已验证的产品信息，未经过验证产品暂不纳入。
> - 目录下罗列的模块和原生文档一致，对于模块的相关说明请查看原生文档[torch.nn.attention](https://docs.pytorch.org/docs/2.11/nn.attention.html)。

<div style="border:1px solid #d1d5da;margin:10px 0;padding:16px 20px;background-color:#f3f4f5;border-radius:.25rem">
<div style="margin: 8px 0"><font size="5"><b>目录</b></font></div>

- [Utils](#utils)
- [Submodules](#submodules)

</div>

<div style="display:none;">

## &#8203;torch.nn.attention

</div>

## Utils

### torch.nn.attention.sdpa_kernel

<div style="margin-left: 2em">

**原生文档**：[torch.nn.attention.sdpa_kernel](https://docs.pytorch.org/docs/2.11/generated/torch.nn.attention.sdpa_kernel.html#torch.nn.attention.sdpa_kernel)

**产品支持情况**：

<!-- npu="910b" id1035 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1035 -->
<!-- npu="A3" id1036 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1036 -->
<!-- npu="950" id1037 -->
- <term>Ascend 950PR系列产品</term>：支持
<!-- end id1037 -->

</div>

### <code><i>class</i></code> torch.nn.attention.SDPBackend

<div style="margin-left: 2em">

**原生文档**：[torch.nn.attention.SDPBackend](https://docs.pytorch.org/docs/2.11/generated/torch.nn.attention.SDPBackend.html)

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

<a class="method_anchor" id="torch_nn_attention_SDPBackend_name"></a>

> <font size="3">name</font>

<div style="margin-left: 2em">

**原生文档**：[torch.nn.attention.SDPBackend.name](https://docs.pytorch.org/docs/2.11/generated/torch.nn.attention.SDPBackend.html#torch.nn.attention.SDPBackend.name)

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

</div>

## Submodules

### torch.nn.attention.flex_attention

#### BlockMask Utilities

##### torch.nn.attention.flex_attention.create_block_mask

<div style="margin-left: 2em">

**原生文档**：[torch.nn.attention.flex_attention.create_block_mask](https://docs.pytorch.org/docs/2.11/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.create_block_mask)

**产品支持情况**：

<!-- npu="910b" id2009 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id2009 -->
<!-- npu="A3" id2010 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2010 -->
<!-- npu="950" id2011 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id2011 -->

</div>


##### torch.nn.attention.flex_attention.create_mask

<div style="margin-left: 2em">

**原生文档**：[torch.nn.attention.flex_attention.create_mask](https://docs.pytorch.org/docs/2.11/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.create_mask)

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

##### torch.nn.attention.flex_attention.and_masks

<div style="margin-left: 2em">

**原生文档**：[torch.nn.attention.flex_attention.and_masks](https://docs.pytorch.org/docs/2.11/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.and_masks)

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

##### torch.nn.attention.flex_attention.or_masks

<div style="margin-left: 2em">

**原生文档**：[torch.nn.attention.flex_attention.or_masks](https://docs.pytorch.org/docs/2.11/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.or_masks)

**产品支持情况**：

<!-- npu="910b" id1020 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1020 -->
<!-- npu="A3" id1021 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1021 -->
<!-- npu="950" id1022 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1022 -->

</div>

##### torch.nn.attention.flex_attention.noop_mask

<div style="margin-left: 2em">

**原生文档**：[torch.nn.attention.flex_attention.noop_mask](https://docs.pytorch.org/docs/2.11/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.noop_mask)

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

#### BlockMask

##### <code><i>class</i></code> torch.nn.attention.flex_attention.BlockMask

<div style="margin-left: 2em">

**原生文档**：[torch.nn.attention.flex_attention.BlockMask](https://docs.pytorch.org/docs/2.11/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask)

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

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_BLOCK_SIZE"></a>

> <font size="3">BLOCK_SIZE</font>

<div style="margin-left: 2em">

**原生文档**：[torch.nn.attention.flex_attention.BlockMask.BLOCK_SIZE](https://docs.pytorch.org/docs/2.11/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask)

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

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_from_kv_blocks"></a>

> <font size="3">from_kv_blocks()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.nn.attention.flex_attention.BlockMask.from_kv_blocks](https://docs.pytorch.org/docs/2.11/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.from_kv_blocks)

**产品支持情况**：

<!-- npu="910b" id1032 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1032 -->
<!-- npu="A3" id1033 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1033 -->
<!-- npu="950" id1034 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1034 -->

</div>

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_full_kv_indices"></a>

> <font size="3">full_kv_indices</font>

<div style="margin-left: 2em">

**原生文档**：[torch.nn.attention.flex\_attention.BlockMask.full\_kv\_indices](https://docs.pytorch.org/docs/2.11/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.full_kv_indices)

**产品支持情况**：

<!-- npu="910b" id3012 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id3012 -->
<!-- npu="A3" id3013 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id3013 -->
<!-- npu="950" id3014 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id3014 -->

</div>

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_full_q_indices"></a>

> <font size="3">full_q_indices</font>

<div style="margin-left: 2em">

**原生文档**：[torch.nn.attention.flex_attention.BlockMask.full_q_indices](https://docs.pytorch.org/docs/2.11/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.full_q_indices)

**产品支持情况**：

<!-- npu="910b" id1038 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1038 -->
<!-- npu="A3" id1039 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1039 -->
<!-- npu="950" id1040 -->
- <term>Ascend 950PR系列产品</term>：支持
<!-- end id1040 -->

</div>

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_full_q_num_blocks"></a>

> <font size="3">full_q_num_blocks</font>

<div style="margin-left: 2em">

**原生文档**：[torch.nn.attention.flex_attention.BlockMask.full_q_num_blocks](https://docs.pytorch.org/docs/2.11/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.full_q_num_blocks)

**产品支持情况**：

<!-- npu="910b" id2012 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id2012 -->
<!-- npu="A3" id2013 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2013 -->
<!-- npu="950" id2014 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id2014 -->

**限制与说明**：

- 此属性为普通Python成员，保存完整查询块的数量，值为 `Tensor` 或 `None`；读取此属性不执行注意力前向或反向计算。

</div>

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_kv_indices"></a>

> <font size="3">kv_indices</font>

<div style="margin-left: 2em">

**原生文档**：[torch.nn.attention.flex_attention.BlockMask.kv_indices](https://docs.pytorch.org/docs/2.11/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.kv_indices)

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

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_mask_mod"></a>

> <font size="3">mask_mod</font>

<div style="margin-left: 2em">

**原生文档**：[torch.nn.attention.flex_attention.BlockMask.mask_mod](https://docs.pytorch.org/docs/2.11/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.mask_mod)

**产品支持情况**：

<!-- npu="910b" id3007 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id3007 -->
<!-- npu="A3" id3008 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id3008 -->
<!-- npu="950" id3009 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id3009 -->

</div>

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_q_indices"></a>

> <font size="3">q_indices</font>

<div style="margin-left: 2em">

**原生文档**：[torch.nn.attention.flex_attention.BlockMask.q_indices](https://docs.pytorch.org/docs/2.11/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.q_indices)

**产品支持情况**：

<!-- npu="910b" id2006 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id2006 -->
<!-- npu="A3" id2007 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2007 -->
<!-- npu="950" id2008 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id2008 -->

</div>

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_seq_lengths"></a>

> <font size="3">seq_lengths</font>

<div style="margin-left: 2em">

**原生文档**：[torch.nn.attention.flex_attention.BlockMask.seq_lengths](https://docs.pytorch.org/docs/2.11/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.seq_lengths)

**产品支持情况**：

<!-- npu="910b" id1017 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1017 -->
<!-- npu="A3" id1018 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1018 -->
<!-- npu="950" id1019 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1019 -->

</div>

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_shape"></a>

> <font size="3"><code><i>property</i></code> shape</font>

<div style="margin-left: 2em">

**原生文档**：[torch.nn.attention.flex_attention.BlockMask.shape](https://docs.pytorch.org/docs/2.11/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.shape)

**产品支持情况**：

<!-- npu="910b" id1023 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1023 -->
<!-- npu="A3" id1024 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1024 -->
<!-- npu="950" id1025 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1025 -->

</div>

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_sparsity"></a>

> <font size="3">sparsity()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.nn.attention.flex_attention.BlockMask.sparsity](https://docs.pytorch.org/docs/2.11/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.sparsity)

**产品支持情况**：

<!-- npu="910b" id2000 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id2000 -->
<!-- npu="A3" id2001 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2001 -->
<!-- npu="950" id2002 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id2002 -->

</div>

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_to"></a>

> <font size="3">to()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.nn.attention.flex_attention.BlockMask.to](https://docs.pytorch.org/docs/2.11/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.to)

**产品支持情况**：

<!-- npu="910b" id1026 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1026 -->
<!-- npu="A3" id1027 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1027 -->
<!-- npu="950" id1028 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1028 -->

</div>

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_to_dense"></a>

> <font size="3">to_dense()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.nn.attention.flex_attention.BlockMask.to_dense](https://docs.pytorch.org/docs/2.11/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.to_dense)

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

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_to_string"></a>

> <font size="3">to_string()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.nn.attention.flex_attention.BlockMask.to_string](https://docs.pytorch.org/docs/2.11/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.to_string)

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

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_as_tuple"></a>

> <font size="3">as_tuple()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.nn.attention.flex_attention.BlockMask.as_tuple](https://docs.pytorch.org/docs/2.11/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.as_tuple)

**产品支持情况**：

<!-- npu="910b" id9001 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id9001 -->
<!-- npu="A3" id9002 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id9002 -->
<!-- npu="950" id9003 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id9003 -->

</div>

</div>

### torch.nn.attention.bias

#### <code><i>class</i></code> torch.nn.attention.bias.CausalBias

<div style="margin-left: 2em">

**原生文档**：[torch.nn.attention.bias.CausalBias](https://docs.pytorch.org/docs/2.11/generated/torch.nn.attention.bias.CausalBias.html)

**产品支持情况**：

<!-- npu="910b" id1041 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1041 -->
<!-- npu="A3" id1042 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1042 -->
<!-- npu="950" id1043 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1043 -->

**限制与说明**：

- 使用`LOWER_RIGHT`时，若query和key的序列长度不同，反向传播得到的`value`梯度与CPU计算结果相比可能存在误差。

</div>

#### torch.nn.attention.bias.causal_lower_right

<div style="margin-left: 2em">

**原生文档**：[torch.nn.attention.bias.causal_lower_right](https://docs.pytorch.org/docs/2.11/generated/torch.nn.attention.bias.causal_lower_right.html)

**产品支持情况**：

<!-- npu="910b" id1029 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id1029 -->
<!-- npu="A3" id1030 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id1030 -->
<!-- npu="950" id1031 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id1031 -->

</div>

#### torch.nn.attention.bias.causal_upper_left

<div style="margin-left: 2em">

**原生文档**：[torch.nn.attention.bias.causal_upper_left](https://docs.pytorch.org/docs/2.11/generated/torch.nn.attention.bias.causal_upper_left.html#torch.nn.attention.bias.causal_upper_left)

**产品支持情况**：

<!-- npu="910b" id3001 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id3001 -->
<!-- npu="A3" id3002 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id3002 -->
<!-- npu="950" id3003 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id3003 -->

</div>

#### torch.nn.attention.bias.CausalVariant

<div style="margin-left: 2em">

**原生文档**：[torch.nn.attention.bias.CausalVariant](https://docs.pytorch.org/docs/2.11/generated/torch.nn.attention.bias.CausalVariant.html#torch.nn.attention.bias.CausalVariant)

**产品支持情况**：

<!-- npu="910b" id3004 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id3004 -->
<!-- npu="A3" id3005 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id3005 -->
<!-- npu="950" id3006 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id3006 -->

</div>
