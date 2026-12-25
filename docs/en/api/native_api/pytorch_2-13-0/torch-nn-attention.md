# torch.nn.attention

> [!NOTE]
>
> - If an API has "Constraints & Notes", it means that the support level of the API on the Ascend NPU differs from the native version. Refer to the specific notes to ensure compatibility with the Ascend NPU platform.
> - The scope of this support list is subject to the [PyTorch Community Documentation](https://pytorch.org/docs/2.13/). APIs not listed in the community documentation are outside the scope of this list. APIs that exist in the community documentation but are not included in this list have not been verified yet. Use them with caution. We will update the document after verification is complete.
> - Product support scope: This document only provides verified product information. Unverified products are temporarily excluded.
> - The modules listed in this directory are consistent with the native documentation. For module-related notes, refer to the native documentation [LINK](https://docs.pytorch.org/docs/2.13/nn.attention.html).

<div style="border:1px solid #d1d5da;margin:10px 0;padding:16px 20px;background-color:#f3f4f5;border-radius:.25rem">
<div style="margin: 8px 0"><font size="5"><b>Contents</b></font></div>

- [Utils](#utils)
- [Submodules](#submodules)

</div>

<div style="display:none;">

## &#8203;torch.nn.attention

</div>

## Utils

### torch.nn.attention.sdpa_kernel

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.sdpa_kernel](https://docs.pytorch.org/docs/2.13/generated/torch.nn.attention.sdpa_kernel.html#torch.nn.attention.sdpa_kernel)

**Support Status**:

<!-- npu="910b" id1032 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1032 -->
<!-- npu="A3" id1033 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1033 -->
<!-- npu="950" id1034 -->
- <term>Ascend 950PR products</term>: Supported
<!-- end id1034 -->

</div>

### <code><i>class</i></code> torch.nn.attention.SDPBackend

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.SDPBackend](https://docs.pytorch.org/docs/2.13/generated/torch.nn.attention.SDPBackend.html)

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

<a class="method_anchor" id="torch_nn_attention_SDPBackend_name"></a>

> <font size="3">name</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.SDPBackend.name](https://docs.pytorch.org/docs/2.13/generated/torch.nn.attention.SDPBackend.html#torch.nn.attention.SDPBackend.name)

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

## Submodules

### torch.nn.attention.flex_attention

#### BlockMask Utilities

##### torch.nn.attention.flex_attention.create_block_mask

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.flex_attention.create_block_mask](https://docs.pytorch.org/docs/2.13/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.create_block_mask)

**Support Status**:

<!-- npu="910b" id2009 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2009 -->
<!-- npu="A3" id2010 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2010 -->
<!-- npu="950" id2011 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id2011 -->

</div>


##### torch.nn.attention.flex_attention.create_mask

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.flex_attention.create_mask](https://docs.pytorch.org/docs/2.13/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.create_mask)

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

##### torch.nn.attention.flex_attention.and_masks

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.flex_attention.and_masks](https://docs.pytorch.org/docs/2.13/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.and_masks)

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

##### torch.nn.attention.flex_attention.or_masks

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.flex_attention.or_masks](https://docs.pytorch.org/docs/2.13/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.or_masks)

**Support Status**:

<!-- npu="910b" id1017 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1017 -->
<!-- npu="A3" id1018 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1018 -->
<!-- npu="950" id1019 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1019 -->

</div>

##### torch.nn.attention.flex_attention.noop_mask

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.flex_attention.noop_mask](https://docs.pytorch.org/docs/2.13/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.noop_mask)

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

#### BlockMask

##### <code><i>class</i></code> torch.nn.attention.flex_attention.BlockMask

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.flex_attention.BlockMask](https://docs.pytorch.org/docs/2.13/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask)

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

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_BLOCK_SIZE"></a>

> <font size="3">BLOCK_SIZE</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.flex_attention.BlockMask.BLOCK_SIZE](https://docs.pytorch.org/docs/2.13/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask)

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

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_from_kv_blocks"></a>

> <font size="3">from_kv_blocks()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.flex_attention.BlockMask.from_kv_blocks](https://docs.pytorch.org/docs/2.13/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.from_kv_blocks)

**Support Status**:

<!-- npu="910b" id1029 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1029 -->
<!-- npu="A3" id1030 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1030 -->
<!-- npu="950" id1031 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1031 -->

</div>

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_full_kv_indices"></a>

> <font size="3">full_kv_indices</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.flex\_attention.BlockMask.full\_kv\_indices](https://docs.pytorch.org/docs/2.13/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.full_kv_indices)

**Support Status**:

<!-- npu="910b" id3012 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id3012 -->
<!-- npu="A3" id3013 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id3013 -->
<!-- npu="950" id3014 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id3014 -->

</div>

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_full_q_indices"></a>

> <font size="3">full_q_indices</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.flex_attention.BlockMask.full_q_indices](https://docs.pytorch.org/docs/2.13/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.full_q_indices)

**Support Status**:

<!-- npu="910b" id1035 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1035 -->
<!-- npu="A3" id1036 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1036 -->
<!-- npu="950" id1037 -->
- <term>Ascend 950PR products</term>: Supported
<!-- end id1037 -->

</div>

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_full_q_num_blocks"></a>

> <font size="3">full_q_num_blocks</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.flex_attention.BlockMask.full_q_num_blocks](https://docs.pytorch.org/docs/2.13/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.full_q_num_blocks)

**Support Status**:

<!-- npu="910b" id2012 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2012 -->
<!-- npu="A3" id2013 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2013 -->
<!-- npu="950" id2014 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id2014 -->

**Constraints & Notes**:

- This attribute is an ordinary Python member that stores the number of complete query blocks. Its value is a `Tensor` or `None`. Reading this attribute does not execute attention forward or backward computation.

</div>

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_kv_indices"></a>

> <font size="3">kv_indices</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.flex_attention.BlockMask.kv_indices](https://docs.pytorch.org/docs/2.13/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.kv_indices)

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

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_mask_mod"></a>

> <font size="3">mask_mod</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.flex_attention.BlockMask.mask_mod](https://docs.pytorch.org/docs/2.13/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.mask_mod)

**Support Status**:

<!-- npu="910b" id3007 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id3007 -->
<!-- npu="A3" id3008 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id3008 -->
<!-- npu="950" id3009 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id3009 -->

</div>

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_q_indices"></a>

> <font size="3">q_indices</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.flex_attention.BlockMask.q_indices](https://docs.pytorch.org/docs/2.13/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.q_indices)

**Support Status**:

<!-- npu="910b" id2006 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2006 -->
<!-- npu="A3" id2007 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2007 -->
<!-- npu="950" id2008 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id2008 -->

</div>

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_seq_lengths"></a>

> <font size="3">seq_lengths</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.flex_attention.BlockMask.seq_lengths](https://docs.pytorch.org/docs/2.13/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.seq_lengths)

**Support Status**:

<!-- npu="910b" id1014 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1014 -->
<!-- npu="A3" id1015 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1015 -->
<!-- npu="950" id1016 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1016 -->

</div>

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_shape"></a>

> <font size="3"><code><i>property</i></code> shape</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.flex_attention.BlockMask.shape](https://docs.pytorch.org/docs/2.13/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.shape)

**Support Status**:

<!-- npu="910b" id1020 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1020 -->
<!-- npu="A3" id1021 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1021 -->
<!-- npu="950" id1022 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1022 -->

</div>

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_sparsity"></a>

> <font size="3">sparsity()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.flex_attention.BlockMask.sparsity](https://docs.pytorch.org/docs/2.13/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.sparsity)

**Support Status**:

<!-- npu="910b" id2000 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2000 -->
<!-- npu="A3" id2001 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2001 -->
<!-- npu="950" id2002 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id2002 -->

</div>

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_to"></a>

> <font size="3">to()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.flex_attention.BlockMask.to](https://docs.pytorch.org/docs/2.13/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.to)

**Support Status**:

<!-- npu="910b" id1023 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1023 -->
<!-- npu="A3" id1024 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1024 -->
<!-- npu="950" id1025 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1025 -->

</div>

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_to_dense"></a>

> <font size="3">to_dense()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.flex_attention.BlockMask.to_dense](https://docs.pytorch.org/docs/2.13/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.to_dense)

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

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_to_string"></a>

> <font size="3">to_string</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.flex_attention.BlockMask.to_string](https://docs.pytorch.org/docs/2.13/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.to_string)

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

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_as_tuple"></a>

> <font size="3">as_tuple()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.flex_attention.BlockMask.as_tuple](https://docs.pytorch.org/docs/2.13/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.as_tuple)

**Support Status**:

<!-- npu="910b" id9001 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id9001 -->
<!-- npu="A3" id9002 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id9002 -->
<!-- npu="950" id9003 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id9003 -->

</div>

</div>

### torch.nn.attention.bias

#### <code><i>class</i></code> torch.nn.attention.bias.CausalBias

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.bias.CausalBias](https://docs.pytorch.org/docs/2.13/generated/torch.nn.attention.bias.CausalBias.html)

**Support Status**:

<!-- npu="910b" id1041 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1041 -->
<!-- npu="A3" id1042 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1042 -->
<!-- npu="950" id1043 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1043 -->

**Constraints & Notes**:

- When `LOWER_RIGHT` is used, if the sequence lengths of query and key differ, the `value` gradient obtained by backpropagation may have errors compared with the CPU computation results.

</div>

#### torch.nn.attention.bias.causal_lower_right

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.bias.causal_lower_right](https://docs.pytorch.org/docs/2.13/generated/torch.nn.attention.bias.causal_lower_right.html)

**Support Status**:

<!-- npu="910b" id1026 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id1026 -->
<!-- npu="A3" id1027 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id1027 -->
<!-- npu="950" id1028 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id1028 -->

</div>

#### torch.nn.attention.bias.causal_upper_left

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.bias.causal_upper_left](https://docs.pytorch.org/docs/2.13/generated/torch.nn.attention.bias.causal_upper_left.html#torch.nn.attention.bias.causal_upper_left)

**Support Status**:

<!-- npu="910b" id3001 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id3001 -->
<!-- npu="A3" id3002 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id3002 -->
<!-- npu="950" id3003 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id3003 -->

</div>

#### torch.nn.attention.bias.CausalVariant

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.bias.CausalVariant](https://docs.pytorch.org/docs/2.13/generated/torch.nn.attention.bias.CausalVariant.html#torch.nn.attention.bias.CausalVariant)

**Support Status**:

<!-- npu="910b" id3004 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id3004 -->
<!-- npu="A3" id3005 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id3005 -->
<!-- npu="950" id3006 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id3006 -->

</div>
