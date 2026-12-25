# torch.nn.attention

> [!NOTE]
>
> - If an API has "Constraints & Notes", it means that the support level of the API on the Ascend NPU differs from the native version. Refer to the specific notes to ensure compatibility with the Ascend NPU platform.
> - Some APIs exist in the [PyTorch Community Documentation](https://docs.pytorch.org/docs/2.16/) but are not included in this support list. These APIs have not been verified yet. Use them with caution. We will continue the verification work and update the document upon completion.
> - Product support scope: This document only provides verified product information. Unverified products are temporarily excluded.
> - The modules listed in this directory are consistent with the native documentation. For module-related notes, refer to the native documentation [LINK](https://docs.pytorch.org/docs/2.16/nn.attention.html).

<div style="border:1px solid #d1d5da;margin:10px 0;padding:16px 20px;background-color:#f3f4f5;border-radius:.25rem">
<div style="margin: 8px 0"><font size="5"><b>Contents</b></font></div>

- [Utils](#utils)
- [Submodules](#submodules)

</div>

## Utils

### torch.nn.attention.sdpa_kernel

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.sdpa_kernel](https://docs.pytorch.org/docs/2.16/generated/torch.nn.attention.sdpa_kernel.html#torch.nn.attention.sdpa_kernel)

**Support Status**:

<!-- npu="910b" id37 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id37 -->
<!-- npu="A3" id38 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id38 -->
<!-- npu="950" id39 -->
- <term>Ascend 950PR products</term>: Supported
<!-- end id39 -->

</div>

### <code><i>class</i></code> torch.nn.attention.SDPBackend

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.SDPBackend](https://docs.pytorch.org/docs/2.16/generated/torch.nn.attention.SDPBackend.html)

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

### torch.nn.attention.enable_cudnn_sdp_python

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.enable_cudnn_sdp_python](https://docs.pytorch.org/docs/2.16/generated/torch.nn.attention.enable_cudnn_sdp_python.html#torch.nn.attention.enable_cudnn_sdp_python)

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

### torch.nn.attention.cudnn_sdp_python_enabled

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.cudnn_sdp_python_enabled](https://docs.pytorch.org/docs/2.16/generated/torch.nn.attention.cudnn_sdp_python_enabled.html#torch.nn.attention.cudnn_sdp_python_enabled)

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

</div>

### torch.nn.attention.is_cudnn_sdp_python_available

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.is_cudnn_sdp_python_available](https://docs.pytorch.org/docs/2.16/generated/torch.nn.attention.is_cudnn_sdp_python_available.html#torch.nn.attention.is_cudnn_sdp_python_available)

**Support Status**:

<!-- npu="910b" id2015 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2015 -->
<!-- npu="A3" id2016 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2016 -->
<!-- npu="950" id2017 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id2017 -->

</div>

## Submodules

### torch.nn.attention.flex_attention

#### BlockMask Utilities

##### torch.nn.attention.flex_attention.create_mask

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.flex_attention.create_mask](https://docs.pytorch.org/docs/2.16/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.create_mask)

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

##### torch.nn.attention.flex_attention.noop_mask

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.flex_attention.noop_mask](https://docs.pytorch.org/docs/2.16/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.noop_mask)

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

**Native Documentation**: [torch.nn.attention.flex_attention.BlockMask](https://docs.pytorch.org/docs/2.16/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask)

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

**Native Documentation**: [torch.nn.attention.flex_attention.BlockMask.BLOCK_SIZE](https://docs.pytorch.org/docs/2.16/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask)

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

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_full_q_indices"></a>

> <font size="3">full_q_indices</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.flex_attention.BlockMask.full_q_indices](https://docs.pytorch.org/docs/2.16/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.full_q_indices)

**Support Status**:

<!-- npu="910b" id40 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id40 -->
<!-- npu="A3" id41 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id41 -->
<!-- npu="950" id42 -->
- <term>Ascend 950PR products</term>: Supported
<!-- end id42 -->

</div>

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_kv_indices"></a>

> <font size="3">kv_indices</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.flex_attention.BlockMask.kv_indices](https://docs.pytorch.org/docs/2.16/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.kv_indices)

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

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_seq_lengths"></a>

> <font size="3">seq\_lengths</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.flex_attention.BlockMask.seq_lengths](https://docs.pytorch.org/docs/2.16/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.seq_lengths)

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

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_shape"></a>

> <font size="3"><code><i>property</i></code> shape</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.flex_attention.BlockMask.shape](https://docs.pytorch.org/docs/2.16/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.shape)

**Support Status**:

<!-- npu="910b" id2003 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2003 -->
<!-- npu="A3" id2004 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2004 -->
<!-- npu="950" id2005 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id2005 -->

</div>

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_sparsity"></a>

> <font size="3">sparsity()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.flex_attention.BlockMask.sparsity](https://docs.pytorch.org/docs/2.16/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.sparsity)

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

**Native Documentation**: [torch.nn.attention.flex_attention.BlockMask.to](https://docs.pytorch.org/docs/2.16/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.to)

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

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_to_dense"></a>

> <font size="3">to_dense()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.flex_attention.BlockMask.to_dense](https://docs.pytorch.org/docs/2.16/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.to_dense)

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

> <font size="3">to_string()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.flex_attention.BlockMask.to_string](https://docs.pytorch.org/docs/2.16/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.to_string)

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

<a class="method_anchor" id="torch_nn_attention_flex_attention_BlockMask_from_kv_blocks"></a>

> <font size="3">from_kv_blocks()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.flex\_attention.BlockMask.from\_kv\_blocks](https://docs.pytorch.org/docs/2.16/nn.attention.flex_attention.html#torch.nn.attention.flex_attention.BlockMask.from_kv_blocks)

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

</div>

### torch.nn.attention.bias

#### torch.nn.attention.bias.causal_lower_right

<div style="margin-left: 2em">

**Native Documentation**: [torch.nn.attention.bias.causal_lower_right](https://docs.pytorch.org/docs/2.16/generated/torch.nn.attention.bias.causal_lower_right.html)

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
