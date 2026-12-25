# torch.linalg

> [!NOTE]
>
> - If an API has "Constraints & Notes", it means that the support level of the API on the Ascend NPU differs from the native version. Refer to the specific notes to ensure compatibility with the Ascend NPU platform.
> - The scope of this support list is subject to the [PyTorch native documentation](https://pytorch.org/docs/2.14/). APIs not listed in the native documentation are outside the scope of this list. APIs that exist in the native documentation but are not included in this list have not been verified yet. Use them with caution. We will update the document after verification is complete.
> - Product support scope: This document only lists verified products.
> - The modules listed in this directory are consistent with the native documentation. For module-related notes, refer to the native documentation [LINK](https://pytorch.org/docs/2.14/linalg.html).

<div style="border:1px solid #d1d5da;margin:10px 0;padding:16px 20px;background-color:#f3f4f5;border-radius:.25rem">
<div style="margin: 8px 0"><font size="5"><b>Contents</b></font></div>

- [Matrix Properties](#matrix-properties)
- [Decompositions](#decompositions)
- [Solvers](#solvers)
- [Inverses](#inverses)
- [Matrix Functions](#matrix-functions)
- [Matrix Products](#matrix-products)
- [Tensor Operations](#tensor-operations)
- [Misc](#misc)
- [Experimental Functions](#experimental-functions)

</div>

<div style="display:none;">

## &#8203;torch.linalg

</div>

## Matrix Properties

### torch.linalg.norm

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.norm](https://pytorch.org/docs/2.14/generated/torch.linalg.norm.html)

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

**Constraints & Notes**: `input` only supports bf16, fp16, fp32.

</div>

### torch.linalg.vector\_norm

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.vector\_norm](https://docs.pytorch.org/docs/2.14/generated/torch.linalg.vector_norm.html#torch.linalg.vector_norm)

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

### torch.linalg.matrix_norm

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.matrix_norm](https://docs.pytorch.org/docs/2.14/generated/torch.linalg.matrix_norm.html#torch.linalg.matrix_norm)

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

### torch.linalg.det

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.det](https://docs.pytorch.org/docs/2.14/generated/torch.linalg.det.html#torch.linalg.det)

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

### torch.linalg.cond

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.cond](https://docs.pytorch.org/docs/2.14/generated/torch.linalg.cond.html#torch.linalg.cond)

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

## Decompositions

### torch.linalg.cholesky

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.cholesky](https://pytorch.org/docs/2.14/generated/torch.linalg.cholesky.html)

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

**Constraints & Notes**: `A` only supports fp32.

</div>

### torch.linalg.qr

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.qr](https://pytorch.org/docs/2.14/generated/torch.linalg.qr.html)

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

**Constraints & Notes**: `A` only supports fp32, fp64, complex64, complex128.

</div>

### torch.linalg.lu

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.lu](https://docs.pytorch.org/docs/2.14/generated/torch.linalg.lu.html#torch.linalg.lu)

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

### torch.linalg.lu\_factor

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.lu\_factor](https://docs.pytorch.org/docs/2.14/generated/torch.linalg.lu_factor.html#torch.linalg.lu_factor)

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

### torch.linalg.eig

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.eig](https://docs.pytorch.org/docs/2.14/generated/torch.linalg.eig.html#torch.linalg.eig)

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

### torch.linalg.eigvals

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.eigvals](https://docs.pytorch.org/docs/2.14/generated/torch.linalg.eigvals.html#torch.linalg.eigvals)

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

</div>

### torch.linalg.eigh

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.eigh](https://docs.pytorch.org/docs/2.14/generated/torch.linalg.eigh.html#torch.linalg.eigh)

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

### torch.linalg.eigvalsh

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.eigvalsh](https://docs.pytorch.org/docs/2.14/generated/torch.linalg.eigvalsh.html#torch.linalg.eigvalsh)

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

</div>

### torch.linalg.svd

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.svd](https://docs.pytorch.org/docs/2.14/generated/torch.linalg.svd.html#torch.linalg.svd)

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

### torch.linalg.svdvals

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.svdvals](https://docs.pytorch.org/docs/2.14/generated/torch.linalg.svdvals.html#torch.linalg.svdvals)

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

## Solvers

### torch.linalg.solve

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.solve](https://docs.pytorch.org/docs/2.14/generated/torch.linalg.solve.html#torch.linalg.solve)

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

### torch.linalg.solve_triangular

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.solve_triangular](https://pytorch.org/docs/2.14/generated/torch.linalg.solve_triangular.html)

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

**Constraints & Notes**: `A`, `B` only support fp32, fp64, complex64, complex128.

</div>

### torch.linalg.lu\_solve

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.lu\_solve](https://docs.pytorch.org/docs/2.14/generated/torch.linalg.lu_solve.html#torch.linalg.lu_solve)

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

### torch.linalg.lstsq

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.lstsq](https://pytorch.org/docs/2.14/generated/torch.linalg.lstsq.html)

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

**Constraints & Notes**: May fall back to CPU execution.

</div>

## Inverses

### torch.linalg.inv

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.inv](https://docs.pytorch.org/docs/2.14/generated/torch.linalg.inv.html#torch.linalg.inv)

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

### torch.linalg.pinv

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.pinv](https://docs.pytorch.org/docs/2.14/generated/torch.linalg.pinv.html#torch.linalg.pinv)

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

## Matrix Functions

### torch.linalg.matrix_exp

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.matrix_exp](https://docs.pytorch.org/docs/2.14/generated/torch.linalg.matrix_exp.html#torch.linalg.matrix_exp)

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

### torch.linalg.matrix_sqrth

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.matrix_sqrth](https://docs.pytorch.org/docs/2.14/generated/torch.linalg.matrix_sqrth.html#torch.linalg.matrix_sqrth)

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

**Constraints & Notes**:

- Only the float32 (fp32) type is supported. float64 and complex types are not supported.
- The input supports up to 8 dimensions, of which dimensions 7-8 are supported only by <term>Atlas A2 training products</term> and <term>Atlas A3 training products</term>.

</div>

### torch.linalg.matrix\_power

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.matrix\_power](https://docs.pytorch.org/docs/2.14/generated/torch.linalg.matrix_power.html#torch.linalg.matrix_power)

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

## Matrix Products

### torch.linalg.cross

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.cross](https://docs.pytorch.org/docs/2.14/generated/torch.linalg.cross.html#torch.linalg.cross)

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

### torch.linalg.matmul

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.matmul](https://pytorch.org/docs/2.14/generated/torch.linalg.matmul.html)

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

**Constraints & Notes**:

- `input` only supports fp16, fp32.
- The input supports a maximum of 6 dimensions.

</div>

### torch.linalg.vecdot

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.vecdot](https://docs.pytorch.org/docs/2.14/generated/torch.linalg.vecdot.html#torch.linalg.vecdot)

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

### torch.linalg.multi\_dot

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.multi\_dot](https://docs.pytorch.org/docs/2.14/generated/torch.linalg.multi_dot.html#torch.linalg.multi_dot)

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

### torch.linalg.householder\_product

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.householder\_product](https://docs.pytorch.org/docs/2.14/generated/torch.linalg.householder_product.html#torch.linalg.householder_product)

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

## Tensor Operations

### torch.linalg.tensorinv

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.tensorinv](https://docs.pytorch.org/docs/2.14/generated/torch.linalg.tensorinv.html#torch.linalg.tensorinv)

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

### torch.linalg.tensorsolve

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.tensorsolve](https://docs.pytorch.org/docs/2.14/generated/torch.linalg.tensorsolve.html#torch.linalg.tensorsolve)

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

## Misc

### torch.linalg.vander

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.vander](https://docs.pytorch.org/docs/2.14/generated/torch.linalg.vander.html#torch.linalg.vander)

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

## Experimental Functions

### torch.linalg.cholesky\_ex

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.cholesky\_ex](https://docs.pytorch.org/docs/2.14/generated/torch.linalg.cholesky_ex.html#torch.linalg.cholesky_ex)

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

### torch.linalg.inv_ex

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.inv_ex](https://docs.pytorch.org/docs/2.14/generated/torch.linalg.inv_ex.html#torch.linalg.inv_ex)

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

### torch.linalg.solve\_ex

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.solve\_ex](https://docs.pytorch.org/docs/2.14/generated/torch.linalg.solve_ex.html#torch.linalg.solve_ex)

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

### torch.linalg.lu\_factor\_ex

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.lu\_factor\_ex](https://docs.pytorch.org/docs/2.14/generated/torch.linalg.lu_factor_ex.html#torch.linalg.lu_factor_ex)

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

### torch.linalg.ldl_factor

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.ldl_factor](https://pytorch.org/docs/2.14/generated/torch.linalg.ldl_factor.html)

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

### torch.linalg.ldl\_factor\_ex

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.ldl\_factor\_ex](https://docs.pytorch.org/docs/2.14/generated/torch.linalg.ldl_factor_ex.html#torch.linalg.ldl_factor_ex)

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

</div>

### torch.linalg.ldl_solve

<div style="margin-left: 2em">

**Native Documentation**: [torch.linalg.ldl_solve](https://docs.pytorch.org/docs/2.14/generated/torch.linalg.ldl_solve.html#torch.linalg.ldl_solve)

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
