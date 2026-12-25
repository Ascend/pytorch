# torch.autograd

> [!NOTE]
>
> - If an API has "Constraints & Notes", it means that the support level of the API on the Ascend NPU differs from the native version. Refer to the specific notes to ensure compatibility with the Ascend NPU platform.
> - The scope of this support list is subject to the [PyTorch Community Documentation](https://pytorch.org/docs/2.13/). APIs not listed in the community documentation are outside the scope of this list. APIs that exist in the community documentation but are not included in this list have not been verified yet. Use them with caution. We will update the document after verification is complete.
> - Product support scope: This document only provides verified product information. Unverified products are temporarily excluded.
> - The modules listed in this directory are consistent with the native documentation. For module-related notes, refer to the native documentation [LINK](https://pytorch.org/docs/2.13/autograd.html).

<div style="border:1px solid #d1d5da;margin:10px 0;padding:16px 20px;background-color:#f3f4f5;border-radius:.25rem">
<div style="margin: 8px 0"><font size="5"><b>Contents</b></font></div>

- [Forward-mode Automatic Differentiation](#forward-mode-automatic-differentiation)
- [Functional higher level API](#functional-higher-level-api)
- [Function](#function)
- [Context method mixins](#context-method-mixins)
- [Custom Function utilities](#custom-function-utilities)
- [Numerical gradient checking](#numerical-gradient-checking)
- [Profiler](#profiler)
- [Debugging and anomaly detection](#debugging-and-anomaly-detection)
- [Autograd graph](#autograd-graph)

</div>

<div style="display:none;">

## &#8203;torch.autograd

</div>

### torch.autograd.backward

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.backward](https://pytorch.org/docs/2.13/generated/torch.autograd.backward.html)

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

**Constraints & Notes**:

- `tensors` only supports bf16, fp16, fp32, fp64
- Sparse tensors are not supported

</div>

### torch.autograd.grad

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.grad](https://pytorch.org/docs/2.13/generated/torch.autograd.grad.html)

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

## Forward-mode Automatic Differentiation

### torch.autograd.forward_ad.dual_level

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.forward_ad.dual_level](https://pytorch.org/docs/2.13/generated/torch.autograd.forward_ad.dual_level.html)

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

### torch.autograd.forward_ad.make_dual

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.forward_ad.make_dual](https://pytorch.org/docs/2.13/generated/torch.autograd.forward_ad.make_dual.html)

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

**Constraints & Notes**: `tensor` only supports fp32

</div>

### torch.autograd.forward_ad.unpack_dual

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.forward_ad.unpack_dual](https://pytorch.org/docs/2.13/generated/torch.autograd.forward_ad.unpack_dual.html)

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

**Constraints & Notes**: `tensor` only supports fp32

</div>

### torch.autograd.forward_ad.enter_dual_level

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.forward_ad.enter_dual_level](https://pytorch.org/docs/2.13/generated/torch.autograd.forward_ad.enter_dual_level.html#torch-autograd-forward-ad-enter-dual-level)

**Support Status**:

<!-- npu="910b" id214 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id214 -->
<!-- npu="A3" id215 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id215 -->
<!-- npu="950" id216 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id216 -->

</div>

### torch.autograd.forward_ad.exit_dual_level

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.forward_ad.exit_dual_level](https://docs.pytorch.org/docs/2.13/generated/torch.autograd.forward_ad.exit_dual_level.html)

**Support Status**:

<!-- npu="910b" id325 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id325 -->
<!-- npu="A3" id326 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id326 -->
<!-- npu="950" id327 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id327 -->

</div>

### <code><i>class</i></code> torch.autograd.forward_ad.UnpackedDualTensor

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.forward_ad.UnpackedDualTensor](https://pytorch.org/docs/2.13/generated/torch.autograd.forward_ad.UnpackedDualTensor.html)

**Support Status**:

<!-- npu="910b" id272 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id272 -->
<!-- npu="A3" id273 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id273 -->
<!-- npu="950" id274 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id274 -->

<a class="method_anchor" id="torch_autograd_forward_ad_UnpackedDualTensor_primal"></a>

> <font size="3">primal</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.forward_ad.UnpackedDualTensor.primal](https://pytorch.org/docs/2.13/generated/torch.autograd.forward_ad.UnpackedDualTensor.html#torch.autograd.forward_ad.UnpackedDualTensor.primal)

**Support Status**:

<!-- npu="910b" id244 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id244 -->
<!-- npu="A3" id245 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id245 -->
<!-- npu="950" id246 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id246 -->

</div>

<a class="method_anchor" id="torch_autograd_forward_ad_UnpackedDualTensor_count"></a>

> <font size="3">count()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.forward_ad.UnpackedDualTensor.count](https://pytorch.org/docs/2.13/generated/torch.autograd.forward_ad.UnpackedDualTensor.html#torch.autograd.forward_ad.UnpackedDualTensor.count)

**Support Status**:

<!-- npu="910b" id278 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id278 -->
<!-- npu="A3" id279 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id279 -->
<!-- npu="950" id280 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id280 -->

</div>

<a class="method_anchor" id="torch_autograd_forward_ad_UnpackedDualTensor_index"></a>

> <font size="3">index()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.forward_ad.UnpackedDualTensor.index](https://pytorch.org/docs/2.13/generated/torch.autograd.forward_ad.UnpackedDualTensor.html#torch.autograd.forward_ad.UnpackedDualTensor.index)

**Support Status**:

<!-- npu="910b" id2203 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2203 -->
<!-- npu="A3" id2204 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2204 -->
<!-- npu="950" id2205 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id2205 -->

</div>

<a class="method_anchor" id="torch_autograd_forward_ad_UnpackedDualTensor_tangent"></a>

> <font size="3">tangent</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.forward_ad.UnpackedDualTensor.tangent](https://pytorch.org/docs/2.13/generated/torch.autograd.forward_ad.UnpackedDualTensor.html#torch.autograd.forward_ad.UnpackedDualTensor.tangent)

**Support Status**:

<!-- npu="910b" id2206 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2206 -->
<!-- npu="A3" id2207 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2207 -->
<!-- npu="950" id2208 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id2208 -->

</div>

</div>

## Functional higher level API

### torch.autograd.functional.jacobian

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.functional.jacobian](https://pytorch.org/docs/2.13/generated/torch.autograd.functional.jacobian.html)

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

**Constraints & Notes**: `inputs` only supports fp32

</div>

### torch.autograd.functional.hessian

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.functional.hessian](https://pytorch.org/docs/2.13/generated/torch.autograd.functional.hessian.html)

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

**Constraints & Notes**: `inputs` only supports fp32

</div>

### torch.autograd.functional.vjp

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.functional.vjp](https://pytorch.org/docs/2.13/generated/torch.autograd.functional.vjp.html)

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

**Constraints & Notes**: `inputs` only supports fp32

</div>

### torch.autograd.functional.jvp

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.functional.jvp](https://pytorch.org/docs/2.13/generated/torch.autograd.functional.jvp.html)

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

**Constraints & Notes**: `inputs` only supports fp32

</div>

### torch.autograd.functional.vhp

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.functional.vhp](https://pytorch.org/docs/2.13/generated/torch.autograd.functional.vhp.html)

**Support Status**:

<!-- npu="910b" id67 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id67 -->
<!-- npu="A3" id68 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id68 -->
<!-- npu="950" id533 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id533 -->

**Constraints & Notes**: `inputs` only supports fp32

</div>

### torch.autograd.functional.hvp

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.functional.hvp](https://pytorch.org/docs/2.13/generated/torch.autograd.functional.hvp.html)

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

**Constraints & Notes**: `inputs` only supports fp32

</div>

## Function

### <code><i>class</i></code> torch.autograd.Function

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.Function](https://pytorch.org/docs/2.13/autograd.html#torch.autograd.Function)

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

<a class="method_anchor" id="torch_autograd_Function_forward"></a>

> <font size="3">forward()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.Function.forward](https://pytorch.org/docs/2.13/generated/torch.autograd.Function.forward.html)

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

<a class="method_anchor" id="torch_autograd_Function_backward"></a>

> <font size="3">backward()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.Function.backward](https://pytorch.org/docs/2.13/generated/torch.autograd.Function.backward.html)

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

<!-- npu="910b,A3" id254 -->
<a class="method_anchor" id="torch_autograd_Function_jvp"></a>

> <font size="3">jvp()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.Function.jvp](https://pytorch.org/docs/2.13/generated/torch.autograd.Function.jvp.html)

**Support Status**:
<!-- end id254 -->

<!-- npu="910b" id82 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id82 -->
<!-- npu="A3" id83 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id83 -->

<!-- npu="910b,A3" id255 -->
</div>
<!-- end id255 -->

<a class="method_anchor" id="torch_autograd_Function_vmap"></a>

> <font size="3">vmap()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.Function.vmap](https://pytorch.org/docs/2.13/generated/torch.autograd.Function.vmap.html)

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

</div>

## Context method mixins

### <code><i>class</i></code> torch.autograd.function.FunctionCtx

<div style="margin-left: 2em">

<a class="method_anchor" id="torch_autograd_function_FunctionCtx_mark_dirty"></a>

> <font size="3">mark_dirty()</font>

<div style="margin-left: 2em">

**Native Documentation**: [FunctionCtx.mark_dirty](https://pytorch.org/docs/2.13/generated/torch.autograd.function.FunctionCtx.mark_dirty.html)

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

<a class="method_anchor" id="torch_autograd_function_FunctionCtx_mark_non_differentiable"></a>

> <font size="3">mark_non_differentiable()</font>

<div style="margin-left: 2em">

**Native Documentation**: [FunctionCtx.mark_non_differentiable](https://pytorch.org/docs/2.13/generated/torch.autograd.function.FunctionCtx.mark_non_differentiable.html)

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

<a class="method_anchor" id="torch_autograd_function_FunctionCtx_save_for_backward"></a>

> <font size="3">save_for_backward()</font>

<div style="margin-left: 2em">

**Native Documentation**: [FunctionCtx.save_for_backward](https://pytorch.org/docs/2.13/generated/torch.autograd.function.FunctionCtx.save_for_backward.html)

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

<a class="method_anchor" id="torch_autograd_function_FunctionCtx_set_materialize_grads"></a>

> <font size="3">set_materialize_grads()</font>

<div style="margin-left: 2em">

**Native Documentation**: [FunctionCtx.set_materialize_grads](https://pytorch.org/docs/2.13/generated/torch.autograd.function.FunctionCtx.set_materialize_grads.html)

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

</div>

## Custom Function utilities

### torch.autograd.function.once_differentiable

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.function.once_differentiable](https://pytorch.org/docs/2.13/generated/torch.autograd.function.once_differentiable.html)

**Support Status**:

<!-- npu="910b" id226 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id226 -->
<!-- npu="A3" id227 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id227 -->
<!-- npu="950" id228 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id228 -->

</div>

### <code><i>class</i></code> torch.autograd.function.BackwardCFunction

<div style="margin-left: 2em">

<a class="method_anchor" id="torch_autograd_function_BackwardCFunction_apply"></a>

> <font size="3">apply()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.function.BackwardCFunction.apply](https://docs.pytorch.org/docs/2.13/generated/torch.autograd.function.BackwardCFunction.html#torch.autograd.function.BackwardCFunction.apply)

**Support Status**:

<!-- npu="910b" id196 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id196 -->
<!-- npu="A3" id197 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id197 -->
<!-- npu="950" id198 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id198 -->

</div>

<a class="method_anchor" id="torch_autograd_function_BackwardCFunction_apply_boxed"></a>

> <font size="3">apply_boxed()</font>

<div style="margin-left: 2em">

**Native Documentation**: [BackwardCFunction.apply_boxed](https://docs.pytorch.org/docs/2.13/generated/torch.autograd.function.BackwardCFunction.html#torch.autograd.function.BackwardCFunction.apply_boxed)

**Support Status**:

<!-- npu="910b" id609 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id609 -->
<!-- npu="A3" id610 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id610 -->
<!-- npu="950" id611 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id611 -->

</div>

<a class="method_anchor" id="torch_autograd_function_BackwardCFunction_apply_jvp"></a>

> <font size="3">apply_jvp()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.function.BackwardCFunction.apply_jvp](https://pytorch.org/docs/2.13/generated/torch.autograd.function.BackwardCFunction.html#torch.autograd.function.BackwardCFunction.apply_jvp)

**Support Status**:

<!-- npu="910b" id340 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id340 -->
<!-- npu="A3" id341 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id341 -->
<!-- npu="950" id342 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id342 -->

</div>

<a class="method_anchor" id="torch_autograd_function_BackwardCFunction_mark_dirty"></a>

> <font size="3">mark_dirty()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.function.BackwardCFunction.mark_dirty](https://pytorch.org/docs/2.13/generated/torch.autograd.function.BackwardCFunction.html#torch.autograd.function.BackwardCFunction.mark_dirty)

**Support Status**:

<!-- npu="910b" id343 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id343 -->
<!-- npu="A3" id344 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id344 -->
<!-- npu="950" id345 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id345 -->

</div>

<a class="method_anchor" id="torch_autograd_function_BackwardCFunction_mark_non_differentiable"></a>

> <font size="3">mark_non_differentiable()</font>

<div style="margin-left: 2em">

**Native Documentation**: [BackwardCFunction.mark_non_differentiable](https://docs.pytorch.org/docs/2.13/generated/torch.autograd.function.BackwardCFunction.html#torch.autograd.function.BackwardCFunction.mark_non_differentiable)

**Support Status**:

<!-- npu="910b" id600 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id600 -->
<!-- npu="A3" id601 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id601 -->
<!-- npu="950" id602 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id602 -->

</div>

<a class="method_anchor" id="torch_autograd_function_BackwardCFunction_save_for_backward"></a>

> <font size="3">save_for_backward()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.function.BackwardCFunction.save_for_backward](https://docs.pytorch.org/docs/2.13/generated/torch.autograd.function.BackwardCFunction.html#torch.autograd.function.BackwardCFunction.save_for_backward)

**Support Status**:

<!-- npu="910b" id501 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id501 -->
<!-- npu="A3" id502 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id502 -->
<!-- npu="950" id503 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id503 -->

</div>

<a class="method_anchor" id="torch_autograd_function_BackwardCFunction_save_for_forward"></a>

> <font size="3">save_for_forward()</font>

<div style="margin-left: 2em">

**Native Documentation**: [BackwardCFunction.save_for_forward](https://docs.pytorch.org/docs/2.13/generated/torch.autograd.function.BackwardCFunction.html#torch.autograd.function.BackwardCFunction.save_for_forward)

**Support Status**:

<!-- npu="910b" id603 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id603 -->
<!-- npu="A3" id604 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id604 -->
<!-- npu="950" id605 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id605 -->

</div>

<a class="method_anchor" id="torch_autograd_function_BackwardCFunction_set_materialize_grads"></a>

> <font size="3">set_materialize_grads()</font>

<div style="margin-left: 2em">

**Native Documentation**: [BackwardCFunction.set_materialize_grads](https://docs.pytorch.org/docs/2.13/generated/torch.autograd.function.BackwardCFunction.html#torch.autograd.function.BackwardCFunction.set_materialize_grads)

**Support Status**:

<!-- npu="910b" id606 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id606 -->
<!-- npu="A3" id607 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id607 -->
<!-- npu="950" id608 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id608 -->

</div>

</div>

### <code><i>class</i></code> torch.autograd.function.InplaceFunction

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.function.InplaceFunction](https://docs.pytorch.org/docs/2.13/generated/torch.autograd.function.InplaceFunction.html)

**Support Status**:

<!-- npu="910b" id328 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id328 -->
<!-- npu="A3" id329 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id329 -->
<!-- npu="950" id330 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id330 -->

<a class="method_anchor" id="torch_autograd_function_InplaceFunction_backward"></a>

> <font size="3">backward()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.function.InplaceFunction.backward](https://docs.pytorch.org/docs/2.13/generated/torch.autograd.function.InplaceFunction.html#torch.autograd.function.InplaceFunction.backward)

**Support Status**:

<!-- npu="910b" id331 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id331 -->
<!-- npu="A3" id332 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id332 -->
<!-- npu="950" id333 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id333 -->

</div>

<a class="method_anchor" id="torch_autograd_function_InplaceFunction_jvp"></a>

> <font size="3">jvp()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.function.InplaceFunction.jvp](https://docs.pytorch.org/docs/2.13/generated/torch.autograd.function.InplaceFunction.html#torch.autograd.function.InplaceFunction.jvp)

**Support Status**:

<!-- npu="910b" id334 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id334 -->
<!-- npu="A3" id335 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id335 -->
<!-- npu="950" id336 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id336 -->

</div>

<a class="method_anchor" id="torch_autograd_function_InplaceFunction_mark_dirty"></a>

> <font size="3">mark_dirty()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.function.InplaceFunction.mark_dirty](https://pytorch.org/docs/2.13/generated/torch.autograd.function.InplaceFunction.html#torch.autograd.function.InplaceFunction.mark_dirty)

**Support Status**:

<!-- npu="910b" id275 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id275 -->
<!-- npu="A3" id276 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id276 -->
<!-- npu="950" id277 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id277 -->

</div>

<a class="method_anchor" id="torch_autograd_function_InplaceFunction_save_for_backward"></a>

> <font size="3">save_for_backward()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.function.InplaceFunction.save_for_backward](https://pytorch.org/docs/2.13/generated/torch.autograd.function.InplaceFunction.html#torch.autograd.function.InplaceFunction.save_for_backward)

**Support Status**:

<!-- npu="910b" id2209 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2209 -->
<!-- npu="A3" id2210 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2210 -->
<!-- npu="950" id2211 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id2211 -->

</div>

<a class="method_anchor" id="torch_autograd_function_InplaceFunction_save_for_forward"></a>

> <font size="3">save_for_forward()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.function.InplaceFunction.save_for_forward](https://pytorch.org/docs/2.13/generated/torch.autograd.function.InplaceFunction.html#torch.autograd.function.InplaceFunction.save_for_forward)

**Support Status**:

<!-- npu="910b" id247 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id247 -->
<!-- npu="A3" id248 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id248 -->
<!-- npu="950" id249 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id249 -->

</div>

<a class="method_anchor" id="torch_autograd_function_InplaceFunction_vmap"></a>

> <font size="3">vmap()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.function.InplaceFunction.vmap](https://docs.pytorch.org/docs/2.13/generated/torch.autograd.function.InplaceFunction.html#torch.autograd.function.InplaceFunction.vmap)

**Support Status**:

<!-- npu="910b" id337 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id337 -->
<!-- npu="A3" id338 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id338 -->
<!-- npu="950" id339 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id339 -->

</div>

<a class="method_anchor" id="torch_autograd_function_InplaceFunction_vjp"></a>

> <font size="3">vjp()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.function.InplaceFunction.vjp](https://pytorch.org/docs/2.13/generated/torch.autograd.function.InplaceFunction.html#torch.autograd.function.InplaceFunction.vjp)

**Support Status**:

<!-- npu="910b" id490 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id490 -->
<!-- npu="A3" id491 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id491 -->
<!-- npu="950" id492 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id492 -->

</div>

<a class="method_anchor" id="torch_autograd_function_InplaceFunction_setup_context"></a>

> <font size="3">setup_context()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.function.InplaceFunction.setup_context](https://pytorch.org/docs/2.13/generated/torch.autograd.function.InplaceFunction.html#torch.autograd.function.InplaceFunction.setup_context)

**Support Status**:

<!-- npu="910b" id289 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id289 -->
<!-- npu="A3" id290 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id290 -->
<!-- npu="950" id291 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id291 -->

</div>

</div>

### <code><i>class</i></code> torch.autograd.function.NestedIOFunction

<div style="margin-left: 2em">

**Native Documentation**: [NestedIOFunction](https://pytorch.org/docs/2.13/generated/torch.autograd.function.NestedIOFunction.html)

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

<a class="method_anchor" id="torch_autograd_function_NestedIOFunction_backward"></a>

> <font size="3">backward()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.function.NestedIOFunction.backward](https://pytorch.org/docs/2.13/generated/torch.autograd.function.NestedIOFunction.html#torch.autograd.function.NestedIOFunction.backward)

**Support Status**:

<!-- npu="910b" id292 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id292 -->
<!-- npu="A3" id293 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id293 -->
<!-- npu="950" id294 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id294 -->

</div>

<a class="method_anchor" id="torch_autograd_function_NestedIOFunction_backward_extended"></a>

> <font size="3">backward_extended()</font>

<div style="margin-left: 2em">

**Native Documentation**: [NestedIOFunction.backward_extended](https://docs.pytorch.org/docs/2.13/generated/torch.autograd.function.NestedIOFunction.html#torch.autograd.function.NestedIOFunction.backward_extended)

**Support Status**:

<!-- npu="910b" id530 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id530 -->
<!-- npu="A3" id531 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id531 -->
<!-- npu="950" id532 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id532 -->

</div>

<a class="method_anchor" id="torch_autograd_function_NestedIOFunction_forward"></a>

> <font size="3">forward()</font>

<div style="margin-left: 2em">

**Native Documentation**: [NestedIOFunction.forward](https://pytorch.org/docs/2.13/generated/torch.autograd.function.NestedIOFunction.html#torch.autograd.function.NestedIOFunction.forward)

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

<a class="method_anchor" id="torch_autograd_function_NestedIOFunction_forward_extended"></a>

> <font size="3">forward_extended()</font>

<div style="margin-left: 2em">

**Native Documentation**: [NestedIOFunction.forward_extended](https://pytorch.org/docs/2.13/generated/torch.autograd.function.NestedIOFunction.html#torch.autograd.function.NestedIOFunction.forward_extended)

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

<a class="method_anchor" id="torch_autograd_function_NestedIOFunction_mark_dirty"></a>

> <font size="3">mark_dirty()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.function.NestedIOFunction.mark\_dirty](https://docs.pytorch.org/docs/2.13/generated/torch.autograd.function.NestedIOFunction.html#torch.autograd.function.NestedIOFunction.mark_dirty)

**Support Status**:

<!-- npu="910b" id269 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id269 -->
<!-- npu="A3" id270 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id270 -->
<!-- npu="950" id271 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id271 -->

**Constraints & Notes**: `NestedIOFunction` is a legacy class retained by PyTorch for backward compatibility. In new scenarios, it is recommended to use `torch.autograd.Function` and use `ctx.mark_dirty()` to mark the input `Tensor`s modified in place during the forward pass.

</div>

<a class="method_anchor" id="torch_autograd_function_NestedIOFunction_mark_non_differentiable"></a>

> <font size="3">mark_non_differentiable()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.function.NestedIOFunction.mark_non_differentiable](https://pytorch.org/docs/2.13/generated/torch.autograd.function.NestedIOFunction.html#torch.autograd.function.NestedIOFunction.mark_non_differentiable)

**Support Status**:

<!-- npu="910b" id510 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id510 -->
<!-- npu="A3" id511 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id511 -->
<!-- npu="950" id512 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id512 -->

</div>

<a class="method_anchor" id="torch_autograd_function_NestedIOFunction_save_for_backward"></a>

> <font size="3">save_for_backward()</font>

<div style="margin-left: 2em">

**Native Documentation**: [NestedIOFunction.save_for_backward](https://pytorch.org/docs/2.13/generated/torch.autograd.function.NestedIOFunction.html#torch.autograd.function.NestedIOFunction.save_for_backward)

**Support Status**:

<!-- npu="910b" id217 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id217 -->
<!-- npu="A3" id218 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id218 -->
<!-- npu="950" id219 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id219 -->

</div>

<a class="method_anchor" id="torch_autograd_function_NestedIOFunction_save_for_forward"></a>

> <font size="3">save_for_forward()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.function.NestedIOFunction.save_for_forward](https://pytorch.org/docs/2.13/generated/torch.autograd.function.NestedIOFunction.html#torch.autograd.function.NestedIOFunction.save_for_forward)

**Support Status**:

<!-- npu="910b" id2212 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2212 -->
<!-- npu="A3" id2213 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2213 -->
<!-- npu="950" id2214 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id2214 -->

</div>

<a class="method_anchor" id="torch_autograd_function_NestedIOFunction_saved_tensors"></a>

> <font size="3"><code><i>property</i></code> saved_tensors</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.function.NestedIOFunction.saved_tensors](https://pytorch.org/docs/2.13/generated/torch.autograd.function.NestedIOFunction.html#torch.autograd.function.NestedIOFunction.saved_tensors)

**Support Status**:

<!-- npu="910b" id283 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id283 -->
<!-- npu="A3" id284 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id284 -->
<!-- npu="950" id285 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id285 -->

</div>

<a class="method_anchor" id="torch_autograd_function_NestedIOFunction_set_materialize_grads"></a>

> <font size="3">set_materialize_grads()</font>

<div style="margin-left: 2em">

**Native Documentation**: [NestedIOFunction.set_materialize_grads](https://pytorch.org/docs/2.13/generated/torch.autograd.function.NestedIOFunction.html#torch.autograd.function.NestedIOFunction.set_materialize_grads)

**Support Status**:

<!-- npu="910b" id2200 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2200 -->
<!-- npu="A3" id2201 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2201 -->
<!-- npu="950" id2202 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id2202 -->

</div>

<a class="method_anchor" id="torch_autograd_function_NestedIOFunction_setup_context"></a>

> <font size="3">setup_context()</font>

<div style="margin-left: 2em">

**Native Documentation**: [NestedIOFunction.setup_context](https://pytorch.org/docs/2.13/generated/torch.autograd.function.NestedIOFunction.html#torch.autograd.function.NestedIOFunction.setup_context)

**Support Status**:

<!-- npu="910b" id612 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id612 -->
<!-- npu="A3" id613 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id613 -->
<!-- npu="950" id614 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id614 -->

</div>

<a class="method_anchor" id="torch_autograd_function_NestedIOFunction_vjp"></a>

> <font size="3">vjp()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.function.NestedIOFunction.vjp](https://pytorch.org/docs/2.13/generated/torch.autograd.function.NestedIOFunction.html#torch.autograd.function.NestedIOFunction.vjp)

**Support Status**:

<!-- npu="910b" id520 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id520 -->
<!-- npu="A3" id521 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id521 -->
<!-- npu="950" id522 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id522 -->

**Constraints & Notes**: `NestedIOFunction` is a legacy class retained by PyTorch for backward compatibility. Both `vjp` and `backward` are used to define reverse-mode automatic differentiation formulas. For new scenarios, `torch.autograd.Function` is recommended.

</div>

<a class="method_anchor" id="torch_autograd_function_NestedIOFunction_vmap"></a>

> <font size="3">vmap()</font>

<div style="margin-left: 2em">

**Native Documentation**: [NestedIOFunction.vmap](https://pytorch.org/docs/2.13/generated/torch.autograd.function.NestedIOFunction.html#torch.autograd.function.NestedIOFunction.vmap)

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

</div>

## Numerical gradient checking

### torch.autograd.gradcheck.gradcheck

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.gradcheck.gradcheck](https://pytorch.org/docs/2.13/generated/torch.autograd.gradcheck.gradcheck.html)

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

<!-- npu="910b,A3" id256 -->
### torch.autograd.gradcheck.gradgradcheck

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.gradcheck.gradgradcheck](https://pytorch.org/docs/2.13/generated/torch.autograd.gradcheck.gradgradcheck.html)

**Support Status**:
<!-- end id256 -->

<!-- npu="910b" id103 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id103 -->
<!-- npu="A3" id104 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id104 -->

<!-- npu="910b,A3" id257 -->
</div>
<!-- end id257 -->

## Profiler

### torch.autograd.profiler.profile

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.profiler.profile](https://pytorch.org/docs/2.13/autograd.html#torch.autograd.profiler.profile)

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

- When NPU profiling data is collected, `use_device` must be set to `"npu"`. The following example uses `use_kineto=False`.

The following example collects the performance data of one NPU tensor multiplication and prints the operator statistics table.

```python
import torch
import torch_npu

x = torch.ones(64, 64, device="npu")
with torch.autograd.profiler.profile(use_device="npu", use_kineto=False) as prof:
    y = x * x
    torch.npu.synchronize()

print(prof.key_averages().table())
```

### profile.export_chrome_trace

<div style="margin-left: 2em">

**Native Documentation**: [profile.export_chrome_trace](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler.profile.export_chrome_trace.html)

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

### profile.key_averages

<div style="margin-left: 2em">

**Native Documentation**: [profile.key_averages](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler.profile.key_averages.html)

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

### profile.self_cpu_time_total

<div style="margin-left: 2em">

**Native Documentation**: [profile.self_cpu_time_total](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler.profile.self_cpu_time_total.html)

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

</div>

### profile.total_average

<div style="margin-left: 2em">

**Native Documentation**: [profile.total_average](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler.profile.total_average.html)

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

</div>

### torch.autograd.profiler.parse_nvprof_trace

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.profiler.parse_nvprof_trace](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler.parse_nvprof_trace.html)

**Support Status**:

<!-- npu="910b" id142 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id142 -->
<!-- npu="A3" id143 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id143 -->
<!-- npu="950" id144 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id144 -->

</div>

### <code><i>class</i></code> torch.autograd.profiler.EnforceUnique

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.profiler.EnforceUnique](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler.EnforceUnique.html)

**Support Status**:

<!-- npu="910b" id229 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id229 -->
<!-- npu="A3" id230 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id230 -->
<!-- npu="950" id231 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id231 -->

</div>

### <code><i>class</i></code> torch.autograd.profiler.KinetoStepTracker

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.profiler.KinetoStepTracker](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler.KinetoStepTracker.html#torch.autograd.profiler.KinetoStepTracker)

**Support Status**:

<!-- npu="910b" id145 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id145 -->
<!-- npu="A3" id146 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id146 -->
<!-- npu="950" id147 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id147 -->

<a class="method_anchor" id="torch_autograd_profiler_KinetoStepTracker_increment_step"></a>

> <font size="3">increment_step()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.profiler.KinetoStepTracker.increment_step](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler.KinetoStepTracker.html#torch.autograd.profiler.KinetoStepTracker.increment_step)

**Support Status**:

<!-- npu="910b" id148 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id148 -->
<!-- npu="A3" id149 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id149 -->
<!-- npu="950" id150 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id150 -->

</div>

<a class="method_anchor" id="torch_autograd_profiler_KinetoStepTracker_current_step"></a>

> <font size="3">current_step()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.profiler.KinetoStepTracker.current_step](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler.KinetoStepTracker.html#torch.autograd.profiler.KinetoStepTracker.current_step)

**Support Status**:

<!-- npu="910b" id151 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id151 -->
<!-- npu="A3" id152 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id152 -->
<!-- npu="950" id153 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id153 -->

</div>

</div>

### <code><i>class</i></code> torch.autograd.profiler_util.Interval

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.profiler_util.Interval](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler_util.Interval.html#torch.autograd.profiler_util.Interval)

**Support Status**:

<!-- npu="910b" id241 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id241 -->
<!-- npu="A3" id242 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id242 -->
<!-- npu="950" id243 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id243 -->

<a class="method_anchor" id="torch_autograd_profiler_util_Interval_elapsed_us"></a>

> <font size="3">elapsed_us()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.profiler_util.Interval.elapsed_us](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler_util.Interval.html#torch.autograd.profiler_util.Interval.elapsed_us)

**Support Status**:

<!-- npu="910b" id235 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id235 -->
<!-- npu="A3" id236 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id236 -->
<!-- npu="950" id237 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id237 -->

</div>

</div>

### <code><i>class</i></code> torch.autograd.profiler_util.Kernel

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.profiler_util.Kernel](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler_util.Kernel.html)

**Support Status**:

<!-- npu="910b" id232 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id232 -->
<!-- npu="A3" id233 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id233 -->
<!-- npu="950" id234 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id234 -->

<a class="method_anchor" id="torch_autograd_profiler_util_Kernel_count"></a>

> <font size="3">count</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.profiler_util.Kernel.count](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler_util.Kernel.html#torch.autograd.profiler_util.Kernel.count)

**Support Status**:

<!-- npu="910b" id2215 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2215 -->
<!-- npu="A3" id2216 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2216 -->
<!-- npu="950" id2217 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id2217 -->

</div>

<a class="method_anchor" id="torch_autograd_profiler_util_Kernel_name"></a>

> <font size="3">name</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.profiler_util.Kernel.name](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler_util.Kernel.html#torch.autograd.profiler_util.Kernel.name)

**Support Status**:

<!-- npu="910b" id199 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id199 -->
<!-- npu="A3" id200 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id200 -->
<!-- npu="950" id201 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id201 -->

</div>

<a class="method_anchor" id="torch_autograd_profiler_util_Kernel_duration"></a>

> <font size="3">duration</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.profiler_util.Kernel.duration](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler_util.Kernel.html#torch.autograd.profiler_util.Kernel.duration)

**Support Status**:

<!-- npu="910b" id223 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id223 -->
<!-- npu="A3" id224 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id224 -->
<!-- npu="950" id225 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id225 -->

</div>

</div>

### <code><i>class</i></code> torch.autograd.profiler_util.MemRecordsAcc

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.profiler_util.MemRecordsAcc](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler_util.MemRecordsAcc.html#torch.autograd.profiler_util.MemRecordsAcc)

**Support Status**:

<!-- npu="910b" id2218 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2218 -->
<!-- npu="A3" id2219 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2219 -->
<!-- npu="950" id2220 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id2220 -->

<a class="method_anchor" id="torch_autograd_profiler_util_MemRecordsAcc_in_interval"></a>

> <font size="3">in_interval()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.profiler_util.MemRecordsAcc.in_interval](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler_util.MemRecordsAcc.html#torch.autograd.profiler_util.MemRecordsAcc.in_interval)

**Support Status**:

<!-- npu="910b" id2221 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2221 -->
<!-- npu="A3" id2222 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2222 -->
<!-- npu="950" id2223 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id2223 -->

</div>

</div>

### <code><i>class</i></code> torch.autograd.profiler_util.StringTable

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.profiler_util.StringTable](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler_util.StringTable.html#torch.autograd.profiler_util.StringTable)

**Support Status**:

<!-- npu="910b" id238 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id238 -->
<!-- npu="A3" id239 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id239 -->
<!-- npu="950" id240 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id240 -->

<a class="method_anchor" id="torch_autograd_profiler_util_StringTable_clear"></a>

> <font size="3">clear()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.profiler_util.StringTable.clear](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler_util.StringTable.html#torch.autograd.profiler_util.StringTable.clear)

**Support Status**:

<!-- npu="910b" id266 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id266 -->
<!-- npu="A3" id267 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id267 -->
<!-- npu="950" id268 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id268 -->

</div>

<a class="method_anchor" id="torch_autograd_profiler_util_StringTable_values"></a>

> <font size="3">values()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.profiler_util.StringTable.values](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler_util.StringTable.html#torch.autograd.profiler_util.StringTable.values)

**Support Status**:

<!-- npu="910b" id154 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id154 -->
<!-- npu="A3" id155 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id155 -->
<!-- npu="950" id156 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id156 -->

</div>

<a class="method_anchor" id="torch_autograd_profiler_util_StringTable_fromkeys"></a>

> <font size="3">fromkeys()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.profiler_util.StringTable.fromkeys](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler_util.StringTable.html#torch.autograd.profiler_util.StringTable.fromkeys)

**Support Status**:

<!-- npu="910b" id202 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id202 -->
<!-- npu="A3" id203 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id203 -->
<!-- npu="950" id204 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id204 -->

</div>

<a class="method_anchor" id="torch_autograd_profiler_util_StringTable_get"></a>

> <font size="3">get()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.profiler_util.StringTable.get](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler_util.StringTable.html#torch.autograd.profiler_util.StringTable.get)

**Support Status**:

<!-- npu="910b" id205 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id205 -->
<!-- npu="A3" id206 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id206 -->
<!-- npu="950" id207 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id207 -->

</div>

<a class="method_anchor" id="torch_autograd_profiler_util_StringTable_keys"></a>

> <font size="3">keys()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.profiler_util.StringTable.keys](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler_util.StringTable.html#torch.autograd.profiler_util.StringTable.keys)

**Support Status**:

<!-- npu="910b" id208 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id208 -->
<!-- npu="A3" id209 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id209 -->
<!-- npu="950" id210 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id210 -->

</div>

<a class="method_anchor" id="torch_autograd_profiler_util_StringTable_update"></a>

> <font size="3">update()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.profiler_util.StringTable.update](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler_util.StringTable.html#torch.autograd.profiler_util.StringTable.update)

**Support Status**:

<!-- npu="910b" id211 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id211 -->
<!-- npu="A3" id212 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id212 -->
<!-- npu="950" id213 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id213 -->

<a class="method_anchor" id="torch_autograd_profiler_util_StringTable_items"></a>

> <font size="3">items()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.profiler_util.StringTable.items](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler_util.StringTable.html#torch.autograd.profiler_util.StringTable.items)

**Support Status**:

<!-- npu="910b" id250 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id250 -->
<!-- npu="A3" id251 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id251 -->
<!-- npu="950" id252 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id252 -->

</div>

<a class="method_anchor" id="torch_autograd_profiler_util_StringTable_copy"></a>

> <font size="3">copy()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.profiler_util.StringTable.copy](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler_util.StringTable.html#torch.autograd.profiler_util.StringTable.copy)

**Support Status**:

<!-- npu="910b" id253 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id253 -->
<!-- npu="A3" id2224 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2224 -->
<!-- npu="950" id2225 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id2225 -->

</div>

</div>

</div>

## Debugging and anomaly detection

### torch.autograd.detect_anomaly

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.detect_anomaly](https://pytorch.org/docs/2.13/autograd.html#torch.autograd.detect_anomaly)

**Support Status**:

<!-- npu="910b" id157 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id157 -->
<!-- npu="A3" id158 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id158 -->
<!-- npu="950" id159 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id159 -->

</div>

### torch.autograd.set_detect_anomaly

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.set_detect_anomaly](https://pytorch.org/docs/2.13/autograd.html#torch.autograd.set_detect_anomaly)

**Support Status**:

<!-- npu="910b" id160 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id160 -->
<!-- npu="A3" id161 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id161 -->
<!-- npu="950" id162 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id162 -->

</div>

### torch.autograd.grad_mode.set_multithreading_enabled

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.grad_mode.set_multithreading_enabled](https://pytorch.org/docs/2.13/generated/torch.autograd.grad_mode.set_multithreading_enabled.html)

**Support Status**:

<!-- npu="910b" id163 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id163 -->
<!-- npu="A3" id164 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id164 -->
<!-- npu="950" id165 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id165 -->

<a class="method_anchor" id="torch_autograd_grad_mode_set_multithreading_enabled_clone"></a>

> <font size="3">clone()</font>

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.grad_mode.set_multithreading_enabled.clone](https://docs.pytorch.org/docs/2.13/generated/torch.autograd.grad_mode.set_multithreading_enabled.html#torch.autograd.grad_mode.set_multithreading_enabled.clone)

**Support Status**:

<!-- npu="910b" id568 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id568 -->
<!-- npu="A3" id569 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id569 -->
<!-- npu="950" id570 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id570 -->

</div>

</div>

## Autograd graph

### <code><i>class</i></code> torch.autograd.graph.Node

<div style="margin-left: 2em">

<a class="method_anchor" id="torch_autograd_graph_Node_name"></a>

> <font size="3">name()</font>

<div style="margin-left: 2em">

**Native Documentation**: [Node.name](https://pytorch.org/docs/2.13/generated/torch.autograd.graph.Node.name.html)

**Support Status**:

<!-- npu="910b" id166 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id166 -->
<!-- npu="A3" id167 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id167 -->
<!-- npu="950" id168 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id168 -->

</div>

<a class="method_anchor" id="torch_autograd_graph_Node_metadata"></a>

> <font size="3">metadata()</font>

<div style="margin-left: 2em">

**Native Documentation**: [Node.metadata](https://pytorch.org/docs/2.13/generated/torch.autograd.graph.Node.metadata.html)

**Support Status**:

<!-- npu="910b" id169 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id169 -->
<!-- npu="A3" id170 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id170 -->
<!-- npu="950" id171 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id171 -->

</div>

<a class="method_anchor" id="torch_autograd_graph_Node_next_functions"></a>

> <font size="3">next_functions()</font>

<div style="margin-left: 2em">

**Native Documentation**: [Node.next_functions](https://pytorch.org/docs/2.13/generated/torch.autograd.graph.Node.next_functions.html)

**Support Status**:

<!-- npu="910b" id172 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id172 -->
<!-- npu="A3" id173 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id173 -->
<!-- npu="950" id2226 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id2226 -->

</div>

<a class="method_anchor" id="torch_autograd_graph_Node_register_hook"></a>

> <font size="3">register_hook()</font>

<div style="margin-left: 2em">

**Native Documentation**: [Node.register_hook](https://pytorch.org/docs/2.13/generated/torch.autograd.graph.Node.register_hook.html)

**Support Status**:

<!-- npu="910b" id175 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id175 -->
<!-- npu="A3" id176 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id176 -->
<!-- npu="950" id177 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id177 -->

</div>

<a class="method_anchor" id="torch_autograd_graph_Node_register_prehook"></a>

> <font size="3">register_prehook()</font>

<div style="margin-left: 2em">

**Native Documentation**: [Node.register_prehook](https://pytorch.org/docs/2.13/generated/torch.autograd.graph.Node.register_prehook.html)

**Support Status**:

<!-- npu="910b" id178 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id178 -->
<!-- npu="A3" id179 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id179 -->
<!-- npu="950" id180 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id180 -->

</div>

</div>

### torch.autograd.graph.increment\_version

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.graph.increment\_version](https://docs.pytorch.org/docs/2.13/generated/torch.autograd.graph.increment_version.html#torch.autograd.graph.increment_version)

**Support Status**:

<!-- npu="910b" id2227 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2227 -->
<!-- npu="A3" id2228 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2228 -->
<!-- npu="950" id2229 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id2229 -->

</div>

### torch.autograd.graph.get_gradient_edge

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.graph.get_gradient_edge](https://pytorch.org/docs/2.13/autograd.html#torch.autograd.graph.get_gradient_edge)

**Support Status**:

<!-- npu="910b" id513 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id513 -->
<!-- npu="A3" id514 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id514 -->
<!-- npu="950" id515 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id515 -->

</div>

### torch.autograd.graph.saved_tensors_hooks

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.graph.saved_tensors_hooks](https://pytorch.org/docs/2.13/autograd.html#torch.autograd.graph.saved_tensors_hooks)

**Support Status**:

<!-- npu="910b" id181 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id181 -->
<!-- npu="A3" id182 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id182 -->
<!-- npu="950" id183 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id183 -->

</div>

### torch.autograd.graph.save_on_cpu

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.graph.save_on_cpu](https://pytorch.org/docs/2.13/autograd.html#torch.autograd.graph.save_on_cpu)

**Support Status**:

<!-- npu="910b" id184 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id184 -->
<!-- npu="A3" id185 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id185 -->
<!-- npu="950" id186 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id186 -->

</div>

### torch.autograd.graph.disable_saved_tensors_hooks

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.graph.disable_saved_tensors_hooks](https://pytorch.org/docs/2.13/autograd.html#torch.autograd.graph.disable_saved_tensors_hooks)

**Support Status**:

<!-- npu="910b" id187 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id187 -->
<!-- npu="A3" id188 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id188 -->
<!-- npu="950" id189 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id189 -->

</div>

### torch.autograd.graph.register_multi_grad_hook

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.graph.register_multi_grad_hook](https://pytorch.org/docs/2.13/autograd.html#torch.autograd.graph.register_multi_grad_hook)

**Support Status**:

<!-- npu="910b" id190 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id190 -->
<!-- npu="A3" id191 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id191 -->
<!-- npu="950" id192 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id192 -->

</div>

### torch.autograd.graph.allow_mutation_on_saved_tensors

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.graph.allow_mutation_on_saved_tensors](https://pytorch.org/docs/2.13/autograd.html#torch.autograd.graph.allow_mutation_on_saved_tensors)

**Support Status**:

<!-- npu="910b" id193 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id193 -->
<!-- npu="A3" id194 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id194 -->
<!-- npu="950" id195 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id195 -->

</div>

### <code><i>class</i></code> torch.autograd.graph.GradientEdge

<div style="margin-left: 2em">

**Native Documentation**: [torch.autograd.graph.GradientEdge](https://docs.pytorch.org/docs/2.13/autograd.html#torch.autograd.graph.GradientEdge)

**Support Status**:

<!-- npu="910b" id2230 -->
- <term>Atlas A2 training products</term>: Supported
<!-- end id2230 -->
<!-- npu="A3" id2231 -->
- <term>Atlas A3 training products</term>: Supported
<!-- end id2231 -->
<!-- npu="950" id2232 -->
- <term>Ascend 950DT products</term>: Supported
<!-- end id2232 -->

</div>
