# torch.autograd

> [!NOTE]
>
> - 若API标注有“限制与说明”，表示该API在昇腾NPU上的支持度和原生版本存在差异，请务必查阅具体说明，以确保适配昇腾NPU平台。
> - 本支持清单的范围以[PyTorch社区文档](https://pytorch.org/docs/2.13/)为准，社区文档中未列出的接口不在本清单范围内；已在社区文档中存在但未收录于本清单的API尚未验证，请谨慎使用，我们将在验证完成后更新文档。
> - 产品支持范围说明：文档中仅提供已验证的产品信息，未经过验证的产品暂不纳入。
> - 目录下罗列的模块和原生文档一致，对于模块的相关说明请查看原生文档[LINK](https://pytorch.org/docs/2.13/autograd.html)。

<div style="border:1px solid #d1d5da;margin:10px 0;padding:16px 20px;background-color:#f3f4f5;border-radius:.25rem">
<div style="margin: 8px 0"><font size="5"><b>目录</b></font></div>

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

**原生文档**：[torch.autograd.backward](https://pytorch.org/docs/2.13/generated/torch.autograd.backward.html)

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

**限制与说明**：

- `tensors`仅支持bf16、fp16、fp32、fp64
- 不支持稀疏张量

</div>

### torch.autograd.grad

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.grad](https://pytorch.org/docs/2.13/generated/torch.autograd.grad.html)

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

## Forward-mode Automatic Differentiation

### torch.autograd.forward_ad.dual_level

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.forward_ad.dual_level](https://pytorch.org/docs/2.13/generated/torch.autograd.forward_ad.dual_level.html)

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

### torch.autograd.forward_ad.make_dual

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.forward_ad.make_dual](https://pytorch.org/docs/2.13/generated/torch.autograd.forward_ad.make_dual.html)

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

**限制与说明**： `tensor`仅支持fp32

</div>

### torch.autograd.forward_ad.unpack_dual

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.forward_ad.unpack_dual](https://pytorch.org/docs/2.13/generated/torch.autograd.forward_ad.unpack_dual.html)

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

**限制与说明**： `tensor`仅支持fp32

</div>

### torch.autograd.forward_ad.enter_dual_level

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.forward_ad.enter_dual_level](https://pytorch.org/docs/2.13/generated/torch.autograd.forward_ad.enter_dual_level.html#torch-autograd-forward-ad-enter-dual-level)

**产品支持情况**：

<!-- npu="910b" id214 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id214 -->
<!-- npu="A3" id215 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id215 -->
<!-- npu="950" id216 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id216 -->

</div>

### torch.autograd.forward_ad.exit_dual_level

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.forward_ad.exit_dual_level](https://docs.pytorch.org/docs/2.13/generated/torch.autograd.forward_ad.exit_dual_level.html)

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

### <code><i>class</i></code> torch.autograd.forward_ad.UnpackedDualTensor

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.forward_ad.UnpackedDualTensor](https://pytorch.org/docs/2.13/generated/torch.autograd.forward_ad.UnpackedDualTensor.html)

**产品支持情况**：

<!-- npu="910b" id272 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id272 -->
<!-- npu="A3" id273 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id273 -->
<!-- npu="950" id274 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id274 -->

<a class="method_anchor" id="torch_autograd_forward_ad_UnpackedDualTensor_primal"></a>

> <font size="3">primal</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.forward_ad.UnpackedDualTensor.primal](https://pytorch.org/docs/2.13/generated/torch.autograd.forward_ad.UnpackedDualTensor.html#torch.autograd.forward_ad.UnpackedDualTensor.primal)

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

<a class="method_anchor" id="torch_autograd_forward_ad_UnpackedDualTensor_count"></a>

> <font size="3">count()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.forward_ad.UnpackedDualTensor.count](https://pytorch.org/docs/2.13/generated/torch.autograd.forward_ad.UnpackedDualTensor.html#torch.autograd.forward_ad.UnpackedDualTensor.count)

**产品支持情况**：

<!-- npu="910b" id278 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id278 -->
<!-- npu="A3" id279 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id279 -->
<!-- npu="950" id280 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id280 -->

</div>

<a class="method_anchor" id="torch_autograd_forward_ad_UnpackedDualTensor_index"></a>

> <font size="3">index()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.forward_ad.UnpackedDualTensor.index](https://pytorch.org/docs/2.13/generated/torch.autograd.forward_ad.UnpackedDualTensor.html#torch.autograd.forward_ad.UnpackedDualTensor.index)

**产品支持情况**：

<!-- npu="910b" id2203 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id2203 -->
<!-- npu="A3" id2204 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2204 -->
<!-- npu="950" id2205 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id2205 -->

</div>

<a class="method_anchor" id="torch_autograd_forward_ad_UnpackedDualTensor_tangent"></a>

> <font size="3">tangent</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.forward_ad.UnpackedDualTensor.tangent](https://pytorch.org/docs/2.13/generated/torch.autograd.forward_ad.UnpackedDualTensor.html#torch.autograd.forward_ad.UnpackedDualTensor.tangent)

**产品支持情况**：

<!-- npu="910b" id2206 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id2206 -->
<!-- npu="A3" id2207 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2207 -->
<!-- npu="950" id2208 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id2208 -->

</div>

</div>

## Functional higher level API

### torch.autograd.functional.jacobian

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.functional.jacobian](https://pytorch.org/docs/2.13/generated/torch.autograd.functional.jacobian.html)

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

**限制与说明**： `inputs`仅支持fp32

</div>

### torch.autograd.functional.hessian

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.functional.hessian](https://pytorch.org/docs/2.13/generated/torch.autograd.functional.hessian.html)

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

**限制与说明**： `inputs`仅支持fp32

</div>

### torch.autograd.functional.vjp

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.functional.vjp](https://pytorch.org/docs/2.13/generated/torch.autograd.functional.vjp.html)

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

**限制与说明**： `inputs`仅支持fp32

</div>

### torch.autograd.functional.jvp

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.functional.jvp](https://pytorch.org/docs/2.13/generated/torch.autograd.functional.jvp.html)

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

**限制与说明**： `inputs`仅支持fp32

</div>

### torch.autograd.functional.vhp

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.functional.vhp](https://pytorch.org/docs/2.13/generated/torch.autograd.functional.vhp.html)

**产品支持情况**：

<!-- npu="910b" id67 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id67 -->
<!-- npu="A3" id68 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id68 -->
<!-- npu="950" id533 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id533 -->

**限制与说明**： `inputs`仅支持fp32

</div>

### torch.autograd.functional.hvp

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.functional.hvp](https://pytorch.org/docs/2.13/generated/torch.autograd.functional.hvp.html)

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

**限制与说明**： `inputs`仅支持fp32

</div>

## Function

### <code><i>class</i></code> torch.autograd.Function

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.Function](https://pytorch.org/docs/2.13/autograd.html#torch.autograd.Function)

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

<a class="method_anchor" id="torch_autograd_Function_forward"></a>

> <font size="3">forward()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.Function.forward](https://pytorch.org/docs/2.13/generated/torch.autograd.Function.forward.html)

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

<a class="method_anchor" id="torch_autograd_Function_backward"></a>

> <font size="3">backward()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.Function.backward](https://pytorch.org/docs/2.13/generated/torch.autograd.Function.backward.html)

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

<!-- npu="910b,A3" id254 -->
<a class="method_anchor" id="torch_autograd_Function_jvp"></a>

> <font size="3">jvp()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.Function.jvp](https://pytorch.org/docs/2.13/generated/torch.autograd.Function.jvp.html)

**产品支持情况**：
<!-- end id254 -->

<!-- npu="910b" id82 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id82 -->
<!-- npu="A3" id83 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id83 -->

<!-- npu="910b,A3" id255 -->
</div>
<!-- end id255 -->

<a class="method_anchor" id="torch_autograd_Function_vmap"></a>

> <font size="3">vmap()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.Function.vmap](https://pytorch.org/docs/2.13/generated/torch.autograd.Function.vmap.html)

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

</div>

## Context method mixins

### <code><i>class</i></code> torch.autograd.function.FunctionCtx

<div style="margin-left: 2em">

<a class="method_anchor" id="torch_autograd_function_FunctionCtx_mark_dirty"></a>

> <font size="3">mark_dirty()</font>

<div style="margin-left: 2em">

**原生文档**：[FunctionCtx.mark_dirty](https://pytorch.org/docs/2.13/generated/torch.autograd.function.FunctionCtx.mark_dirty.html)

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

<a class="method_anchor" id="torch_autograd_function_FunctionCtx_mark_non_differentiable"></a>

> <font size="3">mark_non_differentiable()</font>

<div style="margin-left: 2em">

**原生文档**：[FunctionCtx.mark_non_differentiable](https://pytorch.org/docs/2.13/generated/torch.autograd.function.FunctionCtx.mark_non_differentiable.html)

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

<a class="method_anchor" id="torch_autograd_function_FunctionCtx_save_for_backward"></a>

> <font size="3">save_for_backward()</font>

<div style="margin-left: 2em">

**原生文档**：[FunctionCtx.save_for_backward](https://pytorch.org/docs/2.13/generated/torch.autograd.function.FunctionCtx.save_for_backward.html)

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

<a class="method_anchor" id="torch_autograd_function_FunctionCtx_set_materialize_grads"></a>

> <font size="3">set_materialize_grads()</font>

<div style="margin-left: 2em">

**原生文档**：[FunctionCtx.set_materialize_grads](https://pytorch.org/docs/2.13/generated/torch.autograd.function.FunctionCtx.set_materialize_grads.html)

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

</div>

## Custom Function utilities

### torch.autograd.function.once_differentiable

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.function.once_differentiable](https://pytorch.org/docs/2.13/generated/torch.autograd.function.once_differentiable.html)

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

</div>

### <code><i>class</i></code> torch.autograd.function.BackwardCFunction

<div style="margin-left: 2em">

<a class="method_anchor" id="torch_autograd_function_BackwardCFunction_apply"></a>

> <font size="3">apply()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.function.BackwardCFunction.apply](https://docs.pytorch.org/docs/2.13/generated/torch.autograd.function.BackwardCFunction.html#torch.autograd.function.BackwardCFunction.apply)

**产品支持情况**：

<!-- npu="910b" id196 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id196 -->
<!-- npu="A3" id197 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id197 -->
<!-- npu="950" id198 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id198 -->

</div>

<a class="method_anchor" id="torch_autograd_function_BackwardCFunction_apply_boxed"></a>

> <font size="3">apply_boxed()</font>

<div style="margin-left: 2em">

**原生文档**：[BackwardCFunction.apply_boxed](https://docs.pytorch.org/docs/2.13/generated/torch.autograd.function.BackwardCFunction.html#torch.autograd.function.BackwardCFunction.apply_boxed)

**产品支持情况**：

<!-- npu="910b" id609 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id609 -->
<!-- npu="A3" id610 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id610 -->
<!-- npu="950" id611 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id611 -->

</div>

<a class="method_anchor" id="torch_autograd_function_BackwardCFunction_apply_jvp"></a>

> <font size="3">apply_jvp()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.function.BackwardCFunction.apply_jvp](https://pytorch.org/docs/2.13/generated/torch.autograd.function.BackwardCFunction.html#torch.autograd.function.BackwardCFunction.apply_jvp)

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

<a class="method_anchor" id="torch_autograd_function_BackwardCFunction_mark_dirty"></a>

> <font size="3">mark_dirty()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.function.BackwardCFunction.mark_dirty](https://pytorch.org/docs/2.13/generated/torch.autograd.function.BackwardCFunction.html#torch.autograd.function.BackwardCFunction.mark_dirty)

**产品支持情况**：

<!-- npu="910b" id343 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id343 -->
<!-- npu="A3" id344 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id344 -->
<!-- npu="950" id345 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id345 -->

</div>

<a class="method_anchor" id="torch_autograd_function_BackwardCFunction_mark_non_differentiable"></a>

> <font size="3">mark_non_differentiable()</font>

<div style="margin-left: 2em">

**原生文档**：[BackwardCFunction.mark_non_differentiable](https://docs.pytorch.org/docs/2.13/generated/torch.autograd.function.BackwardCFunction.html#torch.autograd.function.BackwardCFunction.mark_non_differentiable)

**产品支持情况**：

<!-- npu="910b" id600 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id600 -->
<!-- npu="A3" id601 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id601 -->
<!-- npu="950" id602 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id602 -->

</div>

<a class="method_anchor" id="torch_autograd_function_BackwardCFunction_save_for_backward"></a>

> <font size="3">save_for_backward()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.function.BackwardCFunction.save_for_backward](https://docs.pytorch.org/docs/2.13/generated/torch.autograd.function.BackwardCFunction.html#torch.autograd.function.BackwardCFunction.save_for_backward)

**产品支持情况**：

<!-- npu="910b" id501 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id501 -->
<!-- npu="A3" id502 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id502 -->
<!-- npu="950" id503 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id503 -->

</div>

<a class="method_anchor" id="torch_autograd_function_BackwardCFunction_save_for_forward"></a>

> <font size="3">save_for_forward()</font>

<div style="margin-left: 2em">

**原生文档**：[BackwardCFunction.save_for_forward](https://docs.pytorch.org/docs/2.13/generated/torch.autograd.function.BackwardCFunction.html#torch.autograd.function.BackwardCFunction.save_for_forward)

**产品支持情况**：

<!-- npu="910b" id603 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id603 -->
<!-- npu="A3" id604 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id604 -->
<!-- npu="950" id605 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id605 -->

</div>

<a class="method_anchor" id="torch_autograd_function_BackwardCFunction_set_materialize_grads"></a>

> <font size="3">set_materialize_grads()</font>

<div style="margin-left: 2em">

**原生文档**：[BackwardCFunction.set_materialize_grads](https://docs.pytorch.org/docs/2.13/generated/torch.autograd.function.BackwardCFunction.html#torch.autograd.function.BackwardCFunction.set_materialize_grads)

**产品支持情况**：

<!-- npu="910b" id606 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id606 -->
<!-- npu="A3" id607 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id607 -->
<!-- npu="950" id608 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id608 -->

</div>

</div>

### <code><i>class</i></code> torch.autograd.function.InplaceFunction

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.function.InplaceFunction](https://docs.pytorch.org/docs/2.13/generated/torch.autograd.function.InplaceFunction.html)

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

<a class="method_anchor" id="torch_autograd_function_InplaceFunction_backward"></a>

> <font size="3">backward()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.function.InplaceFunction.backward](https://docs.pytorch.org/docs/2.13/generated/torch.autograd.function.InplaceFunction.html#torch.autograd.function.InplaceFunction.backward)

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

<a class="method_anchor" id="torch_autograd_function_InplaceFunction_jvp"></a>

> <font size="3">jvp()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.function.InplaceFunction.jvp](https://docs.pytorch.org/docs/2.13/generated/torch.autograd.function.InplaceFunction.html#torch.autograd.function.InplaceFunction.jvp)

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

<a class="method_anchor" id="torch_autograd_function_InplaceFunction_mark_dirty"></a>

> <font size="3">mark_dirty()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.function.InplaceFunction.mark_dirty](https://pytorch.org/docs/2.13/generated/torch.autograd.function.InplaceFunction.html#torch.autograd.function.InplaceFunction.mark_dirty)

**产品支持情况**：

<!-- npu="910b" id275 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id275 -->
<!-- npu="A3" id276 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id276 -->
<!-- npu="950" id277 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id277 -->

</div>

<a class="method_anchor" id="torch_autograd_function_InplaceFunction_save_for_backward"></a>

> <font size="3">save_for_backward()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.function.InplaceFunction.save_for_backward](https://pytorch.org/docs/2.13/generated/torch.autograd.function.InplaceFunction.html#torch.autograd.function.InplaceFunction.save_for_backward)

**产品支持情况**：

<!-- npu="910b" id2209 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id2209 -->
<!-- npu="A3" id2210 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2210 -->
<!-- npu="950" id2211 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id2211 -->

</div>

<a class="method_anchor" id="torch_autograd_function_InplaceFunction_save_for_forward"></a>

> <font size="3">save_for_forward()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.function.InplaceFunction.save_for_forward](https://pytorch.org/docs/2.13/generated/torch.autograd.function.InplaceFunction.html#torch.autograd.function.InplaceFunction.save_for_forward)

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

<a class="method_anchor" id="torch_autograd_function_InplaceFunction_vmap"></a>

> <font size="3">vmap()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.function.InplaceFunction.vmap](https://docs.pytorch.org/docs/2.13/generated/torch.autograd.function.InplaceFunction.html#torch.autograd.function.InplaceFunction.vmap)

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

<a class="method_anchor" id="torch_autograd_function_InplaceFunction_vjp"></a>

> <font size="3">vjp()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.function.InplaceFunction.vjp](https://pytorch.org/docs/2.13/generated/torch.autograd.function.InplaceFunction.html#torch.autograd.function.InplaceFunction.vjp)

**产品支持情况**：

<!-- npu="910b" id490 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id490 -->
<!-- npu="A3" id491 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id491 -->
<!-- npu="950" id492 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id492 -->

</div>

<a class="method_anchor" id="torch_autograd_function_InplaceFunction_setup_context"></a>

> <font size="3">setup_context()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.function.InplaceFunction.setup_context](https://pytorch.org/docs/2.13/generated/torch.autograd.function.InplaceFunction.html#torch.autograd.function.InplaceFunction.setup_context)

**产品支持情况**：

<!-- npu="910b" id289 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id289 -->
<!-- npu="A3" id290 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id290 -->
<!-- npu="950" id291 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id291 -->

</div>

</div>

### <code><i>class</i></code> torch.autograd.function.NestedIOFunction

<div style="margin-left: 2em">

**原生文档**：[NestedIOFunction](https://pytorch.org/docs/2.13/generated/torch.autograd.function.NestedIOFunction.html)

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

<a class="method_anchor" id="torch_autograd_function_NestedIOFunction_backward"></a>

> <font size="3">backward()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.function.NestedIOFunction.backward](https://pytorch.org/docs/2.13/generated/torch.autograd.function.NestedIOFunction.html#torch.autograd.function.NestedIOFunction.backward)

**产品支持情况**：

<!-- npu="910b" id292 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id292 -->
<!-- npu="A3" id293 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id293 -->
<!-- npu="950" id294 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id294 -->

</div>

<a class="method_anchor" id="torch_autograd_function_NestedIOFunction_backward_extended"></a>

> <font size="3">backward_extended()</font>

<div style="margin-left: 2em">

**原生文档**：[NestedIOFunction.backward_extended](https://docs.pytorch.org/docs/2.13/generated/torch.autograd.function.NestedIOFunction.html#torch.autograd.function.NestedIOFunction.backward_extended)

**产品支持情况**：

<!-- npu="910b" id530 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id530 -->
<!-- npu="A3" id531 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id531 -->
<!-- npu="950" id532 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id532 -->

</div>

<a class="method_anchor" id="torch_autograd_function_NestedIOFunction_forward"></a>

> <font size="3">forward()</font>

<div style="margin-left: 2em">

**原生文档**：[NestedIOFunction.forward](https://pytorch.org/docs/2.13/generated/torch.autograd.function.NestedIOFunction.html#torch.autograd.function.NestedIOFunction.forward)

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

<a class="method_anchor" id="torch_autograd_function_NestedIOFunction_forward_extended"></a>

> <font size="3">forward_extended()</font>

<div style="margin-left: 2em">

**原生文档**：[NestedIOFunction.forward_extended](https://pytorch.org/docs/2.13/generated/torch.autograd.function.NestedIOFunction.html#torch.autograd.function.NestedIOFunction.forward_extended)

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

<a class="method_anchor" id="torch_autograd_function_NestedIOFunction_mark_dirty"></a>

> <font size="3">mark_dirty()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.function.NestedIOFunction.mark\_dirty](https://docs.pytorch.org/docs/2.13/generated/torch.autograd.function.NestedIOFunction.html#torch.autograd.function.NestedIOFunction.mark_dirty)

**产品支持情况**：

<!-- npu="910b" id269 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id269 -->
<!-- npu="A3" id270 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id270 -->
<!-- npu="950" id271 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id271 -->

**限制与说明**：`NestedIOFunction`是PyTorch出于向后兼容目的保留的遗留类。新场景建议使用`torch.autograd.Function`，并通过`ctx.mark_dirty()`标记在前向过程中被原地修改的输入`Tensor`。

</div>

<a class="method_anchor" id="torch_autograd_function_NestedIOFunction_mark_non_differentiable"></a>

> <font size="3">mark_non_differentiable()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.function.NestedIOFunction.mark_non_differentiable](https://pytorch.org/docs/2.13/generated/torch.autograd.function.NestedIOFunction.html#torch.autograd.function.NestedIOFunction.mark_non_differentiable)

**产品支持情况**：

<!-- npu="910b" id510 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id510 -->
<!-- npu="A3" id511 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id511 -->
<!-- npu="950" id512 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id512 -->

</div>

<a class="method_anchor" id="torch_autograd_function_NestedIOFunction_save_for_backward"></a>

> <font size="3">save_for_backward()</font>

<div style="margin-left: 2em">

**原生文档**：[NestedIOFunction.save_for_backward](https://pytorch.org/docs/2.13/generated/torch.autograd.function.NestedIOFunction.html#torch.autograd.function.NestedIOFunction.save_for_backward)

**产品支持情况**：

<!-- npu="910b" id217 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id217 -->
<!-- npu="A3" id218 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id218 -->
<!-- npu="950" id219 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id219 -->

</div>

<a class="method_anchor" id="torch_autograd_function_NestedIOFunction_save_for_forward"></a>

> <font size="3">save_for_forward()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.function.NestedIOFunction.save_for_forward](https://pytorch.org/docs/2.13/generated/torch.autograd.function.NestedIOFunction.html#torch.autograd.function.NestedIOFunction.save_for_forward)

**产品支持情况**：

<!-- npu="910b" id2212 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id2212 -->
<!-- npu="A3" id2213 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2213 -->
<!-- npu="950" id2214 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id2214 -->

</div>

<a class="method_anchor" id="torch_autograd_function_NestedIOFunction_saved_tensors"></a>

> <font size="3"><code><i>property</i></code> saved_tensors</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.function.NestedIOFunction.saved_tensors](https://pytorch.org/docs/2.13/generated/torch.autograd.function.NestedIOFunction.html#torch.autograd.function.NestedIOFunction.saved_tensors)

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

<a class="method_anchor" id="torch_autograd_function_NestedIOFunction_set_materialize_grads"></a>

> <font size="3">set_materialize_grads()</font>

<div style="margin-left: 2em">

**原生文档**：[NestedIOFunction.set_materialize_grads](https://pytorch.org/docs/2.13/generated/torch.autograd.function.NestedIOFunction.html#torch.autograd.function.NestedIOFunction.set_materialize_grads)

**产品支持情况**：

<!-- npu="910b" id2200 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id2200 -->
<!-- npu="A3" id2201 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2201 -->
<!-- npu="950" id2202 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id2202 -->

</div>

<a class="method_anchor" id="torch_autograd_function_NestedIOFunction_setup_context"></a>

> <font size="3">setup_context()</font>

<div style="margin-left: 2em">

**原生文档**：[NestedIOFunction.setup_context](https://pytorch.org/docs/2.13/generated/torch.autograd.function.NestedIOFunction.html#torch.autograd.function.NestedIOFunction.setup_context)

**产品支持情况**：

<!-- npu="910b" id612 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id612 -->
<!-- npu="A3" id613 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id613 -->
<!-- npu="950" id614 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id614 -->

</div>

<a class="method_anchor" id="torch_autograd_function_NestedIOFunction_vjp"></a>

> <font size="3">vjp()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.function.NestedIOFunction.vjp](https://pytorch.org/docs/2.13/generated/torch.autograd.function.NestedIOFunction.html#torch.autograd.function.NestedIOFunction.vjp)

**产品支持情况**：

<!-- npu="910b" id520 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id520 -->
<!-- npu="A3" id521 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id521 -->
<!-- npu="950" id522 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id522 -->

**限制与说明**：`NestedIOFunction`是PyTorch出于向后兼容目的保留的遗留类，`vjp`与`backward`均用于定义反向模式自动微分公式。新场景建议使用`torch.autograd.Function`。

</div>

<a class="method_anchor" id="torch_autograd_function_NestedIOFunction_vmap"></a>

> <font size="3">vmap()</font>

<div style="margin-left: 2em">

**原生文档**：[NestedIOFunction.vmap](https://pytorch.org/docs/2.13/generated/torch.autograd.function.NestedIOFunction.html#torch.autograd.function.NestedIOFunction.vmap)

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

</div>

## Numerical gradient checking

### torch.autograd.gradcheck.gradcheck

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.gradcheck.gradcheck](https://pytorch.org/docs/2.13/generated/torch.autograd.gradcheck.gradcheck.html)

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

<!-- npu="910b,A3" id256 -->
### torch.autograd.gradcheck.gradgradcheck

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.gradcheck.gradgradcheck](https://pytorch.org/docs/2.13/generated/torch.autograd.gradcheck.gradgradcheck.html)

**产品支持情况**：
<!-- end id256 -->

<!-- npu="910b" id103 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id103 -->
<!-- npu="A3" id104 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id104 -->

<!-- npu="910b,A3" id257 -->
</div>
<!-- end id257 -->

## Profiler

### torch.autograd.profiler.profile

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.profiler.profile](https://pytorch.org/docs/2.13/autograd.html#torch.autograd.profiler.profile)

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

**限制与说明**：

- 采集NPU上的profiling数据时，`use_device`需设置为`"npu"`。以下示例使用`use_kineto=False`

以下示例采集一次NPU张量乘法的性能数据，并打印算子统计表。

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

**原生文档**：[profile.export_chrome_trace](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler.profile.export_chrome_trace.html)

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

### profile.key_averages

<div style="margin-left: 2em">

**原生文档**：[profile.key_averages](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler.profile.key_averages.html)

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

### profile.self_cpu_time_total

<div style="margin-left: 2em">

**原生文档**：[profile.self_cpu_time_total](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler.profile.self_cpu_time_total.html)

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

### profile.total_average

<div style="margin-left: 2em">

**原生文档**：[profile.total_average](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler.profile.total_average.html)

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

</div>

### torch.autograd.profiler.parse_nvprof_trace

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.profiler.parse_nvprof_trace](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler.parse_nvprof_trace.html)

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

</div>

### <code><i>class</i></code> torch.autograd.profiler.EnforceUnique

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.profiler.EnforceUnique](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler.EnforceUnique.html)

**产品支持情况**：

<!-- npu="910b" id229 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id229 -->
<!-- npu="A3" id230 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id230 -->
<!-- npu="950" id231 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id231 -->

</div>

### <code><i>class</i></code> torch.autograd.profiler.KinetoStepTracker

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.profiler.KinetoStepTracker](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler.KinetoStepTracker.html#torch.autograd.profiler.KinetoStepTracker)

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

<a class="method_anchor" id="torch_autograd_profiler_KinetoStepTracker_increment_step"></a>

> <font size="3">increment_step()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.profiler.KinetoStepTracker.increment_step](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler.KinetoStepTracker.html#torch.autograd.profiler.KinetoStepTracker.increment_step)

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

</div>

<a class="method_anchor" id="torch_autograd_profiler_KinetoStepTracker_current_step"></a>

> <font size="3">current_step()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.profiler.KinetoStepTracker.current_step](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler.KinetoStepTracker.html#torch.autograd.profiler.KinetoStepTracker.current_step)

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

### <code><i>class</i></code> torch.autograd.profiler_util.Interval

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.profiler_util.Interval](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler_util.Interval.html#torch.autograd.profiler_util.Interval)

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

<a class="method_anchor" id="torch_autograd_profiler_util_Interval_elapsed_us"></a>

> <font size="3">elapsed_us()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.profiler_util.Interval.elapsed_us](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler_util.Interval.html#torch.autograd.profiler_util.Interval.elapsed_us)

**产品支持情况**：

<!-- npu="910b" id235 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id235 -->
<!-- npu="A3" id236 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id236 -->
<!-- npu="950" id237 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id237 -->

</div>

</div>

### <code><i>class</i></code> torch.autograd.profiler_util.Kernel

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.profiler_util.Kernel](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler_util.Kernel.html)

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

<a class="method_anchor" id="torch_autograd_profiler_util_Kernel_count"></a>

> <font size="3">count</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.profiler_util.Kernel.count](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler_util.Kernel.html#torch.autograd.profiler_util.Kernel.count)

**产品支持情况**：

<!-- npu="910b" id2215 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id2215 -->
<!-- npu="A3" id2216 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2216 -->
<!-- npu="950" id2217 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id2217 -->

</div>

<a class="method_anchor" id="torch_autograd_profiler_util_Kernel_name"></a>

> <font size="3">name</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.profiler_util.Kernel.name](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler_util.Kernel.html#torch.autograd.profiler_util.Kernel.name)

**产品支持情况**：

<!-- npu="910b" id199 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id199 -->
<!-- npu="A3" id200 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id200 -->
<!-- npu="950" id201 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id201 -->

</div>

<a class="method_anchor" id="torch_autograd_profiler_util_Kernel_duration"></a>

> <font size="3">duration</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.profiler_util.Kernel.duration](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler_util.Kernel.html#torch.autograd.profiler_util.Kernel.duration)

**产品支持情况**：

<!-- npu="910b" id223 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id223 -->
<!-- npu="A3" id224 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id224 -->
<!-- npu="950" id225 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id225 -->

</div>

</div>

### <code><i>class</i></code> torch.autograd.profiler_util.MemRecordsAcc

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.profiler_util.MemRecordsAcc](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler_util.MemRecordsAcc.html#torch.autograd.profiler_util.MemRecordsAcc)

**产品支持情况**：

<!-- npu="910b" id2218 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id2218 -->
<!-- npu="A3" id2219 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2219 -->
<!-- npu="950" id2220 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id2220 -->

<a class="method_anchor" id="torch_autograd_profiler_util_MemRecordsAcc_in_interval"></a>

> <font size="3">in_interval()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.profiler_util.MemRecordsAcc.in_interval](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler_util.MemRecordsAcc.html#torch.autograd.profiler_util.MemRecordsAcc.in_interval)

**产品支持情况**：

<!-- npu="910b" id2221 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id2221 -->
<!-- npu="A3" id2222 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2222 -->
<!-- npu="950" id2223 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id2223 -->

</div>

</div>

### <code><i>class</i></code> torch.autograd.profiler_util.StringTable

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.profiler_util.StringTable](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler_util.StringTable.html#torch.autograd.profiler_util.StringTable)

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

<a class="method_anchor" id="torch_autograd_profiler_util_StringTable_clear"></a>

> <font size="3">clear()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.profiler_util.StringTable.clear](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler_util.StringTable.html#torch.autograd.profiler_util.StringTable.clear)

**产品支持情况**：

<!-- npu="910b" id266 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id266 -->
<!-- npu="A3" id267 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id267 -->
<!-- npu="950" id268 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id268 -->

</div>

<a class="method_anchor" id="torch_autograd_profiler_util_StringTable_values"></a>

> <font size="3">values()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.profiler_util.StringTable.values](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler_util.StringTable.html#torch.autograd.profiler_util.StringTable.values)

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

</div>

<a class="method_anchor" id="torch_autograd_profiler_util_StringTable_fromkeys"></a>

> <font size="3">fromkeys()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.profiler_util.StringTable.fromkeys](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler_util.StringTable.html#torch.autograd.profiler_util.StringTable.fromkeys)

**产品支持情况**：

<!-- npu="910b" id202 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id202 -->
<!-- npu="A3" id203 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id203 -->
<!-- npu="950" id204 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id204 -->

</div>

<a class="method_anchor" id="torch_autograd_profiler_util_StringTable_get"></a>

> <font size="3">get()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.profiler_util.StringTable.get](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler_util.StringTable.html#torch.autograd.profiler_util.StringTable.get)

**产品支持情况**：

<!-- npu="910b" id205 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id205 -->
<!-- npu="A3" id206 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id206 -->
<!-- npu="950" id207 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id207 -->

</div>

<a class="method_anchor" id="torch_autograd_profiler_util_StringTable_keys"></a>

> <font size="3">keys()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.profiler_util.StringTable.keys](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler_util.StringTable.html#torch.autograd.profiler_util.StringTable.keys)

**产品支持情况**：

<!-- npu="910b" id208 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id208 -->
<!-- npu="A3" id209 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id209 -->
<!-- npu="950" id210 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id210 -->

</div>

<a class="method_anchor" id="torch_autograd_profiler_util_StringTable_update"></a>

> <font size="3">update()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.profiler_util.StringTable.update](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler_util.StringTable.html#torch.autograd.profiler_util.StringTable.update)

**产品支持情况**：

<!-- npu="910b" id211 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id211 -->
<!-- npu="A3" id212 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id212 -->
<!-- npu="950" id213 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id213 -->

<a class="method_anchor" id="torch_autograd_profiler_util_StringTable_items"></a>

> <font size="3">items()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.profiler_util.StringTable.items](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler_util.StringTable.html#torch.autograd.profiler_util.StringTable.items)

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

<a class="method_anchor" id="torch_autograd_profiler_util_StringTable_copy"></a>

> <font size="3">copy()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.profiler_util.StringTable.copy](https://pytorch.org/docs/2.13/generated/torch.autograd.profiler_util.StringTable.html#torch.autograd.profiler_util.StringTable.copy)

**产品支持情况**：

<!-- npu="910b" id253 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id253 -->
<!-- npu="A3" id2224 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2224 -->
<!-- npu="950" id2225 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id2225 -->

</div>

</div>

</div>

## Debugging and anomaly detection

### torch.autograd.detect_anomaly

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.detect_anomaly](https://pytorch.org/docs/2.13/autograd.html#torch.autograd.detect_anomaly)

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

### torch.autograd.set_detect_anomaly

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.set_detect_anomaly](https://pytorch.org/docs/2.13/autograd.html#torch.autograd.set_detect_anomaly)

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

</div>

### torch.autograd.grad_mode.set_multithreading_enabled

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.grad_mode.set_multithreading_enabled](https://pytorch.org/docs/2.13/generated/torch.autograd.grad_mode.set_multithreading_enabled.html)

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

<a class="method_anchor" id="torch_autograd_grad_mode_set_multithreading_enabled_clone"></a>

> <font size="3">clone()</font>

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.grad_mode.set_multithreading_enabled.clone](https://docs.pytorch.org/docs/2.13/generated/torch.autograd.grad_mode.set_multithreading_enabled.html#torch.autograd.grad_mode.set_multithreading_enabled.clone)

**产品支持情况**：

<!-- npu="910b" id568 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id568 -->
<!-- npu="A3" id569 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id569 -->
<!-- npu="950" id570 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id570 -->

</div>

</div>

## Autograd graph

### <code><i>class</i></code> torch.autograd.graph.Node

<div style="margin-left: 2em">

<a class="method_anchor" id="torch_autograd_graph_Node_name"></a>

> <font size="3">name()</font>

<div style="margin-left: 2em">

**原生文档**：[Node.name](https://pytorch.org/docs/2.13/generated/torch.autograd.graph.Node.name.html)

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

</div>

<a class="method_anchor" id="torch_autograd_graph_Node_metadata"></a>

> <font size="3">metadata()</font>

<div style="margin-left: 2em">

**原生文档**：[Node.metadata](https://pytorch.org/docs/2.13/generated/torch.autograd.graph.Node.metadata.html)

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

<a class="method_anchor" id="torch_autograd_graph_Node_next_functions"></a>

> <font size="3">next_functions()</font>

<div style="margin-left: 2em">

**原生文档**：[Node.next_functions](https://pytorch.org/docs/2.13/generated/torch.autograd.graph.Node.next_functions.html)

**产品支持情况**：

<!-- npu="910b" id172 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id172 -->
<!-- npu="A3" id173 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id173 -->
<!-- npu="950" id2226 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id2226 -->

</div>

<a class="method_anchor" id="torch_autograd_graph_Node_register_hook"></a>

> <font size="3">register_hook()</font>

<div style="margin-left: 2em">

**原生文档**：[Node.register_hook](https://pytorch.org/docs/2.13/generated/torch.autograd.graph.Node.register_hook.html)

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

<a class="method_anchor" id="torch_autograd_graph_Node_register_prehook"></a>

> <font size="3">register_prehook()</font>

<div style="margin-left: 2em">

**原生文档**：[Node.register_prehook](https://pytorch.org/docs/2.13/generated/torch.autograd.graph.Node.register_prehook.html)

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

</div>

</div>

### torch.autograd.graph.increment\_version

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.graph.increment\_version](https://docs.pytorch.org/docs/2.13/generated/torch.autograd.graph.increment_version.html#torch.autograd.graph.increment_version)

**产品支持情况**：

<!-- npu="910b" id2227 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id2227 -->
<!-- npu="A3" id2228 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2228 -->
<!-- npu="950" id2229 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id2229 -->

</div>

### torch.autograd.graph.get_gradient_edge

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.graph.get_gradient_edge](https://pytorch.org/docs/2.13/autograd.html#torch.autograd.graph.get_gradient_edge)

**产品支持情况**：

<!-- npu="910b" id513 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id513 -->
<!-- npu="A3" id514 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id514 -->
<!-- npu="950" id515 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id515 -->

</div>

### torch.autograd.graph.saved_tensors_hooks

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.graph.saved_tensors_hooks](https://pytorch.org/docs/2.13/autograd.html#torch.autograd.graph.saved_tensors_hooks)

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

### torch.autograd.graph.save_on_cpu

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.graph.save_on_cpu](https://pytorch.org/docs/2.13/autograd.html#torch.autograd.graph.save_on_cpu)

**产品支持情况**：

<!-- npu="910b" id184 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id184 -->
<!-- npu="A3" id185 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id185 -->
<!-- npu="950" id186 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id186 -->

</div>

### torch.autograd.graph.disable_saved_tensors_hooks

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.graph.disable_saved_tensors_hooks](https://pytorch.org/docs/2.13/autograd.html#torch.autograd.graph.disable_saved_tensors_hooks)

**产品支持情况**：

<!-- npu="910b" id187 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id187 -->
<!-- npu="A3" id188 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id188 -->
<!-- npu="950" id189 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id189 -->

</div>

### torch.autograd.graph.register_multi_grad_hook

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.graph.register_multi_grad_hook](https://pytorch.org/docs/2.13/autograd.html#torch.autograd.graph.register_multi_grad_hook)

**产品支持情况**：

<!-- npu="910b" id190 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id190 -->
<!-- npu="A3" id191 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id191 -->
<!-- npu="950" id192 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id192 -->

</div>

### torch.autograd.graph.allow_mutation_on_saved_tensors

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.graph.allow_mutation_on_saved_tensors](https://pytorch.org/docs/2.13/autograd.html#torch.autograd.graph.allow_mutation_on_saved_tensors)

**产品支持情况**：

<!-- npu="910b" id193 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id193 -->
<!-- npu="A3" id194 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id194 -->
<!-- npu="950" id195 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id195 -->

</div>

### <code><i>class</i></code> torch.autograd.graph.GradientEdge

<div style="margin-left: 2em">

**原生文档**：[torch.autograd.graph.GradientEdge](https://docs.pytorch.org/docs/2.13/autograd.html#torch.autograd.graph.GradientEdge)

**产品支持情况**：

<!-- npu="910b" id2230 -->
- <term>Atlas A2训练系列产品</term>：支持
<!-- end id2230 -->
<!-- npu="A3" id2231 -->
- <term>Atlas A3训练系列产品</term>：支持
<!-- end id2231 -->
<!-- npu="950" id2232 -->
- <term>Ascend 950DT系列产品</term>：支持
<!-- end id2232 -->

</div>
