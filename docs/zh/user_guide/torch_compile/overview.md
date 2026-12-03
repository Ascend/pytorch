# 概述

`torch.compile()`是PyTorch 2.0推出的核心编译接口，通过“动态图捕获+静态图优化+高效代码生成”的方式显著加速模型训练和推理任务。TorchNPU 7.3.0版本开始支持`torch.compile()`功能，仅需一行代码即可自动实现前端图捕获和后端优化，适用于全自动编译的场景。

torch.compile包含如下核心组件：

| 组件              | 作用       |
|-------------------|-----------|
| Dynamo前端        |Dynamo能够JIT（即时）将用户的eager（动态图）代码编译为FX Graph（PyTorch的中间表示）。 |
| AOT Autograd |提前捕获反向传播图，使前向和反向传播都可以由后端进行优化。该能力在TorchNPU侧与社区完全一致，其在编译流程中的位置与作用见社区文档[torch.compile编程模型](https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.html)。|
| 编译后端          |对FX Graph进行优化并生成最终可执行的代码。|

通用用法和核心概念请参见本文的[参考文档](#参考文档)章节。

## 接口说明

### 接口原型

```python
torch.compile(model=None, *, fullgraph=False, dynamic=None, backend=None,
              mode=None, options=None, disable=False, dynamic_shapes=None)
```

### 常用参数

| 参数 | 数据类型 | 默认值 | 说明 |
|------|------|--------|------|
| model | Callable或nn.Module | None | 待编译的函数、可调用对象或模型。用作装饰器时可省略。 |
| fullgraph | bool | False | 是否强制整图编译 |
| dynamic | bool | None | 动态shape的编译策略：`None`为自动动态（默认），`True`为强制动态，`False`为按静态编译。请参考[动态shape](dynamic_shape.md) |
| backend | str/Callable | None | 编译后端：`inductor`、`npugraphs`、`npugraph_ex`、`aot_eager`、`fxrt`、`TorchAir-GE后端(Callable)`。默认为`None`，跟随当前默认后端配置（未修改时默认后端配置为`inductor`）。 |
| mode | str | None | 编译模式：`None`或`"reduce-overhead"`（仅`inductor`后端支持）|
| options | dict | None | 后端选项字典。Inductor示例为`{"npu_backend": "dvm"}`。通过`torch._inductor.list_options()`查看原生Inductor选项。Dynamo的`guard_filter_fn`选项可用于多个后端。|
| disable | bool | False | 关闭torch.compile |
| dynamic_shapes | ShapesSpec、ParamsSpec或dict | None | 按输入结构集中声明各张量维度的动态性与取值范围约束，传入`ParamsSpec`时会自动包装为`ShapesSpec`。本参数需PyTorch 2.15及以上版本。请参考[动态shape](dynamic_shape.md) |

更多参数详情可参见[torch.compile](https://docs.pytorch.org/docs/stable/generated/torch.compile.html)。

**动态shape说明**

`dynamic`是`torch.compile()`的参数，用于控制动态shape的编译策略；动态shape则是与该参数对应的一项编译能力：编译器用动态符号代替固定的维度数值，并在运行时校验Guard约束，使同一份编译结果能够覆盖多种输入尺寸，避免训练和推理中因Batch Size、序列长度等维度变化触发频繁重编译。

该能力支持通过四种主要控制方式来控制编译的动态策略：自动动态（默认，`dynamic=None`）、用户标注（如`torch._dynamo.mark_dynamic`、`dynamic_shapes`参数）、强制动态（`dynamic=True`）及进阶选项（PGO、编译器集合通信）。工作机制、详细用法及NPU适配说明请参考[动态shape](dynamic_shape.md)。

**编译后端说明**

| 后端 | 开启方式 | 核心机制 | 适用场景 |
|------|----------|---------|---------|
| Inductor（默认） | `backend="inductor"` | 算子融合 + 代码生成（Triton/DVM/Ascend C） | 大多数场景，不确定时首选 |
| NPUGraphs | `backend="npugraphs"` | ACLGraph图下沉，一次捕获多次重放，消除Kernel启动开销 | Kernel调用频繁、CPU调度密集 |
| NPUGraph_EX | `backend="npugraph_ex"` | ACLGraph图下沉 + FX图优化 + 编译缓存复用 | 大模型推理部署 |
| AOT_Eager | `backend="aot_eager"` | 不做优化，仅验证图捕获正确性 | 调试、基线性能对比 |
| TorchAir-GE  | `backend=torchair.get_npu_backend(...)` | 将PyTorch的FX图转换为计算图，并通过GE实现计算图编译和运行 | 大模型推理部署 |
| FXRT | `options={"fxrt": True}`，或`backend="fxrt"` | Inductor完成算子编译后执行host图；自定义后端直接执行FX Graph | 图运行时加速，或不需要Inductor算子融合。请参考[FXRT](compilation_backend/fxrt.md) |

例如，`torch.compile(model, backend="inductor", options={"npu_backend": "dvm"})`选择DVM编译器。请按 [Inductor后端](compilation_backend/inductor.md) 准备所选编译器的依赖。

## 参考文档

下表依据特性与使用场景，整理了PyTorch官方文档中关于[torch.compile](https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/torch.compiler.html)的相关章节，涵盖通用用法、工作机制详解及常见问题排查指南，便于快速检索。

<table>
  <thead>
    <tr>
      <th>组件</th>
      <th>参考文档</th>
      <th>简介</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="17">Dynamo前端</td>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/torch.compiler_dynamo_overview.html">Dynamo概述</a></td>
      <td>解析Dynamo从Python字节码提取FX图并调用后端编译的流程，结合示例说明Guard校验机制及编译产物的查看方法。</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.dynamo_core_concepts.html">Dynamo核心概念</a></td>
      <td>围绕Dynamo追踪、图中断、Guard及重编译阐释核心机制，结合示例说明动态shape在减少重编译中的作用。</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.graph_breaks_index.html">处理图中断</a></td>
      <td>介绍图中断时的编译、执行及追踪恢复流程，分析其对性能的影响，并汇总不同编译模式下的处理策略。</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.fullgraph_true.html">使用fullgraph=True识别并消除图中断</a></td>
      <td>介绍如何利用fullgraph=True定位图中断，以及通过代码重构、启用非严格追踪、自定义算子或调整编译区域来消除图中断的具体方法。</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.common_graph_breaks.html">常见图中断</a></td>
      <td>通过示例分析由代码错误、数据依赖操作及日志打印引发的图中断，提供相应的排查步骤与规避方案。</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.dynamo_nonstrict_trace.html">使用nonstrict_trace</a></td>
      <td>介绍在编译区域内使用nonstrict_trace追踪函数的方法，说明输入输出类型约束及非输入值的常量处理规则。</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.custom_ops.html">自定义算子</a></td>
      <td>介绍通过自定义算子封装难以追踪的函数，使编译器保留调用而不追踪内部实现，并提供Python和C++自定义算子的使用指导入口。</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.fullgraph_false.html">使用fullgraph=False</a></td>
      <td>介绍fullgraph=False模式下的编译策略，包括选择编译入口、禁用不适合编译的函数，以及如何通过日志排查影响性能的关键图中断。</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.compiler_disable.html">禁用编译和抑制错误</a></td>
      <td>介绍通过torch.compiler.disable禁用局部编译的方法，说明递归调用的控制策略，以及抑制编译错误的行为与局限性。</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.error_on_graph_break.html">切换error_on_graph_break</a></td>
      <td>说明在fullgraph=False模式下按代码区域设置图中断报错行为的方法，涵盖嵌套设置规则及其与fullgraph=True的关系。</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.nested_graph_breaks.html">嵌套图中断</a></td>
      <td>结合嵌套函数示例梳理图中断的处理与追踪恢复流程，分析重复追踪的原因及嵌套调用带来的额外开销。</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.skipped_functions.html">跳过的函数</a></td>
      <td>介绍循环、上下文管理器和try语句块中导致函数跳过编译的原因，并提供修复图中断或隔离问题代码的方法。</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.non_strict_tracing_model.html">非严格追踪编程模型</a></td>
      <td>介绍非严格追踪的工作机制，说明纯函数约束、数据指针操作限制及常量特化行为，结合示例分析追踪结果与原函数不一致的原因。</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.recompilation.html">处理重编译</a></td>
      <td>介绍重编译原因的定位方法，以及通过动态shape优化、标量张量化、模块整数属性配置和缓存限制调整等优化策略，帮助减少重编译开销。</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.reducing_guard_overhead.html">降低Guard开销</a></td>
      <td>分析Guard校验与计算图执行前的字节码开销，给出优化方法，并说明Guard过滤和跳过校验的适用条件与正确性风险。</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.observability.html">tlparse / TORCH_TRACE</a></td>
      <td>讲解TORCH_TRACE日志采集、tlparse编译报告解析及TORCH_LOGS日志配置方法，帮助定位图中断、Guard校验与重编译等问题。</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/torch.compiler_nn_module.html">PyTorch 2.0 NNModule支持</a></td>
      <td>说明torch.compile对nn.Module的特殊处理机制，重点列出前向、反向及state_dict相关Hook的支持情况、使用限制与变更检测配置。</td>
    </tr>
    <tr>
      <td rowspan="1">AOT Autograd</td>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/torch.compiler_backward.html">torch.compile的Autograd语义差异</a></td>
      <td>介绍编译模式与动态图模式下的Autograd语义差异，重点介绍反向传播中的autocast假设及backward_pass_autocast的配置方法。</td>
    </tr>
    <tr>
      <td rowspan="4">其他</td>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/torch.compiler_get_started.html">快速入门</a></td>
      <td>介绍torch.compile的基本用法，结合简单函数和预训练模型示例，展示如何查看编译后代码，从而深入理解算子融合原理。</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.html">torch.compile编程模型</a></td>
      <td>概述编译行为与细粒度控制策略，提供了图中断处理、非严格追踪、重编译优化及调试方法等核心文档的入口。</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.where_to_apply_compile.html">torch.compile的应用位置</a></td>
      <td>提供在训练步骤、顶层模块及子模块上应用编译的最佳实践，说明`model.compile()`的使用方式及分布式包装模块的处理建议。</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.reporting_issues.html">报告问题</a></td>
      <td>梳理编译问题的定位与反馈流程，涵盖后端对比、版本二分排查及独立复现示例构建，帮助整理便于分析的问题报告。</td>
    </tr>
  </tbody>
</table>
