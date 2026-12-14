# Overview

`torch.compile()` is the core compilation interface introduced in PyTorch 2.0. It significantly accelerates model training and inference tasks through "dynamic graph capture + static graph optimization + efficient code generation". TorchNPU has supported `torch.compile()` since version 7.3.0. With just one line of code, it automatically implements frontend graph capture and backend optimization, making it suitable for fully automatic compilation scenarios.

torch.compile includes the following core components:

| Component | Function |
|-------------------|-----------|
| Dynamo frontend | Dynamo can JIT (just-in-time) compile the user's eager (dynamic graph) code into FX Graph (PyTorch's intermediate representation). |
| AOT Autograd | Captures the backward propagation graph in advance, allowing both forward and backward propagation to be optimized by the backend. This capability is fully consistent with the community on the TorchNPU side. For its position and role in the compilation process, see the community documentation [torch.compile Programming Model](https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.html).|
| Compilation backend | Optimizes the FX Graph and generates the final executable code.|

For general usage and core concepts, see the [Reference Documentation](#reference-documentation) section in this document.

## Interface Description

### Interface Prototype

```python
torch.compile(model=None, *, fullgraph=False, dynamic=None, backend=None,
              mode=None, options=None, disable=False, dynamic_shapes=None)
```

### Common Parameters

| Parameter | Data Type | Default Value | Description |
|------|------|--------|------|
| model | Callable or nn.Module | None | The function, callable object, or model to be compiled. Can be omitted when used as a decorator. |
| fullgraph | bool | False | Whether to force whole-graph compilation |
| dynamic | bool | None | Compilation strategy for dynamic shapes: `None` for automatic dynamic (default), `True` for forced dynamic, and `False` for static compilation. See [Dynamic Shapes](dynamic_shape.md) |
| backend | str/Callable | None | Compilation backend: `inductor`, `npugraphs`, `npugraph_ex`, `aot_eager`, `fxrt`, `TorchAir-GE backend (Callable)`. Defaults to `None`, following the current default backend configuration (`inductor` when unmodified). |
| mode | str | None | Compilation mode: `None` or `"reduce-overhead"` (supported only by the `inductor` backend)|
| options | dict | None | Backend options dictionary. The Inductor example is `{"npu_backend": "dvm"}`. Use `torch._inductor.list_options()` to view native Inductor options. Dynamo's `guard_filter_fn` option can be used for multiple backends.|
| disable | bool | False | Disables torch.compile |
| dynamic_shapes | ShapesSpec, ParamsSpec, or dict | None | Declares the dynamicity and value range constraints of each tensor dimension in a centralized manner based on the input structure. When a `ParamsSpec` is passed, it is automatically wrapped as a `ShapesSpec`. This parameter requires PyTorch 2.15 or later. See [Dynamic Shapes](dynamic_shape.md) |

For more parameter details, see [torch.compile](https://docs.pytorch.org/docs/stable/generated/torch.compile.html).

**Dynamic Shape Description**

`dynamic` is a parameter of `torch.compile()` that controls the compilation strategy for dynamic shapes. Dynamic shape is a compilation capability corresponding to this parameter: the compiler replaces fixed dimension values with dynamic symbols and verifies Guard constraints at runtime, so that a single compilation result can cover multiple input sizes, avoiding frequent recompilation triggered by changes in dimensions such as batch size and sequence length during training and inference.

This capability supports controlling the dynamic compilation strategy through four main control methods: automatic dynamic (default, `dynamic=None`), user annotation (such as `torch._dynamo.mark_dynamic` and the `dynamic_shapes` parameter), forced dynamic (`dynamic=True`), and advanced options (PGO, compiler collective communication). For the working mechanism, detailed usage, and NPU adaptation description, see [Dynamic Shapes](dynamic_shape.md).

**Compilation Backend Description**

| Backend | How to Enable | Core Mechanism | Applicable Scenarios |
|------|----------|---------|---------|
| Inductor (default) | `backend="inductor"` | Operator fusion + code generation (Triton/DVM/Ascend C) | Most scenarios; the first choice when unsure |
| NPUGraphs | `backend="npugraphs"` | ACLGraph graph sinking: capture once and replay multiple times, eliminating kernel launch overhead | Frequent kernel calls and CPU scheduling intensive |
| NPUGraph_EX | `backend="npugraph_ex"` | ACLGraph graph sinking + FX graph optimization + compilation cache reuse | Large model inference deployment |
| AOT_Eager | `backend="aot_eager"` | Performs no optimization; only verifies graph capture correctness | Debugging and baseline performance comparison |
| TorchAir-GE | `backend=torchair.get_npu_backend(...)` | Converts the PyTorch FX graph into a computation graph and implements computation graph compilation and execution through the GE graph engine | Large model inference deployment |
| FXRT | `options={"fxrt": True}`, or `backend="fxrt"` | Inductor compiles operators and then executes the host graph; the custom backend directly executes the FX Graph | Graph runtime acceleration, or when Inductor operator fusion is not needed. See [FXRT](compilation_backend/fxrt.md) |

For example, `torch.compile(model, backend="inductor", options={"npu_backend": "dvm"})` selects the DVM compiler. Prepare the dependencies of the selected compiler according to [Inductor Backend](compilation_backend/inductor.md).

## Reference Documentation

The following table organizes the sections about [torch.compile](https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/torch.compiler.html) in the official PyTorch documentation by feature and usage scenario, covering general usage, detailed working mechanisms, and common problem troubleshooting guides for quick retrieval.

<table>
  <thead>
    <tr>
      <th>Component</th>
      <th>Reference Documentation</th>
      <th>Introduction</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="17">Dynamo frontend</td>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/torch.compiler_dynamo_overview.html">Dynamo Overview</a></td>
      <td>Analyzes the process by which Dynamo extracts FX graphs from Python bytecode and invokes backend compilation, using examples to explain the Guard verification mechanism and how to view compilation artifacts.</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.dynamo_core_concepts.html">Dynamo Core Concepts</a></td>
      <td>Explains the core mechanisms around Dynamo tracing, graph breaks, Guards, and recompilation, using examples to illustrate the role of dynamic shapes in reducing recompilation.</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.graph_breaks_index.html">Handling Graph Breaks</a></td>
      <td>Introduces the compilation, execution, and trace recovery process on graph breaks, analyzes its impact on performance, and summarizes handling strategies across different compilation modes.</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.fullgraph_true.html">Using fullgraph=True to Identify and Eliminate Graph Breaks</a></td>
      <td>Explains how to use fullgraph=True to locate graph breaks, and the specific methods to eliminate them through code refactoring, enabling non-strict tracing, custom operators, or adjusting compilation regions.</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.common_graph_breaks.html">Common Graph Breaks</a></td>
      <td>Analyzes graph breaks caused by code errors, data-dependent operations, and log printing through examples, and provides corresponding troubleshooting steps and workarounds.</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.dynamo_nonstrict_trace.html">Using nonstrict_trace</a></td>
      <td>Introduces how to use nonstrict_trace to trace functions within compilation regions, and explains the input and output type constraints and the constant handling rules for non-input values.</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.custom_ops.html">Custom Operators</a></td>
      <td>Introduces wrapping hard-to-trace functions with custom operators so that the compiler preserves the call without tracing the internal implementation, and provides an entry point for usage guidance on Python and C++ custom operators.</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.fullgraph_false.html">Using fullgraph=False</a></td>
      <td>Introduces compilation strategies in fullgraph=False mode, including selecting compilation entry points, disabling functions unsuitable for compilation, and how to use logs to identify key graph breaks affecting performance.</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.compiler_disable.html">Disabling Compilation and Suppressing Errors</a></td>
      <td>Introduces how to disable local compilation with torch.compiler.disable, and explains the control strategy for recursive calls as well as the behavior and limitations of suppressing compilation errors.</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.error_on_graph_break.html">Switching error_on_graph_break</a></td>
      <td>Explains how to set graph break error behavior per code region in fullgraph=False mode, covering nested setting rules and its relationship with fullgraph=True.</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.nested_graph_breaks.html">Nested Graph Breaks</a></td>
      <td>Uses nested function examples to walk through the graph break handling and trace recovery process, analyzing the causes of repeated tracing and the additional overhead of nested calls.</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.skipped_functions.html">Skipped Functions</a></td>
      <td>Explains the reasons why functions in loops, context managers, and try statement blocks are skipped during compilation, and provides methods to fix graph breaks or isolate problematic code.</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.non_strict_tracing_model.html">Non-Strict Tracing Programming Model</a></td>
      <td>Introduces the working mechanism of non-strict tracing, explains pure function constraints, data pointer operation restrictions, and constant specialization behavior, and analyzes with examples why tracing results may differ from the original function.</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.recompilation.html">Handling Recompilation</a></td>
      <td>Introduces methods to locate the causes of recompilation, and optimization strategies such as dynamic shape optimization, scalar tensorization, module integer attribute configuration, and cache limit adjustment to help reduce recompilation overhead.</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.reducing_guard_overhead.html">Reducing Guard Overhead</a></td>
      <td>Analyzes the bytecode overhead of Guard verification before computation graph execution, provides optimization methods, and explains the applicable conditions and correctness risks of Guard filtering and skipping verification.</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.observability.html">tlparse / TORCH_TRACE</a></td>
      <td>Explains TORCH_TRACE log collection, tlparse compilation report parsing, and TORCH_LOGS log configuration methods, helping to locate issues such as graph breaks, Guard verification, and recompilation.</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/torch.compiler_nn_module.html">PyTorch 2.0 NNModule Support</a></td>
      <td>Explains torch.compile's special handling mechanism for nn.Module, focusing on the support status, usage restrictions, and change detection configuration of Hooks related to forward, backward, and state_dict.</td>
    </tr>
    <tr>
      <td rowspan="1">AOT Autograd</td>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/torch.compiler_backward.html">Autograd Semantic Differences of torch.compile</a></td>
      <td>Introduces the Autograd semantic differences between compiled mode and dynamic graph mode, focusing on the autocast assumptions in backward propagation and how to configure backward_pass_autocast.</td>
    </tr>
    <tr>
      <td rowspan="4">Others</td>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/torch.compiler_get_started.html">Quick Start</a></td>
      <td>Introduces the basic usage of torch.compile. Using simple functions and pretrained model examples, it shows how to view the compiled code, helping you gain an in-depth understanding of operator fusion.</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.html">torch.compile Programming Model</a></td>
      <td>Provides an overview of compilation behavior and fine-grained control strategies, serving as an entry point to core documents such as graph break handling, non-strict tracing, recompilation optimization, and debugging methods.</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.where_to_apply_compile.html">Where to Apply torch.compile</a></td>
      <td>Provides best practices for applying compilation to training steps, top-level modules, and submodules, explaining how to use `model.compile()` and recommendations for handling distributed wrapper modules.</td>
    </tr>
    <tr>
      <td><a href="https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/compile/programming_model.reporting_issues.html">Reporting Issues</a></td>
      <td>Organizes the process for locating and reporting compilation issues, covering backend comparison, version bisection troubleshooting, and independent reproduction example construction, helping to prepare issue reports that are easy to analyze.</td>
    </tr>
  </tbody>
</table>
