# Overview

`torch.export` is an AOT (Ahead-of-Time) model export interface provided by PyTorch. It accepts an `nn.Module` and example inputs, and converts the model into a serializable **static computation graph** (`ExportedProgram`). This object records the model's computation graph, weight parameters, and input/output constraints. The resulting computation graph has the following characteristics:

- **Soundness**: The graph is a correct representation of the original program and maintains the same calling convention as the original program.
- **Normalized**: The graph contains no Python semantics. The original model's submodules are inlined into a flat computation graph, operators are normalized to the ATen operator set (while preserving custom operators and higher-order control flow operators), and weight parameters are promoted to graph inputs.
- **Graph properties**: By default, the graph may contain both functional and non-functional operators (including in-place modifications). Calling `run_decompositions()` eliminates in-place modifications and aliasing, resulting in a purely functional computation graph.
- **Metadata**: The graph retains metadata captured during the tracing phase (such as the original code call stack).

On TorchNPU, the interfaces, parameters, and return values of `torch.export` are consistent with native PyTorch. To use it, first import `torch_npu` to register the NPU backend, then migrate the model and inputs to the NPU device; everything else is exactly the same as native PyTorch.

Because the programming model, PT2 Archive, and control flow operators differ from the upstream community in device constraints, version requirements, and supported scope, they are described in detail in the chapters of this document:

| Documentation Link | Application Scenarios |
| --- | --- |
| [Programming Model](programming_model.md) | View the export workflow, tracing modes, and IR levels; declare dynamic dimensions; use Draft Export to locate issues when export fails. |
| [PT2 Archive](pt2_archive.md) | Save or load `.pt2` files; troubleshoot load failures such as missing or corrupted files and device mismatches. |
| [Control Flow Operators](control_flow.md) | Use control flow operators such as `torch.cond` and `torch.while_loop` to rewrite conditional branch, loop, and scan logic. |

For general usage and core concepts, see [Reference Documentation](#reference-documentation).

## Reference Documentation

The following table organizes the sections about [torch.export](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export.html) in the official PyTorch documentation by feature and usage scenario, covering export usage, detailed IR mechanisms, and graph analysis tools for quick retrieval.

| Reference Documentation | Introduction |
| --- | --- |
| [torch.export](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export.html) | Introduces the purpose of torch.export, the export workflow, how to declare dynamic shapes, and serialized saving and loading. |
| [torch.export Programming Model](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/programming_model.html) | Explains the behavior and capabilities of `torch.export.export()`, covering the tracing mechanism, static/dynamic values, and constraint expression. |
| [torch.export API Reference](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/api_reference.html) | Summarizes the parameter and return value definitions of each torch.export interface. |
| [torch.export IR Specification](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/ir_spec.html) | Defines the internal composition and semantic constraint specifications of the exported graph. |
| [ExportDB](https://docs.pytorch.org/docs/2.15/generated/exportdb/index.html) | Query supported/unsupported code examples and rewrite suggestions by export feature. |
| [FakeTensor](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_fake_tensor.html) | Analyze tensor shapes, devices, and graph behavior without allocating real device memory/memory. |
| [Writing Graph Transformations on ATen IR](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_transformations.html) | Write custom graph optimization passes based on the exported ATen IR. |
| [AOTInductor](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_aot_inductor.html) | Compiles the exported graph ahead of time into a shared library and Kernel, packaged as a `.pt2` deployment bundle. It is suitable for offline precompiled deployment, lightweight runtime environments, and fixed-version archiving scenarios; TorchNPU does not currently support this feature. |
