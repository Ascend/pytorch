# Overview

`torch.export` is the AOT (Ahead-of-Time) model export interface provided by PyTorch. It receives an `nn.Module` and example inputs and converts the model into a serializable **static computation graph** (`ExportedProgram`). This object records the computation graph, weight parameters, and input/output constraints of the model. The resulting computation graph has the following properties:

- **Soundness**: The graph is a correct representation of the original program and maintains the same calling convention as the original program.
- **Normalized**: The graph contains no Python semantics; the submodules of the original model are inlined into a single flat computation graph; operators are canonicalized to the ATen operator set (while retaining custom operators and higher-order control flow operators); weight parameters are lifted as graph inputs.
- **Graph properties**: By default, the graph may contain both functional and non-functional operators (including in-place modifications); calling `run_decompositions()` eliminates in-place modifications and aliasing, resulting in a purely functional computation graph.
- **Metadata**: The graph retains the metadata captured during tracing (such as the original code call stack).

On TorchNPU, the interface, parameters, and return values of `torch.export` are consistent with native PyTorch. To use it, first import `torch_npu` to complete NPU backend registration, then migrate the model and inputs to the NPU device; the rest of the code is exactly the same as native PyTorch.

Because the programming model, PT2 Archive, and control flow operators differ from the upstream community in device constraints, version requirements, and support scope, each chapter of this document describes them in detail:

| Documentation | Usage Scenario |
| --- | --- |
| [Programming Model](programming_model.md) | View the export workflow, tracing modes, and IR levels; declare dynamic dimensions; use Draft Export to locate issues when export fails. |
| [PT2 Archive](pt2_archive.md) | Save or load `.pt2` files; troubleshoot loading failures such as missing or corrupted files and device inconsistency. |
| [Control Flow Operators](control_flow.md) | Use control flow operators such as `torch.cond` and `torch.while_loop` to rewrite conditional branches, loops, and scan logic. |

For general usage and core concepts, see [Related Documentation](#related-documentation).

## Related Documentation

The following table organizes the relevant chapters about [torch.export](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export.html) in the official PyTorch documentation by feature and usage scenario, covering export usage, detailed IR mechanisms, and graph analysis tools for quick reference.

| Reference Documentation | Introduction |
| --- | --- |
| [torch.export](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export.html) | Introduces the purpose of torch.export, the export workflow, how to declare dynamic shapes, and serialization saving and loading. |
| [torch.export Programming Model](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/programming_model.html) | Explains the behavior and capabilities of `torch.export.export()`, covering the tracing mechanism, static/dynamic values, and constraint expression. |
| [torch.export API Reference](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/api_reference.html) | Summarizes the parameter and return value definitions of the torch.export interfaces. |
| [torch.export IR Specification](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/ir_spec.html) | Defines the internal composition and semantic constraints of the exported graph. |
| [ExportDB](https://docs.pytorch.org/docs/2.15/generated/exportdb/index.html) | Queries supported/unsupported code examples and rewriting suggestions by export feature. |
| [FakeTensor](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_fake_tensor.html) | Analyzes tensor shapes, devices, and graph behavior without allocating real memory. |
| [Writing Graph Transformations on ATen IR](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_transformations.html) | Writes custom graph optimization passes based on the exported ATen IR. |
| [AOTInductor](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_aot_inductor.html) | Precompiles the exported graph into shared libraries and kernels and packages them into a `.pt2` deployment package, suitable for offline precompiled deployment, lightweight runtime environments, and fixed-version archiving scenarios. TorchNPU does not currently support this feature. |
