# Dynamic Shape

## Introduction

By default, `torch.compile()` treats the sizes of input tensors as fixed constants, so any change in input size triggers recompilation. Dynamic shape is exactly the compilation capability designed to solve this problem: the compiler replaces fixed dimension values with dynamic symbols and records the runtime constraints (Guard) that these symbols must satisfy, so that a single compilation result can cover multiple input sizes and frequent recompilation is avoided.

In `torch.compile()`, the overall strategy can be controlled through the `dynamic` parameter (valued `None`, `True`, or `False`), and fine-grained control can also be achieved by combining dedicated interfaces and advanced capabilities. The approaches fall into four categories:

- **Automatic dynamic (default, `dynamic=None`)**: No code changes are required. When the compiler detects that a dimension size changes repeatedly, it automatically symbolizes that dimension.
- **User annotation (recommended)**: Precisely specify the variable dimensions and constraint ranges through interfaces or parameters such as `torch._dynamo.mark_dynamic` and `dynamic_shapes`.
- **Forced dynamic (`dynamic=True`)**: Force all input dimensions to be compiled as dynamic symbols; recommended only for testing.
- **Advanced options**: Provide high-level control capabilities for complex scenarios, such as reusing dynamic decisions across runs and multi-card collaborative decisions.

TorchNPU fully supports PyTorch's dynamic shape capabilities. To use them, first import `torch_npu` to complete NPU backend registration, then migrate the model and tensors to the NPU device; the remaining user annotation methods and configuration interfaces are identical to native PyTorch.

## Application Scenarios

- **Input sizes change frequently**: For example, the batch size fluctuates during training or the sequence length is not fixed during inference, and recompilation is expected to be avoided every time the input size changes.
- **Precise control over dynamic dimensions is required**: You know exactly which dimensions change and which remain fixed, and want to symbolize only the necessary dimensions to reduce overhead.
- **Dimension sizes are determined by runtime data**: Tensor sizes depend on runtime computation results, and the specific values cannot be determined before compilation.
- **Input sizes are inconsistent across cards**: In distributed scenarios, each rank receives a different input size, and all ranks need to reach a consistent dynamic compilation decision.
- **Troubleshoot or optimize frequent recompilation**: You need to locate why certain dimensions failed to be symbolized, or persist and reuse existing dynamic decisions.

## Usage Guide

The following table summarizes common control methods and their TorchNPU adaptation status. For complete usage of each interface, see the corresponding community documentation.

<table>
  <thead>
    <tr>
      <th colspan="2">Control Method</th>
      <th>Introduction</th>
      <th>Special Notes</th>
      <th>Community Documentation</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td colspan="2">Automatic dynamic</td>
      <td>Enabled by default. When an input size change triggers recompilation, the compiler attempts to convert the changed dimensions into dynamic symbols; subsequent inputs that satisfy the existing Guard can reuse the compilation result, without modifying the service code.</td>
      <td>Same as the community version.</td>
      <td><a href="https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_dynamic_shapes.html#enabling-dynamic-behavior">Enabling Dynamic Behavior</a></td>
    </tr>
    <tr>
      <td rowspan="6">User annotation (recommended)</td>
      <td><code>dynamic_shapes</code> parameter</td>
      <td>Centrally declares the dynamism and value range constraints of each tensor dimension by input structure at the compilation entry, without calling the annotation interface one by one on tensors.</td>
      <td>Same as the community version.</td>
      <td><a href="https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_dynamic_shapes.html">Dynamic Shapes</a></td>
    </tr>
    <tr>
      <td><code>torch._dynamo.mark_dynamic</code></td>
      <td>Marks one dimension of the specified tensor as dynamic. Unannotated dimensions are still handled according to the current compilation strategy.</td>
      <td>Same as the community version; supports specifying the value range of the dimension through <code>min</code> and <code>max</code>.</td>
      <td rowspan="5"><a href="https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/dynamic_shapes_advanced_control_options.html">Advanced Control Options</a></td>
    </tr>
    <tr>
      <td><code>torch._dynamo.decorators.mark_unbacked</code></td>
      <td>Marks a dimension as an unbacked symbol without a concrete reference value, often used together with <code>torch._check</code> to declare runtime constraints.</td>
      <td>Same as the community version.</td>
    </tr>
    <tr>
      <td><code>torch._dynamo.maybe_mark_dynamic</code></td>
      <td>Attempts to mark a dimension as dynamic but does not force it; even if the dimension is ultimately specialized to a static constant, no error is raised.</td>
      <td>Same as the community version.</td>
    </tr>
    <tr>
      <td>Dynamic Source List and Static Source List</td>
      <td>Batch-specifies which dimensions remain dynamic or static by variable source (Source) name.</td>
      <td>Same as the community version.</td>
    </tr>
    <tr>
      <td><code>torch.compiler.set_stance("eager_then_compile")</code></td>
      <td>The first call is executed in Eager mode, and subsequent calls directly infer the dynamism by combining the actual input sizes of the first two calls, avoiding wasting a static compilation on the first call.</td>
      <td>Same as the community version.</td>
    </tr>
    <tr>
      <td colspan="2">Forced dynamic (<code>dynamic=True</code>, not recommended, testing only)</td>
      <td>Forces dynamic mode processing on the first compilation, symbolizing as many input dimensions as possible.</td>
      <td>Same as the community version; the number of generated dynamic symbols and Guards is relatively large, so it is recommended only for testing.</td>
      <td><a href="https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_dynamic_shapes.html">Dynamic Shapes</a></td>
    </tr>
    <tr>
      <td rowspan="2">Advanced options</td>
      <td>PGO</td>
      <td>Persists the automatic dynamic decisions and directly reuses them in subsequent runs, reducing repeated probing.</td>
      <td>The environment variables and usage are the same as the community version.</td>
      <td><a href="https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/dynamic_shapes_advanced_control_options.html#profile-guided-optimization-pgo">PGO</a></td>
    </tr>
    <tr>
      <td>Compiler collective communication</td>
      <td>Synchronizes the input sizes observed by each card among multiple cards (multiple ranks), ensuring that all ranks make a consistent dynamic decision.</td>
      <td>Same as the community version; the collective communication is completed through HCCL. For prerequisites, see the collective communication description in <a href="#usage-examples">Usage Examples</a>.</td>
      <td><a href="https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/dynamic_shapes_advanced_control_options.html#compiler-collective">Compiler Collective</a></td>
    </tr>
  </tbody>
</table>

When selecting a method, map directly according to "size source and constraint conditions":

- **Only input sizes change, with no additional constraints**: Do not set `dynamic`; leave it to the default automatic dynamic handling.
- **You know exactly which dimension changes**: Use `mark_dynamic` to annotate items one by one, or declare them centrally through `dynamic_shapes` at the compilation entry; the remaining dimensions are handled according to the current compilation strategy.
- **Sizes are determined by runtime data, or 0/1 sizes must be supported**: Use `mark_unbacked` together with `torch._check` to explicitly declare constraints.
- **Multiple cards require a unified dynamic decision**: Enable compiler collective communication and use the HCCL backend.
- **Recompilation is still frequent after enabling dynamic shape**: First use PGO to reuse historical decisions, or use the Static Source List to fix unnecessary dynamic dimensions, then continue troubleshooting according to the "Debugging and Verification" chapter.

## Usage Examples

Community examples are usually written based on CUDA. When migrating to TorchNPU, you only need to import `torch_npu` and change the device to NPU; the rest of the user annotation code is exactly the same.

**User annotation (`mark_dynamic`):**

The following example marks only dimension 0 as dynamic and keeps dimension 1 static, making it easy to observe the effect of local symbolization:

```python
import torch
import torch_npu  # Register the NPU backend


def fn(x):
    return x.sum(dim=1)


x = torch.randn(4, 8, device="npu:0")
# Mark only dimension 0 as dynamic; dimension 1 is still handled as static
torch._dynamo.mark_dynamic(x, 0)
compiled = torch.compile(fn, backend="inductor")
print(compiled(x))
```

**Multi-card collaborative decision (compiler collective communication):**

In multi-card scenarios, in addition to enabling compiler collective communication, you also need to use **HCCL** (replacing NCCL in the community example) to initialize the process group, and ensure that all ranks perform the same number and order of compilations:

```python
# compiler_collective.py
import datetime
import os

import torch
import torch.distributed as dist
import torch_npu  # Register the NPU backend

rank = int(os.environ["RANK"])
local_rank = int(os.environ["LOCAL_RANK"])
world_size = 2
torch.npu.set_device(local_rank)

# 1. Initialize the process groups of the two ranks using HCCL
dist.init_process_group(
    backend="hccl",
    rank=rank,
    world_size=world_size,
    timeout=datetime.timedelta(seconds=90),
)


def fn(x, y):
    # 2. Explicitly read the shapes so that the compiler can observe the input sizes of each rank
    _ = x.shape, y.shape
    return x.sum() + y.sum()


# 3. All ranks enter compilation at the same time and enable compiler collective communication
with torch._dynamo.config.patch(enable_compiler_collectives=True):
    compiled = torch.compile(fn, backend="inductor")
    sizes = (4, 4) if rank == 0 else (3, 4)
    for size in sizes:
        x = torch.arange(size, dtype=torch.float32, device=f"npu:{local_rank}")
        y = x.clone()
        result = compiled(x, y)
        expected = torch.tensor(size * (size - 1), dtype=torch.float32, device=result.device)
        torch.testing.assert_close(result, expected)

# 4. All ranks must perform the same number and order of compilations and collective communications before exiting
dist.destroy_process_group()
```

After saving, launch it in the container (ensure that both ranks can see the NPU and that the hostname is resolvable):

```bash
torchrun --standalone --nproc_per_node=2 compiler_collective.py
```

In the example, the two ranks have different input sizes. After compiler collective communication is enabled, size information is exchanged at compile time so that both cards reach a consistent dynamic conclusion. When using this feature, all ranks must enter compilation at the same time, the control flow must not contain branches entered by only some ranks, and the hostname in the container must be resolvable; otherwise, the collective communication hangs until it times out.

**Empty tensors and unbacked dynamic dimensions (`mark_unbacked`):**

The following example uses `mark_unbacked` to mark the variable dimension 0, and then uses `torch._check` to declare the length constraint for this example. Running the empty tensor case requires Triton-Ascend 3.6.0 or later.

```python
import torch
import torch_npu  # Register the NPU backend


def fn(x, y):
    torch._check(x.shape[0] < 10)
    if x.shape[0] < 10:
        return x * y


device = torch.device("npu:0")
first_x = torch.arange(1, 6, dtype=torch.float32, device=device)
first_y = first_x / 2
torch._dynamo.decorators.mark_unbacked(first_x, 0)
torch._dynamo.decorators.mark_unbacked(first_y, 0)
compiled = torch.compile(fn, backend="inductor")

for n in (5, 0, 1):
    x = first_x if n == 5 else torch.arange(1, n + 1, dtype=torch.float32, device=device)
    y = first_y if n == 5 else x / 2
    actual = compiled(x, y)
    torch.npu.synchronize()
    torch.testing.assert_close(actual.cpu(), (x * y).cpu())

# Length 10 violates the torch._check constraint, so a runtime assertion error is thrown as expected
bad_x = torch.arange(1, 11, dtype=torch.float32, device=device)
compiled(bad_x, bad_x / 2)
```

When the example runs, the three calls with `n` set to `5`, `0`, and `1` in the loop reuse the same compilation result and pass the accuracy check (`n=0` may print a warning indicating that empty Grid kernel launch is skipped, which is normal); when execution reaches the final `compiled(bad_x, bad_x / 2)`, the input length `10` violates the `torch._check(x.shape[0] < 10)` constraint declared in `fn`, so this example is expected to throw `torch._dynamo.exc.TorchRuntimeError` at this point (containing `RuntimeError: Expected cond to be True, but got False`), possibly accompanied by low-level exception exit logs. This error is the expected result, indicating that `mark_unbacked` is compatible with empty tensors and `0`/`1` sizes, and that the `torch._check` runtime constraint has taken effect.

## Debugging and Verification

Troubleshooting dynamic shape issues mainly relies on the `TORCH_LOGS` environment variable. After the `dynamic` log item is enabled, the compiler prints key events such as symbol creation (`create_symbol`) and Guard addition (`[guard added]`). Set this environment variable before launching the script:

```bash
TORCH_LOGS=dynamic python your_script.py
```

You can also `import logging` first and then call `torch._logging.set_logs(dynamic=logging.INFO)` to enable dynamic shape logs, with the same effect as `TORCH_LOGS=dynamic`. For the complete description of log items and usage, see the community documentation [Debugging with tlparse and TORCH_LOGS=dynamic](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/dynamic_shapes_debugging_tlparse_torch_logs.html).

The field meanings of NPU logs are exactly the same as community logs, and only the line prefix format is simplified: the timestamp, process ID, and source file path are omitted, and the line starts directly with `[compile index]` (for example, `[0/0] create_symbol ...`). During troubleshooting, group and view the events of the same compilation by `[x/y]`.

When verifying the effect, focus on two points: first, whether a `create_symbol` event is output for the target dimension in the log (confirming that symbolization succeeded); second, whether no new compilation index is generated after the input size changes (confirming that the Guards are loose enough and the compilation result is reused). In multi-card scenarios, also confirm that the number and order of compilations and collective communications are consistent across ranks.

## Constraints

- **`dynamic_shapes` parameter**: Requires PyTorch 2.15 or later.
- **Static Source List**: Requires PyTorch 2.15 or later.
- **`mark_unbacked` empty tensor input**: Empty tensors with input length 0 require Triton-Ascend 3.6.0 or later.

## Related Documentation

The following table lists the main community documents on the overall concepts and mechanisms of dynamic shape, which can be read in comparison with this chapter; for the specific interfaces involved, the relevant details have been given in the corresponding items of the "Usage Guide".

| Topic | Description | Community Documentation |
| -- | -- | -- |
| Dynamic Shapes main document | Purpose, enabling methods, and overall workflow of dynamic shape | [PyTorch Dynamic Shapes](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_dynamic_shapes.html) |
| Core concepts | Underlying mechanisms of symbolization, Guard, compilation result reuse, and recompilation | [Dynamic Shapes Core Concepts](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/dynamic_shapes_core_concepts.html) |
| Advanced principles | Advanced analysis of Guard, dynamism, and specialization | [Beyond the Basics](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/dynamic_shapes_beyond_the_basics.html) |
| 0/1 specialization problem | Explains why specialization is triggered when a dimension length is 0 or 1 | [The Zero-One Specialization Problem](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/dynamic_shapes_zero_one_specialization.html) |
| Backed and Unbacked SymInt | Differences, sources, and applicable scope of the two types of symbolic integers | [Backed vs Unbacked Symints](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/dynamic_shapes_backed_unbacked.html) |
| Advanced control options | Configuration methods such as user annotation, Source List, and PGO | [Advanced Control Options](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/dynamic_shapes_advanced_control_options.html) |
| Debugging and troubleshooting | Logs, tlparse, and common error troubleshooting | [Troubleshooting Dynamic Shapes](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/dynamic_shapes_troubleshooting.html) |
