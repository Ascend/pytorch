# Dynamic Shapes

## Introduction

By default, `torch.compile()` treats the sizes of input tensors as fixed constants, and any change in input size triggers recompilation. Dynamic shapes are exactly the compilation capability designed to solve this problem: the compiler replaces fixed dimension values with dynamic symbols and records the runtime constraints (Guards) that these symbols must satisfy, so that a single compilation result can cover multiple input sizes and avoid frequent recompilation.

In `torch.compile()`, the overall strategy can be controlled through the `dynamic` parameter (whose value is `None`, `True`, or `False`), or fine-grained control can be achieved by combining dedicated APIs with advanced capabilities. These approaches fall into four categories:

- **Automatic dynamic shapes (default, `dynamic=None`)**: No code modification is required. When the compiler detects that the size of a dimension changes repeatedly, it automatically symbolizes that dimension.
- **User annotation (recommended)**: Use APIs or parameters such as `torch._dynamo.mark_dynamic` and `dynamic_shapes` to precisely specify the variable dimensions and their constraint ranges.
- **Forced dynamic shapes (`dynamic=True`)**: Force all input dimensions to be compiled as dynamic symbols. Recommended only for testing.
- **Advanced options**: Provide high-level control capabilities for complex scenarios, such as reusing dynamization decisions across runs and making coordinated decisions across multiple cards.

TorchNPU fully supports the dynamic shape capabilities of PyTorch. To use them, first import `torch_npu` to complete NPU backend registration, then migrate the model and tensors to the NPU device. The remaining user annotation methods and configuration APIs are the same as those of native PyTorch.

## Application Scenarios

- **Input sizes change frequently**: For example, the batch size fluctuates during training or the sequence length is not fixed during inference, and you want to avoid triggering recompilation every time the input size changes.
- **Dynamic dimensions need precise control**: You know exactly which dimensions change and which remain fixed, and you want to symbolize only the necessary dimensions to reduce overhead.
- **Dimension sizes are determined by runtime data**: Tensor sizes depend on runtime computation results, and the specific values cannot be determined before compilation.
- **Input sizes are inconsistent across multiple cards**: In distributed scenarios, each rank receives inputs of different sizes, and all ranks must reach a consistent dynamic compilation decision.
- **Troubleshooting or optimizing frequent recompilation**: You need to locate why certain dimensions failed to be symbolized, or to persist and reuse existing dynamization decisions.

## Usage Guidance

The following table summarizes common control methods and their TorchNPU adaptation status. For the complete usage of each API, refer to the corresponding community documentation.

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
      <td colspan="2">Automatic dynamic shapes</td>
      <td>Enabled by default. When a change in input size triggers recompilation, the compiler attempts to convert the changing dimension into a dynamic symbol; subsequent inputs that satisfy the existing Guards can reuse the compilation result, with no need to modify service code.</td>
      <td>Consistent with the community.</td>
      <td><a href="https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_dynamic_shapes.html#enabling-dynamic-behavior">Enabling Dynamic Behavior</a></td>
    </tr>
    <tr>
      <td rowspan="6">User annotation (recommended)</td>
      <td><code>dynamic_shapes</code> parameter</td>
      <td>Declares, at the compile entry point and according to the input structure, the dynamism and value range constraints of each tensor dimension in a centralized way, without calling the annotation API on each tensor individually.</td>
      <td>Consistent with the community.</td>
      <td><a href="https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_dynamic_shapes.html">Dynamic Shapes</a></td>
    </tr>
    <tr>
      <td><code>torch._dynamo.mark_dynamic</code></td>
      <td>Marks a specified dimension of a tensor as dynamic. Dimensions that are not annotated are still handled according to the current compilation strategy.</td>
      <td>Consistent with the community. Supports specifying the value range of the dimension through <code>min</code> and <code>max</code>.</td>
      <td rowspan="5"><a href="https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/dynamic_shapes_advanced_control_options.html">Advanced Control Options</a></td>
    </tr>
    <tr>
      <td><code>torch._dynamo.decorators.mark_unbacked</code></td>
      <td>Marks a dimension as an unbacked symbol that has no concrete reference value, and is usually used together with <code>torch._check</code> to declare runtime constraints.</td>
      <td>Consistent with the community.</td>
    </tr>
    <tr>
      <td><code>torch._dynamo.maybe_mark_dynamic</code></td>
      <td>Attempts to mark a dimension as dynamic but does not force it; no error is reported even if the dimension is ultimately specialized into a static constant.</td>
      <td>Consistent with the community.</td>
    </tr>
    <tr>
      <td>Dynamic Source List and Static Source List</td>
      <td>Specifies in batches, by variable source (Source) name, which dimensions remain dynamic or static.</td>
      <td>Consistent with the community.</td>
    </tr>
    <tr>
      <td><code>torch.compiler.set_stance("eager_then_compile")</code></td>
      <td>Executes the first call in eager mode, and then infers the dynamism directly from the real input sizes of the first two calls on subsequent calls, avoiding wasting a static compilation on the first call.</td>
      <td>Consistent with the community.</td>
    </tr>
    <tr>
      <td colspan="2">Forced dynamic shapes (<code>dynamic=True</code>, not recommended, testing only)</td>
      <td>Forces dynamic mode from the first compilation and symbolizes as many input dimensions as possible.</td>
      <td>Consistent with the community. The number of generated dynamic symbols and Guards tends to be large, so it is recommended only for testing.</td>
      <td><a href="https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_dynamic_shapes.html">Dynamic Shapes</a></td>
    </tr>
    <tr>
      <td rowspan="2">Advanced options</td>
      <td>PGO</td>
      <td>Persists the decisions of automatic dynamic shapes for direct reuse in subsequent runs, reducing repeated probing.</td>
      <td>The environment variables and usage are consistent with the community.</td>
      <td><a href="https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/dynamic_shapes_advanced_control_options.html#profile-guided-optimization-pgo">PGO</a></td>
    </tr>
    <tr>
      <td>Compiler collective communication</td>
      <td>Synchronizes the input sizes observed by each card across multiple cards (multiple ranks), ensuring that all ranks make a consistent dynamization decision.</td>
      <td>Consistent with the community. The collective communication is completed through HCCL. For prerequisites, see the collective communication description in <a href="#usage-examples">Usage Examples</a>.</td>
      <td><a href="https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/dynamic_shapes_advanced_control_options.html#compiler-collective">Compiler Collective</a></td>
    </tr>
  </tbody>
</table>

When choosing an approach, map directly according to "size source and constraint conditions":

- **Only the input sizes change, with no additional constraints**: Do not set `dynamic`, and leave it to the default automatic dynamic shapes handling.
- **You know exactly which dimension changes**: Use `mark_dynamic` to annotate item by item, or declare centrally through `dynamic_shapes` at the compile entry point; the remaining dimensions are handled according to the current compilation strategy.
- **Sizes are determined by runtime data, or 0/1 sizes must be supported**: Use `mark_unbacked` together with `torch._check` to explicitly declare constraints.
- **Multiple cards require a unified dynamization decision**: Enable compiler collective communication together with the HCCL backend.
- **Recompilation is still excessive after enabling dynamic shapes**: First reuse historical decisions through PGO, or use the Static Source List to fix unnecessary dynamic dimensions, and then continue troubleshooting as described in the "Debugging and Verification" section.

## Usage Examples

Community examples are usually written for CUDA. To migrate them to TorchNPU, simply import `torch_npu` and change the device to NPU; the rest of the user annotation code is exactly the same.

**User annotation (`mark_dynamic`):**

The following example marks only dimension 0 as dynamic and keeps dimension 1 static, making it easy to observe the effect of partial symbolization:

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

**Coordinated decisions across multiple cards (compiler collective communication):**

In multi-card scenarios, in addition to enabling compiler collective communication, you also need to use **HCCL** (replacing NCCL in community examples) to initialize the process group, and ensure that all ranks perform compilation the same number of times and in the same order:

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

# 1. Initialize the process group of the two ranks using HCCL
dist.init_process_group(
    backend="hccl",
    rank=rank,
    world_size=world_size,
    timeout=datetime.timedelta(seconds=90),
)


def fn(x, y):
    # 2. Explicitly read the shapes so that the compiler observes the input sizes of each rank
    _ = x.shape, y.shape
    return x.sum() + y.sum()


# 3. All ranks enter compilation at the same time, with compiler collective communication enabled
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

After saving the file, start it in the container (ensure that both ranks can see the NPU and that the host names can be resolved):

```bash
torchrun --standalone --nproc_per_node=2 compiler_collective.py
```

In the example, the two ranks have different input sizes. With compiler collective communication enabled, size information is exchanged at compile time, so that both cards reach a consistent dynamization conclusion. When using this feature, all ranks must enter compilation at the same time, the control flow must not contain branches that only some ranks enter, and the host names in the container must be resolvable; otherwise, the collective communication hangs until it times out.

**Empty tensors and unbacked dynamic dimensions (`mark_unbacked`):**

The following example uses `mark_unbacked` to annotate the variable dimension 0, and then uses `torch._check` to declare the length constraint of this example. Running the empty tensor case requires Triton-Ascend 3.6.0 or later.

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

# Length 10 violates the torch._check constraint and raises a runtime assertion error as expected
bad_x = torch.arange(1, 11, dtype=torch.float32, device=device)
compiled(bad_x, bad_x / 2)
```

When the example runs, the three calls with `n` set to `5`, `0`, and `1` in the loop reuse the same compilation result and pass the accuracy check (`n=0` may print a warning stating that the launch of an empty Grid kernel is skipped, which is normal); when execution reaches `compiled(bad_x, bad_x / 2)` at the end, because the input length `10` violates the `torch._check(x.shape[0] < 10)` constraint declared in `fn`, this example is expected to raise `torch._dynamo.exc.TorchRuntimeError` at that point (containing `RuntimeError: Expected cond to be True, but got False`), possibly accompanied by low-level abnormal exit logs. This error is the expected result, indicating that `mark_unbacked` properly supports empty tensors and `0`/`1` sizes, and that the `torch._check` runtime constraint has taken effect.

## Debugging and Verification

Troubleshooting dynamic shape issues mainly relies on the `TORCH_LOGS` environment variable. After the `dynamic` log item is enabled, the compiler prints key events such as symbol creation (`create_symbol`) and Guard addition (`[guard added]`). Set this environment variable before starting the script:

```bash
TORCH_LOGS=dynamic python your_script.py
```

Alternatively, you can `import logging` first and then call `torch._logging.set_logs(dynamic=logging.INFO)` to enable dynamic shape logs, which has the same effect as `TORCH_LOGS=dynamic`. For complete descriptions of the log items and usage, refer to the community documentation [Debugging with tlparse and TORCH_LOGS=dynamic](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/dynamic_shapes_debugging_tlparse_torch_logs.html).

The field meanings of NPU logs are exactly the same as those of community logs; only the format at the beginning of each line is simplified: the timestamp, process ID, and source path are omitted, and the line starts directly with `[compilation index]` (for example, `[0/0] create_symbol ...`). When troubleshooting, group the events of the same compilation by `[x/y]` for viewing.

When verifying the effect, focus on two points: first, whether the `create_symbol` event is output for the target dimension in the logs (confirming that symbolization succeeded); second, whether no new compilation index is generated after the input size changes (confirming that the Guard is relaxed enough and that the compilation result is reused). In multi-card scenarios, you also need to confirm that the number and order of compilations and collective communications are consistent across ranks.

## Constraints

The following table summarizes the version and environment restrictions involved in this section; they are not repeated in the body text.

| Capability | Version or Environment Requirement |
| -- | -- |
| `dynamic_shapes` parameter | PyTorch 2.15 or later |
| Static Source List | PyTorch 2.15 or later |
| `mark_unbacked` empty tensors with an input length of 0 | Triton-Ascend 3.6.0 or later |

## Reference Documentation

The following table lists the main community documents on the overall concepts and mechanisms of dynamic shapes, which can be read in comparison with the content of this section; the details of the specific APIs involved have already been given in the corresponding entries of "Usage Guidance".

| Topic | Introduction | Community Documentation |
| -- | -- | -- |
| Dynamic Shapes main document | Purpose, enabling method, and overall workflow of dynamic shapes | [PyTorch Dynamic Shapes](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_dynamic_shapes.html) |
| Core concepts | Underlying mechanisms of symbolization, Guards, compilation result reuse, and recompilation | [Dynamic Shapes Core Concepts](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/dynamic_shapes_core_concepts.html) |
| Advanced principles | Advanced analysis of Guards, dynamism, and specialization | [Beyond the Basics](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/dynamic_shapes_beyond_the_basics.html) |
| 0/1 specialization problem | Explains why a dimension length of 0 or 1 triggers specialization | [The Zero-One Specialization Problem](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/dynamic_shapes_zero_one_specialization.html) |
| Backed and unbacked SymInt | Differences, sources, and applicable scope of the two types of symbolic integers | [Backed vs Unbacked Symints](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/dynamic_shapes_backed_unbacked.html) |
| Advanced control options | Configuration methods such as user annotation, Source List, and PGO | [Advanced Control Options](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/dynamic_shapes_advanced_control_options.html) |
| Debugging and troubleshooting | Logs, tlparse, and common error troubleshooting | [Troubleshooting Dynamic Shapes](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/dynamic_shapes_troubleshooting.html) |
