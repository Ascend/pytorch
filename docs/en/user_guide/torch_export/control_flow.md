# Control Flow Operators

## Introduction

When exporting a model with `torch.export`, ordinary Python `if/else` statements and loops cannot directly express dynamic control flow: when the condition is statically known at export time, the statement is specialized or unrolled according to the example inputs, and only the branch actually taken is retained in the graph; if the branch condition or the number of loop iterations depends on runtime information such as tensor values or dynamic shapes (for example, `if x.sum() > 0`), export usually fails directly. Therefore, to retain dynamic branches or loop logic in a static graph, you need to express them explicitly with control flow operators:

- **Conditional branches**: Use `torch.cond` for two-way branches and `torch._higher_order_ops.switch` for multi-way branches.
- **Loops and sequence iteration**: Use `torch.while_loop` for conditional loops, and `torch._higher_order_ops.scan`, `torch._higher_order_ops.associative_scan`, and `torch._higher_order_ops.map` for sequence scanning and mapping.

After export, this logic is retained in the graph as higher-order operators. The graph records "under which condition which subgraph is called" rather than the fixed path taken during a particular export, so that the same static graph can dynamically switch execution branches based on runtime inputs.

> [!NOTE]
> TorchNPU has verified the full pipeline of the above control flow operators on NPU: Eager execution, `torch.export` export, execution of the exported graph, and Inductor graph compilation. When using other graph-mode backends, confirm their support for higher-order operators separately.

## Application Scenarios

- **Dynamic conditional branches**: The model contains `if/else` or multi-way branches and must dynamically select an execution path based on runtime input conditions.
- **Loops and sequence scanning**: The model contains conditional loops, or requires step-by-step iterative computation along the sequence dimension.
- **Stateful prefix computation**: The model requires recursive operations on a sequence that depend on intermediate states, such as cumulative sums and fixed-point iteration.

## Usage Guide

The six operators fall into two categories by purpose: the first three are used for conditional branches and loops, and the last three for sequence scanning. There is one common constraint when using them: the output structure of each branch (as well as the structure of the state continuously passed in loops and scans) must be consistent; otherwise, the static graph cannot be constructed. The links in the table point to the corresponding operator pages in the community documentation.

| Control Flow Operator | Purpose | Special Notes | Community Documentation |
| -- | -- | -- | -- |
| `torch.cond` | Two-way conditional branch that selects between two subgraphs based on a Boolean condition. | The interface and parameters are the same as the community version. | [Control Flow - Cond](https://docs.pytorch.org/docs/2.15/higher_order_ops/cond.html) |
| `torch._higher_order_ops.switch` | Multi-way conditional branch that selects among multiple subgraphs based on an integer index. | Same as the community version; for version requirements, see [Constraints](#constraints). | [Control Flow - Switch](https://docs.pytorch.org/docs/2.15/higher_order_ops/switch.html) |
| `torch.while_loop` | Conditional loop that repeatedly executes the same subgraph while the condition holds, until the condition no longer holds. | The interface and parameters are the same as the community version. | [Control Flow - While Loop](https://docs.pytorch.org/docs/2.15/higher_order_ops/while_loop.html) |
| `torch._higher_order_ops.scan` | Executes the subgraph step by step along the sequence dimension and feeds the intermediate state output at each step as the input to the next step. | The interface and parameters are the same as the community version. | [Control Flow - Scan](https://docs.pytorch.org/docs/2.15/higher_order_ops/scan.html) |
| `torch._higher_order_ops.associative_scan` | Performs prefix scan computation on functions that satisfy the associative law, such as cumulative sums and cumulative maximums. | Supports `pointwise` and `generic` combine modes; for the version requirements of `pointwise`, see [Constraints](#constraints). | [Control Flow - Associative Scan](https://docs.pytorch.org/docs/2.15/higher_order_ops/associative_scan.html) |
| `torch._higher_order_ops.map` | Slices the input tensor along dimension 0, executes the function for each slice, and stacks the results; tensors participating in the mapping must have equal lengths along dimension 0 and the length must be greater than 0. | The interface and parameters are the same as the community version. | [Control Flow - Map](https://docs.pytorch.org/docs/2.15/higher_order_ops/map.html) |

## Usage Examples

Community examples are usually written for CUDA tensors. When migrating to TorchNPU, in addition to importing `torch_npu` and moving tensors to the NPU device, if the condition judgment depends on tensor shapes, you must also declare the corresponding dimension as dynamic through `dynamic_shapes`; otherwise, the dimension is treated as a constant during export, causing the branch to be folded directly into a single path.

**Conditional branch example (`torch.cond`):**

```python
import torch
import torch_npu  # Register the NPU backend


def true_fn(x):
    return x.cos()


def false_fn(x):
    return x.sin()


class CondModel(torch.nn.Module):
    def forward(self, x):
        return torch.cond(x.shape[0] > 4, true_fn, false_fn, (x,))


model = CondModel().to("npu:0")
args = (torch.randn(4, 3, device="npu:0"),)
ep = torch.export.export(
    model, args, dynamic_shapes={"x": {0: torch.export.Dim.DYNAMIC}}
)
output = ep.module()(*args)
print(output)
```

**Sequence scan example (`associative_scan`):**

Scan operators likewise only require replacing the device with NPU. The following example uses `associative_scan` to compute a cumulative sum; before using the `pointwise` mode, confirm that the TorchNPU version meets the requirements:

```python
import torch
import torch_npu  # Register the NPU backend
from torch._higher_order_ops.associative_scan import associative_scan


class AssociativeScanModule(torch.nn.Module):
    def forward(self, xs: torch.Tensor) -> torch.Tensor:
        def combine_fn(x, y):
            return x + y

        # The pointwise mode requires TorchNPU 2.14 or later
        return associative_scan(combine_fn, xs, dim=0, combine_mode="pointwise")


mod = AssociativeScanModule()
inp = torch.randn(5, 3, device="npu:0")
dim_seq = torch.export.Dim("seq", min=2)
ep = torch.export.export(mod, (inp,), dynamic_shapes={"xs": {0: dim_seq}})
print(ep)
```

## Debugging and Verification

- **Confirm that higher-order operators are retained**: After export, print and check the graph (for example, `print(ep)`) to confirm that the control flow is retained as higher-order operators and has not been statically unrolled or folded into a single branch.
- **Cover multiple branches for verification**: On NPU, construct inputs that satisfy different conditions and run `ep.module()` to verify that the results of each branch are correct.
- **Verify the graph compilation pipeline**: If Inductor is used downstream, it is recommended to compile and run the exported graph to confirm that the compilation pipeline is unimpeded.

## Constraints

- **`torch._higher_order_ops.switch`**: Requires PyTorch 2.14 or later.
- **`pointwise` mode of `associative_scan`**: Requires PyTorch 2.14 or later, and TorchNPU package 2.14 or later.

When using higher-order control flow operators, it is recommended to prioritize the Inductor backend. If TorchAir is selected, confirm its graph construction and Converter support separately based on the specific operators and software versions.

## Related Documentation

The following table lists the community documentation on higher-order operators as a whole, covering the semantics, invariants, and general limitations of all six operators; the independent entry points of each operator have been given in the "Usage Guide" table.

| Topic | Description | Community Documentation |
| -- | -- | -- |
| Control Flow Operators | Semantics, invariants, and general limitations of `cond`, `switch`, `while_loop`, `scan`, `associative_scan`, and `map` | [Control Flow Operators](https://docs.pytorch.org/docs/2.15/higher_order_ops/index.html) |
