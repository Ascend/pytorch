# Control Flow Operators

## Introduction

When exporting a model with `torch.export`, ordinary Python `if/else` and loop statements cannot directly express dynamic control flow: when a condition is statically known at export time, the statements are specialized or unrolled according to the example inputs, and only the branch actually taken is kept in the computation graph; if a branch condition or the number of loop iterations depends on runtime information such as tensor values or dynamic shapes (for example, `if x.sum() > 0`), export usually fails directly. Therefore, to preserve dynamic branch or loop logic in the static graph, you need to express it explicitly with control flow operators:

- **Conditional branches**: Use `torch.cond` for two branches and `torch._higher_order_ops.switch` for multiple branches.
- **Loops and sequence iteration**: Use `torch.while_loop` for conditional loops, and `torch._higher_order_ops.scan`, `torch._higher_order_ops.associative_scan`, and `torch._higher_order_ops.map` for sequence scans and mapping.

After export, this logic is preserved in the computation graph in the form of Higher-Order Operators. The graph records "which subgraph is called under which condition" rather than the fixed path taken during a particular export, allowing the same static graph to dynamically switch execution branches based on runtime inputs.

> [!NOTE]
> TorchNPU has verified the full workflow of the above control flow operators on NPUs: Eager execution, `torch.export` export, exported graph execution, and Inductor graph compilation. When using other graph-mode backends, confirm their support for Higher-Order Operators separately.

## Application Scenarios

- **Dynamic conditional branches**: The model contains `if/else` or multi-way branches and needs to dynamically select the execution path based on runtime input conditions.
- **Loops and sequence scans**: The model contains conditional loops, or needs step-by-step iterative computation along the sequence dimension.
- **Stateful prefix computation**: The sequence requires recurrence operations that depend on intermediate state, such as cumulative sums and fixed-point iteration.

## Usage Guide

The six operators are divided into two categories by purpose: the first three are for conditional branches and loops, and the last three are for sequence scans. There is one common constraint when using them: the output structures of the branches (as well as the state structures continuously passed in loops and scans) must remain consistent; otherwise, the static graph cannot be constructed. The links in the table point to the corresponding operator pages in the community documentation.

| Control Flow Operator | Function | Special Notes | Community Documentation |
| -- | -- | -- | -- |
| `torch.cond` | Two-way conditional branch that selects one of two subgraphs based on a Boolean condition. | The interface and parameters are consistent with the community. | [Control Flow - Cond](https://docs.pytorch.org/docs/2.15/higher_order_ops/cond.html) |
| `torch._higher_order_ops.switch` | Multi-way conditional branch that selects one of multiple subgraphs to execute based on an integer index. | Consistent with the community; see [Constraints](#constraints) for version requirements. | [Control Flow - Switch](https://docs.pytorch.org/docs/2.15/higher_order_ops/switch.html) |
| `torch.while_loop` | Conditional loop that repeatedly executes the same subgraph while the condition is satisfied, until the condition no longer holds. | The interface and parameters are consistent with the community. | [Control Flow - While Loop](https://docs.pytorch.org/docs/2.15/higher_order_ops/while_loop.html) |
| `torch._higher_order_ops.scan` | Executes the subgraph step by step along the sequence dimension, passing the intermediate state output at each step as the input to the next step. | The interface and parameters are consistent with the community. | [Control Flow - Scan](https://docs.pytorch.org/docs/2.15/higher_order_ops/scan.html) |
| `torch._higher_order_ops.associative_scan` | Performs prefix scan computation on associative functions, such as cumulative sum and cumulative maximum. | Two combination modes are available: `pointwise` and `generic`; for the version requirements of `pointwise`, see [Constraints](#constraints). | [Control Flow - Associative Scan](https://docs.pytorch.org/docs/2.15/higher_order_ops/associative_scan.html) |
| `torch._higher_order_ops.map` | Executes the function on each slice along dimension 0 of the input tensors and stacks the results; the length of dimension 0 of the tensors participating in the mapping must be equal and greater than 0. | The interface and parameters are consistent with the community. | [Control Flow - Map](https://docs.pytorch.org/docs/2.15/higher_order_ops/map.html) |

## Usage Examples

Community examples are usually written based on CUDA tensors. When migrating to TorchNPU, besides importing `torch_npu` and migrating tensors to the NPU device, if the condition check depends on tensor shapes, you must also declare the corresponding dimensions as dynamic through `dynamic_shapes`; otherwise, that dimension is treated as a constant during export, causing the branch to be folded into a single path.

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

Scan-type operators likewise only require replacing the device with NPU. The following example uses `associative_scan` to compute a cumulative sum; before using the `pointwise` mode, first confirm that the TorchNPU version meets the requirements:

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

- **Confirm that Higher-Order Operators are preserved**: After export, print and inspect the computation graph (for example, `print(ep)`) to confirm that the control flow is preserved as Higher-Order Operators and has not been statically unrolled or folded into a single branch.
- **Multi-branch coverage verification**: On the NPU, construct inputs satisfying different conditions and run `ep.module()` for each to verify that the results of all branches are correct.
- **Graph compilation pipeline verification**: If Inductor is used downstream, it is recommended to compile and run the exported graph to confirm that the compilation pipeline works.

## Constraints

The following table summarizes the version restrictions covered in this chapter; they are not repeated in the body text.

| Capability | Version or Environment Requirements |
| -- | -- |
| `torch._higher_order_ops.switch` | PyTorch 2.14 or later |
| The `pointwise` mode of `associative_scan` | PyTorch 2.14 or later; on the NPU side, supported by TorchNPU 2.14 or later |

When using Higher-Order control flow operators, it is recommended to pair them with the Inductor backend first. If TorchAir is selected, confirm its graph construction and Converter support separately based on the specific operators and software versions.

## Reference Documentation

The following table lists the overall community documentation on Higher-Order Operators, covering the semantics, invariants, and general restrictions of all six operators; the individual entry for each operator is given in the Usage Guide table.

| Topic | Description | Community Documentation |
| -- | -- | -- |
| Control Flow Operators | The semantics, invariants, and general restrictions of `cond`, `switch`, `while_loop`, `scan`, `associative_scan`, and `map` | [Control Flow Operators](https://docs.pytorch.org/docs/2.15/higher_order_ops/index.html) |
