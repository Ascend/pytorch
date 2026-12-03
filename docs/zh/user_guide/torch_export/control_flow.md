# 控制流算子

## 简介

使用`torch.export`导出模型时，普通的Python `if/else`和循环语句无法直接表达动态控制流：当条件在导出时静态已知，语句会按示例输入特化或展开，计算图中只保留实际走过的那一条分支；若分支条件或循环次数依赖张量数值、动态shape等运行时信息（如`if x.sum() > 0`），导出通常会直接失败。因此，如果希望在静态图中保留动态分支或循环逻辑，需要使用控制流算子显式表达：

- **条件分支**：双分支使用`torch.cond`，多分支使用`torch._higher_order_ops.switch`。
- **循环与序列迭代**：条件循环使用`torch.while_loop`，序列扫描与映射使用`torch._higher_order_ops.scan`、`torch._higher_order_ops.associative_scan`和`torch._higher_order_ops.map`。

导出后，这些逻辑会以高阶算子（Higher-Order Operator）的形式保留在计算图中。图中记录的是“在何种条件下调用哪个子图”，而非某一次导出时走过的固定路径，从而让同一张静态图能够根据运行时输入动态切换执行分支。

> [!NOTE]
> TorchNPU已验证上述控制流算子在NPU上的Eager执行、`torch.export`导出、导出图执行及Inductor图编译全流程。使用其他图模式后端时，需另行确认其对高阶算子的支持情况。

## 使用场景

- **动态条件分支**：模型包含`if/else`或多路分支，需根据运行时输入条件动态选择执行路径。
- **循环与序列扫描**：模型包含条件循环，或需要沿序列维度逐步迭代计算。
- **带状态的前缀计算**：需要对序列执行依赖中间状态的递推运算，如累积和、定点迭代等。

## 使用指导

六个算子按用途分为两类：前三个用于条件分支与循环，后三个用于序列扫描。使用时有一条共同约束：各分支的输出结构（以及循环、扫描中持续传递的状态结构）必须保持一致，否则无法构建静态图。表中链接分别指向社区文档的对应算子页面。

| 控制流算子 | 作用 | 特殊说明 | 社区文档 |
| -- | -- | -- | -- |
| `torch.cond` | 双路条件分支，根据布尔条件在两个子图之间二选一。 | 接口与参数和社区一致。 | [Control Flow - Cond](https://docs.pytorch.org/docs/2.15/higher_order_ops/cond.html) |
| `torch._higher_order_ops.switch` | 多路条件分支，根据整数索引在多个子图之间选择执行。 | 与社区一致，版本要求见[约束说明](#约束说明)。 | [Control Flow - Switch](https://docs.pytorch.org/docs/2.15/higher_order_ops/switch.html) |
| `torch.while_loop` | 条件循环，在判断条件满足时重复执行同一子图，直到条件不再成立。 | 接口与参数和社区一致。 | [Control Flow - While Loop](https://docs.pytorch.org/docs/2.15/higher_order_ops/while_loop.html) |
| `torch._higher_order_ops.scan` | 沿序列维度逐步执行子图，并将每一步输出的中间状态作为下一步的输入。 | 接口与参数和社区一致。 | [Control Flow - Scan](https://docs.pytorch.org/docs/2.15/higher_order_ops/scan.html) |
| `torch._higher_order_ops.associative_scan` | 对满足结合律的函数执行前缀扫描计算，如累积和、累积最大值。 | `pointwise`与`generic`两种组合模式，`pointwise`的版本要求见[约束说明](#约束说明)。 | [Control Flow - Associative Scan](https://docs.pytorch.org/docs/2.15/higher_order_ops/associative_scan.html) |
| `torch._higher_order_ops.map` | 沿输入张量的第0维逐个切片执行函数并将结果堆叠；参与映射的张量第0维长度必须相等且大于0。 | 接口与参数和社区一致。 | [Control Flow - Map](https://docs.pytorch.org/docs/2.15/higher_order_ops/map.html) |

## 使用样例

社区示例通常基于CUDA张量编写。迁移到TorchNPU时，除了导入`torch_npu`并将张量迁移至NPU设备外，若条件判断依赖张量形状，还必须通过`dynamic_shapes`将对应维度声明为动态——否则该维度在导出时会被视为常量，导致分支被直接折叠成单一路径。

**条件分支示例（`torch.cond`）：**

```python
import torch
import torch_npu  # 注册 NPU 后端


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

**序列扫描示例（`associative_scan`）：**

扫描类算子同样只需将设备替换为NPU。以下示例使用`associative_scan`计算累积和，使用`pointwise`模式前请先确认TorchNPU版本满足要求：

```python
import torch
import torch_npu  # 注册 NPU 后端
from torch._higher_order_ops.associative_scan import associative_scan


class AssociativeScanModule(torch.nn.Module):
    def forward(self, xs: torch.Tensor) -> torch.Tensor:
        def combine_fn(x, y):
            return x + y

        # pointwise 模式需要 TorchNPU 2.14 及以上版本
        return associative_scan(combine_fn, xs, dim=0, combine_mode="pointwise")


mod = AssociativeScanModule()
inp = torch.randn(5, 3, device="npu:0")
dim_seq = torch.export.Dim("seq", min=2)
ep = torch.export.export(mod, (inp,), dynamic_shapes={"xs": {0: dim_seq}})
print(ep)
```

## 调试与验证

- **确认高阶算子保留**：导出后打印检查计算图（如`print(ep)`），确认控制流以高阶算子形式保留，未被静态展开或折叠成单条分支。
- **覆盖多分支验证**：在NPU上分别构造满足不同条件的输入运行`ep.module()`，验证各条分支的结果均正确。
- **图编译链路验证**：若后续对接Inductor，建议对导出图执行编译并运行，确认编译链路畅通。

## 约束说明

下表汇总本章节涉及的版本限制，正文不再重复给出。

| 能力 | 版本或环境要求 |
| -- | -- |
| `torch._higher_order_ops.switch` | PyTorch 2.14及以上 |
| `associative_scan`的`pointwise`模式 | PyTorch 2.14及以上，NPU侧由TorchNPU 2.14及以上版本提供支持 |

使用高阶控制流算子时，建议优先搭配Inductor后端。若选用TorchAir，需结合具体算子与软件版本，单独确认其图构建与Converter支持情况。

## 参考文档

下表列出的是高阶算子的整体性社区文档，涵盖全部六个算子的语义、不变量与通用限制；各算子的独立入口已在“使用指导”表格中给出。

| 主题 | 说明 | 社区文档 |
| -- | -- | -- |
| Control Flow Operators | `cond`、`switch`、`while_loop`、`scan`、`associative_scan`、`map`的语义、不变量与通用限制 | [Control Flow Operators](https://docs.pytorch.org/docs/2.15/higher_order_ops/index.html) |
