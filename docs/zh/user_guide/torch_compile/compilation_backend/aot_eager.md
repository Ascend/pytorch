# AOT_Eager

## 简介

`aot_eager`是PyTorch原生的`torch.compile()`后端之一。AOT_Eager将`torch.compile`捕获的FX Graph（由`torch.fx`表示的算子及其依赖关系）通过Ahead-of-Time（AOT）自动微分机制进行编译，但最终回退到Eager模式执行，不做额外的算子融合或代码生成优化。

AOT_Eager特点如下：

- 不做算子融合，不生成Triton/DVM/Ascend C融合内核。
- 保留完整的图结构和自动微分信息。
- 性能与原生Eager模式相近，无明显优化收益。

更多详情可参见[AOTAutograd](https://docs.pytorch.org/docs/2.12/user_guide/torch_compiler/torch.compiler_aot_compile.html)。

## 使用场景

- **调试与验证**：确认模型在`torch.compile`图模式下是否正确执行，排除Inductor或其他优化后端引入的问题。
- **兼容性测试**：验证图捕获和图断裂（graph break）行为是否正常。
- **基准对照**：与Inductor、NPUGraphs等优化后端作性能对比。

## 开启方法

```python
compiled_model = torch.compile(model, backend="aot_eager")
```

## 使用样例

```python
import torch
import torch.nn as nn
import torch_npu

class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(128, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))

# 将模型放到NPU上，并选择aot_eager后端。
model = SimpleMLP().npu()
compiled_model = torch.compile(model, backend="aot_eager")

# 对32个样本执行前向计算，每个样本有128个输入特征。
x = torch.randn(32, 128).npu()
output = compiled_model(x)  # 形状为(32, 10)的NPU张量。
```
