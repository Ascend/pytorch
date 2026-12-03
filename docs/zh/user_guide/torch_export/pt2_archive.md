# PT2 Archive

## 简介

PT2 Archive是`.pt2`模型文件的底层封装格式。调用`torch.export.save`时，内存中的导出图对象（`ExportedProgram`）会按该格式打包为单个`.pt2`文件，内部包含计算图结构、权重参数、元信息及版本标识；后续通过`torch.export.load`解析恢复。

PT2 Archive格式本身与硬件无关，但文件内记录的计算图绑定了导出时的设备信息（包括设备编号及对应后端的算子实现）。跨设备加载可能出现设备编号或算子不匹配，因此使用`torch.export`时建议遵循“同设备导出、同设备加载”原则。

## 使用场景

- **训练与部署解耦**：在训练侧完成模型导出并保存为`.pt2`文件，推理侧直接加载运行。
- **跨进程交付**：目标进程无需引入原始模型定义代码，加载`.pt2`文件即可执行。
- **模型归档**：将固定结构的计算图与权重打包留存，便于版本回溯与复现。

## 使用指导

下表汇总`.pt2`文件保存、加载与产物核对涉及的接口与规则及其TorchNPU适配情况，各项的完整用法请参考对应的社区文档。

| 接口或能力 | 作用 | 特殊说明 | 社区文档 |
| -- | -- | -- | -- |
| `torch.export.save` | 将导出图对象按PT2 Archive格式保存为单个`.pt2`文件。 | 调用方式与社区一致。 | [torch.export](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export.html)（序列化章节） |
| `torch.export.load` | 读取`.pt2`文件，恢复为可执行的导出图对象。 | 调用方式与社区一致。 | [torch.export API Reference](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/api_reference.html)（save与load接口定义） |
| 设备一致性 | 导出、保存与加载需在同一NPU设备编号上完成（例如统一使用`npu:0`）。 | 不同设备生成的`.pt2`文件不保证通用，建议直接在目标设备上完成导出与加载。 | [PT2 Archive Spec](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/pt2_archive.html)（产物组成与元信息） |
| 产物结构核对 | 按规范确认`.pt2`内部的目录与文件组成。 | 与社区一致。 | [PT2 Archive Spec](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/pt2_archive.html)（产物组成） |

## 使用样例

社区示例通常在同一进程中基于CUDA演示导出与加载。迁移到TorchNPU时，除了导入`torch_npu`并将设备改为NPU外，还需确保保存与加载使用相同的设备编号。

以下示例演示在`npu:0`上导出并保存`.pt2`文件，再于新进程中加载执行：

```python
# producer.py：导出、验证并保存为 .pt2 文件
import torch
import torch_npu  # 注册 NPU 后端


class M(torch.nn.Module):
    def forward(self, x):
        return x * 2


device = torch.device("npu:0")
torch.npu.set_device(device)
model = M().to(device)
x = (torch.arange(64, dtype=torch.float32).reshape(8, 8) / 64).to(device)

ep = torch.export.export(model, (x,))
actual = ep.module()(x)
torch.npu.synchronize()
torch.testing.assert_close(actual.cpu(), (x * 2).cpu())
torch.export.save(ep, "model.pt2")
```

在新进程中加载执行时，输入张量的形状、数据类型及所在NPU设备编号均需与导出时保持一致：

```python
# consumer.py：在新进程中加载并执行
import torch
import torch_npu  # 注册 NPU 后端

loaded = torch.export.load("model.pt2")
x = (torch.arange(64, dtype=torch.float32).reshape(8, 8) / 64).to("npu:0")
y = loaded.module()(x)
torch.npu.synchronize()
assert y.device == x.device
assert torch.equal(y.cpu(), x.cpu() * 2)
```

## 调试与验证

- **核对设备一致**：加载完成后，先确认模型与输入张量位于同一NPU设备编号上。
- **验证数值精度**：使用固定输入执行加载后的模型，比对输出数值，确认文件保存与恢复无损。
- **加载报错排查**：若加载失败，依次核对`.pt2`文件是否完整、保存与加载环境的PyTorch版本是否一致、NPU设备编号是否一致。

## 参考文档

下表列出的是PT2 Archive格式与序列化接口的整体性社区文档，可配合本章节内容对照阅读；文档涉及的具体规则，其相关细节已在“使用指导”的对应条目中给出。

| 主题 | 说明 | 社区文档 |
| -- | -- | -- |
| PT2 Archive规范 | `.pt2`文件的目录组成与元信息 | [PT2 Archive Spec](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/pt2_archive.html) |
| 序列化接口 | `save`、`load`等接口的参数与返回值定义 | [torch.export API Reference](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/api_reference.html) |
