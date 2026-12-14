# 编程模型

## 简介

模型导出是`torch.export`的核心功能，用于将动态执行的PyTorch模型转换为静态计算图。通过调用`torch.export.export`接口，框架会实际执行一次模型，将过程中调用的算子记录为静态图，同时保存输入签名、形状范围与动态维度约束，最终生成导出图对象（`ExportedProgram`）；导出完成后，原始Python逻辑不再参与运算，模型仅按静态图结构执行。

`torch.export`提供两种追踪模式：

- **Non-strict模式（默认，`strict=False`）**：直接运行Python逻辑，仅追踪其中的张量计算并拼接成图。对复杂Python代码的兼容性更好，但不会校验所有Python侧的副作用或语义细节。
- **Strict模式（`strict=True`）**：基于TorchDynamo严格按Python语义逐句追踪，能更完整地保留程序语义并做严格校验，但对动态控制流和非张量Python逻辑限制较多。

按算子粒度与分解阶段，导出的计算图分为三层IR：Training IR保留训练相关语义；调用`run_decompositions`后可转为面向推理的Inference IR；进一步分解后则得到仅含基础算子的Core ATen IR。具体使用哪一层，取决于下游编译或部署工具的要求。

## 使用场景

- **常规导出或模型含较多Python逻辑**：直接使用默认的Non-strict模式（`strict=False`），兼顾成功率与兼容性。
- **模型结构规整、需要严格语义校验**：显式开启Strict模式（`strict=True`），提前暴露不符合静态图规范的写法。
- **输入尺寸不固定**：导出时通过`Dim`等接口声明动态维度，避免静态图被锁死在单一输入形状上。
- **对接下游编译器或分析工具**：按下游接口要求，将导出图转换至对应的IR层级。

## 使用指导

下表汇总导出流程中的接口与相关能力及其TorchNPU适配情况，各项的完整用法请参考对应的社区文档。

| 接口或能力 | 作用 | 特殊说明 | 社区文档 |
| -- | -- | -- | -- |
| `torch.export.export` | 接收模型与示例输入，返回导出图对象（`ExportedProgram`）；示例输入的数量、顺序和类型决定导出图的调用格式，导出后调整输入结构需重新导出。 | 接口参数与返回值和社区一致。 | [torch.export](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export.html)（导出接口与整体用法） |
| 输入输出约束（Guard） | 固定输入的嵌套结构（PyTree）、参数顺序及默认值；模型内部对输入做的类型判断、属性读取会记录为约束条件，执行时不满足会直接报错。 | 与社区一致。 | [Programming Model](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/programming_model.html)（约束表达章节） |
| 动态维度声明（`Dim`、`ShapesCollection`） | 声明可变维度，使单张静态图适配多种输入尺寸。 | 与社区一致，新写法的版本要求见[约束说明](#约束说明)。 | [动态性说明](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export.html#expressing-dynamism)、[Dim API](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/api_reference.html#torch.export.dynamic_shapes.Dim) |
| IR层级（Training、Inference、Core ATen） | 导出默认生成Training IR；推理场景调用`run_decompositions`转为Inference IR；需要更精简的算子集时可继续分解至Core ATen IR。 | 与社区一致。 | [torch.export IR Specification](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/ir_spec.html)（整体规范） |
| Joint with descriptors | 在AOTAutograd层面导出带语义描述符的前反向联合图（Joint Graph），便于在自定义图优化中区分参数、Buffer、梯度与切向量等节点。 | 与社区一致。 | [Joint with descriptors](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/joint_with_descriptors.html) |
| Draft Export | 模型尚未完全满足导出约束时，获取草稿图和诊断报告，判断失败原因是Python语义不支持还是算子缺少实现。 | 与社区一致。 | [Draft Export](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/draft_export.html) |

## 使用样例

社区示例通常基于CUDA编写，迁移到TorchNPU只需两步：导入`torch_npu`注册NPU后端，并将模型与输入迁移至`npu:<id>`。其余写法与社区完全一致。

**基础导出与执行：**

```python
import torch
import torch_npu  # 注册 NPU 后端


class Model(torch.nn.Module):
    def forward(self, x):
        return torch.relu(x) + 1


model = Model().to("npu:0")
args = (torch.randn(8, 4, device="npu:0"),)
ep = torch.export.export(model, args)
output = ep.module()(*args)
torch.npu.synchronize()
print(output)
```

**指定追踪模式：**

默认使用Non-strict模式（`strict=False`）；如需按Python语义做严格校验，可显式开启`strict=True`：

```python
ep = torch.export.export(model, args, strict=True)
```

**声明动态维度：**

当输入尺寸会变化时，在导出阶段通过`Dim`指定动态维度。维度的名称与上下界会写入静态图约束，运行时若输入尺寸超出范围会直接报错：

```python
batch = torch.export.Dim("batch", min=2)
ep = torch.export.export(
    model, args, dynamic_shapes={"x": {0: batch}}
)
```

## 调试与验证

导出、保存与加载各阶段的问题，可以通过下面的调试开关和验证步骤定位。

**torch._logging：**

通过`torch._logging.set_logs`控制编译期日志输出。NPU上支持的日志项与原生PyTorch基本一致，可按需开启，参数说明见社区文档[torch._logging.set_logs](https://docs.pytorch.org/docs/2.15/generated/torch._logging.set_logs.html)。

**cudagraphs日志（NPU Graph）：**

NPU上对应CUDA Graph的机制为NPU Graph（ACL Graph），两者共用`cudagraphs`日志开关。开启后，用`torch.npu.NPUGraph()`创建图对象、用`torch.npu.graph(graph)`捕获、再用`graph.replay()`回放时，日志中会打印带`NPUGRAPH`标识的生命周期记录（`Lifecycle`表示图对象创建，`Capture`表示正在捕获图，`Replay`表示回放已捕获的执行序列）。与社区写法的对应关系为：`torch.cuda.CUDAGraph`对应`torch.npu.NPUGraph`，`torch.cuda.graph(graph)`对应`torch.npu.graph(graph)`，捕获完成后都需要调用`replay()`回放。

```python
import torch
import torch_npu  # 注册 NPU 后端
from torch._logging import set_logs

# 开启 cudagraphs 日志
set_logs(cudagraphs=True)

x = torch.randn(4, 4, device="npu:0")
graph = torch.npu.NPUGraph()
with torch.npu.graph(graph):
    y = x.sin()
graph.replay()
torch.npu.synchronize()
print(y)
```

若捕获的内容包含首次分配或首次初始化的算子（例如`torch.compile`编译后的图），建议先在图外执行几次完成初始化和编译，再做捕获，避免这些操作落入捕获区间。

也可以通过环境变量直接开启：`TORCH_LOGS=cudagraphs python your_script.py`，查看日志时检索关键字`NPUGRAPH`即可。

**同步执行定位：**

默认情况下NPU Kernel为异步下发执行，程序报错的堆栈位置往往滞后于实际出错的算子。设置`ASCEND_LAUNCH_BLOCKING=1`强制Kernel同步执行，可将报错精准定位到出错的Kernel：

```bash
ASCEND_LAUNCH_BLOCKING=1 python train.py
```

**NaN断言检测：**

设置`TORCHINDUCTOR_NAN_ASSERTS=1`后，框架会在Kernel执行前后自动检测输出是否包含NaN，用于快速定位数值异常的源头。该环境变量必须在导入`torch`之前设置，否则不生效。

```python
import os

os.environ["TORCHINDUCTOR_NAN_ASSERTS"] = "1"

import torch
import torch_npu  # 注册 NPU 后端


@torch.compile(backend="inductor")
def f(x):
    return torch.log(x)


x = torch.tensor([1.0, -1.0], device="npu:0")  # log(-1) 将产生 NaN
try:
    f(x)
except AssertionError as error:
    print("检测到 NaN:", error)
```

**导出结果验证：**

- **导出失败定位**：优先使用Draft Export生成诊断报告，区分是语法/控制流不支持，还是底层算子缺少FakeTensor或Meta Kernel实现。
- **接口一致性核对**：导出成功后，检查`ExportedProgram`记录的输入输出结构，确认与原模型的调用方式一致。
- **精度比对**：在NPU上使用同一组固定输入，分别运行原模型与`ep.module()`，比对两者输出确认数值一致。

## 约束说明

- **输入输出结构固定**：导出后不可更改输入参数数量、嵌套结构或类型，否则需重新导出。
- **数据依赖控制流限制**：依赖张量运行时取值的分支或循环无法直接导出，需使用`torch.cond`等控制流算子改写。
- **算子Meta实现要求**：若模型中涉及的NPU算子缺少FakeTensor或Meta Kernel实现，导出阶段会失败，需先补齐对应注册。
- **动态维度声明版本要求**：`ShapeVar`、`TensorSpec`、`ShapesSpec`等新写法需要PyTorch 2.14及以上版本。

## 参考文档

下表列出的是torch.export整体能力与规范的社区主要文档，可配合本章节内容对照阅读；文档涉及的具体能力，其相关细节已在“使用指导”的对应条目中给出。

| 主题 | 说明 | 社区文档 |
| -- | -- | -- |
| torch.export | 导出流程、动态shape声明、序列化保存与加载的整体说明 | [torch.export](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export.html) |
| 编程模型 | 追踪机制、静态值与动态值、约束表达的整体说明 | [Programming Model](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/programming_model.html) |
| IR规范 | 导出图的组成与语义约束 | [torch.export IR Specification](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/ir_spec.html) |
