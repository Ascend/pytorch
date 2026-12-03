# 概述

`torch.export`是PyTorch提供的AOT（Ahead-of-Time，提前编译）模型导出接口，接收`nn.Module`和示例输入，将模型转换为可序列化的**静态计算图**（`ExportedProgram`）。该对象记录了模型的计算图、权重参数及输入输出约束，产出的计算图具有如下特性：

- **健全性（Soundness）**：图是原程序的正确表示，并与原程序保持相同的调用约定。
- **归一化（Normalized）**：图中不含Python语义，原模型的子模块被内联为一张扁平计算图，算子规范为ATen算子集（同时保留自定义算子与高阶控制流算子），权重参数提升为图的输入。
- **图属性（Graph properties）**：默认情况下，图可能同时包含函数式与非函数式算子（含原地修改）；调用`run_decompositions()`可消除原地修改与别名，得到纯函数式计算图。
- **元信息（Metadata）**：图中保留了追踪阶段捕获的元信息（如原始代码调用栈）。

在TorchNPU上，`torch.export`的接口、参数及返回值均与原生PyTorch保持一致。使用时先导入`torch_npu`完成NPU后端注册，再将模型和输入迁移至NPU设备，其余写法与原生PyTorch完全相同。

由于编程模型、PT2 Archive和控制流算子在设备约束、版本要求及支持范围等方面与上游社区存在差异，由本文档各章节详细介绍：

| 文档链接 | 使用场景 |
| --- | --- |
| [编程模型](programming_model.md) | 查看导出流程、追踪模式与IR层级；声明动态维度；导出报错时使用Draft Export定位问题。 |
| [PT2 Archive](pt2_archive.md) | 保存或加载`.pt2`文件；排查文件缺失损坏、设备不一致等加载失败问题。 |
| [控制流算子](control_flow.md) | 使用`torch.cond`、`torch.while_loop`等控制流算子改写条件分支、循环和扫描逻辑。 |

通用用法和核心概念请参考[参考文档](#参考文档)。

## 参考文档

下表依据特性与使用场景，整理了PyTorch官方文档中关于[torch.export](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export.html)的相关章节，涵盖导出用法、IR机制详解及图分析工具，便于快速检索。

| 参考文档 | 简介 |
| --- | --- |
| [torch.export](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export.html) | 介绍torch.export的用途、导出流程、动态shape声明方式及序列化保存与加载。 |
| [torch.export Programming Model](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/programming_model.html) | 解释`torch.export.export()`的行为与能力，涵盖追踪机制、静态/动态值及约束表达。 |
| [torch.export API Reference](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/api_reference.html) | 汇总torch.export各接口的参数与返回值定义。 |
| [torch.export IR Specification](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/export/ir_spec.html) | 定义导出图的内部组成与语义约束规范。 |
| [ExportDB](https://docs.pytorch.org/docs/2.15/generated/exportdb/index.html) | 按导出特性查询支持/不支持的代码示例及改写建议。 |
| [FakeTensor](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_fake_tensor.html) | 在不分配真实显存/内存的前提下分析张量形状、设备与图行为。 |
| [Writing Graph Transformations on ATen IR](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_transformations.html) | 基于导出后的ATen IR编写自定义图优化Pass。 |
| [AOTInductor](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_aot_inductor.html) | 将导出图提前编译为共享库与Kernel并打包为`.pt2`部署包，适用于离线预编译部署、轻量化运行环境和固定版本归档场景；当前TorchNPU不支持该功能。 |
