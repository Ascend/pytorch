# Inductor

## 简介

Inductor是`torch.compile()`的默认后端编译器，通过“Dynamo前端图捕获 + Inductor后端优化 + 高性能算子生成”的协同方式，在不改变模型逻辑的前提下自动进行算子融合和代码生成，显著提升训练或推理的吞吐量。

Inductor后端支持三种算子编译器，可根据场景选择：

| 编译器 | 模式 | 开启方法 | 说明 |
| - | - | - | - |
| Triton | 默认模式 |`torch.compile(backend="inductor")`| 基于Triton生成融合算子，是Inductor后端的默认选择，适用于大多数场景。详细介绍参见[Triton-Ascend 官方仓库](https://gitcode.com/Ascend/triton-ascend)。|
| DVM | DVM模式 |`torch.compile(backend="inductor", options={"npu_backend": "dvm"})` | 基于DVM生成融合算子。详细介绍参见[DVM 官方仓库](https://gitcode.com/mindspore/dvm/tree/master)。|
| Ascend C | Ascend C模式 |`torch.compile(backend="inductor", options={"npu_backend": "ascendc"})` | 基于Ascend C生成融合算子。详细介绍参见[Autofuse 官方仓库](https://gitcode.com/cann/graph-autofusion/blob/master/autofuse/README.md)。|

> [!NOTICE]
>
> - 源码编译TorchNPU时，系统会默认安装配套版本的Triton-Ascend。如需了解更多Triton-Ascend信息，具体请参考[Triton-Ascend](https://triton-ascend.readthedocs.io/zh-cn/latest/)。<br>
> - 在import torch前，也可通过TORCHINDUCTOR_NPU_BACKEND环境变量选择编译器模式，具体可参见[TORCHINDUCTOR_NPU_BACKEND](../../../api/environment_variable/inductor/TORCHINDUCTOR_NPU_BACKEND.md)。

## 编译器

### Triton（默认模式）

Triton是Inductor的默认算子编译器，在保留torch.compile动态图捕获 + 静态图优化 + 高效代码生成核心逻辑的基础上，借助Triton的自动Tiling和融合算子生成能力，显著减少开发者手动设计Tiling、管理内存等工作量，通过减少内存访问次数来提升性能。

Triton编译器包含如下核心组件：

| 组件 | 定位 | 作用 |
| - | - | - |
| Inductor-Triton | 核心编译器（融合算子生成器） | 基于Triton-Ascend自动生成高性能融合算子，通过算子融合、数据类型优化、计算图化简等策略，兼顾编译灵活性与优化深度。 |
| Triton CodeGen | 代码生成器（硬件感知代码生成器） | 接收优化后的计算图，针对目标硬件（NPU）生成专属的高性能底层代码，自动完成Tiling和共享内存管理。 |

#### 使用样例

```python
import os
os.environ['TORCHINDUCTOR_NPU_BACKEND'] = 'default'

import torch
import torch_npu
from torch._inductor.utils import run_and_get_code

# 定义模型
def op_calc(x, y):
    return x * y

x = torch.randn((3,), requires_grad=False, dtype=torch.float32, device="npu")
y = torch.randn((3,), requires_grad=False, dtype=torch.float32, device="npu")
std_out = op_calc(x, y)

compile_func = torch.compile(op_calc, backend="inductor")
compile_out, codes = run_and_get_code(compile_func, x, y)
print(codes[0])
```

#### 输出Triton融合算子

Triton编译后会在内部生成融合算子代码，通过`codes[0]`可以进行查看：

```python
def call(args):
    arg0_1, arg1_1 = args
    args.clear()
    with torch.npu.utils.device(0):
        torch.npu.set_device(0)
        buf0 = empty_strided((3, ), (1, ), device='npu', dtype=torch.float32)
        # Topologically Sorted Source Nodes: [mul], Original ATen: [aten.mul]
        stream0 = get_raw_stream(0)
        triton_poi_fused_mul_0.run(arg0_1, arg1_1, buf0, 3, stream=stream0)
        del arg0_1
        del arg1_1
    return (buf0, )
```

其中`triton_poi_fused_mul_0`是Triton编译生成的核心执行接口，用于在指定NPU设备和计算流上执行融合算子计算。

### DVM

DVM（Device Virtual Machine）是 Inductor 面向昇腾 NPU 的算子编译器，支持微秒级运行时编译。对于批大小或序列长度可变的模型，DVM 可按运行时的实际张量形状选择计算分块，为融合算子生成相应的字节码。详见 [DVM 项目介绍](https://gitcode.com/mindspore/dvm/blob/master/README.zh.md)。

调用 `torch.compile` 时，将 `npu_backend` 选项设为 `"dvm"` 即可启用 DVM 模式。

| 组件 | 定位 | 作用 |
| - | - | - |
| Inductor 的 DVM 后端 | 融合算子生成 | 将子图中满足融合条件的逐元素运算、广播和归约编译到同一个内核。例如，`x * y + z` 的乘法和加法可在一次 NPU 内核调用中完成。 |
| DVM 编译器 | 主机侧代码生成 | 对动态形状，按运行时的输入尺寸和片上缓冲区容量选择分块（Tiling）并生成字节码。对静态形状，同一算子的后续调用可复用字节码。 |
| DVM 虚拟机 | NPU 侧执行 | 复用预编译的设备代码执行不同融合算子的字节码。中间结果可保留在片上缓冲区，减少对全局内存的读写。 |

#### 使用样例

```python
import torch
import torch_npu
from torch._inductor.utils import run_and_get_code

# 定义模型
def op_calc(x, y):
    return x * y

x = torch.randn((3,), requires_grad=False, dtype=torch.float32, device="npu")
y = torch.randn((3,), requires_grad=False, dtype=torch.float32, device="npu")

# 编译执行
compile_func = torch.compile(op_calc, backend="inductor", options={"npu_backend": "dvm"})
compile_out, codes = run_and_get_code(compile_func, x, y)
print(codes[0])
```

#### 输出DVM融合算子

上例打印的 `codes[0]` 包含逐元素乘法对应的 DVM 算子定义。

```python
@dvm.kernel(ktype='vector', dyn_shape=False)
def dvm_fused_mul_0_build(k):
    arg0_1 = k.load([3], dvm.float32)
    arg1_1 = k.load([3], dvm.float32)
    mul = k.mul(arg0_1, arg1_1)
    k.store(mul, dvm.float32)
    k.set_kernel_info(
        'dvm_fused_mul',  # kernel_name
        'dvm_fused_mul_0',  # kernel_fullname
    )

dvm_fused_mul_0 = dvm_fused_mul_0_build
```

生成的代码分配输出张量，并在当前 NPU 流上调用该算子。

```python
buf0 = empty_strided_npu((3, ), (1, ), torch.float32)
stream0 = get_raw_stream(0)
dvm_fused_mul_0.run(arg0_1, arg1_1, buf0, stream=stream0)
```

### Ascend C

Ascend C是Inductor的可选算子编译器，基于Ascend C生成融合算子。

#### 使用样例

```python
import os
os.environ['TORCHINDUCTOR_NPU_BACKEND'] = 'ascendc'

import torch
import torch_npu
from torch._inductor.utils import run_and_get_code
import torch_npu._inductor

# 定义模型
def op_calc(x, y):
    return x * y

x = torch.randn((3,), requires_grad=False, dtype=torch.float32, device="npu")
y = torch.randn((3,), requires_grad=False, dtype=torch.float32, device="npu")
std_out = op_calc(x, y)

compile_func = torch.compile(op_calc, options={"npu_backend": "ascendc"})
compile_out, codes = run_and_get_code(compile_func, x, y)
print(codes[0])
```

#### 输出Ascend C融合算子

Ascend C编译后会在内部生成融合算子代码，通过`codes[0]`可以进行查看：

```python
def call(self, args):
    arg0_1, arg1_1 = args
    args.clear()
    # Topologically Sorted Source Nodes: [mul], Original ATen: [aten.mul]
    # Source node to ATen node mapping:
    #   mul => mul
    # Graph fragment:
    #   %arg0_1 : Tensor "f32[3][1]npu:0" = PlaceHolder[target=arg0_1]
    #   %arg1_1 : Tensor "f32[3][1]npu:0" = PlaceHolder[target=arg1_1]
    #   %mul : Tensor "f32[3][1]npu:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg0_1, %arg1_1), kwargs = {})
    #   return %mul
    buf0 = empty_strided((3, ), (1, ), device='npu', dtype=torch.float32)
    from torch_npu._inductor.ascendc.common.fused_layout_check import check_fused_layout
    _enable_layout_check = os.getenv("TORCH_COMPILE_DEBUG", "0") == "1" or os.getenv("TORCHINDUCTOR_NPU_EXT_LAYOUT_CHECK", "0") == "1"
    if _enable_layout_check:
        kernel_name='autofused_mul_da488cd9dfe43526f023de214ab2ff6a'
        check_fused_layout(kernel_name, 'arg0_1', arg0_1, (3,), (1,), torch.float32, 'npu')
        check_fused_layout(kernel_name, 'arg1_1', arg1_1, (3,), (1,), torch.float32, 'npu')
    autofused_mul_da488cd9dfe43526f023de214ab2ff6a(arg0_1, arg1_1, buf0)
    del arg0_1
    del arg1_1
    return (buf0, )
```

其中`autofused_mul_da488cd9dfe43526f023de214ab2ff6a`是Ascend C编译生成的核心执行接口，用于在指定NPU设备和计算流上执行融合算子计算。

## 编译模式

`mode="reduce-overhead"` 是降低开销的优化策略，核心对应**NPUGraph Tree**的逻辑：

- **动态形状路由**：管理多个有关联的NPUGraphs，让NPUGraph的优化收益能覆盖动态形状场景，而非仅局限于固定形状。
- **子图内存优化**：优化分段图场景（图中断后分段执行）中各子图的内存使用。
- **工作原理**：在多次不同形状的输入下，Tree会缓存多个捕获的图版本，根据输入形状自动路由到最匹配的子图进行重放。

更多详情可参见[CUDAGraph Trees](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_cudagraph_trees.html)。

NPUGraph Tree逻辑启用示例：

```python
compiled_model = torch.compile(
    model,
    backend="inductor",
    mode="reduce-overhead"  # 启用NPUGraph Tree逻辑
)
```

## 编译选项

Inductor支持的编译选项（`options`参数）：

| 选项 | 说明 |
| - | - |
| `triton.cudagraphs` | Triton相关配置 |
| `trace.enabled` | 跟踪开关 |
| `enable_shape_handling` | 形状处理配置 |
| `npu_backend` | 指定算子编译器（`"dvm"`或`"ascendc"`，默认Triton） |

## 约束说明

- 优化器（optimizer）通常不入图，优化器的 `step()` 包含Python侧动态逻辑（如学习率调度、梯度累积、自适应更新规则），难以被静态图捕获。
- `torch.compile(backend="inductor")` 支持动态形状，但会触发重新编译（增加开销），建议尽量固定形状。
