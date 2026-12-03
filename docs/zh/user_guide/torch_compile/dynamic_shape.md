# 动态shape

## 简介

默认情况下，`torch.compile()`会将输入张量的尺寸视为固定常量，一旦输入尺寸发生变化就会触发重编译。动态shape正是为解决这一问题而设计的编译能力：编译器用动态符号代替固定的维度数值，并记录这些符号需满足的运行约束（Guard），使同一份编译结果能够覆盖多种输入尺寸，避免频繁重编译。

在`torch.compile()`中，可通过`dynamic`参数（取值`None`、`True`或`False`）控制整体策略，也可结合专用接口与进阶能力做精细控制，整体分为四类方式：

- **自动动态（默认，`dynamic=None`）**：无需修改代码，编译器检测到某维度尺寸反复变化时，自动将该维度符号化。
- **用户标注（推荐）**：通过`torch._dynamo.mark_dynamic`、`dynamic_shapes`等接口或参数输入精确指定可变维度及约束范围。
- **强制动态（`dynamic=True`）**：强制将所有输入维度按动态符号编译，仅建议测试时使用。
- **进阶选项**：提供跨运行复用动态化决策、多卡协同决策等面向复杂场景的高阶控制能力。

TorchNPU完整支持PyTorch的动态shape能力。使用时先导入`torch_npu`完成NPU后端注册，再将模型与张量迁移至NPU设备，其余用户标注方式与配置接口均与原生PyTorch一致。

## 使用场景

- **输入尺寸经常变化**：如训练时Batch Size波动、推理时序列长度不固定，希望避免每次输入尺寸变化都触发重编译。
- **需要精确控制动态维度**：明确知道哪些维度会变化、哪些维度固定不变，希望只对必要维度做符号化以减少开销。
- **维度大小由运行时数据决定**：张量尺寸依赖运行时计算结果，无法在编译前确定具体数值。
- **多卡输入尺寸不一致**：分布式场景下各Rank收到的输入尺寸不同，需要所有Rank达成一致的动态化编译决策。
- **排查或优化频繁重编译**：需要定位某些维度为何未能符号化，或将已有的动态化决策持久化复用。

## 使用指导

下表汇总常用的控制方法及其TorchNPU适配情况，各接口的完整用法请参考对应的社区文档。

<table>
  <thead>
    <tr>
      <th colspan="2">控制方式</th>
      <th>简介</th>
      <th>特殊说明</th>
      <th>社区文档</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td colspan="2">自动动态</td>
      <td>默认开启。输入尺寸变化触发重编译时，编译器会尝试把变化的维度转为动态符号；后续输入满足已有Guard时可复用编译结果，无需修改业务代码。</td>
      <td>与社区一致。</td>
      <td><a href="https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_dynamic_shapes.html#enabling-dynamic-behavior">Enabling Dynamic Behavior</a></td>
    </tr>
    <tr>
      <td rowspan="6">用户标注（推荐使用）</td>
      <td><code>dynamic_shapes</code>参数</td>
      <td>在编译入口按输入结构集中声明各张量维度的动态性与取值范围约束，无需在张量上逐个调用标注接口。</td>
      <td>与社区一致。</td>
      <td><a href="https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_dynamic_shapes.html">Dynamic Shapes</a></td>
    </tr>
    <tr>
      <td><code>torch._dynamo.mark_dynamic</code></td>
      <td>将指定张量的某一维标记为动态。未标注的维度仍按当前编译策略处理。</td>
      <td>与社区一致，支持通过<code>min</code>、<code>max</code>指定该维度的取值范围。</td>
      <td rowspan="5"><a href="https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/dynamic_shapes_advanced_control_options.html">Advanced Control Options</a></td>
    </tr>
    <tr>
      <td><code>torch._dynamo.decorators.mark_unbacked</code></td>
      <td>将维度标记为无具体参考值的unbacked符号，常配合<code>torch._check</code>声明运行时约束。</td>
      <td>与社区一致。</td>
    </tr>
    <tr>
      <td><code>torch._dynamo.maybe_mark_dynamic</code></td>
      <td>尝试将维度标记为动态但不强制；即使该维度最终被特化为静态常量也不会报错。</td>
      <td>与社区一致。</td>
    </tr>
    <tr>
      <td>Dynamic Source List与Static Source List</td>
      <td>按变量来源（Source）名称批量指定哪些维度保持动态或静态。</td>
      <td>与社区一致。</td>
    </tr>
    <tr>
      <td><code>torch.compiler.set_stance("eager_then_compile")</code></td>
      <td>首次调用先以Eager模式执行，待后续调用时结合前两次真实输入尺寸直接推断动态性，避免首次浪费一次静态编译。</td>
      <td>与社区一致。</td>
    </tr>
    <tr>
      <td colspan="2">强制动态（<code>dynamic=True</code>，不推荐，仅测试）</td>
      <td>首次编译即强制按动态模式处理，尽量将所有输入维度符号化。</td>
      <td>与社区一致；生成的动态符号与Guard数量偏多，仅建议测试时使用。</td>
      <td><a href="https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_dynamic_shapes.html">Dynamic Shapes</a></td>
    </tr>
    <tr>
      <td rowspan="2">进阶选项</td>
      <td>PGO</td>
      <td>将自动动态的决策持久化保存，后续运行直接复用，减少重复探测。</td>
      <td>环境变量与使用方式与社区一致。</td>
      <td><a href="https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/dynamic_shapes_advanced_control_options.html#profile-guided-optimization-pgo">PGO</a></td>
    </tr>
    <tr>
      <td>编译器集合通信</td>
      <td>在多卡（多Rank）间同步各卡观察到的输入尺寸，确保所有Rank对动态化做出一致判断。</td>
      <td>与社区一致，通过HCCL完成集合通信；使用前提见<a href="#使用样例">使用样例</a>中的集合通信说明。</td>
      <td><a href="https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/dynamic_shapes_advanced_control_options.html#compiler-collective">Compiler Collective</a></td>
    </tr>
  </tbody>
</table>

选型时可按“尺寸来源与约束条件”直接对应：

- **仅输入尺寸会变化，无额外约束**：不设置`dynamic`，直接交给默认的自动动态处理。
- **明确知道哪一维会变化**：使用`mark_dynamic`逐项标注，或在编译入口通过`dynamic_shapes`集中声明，其余维度按当前编译策略处理。
- **尺寸由运行时数据决定，或需兼容0/1尺寸**：使用`mark_unbacked`并搭配`torch._check`显式声明约束。
- **多卡需要统一的动态化决策**：开启编译器集合通信并配合HCCL后端。
- **开启动态shape后重编译依然偏多**：先通过PGO复用历史决策，或用Static Source List固定非必要的动态维度，再按“调试与验证”章节继续排查。

## 使用样例

社区示例通常基于CUDA编写。迁移到TorchNPU时，只需导入`torch_npu`并将设备改为NPU，其余用户标注写法完全一致。

**用户标注（`mark_dynamic`）：**

以下示例仅将第0维标记为动态，第1维保持静态，便于观察局部符号化的效果：

```python
import torch
import torch_npu  # 注册 NPU 后端


def fn(x):
    return x.sum(dim=1)


x = torch.randn(4, 8, device="npu:0")
# 仅将第 0 维标记为动态，第 1 维仍按静态处理
torch._dynamo.mark_dynamic(x, 0)
compiled = torch.compile(fn, backend="inductor")
print(compiled(x))
```

**多卡协同决策（编译器集合通信）：**

多卡场景下除开启编译器集合通信外，还需使用**HCCL**（替换社区示例中的NCCL）初始化进程组，并确保所有Rank执行相同次数与顺序的编译：

```python
# compiler_collective.py
import datetime
import os

import torch
import torch.distributed as dist
import torch_npu  # 注册 NPU 后端

rank = int(os.environ["RANK"])
local_rank = int(os.environ["LOCAL_RANK"])
world_size = 2
torch.npu.set_device(local_rank)

# 1. 使用 HCCL 初始化两个 Rank 的进程组
dist.init_process_group(
    backend="hccl",
    rank=rank,
    world_size=world_size,
    timeout=datetime.timedelta(seconds=90),
)


def fn(x, y):
    # 2. 显式读取形状，让编译器观察各 Rank 的输入尺寸
    _ = x.shape, y.shape
    return x.sum() + y.sum()


# 3. 所有 Rank 同时进入编译，并开启编译器集合通信
with torch._dynamo.config.patch(enable_compiler_collectives=True):
    compiled = torch.compile(fn, backend="inductor")
    sizes = (4, 4) if rank == 0 else (3, 4)
    for size in sizes:
        x = torch.arange(size, dtype=torch.float32, device=f"npu:{local_rank}")
        y = x.clone()
        result = compiled(x, y)
        expected = torch.tensor(size * (size - 1), dtype=torch.float32, device=result.device)
        torch.testing.assert_close(result, expected)

# 4. 所有 Rank 必须执行相同数量和顺序的编译及集合通信后再退出
dist.destroy_process_group()
```

保存后在容器内启动（需确保两个Rank均可见NPU且主机名可解析）：

```bash
torchrun --standalone --nproc_per_node=2 compiler_collective.py
```

示例中两个Rank的输入尺寸不同，开启编译器集合通信后会在编译期交换尺寸信息，使双卡得出一致的动态化结论。使用时所有Rank必须同时进入编译，控制流不能出现仅部分Rank进入的分支，容器内主机名必须可正常解析，否则集合通信会挂起直至超时。

**空张量与unbacked动态维度（`mark_unbacked`）：**

以下示例用`mark_unbacked`标注可变的第0维，再用`torch._check`声明本例的长度约束。运行空张量用例需要Triton-Ascend 3.6.0及以上版本。

```python
import torch
import torch_npu  # 注册 NPU 后端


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

# 长度 10 违反 torch._check 约束，按预期抛出运行时断言错误
bad_x = torch.arange(1, 11, dtype=torch.float32, device=device)
compiled(bad_x, bad_x / 2)
```

示例运行时，循环中`n`取`5`、`0`、`1`的三次调用会复用同一份编译结果并通过精度校验（`n=0`时可能打印跳过空Grid内核下发的警告提示，属于正常现象）；执行至末尾`compiled(bad_x, bad_x / 2)`位置时，因输入长度`10`违反了`fn`中声明的`torch._check(x.shape[0] < 10)`约束，本例预期在该处抛出`torch._dynamo.exc.TorchRuntimeError`（内含`RuntimeError: Expected cond to be True, but got False`），并可能伴随底层异常退出日志。该报错为预期结果，说明`mark_unbacked`已正常兼容空张量与`0`/`1`尺寸，且`torch._check`运行时约束已生效。

## 调试与验证

排查动态shape问题主要依赖环境变量`TORCH_LOGS`。开启`dynamic`日志项后，编译器会打印符号创建（`create_symbol`）与Guard添加（`[guard added]`）等关键事件。启动脚本前设置该环境变量即可：

```bash
TORCH_LOGS=dynamic python your_script.py
```

也可以先`import logging`，再调用`torch._logging.set_logs(dynamic=logging.INFO)`开启动态shape日志，效果与`TORCH_LOGS=dynamic`一致。完整的日志项说明与用法请参考社区文档[Debugging with tlparse and TORCH_LOGS=dynamic](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/dynamic_shapes_debugging_tlparse_torch_logs.html)。

NPU日志与社区日志的字段含义完全一致，仅行首格式有所简化：省略了时间戳、进程号和源码路径，直接以`[编译序号]`开头（如`[0/0] create_symbol ...`）。排查时按`[x/y]`将同一次编译的事件归组查看即可。

验证效果时重点关注两点：一是目标维度在日志中是否输出了`create_symbol`事件（确认已成功符号化）；二是输入尺寸变化后是否未产生新的编译序号（确认Guard足够宽松且复用了编译结果）。多卡场景还需确认各Rank的编译与集合通信次数、顺序保持一致。

## 约束说明

下表汇总本章节涉及的版本与环境限制，正文不再重复给出。

| 能力 | 版本或环境要求 |
| -- | -- |
| `dynamic_shapes`参数 | PyTorch 2.15及以上 |
| Static Source List | PyTorch 2.15及以上 |
| `mark_unbacked`输入长度为0的空张量 | Triton-Ascend 3.6.0及以上 |

## 参考文档

下表列出的是动态shape整体概念与机制的社区主要文档，可配合本章节内容对照阅读；文档涉及的具体接口，其相关细节已在“使用指导”的对应条目中给出。

| 主题 | 说明 | 社区文档 |
| -- | -- | -- |
| Dynamic Shapes主文档 | 动态shape的用途、开启方式与整体流程 | [PyTorch Dynamic Shapes](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_dynamic_shapes.html) |
| 核心概念 | 符号化、Guard、编译结果复用与重编译的底层机制 | [Dynamic Shapes Core Concepts](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/dynamic_shapes_core_concepts.html) |
| 进阶原理 | Guard、动态性与特化（Specialization）的进阶解析 | [Beyond the Basics](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/dynamic_shapes_beyond_the_basics.html) |
| 0/1特化问题 | 解析维度长度为0或1时为何会触发特化 | [The Zero-One Specialization Problem](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/dynamic_shapes_zero_one_specialization.html) |
| Backed与Unbacked SymInt | 两类符号整数的区别、来源及适用范围 | [Backed vs Unbacked Symints](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/dynamic_shapes_backed_unbacked.html) |
| 进阶控制选项 | 用户标注、Source List、PGO等配置方法 | [Advanced Control Options](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/dynamic_shapes_advanced_control_options.html) |
| 调试与排障 | 日志、tlparse与常见错误排查 | [Troubleshooting Dynamic Shapes](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/dynamic_shapes_troubleshooting.html) |
