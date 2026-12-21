# INF\_NAN\_MODE\_ENABLE

## 功能描述

通过此环境变量可控制AI处理器对输入数据为Inf/NaN时的处理方式，即控制AI处理器使用饱和模式还是INF\_NAN模式。默认值为“1”。

- 0：饱和模式，计算出现溢出时（Inf），计算结果会饱和为浮点数极值（±MAX）；出现无法计算的数值时（NaN），计算结果会变为0值。
- 1：INF\_NAN模式，根据定义输出Inf/NaN的计算结果。
<!-- npu="910,310p,310b" id3 -->
针对<term>Atlas训练系列产品</term>/<term>Atlas推理系列产品</term>/<term>Atlas 200I/500 A2推理产品</term>，仅支持饱和模式，该环境变量不生效。
<!-- end id3 -->

<!-- npu="A3,910b" id4 -->
针对<term>Atlas A2训练系列产品</term>/<term>Atlas A3训练系列产品</term>，默认值为“1”（INF\_NAN模式），配置为“0”切换到饱和模式时，还需设置[INF_NAN_MODE_FORCE_DISABLE](INF_NAN_MODE_FORCE_DISABLE.md)为`1`。
<!-- end id4 -->

<!-- npu="950" id5 -->
针对<term>Ascend 950DT系列产品</term>，仅支持INF\_NAN模式，该环境变量不生效。
<!-- end id5 -->

饱和模式：正负Inf分别置为该数据类型的正负最大有限值，NaN置为0。

Inf示例

```python
torch.exp(torch.tensor([12], dtype=torch.float16).npu()) 
# tensor([65504.], device='npu:0', dtype=torch.float16)
```

NaN示例

```python
torch.sqrt(torch.tensor([-1.0], dtype=torch.float16).npu()) 
# tensor([0.], device='npu:0', dtype=torch.float16)
```

INF\_NAN模式：IEEE 754标准模式。

Inf示例

```python
torch.exp(torch.tensor([12], dtype=torch.float16).npu()) 
# tensor([inf], device='npu:0', dtype=torch.float16)
```

NaN示例

```python
torch.sqrt(torch.tensor([-1.0], dtype=torch.float16).npu())
# tensor([nan], device='npu:0', dtype=torch.float16)
```

<!-- npu="A3,910b,910" id7 -->
> [!NOTE]  
>
> <term>Atlas A2训练系列产品</term>/<term>Atlas A3训练系列产品</term>，若需和<term>Atlas训练系列产品</term>精度对齐，可配置为“0”饱和模式。饱和模式在计算过程中会将Inf和NaN转换成对应数据类型的最大值和0值，导致后续运算结果出现差异，非特殊情况不建议配置。<term>Atlas A2训练系列产品</term>/<term>Atlas A3训练系列产品</term>对饱和模式配置进行了拦截，如需强制开启饱和模式，需配置[INF\_NAN\_MODE\_FORCE\_DISABLE](INF_NAN_MODE_FORCE_DISABLE.md)=1。
<!-- end id7 -->

该环境变量由TorchNPU提供，PyTorch没有直接对应的环境变量。

## 配置示例

```bash
export INF_NAN_MODE_ENABLE=1
```

## 使用约束

- 必须在启动Python进程前配置该环境变量，进程运行过程中修改不会生效。
- 仅支持配置为“0”或“1”。

## 支持的型号

<!-- npu="910b" id1 -->
- <term>Atlas A2训练系列产品</term>
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3训练系列产品</term>
<!-- end id2 -->
