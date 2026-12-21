# TORCH\_NPU\_FALLBACK\_CPU\_DISABLE

## 功能描述

通过此环境变量可控制TorchNPU已纳管的隐式CPU fallback路径是否允许执行。当NPU侧没有对应算子实现，或者算子的已纳管CPU fallback路径需要在CPU上完成主要数值计算时，可通过该环境变量选择保持兼容执行或直接报错。

- 配置为“0”时，允许CPU fallback。未配置该环境变量时默认按“0”处理，以保持现有兼容行为。CPU fallback路径可将输入从NPU复制到CPU完成计算，再将结果复制回NPU；已配置告警的路径会打印fallback告警。
- 配置为“1”时，禁止CPU fallback。算子在进入CPU主要计算前直接报错，错误信息中会包含算子名称和`TORCH_NPU_FALLBACK_CPU_DISABLE=1`，且不会打印“即将fallback到CPU”的告警。

该环境变量由TorchNPU提供，PyTorch没有直接对应的环境变量。

## 配置示例

禁止已纳管算子的CPU fallback：

```bash
export TORCH_NPU_FALLBACK_CPU_DISABLE=1
```

允许已纳管算子的CPU fallback：

```bash
export TORCH_NPU_FALLBACK_CPU_DISABLE=0
```

## 使用约束

- 该环境变量仅支持配置为“0”或“1”，默认值为“0”。
- 必须在启动Python进程前配置该环境变量。TorchNPU在进程内首次读取后会缓存配置值，运行过程中修改`os.environ`不会改变当前进程的行为；如需切换配置，请启动新的Python进程。
- 该环境变量只控制TorchNPU已纳管的CPU fallback路径，包括未注册NPU算子实现时命中的Dispatcher fallback，以及已接入门控的显式注册的CPU算子实现。ACL Op/aclops路径、AclNN兼容路径、控制类CPU计算、Host staging、Host权重预处理、用户显式调用`.cpu()`或显式创建CPU Tensor等场景不属于该环境变量的控制范围。
- 该环境变量不会改变算子注册关系，也不会为算子增加NPU实现。配置为“1”后，缺少NPU实现且命中已纳管CPU fallback路径的算子将直接报错，可能影响现有模型的兼容性；建议在算子支持度检查、性能排查或要求严格NPU执行的场景中使用。

## 支持的型号

<!-- npu="910" id1 -->
- <term>Atlas训练系列产品</term>
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2训练系列产品</term>
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3训练系列产品</term>
<!-- end id3 -->
<!-- npu="910b" id6 -->
- <term>Atlas 800I A2推理服务器</term>
<!-- end id6 -->
<!-- npu="310p" id4 -->
- <term>Atlas推理系列产品</term>
<!-- end id4 -->
<!-- npu="950" id5 -->
- <term>Ascend 950DT系列产品</term>
<!-- end id5 -->
