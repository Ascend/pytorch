# CostModel Feature Introduction

This document introduces the CostModel feature. During the precompile stage of the Triton backend, Inductor-Ascend performs static performance prediction for candidate configs and prioritizes them for the compilation and profiling process to reduce first compilation overhead. It applies to fused-operator compilation scenarios where automatic Tiling produces a large number of candidate configs.

## Overview

For Ascend 950PR&950DT products plus PyTorch v2.13.0, Inductor-Ascend provides CostModel prefiltering capability during the precompile stage of the Triton backend. This capability performs static performance prediction for candidate configs through the Triton-Ascend CostModel backend and prioritizes configs with shorter predicted latency for the subsequent compilation and measured profiling process, which reduces first compilation overhead when there are many candidate configs.

CostModel applies to fused operators for which automatic Tiling produces a large number of candidate configs. It does not change the operator computation semantics, and it does not directly determine the Kernel used at final runtime. The final available configs still undergo precompile validation, and the subsequent autotune process continues to make selections based on actual compilation and profiling results.

## Key Concepts

### Config

A Config is a candidate compilation configuration of a Triton Kernel. It typically contains parameters such as the Block size, the number of stages, and the number of Warps, which affect code generation and runtime performance. Inductor-Ascend generates multiple candidate configs for the same fused operator and selects the configs that are available and have better performance during the precompile and autotune stages.

### TTIR

TTIR is the intermediate representation of a Triton Kernel during compilation. CostModel generates the corresponding TTIR for each config and combines it with runtime scalar parameters to perform static simulation and predict the latency of that config.

### Arg Bindings

Arg Bindings are used to pass the actual values of scalar parameters in TTIR to CostModel, for example `arg3=98432,pid_x=0`. When TTIR contains `tt.get_num_programs x`, `num_programs_x` is also added. This information improves the ability of CostModel to resolve expressions related to dynamic shape and runtime parameters.

## Benefits

- Reduces the number of configs that precompile and autotune need to process, lowering first compilation time.
- Sorts candidate configs by CostModel predicted latency so that configs more likely to have high performance enter the subsequent process first.
- Uses the configs filtered out by CostModel for fallback compilation when all configs selected by CostModel fail to compile, avoiding a scenario with no available config caused by an overly narrow prefilter.
- Reduces duplicate TTIR prediction overhead through the Triton-Ascend CostModel cache.

## Principles

After CostModel is enabled, the Triton backend of Inductor-Ascend performs the following process before precompile:

1. Generates TTIR for the candidate configs of the current kernel one by one.
2. Resolves the Arg Bindings required by CostModel from runtime inputs and grid information.
3. Calls the `costmodel_bench` single-item interface provided by Triton-Ascend one by one to obtain two-tuple results composed of a config and its predicted latency, and aggregates them on the Inductor side.
4. Filters out configs whose predicted latency is infinite, and sorts them by predicted latency from small to large.
5. Keeps the top-ranked configs according to `INDUCTOR_ASCEND_COSTMODEL_RATIO` and replaces the original config set to enter precompile.
6. Records the configs that were not selected as fallback configs. If the configs selected by CostModel do not produce valid compilation results, the fallback configs are used to run precompile again.

The CostModel prediction process is completed by the Triton-Ascend runtime.

## Usage

Enable CostModel through the environment variable:

```shell
export INDUCTOR_ASCEND_ENABLE_COSTMODEL=1
```

Adjust the prefilter ratio as needed:

```shell
export INDUCTOR_ASCEND_COSTMODEL_RATIO=0.25
```

After configuration, use `torch.compile` normally to enter the CostModel path:

```python
# Use torch.compile to compile the sample operator and trigger the CostModel prefilter path of Inductor-Ascend
import torch
import torch_npu

# backend="inductor" means using the Inductor backend; on NPU it is taken over by Inductor-Ascend, entering the CostModel prefilter process
@torch.compile(backend="inductor")
def fn(x, y):
    return x + y

# device="npu" means creating the input tensor on the NPU device; the expected output is the sum of two 1024-dimensional NPU tensors, and the CostModel filtering process is visible in the compilation logs
out = fn(torch.randn(1024, device="npu"), torch.randn(1024, device="npu"))
```

## Usage Constraints

- CostModel performs prefiltering only when `INDUCTOR_ASCEND_ENABLE_COSTMODEL=1`, the number of candidate configs is greater than 1, and `INDUCTOR_ASCEND_COSTMODEL_RATIO` is within (0, 1).
- CostModel depends on the backend capability in the Triton-Ascend package. If the backend is unavailable or the call fails, CostModel prefiltering is skipped and the original config set is used.
- The CostModel prediction result is a static estimate and is not equivalent to real profiling latency. The final performance selection still follows the actual compilation and profiling process.
- Arg Bindings depend on runtime input values and grid information. Scalar parameters that cannot be resolved may cause the prediction of the corresponding config to fail, and that config is treated as having no valid prediction result.
- The cache hit conditions of CostModel include the TTIR content and the parameters passed to CostModel. A new cache entry is generated after a kernel or config changes.
