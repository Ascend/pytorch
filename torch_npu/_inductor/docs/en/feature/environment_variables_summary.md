# Environment Variable List

This manual describes the environment variables that developers can use when working with Inductor-Ascend.
For TorchNPU environment variables, see the [TorchNPU Environment Variable List](../../../../../docs/en/api/environment_variable/env_variable_list.md).
For CANN environment variables, see the [CANN Environment Variable List](https://www.hiascend.com/document/detail/en/canncommercial/850/maintenref/envvar/envref_07_0001.html).

The environment variables and their descriptions are listed by feature category below.

## Catlass

| Environment Variable Name | Description |
| --- | --- |
| CATLASS_EPILOGUE_FUSION | Whether to enable Catlass cv fusion. It is consistent with the community CUTLASS_EPILOGUE_FUSION, and the community environment variable is CUTLASS_EPILOGUE_FUSION. The default value is 0 |
| TORCHINDUCTOR_CATLASS_ENABLED_OPS | The matrix multiplication operator types that Catlass can act on. It is consistent with the community TORCHINDUCTOR_CUTLASS_ENABLED_OPS, and the community environment variable is TORCHINDUCTOR_CUTLASS_ENABLED_OPS. The default value is "mm,addmm,bmm" |
| TORCHINDUCTOR_MAX_AUTOTUNE | Enable the max autotune function. This environment variable is consistent with the community, and the default value is 0 |
| TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS | Specify the backends that max autotune can try. This environment variable is consistent with the community. To try the Catlass backend, configure "CATLASS" in this environment variable. The default value is "ATEN,TRITON,CPP" |
| TORCHINDUCTOR_NPU_CATLASS_DIR | Specify the path of the CATLASS library. If it is not set, the default is `third_party/catlass` in the parent directory of the `torch` installation directory. |
| TORCHINDUCTOR_PROFILE_WITH_DO_BENCH_USING_PROFILING | This environment variable is consistent with the community. It manages whether profiling is used for autotune during the autotune process. "0" means profiling is not used, "1" means profiling is used. The default value is 0 |

## FXGraph Graph Optimization

| Environment Variable Name | Description |
| --- | --- |
| SHUT_DOWN_FX_PASS_LIST | Disable the specified passes by name. The default is empty, which uses the registration configuration determined by the current device and each enable switch. |
| TORCHINDUCTOR_ENABLE_FUSED_MATMUL_RELU | Control the switch of fused_matmul_relu_pass, which fuses graph forms such as relu(addmm) into npu_fused_matmul, so that relu is no longer issued as an independent pointwise kernel. The default is not set, which is equivalent to disabling it |
| TORCHINDUCTOR_ENABLE_GRAD_MATMUL_TRANSPOSE_OPT | Control the switch of grad_matmul_transpose_opt_pass, which rewrites permute(mm(lhs,rhs),[1,0]) on the backward output to mm(rhs.T,lhs.T), eliminating an additional transpose movement on the mm result. The default is not set, which is equivalent to disabling it |

## Computation Graph Multi-stream Parallelism

| Environment Variable Name | Description |
| --- | --- |
| ENABLE_PARALLEL_SCHEDULER | Whether to enable the computation graph multi-stream parallel scheduling policy. The default is False, which means the policy is not enabled. Setting it to True enables the computation graph multi-stream parallel scheduling policy |

## Discrete Memory Access

| Environment Variable Name | Description |
| --- | --- |
| USE_STORE_IN_CAT | Control the behavior of Inductor for cat fusion. The default is currently False |

## Dynamic Shapes

| Environment Variable Name | Description |
| --- | --- |
| INDUCTOR_ASCEND_SYMBOLIC_GROUP_AUTOTUNE | Control whether to enable grouped autotune for dynamic shapes. After it is enabled, runtime shapes are divided into different groups by shape characteristics, and each group performs one autotune using a representative shape. The default value is 0 |
| INDUCTOR_ASCEND_SYMBOLIC_GROUP_TEMPLATES | Configure the list of template types that participate in dynamic shape grouped autotune. Multiple templates are separated by commas. The default value is "pointwise,reduction,persistent_reduction" |
| INDUCTOR_ASCEND_SYMBOLIC_GROUP_MAX_BENCHMARK_MEMORY_RATIO | Control the upper limit of the ratio for the grouped benchmark memory usage budget in dynamic shape grouped autotune. The budget is the total NPU memory multiplied by this ratio. When the estimated memory exceeds the budget, it automatically falls back to the normal autotune process. The value range is (0.0, 1.0], and the default value is 0.25. Invalid values are handled as the default value |

## Automatic Tiling Optimization

| Environment Variable Name | Description |
| --- | --- |
| FASTAUTOTUNE | Control whether to use fast autotune. The default value is 0 |
| INDUCTOR_ASCEND_AGGRESSIVE_AUTOTUNE | Control whether to enable the batch profiler. The default value is 0 |
| TORCHINDUCTOR_COMPILE_THREADS | The number of multi-process compilation processes. It is consistent with the community, and the default value is 32 |
| TORCHNPU_PRECOMPILE_THREADS | Set the number of precompilation threads. If it is not set, the default value is `max(os.cpu_count() // max(compile_threads, 2), 32)`, where `compile_threads` is the number of Inductor compilation processes. |

## Core Partitioning/Core Limiting

| Environment Variable Name | Description |
| --- | --- |
| NPU_DEVICE_LIMIT | Control the maximum number of Cube and Vector cores that can be used. The default value is all Cube and Vector cores |

## CostModel

| Environment Variable Name | Description |
| --- | --- |
| INDUCTOR_ASCEND_ENABLE_COSTMODEL | Control whether to enable CostModel pre-filtering. The default value is 0 |
| INDUCTOR_ASCEND_COSTMODEL_RATIO | Control the ratio of configs retained after CostModel pre-filtering. The default value is 0.25 |

## FlexAttention

| Environment Variable Name | Description |
| --- | --- |
| TORCHINDUCTOR_ASCEND_FLEX_ATTENTION_BWD_DKDV_TASKLIST | Whether to allow the scheduling of the backward dK/dV task list. The default value is 1 |

## Others

| Environment Variable Name | Description |
| --- | --- |
| INDUCTOR_ASCEND_CHECK_ACCURACY | Enable the Triton backend accuracy comparison tool and dump single-operator use cases. When it is enabled, the INDUCTOR_ASCEND_DUMP_FX_GRAPH function is automatically enabled. The default value is empty |
| INDUCTOR_ASCEND_DUMP_FX_GRAPH | Dump executable single-operator use cases for debugging and troubleshooting. When INDUCTOR_ASCEND_CHECK_ACCURACY is enabled, this function is automatically enabled. The default value is empty |
| INDUCTOR_ASCEND_LOG_LEVEL | Set the Inductor-Ascend log level to control the verbosity of log output. The default value is WARNING |
| TORCHINDUCTOR_NDDMA | Enable the Triton-Ascend load in-line transpose capability. There is no theoretical performance difference across the Atlas A2 products and Atlas A3 products generations. For the Ascend 950PR&950DT products generation, the underlying nddma feature is used for transpose acceleration, which provides a significant transpose performance gain |
| ENABLE_INPLACE_BUFFERS | Control whether the input/output parameters reuse the address space when Inductor-Ascend generates Triton Kernels. When it is not set or is set to 1, true, or yes, the address space is reused (default). When it is set to 0, false, no, and so on, the address space is not reused, which facilitates multi-buffer pipeline overlap |
| TORCHINDUCTOR_NPU_FAST_LAUNCH | Control whether to enable Planned Fast Launch, which reduces the fixed Host-side overhead of issuing NPU Triton fused Kernels by the Python Wrapper generated by torch.compile during steady-state running. It is disabled by default |
