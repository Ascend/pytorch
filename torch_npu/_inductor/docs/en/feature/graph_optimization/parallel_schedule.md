# parallel_schedule

This document introduces the computational graph multi-stream parallel scheduling feature. After graph sinking is enabled and Kernel Fusion is completed, the feature computes the parallel capability of the computational graph and dispatches parallelizable subgraphs to multiple streams for parallel execution to accelerate inference. It applies to users who perform model inference with Ascend 950DT products.

## Feature Description

By default, native TorchInductor dispatches kernels serially in the same Stream, so kernels without data dependencies in the graph may also fail to execute in an overlapping manner. For Ascend 950DT products and PyTorch 2.9.0, this feature analyzes the parallel relationships in the computational graph after enabling graph sinking and completing Kernel Fusion, and distributes parallelizable subgraphs to different Streams for execution to improve device utilization.
The concurrent scheduling based on multiple streams is implemented in the Inductor scheduling system by introducing the computation of the computational graph parallel capability after Kernel Fusion is completed. The main functions are as follows:
 
1. Uses a convergence algorithm to analyze the parallel relationships between subgraphs. It groups subgraphs that use the same type of compute unit, and then assigns the parallelizable Cube groups and Vector groups to different Streams for execution to improve compute unit utilization.
 
2. Supports configuring the parallel scheduling policy by service scenario without modifying the underlying execution logic.

![Multi-stream scheduling from fused kernel grouping to dispatch code generation](parallel_schedule.svg)

## Computational Graph Multi-Stream Parallel Scheduling Configuration Sample

### Enabling Computational Graph Multi-Stream Parallel Scheduling

```shell
export ENABLE_PARALLEL_SCHEDULER=True
```

```output

# Verification 1. Observe that the parallel group log is printed in the log:

INFO - cv parallel group len: 3
INFO - Group CUBE (11 nodes): ['op2', 'op3', 'op4', 'op5', 'op6', 'op7', 'op8', 'op9', 'op10', 'op11', 'op12']
INFO - Group VECTOR (3 nodes): ['op25_op26_op27_op28_op29_op30_op31_op32_op33_op34_op35_op36_op37_op38_op39_op40_op41_op42_op43_op44_op45', 'op46_op47_op48_op49_op50_op51_op52_op53_op54_op55_op56_op57_op58_op59_op60_op61_op62_op63_op64_op65_op66', 'op67_op68_op69_op70_op71_op72_op73_op74']
INFO - Group MAIN (14 nodes): ['op0_op1', 'op13', 'op14_op15', 'op16_op17', 'op18_op19', 'op20_op21', 'op22_op23', 'op24', 'op75', 'op76', 'op77', 'op78', 'op79', 'op80']

```

```python
# Verification 2. Check the inductor compilation output: the stream and event definitions appear in the XXX/model__1_inference_3.0/output_code.py file, for example:

def call(args):
    arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1 = args
    args.clear()
    buf1 = empty_strided((128, 6144), (6144, 1), device='npu', dtype=torch.float32)
    buf15 = empty_strided((128, 3072), (3072, 1), device='npu', dtype=torch.float32)
    buf16 = empty_strided((128, 3072), (3072, 1), device='npu', dtype=torch.float32)
    buf17 = empty_strided((128, 3072), (3072, 1), device='npu', dtype=torch.float32)
    buf19 = empty_strided((128, 1536), (1536, 1), device='npu', dtype=torch.float32)
    buf21 = empty_strided((128, 1536), (1536, 1), device='npu', dtype=torch.float32)
    buf23 = empty_strided((128, 1536), (1536, 1), device='npu', dtype=torch.float32)
    import torch_npu
    main_stream = torch_npu.npu.current_stream()
    main_event = torch_npu.npu.Event()
    main_event.record(main_stream)
    stream_group_cube = torch_npu.npu.Stream()
    event_group_cube = torch_npu.npu.Event()
    stream_group_vector = torch_npu.npu.Stream()
    event_group_vector = torch_npu.npu.Event()
    with torch.npu.utils.device(0):
        torch.npu.set_device(0)
        xxx.xxx1(c_void_p(arg1_1.data_ptr()), c_void_p(arg3_1.data_ptr()), c_void_p(arg4_1.data_ptr()), c_void_p(buf1.data_ptr()), 128, 6144, 1000, None, None, c_void_p(main_stream.npu_stream))
        del arg1_1
        del arg3_1
        del arg4_1
        buf2 = empty_strided((128, 6144), (6144, 1), device='npu', dtype=torch.float32)
        buf3 = empty_strided((128, 6144), (6144, 1), device='npu', dtype=torch.float32)
        buf4 = empty_strided((128, 6144), (6144, 1), device='npu', dtype=torch.float32)
        buf5 = empty_strided((128, 6144), (6144, 1), device='npu', dtype=torch.float32)
        buf6 = empty_strided((128, 6144), (6144, 1), device='npu', dtype=torch.float32)
        buf7 = empty_strided((128, 6144), (6144, 1), device='npu', dtype=torch.float32)
        buf8 = empty_strided((128, 6144), (6144, 1), device='npu', dtype=torch.float32)
        buf9 = empty_strided((128, 6144), (6144, 1), device='npu', dtype=torch.float32)
        buf10 = empty_strided((128, 6144), (6144, 1), device='npu', dtype=torch.float32)
        buf11 = empty_strided((128, 6144), (6144, 1), device='npu', dtype=torch.float32)
        buf12 = empty_strided((128, 3072), (3072, 1), device='npu', dtype=torch.float32)
        with torch_npu.npu.stream(stream_group_cube):
            stream_group_cube.wait_event(main_event)
            workspace_0 = empty_strided((14680064, ), (1, ), device='npu', dtype=torch.uint8)
            xxx.xxx1(c_void_p(buf1.data_ptr()), c_void_p(arg5_1.data_ptr()), c_void_p(buf2.data_ptr()), 128, 6144, 6144, None, c_void_p(workspace_0.data_ptr()), c_void_p(stream_group_cube.npu_stream))
            del arg5_1
            buf3 = buf2;     del buf2  # reuse
            # Topologically Sorted Source Nodes: [add, input_4], Original ATen: [aten.addmm, aten.relu]
            xxx3.run(buf3, arg6_1, 128, 6144, stream=stream_group_cube.npu_stream)

```

### Disabling Computational Graph Multi-Stream Parallel Scheduling (Disabled by Default)

```shell
export ENABLE_PARALLEL_SCHEDULER=False
```

```shell

# Verification
# 1. Observe that no parallel group log is printed in the log
# 2. Check the inductor compilation output: the stream and event definitions do not appear in the XXX/model__1_inference_3.0/output_code.py file

```

## Sample of User-Defined Parallel Scheduling Policy Configuration

### Enabling Computational Graph Multi-Stream Parallel Scheduling

```shell
export ENABLE_PARALLEL_SCHEDULER=True
```

### Writing Custom Parallel Scheduling Policy Code

```python
# Create a custom scheduling policy class that inherits from the parallel policy base class ParallelStrategyBase, and implement the assign_parallel_groups function

from typing import List, Dict, Set

import torch
from torch._inductor.scheduler import BaseSchedulerNode
from .parallelism_strategy_base import ParallelStrategyBase


class CustomParallelStrategy(ParallelStrategyBase):

    def assign_parallel_groups(self, nodes: List[BaseSchedulerNode]) -> Dict[str, List[BaseSchedulerNode]]:
        final_groups = dict()
        # Write the custom parallel grouping scheduling policy code
        return final_groups

```

### Registering the Custom Parallel Scheduling Policy

```python
# Add the registration code at the computational graph multi-stream parallel scheduling entry in the torch_npu/_inductor/__init__.py file
    if os.environ.get("ENABLE_PARALLEL_SCHEDULER", "false").lower() == "true":
        from .fx_passes.parallel_scheduler_pass import parallel_scheduler

        # Add the custom scheduling policy registration code begin
        from .fx_passes.parallelism_strategy_custom import CustomParallelStrategy
        from .fx_passes.parallelism_strategy_framework import register_custom_parallel_strategy
        register_custom_parallel_strategy("custom", CustomParallelStrategy)
        # Add the custom scheduling policy registration code end

        parallel_scheduler()

```

## Usage Constraints

The computational graph multi-stream parallel scheduling feature is disabled by default. Enable graph sinking to use this feature, which currently applies only to the model inference process.

## Supported Models

<term>Ascend 950DT products</term>
