# TORCH\_NPU\_COMPACT\_ERROR\_OUTPUT

## Function Description

This environment variable simplifies error message printing. When enabled, custom error information such as the CANN internal call stack and TorchNPU error codes is transferred to plog, retaining only valid error descriptions to improve the readability of exception information. For details about plog, refer to [plog Log Information](../../../user_guide/troubleshooting/error_information_analysis_guide/error_information_classification/plog_log.md).

- When set to `0`: Normal ERROR printing is performed.
- When set to `1`: Compact ERROR printing is enabled.

The default value of this environment variable is `0`.

## Configuration Example

```bash
export TORCH_NPU_COMPACT_ERROR_OUTPUT=1
```

### Output Example

- When set to the default value `0`, normal ERROR printing is performed:

    ```python
    import torch_npu

    torch_npu.npu.set_device(100)
    ```

    ```text
    ......
    RuntimeError: Initialize:build/CMakeFiles/torch_npu.dir/compiler_depend.ts:147 NPU function error: c10_npu::SetDevice(device_id_), error code is 107001
    [ERROR] 2025-08-06-16:15:27 (PID:2228607, Device:0, RankID:-1) ERR00100 PTA call acl api failed
    [Error]: Invalid device ID.
            Check whether the device ID is valid.
    EE1001: [PID: 2228607] 2025-08-06-16:15:27.377.593 The argument is invalid.Reason: Set device failed, invalid device, set drv device=100, valid device range is [0, 8)
            Solution: 1.Check the input parameter range of the function. 2.Check the function invocation relationship.
            TraceBack (most recent call last):
            rtSetDevice execute failed, reason=[device id error][FUNC:FuncErrorReason][FILE:error_message_manage.cc][LINE:53]
            open device 100 failed, runtime result = 107001.[FUNC:ReportCallError][FILE:log_inner.cpp][LINE:161]
            ctx is NULL![FUNC:GetDevErrMsg][FILE:api_impl.cc][LINE:6146]
            The argument is invalid.Reason: rtGetDevMsg execute failed, reason=[context pointer null]
    ```

- When set to `1`, compact printing is enabled:

    ```python
    import torch_npu

    torch_npu.npu.set_device(100)
    ```

    ```text
    ......
    RuntimeError: CANN error: The argument is invalid.Reason: Set device failed, invalid device, set drv device=100, valid device range is [0, 8) Solution: 1.Check the input parameter range of the function. 2.Check the function invocation relationship.
    ```

## Usage Constraints

None

## Supported Products

<!-- npu="910" id1 -->
- <term>Atlas training products</term>
<!-- end id1 -->
<!-- npu="910b" id2 -->
- <term>Atlas A2 training products</term>
<!-- end id2 -->
<!-- npu="A3" id3 -->
- <term>Atlas A3 training products</term>
<!-- end id3 -->
<!-- npu="950" id4 -->
- <term>Ascend 950DT products</term>
<!-- end id4 -->
