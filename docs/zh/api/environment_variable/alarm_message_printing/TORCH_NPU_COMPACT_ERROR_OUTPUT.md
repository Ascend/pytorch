# TORCH\_NPU\_COMPACT\_ERROR\_OUTPUT

## 功能描述

通过此环境变量可精简打印错误信息，开启后会将CANN内部调用栈、TorchNPU错误码等自定义报错信息转移到plog中，仅保留有效的错误说明，提高异常信息的可读性。plog的详细信息请参考[plog日志信息](../../../user_guide/troubleshooting/error_information_analysis_guide/error_information_classification/plog_log.md)。

- 配置为“0”时：正常进行ERROR打印。
- 配置为“1”时：启用精简ERROR打印。

此环境变量默认值为“0”。

## 配置示例

```bash
export TORCH_NPU_COMPACT_ERROR_OUTPUT=1
```

### 结果示例

- 设置为默认值“0”，正常进行ERROR打印时：

    ```python
    import torch_npu

    torch_npu.npu.set_device(100)
    ```

    ```output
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

- 设置为1，开启精简打印时：

    ```python
    import torch_npu

    torch_npu.npu.set_device(100)
    ```

    ```output
    ......
    RuntimeError: CANN error: The argument is invalid.Reason: Set device failed, invalid device, set drv device=100, valid device range is [0, 8) Solution: 1.Check the input parameter range of the function. 2.Check the function invocation relationship.
    ```

## 使用约束

无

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
<!-- npu="950" id4 -->
- <term>Ascend 950DT系列产品</term>
<!-- end id4 -->
