# Unsupported Operator Called

## Symptom

Keyword "Warning: CAUTION: The operator 'xxx' is not currently supported on the NPU backend and will fall back to run on the CPU. This may have performance implications. \(function npu\_cpu\_fallback\)"

```text
[W compiler_depend.ts:51] Warning: CAUTION: The operator 'aten::linalg_lstsq.out' is not currently supported on the NPU backend and will fall back to run on the CPU. This may have performance implications. (function npu_cpu_fallback)
Traceback (most recent call last):
  File "temp_1.py", line 4, in <module>
    torch.linalg.lstsq(torch.randn(1, 3, 3).npu(), torch.randn(2, 3, 3).npu())
RuntimeError: _copy_from_and_resize now only support copy with same size!
[ERROR] 2024-11-28-11:37:15 (PID:6547, Device:0, RankID:-1) ERR01007 OPS feature not supported
```

## Cause Analysis

When the model runs, the system prints the error code "ERR01007".

The reason is that the model calls an operator that is not currently supported on the NPU, and PyTorch therefore falls back to running the operator on the CPU.

## Solution

If only an alarm is triggered without an error, you can leave it unhandled when performance improvement is not considered. In other cases, use other replaceable and supported torch interfaces. For details, see *[Custom APIs](https://gitcode.com/Ascend/op-plugin/blob/master/docs/en/custom_APIs/overview.md)* or *[Native APIs](../../../api/native_api/pytorch_2-13-0/overview.md)*.
