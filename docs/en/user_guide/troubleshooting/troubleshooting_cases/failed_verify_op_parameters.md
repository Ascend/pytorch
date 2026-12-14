# Failed to Verify Operator Parameters

## Symptom

The command output contains the keyword "**Expected all tensors to be on the same device. Expected NPU tensor, please check whether the input tensor device is correct.**", similar to the following printed information:

```text
Traceback (most recent call last):
  File "/root/miniconda3/envs/pt2.1/lib/python3.8/site-packages/torch/testing/_internal/common_utils.py", line 2388, in wrapper
    method(*args, **kwargs)
  File "npu/test_fault_mode.py", line 114, in test_param_verification
    torch.add(torch.rand(2), torch.rand(2).npu())
RuntimeError: Expected all tensors to be on the same device. Expected NPU tensor, please check whether the input tensor device is correct.
[ERROR] 2024-08-18-22:37:51 (PID:53741, Device:0, RankID:-1) ERR01002 OPS invalid type
```

## Cause Analysis

Error code "ERR01002" is printed when a tensor operation is performed using a torch-related API.

The device types of the input tensors are inconsistent, so the operator cannot be called normally. The tensors must be on the same device type: all CPU or all NPU.

## Solution

Check whether attributes such as the device and dtype of the input tensor are correct. If the device types are inconsistent, modify them to the same device type.

For example, change the following:

```python
import torch
torch.add(torch.rand(2), torch.rand(2).npu())
```

to:

```python
import torch
torch.add(torch.rand(2).npu(), torch.rand(2).npu())
```
