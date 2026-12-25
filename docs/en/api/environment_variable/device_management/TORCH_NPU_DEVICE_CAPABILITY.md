# TORCH\_NPU\_DEVICE\_CAPABILITY

## Function Description

This environment variable configures the return value of `torch_npu.npu.get_device_capability()`. It is only used for compatibility with the native PyTorch `torch.cuda.get_device_capability()` interface and does not represent the actual capability of the NPU hardware.

- When not configured, `torch_npu.npu.get_device_capability()` returns `None`.
- When configured, `torch_npu.npu.get_device_capability()` returns the `(major, minor)` integer tuple parsed from the environment variable. The configuration format is `major.minor`, where both parts are non-negative integers, for example, `8.0` or `9.0`. If the value cannot be parsed, the interface prints a warning and returns `None`.

This environment variable is not configured by default.

## Configuration Example

```bash
export TORCH_NPU_DEVICE_CAPABILITY=8.0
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
