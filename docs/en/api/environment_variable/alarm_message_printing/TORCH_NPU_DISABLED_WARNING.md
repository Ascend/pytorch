# TORCH\_NPU\_DISABLED\_WARNING

> [!CAUTION]
>
> This environment variable is deprecated. It is recommended to use [TORCH\_NPU\_WARNING\_DISABLE](TORCH_NPU_WARNING_DISABLE.md) instead. When both are configured, the new environment variable is read preferentially.

## Function Description

This environment variable configures whether to print TorchNPU warning messages.

- When `TORCH_NPU_WARNING_DISABLE` is not set and this variable is not configured or its value is not 1, only the process with global rank 0 prints such warnings. Warnings are also printed when `RANK` is not set.
- When the configured value is 1, the TorchNPU warnings controlled by this switch are disabled. If `TORCH_NPU_WARNING_DISABLE` is also set, that variable takes precedence.

This environment variable is not configured by default.

> [!CAUTION]
>
> Disables warning message printing. It only applies to TorchNPU warning messages and does not affect warnings in native PyTorch, third-party libraries, or user scripts.

## Configuration Example

Disable warning message printing:

```bash
export TORCH_NPU_DISABLED_WARNING=1
```

Re-enable warning message printing:

```bash
unset TORCH_NPU_DISABLED_WARNING
```

## Usage Constraints

This environment variable takes effect only in PyTorch 2.1.0 and later versions.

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
<!-- npu="910b" id6 -->
- <term>Atlas 800I A2</term>
<!-- end id6 -->
<!-- npu="310p" id4 -->
- <term>Atlas inference products</term>
<!-- end id4 -->
<!-- npu="950" id5 -->
- <term>Ascend 950DT products</term>
<!-- end id5 -->
