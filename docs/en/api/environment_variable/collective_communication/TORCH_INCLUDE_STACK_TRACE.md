# TORCH\_INCLUDE\_STACK\_TRACE

## Function Description

When HCCL is used as the communication backend, this environment variable controls whether the monitoring thread outputs the call stacks of FR entries when performing a regular fault dump or a pipe dump.

The call stacks of FR entries refer to the call stack at the time each communication is initiated (the `frames` field in communication entries). This variable does not affect independent Python thread call stack collection. The environment variable is read when the corresponding dump request is handled. You are advised to set it before starting the training process.

- 0: Does not output the call stacks of FR entries.
- 1: Outputs the call stacks of the collected FR entries.

The default value is 1.

> [!NOTE]
>
> - This variable controls the call stack output during dumping. It does not control whether C++ call stacks are collected during the recording phase. C++ call stack collection is controlled by [TORCH\_FR\_CPP\_STACK](TORCH_FR_CPP_STACK.md).
> - The retry after the wait timeout of the first fault dump, and the extra snapshot triggered by `TORCH_HCCL_EXTRA_DUMP_ON_EXEC=1`, both do not output the call stacks of FR entries, regardless of whether this variable is set to 1.

## Configuration Example

Do not output the call stacks of FR entries in a regular fault dump or pipe dump:

```bash
export TORCH_INCLUDE_STACK_TRACE=0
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
