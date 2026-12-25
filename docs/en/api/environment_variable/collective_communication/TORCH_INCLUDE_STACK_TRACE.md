# TORCH\_INCLUDE\_STACK\_TRACE

## Function Description

When using HCCL as the communication backend, this environment variable controls whether the call stacks of FR entries are output when the monitoring thread performs a regular fault dump or pipeline dump.

The call stacks of FR entries refer to the call stacks at the time each communication is initiated (the `frames` field in communication entries). This variable does not affect the independent Python thread call stack collection. This environment variable is read when the corresponding dump request is processed. You are advised to set it before starting the training process.

- 0: Does not output the call stacks of FR entries.
- 1: Outputs the call stacks of the collected FR entries.

Default value: 1.

> [!NOTE]
>
> - This variable controls the call stack output during dump and does not control whether C++ call stacks are collected during the recording phase. C++ call stack collection is controlled by [TORCH\_FR\_CPP\_STACK](TORCH_FR_CPP_STACK.md).
> - Retries after the first fault dump wait times out, and additional snapshots triggered by `TORCH_HCCL_EXTRA_DUMP_ON_EXEC=1`, do not output FR entry call stacks and are not affected by setting this variable to 1.

## Configuration Example

Do not output FR entry call stacks in a regular fault dump or pipeline dump:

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
