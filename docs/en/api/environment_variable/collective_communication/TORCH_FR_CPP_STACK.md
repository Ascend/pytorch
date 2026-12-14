# TORCH\_FR\_CPP\_STACK

## Function Description

When HCCL is used as the communication backend, this environment variable controls whether Flight Recorder collects the C++ call stack of communication operations.

Collecting and resolving C++ call stacks incurs additional overhead. You are advised to enable it only when you need to locate the call site of a communication.

- 0: Does not collect C++ call stacks.
- 1: Collects C++ call stacks.

The default value is 0.

> [!NOTE]
>
> - The configuration is fixed when the current process accesses FR for the first time. Modifying it afterwards does not take effect. Set it before starting the training process.
> - This variable controls the collection of C++ call stacks. It is not used to disable Python call stacks or to control whether call stacks are output to dump files.
> - The native HCCL recorder does not read the community NCCL configuration `TORCH_NCCL_TRACE_CPP_STACK`.
> - Whether call stacks are output also depends on the dump entry settings. Monitoring and pipe dumps can be controlled through [TORCH\_INCLUDE\_STACK\_TRACE](TORCH_INCLUDE_STACK_TRACE.md); the retry without call stacks and the extra dump at the exception exit retain communication records but do not include the call stack at the time the communication is initiated, that is, the communication entries in the dump file do not contain the `frames` field.

## Configuration Example

The following example enables FR recording and collects the C++ call stack of communication operations:

```bash
export TORCH_FR_BUFFER_SIZE=2000
export TORCH_FR_CPP_STACK=1
```

## Usage Constraints

- This variable takes effect only when the valid value of [TORCH\_FR\_BUFFER\_SIZE](TORCH_FR_BUFFER_SIZE.md) is greater than 0 (that is, FR recording is enabled).
- The current version is also compatible with the old name `TORCH_HCCL_TRACE_CPP_STACK`. When both variables are configured, `TORCH_FR_CPP_STACK` takes precedence.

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
