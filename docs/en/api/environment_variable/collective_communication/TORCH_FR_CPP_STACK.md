# TORCH\_FR\_CPP\_STACK

## Function Description

When using HCCL as the communication backend, this environment variable controls whether Flight Recorder collects the C++ call stacks of communication operations.

Collecting and parsing C++ call stacks introduces extra overhead. You are advised to enable this variable when you need to locate where communication operations are called.

- 0: Does not collect C++ call stacks.
- 1: Collects C++ call stacks.

Default value: 0.

> [!NOTE]
>
> - The configuration is fixed when the current process first accesses FR. Modifications afterwards do not take effect. You should set the variable before starting the training process.
> - This variable controls the collection of C++ call stacks and is not used to disable Python call stacks or control whether call stacks are output in dump files.
> - The native HCCL recorder does not read the community NCCL configuration `TORCH_NCCL_TRACE_CPP_STACK`.
> - Whether call stacks are output also depends on the dump entry configuration. For monitoring and pipe dumping, the output can be controlled through [TORCH\_INCLUDE\_STACK\_TRACE](TORCH_INCLUDE_STACK_TRACE.md). The retry dump without call stacks and the extra dump at abnormal exits retain communication records but do not include the call stacks of the initiating communications, that is, the communication entries in dump files do not contain the `frames` field.

## Configuration Example

The following is a configuration example for enabling FR recording and collecting the C++ call stacks of communication operations:

```bash
export TORCH_FR_BUFFER_SIZE=2000
export TORCH_FR_CPP_STACK=1
```

## Usage Constraints

- This variable takes effect only when the effective value of [TORCH\_FR\_BUFFER\_SIZE](TORCH_FR_BUFFER_SIZE.md) is greater than 0 (that is, FR recording is enabled).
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
