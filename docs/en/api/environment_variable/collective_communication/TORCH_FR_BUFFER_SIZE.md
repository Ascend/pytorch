# TORCH\_FR\_BUFFER\_SIZE

## Function Description

When HCCL is used as the communication backend, this environment variable configures the maximum number of communication records that the Flight Recorder (FR) ring buffer can retain.

Multiple HCCL process groups in the same process share the FR buffer, and the record count limit applies to the entire buffer. Increasing the buffer size increases host memory usage and the amount of dumped data. Configure it based on the communication frequency and the range of records to retain before a fault occurs.

- 0: Disables communication recording.
- Positive integer: Enables communication recording and retains the most recent records up to the specified count. When the buffer is full, new records overwrite old ones.

The default value is 0, which means recording is disabled by default.

> [!NOTE]
>
> - The configuration is read when the current process accesses FR for the first time. Modifying the environment variable afterwards does not take effect again. The first access may be triggered by initializing a process group, exporting records, or resetting records. You are advised to set it before starting the training process.
> - The native HCCL recorder does not read the community NCCL configuration `TORCH_NCCL_TRACE_BUFFER_SIZE`.

## Configuration Example

Retain the most recent 2000 communication records:

```bash
export TORCH_FR_BUFFER_SIZE=2000
```

Disable communication recording:

```bash
export TORCH_FR_BUFFER_SIZE=0
```

## Usage Constraints

- Enabling recording does not automatically enable heartbeat monitoring or periodic file generation. Automatic fault dumping must be used together with `TORCH_HCCL_ENABLE_MONITORING` and `TORCH_HCCL_DUMP_ON_TIMEOUT`.
- When the value is 0, the local diagnostic path does not generate FR data files. Other diagnostic information, such as Python thread call stacks, may still be collected.
- The current version is also compatible with the old name `TORCH_HCCL_TRACE_BUFFER_SIZE`. When both variables are configured, `TORCH_FR_BUFFER_SIZE` takes precedence, including when it is set to 0.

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
