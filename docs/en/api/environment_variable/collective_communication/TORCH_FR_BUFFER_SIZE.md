# TORCH\_FR\_BUFFER\_SIZE

## Function Description

When using HCCL as the communication backend, this environment variable configures the maximum number of communication records that can be stored in the Flight Recorder (FR for short) ring buffer.

Multiple HCCL process groups in the same process share the FR buffer, and the record limit applies to the entire buffer. Increasing the buffer size increases host memory usage and the amount of dumped data. You are advised to configure the value based on the communication frequency and the record scope that needs to be retained before a fault.

- 0: Disables communication recording.
- A positive integer: Enables communication recording and saves the most recent records of the specified quantity. When the buffer is full, new records overwrite old records.

The default value is 0, and recording is disabled by default.

> [!NOTE]
>
> - The configuration is read when the current process first accesses FR. Modifying the environment variable afterwards does not take effect again. Initializing a process group, exporting records, or resetting records may trigger the first access. You are advised to set the variable before starting the training process.
> - The native HCCL recorder does not read the community NCCL configuration `TORCH_NCCL_TRACE_BUFFER_SIZE`.

## Configuration Example

Saves the most recent 2000 communication records:

```bash
export TORCH_FR_BUFFER_SIZE=2000
```

Disables communication recording:

```bash
export TORCH_FR_BUFFER_SIZE=0
```

## Usage Constraints

- Enabling recording does not automatically enable heartbeat monitoring or periodically generate files. Automatic fault dumping requires the use of `TORCH_HCCL_ENABLE_MONITORING` and `TORCH_HCCL_DUMP_ON_TIMEOUT`.
- When the value is 0, no FR data file is generated in the local diagnosis path. Other diagnostic information such as Python thread call stacks may still be collected.
- The current version is also compatible with the old name `TORCH_HCCL_TRACE_BUFFER_SIZE`. When both variables are configured, `TORCH_FR_BUFFER_SIZE` takes precedence, including the case where it is set to 0.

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
