# TORCH\_HCCL\_DESYNC\_DEBUG

## Function Description

When using HCCL as the communication backend, this environment variable controls whether to perform communication timeout analysis. The default value is 0.

- When set to "0": Communication timeout analysis is disabled.

- When set to "1": Communication timeout analysis is enabled.

This variable records the progress of the start and end of communication on each rank, allowing Watchdog to attempt to generate a Desync report when a Work timeout is detected. However, it does not by itself determine whether the process is terminated after an error occurs.

In non-blocking wait mode, if Desync diagnosis is enabled and the asynchronous error handling mode is 0, the process group promotes its own policy from NoHandling mode to SkipCleanUp mode during initialization. That is, when Watchdog handles a Work exception, it skips the communicator cleanup of this branch and throws the exception. With the default re-throw configuration, related Work exceptions may still terminate the process.

In addition, TORCH_DISTRIBUTED_DEBUG=DETAIL also enables related Desync diagnosis. Therefore, a value of 0 for this variable does not mean that diagnosis is disabled in all combinations.

> [!NOTE]
>
> - The current version is also compatible with the old name `HCCL_DESYNC_DEBUG`.
> - When both `TORCH_HCCL_DESYNC_DEBUG` and `HCCL_DESYNC_DEBUG` are configured, `TORCH_HCCL_DESYNC_DEBUG` takes precedence.
> - It should be configured before process group creation. You are advised to set it uniformly before each rank starts.
> - Desync report generation relies on the progress records in the Store. If the Store is unavailable or some ranks exit early, a complete report may not be generated. The report cannot replace the analysis of the original logs of each rank.

## Configuration Example

The recommended configuration method is as follows:

```bash
export TORCH_HCCL_DESYNC_DEBUG=1
```

The configuration method compatible with the old name is as follows:

```bash
export HCCL_DESYNC_DEBUG=1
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
<!-- npu="310p" id4 -->
- <term>Atlas inference products</term>
<!-- end id4 -->
<!-- npu="950" id5 -->
- <term>Ascend 950DT products</term>
<!-- end id5 -->
