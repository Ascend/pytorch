# TORCH\_HCCL\_DESYNC\_DEBUG

## Function Description

When using HCCL as the communication backend, this environment variable controls whether to perform communication timeout analysis. The default value is 0.

- When it is set to "0": Communication timeout analysis is disabled.

- When it is set to "1": Communication timeout analysis is enabled.

This variable records the start and end progress of communication of each rank so that the Watchdog can attempt to generate a Desync report when it detects a Work timeout, but it does not determine by itself whether the process is terminated after an error occurs.

In non-blocking wait mode, if Desync diagnosis is enabled and the asynchronous error handling mode is 0, the process group upgrades its own policy from mode NoHandling to mode SkipCleanUp during initialization. That is, when the Watchdog handles a Work exception, it skips communicator cleanup in this branch and throws an exception. Under the default rethrow configuration, the related Work exception may still terminate the process.

In addition, `TORCH_DISTRIBUTED_DEBUG=DETAIL` also enables the related Desync diagnosis. Therefore, a value of 0 for this variable does not mean that diagnosis is disabled in all combinations.

> [!NOTE]
>
> - The current version is also compatible with the old name `HCCL_DESYNC_DEBUG`.
> - When both `TORCH_HCCL_DESYNC_DEBUG` and `HCCL_DESYNC_DEBUG` are configured, `TORCH_HCCL_DESYNC_DEBUG` takes precedence.
> - It should be configured before the process group is created, and it is recommended to set it uniformly before each rank starts.
> - The Desync report depends on the progress records in the Store. When the Store is unavailable or some ranks exit early, a complete report may not be generated, and it cannot replace the analysis of the original logs of each rank.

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
