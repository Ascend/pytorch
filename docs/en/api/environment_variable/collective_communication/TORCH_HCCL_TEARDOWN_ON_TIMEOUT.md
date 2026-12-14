# TORCH\_HCCL\_TEARDOWN\_ON\_TIMEOUT

## Function Description

When HCCL is used as the communication backend, this environment variable controls whether a specific type of exception (that is, an exception that has gone through the Watchdog per-Work timeout handling and whose asynchronous error handling mode is TearDown or SkipCleanUp) is still rethrown and causes process exit after the "general rethrow" is disabled. The default value is 0 in TorchNPU 2.15.0.

- Set to "0": does not additionally enable this timeout rethrow rule; whether the process exits still depends on other error policies.

- Set to "1": enables this rule. When the conditions are met, the Watchdog outer layer still rethrows the timeout exception even if `TORCH_HCCL_RETHROW_HCCL_ERRORS=0`.

When `TORCH_HCCL_RETHROW_HCCL_ERRORS=0`, the following table shows the impact of `TORCH_HCCL_TEARDOWN_ON_TIMEOUT` on Work timeout handling in different asynchronous error handling modes.

| Asynchronous Error Handling Mode | This Variable Is 0 | This Variable Is 1 |
| --- | --- | --- |
| `NoHandling` | Does not force an extra rethrow | Does not force a rethrow through this rule |
| `TearDown` | Does not force an extra rethrow | Continues to rethrow qualifying timeout exceptions |
| `CleanUpOnly` | Does not force an extra rethrow | Does not force a rethrow through this rule |
| `SkipCleanUp` | Does not force an extra rethrow | Continues to rethrow qualifying timeout exceptions |

The table describes only this rule and does not guarantee that other exceptions or heartbeat monitoring will not terminate the process.

It is not a unified switch for arbitrary timeouts. Link establishment timeouts, blocking wait timeouts in user threads, and errors that directly enter other exception paths should not all be treated as this per-Work rule.

`TORCH_HCCL_RETHROW_HCCL_ERRORS` defaults to 1, so disabling this variable is not equivalent to disabling the default fault exit.

> [!NOTE]
>
> Set it before creating process groups. You are advised to configure it uniformly before each rank starts.

## Configuration Example

Disable the general rethrow but retain the Work timeout rethrow in the `SkipCleanUp` mode:

```bash
export TORCH_HCCL_ASYNC_ERROR_HANDLING=3
export TORCH_HCCL_RETHROW_HCCL_ERRORS=0
export TORCH_HCCL_TEARDOWN_ON_TIMEOUT=1
```

## Usage Constraints

This environment variable takes effect only in TorchNPU 2.15.0 and later versions.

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
