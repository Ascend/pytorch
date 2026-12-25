# TORCH\_HCCL\_TEARDOWN\_ON\_TIMEOUT

## Function Description

When using HCCL as the communication backend, this environment variable controls whether specific exceptions (that is, exceptions that have undergone per-Work timeout handling by the Watchdog and whose asynchronous error handling mode is TearDown or SkipCleanUp) are still rethrown and cause the process to exit after "general rethrow" is disabled. The default value is 0 in TorchNPU 2.15.0.

- When set to "0": This timeout rethrow rule is not additionally enabled; whether the process exits still depends on other error policies.

- When set to "1": This rule is enabled. When the conditions are met, the Watchdog outer layer still rethrows timeout exceptions even if `TORCH_HCCL_RETHROW_HCCL_ERRORS=0`.

When `TORCH_HCCL_RETHROW_HCCL_ERRORS=0`, the following table shows how `TORCH_HCCL_TEARDOWN_ON_TIMEOUT` affects Work timeout handling in different asynchronous error handling modes.

| Asynchronous error handling mode | Variable set to 0 | Variable set to 1 |
| --- | --- | --- |
| `NoHandling` | No additional forced rethrow | No forced rethrow through this rule |
| `TearDown` | No additional forced rethrow | Continues rethrowing eligible timeout exceptions |
| `CleanUpOnly` | No additional forced rethrow | No forced rethrow through this rule |
| `SkipCleanUp` | No additional forced rethrow | Continues rethrowing eligible timeout exceptions |

The table describes only this rule and does not guarantee that other exceptions or heartbeat monitoring will not terminate the process.

It is not a unified switch for arbitrary timeouts. Link establishment timeouts, user thread blocking wait timeouts, and errors that directly enter other exception paths should not all be treated as this per-Work rule.

`TORCH_HCCL_RETHROW_HCCL_ERRORS` defaults to 1. Therefore, disabling this variable does not mean disabling the default fault exit.

> [!NOTE]
>
> Set this environment variable before the process group is created. You are advised to configure it uniformly before each rank starts.

## Configuration Example

Disable general rethrow but retain the Work timeout rethrow of the `SkipCleanUp` mode:

```bash
# Select SkipCleanUp mode to skip communicator cleanup.
export TORCH_HCCL_ASYNC_ERROR_HANDLING=3
# Disable general exception rethrowing by Watchdog.
export TORCH_HCCL_RETHROW_HCCL_ERRORS=0
# Keep rethrowing Work timeout exceptions that meet the conditions.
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
