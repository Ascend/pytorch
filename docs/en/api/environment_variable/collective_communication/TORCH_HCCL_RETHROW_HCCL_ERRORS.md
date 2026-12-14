# TORCH\_HCCL\_RETHROW\_HCCL\_ERRORS

## Function Description

When HCCL is used as the communication backend, this environment variable controls whether the Watchdog continues to rethrow after its outer layer captures a standard C++ exception (`std::exception`). The corresponding exceptions come from Work checks, communicator pre-checks, or other calls in the Watchdog. The default value is 1 in TorchNPU 2.15.0.

- Set to "0": does not continue to rethrow the corresponding standard exception through this switch, and the Watchdog then ends and does not re-enter the check loop.

- Set to "1": continues to rethrow the corresponding exception, which by default causes the training process to terminate unexpectedly.

This variable cannot guarantee that the process does not exit. When [TORCH_HCCL_TEARDOWN_ON_TIMEOUT](TORCH_HCCL_TEARDOWN_ON_TIMEOUT.md) is enabled, a qualifying Work timeout can still be rethrown; the unknown exception branch for non-standard exceptions also has independent rethrow handling.

When the current implementation identifies `driver shutting down`, it records a runtime exit and ends the Watchdog, and does not rethrow through the ordinary standard exception branch.

This variable does not change whether the Work error branch cleans up the communicator. The cleanup policy is determined by [TORCH_HCCL_ASYNC_ERROR_HANDLING](TORCH_HCCL_ASYNC_ERROR_HANDLING.md).

This variable affects only the outer exception handling corresponding to the Watchdog. It does not change the exception propagation when a user thread calls the Work API.

> [!NOTE]
>
> - Setting it to 0 does not mean that the error has been recovered, nor does it mean that the Watchdog continues monitoring. After the background thread ends, subsequent Work may no longer receive normal background checks and result notifications.
> - Set it before creating process groups. You are advised to configure it uniformly before each rank starts.
> - Do not assume that a faulty training job can continue to run normally by disabling rethrow. Whether the process group, communicator, and background checks are still available must be determined by the upper-layer recovery process.

## Configuration Example

Keep the default rethrow behavior:

```bash
export TORCH_HCCL_RETHROW_HCCL_ERRORS=1
```

In a troubleshooting process where the upper layer already has an explicit error takeover design, you can disable the rethrow of the corresponding standard exception:

```bash
export TORCH_HCCL_RETHROW_HCCL_ERRORS=0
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
