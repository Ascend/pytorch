# TORCH\_HCCL\_RETHROW\_HCCL\_ERRORS

## Function Description

When using HCCL as the communication backend, this environment variable controls whether to continue rethrowing standard C++ exceptions (`std::exception`) after the Watchdog outer layer catches them. The corresponding exceptions come from Work checks, communicator pre-checks, or other calls in the Watchdog. The default value is 1 in TorchNPU 2.15.0.

- When set to "0": The corresponding standard exception is not rethrown through this switch, and the Watchdog then ends without re-entering the check loop.

- When set to "1": The corresponding exception is rethrown, which by default causes the training process to terminate abnormally.

This variable does not guarantee that the process will not exit. When [TORCH_HCCL_TEARDOWN_ON_TIMEOUT](TORCH_HCCL_TEARDOWN_ON_TIMEOUT.md) is enabled, eligible Work timeouts can still be rethrown; unknown exception branches for non-standard exceptions also have independent rethrow handling.

When the current implementation detects `driver shutting down`, it records the runtime exit and ends the Watchdog without rethrowing through the normal standard exception branch.

This variable does not change whether the Work error branch cleans up the communicator; the cleanup policy is determined by [TORCH_HCCL_ASYNC_ERROR_HANDLING](TORCH_HCCL_ASYNC_ERROR_HANDLING.md).

This variable affects only the outer exception handling corresponding to the Watchdog and does not change exception propagation when user threads call Work interfaces.

> [!NOTE]
>
> - Setting the variable to 0 does not mean that the error has been recovered or that the Watchdog continues monitoring. After the background thread ends, subsequent Work may no longer receive normal background checks and result notifications.
> - Set this environment variable before the process group is created. You are advised to configure it uniformly before each Rank starts.
> - Do not assume that faulty training can continue to run normally by disabling rethrow. Whether the process group, communicator, and background checks remain available needs to be determined by the upper-layer recovery process.

## Configuration Example

Keep the default rethrow behavior:

```bash
export TORCH_HCCL_RETHROW_HCCL_ERRORS=1
```

In troubleshooting procedures where the upper layer already has a clear error takeover design, you can disable the rethrow of the corresponding standard exception:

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
