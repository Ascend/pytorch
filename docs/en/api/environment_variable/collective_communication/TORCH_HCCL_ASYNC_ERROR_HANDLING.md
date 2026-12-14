# TORCH\_HCCL\_ASYNC\_ERROR\_HANDLING

## Function Description

When HCCL is used as the communication backend, this environment variable controls Watchdog's communicator cleanup and exception throwing policy in the Work exception branch. In TorchNPU 2.15.0, the default value is 3.

| Value | Mode | Handling Method |
| --- | --- | --- |
| 0 | `NoHandling` | Does not proactively clean up communicators or throw exceptions in this branch; still tracks qualified Work and records errors and results |
| 1 | `TearDown` | Attempts to clean up related communicators and throws the Work exception |
| 2 | `CleanUpOnly` | Attempts to clean up related communicators but does not throw the Work exception in this branch |
| 3 | `SkipCleanUp` | Skips the communicator cleanup of this branch and throws the Work exception |

The final result of exceptions under each value is determined only after being processed by Watchdog's outer re-throw policy: exceptions are re-thrown by default, and values 1 and 3 cause abnormal process termination; however, values 0 and 2 also cannot ensure that the process does not exit under all failures. Exception paths such as heartbeat monitoring and communicator pre-check have independent handling rules.

In non-blocking wait mode, when Desync diagnosis is enabled (TORCH_DISTRIBUTED_DEBUG=DETAIL can also enable it) and the value is 0, the process group changes its own asynchronous error handling policy to mode 3 (`SkipCleanUp`) during initialization.

Values 1 and 3 may adjust the internal default Watchdog timeout. In this case, you are advised to set the timeout of `new_group` and `init_process_group` to a value greater than the values of `HCCL_CONNECT_TIMEOUT` and `HCCL_EXEC_TIMEOUT` so that the cause of HCCL timeouts can be located. For details, see the "[HCCL_CONNECT_TIMEOUT](https://gitcode.com/cann/hccl/blob/9.3.0/docs/en/user_guide/hccl_env/HCCL_CONNECT_TIMEOUT.md)" and "[HCCL_EXEC_TIMEOUT](https://gitcode.com/cann/hccl/blob/9.3.0/docs/en/user_guide/hccl_env/HCCL_EXEC_TIMEOUT.md)" sections in the *CANN HCCL Collective Communication Library*.

> [!NOTE]  
>
> - The current version is also compatible with the old name `HCCL_ASYNC_ERROR_HANDLING`.
> - When both `TORCH_HCCL_ASYNC_ERROR_HANDLING` and `HCCL_ASYNC_ERROR_HANDLING` are configured, `TORCH_HCCL_ASYNC_ERROR_HANDLING` takes precedence.
> - This configuration must be set before first use. You are advised to complete it uniformly before starting each Rank training process. Because the configuration is cached, modifying the environment variable during training cannot switch the policy of an existing process group.
> - A value of 2 is not a training auto-recovery feature. Continuing to use the original process group after cleaning up communicators may pose risks.

## Configuration Example

When the default value 3 is used, the configuration for skipping communicator cleanup is as follows:

```bash
export TORCH_HCCL_ASYNC_ERROR_HANDLING=3
```

To attempt to clean up communicators in the Work exception branch before throwing the exception:

```bash
export TORCH_HCCL_ASYNC_ERROR_HANDLING=1
```

## Usage Constraints

The default value of this environment variable was 1 in versions before TorchNPU 2.15.0.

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
