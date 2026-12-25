# TORCH\_HCCL\_ASYNC\_ERROR\_HANDLING

## Function Description

When using HCCL as the communication backend, this environment variable controls the communicator cleanup and exception throwing policy of the Watchdog in the Work exception branch. The default value is 3 in TorchNPU 2.15.0.

| Value | Mode | Handling Method |
| --- | --- | --- |
| 0 | `NoHandling` | Does not proactively clean up communicators or throw exceptions in this branch; still tracks qualifying Work and records errors and results |
| 1 | `TearDown` | Attempts to clean up the related communicators and throws a Work exception |
| 2 | `CleanUpOnly` | Attempts to clean up the related communicators and does not throw a Work exception in this branch |
| 3 | `SkipCleanUp` | Skips communicator cleanup in this branch and throws a Work exception |

The exceptions of each value are subject to the outer rethrow policy of the Watchdog before the final result is determined: under the default configuration, exceptions are rethrown, and values 1 and 3 cause the process to terminate abnormally, but values 0 and 2 also cannot ensure that the process does not exit in all faults. Exception paths such as heartbeat monitoring and communicator pre-check have independent handling rules.

In non-blocking wait mode, when Desync diagnosis is enabled (`TORCH_DISTRIBUTED_DEBUG=DETAIL` can also enable it) and the value is 0, the process group changes its own asynchronous error handling policy to mode 3 (`SkipCleanUp`) during initialization.

Values 1 and 3 may adjust the internal default Watchdog timeout. In this case, you are advised to set the `timeout` of `new_group` and `init_process_group` to a value greater than `HCCL_CONNECT_TIMEOUT` and `HCCL_EXEC_TIMEOUT` so that the cause of HCCL timeouts can be identified. For details, see the "[HCCL_CONNECT_TIMEOUT](https://gitcode.com/cann/hccl/blob/9.2.0/docs/en/user_guide/hccl_env/HCCL_CONNECT_TIMEOUT.md)" and "[HCCL_EXEC_TIMEOUT](https://gitcode.com/cann/hccl/blob/9.2.0/docs/en/user_guide/hccl_env/HCCL_EXEC_TIMEOUT.md)" sections in the *CANN HCCL Collective Communication Library*.

> [!NOTE]  
>
> - The current version is also compatible with the old name `HCCL_ASYNC_ERROR_HANDLING`.
> - When both `TORCH_HCCL_ASYNC_ERROR_HANDLING` and `HCCL_ASYNC_ERROR_HANDLING` are configured, `TORCH_HCCL_ASYNC_ERROR_HANDLING` takes precedence.
> - This configuration must be set before first use, and it is recommended to set it uniformly before starting the training processes of all ranks. Because the configuration is cached, modifying the environment variable during training cannot switch the policy of an existing process group.
> - A value of 2 is not a training automatic recovery feature. Risks may exist in continuing to use the original process group after the communicators are cleaned up.

## Configuration Example

When using the default value 3, the configuration that skips communicator cleanup is as follows:

```bash
export TORCH_HCCL_ASYNC_ERROR_HANDLING=3
```

To first attempt to clean up communicators and then throw in the Work exception branch:

```bash
export TORCH_HCCL_ASYNC_ERROR_HANDLING=1
```

## Usage Constraints

The default value of this environment variable is 1 in versions earlier than TorchNPU 2.15.0.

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
