# TORCH\_HCCL\_LOG\_CPP\_STACK\_ON\_UNCLEAN\_SHUTDOWN

## Function Description

When using HCCL as the communication backend, this environment variable controls whether, after the heartbeat monitoring thread enters the fault diagnosis process, the registered C++ stack collector is invoked to output diagnosis logs. The default value is 1 in TorchNPU 2.15.0.

- When set to "0": Skips this C++ stack collection step.

- When set to "1": Attempts to perform C++ stack collection when the collector is registered.

A default value of 1 does not mean that normal training continuously prints C++ stacks. This step is performed only when the monitoring thread actually runs and enters fault diagnosis.

Disabling this variable skips only this diagnosis item and does not disable heartbeat monitoring, other dump paths, or fault termination handling.

> [!NOTE]
>
> - If no C++ stack collector is registered, setting this variable to 1 does not produce C++ stack output through this step.
> - The time consumed by C++ stack collection is not limited. If C++ stack collection gets stuck, the diagnosis process may still wait indefinitely.
> - Set this environment variable before the process group is created. You are advised to configure it uniformly before each Rank starts.
> - Whether logs are visible is also affected by the log level and output configuration. Do not conclude that the monitoring thread is not running merely because no stack log is seen.

## Configuration Example

Enable heartbeat monitoring, and allow attempts to collect C++ stacks during fault diagnosis:

```bash
# Disable blocking wait to use Watchdog.
export TORCH_HCCL_BLOCKING_WAIT=0
# Enable HCCL heartbeat monitoring.
export TORCH_HCCL_ENABLE_MONITORING=1
export TORCH_HCCL_LOG_CPP_STACK_ON_UNCLEAN_SHUTDOWN=1
```

To skip collection in this step:

```bash
export TORCH_HCCL_LOG_CPP_STACK_ON_UNCLEAN_SHUTDOWN=0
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
