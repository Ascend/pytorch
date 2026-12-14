# TORCH\_HCCL\_LOG\_CPP\_STACK\_ON\_UNCLEAN\_SHUTDOWN

## Function Description

When HCCL is used as the communication backend, this environment variable controls whether the heartbeat monitoring thread attempts to call the registered C++ stack collector and output a diagnostic log after entering the fault diagnosis process. The default value is 1 in TorchNPU 2.15.0.

- Set to "0": skips this step of C++ stack collection.

- Set to "1": attempts to perform C++ stack collection if the collector is registered.

The default value of 1 does not mean that normal training continuously prints C++ stacks. This step can be performed only when the monitoring thread is actually running and enters fault diagnosis.

Disabling this variable skips only this diagnostic item. It does not disable heartbeat monitoring, other dump paths, or fault termination processing.

> [!NOTE]
>
> - If the C++ stack collector is not registered, no C++ stack output is obtained through this step even if the variable is 1.
> - The time consumed by C++ stack collection is not limited. If C++ stack collection is stuck, the diagnostic process may still wait indefinitely.
> - Set it before creating process groups. You are advised to configure it uniformly before each rank starts.
> - Whether logs are visible is also affected by the log level and output configuration. Do not conclude that the monitoring thread is not running just because no stack log is seen.

## Configuration Example

Enable heartbeat monitoring and allow C++ stack collection to be attempted during fault diagnosis:

```bash
export TORCH_HCCL_BLOCKING_WAIT=0
export TORCH_HCCL_ENABLE_MONITORING=1
export TORCH_HCCL_LOG_CPP_STACK_ON_UNCLEAN_SHUTDOWN=1
```

To skip this step of collection:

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
