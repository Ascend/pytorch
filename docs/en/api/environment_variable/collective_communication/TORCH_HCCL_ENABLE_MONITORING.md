# TORCH\_HCCL\_ENABLE\_MONITORING

## Function Description

When HCCL is used as the communication backend, this environment variable controls whether to start the Watchdog heartbeat monitoring thread (HeartbeatMonitor). This thread checks whether the Watchdog heartbeat is continuously updated and handles FR dump requests that meet the configured conditions. The default value is 0.

- Set to "0": does not start the heartbeat monitoring thread.

- Set to "1": starts the heartbeat monitoring thread.

This variable does not control whether the Watchdog thread starts. When it is set to 0, the Watchdog can still check the error, timeout, and completion status of communication tasks according to the existing startup conditions.

After monitoring is enabled, if no Watchdog heartbeat progress is observed in consecutive checks, the diagnostic process is entered, and the process is terminated if no stop request is received; it does not merely output a warning and then continue training.

The heartbeat check interval is controlled by `TORCH_HCCL_HEARTBEAT_TIMEOUT_SEC` and defaults to 600 seconds. It monitors whether the Watchdog thread still makes progress; it is not the execution timeout of a single communication operation, nor is it a strict total time limit from a fault to process exit.

Even if the Work queue is empty, a normally running Watchdog still updates the heartbeat.

The monitoring thread starts from the Watchdog running entry. After [TORCH_HCCL_BLOCKING_WAIT](TORCH_HCCL_BLOCKING_WAIT.md) is enabled, no Watchdog is created, and heartbeat monitoring is not started through this entry either.

> [!NOTE]
>
> - Setting it to 0 does not disable FR memory recording; however, because no monitoring thread is created, this thread does not check the heartbeat or handle named pipe requests.
> - Set it before creating process groups. You are advised to configure it uniformly before starting each rank process. Modifying the environment variable during training does not switch the existing monitoring thread.
> - After monitoring is disabled, if the Watchdog itself is stuck, this thread no longer terminates the process as a fallback. After monitoring is enabled, diagnostic processing, underlying APIs, and thread scheduling may affect the exit time.

## Configuration Example

Enable only Watchdog heartbeat monitoring and not automatic fault dumping:

```bash
export TORCH_HCCL_BLOCKING_WAIT=0
export TORCH_HCCL_ENABLE_MONITORING=1
export TORCH_HCCL_DUMP_ON_TIMEOUT=0
export TORCH_HCCL_HEARTBEAT_TIMEOUT_SEC=600
```

To enable automatic fault dumping, you also need to enable [TORCH_HCCL_DUMP_ON_TIMEOUT](TORCH_HCCL_DUMP_ON_TIMEOUT.md) and set [TORCH_FR_BUFFER_SIZE](TORCH_FR_BUFFER_SIZE.md) to a positive integer.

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
<!-- npu="950" id4 -->
- <term>Ascend 950DT products</term>
<!-- end id4 -->
