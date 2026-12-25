# TORCH\_HCCL\_ENABLE\_MONITORING

## Function Description

When using HCCL as the communication backend, this environment variable controls whether to start the heartbeat monitoring thread (HeartbeatMonitor) of the Watchdog. This thread checks whether the Watchdog heartbeat is continuously updated and processes FR dump requests that meet the configuration conditions. The default value is 0.

- When set to "0": The heartbeat monitoring thread is not started.

- When set to "1": The heartbeat monitoring thread is started.

This variable does not control whether the Watchdog thread is started. When set to 0, the Watchdog can still check the error, timeout, and completion states of communication tasks according to the existing startup conditions.

After monitoring is enabled, if continuous checks observe no progress in the Watchdog heartbeat, the diagnosis process is entered, and the process is terminated if no stop request is received. Training does not continue with only an alert printed.

The heartbeat check interval is controlled by `TORCH_HCCL_HEARTBEAT_TIMEOUT_SEC`, with a default of 600 seconds. It monitors whether the Watchdog thread is still making progress. It is not the execution timeout of a single communication operation, nor a strict total time limit from a fault to process exit.

Even if the Work queue is empty, a normally running Watchdog still updates the heartbeat.

The monitoring thread starts from the Watchdog running entry. After [TORCH_HCCL_BLOCKING_WAIT](TORCH_HCCL_BLOCKING_WAIT.md) is enabled, no Watchdog is created, and heartbeat monitoring is not started through this entry.

> [!NOTE]
>
> - Setting the variable to 0 does not disable FR memory recording. However, because no monitoring thread is created, the thread does not check heartbeats or process named pipe requests.
> - It should be set before the process group is created. You are advised to configure it uniformly before starting each rank process. Modifying the environment variable during training does not switch the existing monitoring thread.
> - After monitoring is disabled, if the Watchdog itself is stuck, this thread no longer terminates the process as a fallback. After monitoring is enabled, diagnosis processing, underlying interfaces, and thread scheduling may affect the exit time.

## Configuration Example

Enables only Watchdog heartbeat monitoring and does not enable automatic fault dumping:

```bash
export TORCH_HCCL_BLOCKING_WAIT=0
export TORCH_HCCL_ENABLE_MONITORING=1
export TORCH_HCCL_DUMP_ON_TIMEOUT=0
export TORCH_HCCL_HEARTBEAT_TIMEOUT_SEC=600
```

To enable automatic fault dumping, also enable [TORCH_HCCL_DUMP_ON_TIMEOUT](TORCH_HCCL_DUMP_ON_TIMEOUT.md) and set [TORCH_FR_BUFFER_SIZE](TORCH_FR_BUFFER_SIZE.md) to a positive integer.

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
