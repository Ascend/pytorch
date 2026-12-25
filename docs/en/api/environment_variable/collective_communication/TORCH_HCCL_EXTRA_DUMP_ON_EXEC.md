# TORCH\_HCCL\_EXTRA\_DUMP\_ON\_EXEC

## Function Description

When using HCCL as the communication backend, this environment variable controls whether the Watchdog additionally attempts to collect a diagnosis snapshot at the standard abnormal exit. This path can cover situations that may not go through regular dump requests, such as asynchronous errors found in communicator prechecks and failures of the asynchronous error query interface itself.

- 0: Does not add extra collection at the abnormal exit.
- 1: After the Watchdog captures a standard exception, it attempts to broadcast a diagnosis request and collect a snapshot on the current rank.

Default value: 0.

> [!NOTE]
>
> - Local extra collection does not depend on `TORCH_HCCL_ENABLE_MONITORING` or `TORCH_HCCL_DUMP_ON_TIMEOUT` being enabled.
> - Even if the effective value of the local FR buffer is 0, a broadcast request is still attempted. No FR data file is generated locally, but Python thread call stacks may be collected. Whether other ranks can respond to the request depends on their own monitoring, regular dump configurations, and execution timing.
> - This variable is read at the Watchdog abnormal exit. You are advised to configure it uniformly before starting the training process. Faults that do not enter this abnormal exit cannot be collected even if the environment variable is configured. Communication entries in extra dump files do not contain the `frames` field, that is, the call stacks at the initiation of each communication. The Watchdog still attempts to write the Python thread call stacks at the time of dumping to a separate file.
> - After the Watchdog captures an exception, it dumps synchronously in the current thread and continues processing the exception after returning. Whether the extra collection can generate dump files depends on the collection and write conditions at the time and is not limited by the single asynchronous wait time of `TORCH_HCCL_WAIT_TIMEOUT_DUMP_MILSEC`. When collection or I/O is blocked, abnormal exit may be delayed.
> - Existing diagnosis requests may cause the extra collection to be skipped, and other collection tasks may run concurrently. Therefore, it cannot be guaranteed that the current rank or all ranks generate files.
> - This path retains the original communication error and existing state saving processes. It cannot guarantee that collection always succeeds and does not fix the event lifecycle restrictions in synchronous submission failures or `NoHandling` mode. For details, see [Flight Recorder](../../../developer_notes/fault_diagnosis/flight_recorder.md).

## Configuration Example

```bash
export TORCH_HCCL_EXTRA_DUMP_ON_EXEC=1
export TORCH_FR_BUFFER_SIZE=2000
```

To have other ranks respond to the broadcast request, also configure the following on these ranks:

```bash
export TORCH_HCCL_ENABLE_MONITORING=1
export TORCH_HCCL_DUMP_ON_TIMEOUT=1
```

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
