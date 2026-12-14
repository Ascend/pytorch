# TORCH\_HCCL\_EXTRA\_DUMP\_ON\_EXEC

## Function Description

When HCCL is used as the communication backend, this environment variable controls whether the Watchdog attempts an extra collection of a diagnostic snapshot at the standard exception exit. This path can cover situations that may not go through the regular dump request, such as an asynchronous error detected by the communicator pre-check and the failure of the asynchronous error query API itself.

- 0: Does not add extra collection at the exception exit.
- 1: After the Watchdog captures a standard exception, attempts to broadcast a diagnostic request and collect a snapshot on the current rank.

The default value is 0.

> [!NOTE]
>
> - Local extra collection does not depend on `TORCH_HCCL_ENABLE_MONITORING` or `TORCH_HCCL_DUMP_ON_TIMEOUT` being enabled.
> - Even if the valid value of the local FR buffer is 0, a broadcast request is still attempted. No FR data file is generated locally, but Python thread call stacks may be collected. Whether other ranks can respond to the request depends on their respective monitoring and regular dump configurations as well as the execution timing.
> - This variable is read at the Watchdog exception exit. You are advised to configure it uniformly before starting the training process. Faults that do not enter this exception exit cannot be collected even if the environment variable is configured. Communication entries in the extra dump file do not contain the `frames` field, that is, the call stack at the time each communication is initiated. The Watchdog still attempts to write the Python thread call stack at the time of the dump to a separate file.
> - After the Watchdog captures an exception, it dumps synchronously in the current thread and continues to handle the exception after returning. Whether the extra collection can generate a dump file depends on the collection and write conditions at that time, and it is not limited by the single asynchronous wait time of `TORCH_HCCL_WAIT_TIMEOUT_DUMP_MILSEC`. When collection or I/O is blocked, the exception exit may be delayed.
> - An existing diagnostic request may cause the extra collection to be skipped, and other collection tasks may run concurrently. Therefore, it cannot be guaranteed that the current rank or all ranks generate files.
> - This path preserves the original communication error and the existing state saving process. It cannot be guaranteed that the collection succeeds, and it does not fix a synchronous submission failure or the event lifecycle limit in `NoHandling` mode. For details, see [Flight Recorder](../../../developer_notes/fault_diagnosis/flight_recorder.md).

## Configuration Example

```bash
export TORCH_HCCL_EXTRA_DUMP_ON_EXEC=1
export TORCH_FR_BUFFER_SIZE=2000
```

If other ranks need to respond to the broadcast request, the following variables also need to be configured on those ranks:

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
