# TORCH\_HCCL\_COORD\_CHECK\_MILSEC

## Function Description

When using HCCL as the communication backend, this environment variable configures the polling interval at which the heartbeat monitoring thread of the global process group checks shared diagnosis requests and valid named pipes. The unit is milliseconds, and the default value is 1000, that is, 1 second. You are advised to configure a positive integer.

The actual effect of this interval depends on the monitoring scenario:

- When automatic dumping is enabled, the global process group monitoring thread checks local and remote fault requests and early collection requests at this interval. However, Store queries are also restricted by conditions such as the latest queue progress and elapsed time, and cannot be guaranteed to be executed in every round.

- When automatic dumping is disabled, if a valid named pipe is configured and the buffer size of the [Flight Recorder (FR)](../../../developer_notes/fault_diagnosis/flight_recorder.md) is greater than 0, manual named pipe requests are still polled at this interval. If no valid named pipe exists, the thread may instead wait at the heartbeat timeout interval.

To prevent multiple process groups in the same process from polling repeatedly, shared diagnosis signals and pipes are processed uniformly by the global process group monitoring thread, while the Work check queues of each process group remain independent. Therefore, when the default value 1000 is configured, it only means that a monitoring thread that meets the conditions wakes up once per second to check, not that dumping is performed once per second. For the complete relationship between dump requests and heartbeat checks, see [Watchdog](../../../developer_notes/fault_diagnosis/watchdog.md).

> [!NOTE]
>
> - This variable does not start the monitoring thread. [TORCH_HCCL_ENABLE_MONITORING](TORCH_HCCL_ENABLE_MONITORING.md) must be enabled first; otherwise, there is no corresponding polling.
> - It should be set before the process group is created. You are advised to configure it uniformly before each rank starts.
> - Shortening the interval may speed up request responses, but it also increases the frequency of thread wake-ups and Store queries when conditions are met.

## Configuration Example

Checks coordinated dump requests at the default 1-second interval:

```bash
export TORCH_HCCL_BLOCKING_WAIT=0
export TORCH_HCCL_ENABLE_MONITORING=1
export TORCH_HCCL_DUMP_ON_TIMEOUT=1
export TORCH_FR_BUFFER_SIZE=2000
export TORCH_HCCL_COORD_CHECK_MILSEC=1000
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
