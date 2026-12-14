# TORCH\_HCCL\_COORD\_CHECK\_MILSEC

## Function Description

When HCCL is used as the communication backend, this environment variable configures the polling interval at which the global process group heartbeat monitoring thread checks shared diagnostic requests and valid named pipes. The unit is milliseconds. The default value is 1000, that is, 1 second. You are advised to set a positive integer.

How this interval takes effect depends on the monitoring scenario:

- When automatic dump is enabled, the global process group monitoring thread checks local and remote fault requests and early collection requests at this interval. However, Store queries are also limited by conditions such as the latest queue progress and elapsed time, so they cannot be guaranteed to execute in every round.

- When automatic dump is disabled, if a valid named pipe is configured and the FR buffer is greater than 0, manual named pipe requests are still polled at this interval. If there is no valid named pipe, the thread may wait at the heartbeat timeout interval instead.

To avoid repeated polling by multiple process groups in the same process, shared diagnostic signals and pipes are handled by the global process group monitoring thread, while the Work check queue of each process group remains independent. Therefore, configuring the default value 1000 only means that a monitoring thread that meets the conditions wakes up once per second to check, not that a dump is performed once per second. For the complete relationship between dump requests and heartbeat checks, see [Watchdog](../../../developer_notes/fault_diagnosis/watchdog.md).

> [!NOTE]
>
> - This variable does not start the monitoring thread. [TORCH_HCCL_ENABLE_MONITORING](TORCH_HCCL_ENABLE_MONITORING.md) must be enabled first; otherwise, there is no corresponding polling.
> - Set it before creating process groups. You are advised to configure it uniformly before each rank starts.
> - Shortening the interval may speed up request responses, but it also increases thread wake-ups and, when conditions are met, the frequency of Store queries.

## Configuration Example

Check coordinated dump requests at the default 1-second interval:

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
