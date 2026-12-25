# TORCH\_HCCL\_WAIT\_TIMEOUT\_DUMP\_MILSEC

## Function Description

When using HCCL as the communication backend, this environment variable configures the waiting time for regular automatic fault dump. The unit is millisecond (ms). The default value is 15000 in TorchNPU 2.15.0, that is, 15 seconds. It is recommended to configure a positive integer.

After the Watchdog sends a Work fault dump request, it waits for 4 times the configured value (60 seconds by default) before continuing subsequent error handling. After the heartbeat monitoring thread initiates an asynchronous dump, it waits for the dump result by the configured value in each round, for up to 15 seconds by default.

The Watchdog broadcasts the request and waits additionally for this fault dump path only when both monitoring and regular automatic fault dump are enabled.

If the first-round asynchronous dump does not complete successfully, the monitoring thread attempts a second-round dump that does not include FR entry call stacks, and uses this waiting time again.

For dump prerequisites and offline analysis, see [Flight Recorder](../../../developer_notes/fault_diagnosis/flight_recorder.md).

> [!NOTE]
>
> - A wait timeout does not cancel the previous dump task. This value does not limit the total execution time of the collection thread, nor is it the total time budget for diagnosis, resource cleanup, and process exit.
> - Set this environment variable before the process group is created. You are advised to configure it uniformly before each Rank starts.
> - A too-small value may cause subsequent error handling to start before the dump completes; a large value also does not guarantee that the dump can finally complete when the underlying interface or I/O is stuck.
> - To disable regular automatic dump, use [TORCH_HCCL_DUMP_ON_TIMEOUT](TORCH_HCCL_DUMP_ON_TIMEOUT.md)=0. Do not set this variable to 0 in place of the switch.
> - If there is a large amount of diagnosis data, adjust the value based on the actual collection time. For example, when it is set to 60000, the monitoring thread waits for up to 60 seconds per round, and the Watchdog reserves 240 seconds. Increasing this value may also delay subsequent fault handling.

## Configuration Example

Set the waiting time for regular automatic fault dump to the default 15000 milliseconds:

```bash
# Disable blocking wait to use Watchdog.
export TORCH_HCCL_BLOCKING_WAIT=0
# Enable HCCL heartbeat monitoring.
export TORCH_HCCL_ENABLE_MONITORING=1
# Enable regular automatic FR dumping.
export TORCH_HCCL_DUMP_ON_TIMEOUT=1
# Enable the flight recorder and set the buffer capacity to 2000 records.
export TORCH_FR_BUFFER_SIZE=2000
export TORCH_HCCL_WAIT_TIMEOUT_DUMP_MILSEC=15000
```

## Usage Constraints

The default value of this environment variable is 60000 (60 seconds) in versions earlier than TorchNPU 2.15.0.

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
