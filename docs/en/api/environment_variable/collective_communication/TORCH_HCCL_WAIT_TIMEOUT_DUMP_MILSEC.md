# TORCH\_HCCL\_WAIT\_TIMEOUT\_DUMP\_MILSEC

## Function Description

When HCCL is used as the communication backend, this environment variable configures the wait time for regular automatic fault dumping. The unit is milliseconds. The default value is 15000 in TorchNPU 2.15.0, that is, 15 seconds. You are advised to set a positive integer.

After the Watchdog sends a Work fault dump request, it waits 4 times the configured value, which is 60 seconds by default, before continuing with subsequent error handling. After the heartbeat monitoring thread initiates an asynchronous dump, it waits for the dump result according to the configured value in each round, up to 15 seconds by default.

The Watchdog broadcasts requests and waits extra time for this fault dump path only when both monitoring and regular automatic fault dumping are enabled.

If the first asynchronous dump does not complete successfully, the monitoring thread attempts a second round of dump that does not include the call stacks of FR entries, and uses this wait time again.

For dump prerequisites and offline analysis, see [Flight Recorder](../../../developer_notes/fault_diagnosis/flight_recorder.md).

> [!NOTE]
>
> - A wait timeout does not cancel the previous dump task. This value does not limit the total execution time of the collection thread, nor is it the total time budget for diagnosis, resource cleanup, and process exit.
> - Set it before creating process groups. You are advised to configure it uniformly before each rank starts.
> - If the value is too small, subsequent error handling may start before the dump is complete. A large value also cannot guarantee that the dump eventually completes when underlying APIs or I/O are stuck.
> - To disable regular automatic dumping, use [TORCH_HCCL_DUMP_ON_TIMEOUT](TORCH_HCCL_DUMP_ON_TIMEOUT.md)=0. Do not set this variable to 0 as a substitute for the switch.
> - If there is a large amount of diagnostic data, you can adjust the value based on the actual collection duration. For example, when it is set to 60000, the monitoring thread waits up to 60 seconds in each round, and the Watchdog reserves 240 seconds. Increasing this value may also delay subsequent fault handling.

## Configuration Example

Set the wait time for regular automatic fault dumping to the default 15000 milliseconds:

```bash
export TORCH_HCCL_BLOCKING_WAIT=0
export TORCH_HCCL_ENABLE_MONITORING=1
export TORCH_HCCL_DUMP_ON_TIMEOUT=1
export TORCH_FR_BUFFER_SIZE=2000
export TORCH_HCCL_WAIT_TIMEOUT_DUMP_MILSEC=15000
```

## Usage Constraints

In versions earlier than TorchNPU 2.15.0, the default value of this environment variable is 60000, that is, 60 seconds.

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
