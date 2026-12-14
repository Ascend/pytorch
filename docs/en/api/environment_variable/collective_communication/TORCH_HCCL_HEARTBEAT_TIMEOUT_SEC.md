# TORCH\_HCCL\_HEARTBEAT\_TIMEOUT\_SEC

## Function Description

When HCCL is used as the communication backend and heartbeat monitoring is enabled, this environment variable configures the time interval for checking Watchdog heartbeat progress. If the monitoring thread observes no change in the heartbeat counter between adjacent checks, it determines that the Watchdog may be stuck and enters diagnostic and exit processing. The unit is seconds. The default value is 600, that is, 10 minutes. You are advised to set a positive integer.

It checks whether the Watchdog still makes progress, not how many seconds a single communication must complete within. A normally running Watchdog updates the heartbeat even if the Work queue is empty.

After a fault occurs, the heartbeat monitoring thread continues to wait after completing diagnosis, for at most the number of seconds specified by this variable, to leave time for Desync report generation or process group teardown. During the wait, if a request to stop the heartbeat monitoring thread is received, the wait ends early.

> [!NOTE]
>
> - This configuration participates in heartbeat checks only after the heartbeat monitoring thread is started. `TORCH_HCCL_ENABLE_MONITORING` defaults to 0, and setting only the heartbeat timeout does not start the monitoring thread.
> - Set it before creating process groups. You are advised to configure it uniformly before each rank starts.
> - Do not set this value too small. It may take a long time for the Watchdog to process underlying API calls or diagnostic tasks. If the heartbeat is not updated within the set time, the monitoring thread may mistakenly consider the Watchdog stuck.

## Configuration Example

Check the Watchdog heartbeat at the default 600-second interval:

```bash
export TORCH_HCCL_BLOCKING_WAIT=0
export TORCH_HCCL_ENABLE_MONITORING=1
export TORCH_HCCL_HEARTBEAT_TIMEOUT_SEC=600
```

To attempt to generate an FR main file during heartbeat fault diagnosis, you also need to enable [TORCH_HCCL_DUMP_ON_TIMEOUT](TORCH_HCCL_DUMP_ON_TIMEOUT.md) and set [TORCH_FR_BUFFER_SIZE](TORCH_FR_BUFFER_SIZE.md) to a positive integer.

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
