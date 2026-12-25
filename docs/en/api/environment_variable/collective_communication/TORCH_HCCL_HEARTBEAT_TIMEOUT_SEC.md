# TORCH\_HCCL\_HEARTBEAT\_TIMEOUT\_SEC

## Function Description

When using HCCL as the communication backend and enabling heartbeat monitoring, this environment variable configures the interval for checking the Watchdog heartbeat progress. When the monitoring thread does not observe heartbeat count changes between adjacent checks, it determines that the Watchdog may be stuck and enters diagnosis and exit handling. The unit is second (s). The default value is 600, that is, 10 minutes. It is recommended to configure a positive integer.

It checks whether the Watchdog is still making progress, not how many seconds a single communication must complete within. A normally running Watchdog updates the heartbeat even when the Work queue is empty.

After a fault occurs, the heartbeat monitoring thread continues to wait after completing diagnosis, for up to the number of seconds specified by this variable, leaving time for Desync report generation or process group shutdown. During the wait, if a request to stop the heartbeat monitoring thread is received, the wait ends early.

> [!NOTE]
>
> - This configuration participates in heartbeat checks only after the heartbeat monitoring thread is started. `TORCH_HCCL_ENABLE_MONITORING` defaults to 0. Setting only the heartbeat timeout does not start the monitoring thread.
> - Set this environment variable before the process group is created. You are advised to configure it uniformly before each Rank starts.
> - Do not set this value too small. The Watchdog may take a long time to process underlying interface calls or diagnosis tasks. If the heartbeat is not updated within the set time, the monitoring thread may mistakenly consider the Watchdog stuck.

## Configuration Example

Check the Watchdog heartbeat at the default interval of 600 seconds:

```bash
# Disable blocking wait to use Watchdog.
export TORCH_HCCL_BLOCKING_WAIT=0
# Enable HCCL heartbeat monitoring.
export TORCH_HCCL_ENABLE_MONITORING=1
export TORCH_HCCL_HEARTBEAT_TIMEOUT_SEC=600
```

To attempt to generate the FR main file during heartbeat fault diagnosis, also enable [TORCH_HCCL_DUMP_ON_TIMEOUT](TORCH_HCCL_DUMP_ON_TIMEOUT.md) and set [TORCH_FR_BUFFER_SIZE](TORCH_FR_BUFFER_SIZE.md) to a positive integer.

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
