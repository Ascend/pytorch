# TORCH\_HCCL\_DUMP\_ON\_TIMEOUT

## Function Description

When using HCCL as the communication backend, this environment variable controls whether to attempt a regular automatic FR dump in the diagnosis process of Work exceptions, communication timeouts, or Watchdog heartbeat stalls. The default value is 0.

- When set to "0": Regular automatic FR dump is not enabled.

- When set to "1": Regular automatic FR dump is enabled. Heartbeat monitoring and a valid FR buffer must be configured at the same time.

After this variable and heartbeat monitoring are enabled at the same time, a Work exception or timeout triggers a fault dump request. After the heartbeat monitoring thread of the global process group processes a local or remote fault request, it terminates the current process if no stop request is received. This path also takes effect when the asynchronous error handling mode is 0 or 2. Watchdog heartbeat stalls also enter fault diagnosis.

A Work that has not completed for a long time may also trigger early collection. The monitoring thread processes early collection requests asynchronously and then continues monitoring.

The default value of `TORCH_HCCL_WAIT_TIMEOUT_DUMP_MILSEC` is 15000 milliseconds, that is, 15 seconds. In each round, the monitoring thread waits for the asynchronous dump result for this duration. After the Watchdog broadcasts a fault dump signal, it waits for 4 times this value, with a default wait of 60 seconds.

If the first round of asynchronous dumping is not completed successfully, the monitoring thread attempts another round of dumping that does not include the call stacks of FR entries. The previous round of tasks may not have been cancelled.

> [!NOTE]
>
> - Setting the variable to 1 does not enable FR recording. Regular automatic FR dump requires [TORCH_HCCL_ENABLE_MONITORING](TORCH_HCCL_ENABLE_MONITORING.md)=1 and a positive integer configured for [TORCH_FR_BUFFER_SIZE](TORCH_FR_BUFFER_SIZE.md).
> - Manual pipe dumping does not depend on this variable being enabled, but valid monitoring, FR buffer, and pipe configurations are still required. The extra collection at local abnormal exits controlled by [TORCH_HCCL_EXTRA_DUMP_ON_EXEC](TORCH_HCCL_EXTRA_DUMP_ON_EXEC.md) is also independent of this variable.
> - It should be set before the process group is created. You are advised to configure it uniformly before each rank starts. Whether remote ranks can respond to the request also depends on the configuration and execution state of the corresponding rank.
> - Paths such as failures of the asynchronous error query interface itself and exceptions in communicator prechecks may not go through regular automatic dump requests. If you need to additionally attempt collection at the standard Watchdog abnormal exit, you can configure `TORCH_HCCL_EXTRA_DUMP_ON_EXEC=1` separately.
> - Store unavailability, device interface or I/O blocking, early process exit, and other situations may cause missing files. It cannot be guaranteed that all ranks generate dump files.

## Configuration Example

Set the following variables before each rank starts, and start HCCL training in the original way:

```bash
# Restrict the default access permissions of newly created files and directories, and create the dump directory.
umask 077
mkdir -p ./trace_dir
# Disable blocking wait to use Watchdog.
export TORCH_HCCL_BLOCKING_WAIT=0
# Enable HCCL heartbeat monitoring.
export TORCH_HCCL_ENABLE_MONITORING=1
# Enable regular automatic FR dumping.
export TORCH_HCCL_DUMP_ON_TIMEOUT=1
# Enable the flight recorder and set the buffer capacity to 2000 records.
export TORCH_FR_BUFFER_SIZE=2000
export TORCH_FR_DUMP_TEMP_FILE="$PWD/trace_dir/comm_lib_trace_rank_"
```

In the default static file name mode, the FR main file appends the rank to the specified prefix, for example, `comm_lib_trace_rank_0`. For output paths and analysis methods, see [Flight Recorder](../../../developer_notes/fault_diagnosis/flight_recorder.md).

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
