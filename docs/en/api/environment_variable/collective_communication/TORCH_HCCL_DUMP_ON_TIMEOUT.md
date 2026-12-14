# TORCH\_HCCL\_DUMP\_ON\_TIMEOUT

## Function Description

When HCCL is used as the communication backend, this environment variable controls whether to attempt a regular automatic FR dump during the diagnostic process for a Work error, a communication timeout, or a Watchdog heartbeat stall. The default value is 0.

- Set to "0": does not enable regular automatic FR dumping.

- Set to "1": enables regular automatic FR dumping, which requires heartbeat monitoring and a valid FR buffer to be configured at the same time.

After both this variable and heartbeat monitoring are enabled, a Work error or timeout triggers a fault dump request. After the heartbeat monitoring thread of the global process group handles a local or remote fault request, it terminates the current process if no stop request is received. This path also takes effect when the asynchronous error handling mode is 0 or 2. A Watchdog heartbeat stall also enters fault diagnosis.

A Work that does not complete for a long time may also trigger an early collection. The monitoring thread handles the early collection request asynchronously and then continues monitoring.

`TORCH_HCCL_WAIT_TIMEOUT_DUMP_MILSEC` defaults to 15000 milliseconds, that is, 15 seconds. The monitoring thread waits for the asynchronous dump result according to this value in each round. After the Watchdog broadcasts a fault dump signal, it waits 4 times this value, which is 60 seconds by default.

If the first asynchronous dump does not complete successfully, the monitoring thread attempts another round of dump that does not include the call stacks of FR entries. The previous task may not have been canceled yet.

> [!NOTE]
>
> - Setting it to 1 does not enable FR recording. Regular automatic FR dumping requires [TORCH_HCCL_ENABLE_MONITORING](TORCH_HCCL_ENABLE_MONITORING.md)=1 and the value of [TORCH_FR_BUFFER_SIZE](TORCH_FR_BUFFER_SIZE.md) to be configured as a positive integer.
> - Manual pipe dumping does not depend on this variable being enabled, but it still requires valid monitoring, FR buffer, and pipe configurations. The extra collection at the local exception exit controlled by [TORCH_HCCL_EXTRA_DUMP_ON_EXEC](TORCH_HCCL_EXTRA_DUMP_ON_EXEC.md) is also independent of this variable.
> - Set it before creating process groups. You are advised to configure it uniformly before each rank starts. Whether a remote rank can respond to requests also depends on the configuration and execution status of that rank.
> - Paths such as the failure of the asynchronous error query API itself and an exception in the communicator pre-check may not go through the regular automatic dump request. To attempt an extra collection at the Watchdog standard exception exit, you can separately configure `TORCH_HCCL_EXTRA_DUMP_ON_EXEC=1`.
> - Situations such as the unavailability of the Store, blocked device APIs or I/O, and early process exit may cause missing files. Dump files cannot be guaranteed to be generated on all ranks.

## Configuration Example

Set the following variables before each rank starts and start HCCL training as usual:

```bash
umask 077
mkdir -p ./trace_dir
export TORCH_HCCL_BLOCKING_WAIT=0
export TORCH_HCCL_ENABLE_MONITORING=1
export TORCH_HCCL_DUMP_ON_TIMEOUT=1
export TORCH_FR_BUFFER_SIZE=2000
export TORCH_FR_DUMP_TEMP_FILE="$PWD/trace_dir/comm_lib_trace_rank_"
```

In the default static file name mode, the FR main file appends the rank to the specified prefix, for example, `comm_lib_trace_rank_0`. For the output path and analysis method, see [Flight Recorder](../../../developer_notes/fault_diagnosis/flight_recorder.md).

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
