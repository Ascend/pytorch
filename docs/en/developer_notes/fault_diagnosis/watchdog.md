# WatchDog

## Introduction

WatchDog is a background thread that asynchronously checks communication progress. It tracks submitted communication tasks (Work), checks HCCL asynchronous errors, communication timeouts, and execution status, and records diagnostic information, cleans up communicators, or terminates the current training process as configured.

WatchDog runs in the same process as the training code and is not a standalone monitoring process. Each `ProcessGroupHCCL` that meets the startup conditions has its own WatchDog thread; when a single training process creates multiple HCCL process groups, multiple WatchDog threads may exist.

The heartbeat monitoring thread (HeartbeatMonitor) checks whether WatchDog itself is still making progress and handles diagnostic dump requests. The Flight Recorder (FR) saves communication records. The three components serve different purposes:

| Component | Main responsibility | Current default behavior |
| --- | --- | --- |
| WatchDog | Polls the Work queue, checks communication errors and timeouts, and notifies communication results. | Started when HCCL error checking is enabled and blocking wait is not enabled. |
| Heartbeat monitoring thread | Checks the WatchDog heartbeat and responds to automatic diagnostics and manual pipe requests. | Not started. Set `TORCH_HCCL_ENABLE_MONITORING=1` to start it. |
| FR | Saves communication records in an in-memory ring buffer and dumps them on request. | Recording is disabled by default. Set `TORCH_FR_BUFFER_SIZE` to a positive integer to enable it. |

This document describes the implementation of WatchDog and HeartbeatMonitor. For FR fields, output files, and offline analysis methods, see [Flight Recorder](flight_recorder.md).

## Application Scenarios

- **Communication monitoring during normal training**: WatchDog continuously checks the execution status, asynchronous errors, and timeouts of enqueued communication tasks, and updates progress and performs related wrap-up after tasks complete normally.
- **WatchDog running status monitoring**: After heartbeat monitoring is enabled, the monitoring thread continuously checks whether WatchDog is still making progress; even when there are temporarily no communication tasks, a normally running WatchDog updates its heartbeat.
- **Communication anomaly and timeout handling**: When a rank does not participate in communication, or an anomaly occurs in HCCL, the device, or the link, the error is recorded and diagnostics, cleanup, or exit are performed as configured.
- **Multi-rank communication consistency troubleshooting**: When communication call order or other aspects are inconsistent, Desync diagnostics and FR records are used to compare the progress of each rank and help locate the cause.
- **Communication record export**: FR saves the most recent communication operations, execution status, call stacks, and other records for analyzing the communication progress and anomaly locations of each rank. After the corresponding configuration is enabled, export is automatically attempted when a communication anomaly, timeout, or WatchDog heartbeat stall occurs, and can also be manually triggered through a named pipe during training; the WatchDog exception exit also supports independently configured additional export.
- **Communication status saving**: After `TORCH_HCCL_STATUS_SAVE_ENABLE` is enabled, the HCCL process group status is saved at the configured interval during normal training, and on-site information is attempted to be saved on some anomaly or exit paths to help analyze communication progress and faults. The save directory is specified by `TORCH_HCCL_STATUS_SAVE_PATH`, and the periodic save interval is controlled by `TORCH_HCCL_STATUS_SAVE_INTERVAL`.

## Usage Guide

### Basic Configuration and Default Values

Configure the environment variables before starting the training process and initializing the HCCL process group.

**Table 1** Basic WatchDog and heartbeat monitoring configuration

| Environment Variable | Default Value | Description |
| --- | --- | --- |
| [TORCH_HCCL_ASYNC_ERROR_HANDLING](../../api/environment_variable/collective_communication/TORCH_HCCL_ASYNC_ERROR_HANDLING.md) | 3 | Work anomaly handling policy, supporting 0, 1, 2, and 3. See Table 2 for details. |
| [TORCH_HCCL_BLOCKING_WAIT](../../api/environment_variable/collective_communication/TORCH_HCCL_BLOCKING_WAIT.md) | 0 | When set to 1, host-side blocking wait is performed when the user calls the Work wait API; no WatchDog thread is created and heartbeat monitoring is not started. |
| [TORCH_HCCL_ENABLE_MONITORING](../../api/environment_variable/collective_communication/TORCH_HCCL_ENABLE_MONITORING.md) | 0 | Whether to start the heartbeat monitoring thread. When set to 0, the thread is not started. |
| [TORCH_HCCL_DUMP_ON_TIMEOUT](../../api/environment_variable/collective_communication/TORCH_HCCL_DUMP_ON_TIMEOUT.md) | 0 | Whether to enable regular automatic FR dumps for Work anomalies, communication timeouts, and heartbeat stall diagnostics. Disabled by default. |
| [TORCH_HCCL_DESYNC_DEBUG](../../api/environment_variable/collective_communication/TORCH_HCCL_DESYNC_DEBUG.md) | 0 | Records the communication progress of each rank and attempts to generate a Desync report on Work timeout. `TORCH_DISTRIBUTED_DEBUG=DETAIL` also enables the related diagnostics. Disabled by default. |
| [TORCH_HCCL_EXTRA_DUMP_ON_EXEC](../../api/environment_variable/collective_communication/TORCH_HCCL_EXTRA_DUMP_ON_EXEC.md) | 0 | After WatchDog catches a standard exception, additionally attempts to broadcast a diagnostic request and collect a local snapshot. Disabled by default. |
| [TORCH_HCCL_STATUS_SAVE_ENABLE](../../api/environment_variable/collective_communication/TORCH_HCCL_STATUS_SAVE_ENABLE.md) | 0 | Whether to save the HCCL process group status. It is used in WatchDog periodic checks and fault handling; the output is not an FR file. |
| [TORCH_HCCL_STATUS_SAVE_PATH](../../api/environment_variable/collective_communication/TORCH_HCCL_STATUS_SAVE_PATH.md) | `/tmp` | Directory for saving status files. Takes effect only when status saving is enabled. |
| [TORCH_HCCL_STATUS_SAVE_INTERVAL](../../api/environment_variable/collective_communication/TORCH_HCCL_STATUS_SAVE_INTERVAL.md) | 2 seconds | Time threshold for periodic saving; the actual disk write timing is also affected by WatchDog polling. When set to a value less than or equal to 0, it falls back to 2 seconds. Takes effect only when status saving is enabled. |

> [!NOTE]
> The old names `HCCL_ASYNC_ERROR_HANDLING`, `HCCL_BLOCKING_WAIT`, and `HCCL_DESYNC_DEBUG` are still supported. When both old and new names are set, the corresponding `TORCH_HCCL_*` name takes precedence. It is recommended that new scripts use the new names uniformly.

### Selecting an Asynchronous Error Handling Policy

**Table 2** Error handling modes of the Work anomaly branch

| Value | Mode | Clean up communicator | Throw an exception in this branch |
| --- | --- | --- | --- |
| 0 | `NoHandling` | No | No, but eligible Work is still tracked, and errors and results are recorded. |
| 1 | `TearDown` | Yes. Attempts to clean up the errored Work and the communicators related to the process group. | Yes |
| 2 | `CleanUpOnly` | Yes. Attempts to clean up the related communicators. | No |
| 3 (default) | `SkipCleanUp` | Skips communicator cleanup in this branch | Yes |

The throw behavior in the table is also processed by the WatchDog outer rethrow policy. Modes 1 and 3 terminate the process under the default outer configuration; modes 0 and 2 do not mean the process will never exit in the event of any fault—heartbeat monitoring and other anomaly paths may still terminate the process.

In non-blocking wait mode, if Desync diagnostics is enabled and the asynchronous error handling mode is 0, the process group changes its own asynchronous error handling policy to mode 3 (`SkipCleanUp`) during initialization and prints `Enabling TORCH_HCCL_ASYNC_ERROR_HANDLING.`. In this case, when handling Work anomalies, WatchDog skips communicator cleanup in this branch and throws an exception.

### Distinguishing the Types of Timeout

**Table 3** Timeout and polling configuration

| Configuration | Unit and default behavior | Control scope |
| --- | --- | --- |
| `init_process_group(timeout=...)`, `new_group(timeout=...)` | Set using `datetime.timedelta`. When the HCCL backend is used and `timeout` is not specified, the default process group timeout is 30 minutes (1800 seconds). For the conditions under which the WatchDog timeout is adjusted, see below. | Sets the time that communication tasks are allowed to wait. The timer starts when a task is created; if the task is still not complete after the effective timeout, WatchDog reports a timeout. |
| [HCCL_CONNECT_TIMEOUT](https://gitcode.com/cann/hccl/blob/9.2.0/docs/en/user_guide/hccl_env/HCCL_CONNECT_TIMEOUT.md) | Seconds; default 120. | HCCL connection establishment wait time. |
| [HCCL_EXEC_TIMEOUT](https://gitcode.com/cann/hccl/blob/9.2.0/docs/en/user_guide/hccl_env/HCCL_EXEC_TIMEOUT.md) | Seconds; default 1836. | Underlying HCCL execution timeout. |
| [TORCH_HCCL_HEARTBEAT_TIMEOUT_SEC](../../api/environment_variable/collective_communication/TORCH_HCCL_HEARTBEAT_TIMEOUT_SEC.md) | Seconds; default 600. | Interval at which heartbeat monitoring checks WatchDog progress, and the extra wait time after diagnostics. |
| [TORCH_HCCL_WAIT_TIMEOUT_DUMP_MILSEC](../../api/environment_variable/collective_communication/TORCH_HCCL_WAIT_TIMEOUT_DUMP_MILSEC.md) | Milliseconds; default 15000 (15 seconds). | Timeout for the monitoring thread to wait for each asynchronous dump result. After WatchDog broadcasts a fault dump signal, it waits for 4 times this value, 60 seconds by default. |
| [TORCH_HCCL_COORD_CHECK_MILSEC](../../api/environment_variable/collective_communication/TORCH_HCCL_COORD_CHECK_MILSEC.md) | Milliseconds; default 1000. | Interval at which the global process group monitoring thread polls shared diagnostic requests and valid pipes. |

When the asynchronous error handling mode is 1 or 3 and the process group timeout is exactly 1800 seconds, the backend adjusts the watchdog timeout:

- If HCCL_EXEC_TIMEOUT is greater than 0, the WatchDog timeout is set to the HCCL execution timeout plus 1800 seconds.
- If HCCL_EXEC_TIMEOUT=0, indicating that HCCL execution has no timeout, the WatchDog timeout is also set to a very large value.
- If the process group timeout is not 1800 seconds, for example 300 seconds, the user setting is retained and the preceding adjustment is not performed.

### Advanced Diagnostics and Error Propagation

**Table 4** Advanced configuration

| Environment Variable | Default Value | Description |
| --- | --- | --- |
| [TORCH_HCCL_RETHROW_HCCL_ERRORS](../../api/environment_variable/collective_communication/TORCH_HCCL_RETHROW_HCCL_ERRORS.md) | 1 | Whether WatchDog continues to rethrow after catching a standard exception. When set to 0, rethrowing of the corresponding standard exception is suppressed and the WatchDog thread ends, but other paths may still terminate the process. |
| [TORCH_HCCL_TEARDOWN_ON_TIMEOUT](../../api/environment_variable/collective_communication/TORCH_HCCL_TEARDOWN_ON_TIMEOUT.md) | 0 | For exceptions in asynchronous error handling mode 1 or 3 that have gone through Work timeout handling, allows rethrowing even after general rethrowing is disabled. |
| [TORCH_HCCL_PROPAGATE_ERROR](../../api/environment_variable/collective_communication/TORCH_HCCL_PROPAGATE_ERROR.md) | 0 | Propagates the error source through the process group Store and sets the `REMOTE_ERROR` status on the remote side. |
| [TORCH_HCCL_LOG_CPP_STACK_ON_UNCLEAN_SHUTDOWN](../../api/environment_variable/collective_communication/TORCH_HCCL_LOG_CPP_STACK_ON_UNCLEAN_SHUTDOWN.md) | 1 | When the monitor enters fault diagnostics, attempts to output the current C++ thread stack if the C++ stack collector is registered. |

Generally, keeping the default rethrow behavior helps errors surface in a timely manner. Disabling rethrowing is intended for troubleshooting or recovery flows with a clear error takeover mechanism, and should not be used as a general way to keep faulty training running.

### Viewing Logs and Locating Anomalies

During troubleshooting, first retain the complete logs of all ranks, find the earliest device, HCCL, or user thread error, and then align them by process group and communication sequence. The timeouts subsequently reported by other ranks may be the result of the first fault.

**Table 5** Common logs and their meanings

| Log fragment | Meaning and troubleshooting direction |
| --- | --- |
| `Process group watchdog thread started!` | WatchDog of the corresponding process group has entered its running entry. |
| `Heartbeat monitor thread started!` | The corresponding heartbeat monitoring thread is running. Check the switch against the configuration logs. |
| `Watchdog caught collective operation timeout` | A communication has not completed after the set time. Check whether all ranks have called the corresponding communication, whether the operation order and tensor sizes are consistent, and whether any rank reported an error or exited early. |
| `remote error detected from rank` | A remote error is learned through the Store. Check the original logs of the source rank first. |
| `watchdog got stuck` | No progress is observed by the heartbeat. Check whether WatchDog is blocked on an NPU/HCCL API, a lock, or another call. |
| `Process group work ... dispatch timeout` | A warning about HCCL dispatch progress checking; it is not equivalent to a Work communication timeout. A subsequent `dispatch success` indicates that dispatch recovery has been observed. |
| `Could not acquire GIL within 300 ms` | The diagnostic thread did not complete the GIL acquisition check within the specified time; this is a clue that a GIL-related block may exist. |
| `Flight Recorder trace successfully dumped.` | The dump function has returned. With the default writer, confirm the disk write result using the `Finished writing Flight Recorder debug info to` log and the target file. |
| `Process group watchdog thread terminated with exception` | WatchDog caught an exception in its outer layer. |

At startup, the `PGHCCL Watchdog environments` and `HeartbeatMonitor environments` logs can help verify whether the configuration is as expected. Currently, this set of configurations is printed only by the global process group.

For the location, content, and cross-rank analysis commands of FR files, see [Flight Recorder](flight_recorder.md). If no file exists, check separately whether recording is enabled, monitoring is started, the dump path is entered, and the disk write succeeds.

## Usage Examples

### Using the Default Asynchronous Error Handling

Configure the following before starting training:

```bash
export TORCH_HCCL_ASYNC_ERROR_HANDLING=3
export TORCH_HCCL_BLOCKING_WAIT=0
export TORCH_HCCL_ENABLE_MONITORING=0
export TORCH_HCCL_DUMP_ON_TIMEOUT=0
```

This configuration retains WatchDog communication checking without starting heartbeat monitoring or adding regular automatic FR dumps. When the variables are not set, the current version uses the same default values.

### Enabling Heartbeat Protection and Automatic Fault Dumps

```bash
umask 077
mkdir -p ./trace_dir
export TORCH_HCCL_BLOCKING_WAIT=0
export TORCH_HCCL_ASYNC_ERROR_HANDLING=1
export TORCH_HCCL_ENABLE_MONITORING=1
export TORCH_HCCL_DUMP_ON_TIMEOUT=1
export TORCH_HCCL_HEARTBEAT_TIMEOUT_SEC=600
export TORCH_HCCL_WAIT_TIMEOUT_DUMP_MILSEC=15000
export TORCH_FR_BUFFER_SIZE=2000
export TORCH_FR_DUMP_TEMP_FILE="$PWD/trace_dir/comm_lib_trace_rank_"
```

Here mode 1 is explicitly selected, meaning that the Work anomaly branch first attempts cleanup and then throws an exception; if the default skip-cleanup policy is preferred, change it to 3. The preceding configuration does not actively create faults. For multi-node training, configure a writable path in the environment where each rank resides and collect the corresponding files from each machine.

To record the communication progress of each rank, add:

```bash
export TORCH_HCCL_DESYNC_DEBUG=1
```

To override the additional snapshot at the WatchDog standard exception exit, add:

```bash
export TORCH_HCCL_EXTRA_DUMP_ON_EXEC=1
```

If only WatchDog heartbeat protection is needed without automatic FR dumps, keep `TORCH_HCCL_ENABLE_MONITORING=1` and set `TORCH_HCCL_DUMP_ON_TIMEOUT=0`.

### Waiting for Communication Results in a Script

The following example starts two training processes, each using two NPUs to perform an all-reduce, and waits for WatchDog to notify the communication result through `get_future_result()`.

First, save the following code as `watchdog_example.py`:

```python
import os
from datetime import timedelta

import torch
import torch.distributed as dist
import torch_npu

local_rank = int(os.environ["LOCAL_RANK"])
torch.npu.set_device(local_rank)
dist.init_process_group("hccl", timeout=timedelta(seconds=300))

tensor = torch.ones(16, device=f"npu:{local_rank}")
work = dist.all_reduce(tensor, async_op=True)
result = work.get_future_result().wait()
if result != 0:
    raise RuntimeError(f"HCCL all-reduce failed with WorkResult={result}")
work.wait()
torch.npu.synchronize()
print(f"rank={dist.get_rank()}, result={result}, tensor={tensor.cpu()}", flush=True)

dist.destroy_process_group()
```

Then run the following on a single machine with two available NPUs:

```bash
TORCH_HCCL_BLOCKING_WAIT=0 torchrun --standalone --nproc_per_node=2 watchdog_example.py
```

During normal operation, the output of both ranks is `result=0`, and all 16 elements of the tensor are `2`. Each rank initially provides a tensor of all ones, and all-reduce performs summation by default, so the result is `1 + 1 = 2`. The two processes run independently, so the print order is not fixed.

`get_future_result().wait()` returns the integer corresponding to the communication status. The `WorkResult` enumeration defines these values, and HCCL writes the corresponding value into the future, so the number is displayed when printed directly instead of a name such as `SUCCESS`:

| Return Value | Status Name | Meaning |
| --- | --- | --- |
| 0 | `WorkResult.SUCCESS` | This communication completed successfully |
| 1 | `WorkResult.TIMEOUT` | This communication timed out |
| 2 | `WorkResult.COMM_ERROR` | An error occurred in this communication |
| 100 | `WorkResult.UNKNOWN` | Unknown result status reserved by the enumeration; the current HCCL path does not guarantee that this value is returned |

## Constraints

- The WatchDog fault detection and diagnostic mechanism described in this document applies only to TorchNPU 2.15 and later.
- After a fault occurs, the program attempts to export FR records and call stacks. However, if the device interface, network, Python thread, or file write is stuck, or some ranks have already exited, complete information may not be saved, and process exit may be delayed; therefore, diagnostic files are not guaranteed on every rank.
- When `TORCH_HCCL_BLOCKING_WAIT=0`, `Work.wait()` mainly makes subsequent operations on the current NPU stream wait for the communication to complete, and the Python code may continue executing before the communication completes. If you need to explicitly wait for the device to complete, call `torch.npu.synchronize()`.
- Configure the required environment variables for each rank before starting training; do not rely on changing variables mid-training to change the behavior of existing process groups. For the support of different devices and CANN versions, see the documentation of the corresponding version.
- The WatchDog fault detection and diagnostic mechanism described in this document applies only to TorchNPU 2.15 and later.
