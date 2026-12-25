# WatchDog

## Introduction

WatchDog is a background thread used to asynchronously check communication progress. It tracks submitted communication tasks (Work), checks for HCCL asynchronous errors, communication timeouts, and execution status, and records diagnostic information, cleans up communicators, or terminates the current training process based on configuration.

WatchDog runs in the same process as the training code and is not a standalone monitoring process. Each `ProcessGroupHCCL` that meets the startup conditions has its own WatchDog thread. When a single training process creates multiple HCCL process groups, multiple WatchDog threads may exist.

The heartbeat monitoring thread (HeartbeatMonitor) is responsible for checking whether WatchDog itself is still making progress and for handling diagnostic dump requests. The Flight Recorder (FR) is responsible for saving communication records. The three serve different purposes:

| Component | Primary responsibility | Current default behavior |
| --- | --- | --- |
| WatchDog | Polls the Work queue, checks for communication errors and timeouts, and notifies communication results. | Started when the build enables HCCL error checking and blocking wait is disabled. |
| Heartbeat monitoring thread | Checks the WatchDog heartbeat and responds to automatic diagnostics and manual pipe requests. | Not started; set `TORCH_HCCL_ENABLE_MONITORING=1` to start it. |
| FR | Saves communication records in an in-memory ring buffer and dumps them on request. | Recording is disabled by default; set `TORCH_FR_BUFFER_SIZE` to a positive integer to enable it. |

This topic describes the implementation of WatchDog and HeartbeatMonitor. For FR fields, output files, and offline analysis methods, see [Flight Recorder](flight_recorder.md).

## Application Scenarios

- **Communication monitoring during normal training**: WatchDog continuously checks the execution status, asynchronous errors, and timeouts of enqueued communication tasks, and updates progress and performs related cleanup after tasks complete normally.
- **WatchDog running status monitoring**: After heartbeat monitoring is enabled, the monitoring thread continuously checks whether WatchDog is still making progress. Even when there are temporarily no communication tasks, a properly running WatchDog still updates its heartbeat.
- **Communication anomaly and timeout handling**: When a rank does not participate in communication, or an anomaly occurs in HCCL, a device, or a link, the error is recorded and diagnostics, cleanup, or exit are performed based on configuration.
- **Multi-rank communication consistency troubleshooting**: When communication call order and the like are inconsistent, the progress of each rank is compared through Desync diagnostics and FR records to help locate the cause.
- **Communication record export**: FR saves recent communication operations, execution status, call stacks, and other records, which are used to analyze the communication progress and anomaly location of each rank. After the corresponding configuration is enabled, export can be automatically attempted on communication anomalies, timeouts, or WatchDog heartbeat stalls, or manually triggered through a named pipe while training is running. The WatchDog anomaly exit also supports independently configured extra export.
- **Communication status saving**: After `TORCH_HCCL_STATUS_SAVE_ENABLE` is enabled, the HCCL process group status is saved at the configured interval during normal training, and on-site information is attempted to be saved on some anomaly or exit paths to help analyze communication progress and faults. The save directory is specified by `TORCH_HCCL_STATUS_SAVE_PATH`, and the periodic save interval is controlled by `TORCH_HCCL_STATUS_SAVE_INTERVAL`.

## Usage Guide

### Basic Configuration and Defaults

Configure the environment variables before starting the training process and initializing the HCCL process group.

**Table 1** Basic WatchDog and heartbeat monitoring configurations

| Environment variable | Default value | Description |
| --- | --- | --- |
| [TORCH_HCCL_ASYNC_ERROR_HANDLING](../../api/environment_variable/collective_communication/TORCH_HCCL_ASYNC_ERROR_HANDLING.md) | 3 | Work exception handling policy; supports 0, 1, 2, and 3. See Table 2 for details. |
| [TORCH_HCCL_BLOCKING_WAIT](../../api/environment_variable/collective_communication/TORCH_HCCL_BLOCKING_WAIT.md) | 0 | When set to 1, host-side blocking wait is performed when the user calls the Work wait interface, no WatchDog thread is created, and heartbeat monitoring is not started. |
| [TORCH_HCCL_ENABLE_MONITORING](../../api/environment_variable/collective_communication/TORCH_HCCL_ENABLE_MONITORING.md) | 0 | Whether to start the heartbeat monitoring thread. When set to 0, the thread is not started. |
| [TORCH_HCCL_DUMP_ON_TIMEOUT](../../api/environment_variable/collective_communication/TORCH_HCCL_DUMP_ON_TIMEOUT.md) | 0 | Whether to enable regular automatic FR dumps in Work anomaly, communication timeout, and heartbeat stall diagnostics. Disabled by default. |
| [TORCH_HCCL_DESYNC_DEBUG](../../api/environment_variable/collective_communication/TORCH_HCCL_DESYNC_DEBUG.md) | 0 | Records the communication progress of each rank and attempts to generate a Desync report when a Work times out. `TORCH_DISTRIBUTED_DEBUG=DETAIL` also enables the related diagnostics. Disabled by default. |
| [TORCH_HCCL_EXTRA_DUMP_ON_EXEC](../../api/environment_variable/collective_communication/TORCH_HCCL_EXTRA_DUMP_ON_EXEC.md) | 0 | After WatchDog catches a standard exception, additionally attempts to broadcast a diagnostic request and collect a local snapshot. Disabled by default. |
| [TORCH_HCCL_STATUS_SAVE_ENABLE](../../api/environment_variable/collective_communication/TORCH_HCCL_STATUS_SAVE_ENABLE.md) | 0 | Whether to save the HCCL process group status. Used in WatchDog periodic checks and fault handling; the output is not an FR file. |
| [TORCH_HCCL_STATUS_SAVE_PATH](../../api/environment_variable/collective_communication/TORCH_HCCL_STATUS_SAVE_PATH.md) | `/tmp` | Directory for saving status files; takes effect only when status saving is enabled. |
| [TORCH_HCCL_STATUS_SAVE_INTERVAL](../../api/environment_variable/collective_communication/TORCH_HCCL_STATUS_SAVE_INTERVAL.md) | 2 seconds | Time threshold for periodic saving; the actual write time is also affected by WatchDog polling. When set to 0 or less, it falls back to 2 seconds; takes effect only when status saving is enabled. |

> [!NOTE]
> The old names `HCCL_ASYNC_ERROR_HANDLING`, `HCCL_BLOCKING_WAIT`, and `HCCL_DESYNC_DEBUG` are still supported. When both the old and new names are set, the corresponding `TORCH_HCCL_*` name takes precedence. You are advised to use the new names in new scripts.

### Selecting an Asynchronous Error Handling Policy

**Table 2** Error handling modes for the Work anomaly branch

| Value | Mode | Clean up communicator | Raise exception in the branch |
| --- | --- | --- | --- |
| 0 | `NoHandling` | No | No, but Works that meet the conditions are still tracked, and errors and results are recorded. |
| 1 | `TearDown` | Yes; attempts to clean up the faulty Work and the communicators related to this process group. | Yes |
| 2 | `CleanUpOnly` | Yes; attempts to clean up the related communicators. | No |
| 3 (default) | `SkipCleanUp` | Skips communicator cleanup in this branch | Yes |

The raising behavior in the table is also processed by the WatchDog outer rethrow policy. Modes 1 and 3 terminate the process under the default outer configuration; modes 0 and 2 do not mean the process never exits under any fault, because heartbeat monitoring and other anomaly paths may still terminate the process.

In non-blocking wait mode, if Desync diagnostics are enabled and the asynchronous error handling mode is 0, the process group changes its own asynchronous error handling policy to mode 3 (`SkipCleanUp`) during initialization and prints `Enabling TORCH_HCCL_ASYNC_ERROR_HANDLING.`. In this case, WatchDog skips communicator cleanup in this branch and raises an exception when handling a Work anomaly.

### Distinguishing Timeout Types

**Table 3** Timeout and polling configurations

| Configuration | Unit and default behavior | Scope |
| --- | --- | --- |
| `init_process_group(timeout=...)`, `new_group(timeout=...)` | Set using `datetime.timedelta`. When the HCCL backend is used and `timeout` is not specified, the default timeout of the process group is 30 minutes (1800 seconds). For the conditions for adjusting the WatchDog timeout, see the following text. | Sets the time a communication task is allowed to wait. Timing starts when the task is created; if the task is still not complete after the effective timeout, WatchDog reports a timeout. |
| [HCCL_CONNECT_TIMEOUT](https://gitcode.com/cann/hccl/blob/9.2.0/docs/en/user_guide/hccl_env/HCCL_CONNECT_TIMEOUT.md) | Seconds; default 120. | HCCL link establishment wait time. |
| [HCCL_EXEC_TIMEOUT](https://gitcode.com/cann/hccl/blob/9.2.0/docs/en/user_guide/hccl_env/HCCL_EXEC_TIMEOUT.md) | Seconds; default 1836. | Underlying HCCL execution timeout. |
| [TORCH_HCCL_HEARTBEAT_TIMEOUT_SEC](../../api/environment_variable/collective_communication/TORCH_HCCL_HEARTBEAT_TIMEOUT_SEC.md) | Seconds; default 600. | The interval at which heartbeat monitoring checks WatchDog progress, and the extra wait time after diagnostics. |
| [TORCH_HCCL_WAIT_TIMEOUT_DUMP_MILSEC](../../api/environment_variable/collective_communication/TORCH_HCCL_WAIT_TIMEOUT_DUMP_MILSEC.md) | Milliseconds; default 15000 (15 seconds). | The timeout for the monitoring thread to wait for an asynchronous dump result each time. After WatchDog broadcasts a fault dump signal, it waits 4 times this value, 60 seconds by default. |
| [TORCH_HCCL_COORD_CHECK_MILSEC](../../api/environment_variable/collective_communication/TORCH_HCCL_COORD_CHECK_MILSEC.md) | Milliseconds; default 1000. | The interval at which the global process group monitoring thread polls for shared diagnostic requests and valid pipes. |

When the asynchronous error handling mode is 1 or 3 and the process group timeout is exactly 1800 seconds, the backend adjusts the WatchDog timeout.

- If HCCL_EXEC_TIMEOUT is greater than 0, set the WatchDog timeout to: HCCL execution timeout + 1800 seconds.
- If HCCL_EXEC_TIMEOUT=0, HCCL execution has no timeout, and the WatchDog timeout is also set to a very large value.
- If the process group timeout is not 1800 seconds, for example 300 seconds, the user setting is retained and the preceding adjustment is not performed.

### Advanced Diagnostics and Error Propagation

**Table 4** Advanced configurations

| Environment variable | Default value | Description |
| --- | --- | --- |
| [TORCH_HCCL_RETHROW_HCCL_ERRORS](../../api/environment_variable/collective_communication/TORCH_HCCL_RETHROW_HCCL_ERRORS.md) | 1 | Whether to continue rethrowing after WatchDog catches a standard exception. When set to 0, the rethrow of the corresponding standard exception is suppressed and the WatchDog thread ends, but other paths may still terminate the process. |
| [TORCH_HCCL_TEARDOWN_ON_TIMEOUT](../../api/environment_variable/collective_communication/TORCH_HCCL_TEARDOWN_ON_TIMEOUT.md) | 0 | For exceptions handled by Work timeout in asynchronous error handling modes 1 or 3, allows rethrowing even after general rethrow is disabled. |
| [TORCH_HCCL_PROPAGATE_ERROR](../../api/environment_variable/collective_communication/TORCH_HCCL_PROPAGATE_ERROR.md) | 0 | Propagates the error source through the process group Store and sets the `REMOTE_ERROR` status on the remote side. |
| [TORCH_HCCL_LOG_CPP_STACK_ON_UNCLEAN_SHUTDOWN](../../api/environment_variable/collective_communication/TORCH_HCCL_LOG_CPP_STACK_ON_UNCLEAN_SHUTDOWN.md) | 1 | When the heartbeat monitoring thread enters fault diagnosis, attempts to output the current C++ thread stack if the C++ stack collector is registered. |

Keeping the default rethrow behavior usually makes errors surface promptly. Disabling rethrow is intended for troubleshooting or recovery processes with an explicit error takeover mechanism and should not be used as a general method to let faulty training continue running.

### Viewing Logs and Locating Anomalies

During troubleshooting, first retain the complete logs of all ranks, find the earliest device, HCCL, or user thread error, and then align them by process group and communication sequence. Timeouts reported later by other ranks may be the result of the first fault.

**Table 5** Common logs and their meanings

| Log fragment | Meaning and troubleshooting direction |
| --- | --- |
| `Process group watchdog thread started!` | The WatchDog of the corresponding process group has entered the running entry. |
| `Heartbeat monitor thread started!` | The corresponding heartbeat monitoring thread is running. Check the switch against the configuration logs. |
| `Watchdog caught collective operation timeout` | A communication is still not complete after the set time. Check whether all ranks have called the corresponding communication, whether the operation order and tensor sizes are consistent, and whether any rank reported an error or exited early. |
| `remote error detected from rank` | A remote error is learned through the Store; check the original logs of the source rank first. |
| `watchdog got stuck` | The heartbeat observed no progress. Check whether WatchDog is blocked in an NPU/HCCL API, a lock, or another call. |
| `Process group work ... dispatch timeout` | An alert from the HCCL dispatch progress check; it is not equivalent to a Work communication timeout. A subsequent `dispatch success` indicates that dispatch recovery has been observed. |
| `Could not acquire GIL within 300 ms` | The diagnostic thread did not complete the GIL acquisition check within the specified time, which is a clue that GIL-related blocking may exist. |
| `Flight Recorder trace successfully dumped.` | The dump function has returned. When using the default writer, confirm the write result together with the `Finished writing Flight Recorder debug info to` log and the target file. |
| `Process group watchdog thread terminated with exception` | The WatchDog outer layer caught an exception. |

The `PGHCCL Watchdog environments` and `HeartbeatMonitor environments` logs at startup help verify whether the configuration is as expected. The current implementation prints this group of configurations only from the global process group.

For the location, content, and cross-rank analysis commands of FR files, see [Flight Recorder](flight_recorder.md). When no file exists, check separately whether recording is enabled, whether monitoring is started, whether the dump path is entered, and whether the write succeeds.

## Usage Examples

### Using Default Asynchronous Error Handling

Configure the following before starting training:

```bash
export TORCH_HCCL_ASYNC_ERROR_HANDLING=3
export TORCH_HCCL_BLOCKING_WAIT=0
export TORCH_HCCL_ENABLE_MONITORING=0
export TORCH_HCCL_DUMP_ON_TIMEOUT=0
```

This configuration keeps the WatchDog communication check, does not start heartbeat monitoring, and does not add regular automatic FR dumps. When the variables are not set, the current version uses the same defaults.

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

Here mode 1 is explicitly selected, which means attempting cleanup before raising in the Work anomaly branch; to retain the default skip-cleanup policy, change it to 3. The preceding configuration does not proactively create faults. For multi-node training, configure a writable path in the environment of each rank and collect the corresponding files from each node.

To record the communication progress of each rank, add:

```bash
export TORCH_HCCL_DESYNC_DEBUG=1
```

To cover the extra snapshot at the WatchDog standard anomaly exit, add:

```bash
export TORCH_HCCL_EXTRA_DUMP_ON_EXEC=1
```

If you only need WatchDog heartbeat protection without automatic FR dumps, keep `TORCH_HCCL_ENABLE_MONITORING=1` and set `TORCH_HCCL_DUMP_ON_TIMEOUT=0`.

### Waiting for Communication Results in a Script

The following example starts two training processes, each using two NPUs to perform one all-reduce, and waits for WatchDog to notify the communication result through `get_future_result()`.

First save the following code as `watchdog_example.py`:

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

Then run the following in a single-node environment with two available NPUs:

```bash
TORCH_HCCL_BLOCKING_WAIT=0 torchrun --standalone --nproc_per_node=2 watchdog_example.py
```

During normal running, the output of both ranks is `result=0`, and all 16 elements of the tensor are `2`. Each rank initially provides a tensor of all 1s; all-reduce performs summation by default, so the result is `1 + 1 = 2`. The two processes run independently, so the print order is not fixed.

`get_future_result().wait()` returns the integer corresponding to the communication status. The `WorkResult` enumeration defines these values. HCCL writes the corresponding value into the future, so a number is displayed when printed directly, rather than a name such as `SUCCESS`:

| Return value | Status name | Meaning |
| --- | --- | --- |
| 0 | `WorkResult.SUCCESS` | This communication completed successfully |
| 1 | `WorkResult.TIMEOUT` | This communication timed out |
| 2 | `WorkResult.COMM_ERROR` | An error occurred in this communication |
| 100 | `WorkResult.UNKNOWN` | An unknown result status reserved by the enumeration; the current HCCL path does not guarantee to return this value |

## Constraints

- The WatchDog fault detection and diagnosis mechanism described in this topic applies only to TorchNPU 2.15 and later versions.
- After a fault occurs, the program attempts to export FR records and call stacks. However, if the device interface, network, Python thread, or file write is stuck, or some ranks have already exited, complete information may not be saved and process exit may be delayed. Therefore, a diagnostic file is not guaranteed on every rank.
- When `TORCH_HCCL_BLOCKING_WAIT=0`, `Work.wait()` mainly makes subsequent operations on the current NPU stream wait for the communication to complete, and the Python code may continue to execute before the communication completes. If you need to explicitly wait for the device to complete, call `torch.npu.synchronize()`.
- Configure the required environment variables for each rank before starting training, and do not rely on modifying variables during training to change the behavior of existing process groups. For support on different devices and CANN versions, see the corresponding version documentation.
