# Flight Recorder

## Introduction

The Flight Recorder (FR) continuously records trace data such as communication operations, process groups, tensor shapes, data types, execution states, and call stacks during the execution of HCCL collective communication, and saves the data to an in-memory ring buffer. The capacity of the ring buffer is fixed. Once it is full, each new record written overwrites the oldest record.

When a training task encounters communication timeouts, hangs, or mismatched multi-rank communication, you can dump the records to files and then use the offline analysis tool to reconstruct the communication relationships, helping locate the abnormal operations and their call locations.

FR recording, heartbeat monitoring, and regular automatic dumps are disabled by default. Setting a positive number of FR buffer entries enables recording. The offline analysis tool is provided with the PyTorch distribution package and can run in a CPU environment without NPU devices.

The PyTorch community provides a usage tutorial for FR and descriptions of the upstream analysis tool, which you can refer to together with this document: [Flight Recorder for Debugging Stuck Jobs](https://docs.pytorch.org/tutorials/unstable/flight_recorder_tutorial.html). FR data is serialized with Python pickle. When analyzing, only read job files from trusted sources. For related constraints, see the [Python pickle documentation](https://docs.python.org/3/library/pickle.html).

## Application Scenarios

- A communication timeout occurs in distributed training, and you need to compare whether the operations submitted by each rank in the same process group are consistent.
- A training task hangs for a long time, and you need to keep the latest communication records and check whether WatchDog is still making progress.
- The communication operation types, input and output sizes, or data types are inconsistent, and you need to locate the corresponding ranks, communication sequences, and call locations.
- You want to debug collective communication, point-to-point communication, or combined communication and save the records for comparison.

## Usage Guide

### Enabling and Configuring the Flight Recorder

FR configuration is divided into two categories: "recording and output" and "triggering dumps". The environment variables related to recording and output are listed in the following table. The values, default behaviors, and supported models are subject to the detail page of each variable.

**Table 1** Recording and output configurations

| Environment Variable | Default Value | Description |
| --- | --- | --- |
| [TORCH_FR_BUFFER_SIZE](../../api/environment_variable/collective_communication/TORCH_FR_BUFFER_SIZE.md) | 0 (disabled) | The maximum number of records that the ring buffer can hold. Set it to a positive integer to enable recording. The old name `TORCH_HCCL_TRACE_BUFFER_SIZE` is also supported. |
| [TORCH_FR_CPP_STACK](../../api/environment_variable/collective_communication/TORCH_FR_CPP_STACK.md) | 0 (disabled) | Whether to collect the C++ call stacks of communication operations. |
| [TORCH_HCCL_ENABLE_TIMING](../../api/environment_variable/collective_communication/TORCH_HCCL_ENABLE_TIMING.md) | 0 (disabled) | Whether to enable NPU timing events that can calculate the device execution duration, used to generate `duration_ms` in records. Enabling `TORCH_HCCL_DESYNC_DEBUG` also enables timing. |
| [TORCH_FR_DUMP_TEMP_FILE](../../api/environment_variable/collective_communication/TORCH_FR_DUMP_TEMP_FILE.md) | The `comm_lib_trace_rank_` prefix in the default cache directory | In static mode, it is the file name prefix; in dynamic mode, it is the exact path. The old name `TORCH_HCCL_DEBUG_INFO_TEMP_FILE` is also supported. |
| [TORCH_FR_DUMP_DYNAMIC_FILE_NAME](../../api/environment_variable/collective_communication/TORCH_FR_DUMP_DYNAMIC_FILE_NAME.md) | 0 (disabled) | After enabling, each dump is written to the exact path without automatically appending the rank. |
| [TORCH_INCLUDE_STACK_TRACE](../../api/environment_variable/collective_communication/TORCH_INCLUDE_STACK_TRACE.md) | 1 (enabled) | Whether regular monitoring and pipe dumps output the call stacks of FR entries. |
| [TORCH_INCLUDE_ONLY_ACTIVE](../../api/environment_variable/collective_communication/TORCH_INCLUDE_ONLY_ACTIVE.md) | 0 (disabled) | Whether dumps only output entries whose completion has not been observed. |

The read rules for the buffer entry count, C++ call stack collection, and dump paths are as follows. When multiple configurations exist, the first configured variable in the table order is used.

**Table 2** Configuration read priority (from high to low)

| Configuration Item | Priority |
| --- | --- |
| Buffer entry count | `TORCH_FR_BUFFER_SIZE`, `TORCH_HCCL_TRACE_BUFFER_SIZE`, default 0. |
| C++ call stack collection | `TORCH_FR_CPP_STACK`, `TORCH_HCCL_TRACE_CPP_STACK`, disabled by default. |
| Static dump prefix | `TORCH_FR_DUMP_TEMP_FILE`, `TORCH_HCCL_DEBUG_INFO_TEMP_FILE`, default cache prefix. |
| Dynamic dump path | Only `TORCH_FR_DUMP_TEMP_FILE` is read for each dump; there is no fallback when it is empty. |

The buffer and C++ call stack configurations are fixed when the recorder is first accessed. Set them before initializing the process group.

#### Dump File Location

The dump file location is controlled by `TORCH_FR_DUMP_TEMP_FILE`. Static mode is used by default, and the old variable `TORCH_HCCL_DEBUG_INFO_TEMP_FILE` is also supported. The file name is `<prefix><rank>`.

- When neither prefix variable is set, the file is usually located at `~/.cache/torch/comm_lib_trace_rank_<rank>`. If `XDG_CACHE_HOME` is set, the file is located at `$XDG_CACHE_HOME/torch/comm_lib_trace_rank_<rank>`.
- Earlier release versions may write to `/tmp/hccl_trace_rank_<rank>` by default. You can explicitly set the prefix, or confirm the actual path from the `dumping hccl trace to` message in the WatchDog logs.
- When one of the prefix variables is set, the rank is appended after the specified prefix. When both are set, `TORCH_FR_DUMP_TEMP_FILE` is used. For example, after setting `TORCH_FR_DUMP_TEMP_FILE=/tmp/comm_lib_trace_rank_`, rank 0 and rank 1 write to `/tmp/comm_lib_trace_rank_0` and `/tmp/comm_lib_trace_rank_1` respectively.

Set `TORCH_FR_DUMP_DYNAMIC_FILE_NAME=1` to switch to dynamic mode. Each dump is written to the exact path specified by `TORCH_FR_DUMP_TEMP_FILE` without appending the rank. Configure a different path for each rank. If the path is empty, the dump fails and does not fall back to the default prefix. Before offline analysis, copy the files into the uniform `<prefix><rank>` naming format according to the global rank corresponding to each file.

### Triggering a Dump

Records are saved in memory and need to be triggered for writing to disk through the following entry points. Automatic fault dumping depends on the WatchDog and heartbeat monitoring threads. The related environment variables belong to the WatchDog/heartbeat monitoring scope. This document only describes the coordination relationship. For monitoring-related instructions, see [WatchDog](watchdog.md).

- **Regular automatic dump**: Triggered when WatchDog detects a Work exception or a communication timeout, or when the monitoring thread detects that the WatchDog heartbeat has made no progress for a long time. Set both `TORCH_HCCL_ENABLE_MONITORING` and `TORCH_HCCL_DUMP_ON_TIMEOUT` to 1, and set the FR buffer to a positive integer. The heartbeat timeout is controlled by `TORCH_HCCL_HEARTBEAT_TIMEOUT_SEC`, which defaults to 600 seconds.
- **Extra collection at the WatchDog exception exit**: Enabled by setting [TORCH_HCCL_EXTRA_DUMP_ON_EXEC](../../api/environment_variable/collective_communication/TORCH_HCCL_EXTRA_DUMP_ON_EXEC.md)=1. After WatchDog catches a standard exception, it additionally attempts to broadcast a diagnostic request and collect a snapshot on the current rank, covering cases that may not go through a regular dump request, such as asynchronous errors found by the communicator pre-check or failures of the asynchronous error query interface itself. Local calls do not depend on the monitoring or regular dump switches; whether the remote end responds is still determined by the monitoring configuration and execution timing of each rank.
- **Named pipe manual trigger**: After setting [TORCH_HCCL_DEBUG_INFO_PIPE_FILE](../../api/environment_variable/collective_communication/TORCH_HCCL_DEBUG_INFO_PIPE_FILE.md) to a pipe prefix, writing non-empty content to `<prefix><rank>.pipe` requests asynchronous collection on the current rank. Monitoring must be enabled and the FR buffer must be greater than 0.

For regular automatic dumps, the timeout for each time the monitoring thread waits for the dump result is controlled by `TORCH_HCCL_WAIT_TIMEOUT_DUMP_MILSEC`, which defaults to 15 seconds. After the first wait times out, the monitoring thread makes one more attempt to dump without the call stacks of FR entries, with the same single-wait upper limit as the first time.

After WatchDog broadcasts the fault dump signal, it waits for 4 times the value configured in `TORCH_HCCL_WAIT_TIMEOUT_DUMP_MILSEC`, which defaults to 60 seconds.

The monitoring thread of the default process group polls and coordinates dump requests at the interval specified by `TORCH_HCCL_COORD_CHECK_MILSEC`, with a default interval of 1000 milliseconds.

> [!NOTE]
>
> FR recording, regular monitoring dumps, and extra dumps at the exception exit are controlled by different configurations. Disabling `TORCH_HCCL_DUMP_ON_TIMEOUT` does not disable recording or pipe collection. Disabling monitoring does not disable the in-memory FR records either.

### Preparing the Analysis Directory

Perform offline analysis in a PyTorch 2.15 environment that contains `torch.distributed.flight_recorder`. Create a new empty directory `./fr_analysis` and copy only the FR main files of the same job and the same batch to this directory, keeping one file for each global rank. The following is an example of a two-rank analysis directory with default file names.

```text
fr_analysis/
├── comm_lib_trace_rank_0
└── comm_lib_trace_rank_1
```

When using a custom prefix, the main files should adopt the uniform `<prefix><rank>` naming. For example, the files generated with the custom prefix `comm_lib_trace_rank_` are `comm_lib_trace_rank_0` and `comm_lib_trace_rank_1`. When dynamic file names are used, copy the main files into this naming according to the global rank at collection time.

Keep Python thread stack text such as `<prefix><rank>_py_traceback`, logs, and analysis results outside the analysis directory. The community tool recursively scans the input directory, and accompanying files with the same prefix cause rank parsing to fail.

### Running Offline Analysis

Pass the prepared analysis directory to the analysis tool in the PyTorch installation package. The tool attempts to infer the file name prefix and performs cross-rank matching.

```bash
python -m torch.distributed.flight_recorder.fr_trace ./fr_analysis
```

- If the prefix cannot be inferred automatically, you can add `--prefix comm_lib_trace_rank_`. When using a custom prefix, pass the actual prefix.
- If you need to save the analysis database, you can add `-o ./output.pkl` to write the output outside the analysis directory.
- If you only need to print the record entries, first install `tabulate` in the analysis environment and then add `-j`. You can further add `--selected-ranks 0 1` to filter ranks, or add `--pg-filters` to filter process groups. If the main files contain call stacks, you can add `--print_stack_trace` to print the deduplicated call stacks.
- If the main files of some ranks are missing, you can add `--allow-incomplete-ranks` to analyze the existing records.
- If the device backend extension in the analysis environment reports an error during automatic loading or causes a startup timeout, you can add `TORCH_DEVICE_BACKEND_AUTOLOAD=0` before the command. If the current directory or `PYTHONPATH` affects module loading, you can add `-I` after `python`.

For the commands, analysis modes, and filtering examples of the community analyzer, refer to the PyTorch tutorial: [Analyzing Flight Recorder Dumps](https://docs.pytorch.org/tutorials/unstable/flight_recorder_tutorial.html#analyzing-flight-recorder-dumps).

#### Parameter Description

**Table 3** Offline analysis tool parameters

| Parameter | Description | Usage Constraints |
| --- | --- | --- |
| `trace_dir` | The analysis directory that stores the FR main files, with file names of `<prefix><rank>`. | Required. The directory and its subdirectories only store the FR main files of the same job and the same batch, one for each global rank. |
| `-p`, `--prefix` | The file name prefix used to extract the rank. | Optional. If omitted, the tool attempts to infer the prefix. |
| `-o`, `--output` | The output database path. | Optional. The parent directory should exist and be writable. |
| `-j`, `--just_print_entries` | Only prints the record entries without performing full matching. | Optional. Disabled by default. `tabulate` must be installed when enabled. |
| `--selected-ranks` | Selects the ranks to display, for example `0 1`. | Optional. Must be used together with `-j`, and only filters the display. |
| `--pg-filters` | Filters the displayed content by process group name or description. | Optional. Must be used together with `-j`. |
| `--print_stack_trace` | Outputs the deduplicated communication submission stacks in `-j` mode. | Optional. Used together with `-j`; `tabulate` must be installed, and the original dumps must contain call stacks. |
| `--allow-incomplete-ranks` | Allows best-effort analysis when rank files are missing. | Optional. Disabled by default; the results cannot replace a complete rank analysis. |
| `-v`, `--verbose` | Outputs detailed logs and more entry information. | Optional. Disabled by default. |
| `--mismatch_cap` | Limits the maximum number of mismatches reported for a single process group. | Optional. int type, default 10. |
| `--transform-ft` | Converts the process group configuration of TorchFT replicas to use global rank analysis. | Optional. `--group-world-size` must also be specified. |
| `--group-world-size` | The number of ranks in a single TorchFT replica. | Optional. Required when using `--transform-ft`, and should be a positive integer. |
| `-h`, `--help` | Displays help information. | Optional. |

`--selected-ranks` and `--pg-filters` only filter the display. They do not change the collection scope and do not load only the files of the specified ranks. When full matching is required, prepare the files of all members of the relevant process groups and do not use `-j`.

### Viewing Analysis Results

When troubleshooting, first confirm that the files belong to the same task, check for missing ranks and version information, then view the process group and communication sequence where mismatches first appear, and then compare the operation types, input and output shapes, data types, and states of the related ranks, combining call stacks and business branches to locate the cause.

**Table 4** Main fields in raw FR data

| Field | Description |
| --- | --- |
| `version` | The schema version of the FR data, determined by the TorchNPU version that writes the dump. The current mainline writes `2.10`; earlier versions may write `2.4`. |
| `pg_config` | The process group name, description, and member rank information, used to reconstruct PG relationships. |
| `entries` | The list of communication entries exported this time from the ring buffer. |
| `process_group`, `pg_id` | The name, description, and identifier of the process group to which the entries belong. |
| `record_id` | The record number, used to order the entries in the buffer. |
| `collective_seq_id`, `p2p_seq_id`, `is_p2p` | The sequence information and operation categories of collective communication and point-to-point communication respectively. The two types of sequences must not be mixed into the same counter. |
| `profiling_name` | The operation name containing the backend prefix, for example `hccl:all_reduce`. Dumps from earlier versions may leave it empty, and community analyzers that depend on this field cannot parse such entries. |
| `input_sizes`, `output_sizes` | The shape lists of the input and output tensors. |
| `input_dtypes`, `output_dtypes` | The data type lists of the input and output tensors. |
| `state` | The state observed by the recorder: `scheduled`, `started`, or `completed`. |
| `time_created_ns`, `time_discovered_started_ns`, `time_discovered_completed_ns` | The time when the host created or observed the state, in nanoseconds; cannot be directly used as the device execution duration or a unified clock across machines. |
| `duration_ms` | The device execution duration output only when it can be calculated, in milliseconds; timing must be enabled and conditions such as completion must be met. A missing value does not mean 0. |
| `frames` | The call stack information included in this dump; may be missing when call stack output is disabled or for extra snapshots. |

`scheduled` means that the start has not been observed, `started` means that the start has been observed but the completion has not, and `completed` means that the completion has been observed. State differences in a single snapshot may also come from different collection times and cannot be used alone to determine the root cause.

**Table 5** Common matching results

| Result | Description and Troubleshooting Direction |
| --- | --- |
| `FULLY_MATCHED` | This comparison meets the matching conditions; it does not mean that the training task or all communication has ended successfully. |
| `COLLECTIVE_TYPE_MISMATCH` | The operation types are inconsistent. Check the communication call order and business branches of each rank. |
| `SIZE_OR_SYNTAX_MISMATCH` | The input and output sizes or operation formats do not meet the matching rules. Check the tensor shapes, element counts, and operation requirements. |
| `COLLECTIVE_STATE_MISMATCH` | The operation states are inconsistent. Determine based on the collection time, preceding operations, and progress. |
| `COLLECTIVE_DTYPE_MISMATCH` | The input and output data types are inconsistent. Check the tensor construction logic of each rank. |
| `UNDECIDED` | Cannot be determined from only the current two records; more rank information or follow-up checks are needed. |
| Missing participating ranks | Check whether files are missing, whether records have been overwritten by the ring buffer, and whether the corresponding ranks entered the communication. |

The analysis database exported with `-o` is in pickle format. Databases generated by the community tool access the communication calls of each rank through `db.ncclcalls`, and HCCL operation names still start with `hccl:`. Scripts that read this database should use `db.ncclcalls`.

If the database at hand was exported by the original local tool `tools.flight_recorder.fr_trace` in the repository, its call list field is `db.hcclcalls`, and the file references Python types of the local tool. You can read it in the environment where the database was generated, or re-analyze and export it with the community tool using the retained raw FR main files of each rank. For raw dumps of the earlier HCCL schema v2.4, process them in a matching analysis environment.

## Usage Examples

### Configuring Automatic Fault Dumps

Configure the following variables before starting training, and then start the training script that uses the HCCL backend in the original way:

```bash
umask 077
mkdir -p ./trace_dir
export TORCH_HCCL_ASYNC_ERROR_HANDLING=1
export TORCH_HCCL_BLOCKING_WAIT=0
export TORCH_FR_BUFFER_SIZE=2000
export TORCH_HCCL_ENABLE_MONITORING=1
export TORCH_HCCL_DUMP_ON_TIMEOUT=1
export TORCH_HCCL_HEARTBEAT_TIMEOUT_SEC=600
export TORCH_FR_DUMP_TEMP_FILE="$PWD/trace_dir/comm_lib_trace_rank_"
```

On TorchNPU versions that only support the old variable names, replace `TORCH_FR_BUFFER_SIZE` and `TORCH_FR_DUMP_TEMP_FILE` in the example with `TORCH_HCCL_TRACE_BUFFER_SIZE` and `TORCH_HCCL_DEBUG_INFO_TEMP_FILE` respectively.

If you need the device execution duration or C++ call stacks, you can additionally configure:

```bash
export TORCH_HCCL_ENABLE_TIMING=1
export TORCH_FR_CPP_STACK=1
```

If you want to enable the extra collection at the WatchDog exception exit, you can also set:

```bash
export TORCH_HCCL_EXTRA_DUMP_ON_EXEC=1
```

The preceding settings do not actively create communication errors. Files are only attempted to be generated when the corresponding diagnostic conditions are met.

### Analyzing and Exporting the Database

Following "Preparing the Analysis Directory", copy the FR main files of the same batch to `./fr_analysis`. The following command explicitly specifies the prefix and exports the database outside the input directory.

```bash
python -m torch.distributed.flight_recorder.fr_trace ./fr_analysis \
  --prefix comm_lib_trace_rank_ -o ./output.pkl
```

After installing `tabulate`, you can print only the entries of the specified ranks and output the saved call stacks.

```bash
python -m torch.distributed.flight_recorder.fr_trace ./fr_analysis \
  -j --selected-ranks 0 1 --print_stack_trace
```

If you need to convert a TorchFT dump where each replica contains 4 ranks, run the following command.

```bash
python -m torch.distributed.flight_recorder.fr_trace ./fr_analysis \
  --transform-ft --group-world-size 4
```

The TorchFT parameters are only used for offline conversion of the corresponding dump data and are not required configuration for regular HCCL training.

## Constraints

- The collection feature targets the HCCL backend. Automatic monitoring dumps, pipe dumps, and Python thread call stack collection require a corresponding Python runtime environment.
- When using regular automatic dumps, enable FR recording, heartbeat monitoring, and regular dumps as described in the "Triggering a Dump" section, and it is recommended to set `TORCH_HCCL_ASYNC_ERROR_HANDLING=1` and `TORCH_HCCL_BLOCKING_WAIT=0`. If you also want WatchDog to attempt extra dumps when catching standard exceptions, you can set `TORCH_HCCL_EXTRA_DUMP_ON_EXEC=1` separately.
- For the configuration relationship between WatchDog and communication timeouts, see [WatchDog](watchdog.md). Heartbeat timeout, communication execution timeout, process group timeout, and FR dump waiting time must not be mixed into the same configuration.
- After a synchronous communication submission fails, or in `TORCH_HCCL_ASYNC_ERROR_HANDLING=0` (NoHandling) mode, active collection may be limited by the communication event lifecycle and cause the process to exit abnormally.
- For some communicator errors or asynchronous error query failures, the process may terminate before files are generated when the extra dump at the exception exit is not enabled; after enabling it, the results are still affected by diagnostic request contention, collection, and dump conditions, and files for all ranks are not guaranteed.
- Store failures, process exits outside the HCCL error path, GIL acquisition failures, or underlying I/O blocking may all cause data loss. Dumps are best-effort collection and cannot promise a fixed exit time limit or file generation results.
- The ring buffer may overwrite records from before the failure. The tool aligns the available window by the starting `record_id` of each rank; when the window is insufficient, ranks are missing, or the history of complex combined operations is incomplete, the matching results may be limited. No reported mismatch does not mean that all communication completed correctly.
- Call stack collection, timing, larger buffers, and dumps all increase resource overhead and should be configured according to troubleshooting needs. FR and its offline database do not replace full performance analysis tools and cannot be used to infer the execution of all communication kernels.
- **Known analysis limitations**: When all-reduce is executed first and then the first batch of P2P is submitted, the collective communication and P2P sequence numbers being the same may cause grouped analysis to fail; the whole-batch record of HCCL native batched P2P is named `hccl:UNKNOWN`, and the community analyzer currently rejects this operation name.
