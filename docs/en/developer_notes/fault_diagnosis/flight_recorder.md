# Flight Recorder

## Introduction

The Flight Recorder (FR) continuously records trace data such as communication operations, process groups, tensor shapes, data types, execution states, and call stacks during HCCL collective communication execution, and saves the data to an in-memory ring buffer. The ring buffer has a fixed capacity; once it is full, each new record overwrites the earliest record.

When a training job experiences a communication timeout, gets stuck, or has a multi-rank communication mismatch, you can dump the records to files and then use the offline analysis tool to reconstruct the communication relationships, helping locate the abnormal operations and their call sites.

FR recording, heartbeat monitoring, and regular automatic dumps are disabled by default. Setting the FR buffer size to a positive number enables recording. The offline analysis tool ships with the PyTorch distribution package and can run in a CPU environment; no NPU device is required.

The PyTorch community provides a FR usage tutorial and upstream analysis tool documentation, which you can consult in conjunction with this document: [Flight Recorder for Debugging Stuck Jobs](https://docs.pytorch.org/tutorials/unstable/flight_recorder_tutorial.html). FR data is serialized using Python pickle; during analysis, read only job files from trusted sources. For related constraints, see the [Python pickle documentation](https://docs.python.org/3/library/pickle.html).

## Application Scenarios

- A distributed training job experiences a communication timeout, and you need to compare whether the operations submitted by each rank in the same process group are consistent.
- A training job is stuck for a long time, and you need to preserve the recent communication records and check whether WatchDog is still making progress.
- The communication operation types, input/output sizes, or data types are inconsistent, and you need to locate the corresponding rank, communication sequence, and call site.
- You are debugging collective communication, point-to-point communication, or merged communication and want to save records for comparison.

## Usage Guide

### Enabling and Configuring the Flight Recorder

FR configuration falls into two categories: "recording and output" and "triggering dumps." The environment variables related to recording and output are listed in the following table. For the value range, default behavior, and supported models, see the detail page of each variable.

**Table 1**  Recording and output configuration

| Environment variable | Default value | Description |
| --- | --- | --- |
| [TORCH_FR_BUFFER_SIZE](../../api/environment_variable/collective_communication/TORCH_FR_BUFFER_SIZE.md) | 0 (disabled) | Maximum number of records the ring buffer holds. Set to a positive integer to enable recording. Compatible with the legacy name `TORCH_HCCL_TRACE_BUFFER_SIZE`. |
| [TORCH_FR_CPP_STACK](../../api/environment_variable/collective_communication/TORCH_FR_CPP_STACK.md) | 0 (disabled) | Whether to collect the C++ call stack of communication operations. |
| [TORCH_HCCL_ENABLE_TIMING](../../api/environment_variable/collective_communication/TORCH_HCCL_ENABLE_TIMING.md) | 0 (disabled) | Whether to enable NPU timing events that can compute device execution duration, used to generate `duration_ms` in records. Enabling `TORCH_HCCL_DESYNC_DEBUG` also enables timing. |
| [TORCH_FR_DUMP_TEMP_FILE](../../api/environment_variable/collective_communication/TORCH_FR_DUMP_TEMP_FILE.md) | In the default cache directory, the `comm_lib_trace_rank_` prefix | In static mode, the file name prefix; in dynamic mode, the exact path. Compatible with the legacy name `TORCH_HCCL_DEBUG_INFO_TEMP_FILE`. |
| [TORCH_FR_DUMP_DYNAMIC_FILE_NAME](../../api/environment_variable/collective_communication/TORCH_FR_DUMP_DYNAMIC_FILE_NAME.md) | 0 (disabled) | When enabled, each dump writes to the exact path without automatically appending the rank. |
| [TORCH_INCLUDE_STACK_TRACE](../../api/environment_variable/collective_communication/TORCH_INCLUDE_STACK_TRACE.md) | 1 (enabled) | Whether regular monitoring and pipeline dumps output the call stack of FR entries. |
| [TORCH_INCLUDE_ONLY_ACTIVE](../../api/environment_variable/collective_communication/TORCH_INCLUDE_ONLY_ACTIVE.md) | 0 (disabled) | Whether a dump outputs only entries whose completion has not yet been observed. |

The rules for reading the buffer size, C++ call stack collection, and dump path are as follows. When multiple configurations exist, the first configured variable in the table is used in order.

**Table 2**  Configuration read priority (highest to lowest)

| Configuration item | Priority |
| --- | --- |
| Buffer size | `TORCH_FR_BUFFER_SIZE`, `TORCH_HCCL_TRACE_BUFFER_SIZE`, default 0. |
| C++ call stack collection | `TORCH_FR_CPP_STACK`, `TORCH_HCCL_TRACE_CPP_STACK`, default disabled. |
| Static dump prefix | `TORCH_FR_DUMP_TEMP_FILE`, `TORCH_HCCL_DEBUG_INFO_TEMP_FILE`, default cache prefix. |
| Dynamic dump path | Each dump reads only `TORCH_FR_DUMP_TEMP_FILE`; if empty, it does not fall back. |

The buffer and C++ call stack configurations are fixed on the recorder's first access. Set them before initializing the process group.

#### Dump File Location

The dump file location is controlled by `TORCH_FR_DUMP_TEMP_FILE`. Static mode is used by default, compatible with the legacy variable `TORCH_HCCL_DEBUG_INFO_TEMP_FILE`, and the file name is `<prefix><rank>`.

- When neither prefix variable is set, the file is usually located at `~/.cache/torch/comm_lib_trace_rank_<rank>`. If `XDG_CACHE_HOME` is set, the file is located at `$XDG_CACHE_HOME/torch/comm_lib_trace_rank_<rank>`.
- Earlier release versions may write to `/tmp/hccl_trace_rank_<rank>` by default. You can set the prefix explicitly, or confirm the actual path from the `dumping hccl trace to` message in the WatchDog log.
- When one of the prefix variables is set, the rank is appended to the specified prefix. When both are set, `TORCH_FR_DUMP_TEMP_FILE` is used. For example, after setting `TORCH_FR_DUMP_TEMP_FILE=/tmp/comm_lib_trace_rank_`, rank 0 and rank 1 write to `/tmp/comm_lib_trace_rank_0` and `/tmp/comm_lib_trace_rank_1`, respectively.

Setting `TORCH_FR_DUMP_DYNAMIC_FILE_NAME=1` switches to dynamic mode. Each dump writes to the exact path specified by `TORCH_FR_DUMP_TEMP_FILE`, without appending the rank. Configure a different path for each rank. If the path is empty, the dump fails and does not fall back to the default prefix. Before offline analysis, copy the files into a uniform `<prefix><rank>` naming format according to the global rank each file corresponds to.

### Triggering a Dump

Records are kept in memory and need to be written to disk through the following entry points. Automatic fault dump relies on WatchDog and the heartbeat monitoring thread; the related environment variables belong to WatchDog/heartbeat monitoring. This document only describes how they work together. For monitoring-related instructions, see [WatchDog](watchdog.md).

- **Regular automatic dump**: Triggered when WatchDog detects a Work exception or a communication timeout, or when the monitoring thread detects that the WatchDog heartbeat has made no progress for a long time. Set both `TORCH_HCCL_ENABLE_MONITORING` and `TORCH_HCCL_DUMP_ON_TIMEOUT` to 1, and set the FR buffer to a positive integer. The heartbeat timeout is controlled by `TORCH_HCCL_HEARTBEAT_TIMEOUT_SEC`, with a default of 600 seconds.
- **Additional collection at the WatchDog exception exit**: Enabled by [TORCH_HCCL_EXTRA_DUMP_ON_EXEC](../../api/environment_variable/collective_communication/TORCH_HCCL_EXTRA_DUMP_ON_EXEC.md)=1. After WatchDog catches a standard exception, it additionally attempts to broadcast a diagnostic request and collect a snapshot on the current rank. This can cover situations that may not go through the regular dump request, such as an asynchronous error discovered by the communicator pre-check or a failure of the asynchronous error query API itself. The local call does not depend on monitoring or the regular dump switch; whether a remote end responds is still determined by each rank's monitoring configuration and execution timing.
- **Manual trigger via named pipe**: After setting [TORCH_HCCL_DEBUG_INFO_PIPE_FILE](../../api/environment_variable/collective_communication/TORCH_HCCL_DEBUG_INFO_PIPE_FILE.md) to a pipe prefix, writing non-empty content to `<prefix><rank>.pipe` requests asynchronous collection on the current rank. Monitoring must be enabled and the FR buffer must be greater than 0.

During a regular automatic dump, the timeout for each wait for the dump result by the monitoring thread is controlled by `TORCH_HCCL_WAIT_TIMEOUT_DUMP_MILSEC`, with a default of 15 seconds. After the first wait times out, the monitoring thread makes one more attempt to dump without the FR entry call stacks, with the same per-wait upper limit as the first attempt.

After WatchDog broadcasts the fault dump signal, it waits for 4 times the value configured by `TORCH_HCCL_WAIT_TIMEOUT_DUMP_MILSEC`, with a default of 60 seconds.

The monitoring thread of the default process group polls for coordinated dump requests at the interval specified by `TORCH_HCCL_COORD_CHECK_MILSEC`, with a default interval of 1000 milliseconds.

> [!NOTE]
>
> FR recording, regular monitoring dumps, and additional exception-exit dumps are each controlled by different configurations. Disabling `TORCH_HCCL_DUMP_ON_TIMEOUT` does not disable recording or pipe collection. Disabling monitoring does not disable in-memory FR recording either.

### Preparing the Analysis Directory

Perform offline analysis in a PyTorch 2.15 environment that includes `torch.distributed.flight_recorder`. Create an empty directory `./fr_analysis` and copy only the FR main files of the same job and the same batch into it, keeping one copy per global rank. The following is a sample analysis directory for two ranks using the default file names.

```text
fr_analysis/
├── comm_lib_trace_rank_0
└── comm_lib_trace_rank_1
```

When using a custom prefix, each main file should use the uniform `<prefix><rank>` naming; for example, with the custom prefix `comm_lib_trace_rank_`, the resulting files are `comm_lib_trace_rank_0` and `comm_lib_trace_rank_1`. When using dynamic file names, copy the main files into this naming scheme according to the global rank at the time of collection.

Keep Python thread stack text files such as `<prefix><rank>_py_traceback`, logs, and analysis results outside the analysis directory. The community tool recursively scans the input directory, and companion files with the same prefix cause rank parsing to fail.

### Running Offline Analysis

Pass the prepared analysis directory to the analysis tool included in the PyTorch installation package. The tool attempts to infer the file name prefix and performs cross-rank matching.

```bash
python -m torch.distributed.flight_recorder.fr_trace ./fr_analysis
```

- If the prefix cannot be inferred automatically, add `--prefix comm_lib_trace_rank_`. When using a custom prefix, pass the actual prefix.
- If you need to save the analysis database, add `-o ./output.pkl` to write the output outside the analysis directory.
- If you only need to print the record entries, first install `tabulate` in the analysis environment, then add `-j`. You can further add `--selected-ranks 0 1` to filter ranks, or add `--pg-filters` to filter process groups. If the main files contain call stacks, add `--print_stack_trace` to print the deduplicated call stacks.
- If the main files of some ranks are missing, add `--allow-incomplete-ranks` to analyze the available records.
- If the device backend extension in the analysis environment reports an error during automatic loading or causes a startup timeout, prefix the command with `TORCH_DEVICE_BACKEND_AUTOLOAD=0`. If the current directory or `PYTHONPATH` affects module loading, add `-I` after `python`.

For the community analyzer's commands, analysis modes, and filtering examples, see the PyTorch tutorial: [Analyzing Flight Recorder Dumps](https://docs.pytorch.org/tutorials/unstable/flight_recorder_tutorial.html#analyzing-flight-recorder-dumps).

#### Parameter Description

**Table 3**  Offline analysis tool parameters

| Parameter name | Meaning | Usage restriction |
| --- | --- | --- |
| `trace_dir` | Analysis directory that stores the FR main files, with file names in the form `<prefix><rank>`. | Required. The directory and its subdirectories must contain only the FR main files of the same job and the same batch, with one copy per global rank. |
| `-p`, `--prefix` | File name prefix used to extract the rank. | Optional. When omitted, the tool attempts to infer the prefix. |
| `-o`, `--output` | Output database path. | Optional. The parent directory must exist and be writable. |
| `-j`, `--just_print_entries` | Print only the record entries, without performing full matching. | Optional. Disabled by default. `tabulate` must be installed when enabled. |
| `--selected-ranks` | Selects the ranks to display, for example `0 1`. | Optional. Must be used together with `-j`; only filters the display. |
| `--pg-filters` | Filters the displayed content by process group name or description. | Optional. Must be used together with `-j`. |
| `--print_stack_trace` | Outputs the deduplicated communication submission stacks in `-j` mode. | Optional. Used together with `-j`; requires `tabulate`, and the original dump must contain call stacks. |
| `--allow-incomplete-ranks` | Allows best-effort analysis when rank files are missing. | Optional. Disabled by default; the result cannot replace a complete-rank analysis. |
| `-v`, `--verbose` | Outputs verbose logs and more entry information. | Optional. Disabled by default. |
| `--mismatch_cap` | Limits the maximum number of mismatches reported for a single process group. | Optional. int type, default 10. |
| `--transform-ft` | Transforms the process group configuration of TorchFT replicas for analysis using global ranks. | Optional. `--group-world-size` must be specified at the same time. |
| `--group-world-size` | Number of ranks in a single TorchFT replica. | Optional. Required when using `--transform-ft`, and must be a positive integer. |
| `-h`, `--help` | Show help information. | Optional. |

`--selected-ranks` and `--pg-filters` only filter the display; they do not change the collection scope, nor do they load only the specified rank files. For complete matching, prepare the files of all members of the relevant process group and do not use `-j`.

### Viewing the Analysis Results

When troubleshooting, first confirm that the files belong to the same job, check for missing ranks and version information, and then look at the process group and communication sequence in which the mismatch first appears. Next, compare the operation types, input/output shapes, data types, and states of the relevant ranks, and use the call stacks and business branches to locate the cause.

**Table 4**  Main fields in the raw FR data

| Field | Description |
| --- | --- |
| `version` | Schema version of the FR data, determined by the TorchNPU version that wrote the dump. The current mainline writes `2.10`; earlier versions may write `2.4`. |
| `pg_config` | Process group name, description, and member rank information, used to reconstruct PG relationships. |
| `entries` | List of communication entries exported this time from the ring buffer. |
| `process_group`, `pg_id` | Name, description, and identifier of the process group to which the entry belongs. |
| `record_id` | Record number, used to order the entries within the buffer. |
| `collective_seq_id`, `p2p_seq_id`, `is_p2p` | Sequence information and operation category of collective communication and point-to-point communication respectively; the two kinds of sequences cannot be mixed into the same count. |
| `profiling_name` | Operation name including the backend prefix, for example `hccl:all_reduce`. Dumps from earlier versions may leave this empty, and a community analyzer that relies on this field cannot parse such entries. |
| `input_sizes`, `output_sizes` | Shape lists of the input and output tensors. |
| `input_dtypes`, `output_dtypes` | Data type lists of the input and output tensors. |
| `state` | State observed by the recorder: `scheduled`, `started`, or `completed`. |
| `time_created_ns`, `time_discovered_started_ns`, `time_discovered_completed_ns` | Time when the host created or observed the state, in nanoseconds; they cannot be used directly as device execution duration or as a cross-machine unified clock. |
| `duration_ms` | Device execution duration, output only when it can be computed, in milliseconds; timing must be enabled and conditions such as completion must be met. Missing does not mean 0. |
| `frames` | Call stack information included in this dump; may be missing when call stack output or additional snapshots are disabled. |

`scheduled` means the start has not yet been observed, `started` means the start has been observed but the completion has not yet been observed, and `completed` means the completion has been observed. State differences within a single snapshot may also come from different collection times; do not determine the root cause from state differences alone.

**Table 5**  Common matching results

| Result | Description and troubleshooting direction |
| --- | --- |
| `FULLY_MATCHED` | This comparison meets the matching conditions; it does not mean the training job or all communication has ended successfully. |
| `COLLECTIVE_TYPE_MISMATCH` | The operation types are inconsistent. Check the communication call order and business branches of each rank. |
| `SIZE_OR_SYNTAX_MISMATCH` | The input/output sizes or operation format do not conform to the matching rules. Check the tensor shapes, element counts, and operation requirements. |
| `COLLECTIVE_STATE_MISMATCH` | The operation states are inconsistent. Judge in combination with the collection time, preceding operations, and progress. |
| `COLLECTIVE_DTYPE_MISMATCH` | The input/output data types are inconsistent. Check the tensor construction logic of each rank. |
| `UNDECIDED` | Cannot be determined from the current two records alone; more rank information or subsequent checks are needed. |
| Missing participating ranks | Check whether files are missing, whether records were overwritten by the ring buffer, and whether the corresponding rank entered this communication. |

The analysis database exported by `-o` is in pickle format. The database generated by the community tool accesses each rank's communication calls through `db.ncclcalls`, and HCCL operation names still start with `hccl:`. Scripts that read this database should use `db.ncclcalls`.

If your database was exported by the repository's original local tool `tools.flight_recorder.fr_trace`, its call list field is `db.hcclcalls`, and the file references Python types of the local tool. You can read it in the environment that generated the database, or re-analyze and export it with the community tool using the retained original FR main files of each rank. For raw dumps of the earlier HCCL schema v2.4, process them in an analysis environment that matches them.

## Usage Examples

### Configuring Automatic Fault Dump

Configure the following variables before starting training, then start the training script that uses the HCCL backend as usual:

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

On TorchNPU versions that support only the legacy variable names, replace `TORCH_FR_BUFFER_SIZE` and `TORCH_FR_DUMP_TEMP_FILE` in the example with `TORCH_HCCL_TRACE_BUFFER_SIZE` and `TORCH_HCCL_DEBUG_INFO_TEMP_FILE`, respectively.

If you need device execution duration or C++ call stacks, you can additionally configure:

```bash
export TORCH_HCCL_ENABLE_TIMING=1
export TORCH_FR_CPP_STACK=1
```

If you want to override the additional collection at the WatchDog exception exit, you can further set:

```bash
export TORCH_HCCL_EXTRA_DUMP_ON_EXEC=1
```

The preceding settings do not actively create communication errors; files are generated only when the corresponding diagnostic conditions are met.

### Analyzing and Exporting the Database

Following "Preparing the Analysis Directory", copy the FR main files of the same batch into `./fr_analysis`. The following command explicitly specifies the prefix and exports the database outside the input directory.

```bash
python -m torch.distributed.flight_recorder.fr_trace ./fr_analysis \
  --prefix comm_lib_trace_rank_ -o ./output.pkl
```

After installing `tabulate`, you can print only the entries of the specified ranks and output the saved call stacks.

```bash
python -m torch.distributed.flight_recorder.fr_trace ./fr_analysis \
  -j --selected-ranks 0 1 --print_stack_trace
```

If you need to transform a TorchFT dump where each replica contains 4 ranks, run the following command.

```bash
python -m torch.distributed.flight_recorder.fr_trace ./fr_analysis \
  --transform-ft --group-world-size 4
```

The TorchFT parameters are only used for the offline transformation of the corresponding dump data and are not required configuration for ordinary HCCL training.

## Constraints

- The collection feature targets the HCCL backend. Automatic monitoring dumps, pipe dumps, and Python thread call stack collection require the corresponding Python runtime environment.
- When using the regular automatic dump, enable FR recording, heartbeat monitoring, and regular dumps as described in the "Triggering a Dump" section, and it is recommended to set `TORCH_HCCL_ASYNC_ERROR_HANDLING=1` and `TORCH_HCCL_BLOCKING_WAIT=0`. If you also want WatchDog to attempt an additional dump when catching a standard exception, you can set `TORCH_HCCL_EXTRA_DUMP_ON_EXEC=1` separately.
- For the configuration relationship between WatchDog and communication timeouts, see [WatchDog](watchdog.md). The heartbeat timeout, communication execution timeout, process group timeout, and FR dump wait time cannot be treated as the same configuration.
- After a synchronous communication submission fails, or in `TORCH_HCCL_ASYNC_ERROR_HANDLING=0` (NoHandling) mode, proactive collection may be limited by the communication event lifecycle and cause the process to exit abnormally.
- For some communicator errors or asynchronous error query failures, when the exception-exit additional dump is not enabled, the process may terminate before generating files; even when enabled, it is still affected by diagnostic request contention, collection, and write conditions, and there is no guarantee that every rank has a file.
- A Store fault, a process exiting outside the HCCL error path, failure to acquire the GIL, or low-level I/O blocking can all lead to missing data. Dumps are best-effort collection and cannot promise a fixed exit time limit or file generation result.
- The ring buffer may overwrite records from before the fault. The tool aligns the available windows by each rank's starting `record_id`; when the windows are insufficient, ranks are missing, or the history of complex merged operations is incomplete, the matching results may be limited. The absence of a reported mismatch does not mean that all communication completed correctly.
- Call stack collection, timing, larger buffers, and dumps all add resource overhead; configure them according to troubleshooting needs. FR and its offline database do not replace a full profiling tool, and you cannot infer the execution of all communication kernels from them.
- **Known analysis limitations**: When an all-reduce is executed first and the first batch of P2P is submitted afterward, the identical collective and P2P sequence numbers may cause group analysis to fail; the entire batch of records for HCCL native batched P2P is named `hccl:UNKNOWN`, and the community analyzer currently rejects this operation name.
