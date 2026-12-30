# Flight Recorder Analysis

A training task getting stuck is a major and critical problem that blocks AI large-scale distributed cluster training. Currently, you have to wait for the collective communication to time out to detect it, which affects cluster availability. The framework must support detecting stuck training tasks, identify them in advance, and save the necessary diagnostic information to improve problem locating efficiency and cluster device availability. When HeartbeatMonitor does not detect heartbeats for a long time, the training task is considered stuck, and diagnostic information saving is triggered.
Main functions include: parsing trace data files of multiple ranks, rebuilding process groups and member relationships, detecting communication mismatches (type, size, status, and so on), and providing detailed error reports and debugging information.

# Usage

## 1 Enabling the Flight Recorder

Set the environment variables as follows to enable the Flight Recorder.

```shell
export TORCH_HCCL_ENABLE_MONITORING=1 # whether to enable stuck-task detection
export TORCH_HCCL_DUMP_ON_TIMEOUT=1 # whether to save diagnostic information
export TORCH_HCCL_TRACE_BUFFER_SIZE=1 # number of collective communication states to save
export TORCH_HCCL_HEARTBEAT_TIMEOUT_SEC=20 # heartbeat timeout, that is, how long the training service has not delivered a collective communication operator before it is determined to be stuck. The default is 10 minutes, in seconds. (It must be smaller than HCCL_EXEC_TIMEOUT to avoid the collective communication reporting a timeout error first.)
export TORCH_HCCL_DEBUG_INFO_TEMP_FILE=/tmp/  # file path for saving diagnostic information
```

## 2 Tool Usage

```shell
python fr_trace.py <trace_dir> [options]
```

## 3 Input Parameter Description

| Parameter | Meaning | Usage Restriction |
| --- | --- | --- |
| `trace_dir` | Directory containing the trace files, one file per rank, with the naming format `<prefix>_<rank>`. | Optional. Data type: string |
| `--selected-ranks` | Specifies the list of ranks whose traces are to be displayed. | Optional. Data type: int list. Must be used together with `--just-print-entries`. |
| `--allow-incomplete-ranks` | Allows best-effort analysis of incomplete rank data and outputs the result. | Optional. No parameter value. Disabled by default. |
| `--pg-filters` | Specifies the list of filter conditions for the process groups (PGs) to be displayed, which can be PG names or descriptions. | Optional. Data type: string list. Must be used together with `--just-print-entries`. |
| `-o`, `--output` | Specifies the output file path. | Optional. Data type: string. No output file by default. |
| `-p`, `--prefix` | Specifies the file name prefix used to extract the rank. If not specified, a common prefix is inferred. | Optional. Data type: string. No prefix by default. |
| `-j`, `--just-print-entries` | Only prints the trace entries without performing a full analysis. | Optional. No parameter value. Disabled by default. |
| `-v`, `--verbose` | Enables verbose log output. | Optional. No parameter value. Disabled by default. |

## Usage Example

```bash
python script.py trace_dir --selected-ranks 0 1 2 --allow-incomplete-ranks --pg-filters pg1 pg2 -o output.pkl -p prefix_ -j -v
```
