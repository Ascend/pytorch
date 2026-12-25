# TORCH\_FR\_DUMP\_TEMP\_FILE

## Function Description

When using HCCL as the communication backend, this environment variable configures the output path and file name of Flight Recorder diagnostic data.

This variable specifies only the output location and does not trigger dumping. For automatic dumping and manual collection methods, see [Flight Recorder](../../../developer_notes/fault_diagnosis/flight_recorder.md). Repeated writes to the same file by the same rank overwrite existing content. You are advised to use independent directories for different training tasks.

- Static mode: The variable value is a file name prefix that contains a directory. The generated file name is `<prefix><rank>`, where `rank` is the global rank number.
- Dynamic mode: After [TORCH\_FR\_DUMP\_DYNAMIC\_FILE\_NAME](TORCH_FR_DUMP_DYNAMIC_FILE_NAME.md) is set to 1, the variable value is an exact file path. It is re-read every time data is written to disk, and the rank is not automatically appended.

In static mode, the configuration priority from high to low is `TORCH_FR_DUMP_TEMP_FILE`, `TORCH_HCCL_DEBUG_INFO_TEMP_FILE`, and the default cache path.

When neither variable is set, the default paths are as follows:

| Configuration | Default output path |
| --- | --- |
| `XDG_CACHE_HOME` not set | `$HOME/.cache/torch/comm_lib_trace_rank_<rank>`. |
| `XDG_CACHE_HOME` set | `$XDG_CACHE_HOME/torch/comm_lib_trace_rank_<rank>`. |
| Neither `XDG_CACHE_HOME` nor `HOME` set | `/tmp/.cache/torch/comm_lib_trace_rank_<rank>`. |

> [!NOTE]
>
> - The static prefix is fixed when the default writer is first created. In dynamic mode, only `TORCH_FR_DUMP_TEMP_FILE` is read each time data is written to disk. When the path is empty or not set, the process does not fall back to `TORCH_HCCL_DEBUG_INFO_TEMP_FILE` or the default prefix. The HCCL writer does not read the community variable `TORCH_NCCL_DEBUG_INFO_TEMP_FILE`.
> - The specified directory should be created in advance, and the current training process must have write access to it. The default cache directory is automatically created. You do not need to configure a custom prefix only as a directory path.
> - In dynamic mode, each rank must be configured with a complete path that does not conflict with others. If offline analysis tools are used, the file name must follow the naming conventions.
> - Independent Python thread call stack files are generated according to the `<prefix><rank>_py_traceback` rule and do not change to exact paths following the dynamic Flight Recorder file name rules.
> - Even if a custom output path is specified, the current implementation still prepares the default cache directory. Ensure that the cache root directory has permission to create directories.

## Configuration Example

Specifies a static prefix:

```bash
mkdir -p ./trace_dir
export TORCH_FR_DUMP_TEMP_FILE="$PWD/trace_dir/comm_lib_trace_rank_"
```

The files of rank 0 and rank 1 are `./trace_dir/comm_lib_trace_rank_0` and `./trace_dir/comm_lib_trace_rank_1`, respectively.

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
