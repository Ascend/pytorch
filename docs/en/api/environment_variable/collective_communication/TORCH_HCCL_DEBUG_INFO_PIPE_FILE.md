# TORCH\_HCCL\_DEBUG\_INFO\_PIPE\_FILE

## Function Description

When HCCL is used as the communication backend, this environment variable specifies the prefix of the named pipe used to manually trigger an FR dump. The monitoring thread creates `<prefix><rank>.pipe` for the default process group. Writing any non-empty content to the pipe requests the current rank to collect diagnostic information asynchronously.

The default value is an empty string, which means no named pipe is created.

> [!NOTE]
>
> This variable specifies the trigger entry. The output location of FR data files is determined by output path configurations such as `TORCH_FR_DUMP_TEMP_FILE`. A pipe request triggers only the current rank, and training can continue after collection.

## Configuration Example

Set the variables before starting the training process:

```bash
mkdir -p ./trace_dir
export TORCH_FR_BUFFER_SIZE=2000
export TORCH_HCCL_ENABLE_MONITORING=1
export TORCH_HCCL_DUMP_ON_TIMEOUT=1
export TORCH_HCCL_DEBUG_INFO_PIPE_FILE="$PWD/fr_request_rank_"
export TORCH_FR_DUMP_TEMP_FILE="$PWD/trace_dir/comm_lib_trace_rank_"
```

After the training process creates the pipe, request collection from rank 0 in another terminal on the same machine:

```bash
test -p ./fr_request_rank_0.pipe && printf 'dump\n' > ./fr_request_rank_0.pipe
```

## Usage Constraints

- This variable is read when the HCCL process group is initialized. The runtime environment must support named pipes, monitoring must be enabled, and the valid value of the FR buffer must be greater than 0.
- The parent directory of a custom prefix must be created in advance and writable. The default process group is responsible for creating the pipe. Multiple HCCL process groups in this process share FR records.
- Different jobs should use different pipe prefixes. A pipe with the same name is removed and recreated during initialization.
- Asynchronous collection through a pipe does not wait for the dump to complete, nor does it broadcast to other ranks. If a multi-rank snapshot is required, send requests to the pipe on the machine where each rank resides.
- Filtering of call stacks and active entries is controlled by [TORCH\_INCLUDE\_STACK\_TRACE](TORCH_INCLUDE_STACK_TRACE.md) and [TORCH\_INCLUDE\_ONLY\_ACTIVE](TORCH_INCLUDE_ONLY_ACTIVE.md).
- Setting `TORCH_HCCL_DUMP_ON_TIMEOUT=0` does not disable the pipe, but it adjusts the polling interval of the monitoring loop, which may delay request responses.
- After a synchronous communication submission fails, or when collection is proactively triggered in `TORCH_HCCL_ASYNC_ERROR_HANDLING=0` (NoHandling) mode, the process may exit unexpectedly due to the lifecycle limit of communication events. For details, see [Flight Recorder](../../../developer_notes/fault_diagnosis/flight_recorder.md).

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
