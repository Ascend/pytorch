# TORCH\_HCCL\_DEBUG\_INFO\_PIPE\_FILE

## Function Description

When using HCCL as the communication backend, this environment variable specifies the named pipe prefix for manually triggering FR dumping. The monitoring thread creates `<prefix><rank>.pipe` for the default process group. Writing any non-empty content to the pipe can request the current rank to asynchronously collect diagnostic information.

Default value: empty string. No named pipe is created.

> [!NOTE]
>
> This variable specifies the trigger entry. The output location of FR data files is determined by output path configurations such as `TORCH_FR_DUMP_TEMP_FILE`. Pipe requests only trigger the current rank, and training can continue after collection.

## Configuration Example

Set the variable before starting the training process:

```bash
# Create the output directory for FR data files.
mkdir -p ./trace_dir

# Enable the flight recorder and set the buffer capacity to 2000 records.
export TORCH_FR_BUFFER_SIZE=2000
# Enable HCCL heartbeat monitoring.
export TORCH_HCCL_ENABLE_MONITORING=1
# Enable regular automatic dumping as well.
export TORCH_HCCL_DUMP_ON_TIMEOUT=1

# Set the path prefixes for the trigger pipe and FR data files separately.
export TORCH_HCCL_DEBUG_INFO_PIPE_FILE="$PWD/fr_request_rank_"
export TORCH_FR_DUMP_TEMP_FILE="$PWD/trace_dir/comm_lib_trace_rank_"
```

After the training process creates the pipe, request collection from rank 0 in another terminal on the same machine:

```bash
test -p ./fr_request_rank_0.pipe && printf 'dump\n' > ./fr_request_rank_0.pipe
```

## Usage Constraints

- This variable is read when the HCCL process group is initialized. A runtime environment that supports named pipes is required, monitoring must be enabled, and the effective value of the FR buffer must be greater than 0.
- The parent directory of the custom prefix must be created in advance and be writable. The default process group is responsible for creating the pipe. Multiple HCCL process groups of the process share FR records.
- Different tasks should use different pipe prefixes. During initialization, an old pipe with the same name is removed and recreated.
- Pipe-based asynchronous collection does not wait for dumping to complete and is not broadcast to other ranks. For a multi-rank snapshot, send requests to the pipes on the machines where the ranks reside.
- Call stack and active entry filtering is controlled by [TORCH\_INCLUDE\_STACK\_TRACE](TORCH_INCLUDE_STACK_TRACE.md) and [TORCH\_INCLUDE\_ONLY\_ACTIVE](TORCH_INCLUDE_ONLY_ACTIVE.md).
- Setting `TORCH_HCCL_DUMP_ON_TIMEOUT=0` does not disable the pipe, but adjusts the polling interval of the monitoring loop, which may delay request responses.
- After a synchronous communication submission fails, or when actively collecting in `TORCH_HCCL_ASYNC_ERROR_HANDLING=0` (NoHandling) mode, the process may exit abnormally due to communication event lifecycle restrictions. See [Flight Recorder](../../../developer_notes/fault_diagnosis/flight_recorder.md).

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
