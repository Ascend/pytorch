# TORCH\_FR\_DUMP\_DYNAMIC\_FILE\_NAME

## Function Description

When HCCL is used as the communication backend, this environment variable controls whether Flight Recorder writes diagnostic data using a dynamic file name.

- 0: Uses the static mode and automatically appends the global rank number after the output prefix.
- 1: Uses the dynamic mode. It reads `TORCH_FR_DUMP_TEMP_FILE` on each write, writes to the exact path, and does not append the rank number.

The default value is 0.

> [!NOTE]
>
> This variable is read when the default writer is created for the first time. The dynamic mode allows `TORCH_FR_DUMP_TEMP_FILE` to be modified later to change the location of the next write, but it does not automatically generate timestamps or increment file names.

## Configuration Example

Set the path in each training worker before the first dump. The following is a Python configuration example, where `RANK` is set for each worker by `torchrun`:

```python
import os
from pathlib import Path

# Create the dump directory and generate an independent file path for each global rank.
trace_dir = Path("./trace_dir").resolve()
trace_dir.mkdir(parents=True, exist_ok=True)
# The dynamic mode uses the path below directly and no longer appends the rank number when writing.
os.environ["TORCH_FR_DUMP_DYNAMIC_FILE_NAME"] = "1"
os.environ["TORCH_FR_DUMP_TEMP_FILE"] = str(
    trace_dir / f"comm_lib_trace_rank_{os.environ['RANK']}"
)
```

## Usage Constraints

- [TORCH\_FR\_DUMP\_TEMP\_FILE](TORCH_FR_DUMP_TEMP_FILE.md) must be configured at the same time. If this variable is empty or not set, opening the file fails, and it does not fall back to the old variable or the default path.
- Multiple ranks must not share the same exact path; otherwise, they may overwrite each other. Reusing the same path also overwrites the previous record.
- Offline analysis tools still require the file name to end with the rank number, for example, `comm_lib_trace_rank_0`. Arbitrary dynamic file names must be organized by rank before analysis.
- This variable affects only Flight Recorder diagnostic data files and does not change the naming rule of independent Python thread call stack files.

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
