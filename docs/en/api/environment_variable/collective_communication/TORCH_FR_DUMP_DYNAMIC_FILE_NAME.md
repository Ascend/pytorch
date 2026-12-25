# TORCH\_FR\_DUMP\_DYNAMIC\_FILE\_NAME

## Function Description

When using HCCL as the communication backend, this environment variable controls whether Flight Recorder writes diagnostic data with dynamic file names.

- 0: Uses the static mode, in which the global rank number is automatically appended after the output prefix.
- 1: Uses the dynamic mode, in which `TORCH_FR_DUMP_TEMP_FILE` is read every time data is written to disk and data is written to the exact path without appending the rank number.

Default value: 0.

> [!NOTE]
>
> This variable is read when the default writer is first created. In dynamic mode, `TORCH_FR_DUMP_TEMP_FILE` can be modified later to change the write location for the next dump, but timestamps are not automatically generated and file names are not automatically incremented.

## Configuration Example

Set the path in each training worker before the first dump. The following is a Python configuration example, in which `RANK` is set by `torchrun` for the worker:

```python
import os
from pathlib import Path

# Create the dump directory and generate an independent file path for each global rank.
trace_dir = Path("./trace_dir").resolve()
trace_dir.mkdir(parents=True, exist_ok=True)
# In dynamic mode, the path below is used directly, and no rank number is appended when writing.
os.environ["TORCH_FR_DUMP_DYNAMIC_FILE_NAME"] = "1"
os.environ["TORCH_FR_DUMP_TEMP_FILE"] = str(
    trace_dir / f"comm_lib_trace_rank_{os.environ['RANK']}"
)
```

## Usage Constraints

- [TORCH\_FR\_DUMP\_TEMP\_FILE](TORCH_FR_DUMP_TEMP_FILE.md) must also be configured. When this variable is empty or not set, opening the file fails, and the process does not fall back to the old variable or the default path.
- Multiple ranks cannot share the same exact path; otherwise, they may overwrite each other. Reusing the same path also overwrites the previous records.
- Offline analysis tools still require the file name to end with a rank number, for example, `comm_lib_trace_rank_0`. Arbitrary dynamic file names need to be organized by rank before analysis.
- This variable affects only Flight Recorder diagnostic data files and does not change the naming rules of independent Python thread call stack files.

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
