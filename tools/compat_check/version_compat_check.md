# torch version compatibility check tool

## Tool Background

torch_npu master uses a single code branch to support multiple upstream PyTorch versions simultaneously (the current supported lower limit is 2.13). To keep version checks out of business code, all version differences are isolated in a unified compatibility adapter layer:

- **Python side**: wrapper functions under `torch_npu/_compat/`, which read `torch.__version__` at runtime.
- **C++ side**: header files and compile-time macros under `torch_npu/csrc/_compat/`, which read `TORCH_VERSION_MAJOR / TORCH_VERSION_MINOR` at build time.

**Core principle: business code should preferentially call the unified interfaces/symbols provided by the _compat layer and should not write version checks.** Version differences exist only within the `_compat` layer.

### Python Side Solution

Python compatibility points follow the "wrapper function + runtime if" pattern:

1. Add a wrapper function to a module under `_compat`.
2. Inside the function, use `if CURRENT_VERSION >= (X, Y)` to call the new or old API.
3. Business code only needs `from torch_npu._compat.xxx import wrapper_function` and calls it, without being aware of versions.

Example (the following is a general pattern for demonstration, where `COMPAT(>= 2.14)` is only illustrative):

```mermaid
flowchart TD
    ROOT["business code calls<br/>some_compat_wrapper(*args)"]
    V["version.py<br/>CURRENT_VERSION = _parse(torch.__version__)"]
    D{"CURRENT_VERSION >= (2,14)?"}
    D -- "Yes" --> B1["new_api(*args)<br/>2.14+ new interface"]
    D -- "No" --> B2["old_api(*args)<br/>old interface"]
    B1 --> UPNEW["upstream PyTorch >= 2.14"]
    B2 --> UPOLD["upstream PyTorch <= 2.13"]
    ROOT --> D
    V -. provides the version number .-> D
```

Python side annotation specification (written above each compatibility block):

```python
# COMPAT(>= 2.14): description of the upstream interface signature change
# CAN REMOVE when MIN_SUPPORTED >= (2, 14): use the new interface directly
# Note: CAN REMOVE is a documentation hint for maintainers and is not enforced by the check_compat tool.
def some_compat_wrapper(*args):
    if CURRENT_VERSION >= (2, 14):
        return new_api(*args)
    return old_api(*args)
```

### C++ Side Solution

C++ compatibility points follow the "header file + compile-time macro" pattern:

1. `#include <torch_npu/csrc/_compat/version.h>`.
2. In the `_compat` header file, use `#if TORCH_NPU_VERSION_GE(X, Y)` to separate the new and old implementations.
3. Business code only includes this header file and uniformly uses the aliases/functions, without writing `#if`.

Example (the following is a general pattern for demonstration, where `TORCH_NPU_VERSION_GE(2, 14)` is only illustrative):

```mermaid
flowchart TD
    ROOT["business code includes<br/>torch_npu/csrc/_compat/xxx.h"]
    V["version.h<br/>TORCH_NPU_VERSION_GE(MAJOR, MINOR)<br/>based on &lt;torch/version.h&gt;"]
    D{"TORCH_NPU_VERSION_GE(2, 14)?"}
    D -- "1 (Yes)" --> B1["2.14+ new implementation"]
    D -- "0 (No)" --> B2["old implementation"]
    B1 --> UPNEW["upstream PyTorch >= 2.14"]
    B2 --> UPOLD["upstream PyTorch <= 2.13"]
    ROOT --> D
    V -. provides the macro at compile time .-> D
```

C++ side annotation specification:

```cpp
// COMPAT(>= 2.14): description of the upstream symbol change
// CAN REMOVE the version branches below when MIN_SUPPORTED >= (2, 14)
#if TORCH_NPU_VERSION_GE(2, 14)
using SomeType = new_type;
#else
using SomeType = old_type;
#endif
```

## Tool Usage

This tool checks the following aspects through static code analysis and generates a report. When a source code change involves multi-version compatibility changes, run this tool to check:

- Version consistency: the minimum supported version is consistent across version.py, version.h, and version.txt, and no COMPAT threshold can exceed the maximum value in version.txt.
- No outdated code logic: version branches whose threshold is smaller than or equal to the minimum version are invalid code and must be removed.
- Each version branch must carry a COMPAT(>= X.Y) comment, and the comment logic must be consistent with the branch logic.

### How to Run

- Run directly:

```python
python tools/compat_check/version_compat_check.py
```

- Or specify a parameter to output an additional report:

```python
python tools/compat_check/version_compat_check.py --report=check_compat_report_v1.txt
```
