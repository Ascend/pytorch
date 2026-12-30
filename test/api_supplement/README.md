# Ascend/pytorch API Consistency Test Case Supplement Specification

## 1. Background and Goals

There are currently a large number of APIs in PyTorch and Ascend/pytorch that do not have test cases. To fill the coverage systematically, add a separate directory under the `test/` directory of the repository, dedicated to new API test cases. The test cases must cover dimensions such as **functionality, memory, and determinism**, the directories are created level by level according to namespaces such as `torch.nn.XX` and `torch.jit.xx`, and finally **each API corresponds to one test file**.

At the same time, add tags or markers so that these test cases **do not actually run in regular CI** and are triggered only in full regression or designated Nightly tasks.

## 2. Directory Specification

- The top-level directory is recommended to be `test/api_supplement/`, with a README that explains its purpose and how to run it.
- Create directories level by level according to the public API namespace, replace the dot `.` with the path separator `/`, and do not use dots in directory or file names.
- A class method directory must contain the module name (if applicable), class name, and method name; the path of an inherited method is determined by the API object actually covered.
- Test cases for the same API, covering functionality, memory, determinism, and so on, are placed in the same file, and files are not split by coverage dimension.

For example, the directory structure of `torch.nn.functional.relu` and `torch.jit.script` is as follows:

```text
test/
└── api_supplement/
    ├── README.md
    └── torch/
        ├── nn/
        │   └── functional/
        │       └── test_torch_nn_functional_relu.py
        └── jit/
            └── test_torch_jit_script.py
```

## 3. Naming Specification

### 3.1 File Naming

The file name uses the format `test_<api_full_name_underscored>.py`, replacing dots in the API full name with underscores. Identifiers such as class names keep their public case and are not forced to lowercase.

### 3.2 Test Method Naming

Test methods use lowercase letters and underscores, following the `test_<api_name>[_<dimension>...]_<scenario>` format. `scenario` describes the dtype, shape, parameter, or scenario; regular functional test cases do not add extra dimension fields.

Special coverage dimensions must use the following standard fields:

| Coverage Dimension | Naming Field | Example |
| --- | --- | --- |
| Backward | `backward` | `test_relu_backward_fp32` |
| Memory | `memory` | `test_relu_memory_repeated_calls` |
| Deterministic | `deterministic` | `test_relu_deterministic_fixed_seed` |
| Boundary | `boundary` | `test_relu_boundary_empty_tensor` |
| Small value range | `small` | `test_relu_small_fp16` |

Multi-dimension fields are combined in the order `backward`, `memory`, `deterministic`, `boundary`, `small`, and abbreviations such as `mem`, `bwd`, `det`, `edge` must not be used.

## 4. Test Case Writing and Coverage Requirements

### 4.1 Basic Requirements

- Use `unittest`, the `TestCase` provided by the repository, and `run_tests()`. Using the pytest API is prohibited.
- Use device abstractions such as `self.device_name`; do not hardcode devices in business logic. Test cases must be portable across NPU/CUDA.
- Numerical or state results must be compared with the CPU Golden or an explicit native contract; floating-point results use the repository-approved precision comparison method.
- Do not verify only that an API is callable, does not error, has the correct shape/dtype, or has finite values; the actual semantics of the API must be verified.

### 4.2 Minimal Example

The following example refers to the `torch/optim` test cases and demonstrates unified trigger markers, NPU-first/GPU fallback, and CPU Golden comparison. The example shows only the minimal structure; when submitting formally, complete the applicable coverage dimensions.

```python
# -*- coding: utf-8 -*-
"""API: torch.nn.functional.relu
Coverage: functional correctness for normal inputs, comparing NPU/GPU with CPU Golden.
Not covered: other dimensions are examples only; complete them or explain the reason in the formal test case according to the specification.
"""
import os
import unittest

import torch

RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"
SKIP_REASON = "Set RUN_SUPPLEMENT_API_TESTS=1 to run supplement API tests"

DEVICE_NAME = None
if RUN_FLAG:
    try:
        import torch_npu  # noqa: F401
        if torch.npu.is_available():
            DEVICE_NAME = "npu"
    except (ImportError, AttributeError):
        pass
    if DEVICE_NAME is None:
        if not torch.cuda.is_available():
            raise RuntimeError("No available NPU or GPU device.")
        DEVICE_NAME = "cuda"

if DEVICE_NAME == "npu":
    from torch_npu.testing.testcase import TestCase, run_tests
else:
    from unittest import TestCase

    def run_tests():
        unittest.main()


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestRelu(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_relu_fp32_1d(self):
        cpu_input = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float32)
        expected = torch.relu(cpu_input)
        actual = torch.relu(cpu_input.to(self.device))
        torch.testing.assert_close(actual.cpu(), expected)


if __name__ == "__main__":
    run_tests()
```

When no available NPU or GPU is detected, the example raises `RuntimeError` directly and must not fall back to CPU.

### 4.3 Coverage Dimensions

Each API must cover functionality at least; other dimensions are added according to the API characteristics. When a dimension is not applicable or not covered, the reason must be stated.

| Dimension | Core Requirement |
| --- | --- |
| Functionality | Cover normal inputs, applicable dtype/shape, key parameters, and the training/eval modes of the module. |
| Memory | Check the memory trend after repeated calls or in-place storage reuse to avoid obvious leaks or abnormal usage. |
| Deterministic | Fix the input, device, and random seed, and verify that multiple runs produce consistent results or meet the precision requirement. |
| Backward | For APIs that support backpropagation, verify the gradient shape, dtype, and values. |
| Boundary | Cover applicable empty inputs, extreme values, boundary shapes, and parameter boundaries. |
| Small value range | For APIs with precision or overflow risks, cover small value range inputs such as values close to zero. |

### 4.4 API Contract and Semantics

- **Parameters and scenarios**: Specify the full API name and signature, and cover default/explicit arguments, parameter types, enumeration options, normal and abnormal scenarios. Abnormal behavior must conform to the native semantics; do not require exceptions to be raised without reason.
- **Coverage matrix**: Analyze empty/non-empty, enumeration options, parameter types, passing/not passing arguments, equivalence classes/boundary values, normal arguments, abnormal arguments, and mixed device types. Mark each item as "covered", "not applicable", or "not covered", and associate it with the actual test method.
- **State and computation**: Stateful APIs must verify the state before and after calls, return values, repeated calls, and reference relationships; computation APIs must verify the actual values, state updates, or theoretical results.
- **Serialization and Hook**: As applicable, cover the serialization structure, save/load round trips, continuous execution after loading, and the triggering, order, parameters, unregistration, and invalid callbacks of Hooks.
- **Inheritance and versions**: Specify the guarded base class, subclass, or overload behavior; do not replace the coverage of all subclasses with base class test cases; version-related behavior follows the target PyTorch version, and constraints must be noted.
- **Device differences**: When a dedicated device is unavailable, skip only the scenarios that truly cannot run and explain the reason; device-independent behavior and verifiable exception contracts must still be preserved.

### 4.5 File Header Notes

The file header lists the test purpose, full API name and signature, coverage matrix, corresponding test methods, uncovered items, and reasons in Simplified Chinese. The description must be consistent with the actual test cases, and covered items that are not actually executed must not be marked.

## 5. Merge Specification

Complete the following self-checks before submission:

- [ ] Directory, file name, and test method naming conforms to the specification, and each API corresponds to one independent file.
- [ ] The coverage dimensions are complete, the file header matrix is consistent with the actual test cases, and all not-applicable and not-covered items have reasons.
- [ ] Functionality, state, values, serialization, Hook, inheritance, and version-related semantics have been verified according to the API characteristics.
- [ ] When NPU/GPU environments are available, full verification is completed separately; missing environments, failures, and skipped items are all reported truthfully.
- [ ] The PR provides the coverage list, test commands, execution environment, and actual results; do not provide only the collection success results.

## 6. Trigger Specification

### 6.1 Regular CI and Full Regression (to be integrated)

New test cases are controlled by unified markers such as `RUN_SUPPLEMENT_API_TESTS`. Regular CI does not set this variable, so the test cases must not actually run, and test cases in this directory follow this rule automatically; full regression or designated Nightly tasks set this variable to `1` to ensure that the test cases actually run rather than being merely collected.

### 6.2 Nightly Tiered Execution

Nightly provides the following execution scopes; when not specified, `full` runs by default:

| Scope | Execution Requirement |
| --- | --- |
| `full` | By default, run all non-blacklist test cases, including whitelist test cases, without running them twice. |
| `whitelist` | Run high-priority APIs in batches, with standalone or on-demand triggering supported; the list must match precisely and record the reasons for adjustment. |
| `blacklist` | By default, exclude slow test cases and special test cases from the full run, and run them respectively through slow test case tasks or dedicated tasks that meet the environment conditions. |

Unified requirements:

- The batch strategy groups stably by directory, API, coverage dimension, or historical duration, and uses the standard naming fields for filtering and statistics.
- The blacklist has higher priority than the whitelist; each entry records the full test case name, reason, execution method, and owner, and slow test cases include the historical duration whenever possible.
- Blacklist test cases must not permanently lose coverage, and special test cases must not enter the default full run when the environment is not satisfied.
- Each batch outputs the planned count, actually executed count, passed count, failed count, and skipped count; all skipped items must have clear reasons, and a single batch failure must not cause the results of other batches to be lost.
