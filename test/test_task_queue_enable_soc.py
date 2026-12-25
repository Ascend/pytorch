"""Tests for the SoC-dependent TASK_QUEUE_ENABLE default added in GetTaskQueueEnable().

New semantics under test (torch_npu/csrc/core/npu/register/OptionsManager.cpp):
  - On Ascend960 and any later SoC the default (TASK_QUEUE_ENABLE unset) is
    0 (direct launch); on earlier SoCs the default stays 1.
  - An explicitly set TASK_QUEUE_ENABLE always overrides the SoC default,
    so users may force-enable the task queue on direct-launch SoCs (=1 or
    =2).
  - ASCEND_LAUNCH_BLOCKING short-circuits everything to 0 (sanitized away
    here so it cannot mask the semantics under test).

Illegal values (not in {0, 1, 2}) are intentionally NOT covered, per scope.

Observability:
  - The effective value is resolved once into a C++ function-local static,
    therefore every case runs in its own subprocess with a controlled env
    (same pattern as test_dvm.py).
  - The test checks the existing "TaskQueue is enable" initialization log
    emitted by each subprocess. NPUStream only calls Repository::InitRepo when
    task queue is enabled, and InitRepo emits this log; no test-only product
    interface is required.
  - Modes 1 and 2 both initialize the queue. Their mode-specific behavior is
    existing functionality and is outside this test's scope.

The unset-default case is asserted according to the host SoC; on other hosts
all cases still verify the regression part (explicit values respected, default
unchanged).
"""

import os
import subprocess
import sys
import textwrap
import unittest
from concurrent.futures import ThreadPoolExecutor

import torch_npu  # noqa: F401  # fail fast if the host has no NPU runtime
from torch_npu.npu._backends import get_soc_version

# c10_npu::SocVersion::Ascend960; direct-launch SoCs are
# 960 and any later version (>=).
SOC_VERSION_ASCEND960 = 270

# Env vars that override or short-circuit GetTaskQueueEnable; sanitized per
# subprocess so the semantics under test cannot be masked.
CLEAN_ENV_KEYS = ("TASK_QUEUE_ENABLE", "ASCEND_LAUNCH_BLOCKING")
TASK_QUEUE_INIT_LOG = "TaskQueue is enable"

# (name, TASK_QUEUE_ENABLE value, queue initialized on direct-launch SoCs
# (>=960), queue initialized on earlier SoCs)
CASES = [
    ("unset_default", None, False, True),  # new: >=960 defaults to direct launch
    ("explicit_0", "0", False, False),
    ("explicit_1", "1", True, True),
    ("explicit_2", "2", True, True),
]

_CHILD_CODE = textwrap.dedent(
    """
    import torch
    import torch_npu
    # One op dispatch forces NPU init (SoC detection + env resolution).
    _ = torch.ones(8, device="npu") + 1
    torch.npu.synchronize()
    """
)


def _run_case(env_value):
    """Spawn one fresh subprocess with the given TASK_QUEUE_ENABLE setting and
    return (queue_initialized, combined_output)."""
    env = os.environ.copy()
    for key in CLEAN_ENV_KEYS:
        env.pop(key, None)
    if env_value is not None:
        env["TASK_QUEUE_ENABLE"] = env_value
    env["ASCEND_GLOBAL_LOG_LEVEL"] = "1"
    env["ASCEND_SLOG_PRINT_TO_STDOUT"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", _CHILD_CODE],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"child process failed (rc={result.returncode}):\n{result.stderr}"
        )
    output = result.stdout + result.stderr
    return TASK_QUEUE_INIT_LOG in output, output


class TestTaskQueueEnableSocDefault(unittest.TestCase):
    """Verify the direct-launch (>=Ascend960) default and the explicit override."""

    @classmethod
    def setUpClass(cls):
        cls.is_direct_launch_soc = get_soc_version() >= SOC_VERSION_ASCEND960

    def test_soc_default_matrix(self):
        # Independent subprocesses -> run the matrix in parallel.
        with ThreadPoolExecutor(max_workers=len(CASES)) as pool:
            results = list(pool.map(lambda case: _run_case(case[1]), CASES))

        for (name, env_value, expected_direct, expected_other), \
                (queue_initialized, output) in zip(CASES, results):
            with self.subTest(case=name, soc=">=Ascend960" if self.is_direct_launch_soc else "earlier"):
                expected = expected_direct if self.is_direct_launch_soc else expected_other
                self.assertEqual(
                    queue_initialized,
                    expected,
                    msg=(
                        f"TASK_QUEUE_ENABLE={env_value!r}: queue initialized="
                        f"{queue_initialized}, expected {expected}\n{output}"
                    ),
                )


if __name__ == "__main__":
    unittest.main()
