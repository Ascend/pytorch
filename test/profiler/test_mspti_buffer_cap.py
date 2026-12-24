"""Tests for the per-session retained MSPTI activity buffer limit.

Uses subprocesses to isolate CANN logging and native profiler lifecycle.
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest

sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != os.getcwd()]

import torch  # noqa: E402
import torch_npu  # noqa: E402,F401  # registers the Ascend PrivateUse1 backend


# Keep the subprocess probe self-contained to isolate MSPTI initialization and
# CANN logging from the parent test process. Reuse it for all cap configurations.
_MSPTI_CAP_PROBE = r"""
import json
import os
import sys
import tempfile

import torch
import torch_npu  # noqa: F401
from torch.profiler import ProfilerActivity, profile

lhs = torch.randn(256, 256, device="npu:0")
rhs = torch.randn(256, 256, device="npu:0")
for _ in range(3):
    torch.mm(lhs, rhs)
torch.npu.synchronize()

results = []
for setting in json.loads(sys.argv[1]):
    if setting is None:
        os.environ.pop("ACTIVITIES_MAX_NPU_BUFFER_SIZE_MB", None)
    else:
        os.environ["ACTIVITIES_MAX_NPU_BUFFER_SIZE_MB"] = str(setting)

    # Exercise start/stop explicitly, including successive native sessions.
    session = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1])
    session.start()
    try:
        for _ in range(20):
            torch.mm(lhs, rhs)
        torch.npu.synchronize()
    finally:
        session.stop()

    with tempfile.TemporaryDirectory(prefix="mspti_cap_") as folder:
        path = os.path.join(folder, "trace.json")
        session.export_chrome_trace(path)
        with open(path) as trace_file:
            events = json.load(trace_file)["traceEvents"]

    results.append({
        "cpu": sum(event.get("cat") == "cpu_op" for event in events),
        "kernel": sum(event.get("cat") == "kernel" for event in events),
    })
    del session

print("MSPTI_CAP_RESULTS=" + json.dumps(results))
"""


@unittest.skipUnless(torch.npu.is_available(), "NPU not available")
class TestMsptiDeviceBufferCap(unittest.TestCase):
    """Check per-session caps with isolated NPU profiler subprocesses."""

    def _run_sequence(self, caps):
        env = os.environ.copy()
        env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
        env["ASCEND_GLOBAL_LOG_LEVEL"] = "1"
        env["ASCEND_SLOG_PRINT_TO_STDOUT"] = "1"
        result = subprocess.run(
            [sys.executable, "-c", _MSPTI_CAP_PROBE, json.dumps(caps)],
            cwd=tempfile.gettempdir(), env=env,
            capture_output=True, text=True, timeout=120)
        output = result.stdout + "\n" + result.stderr
        self.assertEqual(result.returncode, 0, output)
        matches = [line for line in output.splitlines()
                   if line.startswith("MSPTI_CAP_RESULTS=")]
        self.assertEqual(len(matches), 1, output)
        counts = json.loads(matches[0].split("=", 1)[1])
        self.assertEqual(len(counts), len(caps), output)
        return counts, output

    def _run_case(self, cap):
        counts, output = self._run_sequence([cap])
        return counts[0], output

    def test_zero_cap_keeps_cpu_and_export_but_drops_device_records(self):
        counts, output = self._run_case(0)
        self.assertGreater(counts["cpu"], 0, output)
        self.assertEqual(counts["kernel"], 0, output)
        # Warn once per profiling session (through CANN logging).
        self.assertEqual(output.count("soft buffer limit"), 1, output)

    def test_default_cap_keeps_device_kernels(self):
        counts, output = self._run_case(None)
        self.assertGreater(counts["cpu"], 0, output)
        self.assertGreater(counts["kernel"], 0, output)

    def test_cap_switch_across_sessions(self):
        # A single subprocess exercises successive native MSPTI sessions.
        caps = [0, 128, 0, 128]
        counts, output = self._run_sequence(caps)
        for cap, count in zip(caps, counts):
            self.assertGreater(count["cpu"], 0, output)
            if cap == 0:
                self.assertEqual(count["kernel"], 0, output)
            else:
                self.assertGreater(count["kernel"], 0, output)

    def test_invalid_cap_falls_back_to_default(self):
        for value in ("not-a-number", "-1", "18446744073709551616"):
            with self.subTest(cap=value):
                counts, output = self._run_case(value)
                self.assertGreater(counts["cpu"], 0, output)
                self.assertGreater(counts["kernel"], 0, output)


if __name__ == "__main__":
    unittest.main(verbosity=2)
