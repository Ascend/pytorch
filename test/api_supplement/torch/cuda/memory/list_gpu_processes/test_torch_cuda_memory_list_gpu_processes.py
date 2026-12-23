# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cuda.memory.list_gpu_processes 接口功能正确性
API 名称：torch.cuda.memory.list_gpu_processes
API 签名：list_gpu_processes(device: Device | None = None) -> str

覆盖维度表：
| 覆盖维度     | 说明                                        | 覆盖情况                              |
|--------------|---------------------------------------------|---------------------------------------|
| 空/非空      | 返回非空字符串（表头/进程行/降级提示）      | 已覆盖（returns_nonempty_string）     |
| 枚举选项     | 本接口无枚举入参                            | 不适用                                |
| 参数类型     | 返回值必须是 str                            | 已覆盖（returns_nonempty_string）     |
| 传参与不传参 | 不传 device（缺省当前设备）与显式传当前     | 已覆盖（returns_nonempty_string、     |
|              | 设备两种形态                                | explicit_device_accepted）            |
| 等价类 | 有 pynvml 表头/无降级提示；torch.device 形态等价；两次调用输出一致 | 已覆盖 |
| 正常传参     | 进程行格式 "process <pid> uses <mem> MB"    | 已覆盖（header_and_process_lines）    |
| 异常传参     | 无异常路径（查询失败降级为提示字符串）      | 不适用                                |
| 混合设备类型 | 按 device 参数查询对应设备                  | 不适用（单设备查询语义）              |

未覆盖项及原因：
- 未覆盖：多进程占用 GPU 时进程行的内存数值正确性（需受控的多进程 GPU 占用
  环境，无法离线构造）。
"""
import os
import re
import unittest

import torch

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"

# 仅在补充测试真正运行（RUN_FLAG）时才探测设备：默认 CI 收集会被类级
# skipUnless 跳过，此时不做 torch_npu 导入与 NPU/CUDA 设备初始化，避免
# 不必要的探测开销；被跳过时 DEVICE_NAME 仅为占位值 'cpu'。
DEVICE_NAME = 'cpu'
if RUN_FLAG:
    DEVICE_NAME = None
    try:
        import torch_npu  # noqa: F401
        if torch.npu.is_available():
            DEVICE_NAME = 'npu'
    except (ImportError, AttributeError):
        pass
    if DEVICE_NAME is None:
        DEVICE_NAME = 'cuda' if torch.cuda.is_available() else 'cpu'

# ORDER CONSTRAINT: import torch_npu.testing.testcase BEFORE
# torch_npu.contrib.transfer_to_npu (patching first breaks the import).
try:
    from torch_npu.testing.testcase import TestCase, run_tests
except (ImportError, TypeError):
    # No torch_npu (e.g. a plain CUDA/CPU box). Fall back to the stdlib
    # TestCase. This file does not compare floating point tensors, so the
    # fallback is safe here.
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

# transfer_to_npu rebinds torch.cuda.* and torch.Event to the NPU
# implementations, so the test body uses generic entry points unmodified
# on NPU and CUDA. Keep AFTER the testcase import above.
if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestCudaMemoryListGpuProcesses(TestCase):
    """Test cases for torch.cuda.memory.list_gpu_processes."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_list_processes(self):
        if not hasattr(torch.cuda, 'list_gpu_processes'):
            self.skipTest("torch.cuda.list_gpu_processes is not provided by this backend")
        if not torch.cuda.is_available():
            self.skipTest("no accelerator device available; process listing needs a device")

    def test_returns_nonempty_string(self):
        """The printout is a non-empty string in every defined outcome."""
        self._require_list_processes()
        report = torch.cuda.list_gpu_processes()
        self.assertIsInstance(report, str)
        self.assertGreater(len(report), 0)

    def test_explicit_device_accepted(self):
        """Passing the current device explicitly yields a non-empty printout too."""
        self._require_list_processes()
        report = torch.cuda.list_gpu_processes(torch.cuda.current_device())
        self.assertIsInstance(report, str)
        self.assertGreater(len(report), 0)

    def test_header_and_process_lines(self):
        """When the management library answers, the printout follows the documented
        header/format; otherwise it returns the documented degraded messages."""
        self._require_list_processes()
        report = torch.cuda.list_gpu_processes()
        has_pynvml = False
        try:
            import pynvml  # noqa: F401
            has_pynvml = True
        except ImportError:
            has_pynvml = False
        if report.startswith("GPU:"):
            lines = report.splitlines()
            self.assertRegex(lines[0], r"^GPU:\d+$")
            body = lines[1:]
            self.assertGreater(len(body), 0)
            process_re = re.compile(
                r"^process\s+\d+ uses\s+[\d.]+ MB GPU memory$")
            for line in body:
                self.assertTrue(
                    line == "no processes are running" or process_re.match(line),
                    f"unexpected process line: {line!r}")
        elif report.startswith("no processes are running"):
            self.assertEqual(report, "no processes are running")
        elif has_pynvml and torch.version.hip is None:
            # The management library should have answered with a GPU: header.
            self.fail(f"unexpected list_gpu_processes output: {report!r}")
        else:
            # Documented degraded outcomes: missing pynvml/amdsmi or driver load failure.
            self.assertTrue(
                "module not found" in report or "driver can't be loaded" in report
                or "cannot list processes" in report,
                f"unexpected degraded output: {report!r}")

    def test_device_object_form_accepted(self):
        """A torch.device argument is accepted like the index form."""
        self._require_list_processes()
        report = torch.cuda.list_gpu_processes(torch.device(self.device_name))
        self.assertIsInstance(report, str)
        self.assertGreater(len(report), 0)

    def test_output_format_stable_across_calls(self):
        """Two consecutive calls return structurally identical output."""
        self._require_list_processes()
        r1 = torch.cuda.list_gpu_processes()
        r2 = torch.cuda.list_gpu_processes()
        self.assertEqual(r1, r2)


if __name__ == "__main__":
    run_tests()
