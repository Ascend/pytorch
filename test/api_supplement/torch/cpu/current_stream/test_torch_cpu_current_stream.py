# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cpu.current_stream 接口功能正确性
API 名称：torch.cpu.current_stream
API 签名：current_stream(device=None) -> torch.cpu.Stream
        （torch/cpu/__init__.py L172-L181；返回纯 Python 占位 Stream 对象，
        仅用于设备无关代码，不得传入 C++ 层接口）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 返回非 None 的占位 Stream 实例         | 已覆盖（returns_cpu_stream_placeholder）|
| 枚举选项     | 本接口无枚举入参                       | 不适用                             |
| 参数类型     | 返回类型为纯 Python torch.cpu.Stream   | 已覆盖（returns_cpu_stream_placeholder）|
| 传参与不传参 | 不传参、None/int/str/torch.device 传参均  | 已覆盖（ignores_device_argument）  |
|              | 接受且等价                                |                                    |
| 等价类 | 单例同一性；stream(s) 上下文嵌套 LIFO 恢复 | 已覆盖 |
| 正常传参     | device 参数被忽略，返回恒定               | 已覆盖（ignores_device_argument）  |
| 异常传参     | 无异常路径（device 任意值均被忽略）    | 不适用                             |
| 混合设备类型 | 本接口为 CPU 设备无关占位契约          | 不适用                             |

未覆盖项及原因：
- device_type 属性断言：v2.15.0 源码中 torch.cpu.Stream 为纯 Python 占
  位类（torch/cpu/__init__.py L136-L151），未实现 device_type 属性（与
  torch.cuda.Stream 不同），故改为断言实例与单例身份；若按 CUDA 侧习
  惯断言 device_type 将直接 AttributeError，属版本差异登记项。
"""
import os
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
class TestCpuCurrentStream(TestCase):
    """Test cases for torch.cpu.current_stream (device-agnostic placeholder)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_returns_cpu_stream_placeholder(self):
        """current_stream() returns the module-level placeholder Stream singleton."""
        # No accelerator device is required for this CPU-side API.
        s1 = torch.cpu.current_stream()
        self.assertIsInstance(s1, torch.cpu.Stream)
        # Returns the module global _current_stream every call
        # (torch/cpu/__init__.py L168-L181), so repeated calls share identity.
        s2 = torch.cpu.current_stream()
        self.assertIs(s1, s2)

    def test_ignores_device_argument(self):
        """The device argument is ignored; any form returns the same singleton."""
        s_default = torch.cpu.current_stream()
        s_with_device = torch.cpu.current_stream(torch.device('cpu'))
        self.assertIs(s_default, s_with_device)
        s_with_none = torch.cpu.current_stream(None)
        self.assertIs(s_default, s_with_none)
        s_with_int = torch.cpu.current_stream(0)
        self.assertIs(s_default, s_with_int)
        s_with_str = torch.cpu.current_stream("cpu")
        self.assertIs(s_default, s_with_str)

    def test_stream_context_switches_current_stream(self):
        """torch.cpu.stream(s) really selects s as current_stream inside."""
        default_stream = torch.cpu.current_stream()
        new_stream = torch.cpu.Stream()
        self.assertIsNot(new_stream, default_stream)
        with torch.cpu.stream(new_stream):
            self.assertIs(torch.cpu.current_stream(), new_stream)
        # Exiting the context restores the previous stream singleton.
        self.assertIs(torch.cpu.current_stream(), default_stream)

    def test_stream_constructor_accepts_priority(self):
        """torch.cpu.Stream() and Stream(priority=...) construct placeholders."""
        s_default = torch.cpu.Stream()
        self.assertIsInstance(s_default, torch.cpu.Stream)
        s_priority = torch.cpu.Stream(priority=2)
        self.assertIsInstance(s_priority, torch.cpu.Stream)

    def test_nested_stream_contexts_restore_in_order(self):
        """Nested torch.cpu.stream contexts restore the previous stream on
        each exit, in LIFO order."""
        default_stream = torch.cpu.current_stream()
        s1 = torch.cpu.Stream()
        s2 = torch.cpu.Stream()
        with torch.cpu.stream(s1):
            self.assertIs(torch.cpu.current_stream(), s1)
            with torch.cpu.stream(s2):
                self.assertIs(torch.cpu.current_stream(), s2)
            self.assertIs(torch.cpu.current_stream(), s1)
        self.assertIs(torch.cpu.current_stream(), default_stream)


if __name__ == "__main__":
    run_tests()
