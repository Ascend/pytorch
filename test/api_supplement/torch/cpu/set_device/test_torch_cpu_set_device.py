# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cpu.set_device 接口功能正确性
API 名称：torch.cpu.set_device
API 签名：set_device(device) -> None
        （torch/cpu/__init__.py L232-L236；设备无关代码占位实现，函数体
        为空操作，仅存在以支撑设备无关代码）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 无空值语义（无返回值契约）             | 不适用                             |
| 枚举选项     | 本接口无枚举入参                       | 不适用                             |
| 参数类型     | device 接受 int/str/torch.device 形态 | 已覆盖（accepts_common_device_forms）|
| 传参与不传参 | device 为必填参数，无缺省形态          | 不适用                             |
| 等价类 | 前后 current_device 恒 'cpu'；device('cpu',0) 亦接受；重复调用幂等 | 已覆盖 |
| 正常传参     | torch.device('cpu') 传参调用           | 已覆盖（noop_keeps_current_device）|
| 异常传参     | 无异常路径（函数体为空操作，不校验入参）| 不适用                             |
| 混合设备类型 | 本接口为 CPU 设备无关占位契约          | 不适用                             |

未覆盖项及原因：
- device 传不合法对象（如任意 Python 对象）的行为：函数体为空操作、
  不做任何类型校验（torch/cpu/__init__.py L232-L236），传入任意对象均
  无观察点，无法构造可证伪断言，不做伪对照。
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
class TestCpuSetDevice(TestCase):
    """Test cases for torch.cpu.set_device (device-agnostic placeholder)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_noop_keeps_current_device(self):
        """set_device(torch.device('cpu')) is a no-op and returns None."""
        # No accelerator device is required for this CPU-side API.
        ret = torch.cpu.set_device(torch.device('cpu'))
        self.assertIsNone(ret)
        # The no-op contract (torch/cpu/__init__.py L232-L236): the current
        # device stays the documented constant.
        self.assertEqual(torch.cpu.current_device(), "cpu")

    def test_accepts_common_device_forms(self):
        """int, str and torch.device forms are all accepted as no-op arguments."""
        for form in (0, "cpu", torch.device('cpu')):
            ret = torch.cpu.set_device(form)
            self.assertIsNone(ret)
            self.assertEqual(torch.cpu.current_device(), "cpu")

    def test_device_object_with_explicit_index(self):
        """torch.device('cpu', 0) is accepted as a no-op too."""
        ret = torch.cpu.set_device(torch.device('cpu', 0))
        self.assertIsNone(ret)
        self.assertEqual(torch.cpu.current_device(), "cpu")

    def test_repeated_calls_are_idempotent(self):
        """Repeated set_device calls keep the placeholder state stable."""
        for _ in range(3):
            torch.cpu.set_device(torch.device('cpu'))
        self.assertEqual(torch.cpu.current_device(), "cpu")

    def test_state_survives_tensor_work(self):
        """CPU tensor work between set_device calls keeps the state stable."""
        torch.cpu.set_device(torch.device('cpu'))
        _ = torch.randn(4).sum()
        self.assertEqual(torch.cpu.current_device(), "cpu")


if __name__ == "__main__":
    run_tests()
