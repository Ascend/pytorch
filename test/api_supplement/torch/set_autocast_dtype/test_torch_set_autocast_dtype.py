# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.set_autocast_dtype 接口功能正确性
API 名称：torch.set_autocast_dtype
API 签名：torch.set_autocast_dtype(device_type, dtype) -> None

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 空/非空 | 两个入参均必填，dtype 传 None 报 TypeError | 已覆盖：test_invalid_dtype_none_raises |
| 枚举选项 | 多设备类型 cpu/cuda/xla/ipu 可分别设置 | 已覆盖：见下 |
| 参数类型 | 设备串 + torch.dtype；非 str/非 dtype 报 TypeError | 已覆盖：test_non_string_device_raises 等 |
| 传参与不传参 | 两参必填；缺参报 TypeError | 已覆盖：test_missing_argument_raises |
| 等价类/边界值 | 设置后经 get_autocast_dtype 读回 torch.dtype；多 dtype 值 | 已覆盖：见下 |
| 正常传参场景 | 设置成功且返回 None | 已覆盖：test_returns_none |
| 异常传参场景 | 非法设备名报 RuntimeError；非法 dtype 报 TypeError | 已覆盖：test_invalid_device_raises 等 |
| 弃用告警 | 现代 API 不触发 DeprecationWarning | 已覆盖：test_no_deprecation_warning |
| 全局状态隔离 | 不同设备类型互不影响 | 已覆盖：test_multiple_devices_are_independent/test_cpu_cuda_independent |
| 混合设备类型 | 无 Tensor 输入 | 未覆盖（不适用） |

等价类/边界值明细：test_cpu_roundtrip/test_cuda_roundtrip（float16/bfloat16）、
test_float32_accepted（float32）、test_get_autocast_dtype_returns_torch_dtype（dtype 类型）、
test_legacy_getters_reflect_setter（旧 getter 读回现代 setter 写入）。

未覆盖项及原因：
- 本 API 只接收设备字符串与 dtype、不接收 Tensor，混合设备维度不适用。
- 本 API 仅配置全局 autocast 状态，不产生浮点输出，故不做跨设备数值对照；
  所涉设备状态在 tearDown 中逐一还原。
"""
import os
import unittest
import warnings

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
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401

_TOUCHED = ('cpu', 'cuda', 'xla', 'ipu')


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class Testset_autocast_dtype(TestCase):
    """Test cases for torch.set_autocast_dtype (NPU/CUDA portable)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self._saved = {d: torch.get_autocast_dtype(d) for d in _TOUCHED}

    def tearDown(self):
        try:
            for d, dt in self._saved.items():
                torch.set_autocast_dtype(d, dt)
        finally:
            super().tearDown()

    def test_returns_none(self):
        """The setter returns None."""
        self.assertIsNone(torch.set_autocast_dtype('cpu', torch.bfloat16))

    def test_cpu_roundtrip(self):
        """Setting the CPU dtype is reflected by get_autocast_dtype('cpu')."""
        torch.set_autocast_dtype('cpu', torch.float16)
        self.assertEqual(torch.get_autocast_dtype('cpu'), torch.float16)
        torch.set_autocast_dtype('cpu', torch.bfloat16)
        self.assertEqual(torch.get_autocast_dtype('cpu'), torch.bfloat16)

    def test_cuda_roundtrip(self):
        """Setting the CUDA dtype is reflected by get_autocast_dtype('cuda')."""
        torch.set_autocast_dtype('cuda', torch.float16)
        self.assertEqual(torch.get_autocast_dtype('cuda'), torch.float16)
        torch.set_autocast_dtype('cuda', torch.bfloat16)
        self.assertEqual(torch.get_autocast_dtype('cuda'), torch.bfloat16)

    def test_multiple_devices_are_independent(self):
        """Each device type keeps its own autocast dtype."""
        torch.set_autocast_dtype('xla', torch.float16)
        torch.set_autocast_dtype('ipu', torch.bfloat16)
        self.assertEqual(torch.get_autocast_dtype('xla'), torch.float16)
        self.assertEqual(torch.get_autocast_dtype('ipu'), torch.bfloat16)

    def test_cpu_cuda_independent(self):
        """Setting the CPU dtype does not alter the CUDA dtype and vice versa."""
        torch.set_autocast_dtype('cpu', torch.float16)
        torch.set_autocast_dtype('cuda', torch.bfloat16)
        self.assertEqual(torch.get_autocast_dtype('cpu'), torch.float16)
        self.assertEqual(torch.get_autocast_dtype('cuda'), torch.bfloat16)

    def test_float32_accepted(self):
        """A float32 autocast dtype is accepted and read back."""
        torch.set_autocast_dtype('cpu', torch.float32)
        self.assertEqual(torch.get_autocast_dtype('cpu'), torch.float32)

    def test_get_autocast_dtype_returns_torch_dtype(self):
        """The getter returns a torch.dtype for a valid device type."""
        self.assertIsInstance(torch.get_autocast_dtype('cpu'), torch.dtype)

    def test_invalid_device_raises(self):
        """An illegal device string raises RuntimeError."""
        with self.assertRaises(RuntimeError):
            torch.set_autocast_dtype('not_a_device', torch.float16)

    def test_get_invalid_device_raises(self):
        """An illegal device string raises RuntimeError on the getter as well."""
        with self.assertRaises(RuntimeError):
            torch.get_autocast_dtype('not_a_device')

    def test_non_string_device_raises(self):
        """A non-string device_type is rejected with TypeError."""
        with self.assertRaises(TypeError):
            torch.set_autocast_dtype(123, torch.float16)

    def test_invalid_dtype_str_raises(self):
        """A string dtype is rejected with TypeError."""
        with self.assertRaises(TypeError):
            torch.set_autocast_dtype('cpu', 'float16')

    def test_invalid_dtype_none_raises(self):
        """A None dtype is rejected with TypeError."""
        with self.assertRaises(TypeError):
            torch.set_autocast_dtype('cpu', None)

    def test_missing_argument_raises(self):
        """Omitting the dtype raises TypeError."""
        with self.assertRaises(TypeError):
            torch.set_autocast_dtype('cpu')

    def test_no_deprecation_warning(self):
        """The modern setter does not emit a DeprecationWarning."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            torch.set_autocast_dtype('cpu', torch.float16)
        deprecations = [w for w in caught if issubclass(w.category, DeprecationWarning)]
        self.assertEqual(deprecations, [])

    def test_legacy_getters_reflect_setter(self):
        """The deprecated getters observe values written by the modern setter."""
        torch.set_autocast_dtype('cpu', torch.float16)
        self.assertEqual(torch.get_autocast_cpu_dtype(), torch.float16)
        torch.set_autocast_dtype('cuda', torch.bfloat16)
        self.assertEqual(torch.get_autocast_gpu_dtype(), torch.bfloat16)


if __name__ == "__main__":
    run_tests()
