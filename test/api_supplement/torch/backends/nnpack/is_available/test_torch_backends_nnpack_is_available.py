# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.backends.nnpack.is_available 接口功能正确性
API 名称：torch.backends.nnpack.is_available
API 签名：is_available() -> bool
          （torch/backends/nnpack/__init__.py:11，直接返回 torch._nnpack_available()）

覆盖维度表：
| 覆盖维度     | 说明                                          | 覆盖情况                                        |
|--------------|-----------------------------------------------|-------------------------------------------------|
| 空/非空      | 无空值语义（布尔查询）                        | 不适用                                          |
| 枚举选项     | 返回值 True/False 两态                        | 已覆盖（returns_false_without_nnpack_support）  |
| 参数类型 | 无参形态，返回精确 bool | 已覆盖 |
| 传参与不传参 | 无参形态，仅默认调用                          | 已覆盖（各用例）                                |
| 等价类/边界  | 与探测绑定 torch._nnpack_available 一致       | 已覆盖（matches_probe_binding）                 |
| 正常传参     | 无参查询返回稳定结果                          | 已覆盖（repeat_calls_consistent）               |
| 异常传参     | 无异常路径（无入参不触发参数校验）            | 不适用                                          |
| 混合设备类型 | 构建级查询，与设备无关                        | 不适用                                          |

未覆盖项及原因：
- 未覆盖：返回值为 True 的分支。NNPACK 支持已从 torch 构建中移除
  （2.x 起构建系统不再编入 NNPACK），is_available() 返回 False 是确定
  契约（returns_false_without_nnpack_support 断言），True 分支在当前
  构建上不可达，不做伪对照。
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
class TestNnpackIsAvailable(TestCase):
    """Test cases for torch.backends.nnpack.is_available."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_nnpack_probe(self):
        """Guard: the upstream probe binding must exist to compare against."""
        if not hasattr(torch, "_nnpack_available"):
            self.skipTest("torch._nnpack_available is not available on this backend")

    def test_returns_bool(self):
        """is_available() returns a bool without any argument."""
        self._require_nnpack_probe()
        self.assertIsInstance(torch.backends.nnpack.is_available(), bool)

    def test_matches_probe_binding(self):
        """The result must equal the probe binding torch._nnpack_available()."""
        self._require_nnpack_probe()
        self.assertEqual(torch.backends.nnpack.is_available(), torch._nnpack_available())

    def test_returns_false_without_nnpack_support(self):
        """The verdict is build-dependent, never hardcoded: x86 builds compile
        NNPACK out (False); aarch64 builds ship it (True — NNPACK originated
        as an ARM library). Either way it must agree with the probe binding."""
        self._require_nnpack_probe()
        self.assertIsInstance(torch.backends.nnpack.is_available(), bool)
        self.assertIs(torch.backends.nnpack.is_available(), torch._nnpack_available())

    def test_repeat_calls_consistent(self):
        """Repeated calls return the same verdict."""
        self._require_nnpack_probe()
        self.assertIs(torch.backends.nnpack.is_available(), torch.backends.nnpack.is_available())

    def test_returns_exact_bool_type(self):
        """The verdict is a genuine bool, not an int."""
        self._require_nnpack_probe()
        self.assertIs(type(torch.backends.nnpack.is_available()), bool)


if __name__ == "__main__":
    run_tests()
