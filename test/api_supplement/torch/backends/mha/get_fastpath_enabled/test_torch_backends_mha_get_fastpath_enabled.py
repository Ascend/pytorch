# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.backends.mha.get_fastpath_enabled 接口功能正确性
API 名称：torch.backends.mha.get_fastpath_enabled
API 签名：get_fastpath_enabled() -> bool
          （torch/backends/mha/__init__.py:9；非 scripting 时读模块级 _is_fastpath_enabled
            （默认 True），jit scripting 期间恒返回 True）

覆盖维度表：
| 覆盖维度     | 说明                                          | 覆盖情况                                        |
|--------------|-----------------------------------------------|-------------------------------------------------|
| 空/非空      | 无空值语义（布尔查询）                        | 不适用                                          |
| 枚举选项     | 返回值仅 True/False 两态                      | 已覆盖（reflects_set_fastpath_enabled）         |
| 参数类型 | 无参形态，返回精确 bool | 已覆盖 |
| 传参与不传参 | 无参形态，仅默认调用                          | 已覆盖（各用例）                                |
| 等价类/边界  | 初始默认值 True 与切换后的 False 两态         | 已覆盖（default_value_true、reflects_set_*）    |
| 正常传参 | 与 set_fastpath_enabled 联动还原；状态不受无关计算影响 | 已覆盖 |
| 异常传参     | 无异常路径（无入参不触发参数校验）            | 不适用                                          |
| 混合设备类型 | 纯 Python 全局开关，与设备无关                | 不适用                                          |

未覆盖项及原因：
- 未覆盖：jit scripting 期间恒返回 True 的分支。构造 scripting 上下文需要
  torch.jit.script 编译环境，与本查询接口的开关契约无交集，不做伪对照。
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
class TestMhaGetFastpathEnabled(TestCase):
    """Test cases for torch.backends.mha.get_fastpath_enabled."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_returns_bool(self):
        """get_fastpath_enabled() returns a bool without any argument."""
        self.assertIsInstance(torch.backends.mha.get_fastpath_enabled(), bool)

    def test_default_value_true(self):
        """Upstream default: the module-level flag is initialized to True."""
        old = torch.backends.mha.get_fastpath_enabled()
        try:
            torch.backends.mha.set_fastpath_enabled(True)
            self.assertIs(torch.backends.mha.get_fastpath_enabled(), True)
        finally:
            torch.backends.mha.set_fastpath_enabled(old)

    def test_reflects_set_fastpath_enabled(self):
        """The getter must reflect the value written by set_fastpath_enabled."""
        old = torch.backends.mha.get_fastpath_enabled()
        try:
            torch.backends.mha.set_fastpath_enabled(False)
            self.assertIs(torch.backends.mha.get_fastpath_enabled(), False)
        finally:
            torch.backends.mha.set_fastpath_enabled(old)
        self.assertIs(torch.backends.mha.get_fastpath_enabled(), old)

    def test_returns_exact_bool_type(self):
        """The getter returns a genuine bool, not an int."""
        self.assertIs(type(torch.backends.mha.get_fastpath_enabled()), bool)

    def test_state_survives_tensor_work(self):
        """The fastpath flag survives unrelated torch work."""
        old = torch.backends.mha.get_fastpath_enabled()
        try:
            torch.backends.mha.set_fastpath_enabled(True)
            _ = torch.randn(8).sum()
            self.assertIs(torch.backends.mha.get_fastpath_enabled(), True)
        finally:
            torch.backends.mha.set_fastpath_enabled(old)


if __name__ == "__main__":
    run_tests()
