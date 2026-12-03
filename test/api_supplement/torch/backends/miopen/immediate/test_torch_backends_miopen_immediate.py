# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.backends.miopen.immediate 接口功能正确性
API 名称：torch.backends.miopen.immediate
API 签名：MiopenModule.immediate: ContextProp（可 get/set）
          （torch/backends/miopen/__init__.py:40，读 torch._C._get_miopen_immediate，
            写 torch._C._set_miopen_immediate）

覆盖维度表：
| 覆盖维度     | 说明                                          | 覆盖情况                                        |
|--------------|-----------------------------------------------|-------------------------------------------------|
| 空/非空      | 无空值语义（布尔开关属性）                    | 不适用                                          |
| 枚举选项     | 开关取值仅 True/False 两态                    | 已覆盖（set_true/false_read_back_restore）      |
| 参数类型     | 属性读取返回 bool；赋值接受 bool              | 已覆盖（get_returns_bool、set_*）               |
| 传参与不传参 | 属性读取形态 vs 属性赋值形态                  | 已覆盖（get_returns_bool、set_*）               |
| 等价类/边界  | bool 等价类两个取值各自设置并读回             | 已覆盖（set_true/false_read_back_restore）      |
| 正常传参     | 设置新值→读取一致→还原后读取原值三段          | 已覆盖（set_*、flags_context_*）                |
| 异常传参     | 全局标志冻结后直接赋值抛 RuntimeError         | 已覆盖（frozen_flags_reject_direct_assignment） |
| 混合设备类型 | MIOpen 专属构建开关，绑定缺失时跳过           | 已覆盖（能力探测守卫 skipTest）                 |

未覆盖项及原因：
- 未覆盖：immediate 模式下 MIOpen 卷积是否即时编译执行。该行为依赖
  MIOpen 运行时与内核执行，属下游算子行为而非本开关属性契约，不做伪对照。

注意：直接属性赋值路径（ContextProp.__set__）会被 torch.backends 的全局
冻结标志拦截（任何测试调用了 disable_global_flags() 均全局生效）。本文件
用 torch.backends 的 __allow_nonbracketed_mutation 包裹直接赋值，避免测试
顺序污染且不泄漏标志状态；冻结态的拒绝行为单独成例断言。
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

import subprocess  # noqa: E402  (used by the frozen-flags subprocess probe)
import sys  # noqa: E402

# ORDER CONSTRAINT: import torch_npu.testing.testcase BEFORE
# torch_npu.contrib.transfer_to_npu (patching first breaks the import).
try:
    from torch_npu.testing.testcase import TestCase, run_tests
except (ImportError, TypeError):
    # No torch_npu (e.g. a plain CUDA/CPU box). Fall back to the stdlib
    # TestCase. This file does not compare floating point tensors, so the
    # fallback is safe here.
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

# transfer_to_npu rebinds torch.cuda.* and torch.Event to the NPU
# implementations, so the test body uses generic entry points unmodified
# on NPU and CUDA. Keep AFTER the testcase import above.
if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401

# Private escape hatch from torch.backends: wraps direct ContextProp
# assignment so it keeps working even when another test froze the global
# backend flags via disable_global_flags() (the RuntimeError in
# ContextProp.__set__ is process-global state, not a per-test one). The
# context manager restores the previous flag value on exit, so nothing
# leaks to other tests. Module-level alias: the double-underscore attribute
# name would be name-mangled inside a class body.
_ALLOW_MUTATION = torch.backends.__allow_nonbracketed_mutation


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestMiopenImmediate(TestCase):
    """Test cases for torch.backends.miopen.immediate."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_miopen_bindings(self):
        """Guard: the MIOpen immediate-mode C bindings ship with the MIOpen build."""
        if not (hasattr(torch._C, "_get_miopen_immediate")
                and hasattr(torch._C, "_set_miopen_immediate")):
            self.skipTest("torch.backends.miopen.immediate requires the MIOpen immediate-mode C "
                          "bindings; not available on this backend")

    def test_get_returns_bool(self):
        """Reading the property yields a bool."""
        self._require_miopen_bindings()
        self.assertIsInstance(torch.backends.miopen.immediate, bool)

    def test_set_true_read_back_restore(self):
        """Setting True reads back True, then restores the original value."""
        self._require_miopen_bindings()
        with _ALLOW_MUTATION():
            old = torch.backends.miopen.immediate
            try:
                torch.backends.miopen.immediate = True
                self.assertIs(torch.backends.miopen.immediate, True)
            finally:
                torch.backends.miopen.immediate = old
        self.assertIs(torch.backends.miopen.immediate, old)

    def test_set_false_read_back_restore(self):
        """Setting False reads back False, then restores the original value."""
        self._require_miopen_bindings()
        with _ALLOW_MUTATION():
            old = torch.backends.miopen.immediate
            try:
                torch.backends.miopen.immediate = False
                self.assertIs(torch.backends.miopen.immediate, False)
            finally:
                torch.backends.miopen.immediate = old
        self.assertIs(torch.backends.miopen.immediate, old)

    def test_flags_context_manager_sets_and_restores(self):
        """The miopen.flags() context manager toggles and restores the flag."""
        self._require_miopen_bindings()
        old = torch.backends.miopen.immediate
        with torch.backends.miopen.flags(immediate=not old):
            self.assertIs(torch.backends.miopen.immediate, not old)
        self.assertIs(torch.backends.miopen.immediate, old)

    def test_frozen_flags_reject_direct_assignment(self):
        """With global flags frozen, direct assignment must raise RuntimeError.

        torch.backends.disable_global_flags() has no public undo, so the
        freeze/attempt/assert runs in a short-lived subprocess: the global
        freeze state can never leak into this or any other test process,
        regardless of the private attribute name used by the build.
        """
        self._require_miopen_bindings()
        probe = (
            "import torch\n"
            "torch.backends.disable_global_flags()\n"
            "try:\n"
            "    torch.backends.miopen.immediate = True\n"
            "except RuntimeError:\n"
            "    raise SystemExit(0)\n"           # contract holds: rejected
            "raise SystemExit(3)\n"              # assignment succeeded: broken
        )
        proc = subprocess.run([sys.executable, "-c", probe], capture_output=True)
        # NOTE: torch_npu 的 TestCase 覆写了 assertEqual 且不接受 msg kwarg，
        # 失败说明放进注释与 stderr 反查，不用 msg 参数。
        self.assertEqual(proc.returncode, 0)


if __name__ == "__main__":
    run_tests()
