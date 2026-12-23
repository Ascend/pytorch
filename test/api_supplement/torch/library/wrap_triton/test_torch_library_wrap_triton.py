# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.library.wrap_triton 接口功能正确性
API 名称：torch.library.wrap_triton
API 签名：wrap_triton(triton_kernel, /) -> Any（v2.15.0
         _library/triton.py:535-623；仅接受 triton.jit / triton.autotune
         注解的 kernel，否则 RuntimeError；triton 缺失时导入即失败）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 非 triton kernel 的非法输入形态        | 已覆盖（rejects_non_triton_kernel）|
| 枚举选项     | 本接口无枚举入参                       | 不适用                             |
| 参数类型     | 位置参数必传且须为 jit 注解 kernel     | 已覆盖（rejects_non_triton_kernel）|
| 传参与不传参 | 单参必传；缺参触发 TypeError           | 已覆盖（rejects_non_triton_kernel）|
| 等价类 | 启用包装/禁用透传；禁用上下文退出后恢复包装 | 已覆盖 |
| 正常传参     | jit kernel 被包装为可追踪对象          | 已覆盖（returns_wrapper_when_enabled）|
| 异常传参 | 非 kernel 输入 RuntimeError；多位置参数 TypeError | 已覆盖 |
| 混合设备类型 | 捕获需追踪环境，契约与设备无关     | 不适用（见未覆盖项）            |
|              | 包装契约本身与设备无关                 |                                    |

未覆盖项及原因：
- 未覆盖：通过 make_fx(tracing_mode=...)/torch.export 真实捕获 triton
  kernel 进图的端到端行为。需要 triton 与加速器同时可用；环境缺
  triton 时的功能路径按约定 skipTest（缺依赖），依赖契约本身仍以
  ImportError 断言覆盖。

注意：wrap_triton 不产生注册表状态，无需还原。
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
    # TestCase. This file's assertions rely on torch.testing.assert_close
    # and unittest only, not torch_npu helpers.
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

# transfer_to_npu rebinds torch.cuda.* and torch.Event to the NPU
# implementations, so the test body uses generic entry points unmodified
# on NPU and CUDA. Keep AFTER the testcase import above.
if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401


def _has_triton():
    import importlib.util

    return importlib.util.find_spec("triton") is not None


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestLibraryWrapTriton(TestCase):
    """Test cases for torch.library.wrap_triton."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_rejects_non_triton_kernel(self):
        """A plain callable is not a triton kernel: RuntimeError, or
        ImportError first when the triton package itself is missing."""
        if not _has_triton():
            with self.assertRaises(ImportError):
                torch.library.wrap_triton(lambda x: x)
            return
        with self.assertRaisesRegex(RuntimeError, "triton.jit or triton.autotune"):
            torch.library.wrap_triton(lambda x: x)

    def test_missing_positional_argument(self):
        """wrap_triton takes exactly one positional argument."""
        with self.assertRaises(TypeError):
            torch.library.wrap_triton()

    def test_returns_wrapper_when_enabled(self):
        """A jit kernel is wrapped when tracing is enabled, and returned
        unchanged when wrap_triton is disabled."""
        if not _has_triton():
            self.skipTest("triton dependency missing: wrap_triton "
                          "functional path requires the triton package")
        import triton

        @triton.jit
        def dummy_kernel(a_ptr, BLOCK_SIZE: "tl.constexpr"):
            pass

        from torch._library.triton import set_wrap_triton_enabled

        wrapped = torch.library.wrap_triton(dummy_kernel)
        self.assertIsNot(wrapped, dummy_kernel)
        with set_wrap_triton_enabled(False):
            passthrough = torch.library.wrap_triton(dummy_kernel)
        self.assertIs(passthrough, dummy_kernel)

    def test_rejects_multiple_positional_args(self):
        """wrap_triton takes exactly one positional kernel; two raise TypeError."""
        class _K:  # arity check fires before any kernel validation
            pass

        with self.assertRaises(TypeError):
            torch.library.wrap_triton(_K(), _K())

    def test_wrap_triton_enabled_state_round_trip(self):
        """set_wrap_triton_enabled(False) 上下文内透传原 kernel；退出后恢复
        包装行为（2.15 只有 setter 上下文，无 getter，用行为验证恢复）。"""
        if not _has_triton():
            self.skipTest("triton dependency missing: wrap_triton "
                          "functional path requires the triton package")
        import triton

        @triton.jit
        def probe_kernel(a_ptr, BLOCK_SIZE: "tl.constexpr"):
            pass

        from torch._library.triton import set_wrap_triton_enabled

        with set_wrap_triton_enabled(False):
            self.assertIs(torch.library.wrap_triton(probe_kernel), probe_kernel)
        # 退出上下文后恢复包装行为：wrap 结果不再与原 kernel 同一。
        self.assertIsNot(torch.library.wrap_triton(probe_kernel), probe_kernel)


if __name__ == "__main__":
    run_tests()
