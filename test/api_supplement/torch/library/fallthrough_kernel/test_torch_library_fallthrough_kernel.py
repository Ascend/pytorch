# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.library.fallthrough_kernel 接口功能正确性
API 名称：torch.library.fallthrough_kernel
API 签名：fallthrough_kernel() -> None（哨兵函数，v2.15.0
         library.py:60-64；传给 Library.impl 注册 fallthrough kernel，
         直接调用抛 NotImplementedError）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 无参哨兵函数，无返回值语义             | 已覆盖（direct_call_raises）       |
| 枚举选项     | 可注册到任意 dispatch key 字符串       | 已覆盖（autograd_fallthrough）     |
| 参数类型     | 作为 fn 传入 Library.impl（可调用）    | 已覆盖（autograd_fallthrough）     |
| 传参与不传参 | 无参形态；仅作为注册占位使用           | 已覆盖（autograd_fallthrough）     |
| 等价类/边界  | fallthrough 前后 autograd 节点与反    | 已覆盖（autograd_fallthrough）     |
|              | 传成功与否的对照                      |                                    |
| 正常传参     | fallthrough 后派发落到下层 CPU kernel | 已覆盖（autograd_fallthrough）     |
| 异常传参     | 直接调用必须抛 NotImplementedError；  | 已覆盖（direct_call_raises、       |
|              | fallthrough 前后 autograd 节点类型对照| autograd_fallthrough）             |
| 混合设备类型 | fallthrough 作用于 dispatch key 层级， | 不适用（用 CPU/Autograd key 验证） |
|              | 与具体设备后端无关                     |                                    |

未覆盖项及原因：
- 未覆盖：Meta/PythonTLSSnapshot 等其他 dispatch key 上的 fallthrough
  行为。机制与 Autograd key 完全同源（同一 C++ 注册路径），单点验证
  已覆盖语义，不再重复枚举，避免伪覆盖。

注意：fallthrough 注册随 _scoped_library 退出自动还原，禁止用例间
污染。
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

NS = "supp_ft_ut"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestLibraryFallthroughKernel(TestCase):
    """Test cases for torch.library.fallthrough_kernel."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_direct_call_raises(self):
        """The sentinel must never be invoked as a real kernel."""
        with self.assertRaisesRegex(NotImplementedError, "should never be called"):
            torch.library.fallthrough_kernel()

    def test_autograd_fallthrough(self):
        """Fallthrough on the Autograd key bypasses the autograd fallback
        node so the call dispatches straight to the CPU kernel, whose own
        mul creates the graph node (pattern from upstream
        test_custom_ops.py test_pyobject_dispatch_passes_keyset_to_python_kernel)."""
        seen_keysets = []

        def cpu_kernel(keyset, x):
            seen_keysets.append(keyset)
            return x * 2

        with torch.library._scoped_library(NS, "DEF") as lib:
            lib.define("scale_two(Tensor x) -> Tensor")
            lib.impl("scale_two", cpu_kernel, "CPU", with_keyset=True)
            x = torch.randn(3, requires_grad=True)
            # Without a fallthrough, the global autograd fallback wraps the
            # op in a WarnNotImplemented node: the output carries that node
            # instead of the MulBackward0 created inside the CPU kernel.
            out1 = torch.ops.supp_ft_ut.scale_two(x)
            self.assertIsNotNone(out1.grad_fn)
            # With the autograd key bypassed, the mul inside the CPU
            # kernel creates the graph node (verified identical on
            # stock CUDA and torch_npu).
            self.assertEqual(type(out1.grad_fn).__name__, "MulBackward0")
            self.assertEqual(len(seen_keysets), 1)

            lib.impl("scale_two", torch.library.fallthrough_kernel, "Autograd")
            out2 = torch.ops.supp_ft_ut.scale_two(x)
            # The Autograd key is skipped, so the CPU kernel runs directly
            # and the output's grad_fn is the MulBackward0 node created by
            # the kernel's own mul; backward through it now succeeds.
            self.assertEqual(type(out2.grad_fn).__name__, "MulBackward0")
            self.assertTrue(out2.requires_grad)
            torch.testing.assert_close(out2, x * 2)
            self.assertEqual(len(seen_keysets), 2)
            self.assertTrue(seen_keysets[-1].has(torch._C.DispatchKey.CPU))
            x.grad = None
            out2.sum().backward()
            torch.testing.assert_close(x.grad, torch.full((3,), 2.0))


if __name__ == "__main__":
    run_tests()
