# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.library.opcheck 接口功能正确性
API 名称：torch.library.opcheck
API 签名：opcheck(op, args, kwargs=None, *, test_utils=("test_schema",
         "test_autograd_registration", "test_faketensor",
         "test_aot_dispatch_dynamic"), raise_exception=True, atol=None,
         rtol=None) -> dict[str, str]（torch ≥2.13 即为此契约：2.13 与
         2.15 的 library.py 定义一致，委托 optests.opcheck）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 通过时各项为 "SUCCESS"；失败项为异常   | 已覆盖（passes_*、reports_*）      |
|              | 对象（2.13 起返回值不再是空 dict）     |                                    |
| 枚举选项     | test_utils 四个内置测试项的子集选择    | 已覆盖（test_utils_subset）        |
| 参数类型     | op 接受 CustomOpDef/OpOverload/包对象  | 已覆盖（accepts_overload_and_packet）|
| 传参与不传参 | kwargs 省略与 raise_exception 两态     | 已覆盖（reports_failures）         |
| 等价类/边界  | 正确注册 vs 错误 fake impl 两类算子    | 已覆盖（passes_*、reports_failures）|
| 正常传参     | 完整注册链路（kernel+fake+autograd）   | 已覆盖（passes_for_well_formed）   |
| 异常传参 | raise_exception=True 抛 OpCheckError 且报文含失败项名 | 已覆盖 |
| 混合设备类型 | 按算子支持设备运行样例输入         | 不适用（CPU 样例输入已足够）    |

未覆盖项及原因：
- 未覆盖：atol/rtol 容差参数对浮点比较路径的影响（仅在 AOT 动态
  测试数值对照时生效），以及 test_aot_dispatch_static 非默认项。
  默认四项语义已覆盖主契约，容差属数值细节，不做伪对照。
- 契约变更登记：torch 2.13 起 opcheck 通过时对每个 test 项返回
  "SUCCESS"、失败时返回异常对象（不再返回空 dict），期望集合按此
  契约构造。

注意：opcheck 需要 op 的 fake impl 已注册，否则 test_faketensor 失败；
用例内的算子定义随对象析构注销，不污染注册表。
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

NS = "supp_opc_ut"

DEFAULT_TEST_UTILS = (
    "test_schema",
    "test_autograd_registration",
    "test_faketensor",
    "test_aot_dispatch_dynamic",
)


def _build_good_op():
    @torch.library.custom_op(NS + "::double_it", mutates_args=())
    def double_it(x: torch.Tensor) -> torch.Tensor:
        return x * 2

    @double_it.register_fake
    def _(x):
        return torch.empty_like(x)

    def backward(ctx, grad):
        return grad * 2

    torch.library.register_autograd(NS + "::double_it", backward)
    return double_it


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestLibraryOpcheck(TestCase):
    """Test cases for torch.library.opcheck."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_passes_for_well_formed_op(self):
        """A fully registered op passes all default opcheck tests: every
        entry of the report is mapped to \"SUCCESS\"."""
        opdef = _build_good_op()
        x = torch.randn(3, requires_grad=True)
        result = torch.library.opcheck(opdef, (x,))
        self.assertIsInstance(result, dict)
        self.assertEqual(result, dict.fromkeys(DEFAULT_TEST_UTILS, "SUCCESS"))

    def test_accepts_overload_and_packet(self):
        """opcheck accepts OpOverload, OpOverloadPacket and CustomOpDef
        forms."""
        # Keep the CustomOpDef alive: dropping the last reference destroys
        # the underlying Library and unregisters the op.
        opdef = _build_good_op()
        op_default = torch.ops.supp_opc_ut.double_it.default
        packet = torch.ops.supp_opc_ut.double_it
        x = torch.randn(2)
        expected = dict.fromkeys(DEFAULT_TEST_UTILS, "SUCCESS")
        self.assertEqual(torch.library.opcheck(op_default, (x,)), expected)
        self.assertEqual(torch.library.opcheck(packet, (x,)), expected)
        # The CustomOpDef form is also accepted; calling it last keeps the
        # registration alive for the whole test.
        self.assertEqual(torch.library.opcheck(opdef, (x,)), expected)

    def test_test_utils_subset(self):
        """A subset of test_utils runs only the requested checks."""
        opdef = _build_good_op()
        x = torch.randn(2)
        result = torch.library.opcheck(
            opdef, (x,), test_utils=("test_schema", "test_faketensor")
        )
        self.assertEqual(result, {"test_schema": "SUCCESS", "test_faketensor": "SUCCESS"})

    def test_reports_failures(self):
        """A wrong fake impl is flagged: failing tests map to exception
        objects while passing ones stay \"SUCCESS\"; raise_exception=True
        raises OpCheckError."""
        from torch.testing._internal.optests.generate_tests import OpCheckError

        @torch.library.custom_op(NS + "::bad_fake", mutates_args=())
        def bad_fake(x: torch.Tensor) -> torch.Tensor:
            return x * 2

        @bad_fake.register_fake
        def _(x):
            return torch.empty(x.shape[0] + 1)

        x = torch.randn(3)
        report = torch.library.opcheck(bad_fake, (x,), raise_exception=False)
        self.assertIsInstance(report, dict)
        self.assertEqual(len(report), len(DEFAULT_TEST_UTILS))
        self.assertIn("test_faketensor", report)
        self.assertIsInstance(report["test_faketensor"], Exception)
        self.assertEqual(report["test_schema"], "SUCCESS")
        with self.assertRaises(OpCheckError):
            torch.library.opcheck(bad_fake, (x,))

    def test_opcheck_error_names_the_failing_util(self):
        """OpCheckError raised with raise_exception=True identifies the util."""
        from torch.testing._internal.optests.generate_tests import OpCheckError

        @torch.library.custom_op(NS + "::bad_fake2", mutates_args=())
        def bad_fake2(x: torch.Tensor) -> torch.Tensor:
            return x * 2

        @bad_fake2.register_fake
        def _(x):
            return torch.empty(x.shape[0] + 1)

        x = torch.randn(3)
        with self.assertRaisesRegex(OpCheckError, "test_faketensor"):
            torch.library.opcheck(bad_fake2, (x,))


if __name__ == "__main__":
    run_tests()
