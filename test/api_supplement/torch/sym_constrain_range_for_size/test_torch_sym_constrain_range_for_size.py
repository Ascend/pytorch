# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.sym_constrain_range_for_size 接口功能正确性
API 名称：torch.sym_constrain_range_for_size
API 签名：torch.sym_constrain_range_for_size(size, min=None, max=None) -> None

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 空/非空 | size 为必填参数 | 未覆盖（不适用） |
| 枚举选项 | 无枚举参数 | 未覆盖（无该类参数） |
| 参数类型 | size 接受 int/float/bool Number | 已覆盖：test_returns_none_for_plain_int |
| 参数类型 | float/bool 作为 size 合法 | 已覆盖：test_float_and_bool_size_accepted |
| 参数类型 | str/min/max 非法类型抛 TypeError | 已覆盖：test_wrong_argument_types_raise_typeerror |
| 传参与不传参 | 仅传 size（关键字） | 已覆盖：test_keyword_size_accepted |
| 传参与不传参 | 仅 min | 已覆盖：test_accepts_only_min |
| 传参与不传参 | 仅 max | 已覆盖：test_accepts_only_max |
| 传参与不传参 | min+max 同时给出 | 已覆盖：test_accepts_valid_min_and_max |
| 等价类/边界值 | None 边界等价于省略 | 已覆盖：test_none_bounds_equal_to_omitted |
| 等价类/边界值 | max≤2 拒绝的上下界 | 已覆盖：test_max_not_greater_than_two_raises_regex |
| 等价类/边界值 | max=3 且 size 在范围内合法 | 已覆盖：test_max_three_accepts_size_within_range |
| 等价类/边界值 | max=3 且 size 超范围拒绝 | 已覆盖：test_max_three_rejects_oversized_size |
| 等价类/边界值 | size==max 边界合法 | 已覆盖：test_size_equals_max_boundary_ok |
| 等价类/边界值 | size 小于 min 拒绝 | 已覆盖：test_size_below_min_raises |
| 等价类/边界值 | min==max 合法 | 已覆盖：test_min_equals_max_allowed |
| 等价类/边界值 | min>max 拒绝 | 已覆盖：test_min_greater_than_max_raises |
| 等价类/边界值 | 默认下界接受 0、拒绝负值 | 已覆盖：test_default_bounds_accept_zero_and_reject_negative |
| 等价类/边界值 | 默认上界接受极大整数 | 已覆盖：test_large_int_size_within_default_bounds_ok |
| 正常传参场景 | 具体 int 返回 None 且不改变数 | 已覆盖：test_returns_none_for_plain_int |
| 正常传参场景 | 合法 min+max 返回 None | 已覆盖：test_accepts_valid_min_and_max |
| 异常传参场景 | 非法上界抛 RuntimeError | 已覆盖：test_invalid_max_raises |
| 异常传参场景 | 调用签名错误抛 TypeError | 已覆盖：test_invalid_call_signature_raises |
| 混合设备类型 | 无 Tensor 输入 | 未覆盖（不适用） |

未覆盖项及原因：
- 本 API 只接收整数/浮点/bool 或符号整数、不接收 Tensor，混合设备维度不适用。
- 真正写入 ShapeEnv 的符号分支需要完整 shape-env/dynamo 上下文，独立构造
  不稳定，故未覆盖；对具体数输入该调用为无副作用的 None 返回，已断言。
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
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class Testsym_constrain_range_for_size(TestCase):
    """Test cases for torch.sym_constrain_range_for_size (NPU/CUDA portable)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME

    def test_returns_none_for_plain_int(self):
        """Constraining a concrete int is a side-effect-free no-op."""
        self.assertIsNone(torch.sym_constrain_range_for_size(3))

    def test_accepts_valid_min_and_max(self):
        """A size range with max > 2 is accepted and returns None."""
        self.assertIsNone(torch.sym_constrain_range_for_size(3, min=3, max=10))

    def test_accepts_only_min(self):
        """Passing only min is accepted and returns None."""
        self.assertIsNone(torch.sym_constrain_range_for_size(3, min=3))

    def test_accepts_only_max(self):
        """Passing only max is accepted and returns None."""
        self.assertIsNone(torch.sym_constrain_range_for_size(3, max=10))

    def test_invalid_max_raises(self):
        """A max that is not greater than 2 raises RuntimeError."""
        with self.assertRaises(RuntimeError):
            torch.sym_constrain_range_for_size(3, min=1, max=2)

    def test_max_not_greater_than_two_raises_regex(self):
        """Every max in {0, 1, 2} is rejected with the documented message."""
        for bad_max in (0, 1, 2):
            with self.subTest(max=bad_max):
                with self.assertRaisesRegex(RuntimeError, "greater than 2"):
                    torch.sym_constrain_range_for_size(4, max=bad_max)

    def test_max_three_accepts_size_within_range(self):
        """max=3 (the smallest legal upper bound) accepts an in-range size."""
        self.assertIsNone(torch.sym_constrain_range_for_size(1, max=3))

    def test_max_three_rejects_oversized_size(self):
        """A size above the legal max=3 range is rejected."""
        with self.assertRaisesRegex(RuntimeError, "Invalid value range"):
            torch.sym_constrain_range_for_size(4, max=3)

    def test_size_below_min_raises(self):
        """A size below the explicit min is rejected."""
        with self.assertRaisesRegex(RuntimeError, "Invalid value range"):
            torch.sym_constrain_range_for_size(1, min=5, max=10)

    def test_min_greater_than_max_raises(self):
        """An inverted range (min > max) is rejected with a distinct message."""
        with self.assertRaisesRegex(RuntimeError, "greater than or equal to min"):
            torch.sym_constrain_range_for_size(4, min=10, max=5)

    def test_min_equals_max_allowed(self):
        """A degenerate range with min == max is legal when it contains size."""
        self.assertIsNone(torch.sym_constrain_range_for_size(4, min=4, max=4))

    def test_default_bounds_accept_zero_and_reject_negative(self):
        """With default bounds, size 0 is legal and a negative size is not."""
        self.assertIsNone(torch.sym_constrain_range_for_size(0))
        with self.assertRaisesRegex(RuntimeError, "Invalid value range"):
            torch.sym_constrain_range_for_size(-1)

    def test_none_bounds_equal_to_omitted(self):
        """Passing min=None/max=None behaves like omitting both."""
        self.assertIsNone(torch.sym_constrain_range_for_size(4, min=None, max=None))

    def test_float_and_bool_size_accepted(self):
        """A float or bool size inside the default range is accepted."""
        self.assertIsNone(torch.sym_constrain_range_for_size(3.5))
        self.assertIsNone(torch.sym_constrain_range_for_size(True))

    def test_wrong_argument_types_raise_typeerror(self):
        """A non-Number size and non-int min/max raise TypeError."""
        cases = [
            ({'size': 'x'}, "must be Number"),
            ({'size': 4, 'min': 1.5}, "must be int"),
            ({'size': 4, 'max': 2.5}, "must be int"),
        ]
        for kwargs, pattern in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(TypeError, pattern):
                    torch.sym_constrain_range_for_size(**kwargs)

    def test_invalid_call_signature_raises(self):
        """Missing size, unexpected keyword and extra positional all raise TypeError."""
        with self.subTest(case='missing size'):
            with self.assertRaises(TypeError):
                torch.sym_constrain_range_for_size()
        with self.subTest(case='unexpected keyword'):
            with self.assertRaises(TypeError):
                torch.sym_constrain_range_for_size(4, unknown=1)
        with self.subTest(case='extra positional'):
            with self.assertRaises(TypeError):
                torch.sym_constrain_range_for_size(4, 5)

    def test_large_int_size_within_default_bounds_ok(self):
        """A very large int stays within the default [0, INT64_MAX] range."""
        self.assertIsNone(torch.sym_constrain_range_for_size(2 ** 62))

    def test_size_equals_max_boundary_ok(self):
        """A size equal to an explicit max is accepted (inclusive upper bound)."""
        self.assertIsNone(torch.sym_constrain_range_for_size(10, max=10))

    def test_keyword_size_accepted(self):
        """The size may be passed by the keyword form."""
        self.assertIsNone(torch.sym_constrain_range_for_size(size=4))


if __name__ == "__main__":
    run_tests()
