# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cuda._sanitizer.zip_arguments 接口功能正确性
API 名称：torch.cuda._sanitizer.zip_arguments
API 签名：zip_arguments(schema: torch.FunctionSchema, args: tuple[Any, ...],
          kwargs: dict[str, Any]) -> Iterator[tuple[torch.Argument, Any]]

覆盖维度表：
| 覆盖维度     | 说明                                                  | 覆盖情况                          |
|--------------|--------------------------------------------------------|-----------------------------------|
| 空/非空      | kwargs 空字典与非空字典两种输入                        | 已覆盖（positional_only、resolves_kwargs） |
| 枚举选项     | 本接口无枚举入参                                       | 不适用                            |
| 参数类型     | schema: FunctionSchema、args: tuple、kwargs: dict      | 已覆盖（各用例均传真实 aten schema） |
| 传参与不传参 | 仅位置参数 vs 位置+关键字混合                          | 已覆盖（positional_only、resolves_kwargs） |
| 等价类/边界值| 边界：schema 外的未知 kwarg 必须被跳过                 | 已覆盖（skips_unknown_kwargs）    |
| 正常传参 | (Argument, 值) 对按 schema 序产出；全 kwargs/纯位置/mul schema 均正确 | 已覆盖 |
| 异常传参     | 未知 kwarg 静默跳过属源码定义行为（zip_by_key 过滤）   | 已覆盖（skips_unknown_kwargs）    |
| 混合设备类型 | 纯 Python 配对函数，输入为 CPU Tensor 与标量           | 不适用                            |

未覆盖项及原因：
- 未覆盖：schema 非法对象入参。zip_arguments 对 schema 仅做切片/取属性，
  传非法对象属未定义行为，按规则不构造。

注意：zip_arguments 为 _sanitizer.py:474 定义、480-483 实现（前 len(args)
     个 schema 参数按位配对，其余参数按名字与 kwargs 求交集配对）；为纯
     函数，输出确定，用精确相等断言。无加速器依赖，无需设备守卫。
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
class TestZipArguments(TestCase):
    """Test cases for torch.cuda._sanitizer.zip_arguments pairing contract."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        try:
            from torch.cuda import _sanitizer
        except (ImportError, AttributeError):
            self.skipTest("torch.cuda._sanitizer is unavailable in this build "
                          "(missing gpu-trace bindings)")
        self._sanitizer = _sanitizer
        # add.Tensor schema: Tensor self, Tensor other, *, Scalar alpha=1
        self._schema = torch.ops.aten.add.Tensor._schema
        self._a = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        self._b = torch.full((2, 3), 2.0)

    def test_positional_only(self):
        """Positional args pair with the first schema arguments in schema order.

        Source contract (_sanitizer.py:477-480): args zip against
        schema.arguments[:len(args)]. Wrong names/order/identity fail.
        """
        pairs = list(self._sanitizer.zip_arguments(self._schema, (self._a, self._b), {}))
        self.assertEqual([arg.name for arg, _ in pairs], ['self', 'other'])
        self.assertIsInstance(pairs[0][0], torch.Argument)
        self.assertIs(pairs[0][1], self._a)
        self.assertIs(pairs[1][1], self._b)

    def test_resolves_kwargs(self):
        """Keyword args pair with the remaining schema arguments by name.

        Source contract (_sanitizer.py:478-483): leftover schema arguments map
        by name onto kwargs, yielding ('other', b) then ('alpha', 3.0).
        """
        pairs = list(self._sanitizer.zip_arguments(
            self._schema, (self._a,), {'other': self._b, 'alpha': 3.0}))
        self.assertEqual([arg.name for arg, _ in pairs], ['self', 'other', 'alpha'])
        self.assertIs(pairs[0][1], self._a)
        self.assertIs(pairs[1][1], self._b)
        self.assertEqual(pairs[2][1], 3.0)

    def test_skips_unknown_kwargs(self):
        """kwargs keys absent from the schema are skipped, not paired.

        zip_by_key (_sanitizer.py:468-471) only yields keys present in both
        mappings, so a bogus kwarg must not appear in the output.
        """
        pairs = list(self._sanitizer.zip_arguments(
            self._schema, (self._a,), {'not_in_schema': self._b}))
        self.assertEqual([arg.name for arg, _ in pairs], ['self'])
        self.assertIs(pairs[0][1], self._a)

    def test_all_kwargs_no_positional(self):
        """Empty positional args: every schema argument resolves from kwargs."""
        pairs = list(self._sanitizer.zip_arguments(
            self._schema, (),
            {'self': self._a, 'other': self._b, 'alpha': 2.0}))
        self.assertEqual([arg.name for arg, _ in pairs], ['self', 'other', 'alpha'])
        self.assertIs(pairs[0][1], self._a)
        self.assertEqual(pairs[2][1], 2.0)

    def test_schema_without_default_args(self):
        """For mul.Tensor (no trailing kwarg), the pairs come purely from
        positional arguments."""
        schema = torch.ops.aten.mul.Tensor._schema
        pairs = list(self._sanitizer.zip_arguments(schema, (self._a, self._b), {}))
        self.assertEqual([arg.name for arg, _ in pairs], ['self', 'other'])
        self.assertIs(pairs[0][1], self._a)
        self.assertIs(pairs[1][1], self._b)


if __name__ == "__main__":
    run_tests()
