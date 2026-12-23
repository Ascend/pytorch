# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.cuda._sanitizer.zip_by_key 接口功能正确性
API 名称：torch.cuda._sanitizer.zip_by_key
API 签名：zip_by_key(a: dict[TK, TVa], b: dict[TK, TVb]) -> Iterator[tuple[TK, TVa, TVb]]

覆盖维度表：
| 覆盖维度     | 说明                                                  | 覆盖情况                          |
|--------------|--------------------------------------------------------|-----------------------------------|
| 空/非空      | a 或 b 为空字典的边界输入                              | 已覆盖（empty_inputs）            |
| 枚举选项     | 本接口无枚举入参                                       | 不适用                            |
| 参数类型     | 入参为 dict，产出 (key, a_value, b_value) 三元组       | 已覆盖（yields_common_keys）      |
| 传参与不传参 | 两必填参数，无默认形态                                 | 已覆盖（各用例）                  |
| 等价类/边界值| 边界：无交集（产出空）、全交集（逐键产出）             | 已覆盖（empty_inputs、yields_common_keys） |
| 正常传参 | 交集键按 a 插入序产出；顺序以 a 为准；返回惰性迭代器 | 已覆盖 |
| 异常传参     | b 多出的键被静默过滤属源码定义行为                     | 已覆盖（yields_common_keys）      |
| 混合设备类型 | 纯 Python 配对函数，不涉及 Tensor 设备输入             | 不适用                            |

未覆盖项及原因：
- 未覆盖：非 dict 入参。源码直接调用 .items()/.成员访问，传非法对象属
  未定义行为（C 层 AttributeError 形态不定），按规则不构造。

注意：zip_by_key 为 _sanitizer.py:468 定义、469-471 实现：遍历 a.items()，
     仅当键存在于 b 时产出 (key, a[key], b[key])；为纯函数，输出确定，
     用精确相等断言。无加速器依赖，无需设备守卫。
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
class TestZipByKey(TestCase):
    """Test cases for torch.cuda._sanitizer.zip_by_key pairing contract."""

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

    def test_yields_common_keys_in_a_order(self):
        """Common keys yield (key, a_value, b_value) in a's insertion order.

        Source contract (_sanitizer.py:469-471): iterate a.items(), yield a
        triple only when the key is also in b. b-only keys are filtered and
        value provenance is fixed (first from a, third from b), so any
        deviation fails the exact comparison.
        """
        a = {'x': 1, 'y': 2, 'z': 3}
        b = {'y': 20, 'z': 30, 'w': 40}
        self.assertEqual(
            list(self._sanitizer.zip_by_key(a, b)),
            [('y', 2, 20), ('z', 3, 30)],
        )

    def test_empty_inputs(self):
        """Either side empty means nothing is yielded (the iterator is lazy)."""
        self.assertEqual(list(self._sanitizer.zip_by_key({}, {'a': 1})), [])
        self.assertEqual(list(self._sanitizer.zip_by_key({'a': 1}, {})), [])

    def test_value_provenance(self):
        """For a shared key, element 1 comes from a and element 2 from b."""
        self.assertEqual(
            list(self._sanitizer.zip_by_key({'k': 'a-val'}, {'k': 'b-val'})),
            [('k', 'a-val', 'b-val')],
        )

    def test_a_order_wins_even_if_b_differs(self):
        """Yield order follows a's insertion order, not b's."""
        a = {'p': 1, 'q': 2, 'r': 3}
        b = {'r': 30, 'p': 10, 'q': 20}
        self.assertEqual(
            list(self._sanitizer.zip_by_key(a, b)),
            [('p', 1, 10), ('q', 2, 20), ('r', 3, 30)],
        )

    def test_returns_lazy_iterator(self):
        """zip_by_key returns an iterator, not a materialized list."""
        from collections.abc import Iterator

        result = self._sanitizer.zip_by_key({'k': 1}, {'k': 2})
        self.assertIsInstance(result, Iterator)
        self.assertEqual(list(result), [('k', 1, 2)])


if __name__ == "__main__":
    run_tests()
