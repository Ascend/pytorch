# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unification.multipledispatch.utils.groupby 接口功能正确性
API 名称：torch.fx.experimental.unification.multipledispatch.utils.groupby
API 签名：groupby(func, seq) -> OrderedDict[object, list[_T]]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空输入或不匹配分支；无容器入参时不适用 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：本文件列出的具体类型、值和回调组合 |
| 传参与不传参 | func、seq 均为必传参数 |
| 等价类/边界值 | 已覆盖：空序列和迭代器；记录身份与回调次数；None和元组键；异常停止消费 |
| 正常传参场景 | 已覆盖：首个键顺序与组内顺序 |
| 异常传参场景 | 已覆盖：ValueError；各异常的触发条件见测试方法 |
| 混合设备类型 | 不适用：本批为设备无关的图结构、类型或辅助状态语义 |

未覆盖项及原因：
- 图执行方式：本文件直接验证图模式辅助接口，不声明 NPU Inductor codegen 覆盖。
- eager 对照：使用接口定义的结构、状态或确定值；不构造无意义的 CPU/NPU 自比对。
- autograd：本接口场景不计算梯度。
- RNG：本文件使用确定输入，不依赖随机流。
"""
import os
import unittest

import torch

RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"
SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
DEVICE_NAME = None
if RUN_FLAG:
    try:
        import torch_npu  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name != "torch_npu":
            raise
    else:
        if torch.npu.is_available():
            DEVICE_NAME = "npu"
    if DEVICE_NAME is None and torch.cuda.is_available():
        DEVICE_NAME = "cuda"

if DEVICE_NAME == "npu":
    from torch_npu.testing.testcase import TestCase, run_tests
else:
    from unittest import TestCase

    def run_tests():
        unittest.main()

from torch.fx.experimental.unification.multipledispatch.utils import groupby


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_groups_preserve_first_key_and_value_order(self):
        actual = groupby(len, ["ab", "c", "de", "f"])
        self.assertEqual(list(actual), [2, 1])
        self.assertEqual(dict(actual), {2: ["ab", "de"], 1: ["c", "f"]})

    def test_empty_sequence_produces_no_groups(self):
        self.assertEqual(dict(groupby(len, [])), {})

    def test_iterator_values_are_grouped_in_one_pass(self):
        self.assertEqual(dict(groupby(lambda value: value % 2, iter([1, 2, 3]))), {1: [1, 3], 0: [2]})

    def test_records_keep_identity_and_group_callback_runs_once_per_item(self):
        from torch.fx.experimental.unification.multipledispatch.utils import groupby as target
        items = [[2], [3], [4]]
        calls = []

        def key(item):
            calls.append(item[0])
            return item[0] % 2
        result = target(key, items)
        self.assertEqual(list(result), [0, 1])
        self.assertIs(result[0][0], items[0])
        self.assertIs(result[0][1], items[2])
        self.assertEqual(calls, [2, 3, 4])

    def test_none_and_tuple_group_keys_remain_distinct(self):
        from torch.fx.experimental.unification.multipledispatch.utils import groupby as target
        result = target(lambda item: item[0], [(None, 1), ((1,), 2), (None, 3)])
        self.assertEqual(dict(result), {None: [(None, 1), (None, 3)], (1,): [((1,), 2)]})

    def test_grouping_error_propagates_before_later_records_are_visited(self):
        from torch.fx.experimental.unification.multipledispatch.utils import groupby as target
        calls = []

        def key(value):
            calls.append(value)
            if value == 2:
                raise ValueError("cannot group")
            return value
        with self.assertRaisesRegex(ValueError, "cannot group"):
            target(key, [1, 2, 3])
        self.assertEqual(calls, [1, 2])


if __name__ == "__main__":
    run_tests()
