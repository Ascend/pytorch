# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.migrate_gradual_types.constraint_generator.range_check 接口功能正确性
API 名称：torch.fx.experimental.migrate_gradual_types.constraint_generator.range_check
API 签名：range_check(i: int, n: int) -> T | F

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 不适用：下标和长度为必选整数。 |
| 枚举选项 | 不适用：无枚举参数 |
| 参数类型 | 已覆盖：整数下标和长度。 |
| 传参与不传参 | 不适用：均为必选参数。 |
| 等价类/边界值 | 已覆盖：空序列、正向端点、超出正向及负向区间的索引。 |
| 正常传参场景 | 已覆盖：生成或返回满足输入条件的约束。 |
| 异常传参场景 | 已覆盖：越界索引返回 F。 |
| 混合设备类型 | 不适用：设备无关的图结构或符号状态。 |

未覆盖项及原因：
- 图执行方式：直接验证主机侧语义，不涉及设备代码生成。
- 可用的负索引不纳入。
"""
import os
import unittest
from unittest import TestCase, main as run_tests

from torch.fx.experimental.migrate_gradual_types.constraint import F, T
from torch.fx.experimental.migrate_gradual_types.constraint_generator import range_check

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def test_zero_is_valid_in_nonempty_range(self):
        self.assertIsInstance(range_check(0, 4), T)

    def test_last_index_is_valid(self):
        self.assertIsInstance(range_check(3, 4), T)

    def test_index_equal_to_length_is_invalid(self):
        self.assertIsInstance(range_check(4, 4), F)

    def test_empty_range_has_no_zero_index(self):
        self.assertIsInstance(range_check(0, 0), F)

    def test_negative_index_below_the_range_is_invalid(self):
        self.assertIsInstance(range_check(-5, 4), F)


if __name__ == "__main__":
    run_tests()
