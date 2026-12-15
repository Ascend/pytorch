# -*- coding: utf-8 -*-
"""
测试目的：验证树模式匹配中的签名特异性。
API 名称：torch.fx.experimental.unification.match.supercedes
API 签名：supercedes(a: object, b: object) -> bool

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：None 常量、空与非空签名 |
| 枚举选项 | 不适用：无枚举入参 |
| 参数类型 | 已覆盖：常量、逻辑变量、tuple、list 和嵌套签名 |
| 传参与不传参 | 不适用：两个参数均必传 |
| 等价类/边界值 | 已覆盖：变量重命名、重复变量、签名长度不匹配 |
| 正常传参场景 | 已覆盖：相同、严格更具体、更通用和不匹配 |
| 异常传参场景 | 不适用：签名不匹配用 False 表达 |
| 混合设备类型 | 不适用：纯 Python 模式匹配 |

图模式覆盖：直接验证结构化签名的匹配顺序，无设备执行路径。
"""
import os
import unittest

from torch.fx.experimental.unification.match import supercedes
from torch.fx.experimental.unification.variable import Var


RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"
SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestSupercedes(unittest.TestCase):
    def test_none_literal_is_more_specific_than_variable(self):
        self.assertIs(supercedes(None, Var("value")), True)

    def test_variable_is_not_more_specific_than_literal(self):
        self.assertIs(supercedes((Var("value"),), (3,)), False)

    def test_renamed_variable_keeps_specificity(self):
        self.assertIs(supercedes((Var("left"),), (Var("right"),)), True)

    def test_repeated_variable_accepts_equal_concrete_values(self):
        value = Var("value")
        self.assertIs(supercedes((3, 3), (value, value)), True)

    def test_repeated_variable_rejects_different_nested_shapes(self):
        value = Var("value")
        self.assertIs(supercedes(((3,), (3, 4)), (value, value)), False)

    def test_nested_list_pattern_accepts_concrete_leaf(self):
        self.assertIs(supercedes([("node", 3)], [("node", Var("leaf"))]), True)

    def test_empty_signature_does_not_match_nonempty_signature(self):
        self.assertIs(supercedes((), (Var("value"),)), False)


if __name__ == "__main__":
    unittest.main()
