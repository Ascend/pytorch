# -*- coding: utf-8 -*-
"""
测试目的：验证树模式匹配中的签名优先级。
API 名称：torch.fx.experimental.unification.match.edge
API 签名：edge(a: object, b: object, tie_breaker: Callable[[object], int] = hash) -> bool

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：空签名与非空签名 |
| 枚举选项 | 不适用：无枚举入参 |
| 参数类型 | 已覆盖：tuple 模式、逻辑变量、常量及可调用排序键 |
| 传参与不传参 | 已覆盖：默认 hash 和显式优先级回调 |
| 等价类/边界值 | 已覆盖：严格优先、等价模式、相等优先级、不同元数 |
| 正常传参场景 | 已覆盖：比较方向、回调实参、严格优先时无需排序键 |
| 异常传参场景 | 已覆盖：显式回调的异常原样传播 |
| 混合设备类型 | 不适用：纯 Python 模式匹配 |

图模式覆盖：直接验证结构化签名的匹配顺序，无设备执行路径。
"""
import os
import unittest
from unittest.mock import Mock, call

from torch.fx.experimental.unification.match import edge
from torch.fx.experimental.unification.variable import Var


RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"
SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestEdge(unittest.TestCase):
    def test_specific_pattern_precedes_generic_without_tie_breaker(self):
        tie_breaker = Mock()
        self.assertIs(edge((3,), (Var("value"),), tie_breaker), True)
        tie_breaker.assert_not_called()

    def test_distinct_arities_have_no_precedence(self):
        self.assertIs(edge((), (Var("value"),)), False)

    def test_default_tie_breaker_prefers_larger_hash(self):
        lower, higher = sorted(((Var(1),), (Var(2),)), key=hash)
        self.assertIs(edge(higher, lower), True)
        self.assertIs(edge(lower, higher), False)

    def test_explicit_tie_breaker_overrides_default_hash_order(self):
        lower, higher = sorted(((Var(1),), (Var(2),)), key=hash)
        tie_breaker = Mock(side_effect={lower: 8, higher: 1}.__getitem__)
        self.assertIs(edge(lower, higher, tie_breaker), True)
        self.assertEqual(tie_breaker.call_args_list, [call(lower), call(higher)])

    def test_equal_priority_does_not_create_an_edge(self):
        self.assertIs(edge((Var("left"),), (Var("right"),), lambda _: 5), False)

    def test_tie_breaker_error_is_propagated(self):
        tie_breaker = Mock(side_effect=ValueError("invalid rank"))
        with self.assertRaisesRegex(ValueError, "invalid rank"):
            edge((Var("left"),), (Var("right"),), tie_breaker)


if __name__ == "__main__":
    unittest.main()
