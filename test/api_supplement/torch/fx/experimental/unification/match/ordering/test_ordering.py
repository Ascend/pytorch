# -*- coding: utf-8 -*-
"""
测试目的：验证树模式匹配中的签名拓扑顺序。
API 名称：torch.fx.experimental.unification.match.ordering
API 签名：ordering(signatures: Iterable[object]) -> list[object]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：无签名、零参数签名和多个签名 |
| 枚举选项 | 不适用：无枚举入参 |
| 参数类型 | 已覆盖：list、tuple、生成器和 Dispatcher 使用的字典 |
| 传参与不传参 | 不适用：signatures 必传 |
| 等价类/边界值 | 已覆盖：优先关系链、互不依赖的签名和相同签名归一化 |
| 正常传参场景 | 已覆盖：拓扑顺序及 Dispatcher 调用选中更具体的处理器 |
| 异常传参场景 | 已覆盖：签名条目不可迭代 |
| 混合设备类型 | 不适用：纯 Python 模式匹配 |

图模式覆盖：直接验证结构化签名的匹配顺序，无设备执行路径。
"""
import os
import unittest

from torch.fx.experimental.unification.match import Dispatcher, ordering
from torch.fx.experimental.unification.variable import Var


RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"
SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestOrdering(unittest.TestCase):
    def test_empty_iterable_has_no_signatures(self):
        self.assertEqual(ordering([]), [])

    def test_zero_argument_signature_is_preserved(self):
        self.assertEqual(ordering([[]]), [()])

    def test_duplicate_signatures_are_normalized_to_one_tuple(self):
        self.assertEqual(ordering([[3], (3,)]), [(3,)])

    def test_generator_orders_precedence_chain(self):
        generic = (Var("left"), Var("right"))
        partial = ("node", Var("value"))
        specific = ("node", 3)
        signatures = (signature for signature in (generic, specific, partial))
        self.assertEqual(ordering(signatures), [specific, partial, generic])

    def test_unconnected_signature_is_retained(self):
        generic, specific, isolated = (Var("value"),), (3,), ()
        result = ordering((generic, isolated, specific))
        self.assertCountEqual(result, [specific, generic, isolated])
        self.assertLess(result.index(specific), result.index(generic))

    def test_dispatcher_dictionary_orders_matching_handler_first(self):
        dispatch = Dispatcher("tree_pattern")
        dispatch.add((Var("value"),), lambda value: "generic")
        dispatch.add(("node",), lambda value: "specific")
        self.assertEqual(dispatch("node"), "specific")

    def test_noniterable_signature_raises_type_error(self):
        with self.assertRaises(TypeError):
            ordering([3])


if __name__ == "__main__":
    unittest.main()
