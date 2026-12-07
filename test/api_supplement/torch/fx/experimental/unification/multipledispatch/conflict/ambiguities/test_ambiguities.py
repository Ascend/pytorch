# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unification.multipledispatch.conflict.ambiguities 接口功能正确性
API 名称：torch.fx.experimental.unification.multipledispatch.conflict.ambiguities
API 签名：ambiguities(signatures) -> set[tuple[tuple[type, ...], tuple[type, ...]]]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空输入或不匹配分支；无容器入参时不适用 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：本文件列出的具体类型、值和回调组合 |
| 传参与不传参 | signatures 为必传参数 |
| 等价类/边界值 | 已覆盖：空与单签名；多个独立歧义对；一次性迭代器；局部歧义消解 |
| 正常传参场景 | 已覆盖：歧义对集合和显式交集签名消歧 |
| 异常传参场景 | 未覆盖：没有声明额外参数校验 |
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

from torch.fx.experimental.unification.multipledispatch.conflict import ambiguities


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_detects_cross_signature_pair(self):
        first, second = (int, object), (object, int)
        actual = {frozenset(pair) for pair in ambiguities([first, second])}
        self.assertEqual(actual, {frozenset((first, second))})

    def test_explicit_resolution_removes_ambiguity(self):
        self.assertEqual(ambiguities([(int, object), (object, int), (int, int)]), set())

    def test_empty_signature_collection_has_no_ambiguities(self):
        self.assertEqual(ambiguities([]), set())

    def test_single_signature_has_no_conflicting_pair(self):
        self.assertEqual(ambiguities([(int,)]), set())

    def test_independent_ambiguity_pairs_are_all_reported(self):
        from torch.fx.experimental.unification.multipledispatch.conflict import ambiguities as target
        signatures = [(int, int, object), (int, object, int), (str, str, object), (str, object, str)]
        result = {frozenset(pair) for pair in target(signatures)}
        self.assertEqual(result, {
            frozenset(((int, int, object), (int, object, int))),
            frozenset(((str, str, object), (str, object, str))),
        })

    def test_generator_signatures_are_consumed_once(self):
        from torch.fx.experimental.unification.multipledispatch.conflict import ambiguities as target
        visited = []

        def signatures():
            for item in ((bool,), (int,), (object,)):
                visited.append(item)
                yield item
        self.assertEqual(target(signatures()), set())
        self.assertEqual(visited, [(bool,), (int,), (object,)])

    def test_resolving_one_pair_does_not_hide_another(self):
        from torch.fx.experimental.unification.multipledispatch.conflict import ambiguities as target
        signatures = [(int, int, object), (int, object, int), (int, int, int), (str, str, object), (str, object, str)]
        self.assertEqual({frozenset(pair) for pair in target(signatures)}, {
            frozenset(((str, str, object), (str, object, str))),
        })


if __name__ == "__main__":
    run_tests()
