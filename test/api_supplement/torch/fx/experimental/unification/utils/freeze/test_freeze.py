# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unification.utils.freeze 接口功能正确性
API 名称：torch.fx.experimental.unification.utils.freeze
API 签名：freeze(d) -> object

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空输入或不匹配分支；无容器入参时不适用 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：本文件列出的具体类型、值和回调组合 |
| 传参与不传参 | d 为必传参数 |
| 等价类/边界值 | 已覆盖：空容器和普通对象；共享可变对象的值快照；映射顺序无关；重复冻结幂等 |
| 正常传参场景 | 已覆盖：递归冻结的值和可哈希性 |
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

from torch.fx.experimental.unification.utils import freeze


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_nested_containers_and_original(self):
        original = {"a": [1, {2, 3}], "b": (4, 5)}
        expected = frozenset({("a", (1, frozenset({2, 3}))), ("b", (4, 5))})
        self.assertEqual(freeze(original), expected)
        self.assertEqual(original, {"a": [1, {2, 3}], "b": (4, 5)})
        self.assertEqual(hash(freeze(original)), hash(expected))

    def test_empty_sequence_freezes_to_tuple(self):
        self.assertEqual(freeze([]), ())

    def test_empty_mapping_freezes_to_frozenset(self):
        self.assertEqual(freeze({}), frozenset())

    def test_empty_set_freezes_to_frozenset(self):
        self.assertEqual(freeze(set()), frozenset())

    def test_non_container_is_returned_by_identity(self):
        token = object()
        self.assertIs(freeze(token), token)

    def test_shared_mutable_value_is_snapshotted_by_value(self):
        from torch.fx.experimental.unification.utils import freeze as target
        shared = [1, 2]
        original = {"left": shared, "right": shared}
        actual = target(original)
        shared.append(3)
        self.assertEqual(actual, frozenset({("left", (1, 2)), ("right", (1, 2))}))
        self.assertEqual(original, {"left": [1, 2, 3], "right": [1, 2, 3]})

    def test_dictionary_insertion_order_does_not_change_frozen_value(self):
        from torch.fx.experimental.unification.utils import freeze as target
        left = {"a": [1], "b": {2, 3}}
        right = {"b": {3, 2}, "a": [1]}
        self.assertEqual(target(left), target(right))
        self.assertEqual(hash(target(left)), hash(target(right)))

    def test_freezing_an_already_frozen_value_preserves_value(self):
        from torch.fx.experimental.unification.utils import freeze as target
        original = (1, frozenset({("key", 2)}), None)
        self.assertEqual(target(target(original)), original)


if __name__ == "__main__":
    run_tests()
