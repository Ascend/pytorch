# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.unification.utils.hashable 接口功能正确性
API 名称：torch.fx.experimental.unification.utils.hashable
API 签名：hashable(x) -> bool

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的空输入或不匹配分支；无容器入参时不适用 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：本文件列出的具体类型、值和回调组合 |
| 传参与不传参 | x 为必传参数 |
| 等价类/边界值 | 已覆盖：嵌套可变元素及自定义哈希失败；禁用哈希协议；元组成员递归可哈希性；非TypeError错误传播 |
| 正常传参场景 | 已覆盖：可哈希与不可哈希的不同类型 |
| 异常传参场景 | 已覆盖：RuntimeError；各异常的触发条件见测试方法 |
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

from torch.fx.experimental.unification.utils import hashable


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_immutable_builtin_values_are_hashable(self):
        for value in (0, "x", None, frozenset({1, 2})):
            with self.subTest(value=value):
                self.assertTrue(hashable(value))

    def test_mutable_builtin_containers_are_unhashable(self):
        for value in ([], {}, set()):
            with self.subTest(value=value):
                self.assertFalse(hashable(value))

    def test_hash_disabled_by_class_protocol_is_reported_false(self):
        from torch.fx.experimental.unification.utils import hashable as target

        class UnhashableValue:
            __hash__ = None
        self.assertFalse(target(UnhashableValue()))

    def test_nested_hashable_and_unhashable_tuple_members_are_distinguished(self):
        from torch.fx.experimental.unification.utils import hashable as target
        self.assertTrue(target((1, frozenset({2, 3}), None)))
        self.assertFalse(target((1, [2, 3])))

    def test_unexpected_hash_failure_is_visible_and_hash_runs_once(self):
        from torch.fx.experimental.unification.utils import hashable as target
        calls = []

        class BrokenHash:
            def __hash__(self):
                calls.append(1)
                raise RuntimeError("hash operation failed")
        with self.assertRaisesRegex(RuntimeError, "hash operation failed"):
            target(BrokenHash())
        self.assertEqual(calls, [1])


if __name__ == "__main__":
    run_tests()
