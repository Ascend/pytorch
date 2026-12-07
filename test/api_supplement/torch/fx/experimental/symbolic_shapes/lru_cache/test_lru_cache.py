# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.symbolic_shapes.lru_cache 接口功能正确性
API 名称：torch.fx.experimental.symbolic_shapes.lru_cache
API 签名：lru_cache(maxsize) -> Callable[[Callable[..., _T]], functools._lru_cache_wrapper[_T]]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 空缓存，maxsize=None 和实际整数容量 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | None/int 容量及实际计算回调 |
| 传参与不传参 | 不适用：maxsize 必传，显式取 None/整数 |
| 等价类/边界值 | 容量 -1/0/1/2/None、禁用/淘汰/无上限及累计统计；回调异常不缓存；关键字参数缓存键 |
| 正常传参场景 | 缓存复用、清空后的累计命中/未命中 |
| 异常传参场景 | 已覆盖：TypeError、ValueError；各异常的触发条件见测试方法 |
| 混合设备类型 | 不适用：本文件为设备无关的图结构、类型或辅助状态语义 |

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

from torch.fx.experimental.symbolic_shapes import lru_cache


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_cumulative_counts_survive_cache_clear(self):
        @lru_cache(2)
        def compute(value):
            return value + 1

        compute(2)
        compute(2)
        compute.cache_clear()
        self.assertEqual(compute.cache_info()[:2], (0, 0))
        self.assertEqual(compute.cumulative_cache_info()[:2], (1, 1))
        compute(2)
        self.assertEqual(compute.cumulative_cache_info()[:2], (1, 2))

    def test_zero_capacity_disables_caching(self):
        calls = []

        @lru_cache(0)
        def uncached(value):
            calls.append(value)
            return value + 1

        self.assertEqual([uncached(2), uncached(2)], [3, 3])
        self.assertEqual(calls, [2, 2])

    def test_bounded_cache_evicts_the_oldest_key(self):
        @lru_cache(1)
        def bounded(value):
            return value + 1

        for value in (1, 2, 1):
            bounded(value)
        self.assertEqual(bounded.cache_info().currsize, 1)
        self.assertEqual(bounded.cumulative_cache_info().misses, 3)


    def test_unlimited_capacity_retains_each_key(self):
        @lru_cache(None)
        def compute(value):
            return value + 1

        for value in (1, 2, 3, 1):
            compute(value)
        info = compute.cache_info()
        self.assertEqual((info.hits, info.misses, info.currsize), (1, 3, 3))

    def test_negative_capacity_disables_caching(self):
        @lru_cache(-1)
        def compute(value):
            return value

        compute(2)
        compute(2)
        info = compute.cache_info()
        self.assertEqual((info.hits, info.misses, info.currsize), (0, 2, 0))

    def test_non_integer_capacity_is_rejected(self):
        with self.assertRaises(TypeError):
            lru_cache("invalid")(lambda value: value)

    def test_callback_exceptions_are_not_cached_as_values(self):
        calls = []

        @lru_cache(2)
        def fail(value):
            calls.append(value)
            raise ValueError("cached callback")
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, "cached callback"):
                fail(3)
        self.assertEqual(calls, [3, 3])
        self.assertEqual(fail.cache_info().currsize, 0)

    def test_keyword_arguments_participate_in_the_cache_key(self):
        calls = []

        @lru_cache(2)
        def compute(value, *, offset):
            calls.append((value, offset))
            return value + offset
        self.assertEqual(compute(3, offset=1), 4)
        self.assertEqual(compute(3, offset=2), 5)
        self.assertEqual(compute(3, offset=1), 4)
        self.assertEqual(calls, [(3, 1), (3, 2)])
        self.assertEqual(compute.cache_info().hits, 1)


if __name__ == "__main__":
    run_tests()
