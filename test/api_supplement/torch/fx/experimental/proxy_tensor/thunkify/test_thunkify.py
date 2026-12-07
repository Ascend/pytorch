# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.proxy_tensor.thunkify 接口功能正确性
API 名称：torch.fx.experimental.proxy_tensor.thunkify
API 签名：thunkify(tracer, f, *args, **kwargs) -> Thunk[R]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的无 mode、空状态或空参数 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：真实 tracer/mode、Tensor 或符号及默认/显式参数 |
| 传参与不传参 | 位置参数和关键字参数传给延迟回调；执行时机与缓存分开验证 |
| 等价类/边界值 | 已覆盖：关闭 thunkify 时立即执行和 None 缓存；延迟与立即异常；关键字参数及对象身份 |
| 正常传参场景 | 已覆盖：延迟执行、参数转发及结果缓存 |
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

from torch.fx.experimental import proxy_tensor as pt


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def _tracer(self):
        tracer = pt.PythonKeyTracer()
        tracer.root = torch.nn.Module()
        tracer.graph = torch.fx.Graph()
        return tracer

    def test_enabled_computation_is_lazy_and_forced_once(self):
        tracer = self._tracer()
        tracer.enable_thunkify = True
        calls = []

        def compute(value, *, offset):
            calls.append(value)
            return {"result": value * 2 + offset}

        thunk = pt.thunkify(tracer, compute, 3, offset=1)
        self.assertEqual(calls, [])
        first = thunk.force()
        self.assertEqual(first, {"result": 7})
        self.assertIs(thunk.force(), first)
        self.assertEqual(calls, [3])

    def test_disabled_computation_is_eager_but_result_still_cached(self):
        tracer = self._tracer()
        calls = []

        def compute():
            calls.append("called")
            return None

        thunk = pt.thunkify(tracer, compute)
        self.assertEqual(calls, ["called"])
        self.assertIsNone(thunk.force())
        self.assertIsNone(thunk.force())
        self.assertEqual(calls, ["called"])

    def test_lazy_callback_exception_is_raised_only_when_forced(self):
        tracer = self._tracer()
        tracer.enable_thunkify = True
        calls = []

        def fail():
            calls.append(1)
            raise ValueError("lazy callback")
        thunk = pt.thunkify(tracer, fail)
        self.assertEqual(calls, [])
        with self.assertRaisesRegex(ValueError, "lazy callback"):
            thunk.force()
        self.assertEqual(calls, [1])

    def test_eager_callback_exception_is_raised_during_thunk_creation(self):
        tracer = self._tracer()
        tracer.enable_thunkify = False

        def fail():
            raise ValueError("eager callback")
        with self.assertRaisesRegex(ValueError, "eager callback"):
            pt.thunkify(tracer, fail)

    def test_lazy_keyword_arguments_are_forwarded_without_copying_objects(self):
        tracer = self._tracer()
        tracer.enable_thunkify = True
        value = []

        def compute(*, item):
            item.append(3)
            return item
        thunk = pt.thunkify(tracer, compute, item=value)
        self.assertEqual(value, [])
        self.assertIs(thunk.force(), value)
        self.assertEqual(value, [3])


if __name__ == "__main__":
    run_tests()
