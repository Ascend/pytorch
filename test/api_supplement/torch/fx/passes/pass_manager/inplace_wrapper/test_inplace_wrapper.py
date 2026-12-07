# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.passes.pass_manager.inplace_wrapper 接口功能正确性
API 名称：torch.fx.passes.pass_manager.inplace_wrapper
API 签名：inplace_wrapper(fn) -> collections.abc.Callable[typing.Concatenate[~_T, ~_P], ~_T]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：相关场景中的空支持链、初始状态或无迭代边界 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：实际 FX 节点或带可观测状态的 Python pass 回调 |
| 传参与不传参 | fn 为必传参数 |
| 等价类/边界值 | 已覆盖：默认参数与异常前修改；函数元数据；可变位置与关键字参数；输入对象隔离 |
| 正常传参场景 | 已覆盖：就地修改、参数转发和返回原对象 |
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

from torch.fx.passes.pass_manager import inplace_wrapper


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_mutation_preserves_argument_identity(self):
        def update(state, increment=1, *, label="default"):
            state["value"] += increment
            state["label"] = label
            return "discarded callback result"

        wrapped = inplace_wrapper(update)
        state = {"value": 3}
        self.assertIs(wrapped(state, 4, label="changed"), state)
        self.assertEqual(state, {"value": 7, "label": "changed"})

    def test_omitted_arguments_use_wrapped_defaults(self):
        def update(state, increment=1, *, label="default"):
            state["value"] += increment
            state["label"] = label
            return "discarded callback result"

        wrapped = inplace_wrapper(update)
        state = {"value": 3}
        wrapped(state)
        self.assertEqual(state, {"value": 4, "label": "default"})

    def test_callback_exception_and_visible_partial_mutation(self):
        def update_then_fail(state):
            state.append("visited")
            raise ValueError("pass failed")

        state = []
        with self.assertRaisesRegex(ValueError, "pass failed"):
            inplace_wrapper(update_then_fail)(state)
        self.assertEqual(state, ["visited"])

    def test_callable_metadata_and_wrapped_reference_are_preserved(self):
        from torch.fx.passes.pass_manager import inplace_wrapper as target

        def update(state):
            """Append one marker."""
            state.append(1)
        wrapped = target(update)
        self.assertIs(wrapped.__wrapped__, update)
        self.assertEqual(wrapped.__doc__, "Append one marker.")
        state = []
        self.assertIs(wrapped(state), state)
        self.assertEqual(state, [1])

    def test_positional_and_keyword_only_arguments_reach_the_original_pass(self):
        from torch.fx.passes.pass_manager import inplace_wrapper as target

        def update(state, *values, scale, label):
            state[label] = sum(values) * scale
        state = {}
        result = target(update)(state, 2, 3, scale=4, label="answer")
        self.assertIs(result, state)
        self.assertEqual(state, {"answer": 20})

    def test_each_call_receives_its_own_source_object(self):
        from torch.fx.passes.pass_manager import inplace_wrapper as target

        def update(state):
            state.append("visited")
        wrapped = target(update)
        left, right = [], []
        wrapped(left)
        wrapped(right)
        self.assertEqual(left, ["visited"])
        self.assertEqual(right, ["visited"])
        self.assertIsNot(left, right)


if __name__ == "__main__":
    run_tests()
