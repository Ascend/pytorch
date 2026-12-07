# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.proxy_tensor.decompose 接口功能正确性
API 名称：torch.fx.experimental.proxy_tensor.decompose
API 签名：decompose(decomposition_table) -> Generator[Mapping[OpOverload, Callable[..., Any]], None, None]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：适用的无 mode、空状态或空参数 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：真实 tracer/mode、Tensor 或符号及默认/显式参数 |
| 传参与不传参 | decomposition_table 为必传参数 |
| 等价类/边界值 | 已覆盖：None/空表、异常退出和无 mode；真实算子分解；输入映射保持；嵌套异常恢复 |
| 正常传参场景 | 已覆盖：实际 proxy mode 的分解表替换与嵌套恢复 |
| 异常传参场景 | 缺少运行模式触发 AssertionError；作用域内抛错另外验证分解表恢复 |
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

    def _mode(self):
        return pt.ProxyTorchDispatchMode(self._tracer(), "real")

    def test_decompose_explicit_and_empty_tables_are_scoped_and_restored(self):
        mode = self._mode()
        original = mode.decomposition_table

        def function(value):
            return -value

        with mode:
            with pt.decompose({torch.ops.aten.neg.default: function}) as table:
                self.assertIs(table[torch.ops.aten.neg.default], function)
                self.assertIs(mode.decomposition_table, table)
                with pt.decompose(None) as empty:
                    self.assertEqual(empty, {})
                self.assertIs(mode.decomposition_table, table)
            self.assertIs(mode.decomposition_table, original)

    def test_exception_restores_table(self):
        mode = self._mode()
        original = mode.decomposition_table
        with mode:
            with self.assertRaisesRegex(RuntimeError, "controlled"):
                with pt.decompose({torch.ops.aten.neg.default: lambda value: -value}):
                    raise RuntimeError("controlled")
            self.assertIs(mode.decomposition_table, original)

    def test_decomposition_without_mode_is_rejected(self):
        with self.assertRaisesRegex(AssertionError, "Expected proxy mode"):
            with pt.decompose({}):
                pass

    def test_active_decomposition_changes_the_recorded_operation(self):
        mode = self._mode()
        tensor = torch.empty((2, 3), device="meta")
        proxy = mode.tracer.create_proxy("placeholder", "value", (), {})
        pt.track_tensor(tensor, proxy, constant=None, tracer=mode.tracer)

        def negate(value):
            return torch.ops.aten.mul.Tensor(value, -1)
        with mode:
            with pt.decompose({torch.ops.aten.neg.default: negate}):
                result = torch.ops.aten.neg.default(tensor)
        slot = pt.fetch_object_proxy(mode.tracer, result)
        self.assertIs(slot.proxy.node.target, torch.ops.aten.mul.Tensor)

    def test_user_decomposition_mapping_is_not_modified(self):
        mode = self._mode()

        def negate(value):
            return value
        mapping = {torch.ops.aten.neg.default: negate}
        with mode:
            with pt.decompose(mapping):
                self.assertIs(mode.decomposition_table[torch.ops.aten.neg.default], negate)
        self.assertEqual(mapping, {torch.ops.aten.neg.default: negate})

    def test_inner_exception_restores_the_outer_decomposition_table(self):
        mode = self._mode()
        with mode:
            with pt.decompose({torch.ops.aten.neg.default: lambda value: value}) as outer:
                with self.assertRaises(ValueError):
                    with pt.decompose({}):
                        raise ValueError("inner table")
                self.assertIs(mode.decomposition_table, outer)


if __name__ == "__main__":
    run_tests()
