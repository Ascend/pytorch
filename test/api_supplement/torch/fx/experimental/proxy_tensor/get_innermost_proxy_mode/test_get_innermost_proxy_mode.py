# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.proxy_tensor.get_innermost_proxy_mode 接口功能正确性
API 名称：torch.fx.experimental.proxy_tensor.get_innermost_proxy_mode
API 签名：get_innermost_proxy_mode() -> ProxyTorchDispatchMode | None

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 接口无入参；空状态按实际场景验证 |
| 枚举选项 | 接口无枚举入参 |
| 参数类型 | 接口无入参 |
| 传参与不传参 | 此接口没有调用参数 |
| 等价类/边界值 | 已覆盖：pre-dispatch、异常和初始状态恢复；暂时禁用模式；内层异常恢复；无参数调用协议 |
| 正常传参场景 | 已覆盖：普通及嵌套 mode 选择 |
| 异常传参场景 | 多余参数触发 TypeError；另测内层 mode 异常退出后的查询结果 |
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

    def test_nested_actual_modes_select_innermost_and_restore(self):
        original = pt.get_innermost_proxy_mode()
        outer, inner = self._mode(), self._mode()
        with outer:
            self.assertIs(pt.get_innermost_proxy_mode(), outer)
            with inner:
                self.assertIs(pt.get_innermost_proxy_mode(), inner)
            self.assertIs(pt.get_innermost_proxy_mode(), outer)
        self.assertIs(pt.get_innermost_proxy_mode(), original)

    def test_predispatch_and_exception_exit_restore_mode(self):
        original = pt.get_innermost_proxy_mode()
        mode = pt.ProxyTorchDispatchMode(self._tracer(), "real", pre_dispatch=True)
        with self.assertRaisesRegex(RuntimeError, "controlled"):
            with mode:
                self.assertIs(pt.get_innermost_proxy_mode(), mode)
                raise RuntimeError("controlled")
        self.assertIs(pt.get_innermost_proxy_mode(), original)

    def test_temporarily_disabled_proxy_mode_is_not_reported_as_active(self):
        mode = self._mode()
        with mode:
            with pt.disable_proxy_modes_tracing():
                self.assertIsNone(pt.get_innermost_proxy_mode())
            self.assertIs(pt.get_innermost_proxy_mode(), mode)

    def test_exception_in_inner_mode_restores_the_outer_mode(self):
        outer, inner = self._mode(), self._mode()
        with outer:
            with self.assertRaisesRegex(ValueError, "inner mode"):
                with inner:
                    raise ValueError("inner mode")
            self.assertIs(pt.get_innermost_proxy_mode(), outer)

    def test_unexpected_mode_argument_is_rejected(self):
        with self.assertRaises(TypeError):
            pt.get_innermost_proxy_mode(self._mode())


if __name__ == "__main__":
    run_tests()
