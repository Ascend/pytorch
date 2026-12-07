# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.experimental.proxy_tensor.maybe_enable_thunkify 接口功能正确性
API 名称：torch.fx.experimental.proxy_tensor.maybe_enable_thunkify
API 签名：maybe_enable_thunkify() -> Generator[None, None, None]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 接口无入参；空状态按实际场景验证 |
| 枚举选项 | 接口无枚举入参 |
| 参数类型 | 接口无入参 |
| 传参与不传参 | 此接口没有调用参数 |
| 等价类/边界值 | 已覆盖：相反初值、异常恢复和无 mode；相反策略嵌套；当前 tracer 隔离；原有策略保持 |
| 正常传参场景 | 已覆盖：实际 tracer 的 thunkify 开关 |
| 异常传参场景 | 验证作用域内异常后的 tracer 标志恢复；未断言非法入参 |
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

    def test_active_tracer_flag_is_scoped_and_restored(self):
        mode = self._mode()
        mode.tracer.enable_thunkify = False
        with mode:
            with pt.maybe_enable_thunkify():
                self.assertIs(mode.tracer.enable_thunkify, True)
            self.assertIs(mode.tracer.enable_thunkify, False)

    def test_exception_restores_the_active_tracer_flag(self):
        mode = self._mode()
        mode.tracer.enable_thunkify = False
        with mode:
            with self.assertRaisesRegex(RuntimeError, "controlled"):
                with pt.maybe_enable_thunkify():
                    self.assertIs(mode.tracer.enable_thunkify, True)
                    raise RuntimeError("controlled")
            self.assertIs(mode.tracer.enable_thunkify, False)

    def test_without_proxy_mode_the_scope_is_a_noop(self):
        original = pt.get_proxy_mode()
        with pt.maybe_enable_thunkify():
            self.assertIs(pt.get_proxy_mode(), original)

    def test_opposite_nested_policy_restores_the_outer_thunkify_flag(self):
        mode = self._mode()
        mode.tracer.enable_thunkify = False
        with mode:
            with pt.maybe_enable_thunkify():
                self.assertIs(mode.tracer.enable_thunkify, True)
                with pt.maybe_disable_thunkify():
                    self.assertIs(mode.tracer.enable_thunkify, False)
                self.assertIs(mode.tracer.enable_thunkify, True)
        self.assertIs(mode.tracer.enable_thunkify, False)

    def test_only_the_current_tracer_policy_is_changed(self):
        outer, inner = self._mode(), self._mode()
        outer.tracer.enable_thunkify = False
        inner.tracer.enable_thunkify = False
        with outer:
            with inner:
                with pt.maybe_enable_thunkify():
                    self.assertIs(inner.tracer.enable_thunkify, True)
                    self.assertIs(outer.tracer.enable_thunkify, False)

    def test_already_selected_policy_is_preserved_after_scope_exit(self):
        mode = self._mode()
        mode.tracer.enable_thunkify = True
        with mode:
            with pt.maybe_enable_thunkify():
                self.assertIs(mode.tracer.enable_thunkify, True)
        self.assertIs(mode.tracer.enable_thunkify, True)


if __name__ == "__main__":
    run_tests()
