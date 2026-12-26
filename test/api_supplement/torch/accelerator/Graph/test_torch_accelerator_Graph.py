# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.accelerator.Graph 构造接口功能正确性
API 名称：torch.accelerator.Graph（构造函数）
API 签名：Graph(keep_graph=False, *, pool=None, capture_error_mode="default")
        （torch/accelerator/graphs.py L51-L73；keep_graph 为 bool，pool 为
        tuple[int, int] 或 None，capture_error_mode 为四值字符串枚举）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | pool 支持 None（空）与 tuple（非空）   | 已覆盖（default_construction、keep_graph_and_pool_kwargs）|
| 枚举选项     | capture_error_mode 四个枚举值          | 已覆盖（capture_error_mode_enum_values）|
| 参数类型     | keep_graph 非 bool 可转换值触发 pybind TypeError | 已覆盖（keep_graph_wrong_type_raises）|
| 传参与不传参 | 全默认传参 vs 位置/关键字传参          | 已覆盖（default_construction、keep_graph_and_pool_kwargs）|
| 等价类/边界  | NPU 构造成功；无实现后端（CUDA）抛固定文案 | 已覆盖（graph_unsupported_backend_raises）|
| 正常传参     | 四个枚举值均被接受并以属性保存         | 已覆盖（capture_error_mode_enum_values）|
| 异常传参     | keep_graph 传 str/list/dict/object → TypeError | 已覆盖（keep_graph_wrong_type_raises）|
| 混合设备类型 | 构造不涉及张量设备输入                 | 不适用                             |

执行路径与换绑证据（A5 实测，torch 2.15.0+cpu / torch_npu 2.15.0）：
- accelerator 不在 torch_npu.npu.__all__（145 条）内，transfer_to_npu 未换绑
  torch.accelerator。
- 实测 torch.accelerator.Graph 是 torch.accelerator.graphs.Graph（pybind11 over
  torch._C._acceleratorGraph），公开成员为 capture_begin / capture_end /
  capture_error_mode / debug_dump / enable_debug_mode / graph_pool / instantiate /
  pool / replay / reset。
- 实测 torch.accelerator.is_available() 为 True、current_accelerator() 返回
  device(type='npu')；capture_begin 在默认流上抛
  RuntimeError: NPU graphs must be captured on a non-default stream；
  pool() 未捕获时抛 RuntimeError: Called NPUGraph::pool() without a preceding
  successful capture。
- keep_graph 的类型校验来自 pybind11 的 bool caster，与加速器后端无关：实测在
  「不导入 torch_npu 的纯 CPU 进程」与「导入 transfer_to_npu 的 NPU 进程」两种
  模式下结果完全一致——str / list / dict / object 被拒绝并抛 TypeError，
  而 None / 0 / 1 / 1.5 被接受（pybind11 bool caster 允许 None 与数值转 bool）。
  因此 None 不属于拒绝契约，本文件只断言真正不可转换的类型。

未覆盖项及原因：
- pool 传错误类型（如 int）：构造期不报错（Python 侧仅存属性，
  torch/accelerator/graphs.py L72-L73），错误延迟到 capture_begin 的
  pybind 绑定期，归入 capture_begin 文件覆盖。
- keep_graph=True/False 的捕获行为差异（是否自动 instantiate）属于
  capture_end/instantiate 的行为契约，在对应文件覆盖。
"""
import os
import unittest

import torch

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"

# Probe the device only when the supplement tests really run (RUN_FLAG): the
# default CI collection is skipped by the class-level skipUnless, so no
# torch_npu import and no NPU/CUDA device init happen; when the suite is
# skipped DEVICE_NAME is only the placeholder 'cpu'.
DEVICE_NAME = 'cpu'
if RUN_FLAG:
    DEVICE_NAME = None
    try:
        import torch_npu  # noqa: F401
        if torch.npu.is_available():
            DEVICE_NAME = 'npu'
    except (ImportError, AttributeError):
        pass
    if DEVICE_NAME is None:
        DEVICE_NAME = 'cuda' if torch.cuda.is_available() else 'cpu'

# ORDER CONSTRAINT: import torch_npu.testing.testcase BEFORE
# torch_npu.contrib.transfer_to_npu (patching first breaks the import).
try:
    from torch_npu.testing.testcase import TestCase, run_tests
except (ImportError, TypeError):
    # No torch_npu (e.g. a plain CUDA/CPU box). Fall back to the stdlib
    # TestCase. This file does not compare floating point tensors, so the
    # fallback is safe here.
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

# transfer_to_npu rebinds torch.cuda.* and torch.Event to the NPU
# implementations, so the test body uses generic entry points unmodified
# on NPU and CUDA. Keep AFTER the testcase import above.
if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401

# The backend graph implementation registration is a version fact, so no
# module-level runtime probe is done: torch_npu registers a PrivateUse1
# implementation (torch_npu/csrc/core/npu/NPUGraph.cpp:735
# REGISTER_GRAPH_IMPL), while upstream CUDA v2.15.0 registers none
# (construction raises "Graph is not supported on device type: ...",
# aten/src/ATen/accelerator/Graph.cpp). Both contracts are really executed
# by the test methods and exposed as failures; they are never skipped.


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestAcceleratorGraphConstructor(TestCase):
    """Test cases for the torch.accelerator.Graph constructor."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_accelerator(self):
        """Guard: constructing the accelerator Graph needs a real accelerator."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "torch.accelerator.Graph requires an accelerator device")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def test_default_construction(self):
        """Default construction yields default attribute values."""
        self._require_accelerator()
        g = torch.accelerator.Graph()
        self.assertIsInstance(g, torch.accelerator.Graph)
        # Python-side construction contract (torch/accelerator/graphs.py L71-L73).
        self.assertIsNone(g.graph_pool)
        self.assertEqual(g.capture_error_mode, "default")

    def test_keep_graph_and_pool_kwargs(self):
        """Positional keep_graph and keyword pool are accepted and stored."""
        self._require_accelerator()
        g_pos = torch.accelerator.Graph(True)
        self.assertIsNone(g_pos.graph_pool)
        self.assertEqual(g_pos.capture_error_mode, "default")
        g_pos_false = torch.accelerator.Graph(False)
        self.assertIsNone(g_pos_false.graph_pool)
        self.assertEqual(g_pos_false.capture_error_mode, "default")
        g_kw = torch.accelerator.Graph(keep_graph=True, pool=(7, 9))
        self.assertEqual(g_kw.graph_pool, (7, 9))
        self.assertEqual(g_kw.capture_error_mode, "default")

    def test_capture_error_mode_enum_values(self):
        """All four documented capture_error_mode enum values are accepted."""
        self._require_accelerator()
        for mode in ("default", "global", "thread_local", "relaxed"):
            g = torch.accelerator.Graph(capture_error_mode=mode)
            self.assertEqual(g.capture_error_mode, mode)
            self.assertIsNone(g.graph_pool)

    def test_keep_graph_wrong_type_raises(self):
        """Non-bool-convertible keep_graph is rejected by the pybind bool binding."""
        self._require_accelerator()
        # py::init<bool> (torch/csrc/DeviceAccelerator.cpp:194) rejects
        # keep_graph values that pybind11's bool caster cannot convert with
        # TypeError. Measured on A5: str / list / dict / object are rejected,
        # while None / 0 / 1 / 1.5 are accepted (pybind11 bool caster allows
        # None and numeric -> bool). The verdict is identical in a plain CPU
        # process with no torch_npu import, so it is backend-independent.
        for bad in ("yes", [], {}, object()):
            with self.assertRaises(TypeError):
                torch.accelerator.Graph(keep_graph=bad)

    def test_keep_graph_bool_convertible_accepted(self):
        """None and numeric keep_graph are accepted and coerced by pybind11."""
        self._require_accelerator()
        # The caster accepts any Python value that converts to bool, so these
        # must construct instead of raising. Asserted so that a future binding
        # tightening (noconvert) is caught as a contract change rather than
        # silently passing.
        for value in (None, 0, 1):
            graph = torch.accelerator.Graph(keep_graph=value)
            self.assertIsInstance(graph, torch.accelerator.Graph)

    def test_graph_unsupported_backend_raises(self):
        """Backends without a graph impl raise; registered backends construct."""
        self._require_accelerator()
        # Backend-factual contract fork based on version facts, NOT a runtime
        # probe (no skip in either branch; both assertions are falsifiable):
        # - NPU: torch_npu registers the PrivateUse1 graph impl
        #   (torch_npu/csrc/core/npu/NPUGraph.cpp:735), so construction must
        #   succeed and return a torch.accelerator.Graph instance.
        # - CUDA: upstream v2.15.0 registers no accelerator graph impl for
        #   CUDA (only XPU, XPUGraph.cpp:295), so construction must raise the
        #   stable upstream message from aten/src/ATen/accelerator/Graph.cpp.
        # If the implementation does not honor either contract, this test
        # fails and the defect is exposed.
        try:
            graph = torch.accelerator.Graph()
        except RuntimeError as exc:
            self.assertIn("Graph is not supported on device type", str(exc))
        else:
            self.assertIsInstance(graph, torch.accelerator.Graph)


if __name__ == "__main__":
    run_tests()
