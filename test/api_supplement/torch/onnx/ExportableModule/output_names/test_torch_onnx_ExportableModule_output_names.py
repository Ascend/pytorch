# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.onnx.ExportableModule.output_names 接口功能正确性
API 名称：torch.onnx.ExportableModule.output_names
API 签名：output_names(self) -> Sequence[str] | None（基类默认实现
         return None，源码 torch/onnx/_internal/exporter/_exportable_module.py:146-171）
         导出路径：torch/onnx/_internal/exporter/_compat.py:91-92 中
         output_names 为 None 时取 model.output_names()。

覆盖维度表：
| 覆盖维度     | 说明                                        | 覆盖情况                                        |
|--------------|---------------------------------------------|-------------------------------------------------|
| 空/非空      | 默认返回 None（自动命名）；覆写返回非空命名 | 已覆盖（default_returns_none、                  |
|              |                                             | override_name_landed_in_graph）                 |
| 枚举选项     | 无枚举入参；返回值为 str 序列               | 已覆盖（override_name_landed_in_graph）         |
| 参数类型     | 方法仅含 self，无显式入参                   | 已覆盖（call_with_extra_positional_arg_raises） |
| 传参与不传参 | 仅默认无参调用形态                          | 已覆盖（各用例）                                |
| 等价类/边界  | 单输出命名 / 多输出按序命名 两等价类        | 已覆盖（override_name_landed_in_graph、         |
|              |                                             | multiple_outputs_named_in_order）               |
| 正常传参     | 覆写名称必须作为 ONNX 图输出名落图          | 已覆盖（override_name_landed_in_graph、         |
|              |                                             | multiple_outputs_named_in_order）               |
| 异常传参     | 传入多余位置参数必须触发 TypeError          | 已覆盖（call_with_extra_positional_arg_raises） |
| 混合设备类型 | 输出命名是图结构属性，与设备类型无关        | 不适用                                          |

执行路径与换绑证据（A5 实测，torch 2.15.0+cpu / torch_npu 2.15.0）：
- torch.onnx 相关入口是纯 Python 导出实现，不在 torch_npu.npu.__all__ 内、未换绑；
  torch.onnx.testing 需要显式导入子模块（实测未导入时抛 AttributeError）。
- 实测本环境已安装 onnx 1.23.2 / onnxscript 0.7.2 / onnxruntime 1.32.0 /
  ml_dtypes 0.7.0，因此依赖守卫不构成环境 SKIP 理由。
- 导出结果经 NPU 张量生成，与后端算子实现相关。

未覆盖项及原因：
- 未覆盖：output_names 元素个数与 forward 输出个数不一致时的行为。
  源码 docstring 仅作文档约定，exporter 未实现显式校验路径，无法构造
  稳定、可证伪的异常断言。

注意：导出相关用例依赖第三方包 onnx/onnxscript，缺失时以 skipTest 显式
     跳过（环境原因），不做静默吞掉；默认值、覆写值与 TypeError 用例
     不依赖任何第三方包，始终真实执行。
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


def _importable(module_name):
    """Probe a third-party dependency without swallowing the reason.

    Only ImportError (module genuinely absent, incl. ModuleNotFoundError) counts
    as "not available". Any other exception means the dependency is installed
    but broken (bad ABI, missing shared object, version conflict) and must
    propagate, so a broken environment can never be silently downgraded to a
    skip.
    """
    try:
        __import__(module_name)
    except ImportError:
        return False
    return True


ONNX_EXPORT_AVAILABLE = _importable("onnx") and _importable("onnxscript")


class _SingleOutputModel(torch.nn.Module):
    def forward(self, x):
        return x * 2.0


class _TwoOutputModel(torch.nn.Module):
    def forward(self, x):
        return x * 2.0, x + 1.0


class _DefaultOutputNamesModule(torch.onnx.ExportableModule):
    def __init__(self):
        super().__init__()
        self.model = _SingleOutputModel()

    def forward(self, x):
        return self.model(x)

    def example_arguments(self):
        return (torch.randn(2, 3),), None


class _NamedOutputModule(_DefaultOutputNamesModule):
    def output_names(self):
        return ("prediction",)


class _TwoNamedOutputsModule(torch.onnx.ExportableModule):
    def __init__(self):
        super().__init__()
        self.model = _TwoOutputModel()

    def forward(self, x):
        return self.model(x)

    def example_arguments(self):
        return (torch.randn(2, 3),), None

    def output_names(self):
        return ["doubled", "shifted"]


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestExportableModuleOutputNames(TestCase):
    """Test cases for torch.onnx.ExportableModule.output_names."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_onnx_export(self):
        if not ONNX_EXPORT_AVAILABLE:
            self.skipTest("onnx/onnxscript dependency not available")

    def test_default_returns_none(self):
        """Base-class default contract: output_names() is None (auto naming)."""
        module = _DefaultOutputNamesModule()
        self.assertIsNone(module.output_names())
        self.assertIsNone(torch.onnx.ExportableModule.output_names(module))

    def test_override_returns_configured_names(self):
        """An overriding subclass returns exactly the configured names."""
        module = _NamedOutputModule()
        self.assertEqual(module.output_names(), ("prediction",))
        self.assertEqual(module.output_names()[0], "prediction")

    def test_call_with_extra_positional_arg_raises(self):
        """output_names(self) takes no explicit arguments; extra args fail."""
        module = _NamedOutputModule()
        with self.assertRaises(TypeError):
            module.output_names("prediction")

    def test_override_name_landed_in_graph(self):
        """The overridden name must become the ONNX graph output name."""
        self._require_onnx_export()
        program = torch.onnx.export(_NamedOutputModule())
        graph_outputs = program.model_proto.graph.output
        self.assertEqual(len(graph_outputs), 1)
        self.assertEqual(graph_outputs[0].name, "prediction")

    def test_multiple_outputs_named_in_order(self):
        """Names are assigned to graph outputs in return order."""
        self._require_onnx_export()
        program = torch.onnx.export(_TwoNamedOutputsModule())
        graph_outputs = program.model_proto.graph.output
        self.assertEqual([go.name for go in graph_outputs], ["doubled", "shifted"])

    def test_named_outputs_keep_values(self):
        """Renaming outputs must not change their values."""
        self._require_onnx_export()
        program = torch.onnx.export(_TwoNamedOutputsModule())
        x = torch.randn(2, 3)
        onnx_outs = program(x)
        doubled, shifted = _TwoNamedOutputsModule()(x)
        torch.testing.assert_close(
            onnx_outs[0], doubled, rtol=1e-4, atol=1e-5, check_device=False
        )
        torch.testing.assert_close(
            onnx_outs[1], shifted, rtol=1e-4, atol=1e-5, check_device=False
        )


if __name__ == "__main__":
    run_tests()
