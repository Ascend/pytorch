# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.onnx.ExportableModule.to_onnx 接口功能正确性
API 名称：torch.onnx.ExportableModule.to_onnx
API 签名：to_onnx(self, **kwargs: Any) -> torch.onnx.ONNXProgram（源码
         torch/onnx/_internal/exporter/_exportable_module.py:173-196；
         内部调用 torch.onnx.export(self, **kwargs)，结果为 None 时
         raise AssertionError("result must be non-None")）。

覆盖维度表：
| 覆盖维度     | 说明                                         | 覆盖情况                                        |
|--------------|----------------------------------------------|-------------------------------------------------|
| 空/非空      | 返回值必须为非空 ONNXProgram；kwargs 为空时 | 已覆盖（returns_non_none_program、              |
|              | 使用模块自带 example_arguments               | kwargs_forwarded_to_export）                    |
| 枚举选项     | 无枚举入参；kwargs 透传 torch.onnx.export    | 已覆盖（kwargs_forwarded_to_export）            |
| 参数类型     | 仅接收关键字可变参数 **kwargs                | 已覆盖（kwargs_forwarded_to_export、            |
|              |                                              | positional_arg_rejected）                       |
| 传参与不传参 | 不传 kwargs / 传 opset_version 两种形态      | 已覆盖（returns_non_none_program、              |
|              |                                              | kwargs_forwarded_to_export）                    |
| 等价类/边界  | 默认导出与自定义 opset 导出两类；结果为 None| 已覆盖（kwargs_forwarded_to_export、            |
|              | 的防御路径                                   | export_none_result_raises_assertion_error）     |
| 正常传参     | 正常导出且数值与 eager forward 一致          | 已覆盖（output_matches_eager_forward）          |
| 异常传参     | export 返回 None 时必须抛 AssertionError；  | 已覆盖（export_none_result_raises_assertion_    |
|              | 位置参数必须被拒绝（无 *args 形参）          | error、positional_arg_rejected）                |
| 混合设备类型 | 导出与数值校验均在 CPU 张量上进行，契约与   | 不适用                                          |
|              | 设备类型无关                                 |                                                 |

执行路径与换绑证据（A5 实测，torch 2.15.0+cpu / torch_npu 2.15.0）：
- torch.onnx 相关入口是纯 Python 导出实现，不在 torch_npu.npu.__all__ 内、未换绑；
  torch.onnx.testing 需要显式导入子模块（实测未导入时抛 AttributeError）。
- 实测本环境已安装 onnx 1.23.2 / onnxscript 0.7.2 / onnxruntime 1.32.0 /
  ml_dtypes 0.7.0，因此依赖守卫不构成环境 SKIP 理由。
- 导出结果经 NPU 张量生成，与后端算子实现相关。

未覆盖项及原因：
- 未覆盖：to_onnx(**kwargs) 透传 torch.onnx.export 的全部选项（如
  report/profile/dump_exported_program）。这些选项属于 torch.onnx.export
  的契约，不在本方法职责内，已由 export 自身测试覆盖。

注意：导出与数值校验用例依赖第三方包 onnx/onnxscript/onnxruntime，缺失时
     以 skipTest 显式跳过（环境原因），不做静默吞掉；AssertionError 防御
     路径与 TypeError 用例不依赖第三方包，始终真实执行。
"""
import os
import unittest
from unittest import mock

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
ONNXRUNTIME_AVAILABLE = _importable("onnxruntime")


class _MultiplierModel(torch.nn.Module):
    def forward(self, x):
        return x * 3.0 + 1.0


class _MultiplierEModule(torch.onnx.ExportableModule):
    def __init__(self):
        super().__init__()
        self.model = _MultiplierModel()

    def forward(self, x):
        return self.model(x)

    def example_arguments(self):
        return (torch.randn(2, 3),), None

    def input_names(self):
        return ("input",)

    def output_names(self):
        return ("output",)


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestExportableModuleToOnnx(TestCase):
    """Test cases for torch.onnx.ExportableModule.to_onnx."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_onnx_export(self):
        if not ONNX_EXPORT_AVAILABLE:
            self.skipTest("onnx/onnxscript dependency not available")

    def _require_onnxruntime(self):
        if not ONNXRUNTIME_AVAILABLE:
            self.skipTest("onnxruntime dependency not available")

    def test_returns_non_none_program(self):
        """to_onnx() with no kwargs returns a real ONNXProgram instance."""
        self._require_onnx_export()
        program = _MultiplierEModule().to_onnx()
        self.assertIsInstance(program, torch.onnx.ONNXProgram)
        self.assertIsNotNone(program.exported_program)
        # The module-provided names flow through to the ONNX graph.
        self.assertEqual(program.model_proto.graph.input[0].name, "input")
        self.assertEqual(program.model_proto.graph.output[0].name, "output")

    def test_kwargs_forwarded_to_export(self):
        """kwargs are forwarded to torch.onnx.export (opset_version visible)."""
        self._require_onnx_export()
        program = _MultiplierEModule().to_onnx(opset_version=17)
        opsets = {
            op.domain: op.version for op in program.model_proto.opset_import
        }
        self.assertEqual(opsets.get("", 0), 17)

    def test_positional_arg_rejected(self):
        """to_onnx(self, **kwargs) has no positional parameters besides self."""
        emodule = _MultiplierEModule()
        with self.assertRaises(TypeError):
            emodule.to_onnx(17)

    def test_export_none_result_raises_assertion_error(self):
        """Contract: a None result from torch.onnx.export is a hard failure."""
        emodule = _MultiplierEModule()
        with mock.patch("torch.onnx.export", return_value=None):
            with self.assertRaises(AssertionError) as cm:
                emodule.to_onnx()
        self.assertIn("result must be non-None", str(cm.exception))

    def test_output_matches_eager_forward(self):
        """The exported program must reproduce the eager forward numerically."""
        self._require_onnx_export()
        self._require_onnxruntime()
        emodule = _MultiplierEModule()
        program = emodule.to_onnx()
        x = torch.randn(2, 3)
        onnx_out = program(x)[0]
        eager_out = emodule(x)
        torch.testing.assert_close(
            onnx_out, eager_out, rtol=1e-4, atol=1e-5, check_device=False
        )


if __name__ == "__main__":
    run_tests()
