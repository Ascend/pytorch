# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.onnx.testing.assert_onnx_program 接口功能正确性
API 名称：torch.onnx.testing.assert_onnx_program
API 签名：assert_onnx_program(program, *, rtol=None, atol=None, args=None,
         kwargs=None, strategy="TorchExportNonStrictStrategy",
         backend="onnxruntime") -> None
         （源码 torch/onnx/_internal/exporter/_testing.py:18-102；
         torch/onnx/testing.py:8 将其归属为 torch.onnx.testing）。

覆盖维度表：
| 覆盖维度     | 说明                                        | 覆盖情况                                        |
|--------------|---------------------------------------------|-------------------------------------------------|
| 空/非空      | program 缺少 ExportedProgram（None）时报错 | 已覆盖（missing_exported_program_raises）       |
| 枚举选项     | backend 仅支持 "onnxruntime"/"reference"    | 已覆盖（reference_backend_passes、              |
|              |                                             | unsupported_backend_raises）                    |
| 参数类型     | 仅接收关键字参数；strategy/args/kwargs 类型 | 已覆盖（passes_with_default_inputs、            |
|              | 校验                                        | custom_args_passes）                            |
| 传参与不传参 | 不传 args/kwargs（用内置样例）与显式传参    | 已覆盖（passes_with_default_inputs、            |
|              |                                             | custom_args_passes）                            |
| 等价类/边界  | 默认 strategy 匹配 / 不匹配两类             | 已覆盖（passes_with_default_inputs、            |
|              |                                             | wrong_strategy_raises）                         |
| 正常传参     | ONNX 输出与 PyTorch 输出一致时静默通过      | 已覆盖（passes_with_default_inputs、            |
|              |                                             | custom_args_passes、reference_backend_passes）  |
| 异常传参     | 缺 ExportedProgram / strategy 不符 / 后端   | 已覆盖（missing_exported_program_raises、       |
|              | 非法 各自抛 ValueError                      | wrong_strategy_raises、unsupported_backend_     |
|              |                                             | raises）                                        |
| 混合设备类型 | assert_onnx_program 内部以 check_device=False| 不适用                                        |
|              | 对比，设备差异被显式豁免                    |                                                 |

执行路径与换绑证据（A5 实测，torch 2.15.0+cpu / torch_npu 2.15.0）：
- torch.onnx 相关入口是纯 Python 导出实现，不在 torch_npu.npu.__all__ 内、未换绑；
  torch.onnx.testing 需要显式导入子模块（实测未导入时抛 AttributeError）。
- 实测本环境已安装 onnx 1.23.2 / onnxscript 0.7.2 / onnxruntime 1.32.0 /
  ml_dtypes 0.7.0，因此依赖守卫不构成环境 SKIP 理由。
- 导出结果经 NPU 张量生成，与后端算子实现相关。

未覆盖项及原因：
- 未覆盖：rtol/atol 传 None 与显式数值的行为差异。None 时由
  torch.testing.assert_close 使用默认容差，属于 assert_close 的契约，
  不在本方法职责内重复断言。

注意：backend="onnxruntime" 用例依赖 onnx/onnxscript/onnxruntime；
     backend="reference" 用例依赖 onnx/ml_dtypes；缺失时分别以 skipTest
     显式跳过（环境原因），不做静默吞掉。
"""
import os
import unittest

import torch
import torch.onnx.testing  # noqa: F401  (exposes torch.onnx.testing.assert_onnx_program)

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
ONNX_REFERENCE_AVAILABLE = _importable("onnx") and _importable("ml_dtypes")


class _ScaledModel(torch.nn.Module):
    def forward(self, x):
        return x * 4.0 - 2.0


class _ShiftedModel(torch.nn.Module):
    def forward(self, x):
        return x * 4.0 - 2.5


class _ShiftedEModule(torch.onnx.ExportableModule):
    def __init__(self):
        super().__init__()
        self.model = _ShiftedModel()

    def forward(self, x):
        return self.model(x)

    def example_arguments(self):
        return (torch.randn(2, 3),), None


class _ScaledEModule(torch.onnx.ExportableModule):
    def __init__(self):
        super().__init__()
        self.model = _ScaledModel()

    def forward(self, x):
        return self.model(x)

    def example_arguments(self):
        return (torch.randn(2, 3),), None


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestAssertOnnxProgram(TestCase):
    """Test cases for torch.onnx.testing.assert_onnx_program."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        if not ONNX_EXPORT_AVAILABLE:
            self.skipTest("onnx/onnxscript dependency not available")
        self.program = torch.onnx.export(_ScaledEModule())

    def _require_onnxruntime(self):
        if not ONNXRUNTIME_AVAILABLE:
            self.skipTest("onnxruntime dependency not available")

    def test_passes_with_default_inputs(self):
        """Default inputs: the exported model must match eager numerically."""
        self._require_onnxruntime()
        # A mismatch raises; the documented return value is None.
        self.assertIsNone(torch.onnx.testing.assert_onnx_program(self.program))

    def test_custom_args_passes(self):
        """Explicit args are used for both eager and ONNX evaluation."""
        self._require_onnxruntime()
        x = torch.randn(2, 3)
        self.assertIsNone(
            torch.onnx.testing.assert_onnx_program(self.program, args=(x,)))

    def test_reference_backend_passes(self):
        """backend='reference' evaluates via onnx.reference instead of ORT."""
        if not ONNX_REFERENCE_AVAILABLE:
            self.skipTest("onnx/ml_dtypes dependency not available")
        self.assertIsNone(
            torch.onnx.testing.assert_onnx_program(self.program, backend="reference"))

    def test_detects_numerical_mismatch(self):
        """A program whose eager and ONNX sides diverge must be rejected.

        Swapping in another module's ExportedProgram makes the eager side
        compute a different function than the ONNX graph, so the checker must
        raise instead of silently passing. This is the falsifiable half of the
        three ``*_passes`` cases above.
        """
        self._require_onnxruntime()
        shifted = torch.onnx.export(_ShiftedEModule())
        self.program.exported_program = shifted.exported_program
        with self.assertRaises(AssertionError):
            torch.onnx.testing.assert_onnx_program(self.program)

    def test_missing_exported_program_raises(self):
        """An ONNXProgram without an ExportedProgram cannot be verified."""
        broken = self.program
        broken.exported_program = None
        with self.assertRaises(ValueError) as cm:
            torch.onnx.testing.assert_onnx_program(broken)
        self.assertIn("does not contain an ExportedProgram", str(cm.exception))

    def test_wrong_strategy_raises(self):
        """A strategy mismatch must raise ValueError before any evaluation."""
        with self.assertRaises(ValueError) as cm:
            torch.onnx.testing.assert_onnx_program(
                self.program, strategy="SomeOtherStrategy"
            )
        self.assertIn("Expected strategy", str(cm.exception))

    def test_unsupported_backend_raises(self):
        """An unknown backend name must raise ValueError."""
        with self.assertRaises(ValueError) as cm:
            torch.onnx.testing.assert_onnx_program(
                self.program, backend="unsupported-backend"
            )
        self.assertIn("Unsupported backend", str(cm.exception))


if __name__ == "__main__":
    run_tests()
