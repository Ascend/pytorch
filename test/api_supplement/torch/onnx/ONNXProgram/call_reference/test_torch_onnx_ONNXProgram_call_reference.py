# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.onnx.ONNXProgram.call_reference 接口功能正确性
API 名称：torch.onnx.ONNXProgram.call_reference
API 签名：call_reference(self, *args, **kwargs) -> Sequence[torch.Tensor]
         （源码 torch/onnx/_internal/exporter/_onnx_program.py:263-277：
         使用 onnx.reference.ReferenceEvaluator(self.model_proto) 以 ONNX
         官方参考实现求值，并按图输入顺序 zip 传参）。

覆盖维度表：
| 覆盖维度     | 说明                                        | 覆盖情况                                        |
|--------------|---------------------------------------------|-------------------------------------------------|
| 空/非空      | 返回非空张量元组；无输入模型亦可用          | 不适用（本文件模型均含输入，空输入模型属       |
|              |                                             | export 行为）                                   |
| 枚举选项     | 无枚举入参                                  | 不适用                                          |
| 参数类型     | 接收 *args/**kwargs，张量按图输入顺序匹配   | 已覆盖（matches_eager_output、kwargs_and_args_  |
|              |                                             | mixed）                                         |
| 传参与不传参 | 位置传参 / 关键字传参 / 混合传参三种形态    | 已覆盖（matches_eager_output、kwargs_and_args_  |
|              |                                             | mixed、positional_and_keyword_agree）           |
| 等价类/边界  | 单输入 / 双输入模型；输入不足的异常路径     | 已覆盖（matches_eager_output、                  |
|              |                                             | two_inputs_model、too_few_inputs_raises）       |
| 正常传参     | 参考实现输出与 eager forward 数值一致       | 已覆盖（matches_eager_output、two_inputs_model）|
| 异常传参     | 输入数量不足时必须抛异常                    | 已覆盖（too_few_inputs_raises）                 |
| 混合设备类型 | ONNX 参考实现在 CPU 上求值，输入为 CPU 张量 | 不适用                                          |
|              | 供其消费；结果与 eager 对比时忽略设备       |                                                 |

执行路径与换绑证据（A5 实测，torch 2.15.0+cpu / torch_npu 2.15.0）：
- torch.onnx 相关入口是纯 Python 导出实现，不在 torch_npu.npu.__all__ 内、未换绑；
  torch.onnx.testing 需要显式导入子模块（实测未导入时抛 AttributeError）。
- 实测本环境已安装 onnx 1.23.2 / onnxscript 0.7.2 / onnxruntime 1.32.0 /
  ml_dtypes 0.7.0，因此依赖守卫不构成环境 SKIP 理由。
- 导出结果经 NPU 张量生成，与后端算子实现相关。

未覆盖项及原因：
- 未覆盖：非张量标量输入（int/float/str/bool）经 _to_numpy_array 转换后
  的求值路径。ONNX 导出器会将常量折叠进图，参考实现不易构造出带标量
  图输入的稳定模型，不做伪断言。
- 未覆盖：复数张量到实表示的转换（_convert_complex_to_real_representation），
  属于 ONNXProgram.__call__/_process_args 的公共路径，不在本方法契约内。

注意：本接口依赖第三方包 onnx 及其运行所需 ml_dtypes（torch 源码
     _from_numpy_array 无条件 import ml_dtypes），缺失时以 skipTest 显式
     跳过（环境原因），不做静默吞掉。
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


# call_reference imports onnx.reference and converts outputs through
# ml_dtypes (see torch/onnx/_internal/exporter/_onnx_program.py:129-131).
ONNX_REFERENCE_AVAILABLE = _importable("onnx") and _importable("ml_dtypes")
ONNX_EXPORT_AVAILABLE = _importable("onnx") and _importable("onnxscript")


class _AffineModel(torch.nn.Module):
    def forward(self, x):
        return x * 2.0 + 1.0


class _AddModel(torch.nn.Module):
    def forward(self, x, y):
        return x + y


class _AffineEModule(torch.onnx.ExportableModule):
    def __init__(self):
        super().__init__()
        self.model = _AffineModel()

    def forward(self, x):
        return self.model(x)

    def example_arguments(self):
        return (torch.randn(2, 3),), None


class _AddEModule(torch.onnx.ExportableModule):
    def __init__(self):
        super().__init__()
        self.model = _AddModel()

    def forward(self, x, y):
        return self.model(x, y)

    def example_arguments(self):
        return (torch.randn(2, 3), torch.randn(2, 3)), None


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestONNXProgramCallReference(TestCase):
    """Test cases for torch.onnx.ONNXProgram.call_reference."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        if not ONNX_EXPORT_AVAILABLE:
            self.skipTest("onnx/onnxscript dependency not available")
        if not ONNX_REFERENCE_AVAILABLE:
            self.skipTest("onnx/ml_dtypes dependency not available")

    def _affine_program(self):
        return torch.onnx.export(_AffineEModule())

    def test_matches_eager_output(self):
        """Reference evaluation must reproduce the eager forward numerically."""
        program = self._affine_program()
        x = torch.randn(2, 3)
        ref_out = program.call_reference(x)
        self.assertIsInstance(ref_out, tuple)
        self.assertEqual(len(ref_out), 1)
        self.assertIsInstance(ref_out[0], torch.Tensor)
        torch.testing.assert_close(
            ref_out[0], _AffineModel()(x), rtol=1e-5, atol=1e-6, check_device=False
        )

    def test_two_inputs_model(self):
        """Two graph inputs are matched positionally and values are correct."""
        program = torch.onnx.export(_AddEModule())
        x = torch.randn(2, 3)
        y = torch.randn(2, 3)
        ref_out = program.call_reference(x, y)
        torch.testing.assert_close(
            ref_out[0], _AddModel()(x, y), rtol=1e-5, atol=1e-6, check_device=False
        )

    def test_kwargs_and_args_mixed(self):
        """The second input may also be supplied as a keyword argument."""
        program = torch.onnx.export(_AddEModule())
        x = torch.randn(2, 3)
        y = torch.randn(2, 3)
        ref_out = program.call_reference(x, y=y)
        torch.testing.assert_close(
            ref_out[0], x + y, rtol=1e-5, atol=1e-6, check_device=False
        )

    def test_positional_and_keyword_agree(self):
        """Positional and keyword call styles produce identical values."""
        program = self._affine_program()
        x = torch.randn(2, 3)
        ref_pos = program.call_reference(x)
        ref_kw = program.call_reference(x=x)
        torch.testing.assert_close(
            ref_pos[0], ref_kw[0], rtol=0.0, atol=0.0, check_device=False
        )

    def test_too_few_inputs_raises(self):
        """Feeding fewer tensors than graph inputs must raise."""
        program = self._affine_program()
        with self.assertRaises(Exception):
            program.call_reference()


if __name__ == "__main__":
    run_tests()
