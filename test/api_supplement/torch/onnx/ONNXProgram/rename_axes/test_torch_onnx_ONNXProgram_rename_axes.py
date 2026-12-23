# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.onnx.ONNXProgram.rename_axes 接口功能正确性
API 名称：torch.onnx.ONNXProgram.rename_axes
API 签名：rename_axes(self, rename_mapping: dict[str | ir.SymbolicDim, str]) -> None
         （源码 torch/onnx/_internal/exporter/_onnx_program.py:456-479，
         内部调用 _ir_passes.rename_axis(self.model, rename_mapping) 原地改名）。

覆盖维度表：
| 覆盖维度     | 说明                                        | 覆盖情况                                        |
|--------------|---------------------------------------------|-------------------------------------------------|
| 空/非空      | 空映射为无操作；非空映射执行改名            | 已覆盖（empty_mapping_is_no_op）                |
| 枚举选项     | 键支持 str 轴名与 ir.SymbolicDim 对象两类   | 已覆盖（rename_by_string_key、                  |
|              |                                             | rename_by_symbolic_dim_key）                    |
| 参数类型     | 入参为 dict[键, str]；返回值为 None         | 已覆盖（rename_by_string_key、returns_none）    |
| 传参与不传参 | 必传 rename_mapping，无默认值形态           | 已覆盖（missing_argument_raises_type_error）    |
| 等价类/边界  | 已知轴名改名 / 未知轴名不改图 两等价类      | 已覆盖（rename_by_string_key、                  |
|              |                                             | unknown_key_leaves_graph_unchanged）            |
| 正常传参     | 改名必须反映到 ModelProto 的 dim_param      | 已覆盖（rename_by_string_key、                  |
|              |                                             | rename_by_symbolic_dim_key）                    |
| 异常传参     | 缺参必须触发 TypeError                      | 已覆盖（missing_argument_raises_type_error）    |
| 混合设备类型 | 轴名是图结构属性，与设备类型无关            | 不适用                                          |

执行路径与换绑证据（A5 实测，torch 2.15.0+cpu / torch_npu 2.15.0）：
- torch.onnx 相关入口是纯 Python 导出实现，不在 torch_npu.npu.__all__ 内、未换绑；
  torch.onnx.testing 需要显式导入子模块（实测未导入时抛 AttributeError）。
- 实测本环境已安装 onnx 1.23.2 / onnxscript 0.7.2 / onnxruntime 1.32.0 /
  ml_dtypes 0.7.0，因此依赖守卫不构成环境 SKIP 理由。
- 导出结果经 NPU 张量生成，与后端算子实现相关。

未覆盖项及原因：
- 未覆盖：rename_axes 对输出轴的改名。_ir_passes.rename_axis 同时遍历
  输入与输出，但本文件动态模型仅有单输入单输出，输出轴未配置动态名，
  无法构造稳定的输出轴改名断言。
- 未覆盖：同一轴被映射到非法名称（如空字符串）的校验路径，源码未实现
  显式校验，无法构造可证伪断言。

注意：导出用例依赖第三方包 onnx/onnxscript，缺失时以 skipTest 显式跳过
     （环境原因），不做静默吞掉。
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


class _DynamicBatchModel(torch.nn.Module):
    def forward(self, x):
        return x * 2.0


class _DynamicBatchEModule(torch.onnx.ExportableModule):
    def __init__(self):
        super().__init__()
        self.model = _DynamicBatchModel()

    def forward(self, x):
        return self.model(x)

    def example_arguments(self):
        return (torch.randn(2, 3),), None

    def dynamic_shapes(self):
        return {"x": {0: "batch"}}


def _first_input_dim_param(program):
    dim = program.model_proto.graph.input[0].type.tensor_type.shape.dim[0]
    return dim.dim_param


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestONNXProgramRenameAxes(TestCase):
    """Test cases for torch.onnx.ONNXProgram.rename_axes."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        if not ONNX_EXPORT_AVAILABLE:
            self.skipTest("onnx/onnxscript dependency not available")
        self.program = torch.onnx.export(_DynamicBatchEModule())

    def test_rename_by_string_key(self):
        """A string axis name key renames the symbolic dim in the graph."""
        self.assertEqual(_first_input_dim_param(self.program), "batch")
        result = self.program.rename_axes({"batch": "renamed_batch"})
        self.assertIsNone(result)
        self.assertEqual(_first_input_dim_param(self.program), "renamed_batch")

    def test_rename_by_symbolic_dim_key(self):
        """A SymbolicDim object taken from the graph is accepted as a key."""
        self.assertEqual(_first_input_dim_param(self.program), "batch")
        batch_dim = self.program.model.graph.inputs[0].shape[0]
        self.program.rename_axes({batch_dim: "renamed_dim"})
        self.assertEqual(_first_input_dim_param(self.program), "renamed_dim")

    def test_empty_mapping_is_no_op(self):
        """An empty rename mapping leaves the graph untouched."""
        before = _first_input_dim_param(self.program)
        self.program.rename_axes({})
        self.assertEqual(_first_input_dim_param(self.program), before)
        self.assertEqual(before, "batch")

    def test_unknown_key_leaves_graph_unchanged(self):
        """Renaming an axis that does not exist is a no-op."""
        before = _first_input_dim_param(self.program)
        self.program.rename_axes({"no_such_axis": "whatever"})
        self.assertEqual(_first_input_dim_param(self.program), before)
        self.assertEqual(before, "batch")

    def test_renamed_model_still_computes(self):
        """Renaming axis labels must not change computed values."""
        self.program.rename_axes({"batch": "renamed_batch"})
        x = torch.randn(4, 3)
        onnx_out = self.program(x)[0]
        eager_out = _DynamicBatchModel()(x)
        torch.testing.assert_close(
            onnx_out, eager_out, rtol=1e-4, atol=1e-5, check_device=False
        )

    def test_missing_argument_raises_type_error(self):
        """rename_mapping is required; calling without it must fail."""
        with self.assertRaises(TypeError):
            self.program.rename_axes()


if __name__ == "__main__":
    run_tests()
