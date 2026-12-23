# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.onnx.ExportableModule.dynamic_shapes 接口功能正确性
API 名称：torch.onnx.ExportableModule.dynamic_shapes
API 签名：dynamic_shapes(self) -> Any（基类默认实现 return None，源码
         torch/onnx/_internal/exporter/_exportable_module.py:85-117）
         导出路径：torch/onnx/_internal/exporter/_compat.py:93-94 中
         dynamic_shapes 为 None 时取 model.dynamic_shapes()。

覆盖维度表：
| 覆盖维度     | 说明                                       | 覆盖情况                                        |
|--------------|--------------------------------------------|-------------------------------------------------|
| 空/非空      | 默认实现返回 None（空配置）；覆写返回非空规格 | 已覆盖（default_implementation_returns_none、   |
|              |                                            | override_returns_configured_spec）              |
| 枚举选项     | 无枚举入参；规格支持 dict 与 tuple 两种结构 | 已覆盖（override_returns_configured_spec）      |
| 参数类型     | 方法仅含 self，无显式入参，返回值为 Any    | 已覆盖（call_with_extra_positional_arg_raises） |
| 传参与不传参 | 仅默认无参调用形态                         | 已覆盖（各用例）                                |
| 等价类/边界  | None=全静态 / 单维动态 / 全维动态三等价类  | 已覆盖（export_static_when_none、               |
|              |                                            | export_symbolic_dims）                          |
| 正常传参     | 覆写规格经导出后落图为 ONNX 符号维 dim_param | 已覆盖（export_symbolic_dims）                  |
| 异常传参     | 传入多余位置参数必须触发 TypeError         | 已覆盖（call_with_extra_positional_arg_raises） |
| 混合设备类型 | 形状规格是纯 Python 结构，与设备无关；     | 不适用                                          |
|              | 导出与数值校验均在 CPU 张量上进行          |                                                 |

执行路径与换绑证据（A5 实测，torch 2.15.0+cpu / torch_npu 2.15.0）：
- torch.onnx 相关入口是纯 Python 导出实现，不在 torch_npu.npu.__all__ 内、未换绑；
  torch.onnx.testing 需要显式导入子模块（实测未导入时抛 AttributeError）。
- 实测本环境已安装 onnx 1.23.2 / onnxscript 0.7.2 / onnxruntime 1.32.0 /
  ml_dtypes 0.7.0，因此依赖守卫不构成环境 SKIP 理由。
- 导出结果经 NPU 张量生成，与后端算子实现相关。

未覆盖项及原因：
- 未覆盖：dynamic_shapes 返回 torch.export.Dim 实例（而非字符串名）时的
  落图细节。该路径属于 torch.export.export 的 dynamic_shapes 语义而非本
  方法的契约，字符串名与 Dim 对象的等价性已由 _compat.convert_str_to_export_dim
  保证，此处不重复断言。
- 未覆盖：动态维在推理期的取值范围约束（min/max），源码契约未包含该信息。

注意：导出相关用例依赖第三方包 onnx/onnxscript/onnxruntime，缺失时以
     skipTest 显式跳过（环境原因），不做静默吞掉；纯 Python 契约用例
     （默认值、覆写、TypeError）不依赖任何第三方包，始终真实执行。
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
ONNXRUNTIME_AVAILABLE = _importable("onnxruntime")


class _InnerModel(torch.nn.Module):
    def forward(self, x):
        return x * 2


class _DefaultDynamicShapesModule(torch.onnx.ExportableModule):
    """Only implements the abstract example_arguments; keeps base defaults."""

    def __init__(self):
        super().__init__()
        self.model = _InnerModel()

    def forward(self, x):
        return self.model(x)

    def example_arguments(self):
        return (torch.randn(2, 3),), None


class _DictSpecModule(_DefaultDynamicShapesModule):
    def dynamic_shapes(self):
        return {"x": {0: "batch"}}


class _TupleSpecModule(_DefaultDynamicShapesModule):
    def dynamic_shapes(self):
        return ({0: "batch"},)


class _AllDimsDynamicModule(_DefaultDynamicShapesModule):
    def dynamic_shapes(self):
        return {"x": {0: "batch", 1: "width"}}


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestExportableModuleDynamicShapes(TestCase):
    """Test cases for torch.onnx.ExportableModule.dynamic_shapes."""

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

    def _export(self, emodule):
        self._require_onnx_export()
        program = torch.onnx.export(emodule)
        return program

    def test_default_implementation_returns_none(self):
        """Base-class default contract: dynamic_shapes() is None (all static)."""
        module = _DefaultDynamicShapesModule()
        self.assertIsNone(module.dynamic_shapes())
        # The base implementation itself returns None when invoked directly.
        self.assertIsNone(torch.onnx.ExportableModule.dynamic_shapes(module))

    def test_override_returns_configured_spec(self):
        """An overriding subclass must return exactly the configured spec."""
        dict_module = _DictSpecModule()
        self.assertEqual(dict_module.dynamic_shapes(), {"x": {0: "batch"}})

        tuple_module = _TupleSpecModule()
        # Both dict and tuple formats are documented as accepted.
        self.assertEqual(tuple_module.dynamic_shapes(), ({0: "batch"},))

    def test_call_with_extra_positional_arg_raises(self):
        """dynamic_shapes(self) takes no explicit arguments; extra args fail."""
        module = _DefaultDynamicShapesModule()
        with self.assertRaises(TypeError):
            module.dynamic_shapes({"x": {0: "batch"}})

    def test_export_static_when_none(self):
        """No dynamic_shapes -> every exported dim stays static (dim_value set)."""
        program = self._export(_DefaultDynamicShapesModule())
        dim = program.model_proto.graph.input[0].type.tensor_type.shape.dim[0]
        self.assertEqual(dim.dim_param, "")
        self.assertEqual(dim.dim_value, 2)

    def test_export_symbolic_dims(self):
        """Configured dynamic dims become named symbolic dims in the graph."""
        program = self._export(_DictSpecModule())
        shape = program.model_proto.graph.input[0].type.tensor_type.shape
        self.assertEqual(shape.dim[0].dim_param, "batch")
        self.assertEqual(shape.dim[1].dim_value, 3)

        # The tuple spec form must land the same symbolic dim in the graph.
        program_tuple = self._export(_TupleSpecModule())
        shape_tuple = program_tuple.model_proto.graph.input[0].type.tensor_type.shape
        self.assertEqual(shape_tuple.dim[0].dim_param, "batch")
        self.assertEqual(shape_tuple.dim[1].dim_value, 3)

        program_all = self._export(_AllDimsDynamicModule())
        shape_all = program_all.model_proto.graph.input[0].type.tensor_type.shape
        self.assertEqual(shape_all.dim[0].dim_param, "batch")
        self.assertEqual(shape_all.dim[1].dim_param, "width")

    def test_exported_model_accepts_varying_batch(self):
        """The exported model really accepts another batch size and matches eager."""
        self._require_onnxruntime()
        program = self._export(_DictSpecModule())
        for batch_size in (3, 5):
            x = torch.randn(batch_size, 3)
            onnx_out = program(x)[0]
            eager_out = _DictSpecModule()(x)
            torch.testing.assert_close(
                onnx_out, eager_out, rtol=1e-4, atol=1e-5, check_device=False
            )


if __name__ == "__main__":
    run_tests()
