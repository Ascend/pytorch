# -*- coding: utf-8 -*-
"""
测试目的：验证加载后的预编译句柄的调用约定和上下文行为。
API 名称：torch.compiler.precompile.PrecompiledRunnable
API 签名：PrecompiledRunnable()

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 不适用：类的构造入口无参数，调用参数由捕获的函数定义 |
| 枚举选项 | 不适用：句柄无枚举入参；加载的产物覆盖 eager 和 inductor |
| 参数类型 | 已覆盖：张量、模块、字典输入及复合输出 |
| 传参与不传参 | 已覆盖：位置调用、缺少必需参数、不支持关键字调用 |
| 等价类/边界值 | 已覆盖：重复调用时的内容、形状和 dtype 变化 |
| 正常传参场景 | 已覆盖：上下文句柄、运行时权重和复合输出 |
| 异常传参场景 | 已覆盖：形状、dtype、设备、步幅和位置参数个数不匹配 |
| 混合设备类型 | 不适用：调用需要张量与捕获时的设备一致 |

直接调用捕获及加载入口。Inductor 用例验证预编译产物，其他用例验证句柄的
调用约定和生命周期。以同设备上的未捕获函数结果为对照。
MakeFxTracer 产物按捕获时的位置参数、形状、类型和设备校验输入。
"""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import torch
from packaging.version import Version
from torch.compiler import precompile

TORCH_GE_216 = Version(torch.__version__).release >= (2, 16)
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"
SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
DEVICE_NAME = "cpu"
if RUN_FLAG:
    try:
        import torch_npu  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name != "torch_npu":
            raise
    else:
        if torch.npu.is_available():
            DEVICE_NAME = "npu"
    if DEVICE_NAME == "cpu" and torch.cuda.is_available():
        DEVICE_NAME = "cuda"

NPU_GE_216 = DEVICE_NAME == "npu" and TORCH_GE_216

if DEVICE_NAME == "npu":
    from torch_npu.testing.testcase import TestCase, run_tests
else:
    from unittest import TestCase

    run_tests = unittest.main


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestPrecompiledRunnable(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        directory = TemporaryDirectory(prefix="precompile-runnable-")
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.artifact = root / "artifact.py"
        self.cache = root / "artifact.cache"

    def _value(self):
        return torch.arange(6, dtype=torch.float32, device=self.device_name).reshape(2, 3) / 5

    @staticmethod
    def _transform(value):
        return value.sin() + value.square()

    def _load(self, fn, *args, backend="eager", **kwargs):
        if backend == "inductor" and DEVICE_NAME == "npu":
            if TORCH_GE_216:
                kwargs["options"] = {"npu_backend": "triton_experimental"}
            else:
                self.enterContext(mock.patch.dict(os.environ, TORCHINDUCTOR_NPU_BACKEND="triton_experimental"))
        with precompile.capture(
            fn, artifact_path=self.artifact, cache_path=self.cache,
            backend=backend, **kwargs,
        ) as capture:
            capture(*args)
        return precompile.load(self.artifact, self.cache)

    def test_context_returns_the_loaded_standalone_handle(self):
        value = self._value()
        runnable = self._load(self._transform, value)
        self.assertIsInstance(runnable, precompile.PrecompiledRunnable)
        with runnable as entered:
            self.assertIs(entered, runnable)
            self.assertFalse(entered.installed)
            torch.testing.assert_close(entered(value), self._transform(value))

    @unittest.skipIf(NPU_GE_216, "NPU Inductor precompile cache export pending on PyTorch >= 2.16")
    def test_compiled_handle_uses_the_input_of_each_call(self):
        value = self._value()
        runnable = self._load(self._transform, value, backend="inductor")
        first = runnable(value)
        changed = value + 0.5
        second = runnable(changed)
        torch.testing.assert_close(first, self._transform(value))
        torch.testing.assert_close(second, self._transform(changed))
        self.assertFalse(torch.equal(first, second))

    def test_call_rebuilds_the_captured_output_pytree(self):
        def compute(data):
            value = data["value"]
            return {"positive": value + 1, "ordered": (value - 2, value * 3)}

        value = self._value()
        runnable = self._load(compute, {"value": value})
        data = {"value": value + 1}
        actual = runnable(data)
        self.assertEqual(set(actual), {"positive", "ordered"})
        self.assertIsInstance(actual["ordered"], tuple)
        torch.testing.assert_close(actual, compute(data))

    def test_call_uses_the_runtime_models_weights(self):
        def compute(model, value):
            return model(value)

        value = self._value()
        model = torch.nn.Linear(3, 2, bias=False, device=self.device_name)
        other = torch.nn.Linear(3, 2, bias=False, device=self.device_name)
        with torch.no_grad():
            model.weight.fill_(1)
            other.weight.fill_(2)
        runnable = self._load(compute, model, value)
        torch.testing.assert_close(runnable(other, value), other(value))

    def test_call_rejects_a_different_static_shape(self):
        value = self._value()
        runnable = self._load(self._transform, value, tracer=precompile.MakeFxTracer())
        with self.assertRaisesRegex(precompile.PrecompileError, "runtime input has shape"):
            runnable(value.reshape(3, 2))

    def test_call_rejects_a_different_dtype(self):
        value = self._value()
        runnable = self._load(self._transform, value, tracer=precompile.MakeFxTracer())
        with self.assertRaisesRegex(precompile.PrecompileError, "runtime input has dtype"):
            runnable(value.to(torch.float16))

    @unittest.skipIf(NPU_GE_216, "NPU Inductor precompile cache export pending on PyTorch >= 2.16")
    def test_compiled_handle_rejects_a_different_stride(self):
        value = self._value().transpose(0, 1)
        runnable = self._load(self._transform, value, backend="inductor")
        torch.testing.assert_close(runnable(value), self._transform(value))
        message = "no captured variant" if TORCH_GE_216 else "memory format"
        with self.assertRaisesRegex(precompile.PrecompileError, message):
            runnable(value.contiguous())

    def test_call_rejects_a_different_device(self):
        value = self._value()
        runnable = self._load(self._transform, value, tracer=precompile.MakeFxTracer())
        other_device_value = torch.empty(value.shape, dtype=value.dtype, device="meta")
        with self.assertRaisesRegex(precompile.PrecompileError, "runtime input is on device meta"):
            runnable(other_device_value)

    def test_call_rejects_a_missing_positional_argument(self):
        runnable = self._load(self._transform, self._value(), tracer=precompile.MakeFxTracer())
        with self.assertRaisesRegex(precompile.PrecompileError, "expected 1 positional args"):
            runnable()

    def test_call_rejects_a_keyword_argument_for_a_make_fx_artifact(self):
        value = self._value()
        runnable = self._load(self._transform, value, tracer=precompile.MakeFxTracer())
        with self.assertRaisesRegex(TypeError, "unexpected keyword argument"):
            runnable(value=value)


if __name__ == "__main__":
    run_tests()
