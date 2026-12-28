# -*- coding: utf-8 -*-
"""
测试目的：验证预编译捕获对图、模型状态和捕获配置的处理。
API 名称：torch.compiler.precompile.capture
API 签名（PyTorch 2.15）：capture(fn: Callable[..., object], /, *, artifact_path: str | os.PathLike[str],
                 cache_path: str | os.PathLike[str], tracer: MakeFxTracer = MakeFxTracer(),
                 backend: str = "inductor") -> Capture
API 签名（PyTorch 2.16）：capture(fn: Callable[_P, _R], /, *, artifact_path: str | os.PathLike[str],
                 cache_path: str | os.PathLike[str], tracer: MakeFxTracer | DynamoTracer = DynamoTracer(),
                 backend: str = "inductor", mode: str | None = None,
                 options: dict[str, Any] | None = None) -> Capture[_P, _R]

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 空/非空 | 捕获需提供函数、路径和合法配置 | 已覆盖：有效入口，tracer 为 None |
| 枚举选项 | 后端支持 inductor 和 eager | 已覆盖：两种后端和未知后端 |
| 参数类型 | 函数与模型调用，Path 与字符串，自定义追踪配置 | 已覆盖：两种路径类型、模型参数及缓冲区、显式追踪器 |
| 传参与不传参 | tracer、backend 和 options 可选 | 已覆盖：默认追踪器和后端，NPU 显式选择编译后端 |
| 等价类/边界值 | 原函数和捕获时未见过的运行时模型 | 已覆盖：新输入重新执行、模型状态替换 |
| 正常传参场景 | 捕获图、加载产物、执行反组合图 | 已覆盖：实际执行产物和追踪器自定义分解 |
| 异常传参场景 | 不支持 partial，拒绝无效后端、追踪器及 eager 后端的 mode 参数 | 已覆盖：对应异常类型和消息 |
| 混合设备类型 | 普通函数和模型均使用单设备张量 | 不适用 |

图执行方式：直接调用 capture，默认 Inductor 在支持设备生成代码。
显式 eager 用例验证自定义追踪配置，不额外包装 torch.compile。
"""
import os
import tempfile
import unittest
from functools import partial
from pathlib import Path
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
    if hasattr(torch, "npu") and torch.npu.is_available():
        DEVICE_NAME = "npu"
    elif torch.cuda.is_available():
        DEVICE_NAME = "cuda"

NPU_GE_216 = DEVICE_NAME == "npu" and TORCH_GE_216

if DEVICE_NAME == "npu":
    from torch_npu.testing.testcase import TestCase, run_tests
else:
    from unittest import TestCase

    run_tests = unittest.main


def transform(value):
    return value.sin() + value.square()


class Model(torch.nn.Module):
    def __init__(self, scale, shift):
        super().__init__()
        self.scale = torch.nn.Parameter(scale)
        self.register_buffer("shift", shift)

    def forward(self, value):
        return value * self.scale + self.shift


def apply_model(model, value):
    return model(value)


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestCaptureFunction(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.artifact_path = Path(directory.name) / "model.py"
        self.cache_path = Path(directory.name) / "model.cache"
        self.addCleanup(torch._dynamo.reset)

    def _inductor_kwargs(self):
        if DEVICE_NAME != "npu":
            return {}
        if TORCH_GE_216:
            return {"options": {"npu_backend": "triton_experimental"}}
        self.enterContext(mock.patch.dict(os.environ, TORCHINDUCTOR_NPU_BACKEND="triton_experimental"))
        return {}

    @unittest.skipIf(NPU_GE_216, "NPU Inductor precompile cache export pending on PyTorch >= 2.16")
    def test_default_inductor_writes_executable_artifact(self):
        example = torch.arange(8, dtype=torch.float32, device=self.device_name) / 8
        with precompile.capture(
            transform, artifact_path=self.artifact_path, cache_path=self.cache_path,
            **self._inductor_kwargs(),
        ) as capture:
            torch.testing.assert_close(capture(example), transform(example))

        source = self.artifact_path.read_text(encoding="utf-8")
        if TORCH_GE_216:
            self.assertIn("BACKEND = 'inductor'", source.splitlines())
        else:
            self.assertIn("Inductor output code", source)
        self.assertGreater(self.cache_path.stat().st_size, 0)
        changed = example + 0.25
        with precompile.load(self.artifact_path, self.cache_path) as runnable:
            torch.testing.assert_close(runnable(changed), transform(changed))

    def test_explicit_tracer_decomposition_with_string_paths(self):
        calls = []

        def relu(value):
            return torch.relu(value)

        def decompose_relu(value):
            calls.append(value.shape)
            return torch.clamp_min(value, 0)

        tracer = precompile.MakeFxTracer(decompositions={torch.ops.aten.relu.default: decompose_relu})
        artifact_path = str(self.artifact_path)
        cache_path = str(self.cache_path)
        example = torch.tensor([-2.0, 0.0, 3.0], device=self.device_name)
        with precompile.capture(
            relu, artifact_path=artifact_path, cache_path=cache_path, tracer=tracer, backend="eager"
        ) as capture:
            torch.testing.assert_close(capture(example), relu(example))

        self.assertIn(example.shape, calls)
        changed = example.flip(0)
        with precompile.load(artifact_path, cache_path) as runnable:
            torch.testing.assert_close(runnable(changed), relu(changed))

    @unittest.skipIf(NPU_GE_216, "NPU Inductor precompile cache export pending on PyTorch >= 2.16")
    def test_capture_lifts_parameters_and_buffers_from_model_argument(self):
        tensor = torch.tensor([1.0, -2.0], device=self.device_name)
        traced = Model(tensor, tensor + 1)
        changed = Model(tensor - 0.5, tensor - 2)
        example = tensor + 3
        with precompile.capture(
            apply_model, artifact_path=self.artifact_path, cache_path=self.cache_path, backend="inductor",
            **self._inductor_kwargs(),
        ) as capture:
            capture(traced, example)

        with precompile.load(self.artifact_path, self.cache_path) as runnable:
            torch.testing.assert_close(runnable(changed, example), changed(example))

    @unittest.skipUnless(TORCH_GE_216, "capture gained the mode argument in PyTorch 2.16")
    def test_eager_rejects_inductor_mode(self):
        with self.assertRaisesRegex(ValueError, "configure Inductor"):
            precompile.capture(
                transform, artifact_path=self.artifact_path, cache_path=self.cache_path,
                backend="eager", mode="default",
            )

    def test_rejects_unknown_backend(self):
        with self.assertRaisesRegex(ValueError, "backend"):
            precompile.capture(transform, artifact_path=self.artifact_path, cache_path=self.cache_path, backend="bad")

    def test_rejects_none_tracer(self):
        with self.assertRaisesRegex(TypeError, "MakeFxTracer"):
            precompile.capture(transform, artifact_path=self.artifact_path, cache_path=self.cache_path, tracer=None)

    def test_rejects_partial_callable(self):
        def add(value, offset):
            return value + offset

        with self.assertRaisesRegex(TypeError, "partial"):
            precompile.capture(partial(add, offset=1), artifact_path=self.artifact_path, cache_path=self.cache_path)


if __name__ == "__main__":
    run_tests()
