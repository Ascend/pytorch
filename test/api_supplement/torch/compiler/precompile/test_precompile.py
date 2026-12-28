# -*- coding: utf-8 -*-
"""
测试目的：验证预编译模块的公开绑定与产物往返。
API 名称：torch.compiler.precompile
API 签名：模块，无调用参数。

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 空/非空 | 模块无入参 | 不适用 |
| 枚举选项 | 模块无选项 | 不适用 |
| 参数类型 | 公开编译入口解析为同一套类型 | 已覆盖：公开导出、函数类型注解 |
| 传参与不传参 | 模块无入参 | 不适用 |
| 等价类/边界值 | 导入路径与产物调用 | 已覆盖：导入同一模块，加载后使用新输入 |
| 正常传参场景 | 公开命名空间可完成产物往返 | 已覆盖：真实 eager 图产物输出 |
| 异常传参场景 | 捕获异常经标准名称接收 | 已覆盖：在作用域外调用捕获句柄 |
| 混合设备类型 | 产物使用单设备张量 | 不适用 |

图执行方式：直接调用公开 capture/load。模块用例检查 eager 图产物协议，
Inductor 降低及编译配置见 capture 用例。
"""
import importlib
import os
from pathlib import Path
import tempfile
import typing
import unittest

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

if DEVICE_NAME == "npu":
    from torch_npu.testing.testcase import TestCase, run_tests
else:
    from unittest import TestCase

    run_tests = unittest.main


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestPrecompile(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.artifact_path = Path(directory.name) / "model.py"
        self.cache_path = Path(directory.name) / "model.cache"

    @staticmethod
    def _function(value):
        return value.sin() + value.square()

    def _capture(self):
        return precompile.capture(
            self._function, artifact_path=self.artifact_path, cache_path=self.cache_path, backend="eager"
        )

    def test_import_resolves_canonical_compiler_module(self):
        imported = importlib.import_module("torch.compiler.precompile")
        self.assertIs(imported, torch.compiler.precompile)
        self.assertEqual(imported.__name__, "torch.compiler.precompile")
        self.assertIn("precompile", torch.compiler.__all__)
        self.assertNotIn("precompile", torch.__all__)
        self.assertFalse(hasattr(torch, "precompile"))

    def test_public_exports_resolve_to_module_attributes(self):
        exports = ("capture", "load", "Capture", "MakeFxTracer", "PrecompiledRunnable", "PrecompileSummary")
        if TORCH_GE_216:
            exports += ("DynamoTracer", "no_compilation")
        namespace = {}
        exec("from torch.compiler.precompile import *", namespace)
        self.assertCountEqual(precompile.__all__, exports)
        self.assertCountEqual(namespace.keys() - {"__builtins__"}, exports)
        for name in exports:
            with self.subTest(name=name):
                self.assertIs(namespace[name], getattr(precompile, name))

    def test_compiler_exception_catches_capture_errors(self):
        self.assertIs(precompile.PrecompileError, torch.compiler.PrecompileError)
        argument = torch.ones(2, device=self.device_name)
        capture = self._capture()
        with self.assertRaisesRegex(torch.compiler.PrecompileError, "before calling it"):
            capture(argument)
        self.assertFalse(self.artifact_path.exists())

    def test_public_call_signatures_resolve_exported_types(self):
        capture_hints = typing.get_type_hints(precompile.capture)
        load_hints = typing.get_type_hints(precompile.load)
        if TORCH_GE_216:
            self.assertEqual(capture_hints["tracer"], precompile.MakeFxTracer | precompile.DynamoTracer)
            self.assertIs(typing.get_origin(capture_hints["return"]), precompile.Capture)
        else:
            self.assertIs(capture_hints["tracer"], precompile.MakeFxTracer)
            self.assertIs(capture_hints["return"], precompile.Capture)
        self.assertIs(load_hints["return"], precompile.PrecompiledRunnable)

    def test_exported_capture_and_load_preserve_call_result(self):
        argument = torch.tensor([-0.5, 0.75], device=self.device_name)
        with self._capture() as capture:
            self.assertIsInstance(capture, precompile.Capture)
            torch.testing.assert_close(capture(argument), self._function(argument))

        different_argument = argument + 0.5
        with precompile.load(self.artifact_path, self.cache_path) as runnable:
            self.assertIsInstance(runnable, precompile.PrecompiledRunnable)
            torch.testing.assert_close(runnable(different_argument), self._function(different_argument))


if __name__ == "__main__":
    run_tests()
