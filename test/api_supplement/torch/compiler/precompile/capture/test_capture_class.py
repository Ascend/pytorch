# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.compiler.precompile.Capture 的调用与上下文生命周期
API 名称：torch.compiler.precompile.Capture
API 签名：Capture()

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 无调用与一次有效调用 |
| 枚举选项 | 不适用：Capture 协议无枚举参数 |
| 参数类型 | 位置 Tensor 参数；MakeFxTracer 不接受关键字参数 |
| 传参与不传参 | 不适用：输入参数由正在捕获的函数决定 |
| 等价类/边界值 | 未进入、活动、正常退出和异常退出；一次和两次调用；执行产物失败后重试 |
| 正常传参场景 | 进入时返回同一 Capture、执行返回结果、正常退出写入文件、执行失败后可重试 |
| 异常传参场景 | 上下文外调用、空上下文、超出调用次数、关键字传参、重复进入活动或已退出的上下文 |
| 图执行方式 | 直接调用 capture 的 Inductor 产物；其余生命周期场景使用 eager |
| eager 对照 | 同设备相同 Tensor 输入下直接调用原始函数 |
| 混合设备类型 | 不适用：示例函数只接受一个 Tensor |

未覆盖项及原因：
- autograd：本文件验证调用和上下文生命周期，示例不求导。
"""
import os
import tempfile
import unittest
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
    else:
        if torch.npu.is_available():
            DEVICE_NAME = "npu"
    if DEVICE_NAME != "npu" and torch.cuda.is_available():
        DEVICE_NAME = "cuda"

TRITON_CACHE_AFFECTED = DEVICE_NAME in ("cuda", "npu") and TORCH_GE_216

if DEVICE_NAME == "npu":
    from torch_npu.testing.testcase import TestCase, run_tests
else:
    from unittest import TestCase

    run_tests = unittest.main


def transform(value):
    return value.sin() + value * value


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.artifact = Path(directory.name) / "artifact.py"
        self.cache = Path(directory.name) / "artifact.cache"

    def _input(self):
        return torch.arange(6, dtype=torch.float32, device=self.device).reshape(2, 3) / 5

    def _capture(self, *, backend="eager", **kwargs):
        if backend == "inductor" and DEVICE_NAME == "npu":
            if TORCH_GE_216:
                kwargs["options"] = {"npu_backend": "triton_experimental"}
            else:
                self.enterContext(mock.patch.dict(os.environ, TORCHINDUCTOR_NPU_BACKEND="triton_experimental"))
        return precompile.capture(
            transform, artifact_path=self.artifact, cache_path=self.cache, backend=backend, **kwargs,
        )

    def test_enter_returns_the_active_capture(self):
        capture = self._capture()
        with capture as active:
            self.assertIsInstance(active, precompile.Capture)
            self.assertIs(active, capture)
            active(self._input())

    @unittest.skipIf(
        TRITON_CACHE_AFFECTED, "Repeated capture can lose the Triton binary (pytorch/pytorch#210876)"
    )
    def test_call_executes_the_inductor_artifact(self):
        value = self._input()
        with self._capture(backend="inductor") as capture:
            result = capture(value)
        torch.testing.assert_close(result, transform(value))

    def test_writes_the_pair_when_exiting_cleanly(self):
        with self._capture() as capture:
            capture(self._input())
            self.assertFalse(self.artifact.exists())
            self.assertFalse(self.cache.exists())
        self.assertTrue(self.artifact.is_file())
        self.assertTrue(self.cache.is_file())

    def test_call_before_entering_is_rejected(self):
        capture = self._capture()
        with self.assertRaisesRegex(precompile.PrecompileError, "not active"):
            capture(self._input())

    def test_make_fx_rejects_keyword_arguments(self):
        with self.assertRaisesRegex(ValueError, "positional arguments only"):
            with self._capture(tracer=precompile.MakeFxTracer()) as capture:
                capture(value=self._input())

    def test_make_fx_rejects_a_second_call(self):
        with self._capture(tracer=precompile.MakeFxTracer()) as capture:
            capture(self._input())
            with self.assertRaisesRegex(precompile.PrecompileError, "single call"):
                capture(self._input() + 1)

    def test_active_capture_cannot_be_reentered(self):
        with self._capture() as capture:
            with self.assertRaisesRegex(precompile.PrecompileError, "already been entered"):
                with capture:
                    self.fail("An active capture was reentered")
            capture(self._input())

    def test_exited_capture_cannot_be_reentered(self):
        capture = self._capture()
        with capture:
            capture(self._input())
        with self.assertRaisesRegex(precompile.PrecompileError, "already exited"):
            with capture:
                self.fail("An exited capture was reentered")

    def test_empty_context_does_not_publish(self):
        with self.assertRaisesRegex(precompile.PrecompileError, "nothing was captured"):
            with self._capture():
                pass
        self.assertFalse(self.artifact.exists())
        self.assertFalse(self.cache.exists())

    def test_capture_can_retry_after_an_artifact_execution_failure(self):
        value = self._input()
        with self._capture(tracer=precompile.MakeFxTracer()) as capture:
            with mock.patch("torch._precompile._runnable_from_pair", side_effect=RuntimeError("serve failed")):
                with self.assertRaisesRegex(RuntimeError, "serve failed"):
                    capture(value)
            self.assertFalse(self.artifact.exists())
            torch.testing.assert_close(capture(value), transform(value))
        self.assertTrue(self.artifact.is_file())
        self.assertTrue(self.cache.is_file())

    def test_raising_block_does_not_publish_an_unsaved_capture(self):
        class CallerError(Exception):
            pass

        with self.assertRaises(CallerError):
            with self._capture() as capture:
                capture(self._input())
                raise CallerError
        self.assertFalse(self.artifact.exists())
        self.assertFalse(self.cache.exists())

if __name__ == "__main__":
    run_tests()
