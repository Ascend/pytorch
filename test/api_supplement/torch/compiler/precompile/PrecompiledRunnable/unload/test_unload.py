# -*- coding: utf-8 -*-
"""
测试目的：验证拆除预编译句柄时的作用域和 standalone 产物行为。
API 名称：torch.compiler.precompile.PrecompiledRunnable.unload
API 签名：(self) -> None

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 不适用：无调用参数；覆盖加载后未执行及已执行状态 |
| 枚举选项 | 不适用：接口无枚举入参；产物覆盖 eager 和 inductor |
| 参数类型 | 不适用：使用 load 返回的真实 standalone 句柄，无其他入参 |
| 传参与不传参 | 不适用：无可选入参；覆盖显式调用及上下文自动调用 |
| 等价类/边界值 | 已覆盖：重复卸载及同一产物的多个独立句柄 |
| 正常传参场景 | 已覆盖：卸载后可重新加载产物，原句柄与其他独立句柄仍可执行 |
| 异常传参场景 | 已覆盖：上下文异常退出仍卸载，原异常继续传播 |
| 混合设备类型 | 不适用：卸载不接收张量或设备参数 |

直接加载同设备捕获的产物。Inductor 用例验证真实编译产物卸载后仍可执行；
其余用例验证对象状态和上下文协议。
未覆盖项及原因：
- 图执行方式：该版本公共捕获入口只生成 standalone 产物。
"""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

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
class TestPrecompiledRunnableUnload(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        directory = TemporaryDirectory(prefix="precompile-unload-")
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.artifact = root / "artifact.py"
        self.cache = root / "artifact.cache"
        self.value = torch.arange(6, dtype=torch.float32, device=self.device_name).reshape(2, 3) / 5

    @staticmethod
    def _transform(value):
        return value.cos() * 2

    def _load(self, backend="eager"):
        kwargs = {}
        if backend == "inductor" and DEVICE_NAME == "npu":
            if TORCH_GE_216:
                kwargs["options"] = {"npu_backend": "triton_experimental"}
            else:
                self.enterContext(patch.dict(os.environ, TORCHINDUCTOR_NPU_BACKEND="triton_experimental"))
        with precompile.capture(
            self._transform, artifact_path=self.artifact, cache_path=self.cache,
            backend=backend, **kwargs,
        ) as capture:
            capture(self.value)
        return precompile.load(self.artifact, self.cache)

    def test_unload_before_first_call_preserves_the_handle(self):
        runnable = self._load()
        runnable.unload()
        self.assertFalse(runnable.installed)
        torch.testing.assert_close(runnable(self.value), self._transform(self.value))

    @unittest.skipIf(NPU_GE_216, "NPU Inductor precompile cache export pending on PyTorch >= 2.16")
    def test_repeated_unload_after_execution_preserves_compiled_outputs(self):
        runnable = self._load(backend="inductor")
        torch.testing.assert_close(runnable(self.value), self._transform(self.value))
        runnable.unload()
        runnable.unload()
        value = self.value + 0.2
        torch.testing.assert_close(runnable(value), self._transform(value))

    def test_unload_preserves_the_saved_pair_for_reloading(self):
        runnable = self._load()
        runnable.unload()
        value = self.value + 1
        with precompile.load(self.artifact, self.cache) as reloaded:
            torch.testing.assert_close(reloaded(value), self._transform(value))

    def test_unload_keeps_an_independently_loaded_handle_callable(self):
        runnable = self._load()
        other = precompile.load(self.artifact, self.cache)
        self.assertIsNot(other, runnable)
        runnable.unload()
        torch.testing.assert_close(other(self.value), self._transform(self.value))

    def test_context_exit_calls_unload(self):
        runnable = self._load()
        with patch.object(runnable, "unload", wraps=runnable.unload) as unload:
            with runnable as entered:
                torch.testing.assert_close(entered(self.value), self._transform(self.value))
                unload.assert_not_called()
            unload.assert_called_once_with()

    def test_context_exit_calls_unload_when_the_body_raises(self):
        runnable = self._load()
        with patch.object(runnable, "unload", wraps=runnable.unload) as unload:
            with self.assertRaisesRegex(RuntimeError, "interrupted inference"):
                with runnable:
                    raise RuntimeError("interrupted inference")
            unload.assert_called_once_with()


if __name__ == "__main__":
    run_tests()
