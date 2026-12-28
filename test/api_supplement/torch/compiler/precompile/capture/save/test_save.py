# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.compiler.precompile.Capture.save 的文件写入和生命周期
API 名称：torch.compiler.precompile.Capture.save
API 签名：Capture.save(self) -> None

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 空捕获与已有捕获结果 |
| 枚举选项 | 不适用：方法无用户传入参数 |
| 参数类型 | 不适用：方法无用户传入参数 |
| 传参与不传参 | 不适用：方法无用户传入参数 |
| 等价类/边界值 | 未进入、已进入未调用、捕获完成、退出之后 |
| 正常传参场景 | 作用域结束前写入文件、重复保存、异常退出保留已保存文件 |
| 异常传参场景 | 生命周期不允许保存、文件目标不可写、替换缓存失败后恢复旧文件对 |
| 图执行方式 | 回放保存的 Inductor 产物；其余文件场景使用 eager |
| eager 对照 | 同设备的更新输入直接执行原始函数 |
| 混合设备类型 | 不适用：示例函数只接受一个 Tensor |

未覆盖项及原因：
- autograd：本文件验证写入、异常退出及回放，示例不求导。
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

NPU_GE_216 = DEVICE_NAME == "npu" and TORCH_GE_216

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

    def _capture(self, fn=transform, *, backend="eager", artifact=None):
        kwargs = {}
        if backend == "inductor" and DEVICE_NAME == "npu":
            if TORCH_GE_216:
                kwargs["options"] = {"npu_backend": "triton_experimental"}
            else:
                self.enterContext(mock.patch.dict(os.environ, TORCHINDUCTOR_NPU_BACKEND="triton_experimental"))
        return precompile.capture(
            fn, artifact_path=self.artifact if artifact is None else artifact, cache_path=self.cache,
            backend=backend, **kwargs,
        )

    @unittest.skipIf(NPU_GE_216, "NPU Inductor precompile cache export pending on PyTorch >= 2.16")
    def test_save_makes_the_inductor_pair_loadable_inside_the_block(self):
        value = self._input()
        with self._capture(backend="inductor") as capture:
            capture(value)
            self.assertIsNone(capture.save())
            with precompile.load(self.artifact, self.cache) as runnable:
                changed = value + 0.4
                torch.testing.assert_close(runnable(changed), transform(changed))

    def test_repeated_save_preserves_the_same_pair(self):
        with self._capture() as capture:
            capture(self._input())
            capture.save()
            saved = self.artifact.read_bytes(), self.cache.read_bytes()
            capture.save()
            self.assertEqual((self.artifact.read_bytes(), self.cache.read_bytes()), saved)

    def test_saved_pair_survives_a_raising_block(self):
        class CallerError(Exception):
            pass

        with self.assertRaises(CallerError):
            with self._capture() as capture:
                capture(self._input())
                capture.save()
                saved = self.artifact.read_bytes(), self.cache.read_bytes()
                raise CallerError
        self.assertEqual((self.artifact.read_bytes(), self.cache.read_bytes()), saved)

    def test_save_before_entry_is_rejected(self):
        with self.assertRaisesRegex(precompile.PrecompileError, "not active"):
            self._capture().save()

    def test_save_before_capturing_is_rejected(self):
        with self.assertRaisesRegex(precompile.PrecompileError, "nothing was captured"):
            with self._capture() as capture:
                capture.save()

    def test_save_after_exit_is_rejected(self):
        with self._capture() as capture:
            capture(self._input())
        with self.assertRaisesRegex(precompile.PrecompileError, "already exited"):
            capture.save()

    def test_unwritable_artifact_path_is_reported(self):
        blocker = self.artifact.parent / "not_a_directory"
        blocker.touch()
        with self.assertRaisesRegex(precompile.PrecompileError, "could not write the artifact"):
            with self._capture(artifact=blocker / "artifact.py") as capture:
                capture(self._input())
                capture.save()
        self.assertFalse(self.cache.exists())

    def test_failed_cache_replacement_restores_previous_pair(self):
        def new_transform(value):
            return value.cos() - value

        value = self._input()
        with self._capture() as previous:
            previous(value)
        previous_pair = self.artifact.read_bytes(), self.cache.read_bytes()
        replace = os.replace

        def fail_cache_replacement(source, destination, *args, **kwargs):
            if Path(destination) == self.cache:
                raise OSError("cache replacement failed")
            return replace(source, destination, *args, **kwargs)

        with self.assertRaisesRegex(precompile.PrecompileError, "cache replacement failed"):
            with self._capture(new_transform) as capture:
                capture(value)
                with mock.patch.object(os, "replace", side_effect=fail_cache_replacement):
                    capture.save()
        self.assertEqual((self.artifact.read_bytes(), self.cache.read_bytes()), previous_pair)

if __name__ == "__main__":
    run_tests()
