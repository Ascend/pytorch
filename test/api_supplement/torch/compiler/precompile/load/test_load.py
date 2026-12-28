# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.compiler.precompile.load 重建并校验编译产物
API 名称：torch.compiler.precompile.load
API 签名：load(artifact_path: str | os.PathLike[str], cache_path: str | os.PathLike[str]) -> PrecompiledRunnable

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 两个文件均存在、分别缺少源文件或缓存文件 |
| 枚举选项 | 不适用：接口无枚举参数 |
| 参数类型 | 两个参数均分别覆盖 str 和 Path |
| 传参与不传参 | 不适用：两个参数均为必传 |
| 等价类/边界值 | 匹配的文件对、源文件被改动、缓存格式与版本不一致、缓存后端标签不一致、非产物源码 |
| 正常传参场景 | 读取并回放产物、缓存格式不匹配时使用源文件 |
| 异常传参场景 | 缺少任一文件、源文件哈希或后端标签与缓存不匹配、源文件不是编译产物 |
| 图执行方式 | 直接加载并运行 Inductor 产物；其余文件校验场景使用 eager |
| eager 对照 | 同设备以相同的 Tensor 输入执行原始函数 |
| 混合设备类型 | 不适用：示例函数只接受一个 Tensor |

未覆盖项及原因：
- autograd：本文件验证文件读取与回放，示例不求导。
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

    def _capture_pair(self, *, backend="eager"):
        value = self._input()
        kwargs = {}
        if backend == "inductor" and DEVICE_NAME == "npu":
            if TORCH_GE_216:
                kwargs["options"] = {"npu_backend": "triton_experimental"}
            else:
                self.enterContext(mock.patch.dict(os.environ, TORCHINDUCTOR_NPU_BACKEND="triton_experimental"))
        with precompile.capture(
            transform, artifact_path=self.artifact, cache_path=self.cache, backend=backend, **kwargs,
        ) as capture:
            capture(value)
        return value

    @unittest.skipIf(
        TRITON_CACHE_AFFECTED, "Repeated capture can lose the Triton binary (pytorch/pytorch#210876)"
    )
    def test_path_objects_load_the_inductor_pair_for_new_inputs(self):
        value = self._capture_pair(backend="inductor") + 0.4
        with precompile.load(self.artifact, self.cache) as runnable:
            self.assertIsInstance(runnable, precompile.PrecompiledRunnable)
            torch.testing.assert_close(runnable(value), transform(value))

    def test_string_paths_load_the_pair(self):
        value = self._capture_pair()
        with precompile.load(str(self.artifact), str(self.cache)) as runnable:
            torch.testing.assert_close(runnable(value), transform(value))

    def test_missing_artifact_path_is_rejected(self):
        self._capture_pair()
        self.artifact.unlink()
        with self.assertRaisesRegex(precompile.PrecompileError, "could not read the artifact pair"):
            precompile.load(self.artifact, self.cache)

    def test_missing_cache_path_is_rejected(self):
        self._capture_pair()
        self.cache.unlink()
        with self.assertRaisesRegex(precompile.PrecompileError, "could not read the artifact pair"):
            precompile.load(self.artifact, self.cache)

    def test_cache_from_before_a_source_change_is_rejected(self):
        self._capture_pair()
        with self.artifact.open("a", encoding="utf-8") as source:
            source.write("\n# Source changed after capture.\n")
        with self.assertRaisesRegex(precompile.PrecompileError, "code_hash"):
            precompile.load(self.artifact, self.cache)

    def _set_cache_tag(self, name, value):
        cache = torch.load(self.cache, weights_only=True)
        cache[name] = value
        torch.save(cache, self.cache)

    def _assert_source_loads_with_cache_warning(self, value):
        with self.assertLogs("torch._precompile", level="WARNING") as logs:
            runnable = precompile.load(self.artifact, self.cache)
        with runnable:
            torch.testing.assert_close(runnable(value), transform(value))
        self.assertIn("Falling back to JIT from python_code", "\n".join(logs.output))

    @unittest.skipIf(
        TRITON_CACHE_AFFECTED, "Repeated capture can lose the Triton binary (pytorch/pytorch#210876)"
    )
    def test_foreign_cache_format_keeps_the_source_runnable(self):
        value = self._capture_pair(backend="inductor") + 0.4
        self._set_cache_tag("format", "foreign")
        self._assert_source_loads_with_cache_warning(value)

    def test_foreign_cache_version_keeps_the_source_runnable(self):
        value = self._capture_pair()
        self._set_cache_tag("version", 999)
        self._assert_source_loads_with_cache_warning(value)

    def test_mismatched_cache_backend_is_rejected(self):
        self._capture_pair()
        self._set_cache_tag("backend", "inductor")
        with self.assertRaisesRegex(precompile.PrecompileError, "cache backend"):
            precompile.load(self.artifact, self.cache)

    def test_nonartifact_source_is_rejected(self):
        self._capture_pair()
        self.artifact.write_text("value = 1\n", encoding="utf-8")
        with self.assertRaisesRegex(precompile.PrecompileError, "does not look like a torch.compiler.precompile artifact"):
            precompile.load(self.artifact, self.cache)

if __name__ == "__main__":
    run_tests()
