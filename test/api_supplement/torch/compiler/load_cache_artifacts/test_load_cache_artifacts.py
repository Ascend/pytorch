# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.compiler.load_cache_artifacts 接口功能正确性
API 名称：torch.compiler.load_cache_artifacts
API 签名：load_cache_artifacts(serialized_artifacts) -> torch.compiler._cache.CacheInfo | None

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 有效归档、空字节和损坏的非空字节 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：有效与损坏的 bytes 产物 |
| 传参与不传参 | serialized_artifacts 为必需参数，覆盖显式传入与省略报错 |
| 等价类/边界值 | 已覆盖：两组输入、空/无效产物及全局 manager 恢复；重复装载；截断 artifact 数据 |
| 正常传参场景 | 已覆盖：真实 Inductor 编译缓存产物序列化/热加载 |
| 异常传参场景 | 省略 serialized_artifacts 抛出 TypeError；无效字节返回 None |
| 混合设备类型 | 未覆盖：单加速器运行 |

未覆盖项及原因：
- 图执行方式：直接调用 save/load；产物来自实际 Inductor/fullgraph 编译。
- eager 对照：真实加速器、两组不同输入，与同设备 eager 对照。
- autograd：未覆盖 backward 缓存。
- RNG：确定输入。
- 参数类型：未覆盖跨进程、跨硬件和跨版本缓存迁移。
"""
import os
import unittest

import torch

RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"
SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
DEVICE_NAME = None
if RUN_FLAG:
    try:
        import torch_npu  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name != "torch_npu":
            raise
    else:
        if torch.npu.is_available():
            DEVICE_NAME = "npu"
    if DEVICE_NAME is None and torch.cuda.is_available():
        DEVICE_NAME = "cuda"

if DEVICE_NAME == "npu":
    from torch_npu.testing.testcase import TestCase, run_tests
else:
    from unittest import TestCase

    def run_tests():
        unittest.main()

import torch._dynamo
from torch.compiler._cache import CacheArtifactManager


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def _compile_and_serialize(self):
        self.assertIsNotNone(self.device)
        torch._dynamo.reset()
        self.addCleanup(torch._dynamo.reset)

        def function(value):
            return value.cos() + value * value + 3.125

        compiled = torch.compile(function, backend="inductor", fullgraph=True, dynamic=False)
        value = torch.arange(6, dtype=torch.float32, device=self.device).reshape(2, 3) / 7
        compiled(value)
        saved = torch.compiler.save_cache_artifacts()
        self.assertIsNotNone(saved)
        payload, info = saved
        self.assertIsInstance(payload, bytes)
        self.assertGreater(len(payload), 0)
        self.assertTrue(info.inductor_artifacts)
        return function, value, payload, info

    def test_loaded_graph_cache_is_hit_on_changed_inputs(self):
        from torch._dynamo.utils import counters
        from torch._inductor.utils import fresh_cache

        with CacheArtifactManager.with_fresh_cache(), torch._dynamo.config.patch(caching_precompile=False):
            with fresh_cache():
                function, value, payload, _ = self._compile_and_serialize()
            torch._dynamo.reset()
            with fresh_cache():
                torch.compiler.load_cache_artifacts(payload)
                before = counters["inductor"]["fxgraph_cache_hit"]
                compiled = torch.compile(function, backend="inductor", fullgraph=True, dynamic=False)
                for current in (value, value + 0.7):
                    actual = compiled(current)
                    torch.testing.assert_close(actual, function(current))
                self.assertGreater(counters["inductor"]["fxgraph_cache_hit"], before)

    def test_cold_load_populates_the_serialized_graph_keys(self):
        from pathlib import Path

        from torch._inductor.codecache import FxGraphCache
        from torch._inductor.utils import fresh_cache

        with CacheArtifactManager.with_fresh_cache(), torch._dynamo.config.patch(caching_precompile=False):
            with fresh_cache():
                _, _, payload, saved = self._compile_and_serialize()
            with fresh_cache():
                loaded = torch.compiler.load_cache_artifacts(payload)
                self.assertEqual(loaded.inductor_artifacts, saved.inductor_artifacts)
                for key in loaded.inductor_artifacts:
                    directory = Path(FxGraphCache._get_tmp_dir_for_key(key))
                    self.assertTrue(any(p.is_file() and p.stat().st_size > 0 for p in directory.iterdir()))

    def test_serialized_artifacts_is_required(self):
        with self.assertRaises(TypeError):
            torch.compiler.load_cache_artifacts()

    def test_invalid_serialized_bytes_return_none_without_recording_artifacts(self):
        with CacheArtifactManager.with_fresh_cache():
            for payload in (b"", b"invalid-cache-format"):
                with self.subTest(payload=payload):
                    self.assertIsNone(torch.compiler.load_cache_artifacts(payload))
            self.assertFalse(CacheArtifactManager.need_serialize())
            self.assertTrue(CacheArtifactManager._cache_info.empty())

    def test_repeated_loading_reports_the_same_serialized_artifact_keys(self):
        with CacheArtifactManager.with_fresh_cache():
            with torch._dynamo.config.patch(caching_precompile=False):
                _, _, payload, saved = self._compile_and_serialize()
                first = torch.compiler.load_cache_artifacts(payload)
                second = torch.compiler.load_cache_artifacts(payload)
                self.assertIsNotNone(first)
                self.assertIsNotNone(second)
                self.assertEqual(first.artifacts, saved.artifacts)
                self.assertEqual(second.artifacts, saved.artifacts)

    def test_truncated_artifact_bytes_are_not_accepted_as_a_valid_archive(self):
        with CacheArtifactManager.with_fresh_cache():
            with torch._dynamo.config.patch(caching_precompile=False):
                _, _, payload, _ = self._compile_and_serialize()
                self.assertGreater(len(payload), 4)
                self.assertIsNone(torch.compiler.load_cache_artifacts(payload[:4]))


if __name__ == "__main__":
    run_tests()
