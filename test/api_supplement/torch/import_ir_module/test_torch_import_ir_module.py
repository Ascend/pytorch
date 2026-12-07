# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.import_ir_module 接口功能正确性
API 名称：torch.import_ir_module
API 签名：torch.import_ir_module(cu, filename, map_location, extra_files, load_debug_info) -> ScriptModule

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 空/非空 | 传入已序列化模块文件；extra_files 空/非空 | 已覆盖：test_roundtrip_matches_traced_module |
|  |  | test_extra_files_populated_with_debug_info |
| 枚举选项 | 无枚举参数 | 未覆盖（无该类参数） |
| 参数类型 | CompilationUnit/路径/torch.device 设备映射/字典/布尔（False 与 True） | 已覆盖：test_map_location_device_cpu_imports |
|  |  | test_load_debug_info_enabled_imports |
| 传参与不传参 | 五个参数均为必填（缺参报错） | 已覆盖：test_missing_required_args_raises |
| 等价类/边界值 | 保存-导入往返计算结果一致、同/不同 CompilationUnit 复用 | 已覆盖：test_roundtrip_matches_traced_module |
|  |  | test_fresh_compilation_unit_reimport_works |
| 正常传参场景 | 从磁盘 IR 文件导入可执行模块 | 已覆盖：test_roundtrip_matches_traced_module |
| 异常传参场景 | 文件不存在、非法 map_location、同 CU 重复导入均报错 | 已覆盖：test_missing_file_raises, test_invalid_map_location_raises |
|  |  | test_reuse_compilation_unit_raises |
| 混合设备类型 | 导入模块可在 CPU/加速器输入上执行 | 已覆盖：test_loaded_module_runs_on_accelerator |

未覆盖项及原因：
- 本 API 无枚举参数，故该维度不适用。
- 序列化产物使用 torch.jit.trace 生成（transfer_to_npu 下 torch.jit.script 被禁用），
  被测对象仍为 torch.import_ir_module。
- 加速器执行路径在无设备环境下归入环境不具备（缺设备）跳过。
"""
import os
import tempfile
import unittest

import torch

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"

# 仅在补充测试真正运行（RUN_FLAG）时才探测设备：默认 CI 收集会被类级
# skipUnless 跳过，此时不做 torch_npu 导入与 NPU/CUDA 设备初始化，避免
# 不必要的探测开销；被跳过时 DEVICE_NAME 仅为占位值 'cpu'。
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
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401


class _AddOneModule(torch.nn.Module):
    """Minimal traceable module used to produce a serialized IR artifact."""

    def forward(self, x):
        return x + 1


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class Testimport_ir_module(TestCase):
    """Test cases for torch.import_ir_module (NPU/CUDA portable)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.input = torch.arange(4, dtype=torch.float32, device='cpu')
        self.module = torch.jit.trace(_AddOneModule(), self.input)
        self.expected = self.module(self.input)

    def _save_to_tempfile(self):
        handle = tempfile.NamedTemporaryFile(suffix='.pt', delete=False)
        handle.close()
        torch.jit.save(self.module, handle.name)
        self.addCleanup(lambda: os.path.exists(handle.name) and os.unlink(handle.name))
        return handle.name

    def _save_with_extra_files(self, extra_files):
        handle = tempfile.NamedTemporaryFile(suffix='.pt', delete=False)
        handle.close()
        torch.jit.save(self.module, handle.name, _extra_files=extra_files)
        self.addCleanup(lambda: os.path.exists(handle.name) and os.unlink(handle.name))
        return handle.name

    def test_roundtrip_matches_traced_module(self):
        """Importing the saved IR reproduces the original module output."""
        path = self._save_to_tempfile()
        cu = torch._C.CompilationUnit()
        loaded = torch.import_ir_module(cu, path, None, {}, False)
        self.assertEqual(type(loaded).__name__, 'ScriptModule')
        torch.testing.assert_close(loaded.forward(self.input), self.expected)

    def test_loaded_module_runs_on_accelerator(self):
        """The imported module executes on the accelerator device identically."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest('无设备: 缺少 NPU/CUDA 设备执行路径')
        path = self._save_to_tempfile()
        cu = torch._C.CompilationUnit()
        loaded = torch.import_ir_module(cu, path, None, {}, False)
        dev_input = self.input.to(self.device_name)
        torch.testing.assert_close(loaded.forward(dev_input).cpu(), self.expected)

    def test_missing_file_raises(self):
        """A non-existent IR file path raises RuntimeError."""
        cu = torch._C.CompilationUnit()
        with self.assertRaises(RuntimeError):
            torch.import_ir_module(cu, '/tmp/no_such_ir_file_98765.pt', None, {}, False)

    def test_map_location_device_cpu_imports(self):
        """Importing with an explicit CPU device map_location works."""
        path = self._save_to_tempfile()
        cu = torch._C.CompilationUnit()
        loaded = torch.import_ir_module(cu, path, torch.device('cpu'), {}, False)
        torch.testing.assert_close(loaded.forward(self.input), self.expected)

    def test_invalid_map_location_raises(self):
        """A non-device map_location (str/dict/int) is rejected with RuntimeError."""
        path = self._save_to_tempfile()
        for bad in ('cpu', 'cuda:0', {'cpu': 'cpu'}, 123):
            cu = torch._C.CompilationUnit()
            with self.assertRaises(RuntimeError):
                torch.import_ir_module(cu, path, bad, {}, False)

    def test_load_debug_info_enabled_imports(self):
        """Importing with load_debug_info=True still yields a runnable module."""
        path = self._save_to_tempfile()
        cu = torch._C.CompilationUnit()
        loaded = torch.import_ir_module(cu, path, None, {}, True)
        self.assertTrue(hasattr(loaded, 'forward'))
        torch.testing.assert_close(loaded.forward(self.input), self.expected)

    def test_extra_files_populated_with_debug_info(self):
        """load_debug_info=True fills the extra_files mapping with archived bytes."""
        path = self._save_with_extra_files({'debug.txt': 'hello'})
        extra_files = {'debug.txt': ''}
        cu = torch._C.CompilationUnit()
        torch.import_ir_module(cu, path, torch.device('cpu'), extra_files, True)
        self.assertEqual(extra_files['debug.txt'], b'hello')

    def test_reuse_compilation_unit_raises(self):
        """Importing the same module twice into one CompilationUnit is rejected."""
        path = self._save_to_tempfile()
        cu = torch._C.CompilationUnit()
        torch.import_ir_module(cu, path, None, {}, False)
        with self.assertRaises(RuntimeError):
            torch.import_ir_module(cu, path, None, {}, False)

    def test_fresh_compilation_unit_reimport_works(self):
        """Two independent CompilationUnits can each import the same artifact."""
        path = self._save_to_tempfile()
        first = torch.import_ir_module(torch._C.CompilationUnit(), path, None, {}, False)
        second = torch.import_ir_module(torch._C.CompilationUnit(), path, None, {}, False)
        torch.testing.assert_close(first.forward(self.input), self.expected)
        torch.testing.assert_close(second.forward(self.input), self.expected)

    def test_missing_required_args_raises(self):
        """The five arguments are required; a partial call raises TypeError."""
        cu = torch._C.CompilationUnit()
        with self.assertRaises(TypeError):
            torch.import_ir_module(cu)


if __name__ == "__main__":
    run_tests()
