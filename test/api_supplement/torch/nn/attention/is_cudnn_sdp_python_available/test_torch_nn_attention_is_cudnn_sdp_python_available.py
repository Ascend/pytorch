# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.nn.attention.is_cudnn_sdp_python_available 接口功能正确性
API 名称：torch.nn.attention.is_cudnn_sdp_python_available
API 签名：is_cudnn_sdp_python_available() -> bool

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|---|---|---|
| 空/非空 | cudnn 包缺失、存在及目录形式提供者 | 已覆盖 |
| 枚举选项 | 查询返回 True/False 两种结果 | 已覆盖 |
| 参数类型 | 接口无入参，不涉及参数类型 | 未覆盖 |
| 传参与不传参 | 无参调用；传位置或关键字实参被拒 | 已覆盖 |
| 等价类/边界值 | 包缺失、导入失败、缺子模块、查找失败、旧版本及重复查询 | 已覆盖 |
| 正常传参场景 | 有 cudnn.torch 时返回 True，包缺失时返回 False，查询不导入 cudnn.torch | 已覆盖 |
| 异常传参场景 | 传多余参数抛 TypeError；包导入或查找异常时返回 False | 已覆盖 |
| 混合设备类型 | 只查询依赖包是否存在，不接收 Tensor | 未覆盖 |

未覆盖项及原因：
- 参数类型：接口没有入参，不涉及参数类型。
- 混合设备类型：只查询依赖包是否存在，不接收 Tensor，没有设备输入场景。
"""
import importlib
import importlib.util
import os
import pathlib
import sys
import tempfile
import unittest

import torch

_CUDNN_SDP_API_SKIP_REASON = (
    "torch.nn.attention cuDNN SDPA Python APIs are unavailable in this torch build"
)
try:
    import torch.nn.attention  # noqa: F401
except ImportError as exc:
    API_AVAILABLE = False
    API_SKIP_REASON = f"{_CUDNN_SDP_API_SKIP_REASON}: {exc}"
else:
    API_AVAILABLE = (
        callable(getattr(torch.nn.attention, "is_cudnn_sdp_python_available", None))
        and callable(getattr(torch.nn.attention, "enable_cudnn_sdp_python", None))
    )
    API_SKIP_REASON = _CUDNN_SDP_API_SKIP_REASON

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
    # No torch_npu (e.g. a plain CUDA/CPU box). Fall back to the stdlib
    # TestCase; this file has no floating-point comparisons.
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)


class _SavedImportState:
    """Save and restore sys.path / sys.modules entries for the cudnn package."""

    def __init__(self):
        self.path = []
        self.modules = {}
        self.meta_path = []

    def save(self):
        self.path = list(sys.path)
        self.modules = {
            name: module for name, module in list(sys.modules.items())
            if name == 'cudnn' or name.startswith('cudnn.')
        }
        for name in self.modules:
            del sys.modules[name]
        self.meta_path = list(sys.meta_path)

    def restore(self):
        sys.path[:] = self.path
        for name in list(sys.modules):
            if name == 'cudnn' or name.startswith('cudnn.'):
                del sys.modules[name]
        sys.modules.update(self.modules)
        sys.meta_path[:] = self.meta_path
        importlib.invalidate_caches()


class _FakeCudnnEnv:
    """Expose a synthetic cudnn package on sys.path and restore global state."""

    def __init__(self, init_source='', torch_source=None, torch_is_package=False,
                 meta_finder=None):
        self._init_source = init_source
        self._torch_source = torch_source
        self._torch_is_package = torch_is_package
        self._meta_finder = meta_finder
        self._tmpdir = None
        self._state = _SavedImportState()

    def __enter__(self):
        self._state.save()
        self._tmpdir = tempfile.TemporaryDirectory()
        package_dir = pathlib.Path(self._tmpdir.name) / 'cudnn'
        package_dir.mkdir()
        (package_dir / '__init__.py').write_text(self._init_source, encoding='utf-8')
        if self._torch_source is not None:
            if self._torch_is_package:
                torch_dir = package_dir / 'torch'
                torch_dir.mkdir()
                (torch_dir / '__init__.py').write_text(self._torch_source, encoding='utf-8')
            else:
                (package_dir / 'torch.py').write_text(self._torch_source, encoding='utf-8')
        sys.path.insert(0, self._tmpdir.name)
        if self._meta_finder is not None:
            sys.meta_path.insert(0, self._meta_finder)
        importlib.invalidate_caches()
        return package_dir

    def __exit__(self, exc_type, exc, tb):
        self._state.restore()
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
        return False


class _BlockCudnnFinder:
    """Meta-path finder that makes the cudnn package undiscoverable."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'cudnn' or fullname.startswith('cudnn.'):
            raise ModuleNotFoundError(f"No module named '{fullname}'", name=fullname)
        return None


class _RaisingTorchFinder:
    """Meta-path finder that fails only while locating the cudnn.torch submodule."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'cudnn.torch':
            raise RuntimeError("finder failure")
        return None


class _AbsentCudnnEnv:
    """Hide any installed cudnn package so discovery reports it missing."""

    def __init__(self):
        self._state = _SavedImportState()
        self._finder = _BlockCudnnFinder()

    def __enter__(self):
        self._state.save()
        sys.meta_path.insert(0, self._finder)
        importlib.invalidate_caches()

    def __exit__(self, exc_type, exc, tb):
        self._state.restore()
        return False


@unittest.skipUnless(API_AVAILABLE, API_SKIP_REASON)
@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestIsCudnnSdpPythonAvailable(TestCase):
    """Test cases for torch.nn.attention.is_cudnn_sdp_python_available."""

    @classmethod
    def setUpClass(cls):
        # Device-independent import discovery tests must not initialize a device.
        # The torch_npu TestCase base setUpClass calls torch.npu.set_device;
        # replace it so the file also runs on CPU-only hosts.
        cls.npu_device = None

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _call_api(self):
        return torch.nn.attention.is_cudnn_sdp_python_available()

    def test_real_environment_matches_package_presence(self):
        """The real environment result is a bool matching cudnn.torch discovery."""
        result = self._call_api()
        self.assertIsInstance(result, bool)
        try:
            cudnn_spec = importlib.util.find_spec('cudnn')
        except Exception:
            # Any failure importing the cudnn package means unavailable.
            cudnn_spec = None
        if cudnn_spec is None:
            # No nvidia-cudnn-frontend package installed: contract is False.
            self.assertIs(result, False)
            self.assertNotIn('cudnn.torch', sys.modules)
            self.assertNotIn('cudnn', sys.modules)
        else:
            try:
                torch_spec = importlib.util.find_spec('cudnn.torch')
            except Exception:
                # Any failure importing cudnn or locating cudnn.torch means unavailable.
                torch_spec = None
            self.assertIs(result, torch_spec is not None)

    def test_absent_package_returns_false_on_repeated_calls(self):
        """A missing cudnn package reports False consistently across calls."""
        with _AbsentCudnnEnv():
            first = self._call_api()
            second = self._call_api()
            self.assertIs(first, False)
            self.assertIs(second, False)
            self.assertIsInstance(first, bool)
            self.assertNotIn('cudnn', sys.modules)
            self.assertNotIn('cudnn.torch', sys.modules)

    def test_broken_package_import_returns_false(self):
        """Import-time failures report False, leave no residue, and enable re-raises."""
        failure_cases = {
            'RuntimeError': (
                'raise RuntimeError("broken cudnn install")\n',
                RuntimeError, 'broken cudnn install'),
            'ImportError': (
                'raise ImportError("broken cudnn install")\n',
                ImportError, 'broken cudnn install'),
            'OSError': (
                'raise OSError("broken cudnn install")\n',
                OSError, 'broken cudnn install'),
            'ValueError': (
                'raise ValueError("broken cudnn install")\n',
                ValueError, 'broken cudnn install'),
            'nested_ModuleNotFoundError': (
                'raise ModuleNotFoundError("missing dependency", name="cudnn._missing")\n',
                ModuleNotFoundError, 'missing dependency'),
        }
        for failure_name, case in failure_cases.items():
            init_source, expected_type, expected_msg = case
            with self.subTest(exception=failure_name):
                with _FakeCudnnEnv(
                        init_source=init_source,
                        torch_source='raise RuntimeError("provider should not import")\n'):
                    self.assertIs(self._call_api(), False)
                    self.assertIs(self._call_api(), False)
                    self.assertNotIn('cudnn', sys.modules)
                    self.assertNotIn('cudnn.torch', sys.modules)
                    with self.assertRaises(expected_type) as ctx:
                        torch.nn.attention.enable_cudnn_sdp_python(True)
                    self.assertIs(type(ctx.exception), expected_type)
                    self.assertIn(expected_msg, str(ctx.exception))
                    self.assertNotIn('cudnn', sys.modules)
                    self.assertNotIn('cudnn.torch', sys.modules)

    def test_finder_failure_for_torch_lookup_returns_false(self):
        """A failure finding cudnn.torch after importing cudnn reports strictly False."""
        finder = _RaisingTorchFinder()
        path_before = list(sys.path)
        meta_path_before = list(sys.meta_path)
        modules_before = {
            name: sys.modules[name] for name in list(sys.modules)
            if name == 'cudnn' or name.startswith('cudnn.')
        }
        with _FakeCudnnEnv(
                init_source='VERSION_MARKER = 1\n',
                torch_source=None,
                meta_finder=finder):
            self.assertIs(self._call_api(), False)
            self.assertIs(self._call_api(), False)
            self.assertIn('cudnn', sys.modules)
            self.assertNotIn('cudnn.torch', sys.modules)
        self.assertNotIn(finder, sys.meta_path)
        self.assertEqual(sys.meta_path, meta_path_before)
        self.assertEqual(sys.path, path_before)
        modules_after = {
            name: sys.modules[name] for name in list(sys.modules)
            if name == 'cudnn' or name.startswith('cudnn.')
        }
        self.assertEqual(set(modules_after), set(modules_before))
        for name, module in modules_before.items():
            self.assertIs(modules_after[name], module)

    def test_package_without_torch_module_returns_false(self):
        """A cudnn package that lacks the torch submodule reports False."""
        with _FakeCudnnEnv(init_source='VERSION_MARKER = 1\n', torch_source=None):
            self.assertIs(self._call_api(), False)

    def test_present_package_with_torch_module_returns_true(self):
        """A present cudnn package with torch.py reports True without importing it."""
        with _FakeCudnnEnv(
                init_source='VERSION_MARKER = 1\n',
                torch_source='raise RuntimeError("cudnn.torch must not be imported")\n'):
            self.assertIs(self._call_api(), True)
            # The parent package is imported to look, the provider is not.
            self.assertIn('cudnn', sys.modules)
            self.assertNotIn('cudnn.torch', sys.modules)

    def test_old_frontend_version_is_still_reported_available(self):
        """The query does not check nvidia-cudnn-frontend version metadata."""
        case_sources = {
            'old_version': '__version__ = "0.0.1"\n',
            'missing_version': '',
            'invalid_version': '__version__ = "not-a-version"\n',
        }
        for case_name, init_source in case_sources.items():
            with self.subTest(version_case=case_name):
                with _FakeCudnnEnv(
                        init_source=init_source,
                        torch_source='raise RuntimeError("cudnn.torch must not be imported")\n'):
                    self.assertIs(self._call_api(), True)
                    self.assertNotIn('cudnn.torch', sys.modules)

    def test_package_directory_provider_returns_true_without_import(self):
        """A torch/ package directory also reports True without importing cudnn.torch."""
        with _FakeCudnnEnv(
                init_source='VERSION_MARKER = 1\n',
                torch_source='raise RuntimeError("cudnn.torch must not be imported")\n',
                torch_is_package=True):
            self.assertIs(self._call_api(), True)
            self.assertIn('cudnn', sys.modules)
            self.assertNotIn('cudnn.torch', sys.modules)

    def test_rejects_unexpected_argument(self):
        """The no-argument query rejects extra positional and keyword arguments."""
        with self.subTest(call='positional'):
            with self.assertRaises(TypeError):
                torch.nn.attention.is_cudnn_sdp_python_available(True)
        with self.subTest(call='keyword'):
            with self.assertRaises(TypeError):
                torch.nn.attention.is_cudnn_sdp_python_available(module_path='cudnn.torch')

    def test_repeated_calls_consistent_in_present_environment(self):
        """Repeated queries in a present environment return True consistently."""
        with _FakeCudnnEnv(
                init_source='VERSION_MARKER = 1\n',
                torch_source='raise RuntimeError("cudnn.torch must not be imported")\n'):
            results = [self._call_api() for _ in range(3)]
            for result in results:
                self.assertIs(result, True)
            self.assertNotIn('cudnn.torch', sys.modules)


if __name__ == "__main__":
    run_tests()
