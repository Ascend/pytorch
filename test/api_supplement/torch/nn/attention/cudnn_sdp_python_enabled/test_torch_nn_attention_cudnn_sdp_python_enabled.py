# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.nn.attention.cudnn_sdp_python_enabled 接口功能正确性
API 名称：torch.nn.attention.cudnn_sdp_python_enabled
API 签名：cudnn_sdp_python_enabled() -> bool

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|---|---|---|
| 空/非空 | 查询开关未启用与已启用两种状态 | 已覆盖 |
| 枚举选项 | 查询返回 True/False 两种结果 | 已覆盖 |
| 参数类型 | 接口无入参，不涉及参数类型 | 未覆盖 |
| 传参与不传参 | 无参调用；传位置或关键字实参被拒 | 已覆盖 |
| 等价类/边界值 | 初始关闭、开启、关闭、重复查询及假值有效句柄 | 已覆盖 |
| 正常传参场景 | 无参查询返回当前开关状态，重复查询结果一致 | 已覆盖 |
| 异常传参场景 | 查询传实参抛 TypeError，开关状态不变 | 已覆盖 |
| 混合设备类型 | 只查询全局开关，不接收 Tensor | 未覆盖 |

未覆盖项及原因：
- 参数类型：接口没有入参，不涉及参数类型。
- 混合设备类型：只查询全局开关，不接收 Tensor，没有设备输入场景。
"""
import importlib.util
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.attention

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"

# Only probe the device when supplement tests actually run: the default CI
# collection is skipped by the class-level skipUnless and needs no device
# initialization; DEVICE_NAME stays at the placeholder 'cpu' in that case.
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

try:
    from torch_npu.testing.testcase import TestCase, run_tests
except (ImportError, TypeError):
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

# Older torch builds (for example some CI wheels) do not provide the cuDNN SDPA
# Python APIs yet. Keep this module importable so test collection succeeds and
# the test class is skipped with an explicit reason instead of an ImportError.
_CUDNN_SDP_API_SKIP_REASON = (
    "torch.nn.attention cuDNN SDPA Python APIs are unavailable in this torch build"
)
try:
    from torch.nn.attention import _cudnn  # noqa: E402
except ImportError as exc:
    _cudnn = None
    API_AVAILABLE = False
    API_SKIP_REASON = f"{_CUDNN_SDP_API_SKIP_REASON}: {exc}"
else:
    API_AVAILABLE = (
        callable(getattr(torch.nn.attention, "cudnn_sdp_python_enabled", None))
        and callable(getattr(torch.nn.attention, "enable_cudnn_sdp_python", None))
    )
    API_SKIP_REASON = _CUDNN_SDP_API_SKIP_REASON


class _FakeOverridesHandle:
    """Stand-in for the provider handle; records remove() calls."""

    def __init__(self, fail_first_remove=False):
        self.remove_calls = 0
        self._fail_first_remove = fail_first_remove

    def remove(self):
        self.remove_calls += 1
        if self._fail_first_remove and self.remove_calls == 1:
            raise RuntimeError("simulated remove failure")


class _BadHandle:
    """Handle without a remove attribute; must be rejected on install."""


class _RemoveAttributeHandle:
    """Handle whose remove attribute exists but is not callable."""

    def __init__(self, remove_value):
        self.remove = remove_value


class _FalseyHandle(_FakeOverridesHandle):
    """Valid handle that evaluates false in boolean context."""

    def __bool__(self):
        return False


_MISSING = object()


class _FakeFrontend:
    """Minimal stand-in for the optional nvidia-cudnn-frontend package."""

    def __init__(self, version="1.32.3", handle_factory=_FakeOverridesHandle, provider_error=None,
                 package_error=None, install_error=None, omit_install=False, install_value=_MISSING):
        self.version = version
        self._handle_factory = handle_factory
        self.provider_error = provider_error
        self.package_error = package_error
        self.install_error = install_error
        self.omit_install = omit_install
        self.install_value = install_value
        self.imported = []
        self.install_calls = 0
        self.handles = []

    def install_sdpa_overrides(self):
        self.install_calls += 1
        if self.install_error is not None:
            raise self.install_error
        handle = self._handle_factory()
        self.handles.append(handle)
        return handle

    def import_module(self, name):
        self.imported.append(name)
        if name == "cudnn":
            if self.package_error is not None:
                raise self.package_error
            if self.version is _MISSING:
                return SimpleNamespace()
            return SimpleNamespace(__version__=self.version)
        if name == "cudnn.torch":
            if self.provider_error is not None:
                raise self.provider_error
            if self.install_value is not _MISSING:
                return SimpleNamespace(install_sdpa_overrides=self.install_value)
            if self.omit_install:
                return SimpleNamespace()
            return SimpleNamespace(install_sdpa_overrides=self.install_sdpa_overrides)
        raise ModuleNotFoundError(name)


@unittest.skipUnless(API_AVAILABLE, API_SKIP_REASON)
@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestCudnnSdpPythonEnabled(TestCase):
    """Functional contracts of torch.nn.attention.cudnn_sdp_python_enabled."""

    @classmethod
    def setUpClass(cls):
        # Device-independent global-switch tests need no accelerator; bypass
        # torch_npu TestCase.setUpClass device selection so they also run on
        # hosts where only torch_npu is installed.
        cls.npu_device = None

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self._saved_handle = _cudnn._ACTIVE_HANDLE
        self._disabled_in_setup = False
        if _cudnn._ACTIVE_HANDLE is not None:
            _cudnn.disable()
            self._disabled_in_setup = True

    def tearDown(self):
        # Remove overrides installed by the test even on assertion failure, then
        # reinstall a pre-test active handle through the public API so the
        # module handle and the installed overrides stay consistent.
        try:
            try:
                _cudnn.disable()
            except Exception:
                _cudnn._ACTIVE_HANDLE = None
            if self._saved_handle is not None:
                torch.nn.attention.enable_cudnn_sdp_python(True)
        finally:
            super().tearDown()

    def _patch_frontend(self, frontend):
        """Patch only the importlib reference used by torch.nn.attention._cudnn."""
        return patch.object(_cudnn, "importlib", SimpleNamespace(import_module=frontend.import_module))

    def _cudnn_package_spec(self):
        """Return find_spec('cudnn'); probe failures are treated as package present/unknown."""
        try:
            return importlib.util.find_spec("cudnn")
        except (ImportError, ValueError, OSError):
            return _MISSING

    def test_cudnn_sdp_python_enabled_default_disabled(self):
        """Initial query before any enable returns exact bool False and imports nothing."""
        self.assertTrue(callable(torch.nn.attention.cudnn_sdp_python_enabled))
        self.assertIs(self._saved_handle, None)
        self.assertFalse(self._disabled_in_setup)
        self.assertIs(_cudnn._ACTIVE_HANDLE, None)
        frontend = _FakeFrontend()
        with self._patch_frontend(frontend):
            first = torch.nn.attention.cudnn_sdp_python_enabled()
            second = torch.nn.attention.cudnn_sdp_python_enabled()
            self.assertIsInstance(first, bool)
            self.assertIs(first, False)
            self.assertIs(second, first)
            self.assertEqual(frontend.imported, [])
            self.assertIsNone(torch.nn.attention.enable_cudnn_sdp_python(False))
            self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), False)
            self.assertEqual(frontend.imported, [])

    def test_cudnn_sdp_python_enabled_rejects_arguments(self):
        """Query accepts no arguments and rejects positional/keyword args without state change."""
        with self.assertRaises(TypeError):
            torch.nn.attention.cudnn_sdp_python_enabled(True)
        with self.assertRaises(TypeError):
            torch.nn.attention.cudnn_sdp_python_enabled(enabled=True)
        self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), False)
        frontend = _FakeFrontend()
        with self._patch_frontend(frontend):
            self.assertIsNone(torch.nn.attention.enable_cudnn_sdp_python(True))
            self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), True)
            with self.assertRaises(TypeError):
                torch.nn.attention.cudnn_sdp_python_enabled(False)
            with self.assertRaises(TypeError):
                torch.nn.attention.cudnn_sdp_python_enabled(enabled=False)
            self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), True)
            self.assertIsNone(torch.nn.attention.enable_cudnn_sdp_python(False))
            self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), False)

    def test_cudnn_sdp_python_enabled_enable_signature_and_keyword_args(self):
        """Enable accepts positional/keyword bool; missing/extra/wrong args raise TypeError."""
        frontend = _FakeFrontend()
        with self._patch_frontend(frontend):
            with self.assertRaises(TypeError):
                torch.nn.attention.enable_cudnn_sdp_python()
            with self.assertRaises(TypeError):
                torch.nn.attention.enable_cudnn_sdp_python(True, False)
            with self.assertRaises(TypeError):
                torch.nn.attention.enable_cudnn_sdp_python(enable=True)
            self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), False)
            self.assertEqual(frontend.imported, [])
            self.assertIsNone(torch.nn.attention.enable_cudnn_sdp_python(enabled=True))
            self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), True)
            handle = frontend.handles[0]
            with self.assertRaises(TypeError):
                torch.nn.attention.enable_cudnn_sdp_python()
            with self.assertRaises(TypeError):
                torch.nn.attention.enable_cudnn_sdp_python(True, False, None)
            with self.assertRaises(TypeError):
                torch.nn.attention.enable_cudnn_sdp_python(enable=False)
            self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), True)
            self.assertEqual(handle.remove_calls, 0)
            self.assertIsNone(torch.nn.attention.enable_cudnn_sdp_python(enabled=False))
            self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), False)
            self.assertEqual(handle.remove_calls, 1)
            self.assertIsNone(torch.nn.attention.enable_cudnn_sdp_python(enabled=False))
            self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), False)

    def test_cudnn_sdp_python_enabled_roundtrip_and_idempotency(self):
        """Query tracks enable/disable transitions, idempotency and state identity."""
        frontend = _FakeFrontend()
        with self._patch_frontend(frontend):
            # An importable provider is not yet enabled, and query imports nothing.
            self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), False)
            self.assertEqual(frontend.imported, [])
            self.assertEqual(frontend.install_calls, 0)

            # Disable while already off is a no-op that imports nothing.
            self.assertIsNone(torch.nn.attention.enable_cudnn_sdp_python(False))
            self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), False)
            self.assertEqual(frontend.imported, [])

            # First enable imports version gate then provider and installs overrides.
            self.assertIsNone(torch.nn.attention.enable_cudnn_sdp_python(True))
            self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), True)
            self.assertEqual(frontend.imported, ["cudnn", "cudnn.torch"])
            self.assertEqual(frontend.install_calls, 1)
            handle = frontend.handles[0]
            self.assertIs(_cudnn._ACTIVE_HANDLE, handle)

            # Re-enabling while active is idempotent: no reinstall, no re-import.
            self.assertIsNone(torch.nn.attention.enable_cudnn_sdp_python(True))
            self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), True)
            self.assertEqual(frontend.imported, ["cudnn", "cudnn.torch"])
            self.assertEqual(frontend.install_calls, 1)
            self.assertEqual(handle.remove_calls, 0)

            # Disable removes installed overrides once and flips query to False.
            self.assertIsNone(torch.nn.attention.enable_cudnn_sdp_python(False))
            self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), False)
            self.assertEqual(handle.remove_calls, 1)
            self.assertIsNone(_cudnn._ACTIVE_HANDLE)

            # A second disable does not remove again.
            self.assertIsNone(torch.nn.attention.enable_cudnn_sdp_python(False))
            self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), False)
            self.assertEqual(handle.remove_calls, 1)

            # Re-enable after disable creates a fresh handle and reports True again.
            self.assertIsNone(torch.nn.attention.enable_cudnn_sdp_python(True))
            self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), True)
            self.assertEqual(frontend.install_calls, 2)
            second_handle = frontend.handles[1]
            self.assertIs(_cudnn._ACTIVE_HANDLE, second_handle)
            self.assertIsNone(torch.nn.attention.enable_cudnn_sdp_python(False))
            self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), False)
            self.assertEqual(second_handle.remove_calls, 1)
        self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), False)

    def test_cudnn_sdp_python_enabled_preserved_when_remove_fails(self):
        """If handle.remove() fails, query stays True and disable can be retried."""
        frontend = _FakeFrontend(handle_factory=lambda: _FakeOverridesHandle(fail_first_remove=True))
        with self._patch_frontend(frontend):
            self.assertIsNone(torch.nn.attention.enable_cudnn_sdp_python(True))
            self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), True)
            handle = frontend.handles[0]
            with self.assertRaisesRegex(RuntimeError, "simulated remove failure"):
                torch.nn.attention.enable_cudnn_sdp_python(False)
            self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), True)
            self.assertIs(_cudnn._ACTIVE_HANDLE, handle)
            self.assertEqual(handle.remove_calls, 1)
            self.assertIsNone(torch.nn.attention.enable_cudnn_sdp_python(False))
            self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), False)
            self.assertEqual(handle.remove_calls, 2)

    def test_cudnn_sdp_python_enabled_falsey_handle_tracks_state(self):
        """A falsey handle with callable remove still counts as enabled and is cleaned up."""
        frontend = _FakeFrontend(handle_factory=_FalseyHandle)
        with self._patch_frontend(frontend):
            self.assertIsNone(torch.nn.attention.enable_cudnn_sdp_python(True))
            handle = frontend.handles[0]
            self.assertFalse(bool(handle))
            self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), True)
            self.assertIs(_cudnn._ACTIVE_HANDLE, handle)
            self.assertIsNone(torch.nn.attention.enable_cudnn_sdp_python(False))
            self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), False)
            self.assertEqual(handle.remove_calls, 1)
            self.assertIsNone(_cudnn._ACTIVE_HANDLE)

    def test_cudnn_sdp_python_enabled_real_call_without_dependency(self):
        """Real environment contract: missing package vs present-but-unusable vs usable."""
        spec = self._cudnn_package_spec()
        if spec is None:
            regex = r"nvidia-cudnn-frontend>=1\.32\.3.*no 'cudnn' package is installed"
            with self.assertRaisesRegex(ModuleNotFoundError, regex):
                torch.nn.attention.enable_cudnn_sdp_python(True)
            self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), False)
        else:
            try:
                result = torch.nn.attention.enable_cudnn_sdp_python(True)
            except (ImportError, OSError, RuntimeError) as exc:
                # The package exists but cannot be loaded/installed; enable must
                # propagate the underlying error and leave the switch off.
                self.assertTrue(str(exc))
                self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), False)
            else:
                self.assertTrue(torch.nn.attention.is_cudnn_sdp_python_available())
                self.assertIsNone(result)
                self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), True)
                self.assertIsNone(torch.nn.attention.enable_cudnn_sdp_python(False))
                self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), False)

    def test_cudnn_sdp_python_enabled_rejects_non_bool_enable_args(self):
        """Non-bool enable args raise TypeError and never alter the switch."""
        for bad in (1, 0, None, "True", [], ()):
            with self.subTest(enabled=bad):
                with self.assertRaisesRegex(TypeError, f"enabled must be a bool, got {type(bad).__name__}"):
                    torch.nn.attention.enable_cudnn_sdp_python(bad)
                self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), False)
        frontend = _FakeFrontend()
        with self._patch_frontend(frontend):
            self.assertIsNone(torch.nn.attention.enable_cudnn_sdp_python(True))
            self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), True)
            with self.assertRaisesRegex(TypeError, "enabled must be a bool, got int"):
                torch.nn.attention.enable_cudnn_sdp_python(1)
            self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), True)
            self.assertEqual(frontend.handles[0].remove_calls, 0)
            self.assertIsNone(torch.nn.attention.enable_cudnn_sdp_python(False))
            self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), False)

    def test_cudnn_sdp_python_enabled_false_for_low_or_invalid_frontend_version(self):
        """Version below 1.32.3 or unparsable version keeps switch off and skips provider import."""
        regex = r"nvidia-cudnn-frontend>=1\.32\.3 is required"
        for bad_version in ("1.32.2", "not-a-version"):
            frontend = _FakeFrontend(version=bad_version)
            with self.subTest(version=bad_version):
                with self._patch_frontend(frontend):
                    with self.assertRaisesRegex(RuntimeError, regex):
                        torch.nn.attention.enable_cudnn_sdp_python(True)
                    self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), False)
                    self.assertEqual(frontend.install_calls, 0)
                    self.assertEqual(frontend.imported, ["cudnn"])
                    self.assertIsNone(_cudnn._ACTIVE_HANDLE)

    def test_cudnn_sdp_python_enabled_false_for_missing_or_non_string_version(self):
        """Missing or non-string __version__ raises RuntimeError before importing provider."""
        regex = r"nvidia-cudnn-frontend>=1\.32\.3 is required"
        for label, version in (("missing", _MISSING), ("int", 1323), ("none", None)):
            frontend = _FakeFrontend(version=version)
            with self.subTest(version=label):
                with self._patch_frontend(frontend):
                    with self.assertRaisesRegex(RuntimeError, regex):
                        torch.nn.attention.enable_cudnn_sdp_python(True)
                    self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), False)
                    self.assertEqual(frontend.imported, ["cudnn"])
                    self.assertEqual(frontend.install_calls, 0)
                    self.assertIsNone(_cudnn._ACTIVE_HANDLE)

    def test_cudnn_sdp_python_enabled_missing_package_converted_error(self):
        """Missing cudnn import error is converted with __cause__ preserved, independent of host."""
        original = ModuleNotFoundError("No module named 'cudnn'", name="cudnn")
        frontend = _FakeFrontend(package_error=original)
        with self._patch_frontend(frontend):
            with self.assertRaises(ModuleNotFoundError) as ctx:
                torch.nn.attention.enable_cudnn_sdp_python(True)
            exc = ctx.exception
            self.assertEqual(exc.name, "cudnn")
            regex = r"nvidia-cudnn-frontend>=1\.32\.3.*no 'cudnn' package is installed"
            self.assertRegex(str(exc), regex)
            self.assertIs(exc.__cause__, original)
            self.assertEqual(frontend.imported, ["cudnn"])
            self.assertEqual(frontend.install_calls, 0)
            self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), False)
            self.assertIsNone(_cudnn._ACTIVE_HANDLE)

    def test_cudnn_sdp_python_enabled_false_for_bad_handle(self):
        """Missing or non-callable remove on provider handle raises TypeError, switch stays off."""
        cases = (
            ("missing_remove", _BadHandle),
            ("remove_none", lambda: _RemoveAttributeHandle(None)),
            ("remove_int", lambda: _RemoveAttributeHandle(123)),
        )
        for label, factory in cases:
            frontend = _FakeFrontend(handle_factory=factory)
            with self.subTest(case=label):
                with self._patch_frontend(frontend):
                    with self.assertRaisesRegex(TypeError, r"no remove\(\)"):
                        torch.nn.attention.enable_cudnn_sdp_python(True)
                    self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), False)
                    self.assertEqual(frontend.install_calls, 1)
                    self.assertIsNone(_cudnn._ACTIVE_HANDLE)

    def test_cudnn_sdp_python_enabled_false_when_cudnn_package_import_fails(self):
        """Errors while importing the cudnn package propagate unchanged and keep switch off."""
        nested = ModuleNotFoundError("No module named 'cudnn._vendor'", name="cudnn._vendor")
        errors = (nested, ImportError("cudnn shared library missing"), OSError("cudnn load failed"))
        for error in errors:
            frontend = _FakeFrontend(package_error=error)
            with self.subTest(error=type(error).__name__):
                with self._patch_frontend(frontend):
                    with self.assertRaises(type(error)) as ctx:
                        torch.nn.attention.enable_cudnn_sdp_python(True)
                    self.assertIs(ctx.exception, error)
                    if isinstance(error, ModuleNotFoundError):
                        self.assertEqual(ctx.exception.name, "cudnn._vendor")
                    self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), False)
                    self.assertEqual(frontend.imported, ["cudnn"])
                    self.assertEqual(frontend.install_calls, 0)
                    self.assertIsNone(_cudnn._ACTIVE_HANDLE)

    def test_cudnn_sdp_python_enabled_false_when_provider_import_fails(self):
        """Provider import error propagates and leaves the switch off."""
        frontend = _FakeFrontend(provider_error=ImportError("missing native library"))
        with self._patch_frontend(frontend):
            with self.assertRaisesRegex(ImportError, "missing native library"):
                torch.nn.attention.enable_cudnn_sdp_python(True)
            self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), False)
            self.assertEqual(frontend.imported, ["cudnn", "cudnn.torch"])
            self.assertEqual(frontend.install_calls, 0)
            self.assertIsNone(_cudnn._ACTIVE_HANDLE)

    def test_cudnn_sdp_python_enabled_false_when_provider_missing_install_hook(self):
        """Provider without install_sdpa_overrides raises AttributeError and keeps switch off."""
        frontend = _FakeFrontend(omit_install=True)
        with self._patch_frontend(frontend):
            with self.assertRaises(AttributeError):
                torch.nn.attention.enable_cudnn_sdp_python(True)
            self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), False)
            self.assertEqual(frontend.imported, ["cudnn", "cudnn.torch"])
            self.assertEqual(frontend.install_calls, 0)
            self.assertIsNone(_cudnn._ACTIVE_HANDLE)

    def test_cudnn_sdp_python_enabled_false_when_install_hook_not_callable(self):
        """Non-callable install_sdpa_overrides raises TypeError without invoking it."""
        for label, value in (("none", None), ("int", 123)):
            frontend = _FakeFrontend(install_value=value)
            with self.subTest(install_value=label):
                with self._patch_frontend(frontend):
                    with self.assertRaisesRegex(TypeError, "not callable"):
                        torch.nn.attention.enable_cudnn_sdp_python(True)
                    self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), False)
                    self.assertEqual(frontend.imported, ["cudnn", "cudnn.torch"])
                    self.assertEqual(frontend.install_calls, 0)
                    self.assertEqual(frontend.handles, [])
                    self.assertIsNone(_cudnn._ACTIVE_HANDLE)

    def test_cudnn_sdp_python_enabled_false_when_install_hook_raises(self):
        """Error from install_sdpa_overrides propagates and leaves the switch off."""
        error = RuntimeError("simulated install failure")
        frontend = _FakeFrontend(install_error=error)
        with self._patch_frontend(frontend):
            with self.assertRaises(RuntimeError) as ctx:
                torch.nn.attention.enable_cudnn_sdp_python(True)
            self.assertIs(ctx.exception, error)
            self.assertIs(torch.nn.attention.cudnn_sdp_python_enabled(), False)
            self.assertEqual(frontend.imported, ["cudnn", "cudnn.torch"])
            self.assertEqual(frontend.install_calls, 1)
            self.assertEqual(frontend.handles, [])
            self.assertIsNone(_cudnn._ACTIVE_HANDLE)


if __name__ == "__main__":
    run_tests()
