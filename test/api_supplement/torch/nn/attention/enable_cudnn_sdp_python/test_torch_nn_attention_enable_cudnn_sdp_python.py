# -*- coding: utf-8 -*-
"""测试目的：验证 torch.nn.attention.enable_cudnn_sdp_python 接口功能正确性
API 名称：torch.nn.attention.enable_cudnn_sdp_python
API 签名：enable_cudnn_sdp_python(enabled: bool) -> None

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
|---|---|---|
| 空/非空 | 缺参调用被拒，传入 bool 正常执行 | 已覆盖 |
| 枚举选项 | True/False 两种开关取值 | 已覆盖 |
| 参数类型 | 接受 bool；非 bool 抛 TypeError 且状态不变 | 已覆盖 |
| 传参与不传参 | 支持位置参数和 enabled= 关键字；缺参、多参、错关键字被拒 | 已覆盖 |
| 等价类/边界值 | 版本边界、幂等往返、失败后状态保持可重试 | 已覆盖 |
| 正常传参场景 | True 安装并启用，False 移除并关闭，关闭态 False 无副作用 | 已覆盖 |
| 异常传参场景 | 依赖缺失、启用失败、关闭失败与重试 | 已覆盖 |
| 混合设备类型 | 只维护全局开关，不接收 Tensor | 未覆盖 |

未覆盖项及原因：
- 混合设备类型：只维护全局开关，不接收 Tensor，没有设备输入场景。
"""
import contextlib
import importlib
import os
import sys
import tempfile
import unittest
from unittest import mock

import torch

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"

# Only probe devices when these supplement tests actually run; default CI
# collection is skipped by the class-level skipUnless, so no torch_npu import
# or device initialization is performed there and DEVICE_NAME stays 'cpu'.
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
    import sys as _sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=_sys.argv)


# Older torch builds (for example some CI wheels) do not provide the cuDNN SDPA
# Python APIs yet. Keep this module importable so test collection succeeds and
# the test class is skipped with an explicit reason instead of an ImportError.
_CUDNN_SDP_API_SKIP_REASON = (
    "torch.nn.attention cuDNN SDPA Python APIs are unavailable in this torch build"
)
try:
    from torch.nn.attention import (  # noqa: E402
        cudnn_sdp_python_enabled,
        enable_cudnn_sdp_python,
        is_cudnn_sdp_python_available,
    )
    from torch.nn.attention import _cudnn  # noqa: E402
except ImportError as exc:
    _cudnn = None
    cudnn_sdp_python_enabled = None
    enable_cudnn_sdp_python = None
    is_cudnn_sdp_python_available = None
    API_AVAILABLE = False
    API_SKIP_REASON = f"{_CUDNN_SDP_API_SKIP_REASON}: {exc}"
else:
    API_AVAILABLE = (
        callable(cudnn_sdp_python_enabled)
        and callable(enable_cudnn_sdp_python)
        and callable(is_cudnn_sdp_python_available)
    )
    API_SKIP_REASON = _CUDNN_SDP_API_SKIP_REASON


_UNSET = object()
_MISSING_DEPENDENCY_MESSAGE = (
    "nvidia-cudnn-frontend>=1.32.3 is required, "
    "but no 'cudnn' package is installed"
)
_VERSION_MESSAGE_TEMPLATE = (
    "nvidia-cudnn-frontend>=1.32.3 is required; "
    "'cudnn.torch' comes from version {}"
)

_SUCCESS_PROVIDER = '''
class _Handle:
    def __init__(self):
        self.remove_calls = 0

    def remove(self):
        self.remove_calls += 1


CALLS = []


def install_sdpa_overrides():
    handle = _Handle()
    CALLS.append(handle)
    return handle
'''

_UNEXPECTED_IMPORT_PROVIDER = (
    'raise AssertionError("cudnn.torch must not be imported")\n'
)

_IMPORT_ERROR_PROVIDER = 'raise ImportError("native library missing")\n'

_NO_REMOVE_PROVIDER = '''
class _NoRemove:
    def __repr__(self):
        return "<no-remove-handle>"


class _Handle:
    def __init__(self):
        self.remove_calls = 0

    def remove(self):
        self.remove_calls += 1


CALLS = []


def install_sdpa_overrides():
    handle = _NoRemove() if not CALLS else _Handle()
    CALLS.append(handle)
    return handle
'''

_NOT_CALLABLE_REMOVE_PROVIDER = '''
class _HandleRemoveNone:
    def __init__(self):
        self.remove = None

    def __repr__(self):
        return "<handle-remove-none>"


class _HandleRemoveInt:
    def __init__(self):
        self.remove = 5

    def __repr__(self):
        return "<handle-remove-int>"


class _Handle:
    def __init__(self):
        self.remove_calls = 0

    def remove(self):
        self.remove_calls += 1


CALLS = []


def install_sdpa_overrides():
    if len(CALLS) == 0:
        handle = _HandleRemoveNone()
    elif len(CALLS) == 1:
        handle = _HandleRemoveInt()
    elif len(CALLS) == 2:
        handle = 7
    else:
        handle = _Handle()
    CALLS.append(handle)
    return handle
'''

_INSTALL_ERROR_PROVIDER = '''
class _Handle:
    def __init__(self):
        self.remove_calls = 0

    def remove(self):
        self.remove_calls += 1


CALLS = []


def install_sdpa_overrides():
    if not CALLS:
        CALLS.append("failed")
        raise RuntimeError("install failed")
    handle = _Handle()
    CALLS.append(handle)
    return handle
'''

_FAILING_REMOVE_PROVIDER = '''
class _Handle:
    def __init__(self):
        self.remove_calls = 0
        self.fail_once = True

    def remove(self):
        self.remove_calls += 1
        if self.fail_once:
            self.fail_once = False
            raise RuntimeError("remove failed")


CALLS = []


def install_sdpa_overrides():
    handle = _Handle()
    CALLS.append(handle)
    return handle
'''


def _disable_active_cudnn_sdp_handle():
    """Remove any installed overrides and clear the module handle safely."""
    try:
        _cudnn.disable()
    except Exception:
        _cudnn._ACTIVE_HANDLE = None


def _restore_cudnn_sdp_handle(saved_handle):
    """Clean up test-installed overrides, then reinstall a pre-test handle."""
    _disable_active_cudnn_sdp_handle()
    if saved_handle is not None:
        enable_cudnn_sdp_python(True)


@contextlib.contextmanager
def _fake_cudnn_frontend(version, provider_source, init_source=None):
    """Provide a temporary cudnn/cudnn.torch package and restore all state."""
    saved_active = _cudnn._ACTIVE_HANDLE
    saved_modules = {}
    for name in ("cudnn", "cudnn.torch"):
        saved_modules[name] = sys.modules.get(name)
        sys.modules.pop(name, None)
    with tempfile.TemporaryDirectory() as root:
        package_dir = os.path.join(root, "cudnn")
        os.makedirs(package_dir)
        init_path = os.path.join(package_dir, "__init__.py")
        with open(init_path, "w", encoding="utf-8") as handle:
            if init_source is not None:
                handle.write(init_source)
            elif version is not _UNSET:
                handle.write(f"__version__ = {version!r}\n")
        if provider_source is not None:
            provider_path = os.path.join(package_dir, "torch.py")
            with open(provider_path, "w", encoding="utf-8") as handle:
                handle.write(provider_source)
        sys.path.insert(0, root)
        importlib.invalidate_caches()
        try:
            yield
        finally:
            sys.path.remove(root)
            for name in ("cudnn", "cudnn.torch"):
                sys.modules.pop(name, None)
                if saved_modules[name] is not None:
                    sys.modules[name] = saved_modules[name]
            _restore_cudnn_sdp_handle(saved_active)
            importlib.invalidate_caches()


@unittest.skipUnless(API_AVAILABLE, API_SKIP_REASON)
@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestAttentionEnableCudnnSdpPython(TestCase):
    """Test cases for torch.nn.attention.enable_cudnn_sdp_python (device independent)."""

    @classmethod
    def setUpClass(cls):
        # This pure Python global-switch API never runs on a device. Replacing
        # setUpClass avoids the base class device setup on accelerator-less
        # hosts; the class runs with or without torch_npu installed.
        cls.npu_device = None

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self._saved_active_handle = _cudnn._ACTIVE_HANDLE
        if self._saved_active_handle is not None:
            _cudnn.disable()

    def tearDown(self):
        # Clean up any handle a failed test may have left behind and reinstall
        # a pre-test active handle through the public API.
        try:
            _restore_cudnn_sdp_handle(self._saved_active_handle)
        finally:
            super().tearDown()

    def _assert_missing_dependency_error(self, context):
        exc = context.exception
        self.assertIsInstance(exc, ModuleNotFoundError)
        self.assertEqual(exc.name, "cudnn")
        self.assertEqual(str(exc), _MISSING_DEPENDENCY_MESSAGE)
        self.assertIsInstance(exc.__cause__, ModuleNotFoundError)

    # ------------------------------------------------------------------
    # Disabled / default path
    # ------------------------------------------------------------------

    def test_enable_false_no_frontend_import(self):
        """enable(False) when disabled is a no-op and does not touch the frontend."""
        with _fake_cudnn_frontend("0.0.1", _UNEXPECTED_IMPORT_PROVIDER):
            self.assertIs(cudnn_sdp_python_enabled(), False)
            self.assertIsNone(enable_cudnn_sdp_python(False))
            self.assertIs(cudnn_sdp_python_enabled(), False)
            self.assertNotIn("cudnn", sys.modules)
            self.assertNotIn("cudnn.torch", sys.modules)
            # Repeated disable must stay idempotent.
            self.assertIsNone(enable_cudnn_sdp_python(False))
            self.assertIs(cudnn_sdp_python_enabled(), False)
            self.assertNotIn("cudnn", sys.modules)
            self.assertNotIn("cudnn.torch", sys.modules)

    # ------------------------------------------------------------------
    # Real environment call and missing dependency contract
    # ------------------------------------------------------------------

    def test_real_env_contract(self):
        """Real public call matches the installed frontend availability contract."""
        available = is_cudnn_sdp_python_available()
        if not available:
            if importlib.util.find_spec("cudnn") is None:
                with self.assertRaises(ModuleNotFoundError) as ctx:
                    enable_cudnn_sdp_python(True)
                self._assert_missing_dependency_error(ctx)
                self.assertIs(cudnn_sdp_python_enabled(), False)
            else:
                # A cudnn package exists on disk but is not usable. Snapshot
                # the cudnn namespace so any import done below is cleaned up.
                saved_cudnn_modules = {
                    name: module for name, module in sys.modules.items()
                    if name == "cudnn" or name.startswith("cudnn.")
                }
                saved_active = _cudnn._ACTIVE_HANDLE
                try:
                    direct_error = None
                    try:
                        package = importlib.import_module("cudnn")
                    except Exception as exc:
                        direct_error = exc
                    if direct_error is None:
                        # Mirror PyTorch 2.16: version is checked before
                        # cudnn.torch is imported. A version mismatch raises
                        # RuntimeError; a satisfying version with no provider
                        # raises ModuleNotFoundError for cudnn.torch.
                        from torch._vendor.packaging.version import (
                            InvalidVersion,
                            Version,
                        )
                        found = getattr(package, "__version__", None)
                        try:
                            version_ok = (
                                isinstance(found, str)
                                and Version(found) >= Version("1.32.3")
                            )
                        except InvalidVersion:
                            version_ok = False
                        if not version_ok:
                            with self.assertRaises(RuntimeError) as ctx:
                                enable_cudnn_sdp_python(True)
                            self.assertNotIsInstance(ctx.exception, ModuleNotFoundError)
                            self.assertEqual(
                                str(ctx.exception),
                                _VERSION_MESSAGE_TEMPLATE.format(found),
                            )
                        else:
                            with self.assertRaises(ModuleNotFoundError) as ctx:
                                enable_cudnn_sdp_python(True)
                            self.assertEqual(ctx.exception.name, "cudnn.torch")
                            self.assertEqual(
                                str(ctx.exception),
                                "No module named 'cudnn.torch'",
                            )
                    else:
                        # The package itself fails to import: the underlying
                        # exception type and message propagate unchanged.
                        with self.assertRaises(type(direct_error)) as ctx:
                            enable_cudnn_sdp_python(True)
                        self.assertIs(type(ctx.exception), type(direct_error))
                        self.assertEqual(str(ctx.exception), str(direct_error))
                    self.assertIs(cudnn_sdp_python_enabled(), False)
                finally:
                    for name in list(sys.modules):
                        if name == "cudnn" or name.startswith("cudnn."):
                            sys.modules.pop(name, None)
                    sys.modules.update(saved_cudnn_modules)
                    _restore_cudnn_sdp_handle(saved_active)
        else:
            try:
                result = enable_cudnn_sdp_python(True)
            except RuntimeError as exc:
                self.assertIn("nvidia-cudnn-frontend>=1.32.3 is required;", str(exc))
                self.assertIs(cudnn_sdp_python_enabled(), False)
            else:
                self.assertIsNone(result)
                self.assertIs(cudnn_sdp_python_enabled(), True)
                self.assertIsNone(enable_cudnn_sdp_python(False))
                self.assertIs(cudnn_sdp_python_enabled(), False)

    def test_missing_dependency_controlled(self):
        """Absent cudnn package raises the exact official error without state pollution."""
        with mock.patch.dict(sys.modules, {"cudnn": None}):
            for _ in range(2):
                with self.assertRaises(ModuleNotFoundError) as ctx:
                    enable_cudnn_sdp_python(True)
                self._assert_missing_dependency_error(ctx)
                self.assertIs(cudnn_sdp_python_enabled(), False)
            self.assertIsNone(enable_cudnn_sdp_python(False))
            self.assertIs(cudnn_sdp_python_enabled(), False)

    # ------------------------------------------------------------------
    # Argument validation
    # ------------------------------------------------------------------

    def test_non_bool_type_error(self):
        """Non-bool values raise the exact TypeError and leave the switch off."""
        invalid_values = [0, 1, "true", None, 1.0, [], ()]
        for value in invalid_values:
            with self.subTest(value=value):
                with self.assertRaises(TypeError) as ctx:
                    enable_cudnn_sdp_python(value)
                self.assertEqual(
                    str(ctx.exception),
                    f"enabled must be a bool, got {type(value).__name__}",
                )
                self.assertIs(cudnn_sdp_python_enabled(), False)

    def test_non_bool_error_does_not_change_enabled_state(self):
        """Type validation failure while enabled keeps the installed handle alive."""
        with _fake_cudnn_frontend("1.32.3", _SUCCESS_PROVIDER):
            self.assertIsNone(enable_cudnn_sdp_python(True))
            self.assertIs(cudnn_sdp_python_enabled(), True)
            for value in (0, "False", None):
                with self.assertRaises(TypeError):
                    enable_cudnn_sdp_python(value)
                self.assertIs(cudnn_sdp_python_enabled(), True)
            provider = sys.modules["cudnn.torch"]
            self.assertEqual(len(provider.CALLS), 1)
            self.assertIsNone(enable_cudnn_sdp_python(False))
            self.assertIs(cudnn_sdp_python_enabled(), False)

    def test_signature_keyword_and_missing_arg(self):
        """enabled is a required positional-or-keyword bool argument with no default."""
        with _fake_cudnn_frontend("1.32.3", _SUCCESS_PROVIDER):
            self.assertIsNone(enable_cudnn_sdp_python(enabled=True))
            self.assertIs(cudnn_sdp_python_enabled(), True)
            self.assertIsNone(enable_cudnn_sdp_python(enabled=False))
            self.assertIs(cudnn_sdp_python_enabled(), False)
        with self.assertRaises(TypeError):
            enable_cudnn_sdp_python()
        with self.assertRaises(TypeError):
            enable_cudnn_sdp_python(True, False)
        with self.assertRaises(TypeError):
            enable_cudnn_sdp_python(enable=True)

    # ------------------------------------------------------------------
    # Successful frontend lifecycle (temporary fake dependency)
    # ------------------------------------------------------------------

    def test_valid_frontend_enable_disable(self):
        """enable(True) installs the frontend handle; enable(False) removes it."""
        with _fake_cudnn_frontend("1.32.3", _SUCCESS_PROVIDER):
            self.assertIs(cudnn_sdp_python_enabled(), False)
            self.assertIsNone(enable_cudnn_sdp_python(True))
            self.assertIs(cudnn_sdp_python_enabled(), True)
            provider = sys.modules["cudnn.torch"]
            self.assertEqual(len(provider.CALLS), 1)
            handle = provider.CALLS[0]
            self.assertEqual(handle.remove_calls, 0)
            self.assertIsNone(enable_cudnn_sdp_python(False))
            self.assertIs(cudnn_sdp_python_enabled(), False)
            self.assertEqual(handle.remove_calls, 1)

    def test_idempotent_and_roundtrip(self):
        """Repeated enable/disable calls are idempotent and re-enable works."""
        with _fake_cudnn_frontend("1.32.3", _SUCCESS_PROVIDER):
            self.assertIsNone(enable_cudnn_sdp_python(True))
            self.assertIsNone(enable_cudnn_sdp_python(True))
            self.assertIs(cudnn_sdp_python_enabled(), True)
            provider = sys.modules["cudnn.torch"]
            self.assertEqual(len(provider.CALLS), 1)
            first_handle = provider.CALLS[0]
            self.assertEqual(first_handle.remove_calls, 0)
            self.assertIsNone(enable_cudnn_sdp_python(False))
            self.assertIsNone(enable_cudnn_sdp_python(False))
            self.assertIs(cudnn_sdp_python_enabled(), False)
            self.assertEqual(first_handle.remove_calls, 1)
            self.assertIsNone(enable_cudnn_sdp_python(True))
            self.assertIs(cudnn_sdp_python_enabled(), True)
            self.assertEqual(len(provider.CALLS), 2)
            second_handle = provider.CALLS[1]
            self.assertIsNot(second_handle, first_handle)
            self.assertIsNone(enable_cudnn_sdp_python(False))
            self.assertIs(cudnn_sdp_python_enabled(), False)
            self.assertEqual(second_handle.remove_calls, 1)
            self.assertEqual(first_handle.remove_calls, 1)

    def test_idempotent_after_frontend_sabotage(self):
        """Once enabled, enable(True) early-returns without rechecking the frontend."""
        with _fake_cudnn_frontend("1.32.3", _SUCCESS_PROVIDER):
            self.assertIsNone(enable_cudnn_sdp_python(True))
            self.assertIs(cudnn_sdp_python_enabled(), True)
            provider = sys.modules["cudnn.torch"]
            handle = provider.CALLS[0]
            # Break the installed package version and remove the provider module.
            sys.modules["cudnn"].__version__ = "0.0.1"
            del sys.modules["cudnn.torch"]
            self.assertIsNone(enable_cudnn_sdp_python(True))
            self.assertIs(cudnn_sdp_python_enabled(), True)
            self.assertEqual(len(provider.CALLS), 1)
            self.assertEqual(handle.remove_calls, 0)
            # Even a missing parent package must not be re-validated.
            sys.modules["cudnn"] = None
            self.assertIsNone(enable_cudnn_sdp_python(True))
            self.assertIs(cudnn_sdp_python_enabled(), True)
            self.assertEqual(len(provider.CALLS), 1)
            self.assertIsNone(enable_cudnn_sdp_python(False))
            self.assertIs(cudnn_sdp_python_enabled(), False)
            self.assertEqual(handle.remove_calls, 1)

    # ------------------------------------------------------------------
    # Version rejection and boundary
    # ------------------------------------------------------------------

    def test_old_version_rejected_before_provider_import(self):
        """Availability ignores versions; enable rejects old version before provider."""
        with _fake_cudnn_frontend("1.32.2", _UNEXPECTED_IMPORT_PROVIDER):
            self.assertIs(is_cudnn_sdp_python_available(), True)
            self.assertIn("cudnn", sys.modules)
            self.assertNotIn("cudnn.torch", sys.modules)
            with self.assertRaises(RuntimeError) as ctx:
                enable_cudnn_sdp_python(True)
            self.assertEqual(
                str(ctx.exception),
                _VERSION_MESSAGE_TEMPLATE.format("1.32.2"),
            )
            self.assertIs(cudnn_sdp_python_enabled(), False)
            self.assertNotIn("cudnn.torch", sys.modules)

    def test_missing_or_invalid_version_rejected(self):
        """Missing/unparsable/prerelease versions are rejected after availability query."""
        cases = [
            (_UNSET, "None"),
            ("not-a-version", "not-a-version"),
            (1.32, "1.32"),
            ("1.32.3rc1", "1.32.3rc1"),
        ]
        for version, display in cases:
            with self.subTest(version=display):
                with _fake_cudnn_frontend(version, _UNEXPECTED_IMPORT_PROVIDER):
                    self.assertIs(is_cudnn_sdp_python_available(), True)
                    self.assertIn("cudnn", sys.modules)
                    self.assertNotIn("cudnn.torch", sys.modules)
                    with self.assertRaises(RuntimeError) as ctx:
                        enable_cudnn_sdp_python(True)
                    self.assertEqual(
                        str(ctx.exception),
                        _VERSION_MESSAGE_TEMPLATE.format(display),
                    )
                    self.assertIs(cudnn_sdp_python_enabled(), False)
                    self.assertNotIn("cudnn.torch", sys.modules)

    def test_version_boundary_postrelease_accepted(self):
        """A post-release of the minimum version satisfies the >=1.32.3 gate."""
        with _fake_cudnn_frontend("1.32.3.post1", _SUCCESS_PROVIDER):
            self.assertIs(is_cudnn_sdp_python_available(), True)
            self.assertNotIn("cudnn.torch", sys.modules)
            self.assertIsNone(enable_cudnn_sdp_python(True))
            self.assertIs(cudnn_sdp_python_enabled(), True)
            provider = sys.modules["cudnn.torch"]
            self.assertEqual(len(provider.CALLS), 1)
            handle = provider.CALLS[0]
            self.assertIsNone(enable_cudnn_sdp_python(False))
            self.assertIs(cudnn_sdp_python_enabled(), False)
            self.assertEqual(handle.remove_calls, 1)

    # ------------------------------------------------------------------
    # Dependency import and provider failure paths
    # ------------------------------------------------------------------

    def test_package_import_errors_propagate(self):
        """cudnn package import failures propagate unchanged and keep switch off."""
        cases = [
            (
                'raise ImportError("cudnn native library missing")\n',
                ImportError,
                "cudnn native library missing",
            ),
            (
                'raise OSError("cannot load libcudnn.so")\n',
                OSError,
                "cannot load libcudnn.so",
            ),
            (
                'raise ModuleNotFoundError("No module named \'cudnn_internal\'", '
                'name="cudnn_internal")\n',
                ModuleNotFoundError,
                "No module named 'cudnn_internal'",
            ),
        ]
        for init_source, error_type, message in cases:
            with self.subTest(error_type=error_type.__name__, message=message):
                with _fake_cudnn_frontend(_UNSET, None, init_source=init_source):
                    self.assertIs(is_cudnn_sdp_python_available(), False)
                    self.assertNotIn("cudnn.torch", sys.modules)
                    for _ in range(2):
                        with self.assertRaises(error_type) as ctx:
                            enable_cudnn_sdp_python(True)
                        self.assertIs(type(ctx.exception), error_type)
                        self.assertEqual(str(ctx.exception), message)
                        if error_type is ModuleNotFoundError:
                            self.assertEqual(ctx.exception.name, "cudnn_internal")
                        self.assertIs(cudnn_sdp_python_enabled(), False)
                        self.assertIs(is_cudnn_sdp_python_available(), False)
                        self.assertNotIn("cudnn.torch", sys.modules)

    def test_package_without_torch_module_raises_module_not_found(self):
        """A cudnn package lacking cudnn.torch raises ModuleNotFoundError for it."""
        with _fake_cudnn_frontend("1.32.3", None):
            self.assertIs(is_cudnn_sdp_python_available(), False)
            with self.assertRaises(ModuleNotFoundError) as ctx:
                enable_cudnn_sdp_python(True)
            self.assertEqual(ctx.exception.name, "cudnn.torch")
            self.assertIn("cudnn.torch", str(ctx.exception))
            self.assertIs(cudnn_sdp_python_enabled(), False)
            with self.assertRaises(ModuleNotFoundError) as second_ctx:
                enable_cudnn_sdp_python(True)
            self.assertEqual(second_ctx.exception.name, "cudnn.torch")
            self.assertIn("cudnn.torch", str(second_ctx.exception))
            self.assertIs(cudnn_sdp_python_enabled(), False)

    def test_provider_import_error_propagates(self):
        """An installed frontend whose import fails surfaces the underlying error."""
        with _fake_cudnn_frontend("1.32.3", _IMPORT_ERROR_PROVIDER):
            for _ in range(2):
                with self.assertRaises(ImportError) as ctx:
                    enable_cudnn_sdp_python(True)
                self.assertEqual(str(ctx.exception), "native library missing")
                self.assertIs(cudnn_sdp_python_enabled(), False)

    def test_provider_missing_install_function_raises_attribute_error(self):
        """A provider without install_sdpa_overrides raises AttributeError."""
        with _fake_cudnn_frontend("1.32.3", "VALUE = 1\n"):
            with self.assertRaises(AttributeError) as ctx:
                enable_cudnn_sdp_python(True)
            self.assertIn("install_sdpa_overrides", str(ctx.exception))
            self.assertIn("cudnn.torch", sys.modules)
            self.assertIs(cudnn_sdp_python_enabled(), False)

    def test_install_function_error_propagates_and_retry(self):
        """An exception from install_sdpa_overrides propagates and stays retryable."""
        with _fake_cudnn_frontend("1.32.3", _INSTALL_ERROR_PROVIDER):
            with self.assertRaises(RuntimeError) as ctx:
                enable_cudnn_sdp_python(True)
            self.assertEqual(str(ctx.exception), "install failed")
            self.assertIs(cudnn_sdp_python_enabled(), False)
            provider = sys.modules["cudnn.torch"]
            self.assertEqual(len(provider.CALLS), 1)
            self.assertIsNone(enable_cudnn_sdp_python(True))
            self.assertIs(cudnn_sdp_python_enabled(), True)
            self.assertEqual(len(provider.CALLS), 2)
            handle = provider.CALLS[1]
            self.assertIsNone(enable_cudnn_sdp_python(False))
            self.assertIs(cudnn_sdp_python_enabled(), False)
            self.assertEqual(handle.remove_calls, 1)

    # ------------------------------------------------------------------
    # Handle contract failure paths
    # ------------------------------------------------------------------

    def test_handle_without_remove_type_error_and_retry(self):
        """A handle lacking remove() raises TypeError and leaves the switch retryable."""
        with _fake_cudnn_frontend("1.32.3", _NO_REMOVE_PROVIDER):
            with self.assertRaises(TypeError) as ctx:
                enable_cudnn_sdp_python(True)
            self.assertEqual(
                str(ctx.exception),
                "cudnn.torch.install_sdpa_overrides() returned <no-remove-handle>, "
                "which has no remove() to undo it",
            )
            self.assertIs(cudnn_sdp_python_enabled(), False)
            provider = sys.modules["cudnn.torch"]
            self.assertEqual(len(provider.CALLS), 1)
            self.assertFalse(hasattr(provider.CALLS[0], "remove"))
            # Failure did not poison global state: a valid handle now installs.
            self.assertIsNone(enable_cudnn_sdp_python(True))
            self.assertIs(cudnn_sdp_python_enabled(), True)
            self.assertEqual(len(provider.CALLS), 2)
            second_handle = provider.CALLS[1]
            self.assertIsNone(enable_cudnn_sdp_python(False))
            self.assertIs(cudnn_sdp_python_enabled(), False)
            self.assertEqual(second_handle.remove_calls, 1)

    def test_handle_remove_not_callable_type_error_and_retry(self):
        """Non-callable remove() and integer handles raise TypeError, then retry works."""
        expected_messages = [
            "cudnn.torch.install_sdpa_overrides() returned <handle-remove-none>, "
            "which has no remove() to undo it",
            "cudnn.torch.install_sdpa_overrides() returned <handle-remove-int>, "
            "which has no remove() to undo it",
            "cudnn.torch.install_sdpa_overrides() returned 7, "
            "which has no remove() to undo it",
        ]
        with _fake_cudnn_frontend("1.32.3", _NOT_CALLABLE_REMOVE_PROVIDER):
            for expected in expected_messages:
                with self.assertRaises(TypeError) as ctx:
                    enable_cudnn_sdp_python(True)
                self.assertEqual(str(ctx.exception), expected)
                self.assertIs(cudnn_sdp_python_enabled(), False)
            provider = sys.modules["cudnn.torch"]
            self.assertEqual(len(provider.CALLS), 3)
            self.assertIsNone(enable_cudnn_sdp_python(True))
            self.assertIs(cudnn_sdp_python_enabled(), True)
            self.assertEqual(len(provider.CALLS), 4)
            handle = provider.CALLS[3]
            self.assertIsNone(enable_cudnn_sdp_python(False))
            self.assertIs(cudnn_sdp_python_enabled(), False)
            self.assertEqual(handle.remove_calls, 1)

    def test_remove_failure_keeps_enabled_and_retry(self):
        """A failed handle.remove() keeps the switch on and leaves disable retryable."""
        with _fake_cudnn_frontend("1.32.3", _FAILING_REMOVE_PROVIDER):
            self.assertIsNone(enable_cudnn_sdp_python(True))
            self.assertIs(cudnn_sdp_python_enabled(), True)
            provider = sys.modules["cudnn.torch"]
            self.assertEqual(len(provider.CALLS), 1)
            handle = provider.CALLS[0]
            with self.assertRaises(RuntimeError) as ctx:
                enable_cudnn_sdp_python(False)
            self.assertEqual(str(ctx.exception), "remove failed")
            self.assertIs(cudnn_sdp_python_enabled(), True)
            self.assertEqual(handle.remove_calls, 1)
            # Still-on state makes enable(True) idempotent, not a reinstall.
            self.assertIsNone(enable_cudnn_sdp_python(True))
            self.assertIs(cudnn_sdp_python_enabled(), True)
            self.assertEqual(len(provider.CALLS), 1)
            # The handle was not forgotten, so disable can be retried.
            self.assertIsNone(enable_cudnn_sdp_python(False))
            self.assertIs(cudnn_sdp_python_enabled(), False)
            self.assertEqual(handle.remove_calls, 2)

    # ------------------------------------------------------------------
    # Orthogonality with the cuDNN backend selection
    # ------------------------------------------------------------------

    def test_backend_switch_orthogonal(self):
        """cuDNN backend toggle and Python implementation switch stay independent."""
        original_backend = torch.backends.cuda.cudnn_sdp_enabled()
        try:
            torch.backends.cuda.enable_cudnn_sdp(not original_backend)
            self.assertIs(
                torch.backends.cuda.cudnn_sdp_enabled(), not original_backend
            )
            self.assertIs(cudnn_sdp_python_enabled(), False)
            with _fake_cudnn_frontend("1.32.3", _SUCCESS_PROVIDER):
                self.assertIsNone(enable_cudnn_sdp_python(True))
                self.assertIs(cudnn_sdp_python_enabled(), True)
                backend_before = torch.backends.cuda.cudnn_sdp_enabled()
                torch.backends.cuda.enable_cudnn_sdp(not backend_before)
                self.assertIs(
                    torch.backends.cuda.cudnn_sdp_enabled(), not backend_before
                )
                self.assertIs(cudnn_sdp_python_enabled(), True)
                backend_mid = torch.backends.cuda.cudnn_sdp_enabled()
                self.assertIsNone(enable_cudnn_sdp_python(False))
                self.assertIs(cudnn_sdp_python_enabled(), False)
                self.assertIs(torch.backends.cuda.cudnn_sdp_enabled(), backend_mid)
                torch.backends.cuda.enable_cudnn_sdp(original_backend)
                self.assertIs(
                    torch.backends.cuda.cudnn_sdp_enabled(), original_backend
                )
                self.assertIs(cudnn_sdp_python_enabled(), False)
        finally:
            torch.backends.cuda.enable_cudnn_sdp(original_backend)


if __name__ == "__main__":
    run_tests()
