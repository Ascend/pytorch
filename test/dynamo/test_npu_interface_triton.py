import sys
from unittest import mock

import torch
import torch_npu  # noqa: F401  (registers the npu device interface chain)

# Import the NPU test case before the device-interface module: importing
# torch_npu.utils._dynamo_device first re-enters the dynamo registration chain
# while that module is still initializing (circular import).
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu._compat.version import CURRENT_VERSION
from torch_npu.utils._dynamo import _dynamo_register_interface_for_device
from torch_npu.utils._dynamo_device import NpuInterface


def _triton_backends():
    try:
        import triton.backends
        return triton.backends
    except ImportError:
        return None


class TestNpuInterfaceTritonCapability(TestCase):
    def _triton_unavailable_error(self):
        # raise_if_triton_unavailable imports this at entry, and torch only
        # grew it in 2.14 while version.txt still ships 2.13.
        try:
            from torch._dynamo.exc import TritonUnavailableError
        except ImportError:
            self.skipTest("torch has no TritonUnavailableError")
        return TritonUnavailableError

    def test_is_triton_capable(self):
        self.assertTrue(NpuInterface.is_triton_capable())
        self.assertTrue(NpuInterface.is_triton_capable(None))
        self.assertTrue(NpuInterface.is_triton_capable("npu"))
        # Upstream _interface_has_triton passes the device positionally.
        self.assertTrue(NpuInterface.is_triton_capable(torch.device("npu:0")))

    def test_raise_if_triton_unavailable_passes_when_backend_present(self):
        if CURRENT_VERSION < (2, 14):
            self._triton_unavailable_error()
        triton_backends = _triton_backends()
        if triton_backends is None:
            self.skipTest("triton package is not installed")
        if "ascend" not in triton_backends.backends:
            self.skipTest("triton-ascend backend is not installed")
        # Must not raise while the ascend backend is registered.
        NpuInterface.raise_if_triton_unavailable()
        NpuInterface.raise_if_triton_unavailable(torch.device("npu:0"))

    def test_raise_if_triton_unavailable_when_backend_missing(self):
        if CURRENT_VERSION < (2, 14):
            TritonUnavailableError = self._triton_unavailable_error()
        triton_backends = _triton_backends()
        if triton_backends is None:
            self.skipTest("triton package is not installed")
        without_ascend = {
            name: backend
            for name, backend in triton_backends.backends.items()
            if name != "ascend"
        }
        with mock.patch.object(triton_backends, "backends", without_ascend):
            if CURRENT_VERSION >= (2, 14):
                self.assertIsNone(NpuInterface.raise_if_triton_unavailable())
                self.assertIsNone(
                    NpuInterface.raise_if_triton_unavailable(torch.device("npu:0"))
                )
            else:
                with self.assertRaises(TritonUnavailableError):
                    NpuInterface.raise_if_triton_unavailable()

    def test_raise_if_triton_unavailable_when_backend_unimportable(self):
        if CURRENT_VERSION < (2, 14):
            TritonUnavailableError = self._triton_unavailable_error()
        with mock.patch.dict(sys.modules, {"triton.backends": None}):
            if CURRENT_VERSION >= (2, 14):
                self.assertIsNone(NpuInterface.raise_if_triton_unavailable())
            else:
                with self.assertRaises(TritonUnavailableError):
                    NpuInterface.raise_if_triton_unavailable()

    def test_has_triton_for_device_end_to_end(self):
        try:
            from torch.utils._triton import has_triton_for_device
        except ImportError:
            self.skipTest("torch has no has_triton_for_device")
        from torch.utils import _triton as triton_utils
        if not torch.npu.is_available():
            self.skipTest("no NPU device available")
        triton_backends = _triton_backends()
        if triton_backends is None:
            self.skipTest("triton package is not installed")
        if "ascend" not in triton_backends.backends:
            self.skipTest("triton-ascend backend is not installed")
        # Ensure the device interface is registered before the first call,
        # then drop the memoized results so this test observes real state.
        # The memo lives on has_triton_for_device itself in some torch lines
        # and on _has_triton_for_interface_on_device in others, so clear
        # whichever one exists rather than assuming.
        _dynamo_register_interface_for_device()
        for memo in (
            has_triton_for_device,
            getattr(triton_utils, "_has_triton_for_interface_on_device", None),
        ):
            cache_clear = getattr(memo, "cache_clear", None)
            if cache_clear is not None:
                cache_clear()
                self.addCleanup(cache_clear)
        self.assertTrue(has_triton_for_device("npu"))
        self.assertTrue(has_triton_for_device("npu:0"))
        self.assertTrue(has_triton_for_device(torch.device("npu:0")))
        self.assertFalse(has_triton_for_device("cpu"))


if __name__ == "__main__":
    run_tests()
