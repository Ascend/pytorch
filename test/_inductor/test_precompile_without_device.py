from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

import torch
from torch.testing._internal.common_utils import run_tests, TestCase

from torch_npu._inductor.runtime.triton_heuristics import NPUCachingAutotuner


class TestPrecompileWithoutDevice(TestCase):
    @contextmanager
    def _runtime_cache(self, suffixes):
        name = "torch.compiler._triton_runtime_cache"
        cache = SimpleNamespace(_BINARY_SUFFIXES=suffixes)
        with (
            mock.patch.dict("sys.modules", {name: cache}),
            mock.patch.object(torch.compiler, "_triton_runtime_cache", cache, create=True),
        ):
            yield cache

    def test_npubin_cache_format_registration(self):
        from torch_npu._compat import _impl, inductor

        point = _impl.compat_impl_container["register_npubin_cache_format"]
        suffixes = (".cubin", ".hsaco", ".zebin")
        with self._runtime_cache(suffixes) as cache:
            with mock.patch.object(_impl, "CURRENT_VERSION", (2, 15)):
                point.apply()
            self.assertIs(cache._BINARY_SUFFIXES, suffixes)
            with mock.patch.object(_impl, "CURRENT_VERSION", (2, 16)):
                point.apply()
                point.apply()
            self.assertEqual(cache._BINARY_SUFFIXES, (*suffixes, ".npubin"))
        self.assertIs(inductor.register_npubin_cache_format, point.resolve())

    def test_missing_triton_runtime_cache(self):
        from torch_npu._compat import inductor

        with mock.patch.dict("sys.modules", {"torch.compiler._triton_runtime_cache": None}):
            inductor.register_npubin_cache_format_upstream()

    def test_missing_triton_runtime_cache_dependency_is_not_suppressed(self):
        from torch_npu._compat import inductor

        error = ModuleNotFoundError(name="missing_dependency")
        with (
            self.assertRaises(ModuleNotFoundError) as raised,
            mock.patch("builtins.__import__", side_effect=error),
        ):
            inductor.register_npubin_cache_format_upstream()
        self.assertIs(raised.exception, error)

    def test_unexpected_binary_suffixes_warns_without_replacing_them(self):
        from torch_npu._compat import inductor

        suffixes = [".cubin"]
        with self._runtime_cache(suffixes) as cache, self.assertWarnsRegex(UserWarning, "_BINARY_SUFFIXES"):
            inductor.register_npubin_cache_format_upstream()
        self.assertIs(cache._BINARY_SUFFIXES, suffixes)
        self.assertEqual(suffixes, [".cubin"])

    def test_parallel_precompile_success(self):
        self._check_parallel_precompile(fails=False)

    def test_parallel_precompile_failure(self):
        self._check_parallel_precompile(fails=True)

    def _check_parallel_precompile(self, fails):
        autotuner = object.__new__(NPUCachingAutotuner)
        autotuner.triton_meta = {"device": 0}

        def compile_config(config):
            if fails and config == 2:
                raise ValueError("invalid candidate")
            return config * 10

        autotuner._precompile_config = compile_config
        with mock.patch.object(
            autotuner, "get_device_interface",
            side_effect=RuntimeError("Cannot re-initialize NPU in forked subprocess"),
        ) as device:
            results, errors, stacks = autotuner._precompile_configs_parallel_once([1, 2])
        device.assert_not_called()
        self.assertEqual(results, [10, None if fails else 20])
        self.assertIsNone(errors[0])
        if fails:
            self.assertIsInstance(errors[1], ValueError)
            self.assertIn("invalid candidate", stacks[1])
        else:
            self.assertEqual(errors, [None, None])
            self.assertEqual(stacks, ["", ""])


if __name__ == "__main__":
    run_tests()
