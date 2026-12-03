# Copyright (c) 2026, Huawei Technologies Co., Ltd
#
"""Tests for NPU template heuristic registrations and capability overrides.

npu_template_heuristics installs everything at import time: the mm/bmm and
addmm/baddbmm template heuristics, the "npu" benchmarker, the TMA capability
gate overrides (probing the triton API surface instead of the cuda/xpu
whitelist), get_max_num_sms routed to the cube core count, the is_big_gpu
exemption and the persistent TMA mm template registration. The registration
tests need no device; the value and e2e tests run on NPU only.
"""

import sys
import unittest
from unittest import mock

import torch
import torch_npu  # noqa: F401

# Imported before npu_template_heuristics so their
# "from torch.utils._triton import has_triton_*" bindings hold the
# pre-override snapshot; the rebind assertions below fail if the override
# stops covering already-imported modules.
import torch._inductor.codegen.triton  # noqa: F401
import torch._inductor.runtime.triton_heuristics  # noqa: F401

import torch._inductor.utils as inductor_utils
from torch._inductor import config as inductor_config
from torch._inductor.kernel.bmm import bmm_template
from torch._inductor.kernel.mm import mm_template, persistent_tma_mm_template
from torch._inductor.runtime import benchmarking
from torch._inductor.utils import run_and_get_code
from torch.testing._internal.common_utils import TestCase, run_tests

try:
    from torch._inductor.heuristics.registry import get_template_heuristic
except ModuleNotFoundError:
    from torch._inductor.template_heuristics.registry import get_template_heuristic

from torch_npu._inductor.triton_experimental import npu_template_heuristics as npth

IS_NPU_AVAILABLE = torch.npu.is_available()


class TestNPUTemplateHeuristicRegistration(TestCase):

    def test_tma_capability_gates_follow_api_surface(self):
        expected = npth._npu_triton_descriptor_api_available
        self.assertIs(torch.utils._triton.has_triton_tma_device, expected)
        self.assertIs(torch.utils._triton.has_triton_stable_tma_api, expected)
        self.assertIs(torch.utils._triton.has_triton_tma_device(), expected())
        self.assertIs(torch.utils._triton.has_triton_stable_tma_api(), expected())
        # The gates are compile probes, not a bare language-import check:
        # triton-ascend 3.2.x (what the CI pipeline currently runs, though
        # master does not target it) imports the descriptor symbol but
        # cannot compile descriptor kernels, so the gates intentionally
        # read False there.

    def test_tma_gate_snapshots_rebound(self):
        expected = npth._npu_triton_descriptor_api_available
        for mod_name in (
            "torch._inductor.heuristics.template.triton",
            "torch._inductor.template_heuristics.triton",
            "torch._inductor.codegen.triton",
            "torch._inductor.runtime.triton_heuristics",
        ):
            mod = sys.modules.get(mod_name)
            if mod is None:
                continue
            # Only assert attributes the module actually carries: 2.16
            # imports only has_triton_stable_tma_api here, and the override
            # must not inject attributes no caller reads.
            if hasattr(mod, "has_triton_tma_device"):
                self.assertIs(mod.has_triton_tma_device, expected, mod_name)
            if hasattr(mod, "has_triton_stable_tma_api"):
                self.assertIs(mod.has_triton_stable_tma_api, expected, mod_name)

    def test_mm_bmm_heuristics_registered(self):
        self.assertIsInstance(
            get_template_heuristic(mm_template.uid, "npu", None),
            npth.NPUMMTemplateConfigHeuristic,
        )
        self.assertIsInstance(
            get_template_heuristic(bmm_template.uid, "npu", None),
            npth.NPUMMTemplateConfigHeuristic,
        )

    def test_addmm_op_scoped_heuristic_registered(self):
        self.assertIsInstance(
            get_template_heuristic(mm_template.uid, "npu", "addmm"),
            npth.NPUAddMMTemplateConfigHeuristic,
        )
        self.assertIsInstance(
            get_template_heuristic(bmm_template.uid, "npu", "baddbmm"),
            npth.NPUAddMMTemplateConfigHeuristic,
        )

    def test_persistent_tma_heuristic_registered(self):
        self.assertIsInstance(
            get_template_heuristic(persistent_tma_mm_template.uid, "npu", None),
            npth.NPUTMATemplateConfigHeuristic,
        )

    def test_persistent_tma_addmm_heuristic_registered(self):
        self.assertIsInstance(
            get_template_heuristic(persistent_tma_mm_template.uid, "npu", "addmm"),
            npth.NPUAddmmPersistentTMATemplateConfigHeuristic,
        )

    def test_npu_benchmarker_registered(self):
        # The duplicate-registration ValueError proves the "npu" slot is taken
        # by the import-time registration.
        with self.assertRaises(ValueError):
            benchmarking.register_benchmarker("npu", npth._default_npu_bench)

    def test_is_big_gpu_exempted(self):
        self.assertIs(inductor_utils.is_big_gpu, npth._npu_is_big_gpu)

    def test_get_max_num_sms_override_installed(self):
        self.assertIs(inductor_utils.get_max_num_sms, npth._npu_get_max_num_sms)

    def test_overrides_preserve_cache_clear_interface(self):
        # upstream's four functions are functools.cache'd; callers may call
        # .cache_clear() on them and the overrides must keep that interface
        for mod, name in (
            (torch.utils._triton, "has_triton_tma_device"),
            (torch.utils._triton, "has_triton_stable_tma_api"),
            (inductor_utils, "get_max_num_sms"),
            (inductor_utils, "is_big_gpu"),
        ):
            fn = getattr(mod, name)
            self.assertTrue(
                callable(getattr(fn, "cache_clear", None)),
                "%s lost the cache_clear interface" % name,
            )

    def test_get_max_num_sms_delegates_non_npu(self):
        # non-NPU devices keep the upstream behavior; on NPU-only builds the
        # upstream impl raises for a cuda request, which pins the delegation
        # (an override without the fallback would return cube cores instead)
        if torch.cuda.is_available():
            self.skipTest("CUDA build: upstream handles cuda natively")
        inductor_utils.get_max_num_sms(torch.device("npu"))
        with self.assertRaises(Exception):
            inductor_utils.get_max_num_sms(torch.device("cuda"))


@unittest.skipUnless(IS_NPU_AVAILABLE, "requires an NPU device")
class TestNPUTemplateHeuristicOnDevice(TestCase):

    def test_get_max_num_sms_returns_cube_core_count(self):
        from torch_npu._inductor import config as npu_config

        self.assertEqual(
            inductor_utils.get_max_num_sms(), int(npu_config.num_cube_core)
        )

    # The fake-mode scenario only matters where the real probe can succeed:
    # on descriptor-incapable pins the probe legitimately caches False, and
    # the fake-mode first call must not change that either way.
    def test_probe_not_poisoned_by_fake_mode(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        if not torch.utils._triton.has_triton_tma_device():
            self.skipTest(
                "descriptor-capable triton backend required (CI pins 3.2.2 "
                "cannot compile descriptor kernels); unskip by upgrading the "
                "triton-ascend pin to >= 3.6.0"
            )

        torch.utils._triton.has_triton_tma_device.cache_clear()
        with FakeTensorMode():
            torch.utils._triton.has_triton_tma_device()
        self.assertTrue(
            torch.utils._triton.has_triton_tma_device(),
            "a first call under FakeTensorMode must not permanently cache "
            "False for a descriptor-capable backend",
        )

    # The TMA gate check lives inside the method (not a skipUnless
    # decorator): decorating at import time would run the compile probe
    # during test collection, installing the runtime allocator into the
    # main context and poisoning the allocator-isolation tests below.
    def test_max_autotune_mm_persistent_tma_template(self):
        from torch.utils._triton import has_triton_stable_tma_api

        if not torch.utils._triton.has_triton_tma_device():
            self.skipTest(
                "triton-ascend on this pin cannot compile tensor-descriptor "
                "kernels (CI pins 3.2.2: the symbol exists but descriptor "
                "compiles fail); unskip by upgrading the triton-ascend pin "
                "to >= 3.6.0, where this e2e is container-verified on 910B4"
            )

        def mm(a, b):
            return torch.mm(a, b)

        a = torch.randn(384, 256, dtype=torch.float16, device="npu")
        b = torch.randn(256, 512, dtype=torch.float16, device="npu")
        with inductor_config.patch(
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "triton.enable_persistent_tma_matmul": True,
                "triton.native_matmul": False,
                "test_configs.autotune_choice_name_regex": "persistent_tma",
            }
        ):
            c_actual, code = run_and_get_code(torch.compile(mm), a, b)
            c_expected = torch.mm(a, b)

            # async-in-flight regression: repeated launches with GC pressure
            # must not free the workspace view while a kernel is in flight
            import gc

            compiled_mm = torch.compile(mm)
            for _ in range(8):
                c_loop = compiled_mm(a, b)
                del c_loop
                gc.collect()
            torch.npu.synchronize()
            c_final = torch.compile(mm)(a, b)
            torch.testing.assert_close(c_final, c_expected, atol=1e-2, rtol=1e-2)

        # The regex pins the persistent TMA choice, so the generated kernel
        # must come from that template and use the stable descriptor API.
        self.assertIn("make_tensor_descriptor", code[0])
        if has_triton_stable_tma_api():
            self.assertIn("tl.load_tensor_descriptor", code[0])
        torch.testing.assert_close(c_actual, c_expected, atol=1e-2, rtol=1e-2)

    # Regression: tuned_addmm adds persistent_tma_mm_template to its
    # candidate pool with op_name="addmm"; without the op-scoped
    # AddMMConfigMixin registration the registry fallback drops the bias
    # epilogue (prefix_args / epilogue_fn) and def_kernel trips its
    # (2, 3, 0, 3) assert.
    def test_max_autotune_addmm_persistent_tma_template(self):
        if not torch.utils._triton.has_triton_tma_device():
            self.skipTest(
                "triton-ascend on this pin cannot compile tensor-descriptor "
                "kernels; unskip by upgrading the triton-ascend pin to >= 3.6.0"
            )

        def addmm(bias, a, b):
            return torch.addmm(bias, a, b)

        bias = torch.randn(384, 512, dtype=torch.float16, device="npu")
        a = torch.randn(384, 256, dtype=torch.float16, device="npu")
        b = torch.randn(256, 512, dtype=torch.float16, device="npu")
        with inductor_config.patch(
            {
                "max_autotune": True,
                "max_autotune_gemm_backends": "TRITON",
                "triton.enable_persistent_tma_matmul": True,
                "triton.native_matmul": False,
                "test_configs.autotune_choice_name_regex": "persistent_tma",
            }
        ):
            c_actual, code = run_and_get_code(torch.compile(addmm), bias, a, b)
            c_expected = torch.addmm(bias, a, b)

        self.assertIn("make_tensor_descriptor", code[0])
        torch.testing.assert_close(c_actual, c_expected, atol=1e-2, rtol=1e-2)


@unittest.skipUnless(IS_NPU_AVAILABLE, "requires an NPU device")
class TestTmaProbeAllocatorIsolation(TestCase):
    """The TMA capability probe runs triton.set_allocator inside an
    isolated contextvars copy; a caller/framework allocator must survive
    the probe on both outcomes, and the runtime allocator registered on
    capability confirmation must honor the requested alignment."""

    def _set_sentinel(self):
        import triton

        def _sentinel(size, align, stream=None):
            raise AssertionError("sentinel allocator must not be called")

        triton.set_allocator(_sentinel)
        return _sentinel

    def _current(self):
        from triton.runtime._allocation import _allocator

        return _allocator.get()

    def test_probe_failure_keeps_existing_allocator(self):
        import triton
        from torch_npu._inductor.triton_experimental import npu_template_heuristics as nth

        if not hasattr(triton, "set_allocator"):
            self.skipTest(
                "triton.set_allocator is unavailable on this triton pin"
                " (3.2.2); unskip when the triton pin ships the allocator API"
            )

        prev = self._current()
        self.addCleanup(lambda: triton.set_allocator(prev))
        sentinel = self._set_sentinel()
        saved = nth._tma_compile_probe_result
        self.addCleanup(setattr, nth, "_tma_compile_probe_result", saved)
        nth._tma_compile_probe_result = None
        with mock.patch("torch.zeros_like", side_effect=RuntimeError("boom")):
            self.assertFalse(nth._tma_descriptor_compile_probe())
        self.assertIs(self._current(), sentinel)

    def test_probe_success_keeps_existing_allocator(self):
        import triton
        from torch_npu._inductor.triton_experimental import npu_template_heuristics as nth

        if not hasattr(triton, "set_allocator"):
            self.skipTest(
                "triton.set_allocator is unavailable on this triton pin"
                " (3.2.2); unskip when the triton pin ships the allocator API"
            )

        prev = self._current()
        self.addCleanup(lambda: triton.set_allocator(prev))
        sentinel = self._set_sentinel()
        saved = nth._tma_compile_probe_result
        self.addCleanup(setattr, nth, "_tma_compile_probe_result", saved)
        # Re-run the real probe success path with the sentinel installed:
        # the probe's post-success runtime registration must respect the
        # already-registered sentinel instead of overriding it.
        nth._tma_compile_probe_result = None
        if not nth._tma_descriptor_compile_probe():
            self.skipTest("descriptor kernels not compilable on this triton")
        self.assertIs(self._current(), sentinel)

    def test_install_is_per_context_across_threads(self):
        import threading
        import triton
        from torch_npu._inductor.triton_experimental import npu_template_heuristics as nth

        if not hasattr(triton, "set_allocator"):
            self.skipTest(
                "triton.set_allocator is unavailable on this triton pin"
                " (3.2.2); unskip when the triton pin ships the allocator API"
            )
        from triton.runtime._allocation import _NULL_ALLOCATOR

        prev = self._current()
        self.addCleanup(lambda: triton.set_allocator(prev))
        # Start from a known-empty main context: a pre-filled context would
        # defeat the regression coverage below.
        triton.set_allocator(_NULL_ALLOCATOR)
        self.assertIs(self._current(), _NULL_ALLOCATOR)
        seen = []

        def _worker():
            nth._install_npu_tma_runtime_allocator()
            seen.append(self._current())

        worker = threading.Thread(target=_worker)
        worker.start()
        worker.join()

        # the thread's context got the runtime allocator...
        self.assertIs(seen[0], nth._npu_tma_workspace_alloc)
        # ...without leaking into the main context: it must still be empty
        # before the main-context install (a process-level installed flag
        # once blocked the install here, and a pre-filled main context
        # would hide exactly that failure).
        self.assertIs(self._current(), _NULL_ALLOCATOR)
        nth._install_npu_tma_runtime_allocator()
        self.assertIs(self._current(), nth._npu_tma_workspace_alloc)

    def test_runtime_allocator_honors_alignment(self):
        from torch_npu._inductor.triton_experimental import npu_template_heuristics as nth

        ws = nth._npu_tma_workspace_alloc(100, 128)
        self.assertEqual(ws.data_ptr() % 128, 0)
        self.assertGreaterEqual(ws.numel(), 100)


if __name__ == "__main__":
    run_tests()
