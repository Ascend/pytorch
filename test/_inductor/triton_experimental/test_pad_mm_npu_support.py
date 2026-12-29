# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""NPU gates for the upstream pad_mm shape-padding family.

The other tests in this directory rely on backend activation to install the
overrides. These cases call ``_install_pad_mm_npu_support()`` directly and
restore the patched ``pad_mm`` attributes in ``tearDown`` so the gates can be
asserted without compiling a graph or leaking the rest of the activation
overrides into the process. The opt-in end-to-end cases compile mm / addmm /
bmm with ``shape_padding=True``, which is the configuration that used to crash
on the addmm benchmark path.
"""

import contextlib
import inspect
import os
from unittest import mock

# Match the other triton_experimental tests: the e2e cases exercise the real
# NpuInterface.supports_pad_mm() gate, which only returns True while
# triton_experimental is the loaded backend.
os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "triton_experimental")

import torch
import torch_npu  # noqa: F401
from torch._inductor import config as inductor_config
from torch._inductor.fx_passes import pad_mm
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.testing._internal.common_utils import TestCase, run_tests

from torch_npu._inductor.triton_experimental import config as ncfg
from torch_npu._inductor.triton_experimental.overrides import (
    _install_pad_mm_npu_support,
)

_PAD_MM_ATTRS = (
    "check_device",
    "should_pad",
    "is_mm_compute_bound",
    "should_pad_mm_bf16",
    "get_do_bench",
    "pad_addmm",
)


def _has_param(fn, name):
    return name in inspect.signature(fn).parameters


class TestPadMmNpuSupport(TestCase):
    def setUp(self):
        super().setUp()
        self._saved = {
            name: getattr(pad_mm, name)
            for name in _PAD_MM_ATTRS
            if hasattr(pad_mm, name)
        }

    def tearDown(self):
        for name, fn in self._saved.items():
            setattr(pad_mm, name, fn)
        for name in _PAD_MM_ATTRS:
            if name not in self._saved and hasattr(pad_mm, name):
                delattr(pad_mm, name)
        super().tearDown()

    def _require_npu(self):
        if not torch.npu.is_available():
            self.skipTest("requires an NPU")

    def _install(self):
        self._require_npu()
        _install_pad_mm_npu_support()

    @contextlib.contextmanager
    def _pad_mm_opt_in(self):
        """Switch the real pad_mm opt-in on for an end-to-end compile.

        ``NpuInterface.supports_pad_mm()`` is dynamic: upstream torch only
        admits pad_mm when triton_experimental is the loaded backend and
        ``disable_pad_mm`` is False. The module-level env above loads that
        backend for real, so patching only the config switch exercises the
        real capability gate instead of mocking supports_pad_mm().
        """
        from torch_npu.utils._dynamo import _InductorNpuRegistry

        self._install()
        self.assertEqual(
            _InductorNpuRegistry._loaded_backend,
            "triton_experimental",
            "e2e tests require the triton_experimental backend",
        )
        with ncfg.patch(disable_pad_mm=False):
            yield

    def test_check_device_accepts_fake_npu_tensors(self):
        self._install()
        with FakeTensorMode():
            a = torch.empty(16, 32, device="npu")
            b = torch.empty(32, 16, device="npu")
            self.assertTrue(pad_mm.check_device(a, b))

    def test_bf16_compute_bound_does_not_query_cuda(self):
        self._install()
        # No NPU roofline entry exists, so the gate is compute-bound and the
        # measured benchmark decides; the point is that no CUDA query fires.
        if _has_param(pad_mm.is_mm_compute_bound, "device"):
            result = pad_mm.is_mm_compute_bound(
                64, 128, 64, torch.bfloat16, torch.device("npu")
            )
        else:
            result = pad_mm.is_mm_compute_bound(64, 128, 64, torch.bfloat16)
        self.assertIs(result, True)

    def test_bf16_force_pad_gate_does_not_query_cuda(self):
        self._install()
        if not hasattr(pad_mm, "should_pad_mm_bf16"):
            self.skipTest("torch baseline has no should_pad_mm_bf16")
        options = inductor_config.post_grad_fusion_options
        had_option = "pad_aten_mm_pass" in options
        old_option = options.get("pad_aten_mm_pass")
        options["pad_aten_mm_pass"] = {}
        try:
            # K >= 8388608, K > M, K > N and odd N would reach the CUDA
            # capability query upstream; on NPU the force-pad must be off.
            if _has_param(pad_mm.should_pad_mm_bf16, "device"):
                forced = pad_mm.should_pad_mm_bf16(
                    torch.bfloat16, 64, 65, 8388608, torch.device("npu")
                )
            else:
                forced = pad_mm.should_pad_mm_bf16(
                    torch.bfloat16, 64, 65, 8388608
                )
            self.assertFalse(forced)
        finally:
            if had_option:
                options["pad_aten_mm_pass"] = old_option
            else:
                options.pop("pad_aten_mm_pass", None)

    def test_get_do_bench_runs_on_npu(self):
        self._install()
        if _has_param(pad_mm.get_do_bench, "device_type"):
            bench = pad_mm.get_do_bench("npu")
        else:
            bench = pad_mm.get_do_bench()
        self.assertEqual(bench.keywords.get("device_type"), "npu")
        a = torch.randn(64, 64, device="npu", dtype=torch.float16)
        b = torch.randn(64, 64, device="npu", dtype=torch.float16)
        elapsed = bench(lambda: a @ b)
        self.assertIsInstance(elapsed, float)
        self.assertGreaterEqual(elapsed, 0.0)

    def test_install_is_idempotent(self):
        self._install()
        check_device = pad_mm.check_device
        should_pad = pad_mm.should_pad
        is_mm_compute_bound = pad_mm.is_mm_compute_bound
        should_pad_mm_bf16 = getattr(pad_mm, "should_pad_mm_bf16", None)
        pad_addmm = getattr(pad_mm, "pad_addmm", None)
        _install_pad_mm_npu_support()
        self.assertIs(pad_mm.check_device, check_device)
        self.assertIs(pad_mm.should_pad, should_pad)
        self.assertIs(pad_mm.is_mm_compute_bound, is_mm_compute_bound)
        if should_pad_mm_bf16 is not None:
            self.assertIs(pad_mm.should_pad_mm_bf16, should_pad_mm_bf16)
        if pad_addmm is not None:
            self.assertIs(pad_mm.pad_addmm, pad_addmm)

    def test_pad_addmm_without_bias_matches_mm(self):
        """The benchmark path calls pad_addmm(None, ...) on NPU.

        Upstream only creates a bias for cuda/xpu inputs, so this used to hit
        ``aten.addmm(None, ...)`` and fail before the pass could decide.
        """
        self._install()
        if not hasattr(pad_mm, "pad_addmm"):
            self.skipTest("torch baseline has no pad_addmm")
        a = torch.randn(65, 129, device="npu", dtype=torch.bfloat16)
        b = torch.randn(129, 67, device="npu", dtype=torch.bfloat16)
        out = pad_mm.pad_addmm(None, a, b, 7, 7, 5)
        self.assertEqual(out, a @ b)

    def test_pad_addmm_pre_padded_without_bias_matches_mm(self):
        """Pre-padded mat1/mat2 must not double-pad the synthesized bias."""
        self._install()
        if not hasattr(pad_mm, "pad_addmm"):
            self.skipTest("torch baseline has no pad_addmm")
        a = torch.randn(65, 129, device="npu", dtype=torch.bfloat16)
        b = torch.randn(129, 67, device="npu", dtype=torch.bfloat16)
        m_padded, k_padded, n_padded = 7, 7, 5
        a_pad = pad_mm.pad_mat1(
            a, m_padded_length=m_padded, k_padded_length=k_padded
        )
        b_pad = pad_mm.pad_mat2(
            b, k_padded_length=k_padded, n_padded_length=n_padded
        )
        expected = a @ b
        cases = (
            ("mat1", a_pad, b, True, False),
            ("mat2", a, b_pad, False, True),
            ("both", a_pad, b_pad, True, True),
        )
        for name, mat1, mat2, mat1_pre, mat2_pre in cases:
            with self.subTest(name=name):
                out = pad_mm.pad_addmm(
                    None,
                    mat1,
                    mat2,
                    m_padded,
                    k_padded,
                    n_padded,
                    mat1_pre_padded=mat1_pre,
                    mat2_pre_padded=mat2_pre,
                )
                self.assertEqual(out, expected)

    def test_npu_interface_supports_pad_mm_follows_backend(self):
        """Only opt-in triton_experimental declares support; switch-back resets."""
        from torch._dynamo.device_interface import get_interface_for_device
        from torch_npu._inductor.triton_experimental import config as ncfg
        from torch_npu.utils._dynamo import _InductorNpuRegistry
        from torch_npu.utils._dynamo_device import NpuInterface

        device = torch.device("npu")
        interface = get_interface_for_device("npu")
        old_backend = _InductorNpuRegistry._loaded_backend
        try:
            for backend, disable_pad_mm, expected in (
                ("default", True, False),
                ("triton_experimental", True, False),
                ("triton_experimental", False, True),
                ("default", False, False),
            ):
                with self.subTest(
                    backend=backend, disable_pad_mm=disable_pad_mm
                ):
                    _InductorNpuRegistry._loaded_backend = backend
                    with ncfg.patch(disable_pad_mm=disable_pad_mm):
                        self.assertIs(
                            NpuInterface.supports_pad_mm(device), expected
                        )
                        self.assertIs(
                            interface.supports_pad_mm(device), expected
                        )
        finally:
            _InductorNpuRegistry._loaded_backend = old_backend

    def test_pad_pass_measured_gate_states(self):
        """Upstream _pad_pass_measured sees the same four-state matrix."""
        if not hasattr(pad_mm, "_pad_pass_measured"):
            self.skipTest("torch baseline has no supports_pad_mm gate")
        from torch_npu._inductor.triton_experimental import config as ncfg
        from torch_npu.utils._dynamo import _InductorNpuRegistry

        device = torch.device("npu")
        old_backend = _InductorNpuRegistry._loaded_backend
        try:
            for backend, disable_pad_mm, expected in (
                ("default", True, False),
                ("triton_experimental", True, False),
                ("triton_experimental", False, True),
                ("default", False, False),
            ):
                with self.subTest(
                    backend=backend, disable_pad_mm=disable_pad_mm
                ):
                    _InductorNpuRegistry._loaded_backend = backend
                    with ncfg.patch(disable_pad_mm=disable_pad_mm):
                        self.assertIs(
                            pad_mm._pad_pass_measured(device), expected
                        )
        finally:
            _InductorNpuRegistry._loaded_backend = old_backend

    def test_post_196260_signatures_route_by_device(self):
        """Post-#196260 helpers take an explicit device; route by device.type."""
        self._require_npu()
        if not hasattr(pad_mm, "should_pad_mm_bf16"):
            self.skipTest("torch baseline has no should_pad_mm_bf16")
        calls = []

        def fake_get_do_bench(device_type):
            calls.append(("get_do_bench", device_type))
            return None

        def fake_is_mm_compute_bound(M, K, N, dtype, device):
            calls.append(("is_mm_compute_bound", device))
            return False

        def fake_should_pad_mm_bf16(dtype, M, N, K, device):
            calls.append(("should_pad_mm_bf16", device))
            return True

        # Replacing check_device drops the installer's already-installed
        # marker so the fake post-#196260 helpers get wrapped below.
        with mock.patch.object(
            pad_mm, "check_device", lambda a, b: False
        ), mock.patch.object(
            pad_mm, "should_pad", lambda match, mat1, mat2, *a, **kw: False
        ), mock.patch.object(
            pad_mm, "get_do_bench", fake_get_do_bench
        ), mock.patch.object(
            pad_mm, "is_mm_compute_bound", fake_is_mm_compute_bound
        ), mock.patch.object(
            pad_mm, "should_pad_mm_bf16", fake_should_pad_mm_bf16
        ):
            _install_pad_mm_npu_support()
            # get_do_bench(device_type) already forwards the operand device.
            self.assertIs(pad_mm.get_do_bench, fake_get_do_bench)
            self.assertTrue(
                pad_mm.is_mm_compute_bound(
                    64, 128, 64, torch.bfloat16, torch.device("npu")
                )
            )
            self.assertFalse(
                pad_mm.is_mm_compute_bound(
                    64, 128, 64, torch.bfloat16, torch.device("cuda")
                )
            )
            self.assertFalse(
                pad_mm.should_pad_mm_bf16(
                    torch.bfloat16, 64, 65, 8388608, torch.device("npu")
                )
            )
            self.assertTrue(
                pad_mm.should_pad_mm_bf16(
                    torch.bfloat16, 64, 65, 8388608, torch.device("cuda")
                )
            )
        self.assertEqual(
            calls,
            [
                ("is_mm_compute_bound", torch.device("cuda")),
                ("should_pad_mm_bf16", torch.device("cuda")),
            ],
        )

    def test_legacy_signatures_route_by_operand_device(self):
        """Pre-#196260 helpers have no device arg: use should_pad's context."""
        self._require_npu()
        calls = []
        answers = []

        class _FakeMat1:
            def __init__(self, device):
                self.device = device

        def fake_get_do_bench():
            calls.append(("get_do_bench", None))
            return "legacy-bench"

        def fake_is_mm_compute_bound(M, K, N, dtype):
            calls.append(("is_mm_compute_bound", None))
            return False

        def fake_should_pad_mm_bf16(dtype, M, N, K):
            calls.append(("should_pad_mm_bf16", None))
            return True

        def fake_should_pad(match, mat1, mat2, op, input=None):
            computed = pad_mm.is_mm_compute_bound(64, 128, 64, torch.bfloat16)
            forced = pad_mm.should_pad_mm_bf16(torch.bfloat16, 64, 65, 8388608)
            answers.append((computed, forced))
            return pad_mm.get_do_bench()

        patches = [
            # Replacing check_device drops the installer's already-installed
            # marker so the fake legacy helpers get wrapped below.
            mock.patch.object(pad_mm, "check_device", lambda a, b: False),
            mock.patch.object(pad_mm, "get_do_bench", fake_get_do_bench),
            mock.patch.object(
                pad_mm, "is_mm_compute_bound", fake_is_mm_compute_bound
            ),
            mock.patch.object(
                pad_mm, "should_pad_mm_bf16", fake_should_pad_mm_bf16
            ),
            mock.patch.object(pad_mm, "should_pad", fake_should_pad),
        ]
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            _install_pad_mm_npu_support()
            # CUDA operand in a mixed-device process keeps upstream's helpers.
            pad_mm.should_pad(None, _FakeMat1(torch.device("cuda")), None, None)
            self.assertEqual(
                [name for name, _ in calls],
                ["is_mm_compute_bound", "should_pad_mm_bf16", "get_do_bench"],
            )
            self.assertEqual(answers, [(False, True)])
            # NPU operand short-circuits before any of the legacy helpers.
            calls.clear()
            answers.clear()
            bench = pad_mm.should_pad(
                None, _FakeMat1(torch.device("npu")), None, None
            )
            self.assertEqual(calls, [])
            self.assertEqual(answers, [(True, False)])
            self.assertEqual(bench.keywords.get("device_type"), "npu")

    def _compile_and_assert(self, fn, args, expected):
        """Compile under the real opt-in and require the pad_mm benchmark.

        A result-only check also passes when can_pad() rejects the operands and
        the pass never fires, so assert the upstream benchmark counter too.
        """
        from torch._dynamo.utils import counters
        from torch._inductor.utils import fresh_cache

        old_count = counters["inductor"].get("pad_mm_bench", 0)
        counters["inductor"]["pad_mm_bench"] = 0
        torch._dynamo.reset()
        try:
            with self._pad_mm_opt_in(), fresh_cache(), inductor_config.patch(
                shape_padding=True, deterministic=False
            ):
                out = torch.compile(fn, dynamic=False)(*args)
            self.assertEqual(out, expected)
            self.assertGreaterEqual(counters["inductor"]["pad_mm_bench"], 1)
        finally:
            counters["inductor"]["pad_mm_bench"] = old_count

    def test_e2e_mm_padding_compiles(self):
        a = torch.randn(65, 129, device="npu", dtype=torch.bfloat16)
        b = torch.randn(129, 67, device="npu", dtype=torch.bfloat16)
        self._compile_and_assert(lambda x, y: x @ y, (a, b), a @ b)

    def test_e2e_addmm_padding_compiles(self):
        bias = torch.randn(65, 67, device="npu", dtype=torch.bfloat16)
        a = torch.randn(65, 129, device="npu", dtype=torch.bfloat16)
        b = torch.randn(129, 67, device="npu", dtype=torch.bfloat16)
        self._compile_and_assert(
            lambda x, y, z: torch.addmm(x, y, z),
            (bias, a, b),
            torch.addmm(bias, a, b),
        )

    def test_e2e_bmm_padding_compiles(self):
        a = torch.randn(2, 65, 129, device="npu", dtype=torch.bfloat16)
        b = torch.randn(2, 129, 67, device="npu", dtype=torch.bfloat16)
        self._compile_and_assert(torch.bmm, (a, b), torch.bmm(a, b))

    def test_e2e_mm_padding_enters_benchmark(self):
        """Real opt-in must run the pass and its NPU benchmark."""
        from torch._dynamo.utils import counters
        from torch._inductor.utils import fresh_cache

        a = torch.randn(73, 137, device="npu", dtype=torch.bfloat16)
        b = torch.randn(137, 71, device="npu", dtype=torch.bfloat16)
        old_count = counters["inductor"].get("pad_mm_bench", 0)
        counters["inductor"]["pad_mm_bench"] = 0
        torch._dynamo.reset()
        try:
            with self._pad_mm_opt_in(), fresh_cache(), inductor_config.patch(
                shape_padding=True, deterministic=False
            ):
                out = torch.compile(lambda x, y: x @ y, dynamic=False)(a, b)
            self.assertEqual(out, a @ b)
            self.assertGreaterEqual(counters["inductor"]["pad_mm_bench"], 1)
        finally:
            counters["inductor"]["pad_mm_bench"] = old_count

    def test_e2e_mm_padding_skips_benchmark_without_opt_in(self):
        """An opt-out (TE still loaded, disable_pad_mm=True) must stay off."""
        if not hasattr(pad_mm, "_pad_pass_measured"):
            self.skipTest("torch baseline has no supports_pad_mm gate")
        from torch._dynamo.utils import counters
        from torch._inductor.utils import fresh_cache

        a = torch.randn(73, 137, device="npu", dtype=torch.bfloat16)
        b = torch.randn(137, 71, device="npu", dtype=torch.bfloat16)
        old_count = counters["inductor"].get("pad_mm_bench", 0)
        counters["inductor"]["pad_mm_bench"] = 0
        torch._dynamo.reset()
        try:
            self._install()
            with ncfg.patch(disable_pad_mm=True), fresh_cache(), inductor_config.patch(
                shape_padding=True, deterministic=False
            ):
                out = torch.compile(lambda x, y: x @ y, dynamic=False)(a, b)
            self.assertEqual(out, a @ b)
            self.assertEqual(counters["inductor"]["pad_mm_bench"], 0)
        finally:
            counters["inductor"]["pad_mm_bench"] = old_count

    def test_attr_baseline_skips_pad_mm(self):
        """The shared attr snapshot never includes pad_mm hooks."""
        import torch_npu._inductor.lowering_patch as lowering_patch

        old_baseline = lowering_patch._INDUCTOR_ATTR_BASELINE
        try:
            lowering_patch._INDUCTOR_ATTR_BASELINE = None
            entries = lowering_patch._get_inductor_attr_baseline()
        finally:
            lowering_patch._INDUCTOR_ATTR_BASELINE = old_baseline
        owners = {(id(owner), name) for owner, name, _, _ in entries}
        for name in _PAD_MM_ATTRS:
            self.assertNotIn((id(pad_mm), name), owners)

    def test_restore_pad_mm_after_install_and_switch(self):
        """A switch back restores the six upstream hooks captured at install."""
        import torch_npu._inductor.lowering_patch as lowering_patch

        self._install()
        self.assertIsNotNone(lowering_patch._PAD_MM_BASELINE)
        lowering_patch.restore_inductor_baseline()
        for name in _PAD_MM_ATTRS:
            if name in self._saved:
                self.assertIs(getattr(pad_mm, name), self._saved[name])

    def test_pad_mm_install_follows_disable_pad_mm(self):
        """_configure_pad_mm_npu() only installs gates when opted in."""
        from torch_npu._inductor.triton_experimental import config as ncfg
        from torch_npu._inductor.triton_experimental import overrides

        with mock.patch.object(
            overrides, "_install_pad_mm_npu_support"
        ) as install, mock.patch.object(
            overrides, "_disable_pad_mm_pass"
        ) as disable:
            with ncfg.patch(disable_pad_mm=True):
                overrides._configure_pad_mm_npu()
            disable.assert_called_once_with()
            install.assert_not_called()
            disable.reset_mock()
            with ncfg.patch(disable_pad_mm=False):
                overrides._configure_pad_mm_npu()
            install.assert_called_once_with()
            disable.assert_not_called()

    def test_check_device_forwards_extra_args(self):
        """A future check_device signature with extra args must not TypeError."""
        self._require_npu()

        class _FakeTensor:
            def __init__(self, device):
                self.device = device

        calls = []

        def fake_check_device(a, b, op=None):
            calls.append(op)
            return False

        with mock.patch.object(
            pad_mm, "check_device", fake_check_device
        ), mock.patch.object(pad_mm, "should_pad", lambda *a, **kw: False):
            _install_pad_mm_npu_support()
            cuda = _FakeTensor(torch.device("cuda"))
            self.assertFalse(pad_mm.check_device(cuda, cuda, op="mm"))
            self.assertEqual(calls, ["mm"])
            npu = _FakeTensor(torch.device("npu"))
            self.assertTrue(pad_mm.check_device(npu, npu, op="mm"))
            self.assertEqual(calls, ["mm"])


if __name__ == "__main__":
    run_tests()
