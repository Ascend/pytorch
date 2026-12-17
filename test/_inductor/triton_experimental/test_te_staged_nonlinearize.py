# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Coverage for the staged/nested-reduction codegen switch.

NPUTritonScheduling.codegen_staged_reduction turns the _npu_force_nonlinearize
scope on while a staged kernel is built. The scope must be visible before
NPUTritonKernel.__init__ snapshots it: in the linearized form the staged kernel
emitted a group-dispatch prologue whose <x>_blocks variables are never defined,
so the graph did not compile.

The switch is a ContextVar rather than a module global because one process can
run several torch.compile() calls from different threads; the scope must not
leak into a kernel built concurrently by another thread, and nested staged
calls must restore the enclosing scope.
"""

import inspect
import os
import threading
import unittest
from unittest import mock

# Must be set before torch_npu._inductor picks the backend.
os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "triton_experimental")

import torch  # noqa: F401
from torch.testing._internal.common_utils import TestCase, run_tests

import torch_npu  # noqa: F401
import torch_npu.testing  # noqa: F401
import torch_npu._inductor.triton_experimental.codegen.triton as npu_codegen

# Upstream TritonScheduling only grew codegen_staged_reduction in torch 2.14, and
# torch_npu supports back to 2.13. On 2.13 the hook and the FusedStagedReduction
# scheduler node both do not exist, so skip instead of erroring in setUp.
_STAGED_SUPPORTED = hasattr(
    npu_codegen.NPUTritonScheduling.__mro__[1], "codegen_staged_reduction"
)


@unittest.skipUnless(
    _STAGED_SUPPORTED, "staged reduction codegen requires torch>=2.14"
)
class TestStagedReductionNonLinearize(TestCase):
    def setUp(self):
        super().setUp()
        self._base = npu_codegen.NPUTritonScheduling.__mro__[1]
        self._original = self._base.codegen_staged_reduction

    def tearDown(self):
        self._base.codegen_staged_reduction = self._original
        super().tearDown()

    def _scheduler(self):
        return npu_codegen.NPUTritonScheduling.__new__(
            npu_codegen.NPUTritonScheduling
        )

    def _run_staged(self):
        return npu_codegen.NPUTritonScheduling.codegen_staged_reduction(
            self._scheduler(), None
        )

    def test_switch_is_scoped_to_the_staged_call(self):
        observed = {}

        def recorder(scheduler, node):
            observed["during"] = npu_codegen._npu_force_nonlinearize.get()
            return "staged"

        self._base.codegen_staged_reduction = recorder
        result = self._run_staged()
        observed["after"] = npu_codegen._npu_force_nonlinearize.get()

        self.assertEqual(result, "staged")
        self.assertTrue(observed["during"])
        self.assertFalse(observed["after"])

    def test_switch_starts_off(self):
        # Kernels compiled outside the staged path must keep their own form.
        self.assertFalse(npu_codegen._npu_force_nonlinearize.get())

    def test_staged_scope_is_isolated_between_threads(self):
        """A concurrent compile in another thread must not observe the scope.

        Both threads are inside the staged call at the same time (the staged
        thread blocks until the peer finished its own set/reset), which is the
        interleaving a module-level flag would fail.
        """
        inside = threading.Event()
        release = threading.Event()
        seen = {}

        def recorder(scheduler, node):
            seen["staged"] = npu_codegen._npu_force_nonlinearize.get()
            inside.set()
            seen["released"] = release.wait(10)
            seen["staged_after_peer"] = npu_codegen._npu_force_nonlinearize.get()
            return "staged"

        def peer():
            seen["peer_saw_inside"] = inside.wait(10)
            seen["peer"] = npu_codegen._npu_force_nonlinearize.get()
            token = npu_codegen._npu_force_nonlinearize.set(True)
            seen["peer_self"] = npu_codegen._npu_force_nonlinearize.get()
            npu_codegen._npu_force_nonlinearize.reset(token)
            seen["peer_after"] = npu_codegen._npu_force_nonlinearize.get()
            release.set()

        self._base.codegen_staged_reduction = recorder
        thread = threading.Thread(target=peer)
        thread.start()
        try:
            self.assertEqual(self._run_staged(), "staged")
        finally:
            thread.join(10)
            self._base.codegen_staged_reduction = self._original

        self.assertFalse(thread.is_alive())
        self.assertTrue(seen["peer_saw_inside"])
        self.assertTrue(seen["released"])
        self.assertTrue(seen["staged"])
        self.assertFalse(seen["peer"])
        self.assertTrue(seen["peer_self"])
        self.assertFalse(seen["peer_after"])
        # The peer's set/reset must not clear or leak into the staged scope.
        self.assertTrue(seen["staged_after_peer"])
        self.assertFalse(npu_codegen._npu_force_nonlinearize.get())

    def test_nested_staged_calls_restore_the_outer_scope(self):
        depths = []

        def recorder(scheduler, node):
            depths.append(npu_codegen._npu_force_nonlinearize.get())
            if len(depths) == 1:
                self._run_staged()
                depths.append(npu_codegen._npu_force_nonlinearize.get())
            return "staged"

        self._base.codegen_staged_reduction = recorder
        self.assertEqual(self._run_staged(), "staged")

        self.assertEqual(depths, [True, True, True])
        self.assertFalse(npu_codegen._npu_force_nonlinearize.get())

    def test_switch_is_restored_when_the_staged_call_raises(self):
        def boom(scheduler, node):
            raise RuntimeError("codegen failed")

        self._base.codegen_staged_reduction = boom
        with self.assertRaises(RuntimeError):
            self._run_staged()
        self.assertFalse(npu_codegen._npu_force_nonlinearize.get())

    def test_staged_int64_fails_closed(self):
        """Staged + int64 has no safe structure: refuse instead of warning."""
        token = npu_codegen._npu_force_nonlinearize.set(True)
        try:
            with self.assertRaises(NotImplementedError):
                npu_codegen._npu_check_staged_linearize(True)
            # Below the int64 threshold the staged form is still supported.
            npu_codegen._npu_check_staged_linearize(False)
        finally:
            npu_codegen._npu_force_nonlinearize.reset(token)

        # Outside the staged scope the int64 linearize path stays available.
        npu_codegen._npu_check_staged_linearize(True)


class _DeviceProbe:
    """Scheduler-node stand-in for the NPU fusion allowlist."""

    def __init__(self, device):
        self._device = device

    def get_device(self):
        return self._device


class TestDerivedTreeReductionHooks(TestCase):
    """Both derived-iteration-tree hooks must share the non-linearize scope.

    Upstream builds split the entry point in two: ``codegen_staged_reduction``
    (staged/sub-parent, and the nested node where FusedNestedReductions
    subclasses FusedStagedReduction) and ``codegen_nested_reduction`` (the
    standalone nested hook). Covering only the first one leaves nested kernels
    compiling with ``self._npu_linearize=True``, which drops the derived r-tree
    definitions and fails in the Triton compiler with
    ``NameError: r0_1 is not defined`` -- exactly what the mainline
    ``test_nested_reduction_inner_hint.py`` hit.
    """

    HOOKS = ("codegen_staged_reduction", "codegen_nested_reduction")

    def setUp(self):
        super().setUp()
        self._base = npu_codegen.NPUTritonScheduling.__mro__[1]
        self._saved = {
            hook: getattr(self._base, hook)
            for hook in self.HOOKS
            if hasattr(self._base, hook)
        }

    def tearDown(self):
        for hook, fn in self._saved.items():
            setattr(self._base, hook, fn)
        super().tearDown()

    def _scheduler(self):
        return npu_codegen.NPUTritonScheduling.__new__(
            npu_codegen.NPUTritonScheduling
        )

    def _call_hook(self, hook):
        return getattr(npu_codegen.NPUTritonScheduling, hook)(
            self._scheduler(), None
        )

    def assert_hook_enters_scope(self, hook):
        if hook not in self._saved:
            self.skipTest(f"{hook} is not part of this torch build")
        seen = {}

        def recorder(parent_self, node):
            seen["during"] = npu_codegen._npu_force_nonlinearize.get()
            return hook

        setattr(self._base, hook, recorder)
        try:
            result = self._call_hook(hook)
        finally:
            setattr(self._base, hook, self._saved[hook])

        self.assertEqual(result, hook)
        self.assertTrue(seen["during"])
        self.assertFalse(npu_codegen._npu_force_nonlinearize.get())

    def test_staged_hook_enters_the_scope(self):
        self.assert_hook_enters_scope("codegen_staged_reduction")

    def test_nested_hook_enters_the_scope(self):
        self.assert_hook_enters_scope("codegen_nested_reduction")

    def test_both_hooks_are_overridden(self):
        for hook in self.HOOKS:
            self.assertTrue(
                callable(getattr(npu_codegen.NPUTritonScheduling, hook, None)),
                f"NPUTritonScheduling must override {hook}",
            )

    def test_missing_parent_hook_reports_the_torch_version(self):
        scheduler = self._scheduler()
        with self.assertRaises(NotImplementedError) as ctx:
            scheduler._npu_codegen_derived_tree_reduction(
                "_npu_hook_missing_in_this_build", None
            )
        self.assertIn("_npu_hook_missing_in_this_build", str(ctx.exception))

    def test_hook_scope_is_restored_when_the_parent_raises(self):
        if "codegen_nested_reduction" not in self._saved:
            self.skipTest("codegen_nested_reduction is not part of this build")

        def boom(parent_self, node):
            raise RuntimeError("nested codegen failed")

        self._base.codegen_nested_reduction = boom
        try:
            with self.assertRaises(RuntimeError):
                self._call_hook("codegen_nested_reduction")
        finally:
            self._base.codegen_nested_reduction = self._saved[
                "codegen_nested_reduction"
            ]
        self.assertFalse(npu_codegen._npu_force_nonlinearize.get())


class TestBackendScopedInductorPatches(TestCase):
    """The two allowlist patches must not survive into the default backend.

    ``restore_inductor_baseline()`` does not undo them, and the default (non
    experimental) Triton backend reports ``"triton"`` as well, so the decision
    has to name ``triton_experimental`` explicitly.
    """

    def test_npu_fusion_allowlist_requires_the_experimental_backend(self):
        from torch._inductor import scheduler

        gate = getattr(scheduler, "_is_gpu_triton_backend", None)
        if not getattr(scheduler, "_npu_is_gpu_triton_backend_installed", False):
            self.skipTest("NPU allowlist patch is not installed in this build")

        node = _DeviceProbe(torch.device("npu", 0))
        self.assertTrue(gate(node, node))
        with mock.patch.dict(
            os.environ, {"TORCHINDUCTOR_NPU_BACKEND": "default"}
        ):
            self.assertFalse(gate(node, node))
        # The mixed-device guard is independent of the backend name.
        self.assertFalse(gate(node, _DeviceProbe(torch.device("cpu"))))

    def test_benchmark_device_type_requires_the_experimental_backend(self):
        import torch._inductor.runtime.benchmarking as benchmarking

        get_type = getattr(benchmarking, "_get_default_gpu_device_type", None)
        if not getattr(
            benchmarking, "_npu_default_gpu_device_type_installed", False
        ):
            self.skipTest(
                "NPU default-device-type patch is not installed in this build"
            )

        # Newer upstream already resolves "npu" itself (get_gpu_type() sees
        # the registered accelerator), so a non-experimental backend is
        # checked for delegating to the captured upstream implementation
        # instead of for a hard-coded value.
        upstream = inspect.getclosurevars(get_type).nonlocals[
            "_orig_default_gpu_device_type"
        ]
        self.assertEqual(get_type(), "npu")

        calls = []
        real_backend = npu_codegen._npu_inductor_backend

        def spy():
            calls.append(1)
            return real_backend()

        with mock.patch.object(npu_codegen, "_npu_inductor_backend", spy):
            with mock.patch.dict(
                os.environ, {"TORCHINDUCTOR_NPU_BACKEND": "default"}
            ):
                self.assertEqual(get_type(), upstream())
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    run_tests()
