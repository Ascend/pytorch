# Copyright (c) 2026, Huawei Technologies Co., Ltd
"""Unit tests for NPU launcher packed-metadata normalization scope.

The triton-ascend C launcher indexes packed metadata as a dict and requires
``kernel_name``, while cached or subprocess-deserialized compile results can
carry a namedtuple. Normalization must reach NPU compile results carrying that
required field only and must leave non-NPU results and other schemas alone.

Importing ``torch_npu._inductor`` loads the Inductor backend and mutates
process-global registry state, so each test imports the real production
modules and runs its assertions in a fresh subprocess.
"""

import collections
import os
import subprocess
import sys
import types
import unittest
from unittest import mock


KernelMetadata = collections.namedtuple(
    "KernelMetadata", ("debug", "hash", "kernel_name", "tensor_kinds")
)
KernelMetadataWithoutTensorKinds = collections.namedtuple(
    "KernelMetadata", ("debug", "hash", "kernel_name")
)
OtherMetadata = collections.namedtuple("OtherMetadata", ("debug", "hash"))


def _result(device_type=None, backend=None, packed_metadata=None):
    kernel = types.SimpleNamespace(packed_metadata=packed_metadata)
    if backend is not None:
        kernel.metadata = types.SimpleNamespace(
            target=types.SimpleNamespace(backend=backend)
        )
    else:
        kernel.metadata = None
    result = types.SimpleNamespace(kernel=kernel)
    if device_type is not None:
        result.compile_meta = {"device_type": device_type}
    else:
        result.compile_meta = None
    return result


def _isolated_cases():
    class _IsolatedPackedMetadataCases(unittest.TestCase):
        def setUp(self):
            self.namedtuple_meta = KernelMetadata(
                debug=False, hash="h", kernel_name="k", tensor_kinds=()
            )

        def test_binary_normalization_accepts_namedtuple_only(self):
            import torch_npu  # noqa: F401
            from torch_npu._inductor.runtime import (
                triton_heuristics as runtime_th,
            )

            binary = types.SimpleNamespace(packed_metadata=self.namedtuple_meta)
            runtime_th._normalize_npu_packed_metadata(binary)
            self.assertIsInstance(binary.packed_metadata, dict)
            self.assertEqual(
                binary.packed_metadata,
                {
                    "debug": False,
                    "hash": "h",
                    "kernel_name": "k",
                    "tensor_kinds": (),
                },
            )
            already_dict = {"kernel_name": "k"}
            binary_dict = types.SimpleNamespace(packed_metadata=already_dict)
            runtime_th._normalize_npu_packed_metadata(binary_dict)
            self.assertIs(binary_dict.packed_metadata, already_dict)
            binary_other = types.SimpleNamespace(packed_metadata=object())
            marker = binary_other.packed_metadata
            runtime_th._normalize_npu_packed_metadata(binary_other)
            self.assertIs(binary_other.packed_metadata, marker)

        def test_normalization_guard_requires_a_real_namedtuple(self):
            import torch_npu  # noqa: F401
            from torch_npu._inductor.runtime import (
                triton_heuristics as runtime_th,
            )

            # A namedtuple carrying only the launcher-required field still
            # normalizes, and that required key survives the conversion.
            only_required = KernelMetadataWithoutTensorKinds(
                debug=False, hash="h", kernel_name="k"
            )
            binary = types.SimpleNamespace(packed_metadata=only_required)
            runtime_th._normalize_npu_packed_metadata(binary)
            self.assertEqual(
                binary.packed_metadata,
                {"debug": False, "hash": "h", "kernel_name": "k"},
            )

            # Objects that only look like a namedtuple must be left alone, so
            # that every launcher entry point keeps the same normalization
            # scope. A duck-typed guard such as "not a dict and has _asdict"
            # would convert the first two probes below.
            class _AsDictOnly:
                def _asdict(self):
                    return {"kernel_name": "k"}

            class _UncallableAsDict(tuple):
                _fields = ("kernel_name",)
                _asdict = "not callable"

            probes = (
                ("asdict_without_tuple", _AsDictOnly()),
                ("uncallable_asdict", _UncallableAsDict()),
                ("plain_tuple_without_fields", ("kernel_name",)),
            )
            for label, probe in probes:
                with self.subTest(probe=label):
                    other = types.SimpleNamespace(packed_metadata=probe)
                    marker = other.packed_metadata
                    runtime_th._normalize_npu_packed_metadata(other)
                    self.assertIs(other.packed_metadata, marker)

        def test_compile_result_normalization_is_npu_and_schema_scoped(self):
            import torch_npu  # noqa: F401
            from torch_npu._inductor.runtime import (
                triton_heuristics as runtime_th,
            )

            cases = (
                (
                    "npu_compile_meta_dict",
                    _result(
                        device_type="npu",
                        backend="cann",
                        packed_metadata=self.namedtuple_meta,
                    ),
                    True,
                ),
                (
                    "npu_compile_meta_namedtuple",
                    _result(
                        device_type="npu",
                        packed_metadata=self.namedtuple_meta,
                    ),
                    True,
                ),
                (
                    "npu_target_backend_only",
                    _result(backend="npu", packed_metadata=self.namedtuple_meta),
                    True,
                ),
                (
                    "npu_kernel_name_only",
                    _result(
                        device_type="npu",
                        packed_metadata=KernelMetadataWithoutTensorKinds(
                            debug=False, hash="h", kernel_name="k"
                        ),
                    ),
                    True,
                ),
                (
                    "cuda_compile_meta",
                    _result(
                        device_type="cuda",
                        backend="npu",
                        packed_metadata=self.namedtuple_meta,
                    ),
                    False,
                ),
                (
                    "cpu_target_only",
                    _result(backend="cpu", packed_metadata=self.namedtuple_meta),
                    False,
                ),
                (
                    "unknown_compile_meta",
                    _result(device_type="xpu", packed_metadata=self.namedtuple_meta),
                    False,
                ),
                (
                    "npu_other_schema",
                    _result(
                        device_type="npu",
                        packed_metadata=OtherMetadata(debug=False, hash="h"),
                    ),
                    False,
                ),
                (
                    "npu_already_dict",
                    _result(
                        device_type="npu",
                        packed_metadata={"kernel_name": "k"},
                    ),
                    False,
                ),
                (
                    "npu_non_namedtuple",
                    _result(device_type="npu", packed_metadata="raw"),
                    False,
                ),
            )
            for label, result, expected_changed in cases:
                before = result.kernel.packed_metadata
                with self.subTest(label=label):
                    changed = runtime_th._normalize_npu_compile_result_packed_metadata(
                        result
                    )
                    self.assertIs(changed, expected_changed)
                    if expected_changed:
                        self.assertIsInstance(result.kernel.packed_metadata, dict)
                        self.assertEqual(
                            result.kernel.packed_metadata["kernel_name"], "k"
                        )
                    else:
                        self.assertIs(result.kernel.packed_metadata, before)

        def test_patch_wrapper_is_idempotent_and_scopes_launcher(self):
            import torch_npu  # noqa: F401
            from torch_npu._inductor.runtime import (
                triton_heuristics as runtime_th,
            )
            import torch._inductor.runtime.triton_heuristics as upstream_th

            class FakeUpstreamCompileResult:
                def __init__(self, result):
                    self.kernel = result.kernel
                    self.compile_meta = result.compile_meta
                    self.calls = 0

                def make_launcher(self):
                    self.calls += 1
                    return "original-launcher"

            with mock.patch.object(
                upstream_th, "TritonCompileResult", FakeUpstreamCompileResult
            ):
                runtime_th._patch_triton_compile_result_metadata()
                first = FakeUpstreamCompileResult.make_launcher
                self.assertTrue(
                    getattr(first, "_npu_normalizes_packed_metadata", False)
                )
                runtime_th._patch_triton_compile_result_metadata()
                self.assertIs(FakeUpstreamCompileResult.make_launcher, first)

                npu_result = FakeUpstreamCompileResult(
                    _result(device_type="npu", packed_metadata=self.namedtuple_meta)
                )
                self.assertEqual(npu_result.make_launcher(), "original-launcher")
                self.assertEqual(npu_result.calls, 1)
                self.assertIsInstance(npu_result.kernel.packed_metadata, dict)
                self.assertEqual(
                    npu_result.kernel.packed_metadata["kernel_name"], "k"
                )

                cpu_meta = KernelMetadata(
                    debug=False, hash="h", kernel_name="k", tensor_kinds=()
                )
                cpu_result = FakeUpstreamCompileResult(
                    _result(device_type="cpu", packed_metadata=cpu_meta)
                )
                self.assertEqual(cpu_result.make_launcher(), "original-launcher")
                self.assertEqual(cpu_result.calls, 1)
                self.assertIs(cpu_result.kernel.packed_metadata, cpu_meta)

        def test_backend_switch_restores_upstream_launcher(self):
            import torch_npu._inductor as npu_inductor
            from torch_npu.utils._dynamo import _InductorNpuRegistry
            import torch._inductor.runtime.triton_heuristics as upstream_th

            def original_launcher(result):
                return result.kernel.packed_metadata

            backends = ("default", "triton_experimental", "dvm")
            loaders = {backend: mock.Mock() for backend in backends}
            with (
                mock.patch.object(
                    upstream_th.TritonCompileResult, "make_launcher", original_launcher
                ),
                mock.patch.object(_InductorNpuRegistry, "_loaded_backend", None),
                mock.patch.dict(npu_inductor._BACKEND_LOADERS, loaders),
                mock.patch("torch_npu.utils._dynamo.has_triton", return_value=True),
                mock.patch(
                    "torch_npu._inductor.lowering_patch.restore_inductor_baseline"
                ),
                mock.patch.object(npu_inductor, "_apply_npu_cpp_march_default"),
                mock.patch.object(npu_inductor, "patch_device_to_aten"),
                mock.patch(
                    "torch_npu._inductor.fx_passes.overlap_scheduling.patch_overlap_scheduling"
                ),
                mock.patch(
                    "torch_npu._inductor.fx_passes.c10d_wait.patch_c10d_wait_pass"
                ),
                mock.patch(
                    "torch_npu._inductor.fx_compile_context.note_backend_baseline_fallbacks"
                ),
            ):
                previous_launcher = None
                for backend in (
                    "default", "triton_experimental", "triton_experimental",
                    "dvm", "triton_experimental", "default",
                ):
                    with mock.patch.dict(
                        os.environ, {"TORCHINDUCTOR_NPU_BACKEND": backend}
                    ):
                        npu_inductor._load_backend()
                    self.assertEqual(_InductorNpuRegistry._loaded_backend, backend)
                    launcher = upstream_th.TritonCompileResult.make_launcher
                    result = _result(
                        device_type="npu", packed_metadata=self.namedtuple_meta
                    )
                    if backend == "triton_experimental":
                        self.assertIs(launcher.__wrapped__, original_launcher)
                        self.assertEqual(launcher(result)["kernel_name"], "k")
                        if previous_launcher is not None and getattr(
                            previous_launcher, "_npu_normalizes_packed_metadata", False
                        ):
                            self.assertIs(launcher, previous_launcher)
                    else:
                        self.assertIs(launcher, original_launcher)
                        self.assertIs(launcher(result), self.namedtuple_meta)
                    previous_launcher = launcher

                self.assertEqual(loaders["default"].call_count, 2)
                self.assertEqual(loaders["triton_experimental"].call_count, 2)
                loaders["dvm"].assert_called_once_with()

    return _IsolatedPackedMetadataCases


def _run_isolated_case(case_name):
    cases = _isolated_cases()
    suite = unittest.TestSuite([cases(case_name)])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        return 0
    if result.errors:
        return 2
    return 1


class TestNpuPackedMetadataNormalization(unittest.TestCase):
    def _assert_isolated_case(self, case_name):
        command = [
            sys.executable,
            os.path.abspath(__file__),
            "--isolated-case",
            case_name,
        ]
        completed = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=300,
        )
        details = (
            f"isolated case {case_name} exited with {completed.returncode}\n"
            f"command: {command}\n"
            f"output:\n{completed.stdout}"
        )
        if completed.returncode == 1:
            self.fail(details)
        if completed.returncode != 0:
            raise RuntimeError(details)

    def test_binary_normalization_accepts_namedtuple_only(self):
        self._assert_isolated_case("test_binary_normalization_accepts_namedtuple_only")

    def test_compile_result_normalization_is_npu_and_schema_scoped(self):
        self._assert_isolated_case(
            "test_compile_result_normalization_is_npu_and_schema_scoped"
        )

    def test_normalization_guard_requires_a_real_namedtuple(self):
        self._assert_isolated_case(
            "test_normalization_guard_requires_a_real_namedtuple"
        )

    def test_patch_wrapper_is_idempotent_and_scopes_launcher(self):
        self._assert_isolated_case("test_patch_wrapper_is_idempotent_and_scopes_launcher")

    def test_backend_switch_restores_upstream_launcher(self):
        self._assert_isolated_case("test_backend_switch_restores_upstream_launcher")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--isolated-case":
        raise SystemExit(_run_isolated_case(sys.argv[2]))
    unittest.main()
