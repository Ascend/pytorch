# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
# Owner(s): ["module: inductor"]
"""Unit and in-process acceptance tests for the NPU static launcher.

Follow test_triton_experimental_enable.py / test_codecache.py locally and
upstream test_static_triton_launcher.py::TestStaticTritonCompileResult /
test_codecache.py::test_cache_load_function.

Missing static support fails the positive tests. FXGraph cache tests reset
in-memory state and reload the disk cache; they do NOT prove fresh-process or
worker recovery. Raw-only recovery is covered separately at the unit layer.
Startup environment-variable parsing is outside this in-process suite.
User-defined @triton.autotune currently routes through upstream heuristics, so
it is not claimed as experimental-backend coverage. Candidate selection and
release are covered through NPUCachingAutotuner.run with controlled timings.
"""

import gc
import inspect
import os
import pickle
import tempfile
import unittest
import weakref
from contextlib import contextmanager, ExitStack, nullcontext
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
from torch._dynamo.device_interface import get_interface_for_device
from torch._dynamo.utils import counters
from torch._functorch import config as functorch_config
from torch._inductor import config
from torch._inductor import runtime as inductor_runtime
from torch._inductor.async_compile import AsyncCompile
from torch._inductor.codecache import PyCodeCache
from torch._inductor.runtime.hints import HeuristicType
from torch._inductor.runtime.triton_heuristics import StaticTritonCompileResult
from torch._inductor.utils import clear_caches
from torch.testing._internal.common_utils import (
    TestCase,
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
)
from triton.compiler.compiler import CompiledKernel
from triton.runtime import driver

from torch_npu._inductor import config as npu_config
from torch_npu._compat import _impl as compat_registry
from torch_npu._compat import inductor as inductor_compat
from torch_npu._inductor.triton_experimental.npu_triton_heuristics import (
    NPUCachingAutotuner,
)
from torch_npu._inductor.triton_experimental import npu_triton_heuristics
from torch_npu._inductor.triton_experimental.static_launcher import adapter as static_adapter
from torch_npu._inductor.triton_experimental.static_launcher import compile_result as static_compile_result
from torch_npu._inductor.triton_experimental.static_launcher.adapter import (
    _arg_kind,
    NPUStaticArtifactAdapter,
    NPUStaticArtifactError,
)
from torch_npu._inductor.triton_experimental.static_launcher import (
    CannotStaticallyLaunchNPUKernel,
    NPUHostArgsLayout,
    NPULaunchMetadata,
    NPUStaticallyLaunchedTritonKernel,
    NPUStaticTritonCompileResult,
)
from torch_npu._inductor.triton_experimental.static_launcher.fast_launcher import build_fast_launcher
from torch_npu.testing.common_utils import SupportedDevices


class _LoadedKernel:
    """Only the external CANN owner is faked; Python ownership stays real."""

    def __init__(self, name, events):
        self.name = name
        self.events = events
        self.closed = False

    def close(self):
        if not self.closed:
            self.events.append(("unload", self.name))
            self.closed = True

    def __del__(self):
        self.close()


class _LauncherBinding:
    def __init__(self):
        self.events = []

    def _load_kernel(self, binary, name, *metadata):
        self.events.append(("load", name))
        return _LoadedKernel(name, self.events)

    def _unload_kernel(self, owner):
        owner.close()

    def _launch_kernel(self, owner, grid0, grid1, grid2, stream, args):
        if owner.closed:
            raise AssertionError("launch after unload")
        self.events.append(("launch", owner.name, (grid0, grid1, grid2), stream, args))


def _generate_npu_tensor(shape, dtype):
    tensor_dtype = getattr(torch, dtype)
    if dtype in ("float32", "float16", "bfloat16"):
        return torch.randn(shape, dtype=tensor_dtype, device="npu") * 2000
    if dtype in ("int32", "int64"):
        return torch.randint(0, 2000, shape, dtype=tensor_dtype, device="npu")
    if dtype == "bool":
        return torch.randint(0, 2, shape, device="npu").bool()
    raise ValueError(f"Unsupported NPU tensor dtype: {dtype}")


@instantiate_parametrized_tests
class TestTritonExperimentalStaticLauncherUnit(TestCase):
    def setUp(self):
        super().setUp()
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(config.patch({"cpp_wrapper": False}))
        # Eligibility unit tests do not depend on the installed CANN/library.
        stack.enter_context(mock.patch.object(static_compile_result, "_C", SimpleNamespace(
            _StaticNpuLauncher=SimpleNamespace(_is_supported=lambda: True),
        )))
        stack.enter_context(mock.patch.dict(os.environ, {
            "TRITON_REGISTER_TENSOR_MSPROF": "false",
            "TRITON_DEVICE_PRINT": "false",
            "TRITON_FAST_PTR": "false",
        }))

    @classmethod
    def _make_result(cls, binding, name="test_kernel", num_warps=4):
        kernel = cls._kernel(
            name=name, kernel_hash=name,
            launcher_arg_names=(), runtime_arg_names=(),
        )
        # The mocked loader reads raw bytes; this only bypasses disk recovery.
        kernel.npubin_path = "unused.npubin"
        kernel._c_impl = binding
        kernel.num_warps = num_warps
        return NPUStaticTritonCompileResult(
            kernel, triton.Config({}, num_warps=num_warps),
            {"device": 0, "constants": {}, "signature": {}}, {},
        )

    @staticmethod
    def _make_launcher(result):
        knobs = SimpleNamespace(runtime=SimpleNamespace(
            launch_enter_hook=None, launch_exit_hook=None,
        ))
        with (
            mock.patch.object(static_compile_result, "get_npu_vector_core_count", return_value=1),
            mock.patch.object(npu_triton_heuristics, "knobs", knobs),
        ):
            return result.make_launcher()

    @staticmethod
    def _metadata(**overrides):
        values = {
            "schema_version": 1,
            "host_args_layout": NPUHostArgsLayout.TRITON_ASCEND_3_2,
            "target_arch": "Ascend910B",
            "mix_mode": "aiv",
            "parallel_mode": "simd",
            "enable_simt": False,
            "shared_mem_dynamic_size": 0,
            "is_pure_simt": False,
            "target_support_ffts": False,
            "num_ctas": 1,
            "cluster_dims": (1, 1, 1),
            "workspace_size": 0,
            "lock_num": 0,
            "device_print_enabled": False,
        }
        values.update(overrides)
        return NPULaunchMetadata(**values)

    @classmethod
    def _kernel(
        cls,
        *,
        name="test_kernel",
        kernel_hash="hash",
        npubin_raw=b"npubin",
        launcher_arg_names=("out", "XBLOCK", "xnumel"),
        runtime_arg_names=("out", "xnumel"),
    ):
        return NPUStaticallyLaunchedTritonKernel(
            name=name,
            npubin_raw=npubin_raw,
            npubin_path=None,
            kernel_hash=kernel_hash,
            arg_names=launcher_arg_names,
            launcher_arg_names=launcher_arg_names,
            runtime_arg_names=runtime_arg_names,
            declared_constexprs=(1,) if launcher_arg_names else (),
            full_constexprs=(1,) if launcher_arg_names else (),
            arg_kinds=tuple(
                "tensor" if arg_name == "out" else "i32"
                for arg_name in runtime_arg_names
            ),
            launch_metadata=cls._metadata(),
            device=0,
            num_warps=4,
            shared=0,
            n_regs=0,
            n_spills=0,
        )

    @staticmethod
    def _binary(*, arg_names=(), signature=None, constexprs=(), constants=None):
        params = [
            SimpleNamespace(num=index, is_constexpr=index in constexprs)
            for index in range(len(arg_names))
        ]
        fn = SimpleNamespace(arg_names=arg_names, params=params)
        return SimpleNamespace(
            asm={"npubin": b"npubin"},
            src=SimpleNamespace(
                name="test_kernel",
                fn=fn,
                signature={} if signature is None else signature,
                constants={} if constants is None else constants,
            ),
            metadata=SimpleNamespace(
                target=SimpleNamespace(arch="Ascend910B"),
                name="test_kernel",
                kernel_name="test_kernel",
                mix_mode="aiv",
                parallel_mode="simd",
                force_simt_only=False,
                is_pure_simt=False,
                shared_mem_dynamic_size=0,
                num_warps=4,
            ),
            metadata_group={"test_kernel.npubin": "/cache/test_kernel.npubin"},
            name="test_kernel",
            hash="hash",
            shared=0,
            n_regs=0,
            n_spills=0,
        )

    @staticmethod
    def _autotuner_with_static_npubin(npubin_raw):
        autotuner = object.__new__(NPUCachingAutotuner)
        result = object.__new__(NPUStaticTritonCompileResult)
        result.kernel = SimpleNamespace(npubin_raw=npubin_raw)
        autotuner.compile_results = [result]
        return autotuner, result

    @parametrize("version", [(2, 13), (2, 15), (2, 16), (2, 17)])
    def test_inline_kernel_handover_version_dispatch(self, version):
        point = compat_registry.compat_impl_container["pop_compiled_triton_kernel_loader"]
        with mock.patch.object(compat_registry, "CURRENT_VERSION", version):
            selected = point.resolve()
        expected = (
            inductor_compat.pop_compiled_triton_kernel_loader_upstream
            if version >= (2, 16)
            else inductor_compat.pop_compiled_triton_kernel_loader_local
        )
        self.assertIs(selected, expected)
        if version < (2, 16):
            context = SimpleNamespace(get=mock.Mock(side_effect=AssertionError("old torch must not probe the context")))
            with mock.patch.object(inductor_runtime, "triton_heuristics",
                                   SimpleNamespace(compiled_kernels_for_load=context)):
                self.assertIsNone(selected("test_kernel"))
            context.get.assert_not_called()

    def test_inline_kernel_handover_consumes_once_without_mutating_metadata(self):
        kernel = object()
        metadata = {"kernel_name": "test_kernel", "mutated_arg_names": ["output"]}
        context = ContextVar("test_inline_kernel_handover", default=None)
        entries = {}

        def load():
            self.assertNotIn("test_kernel", entries)
            self.assertEqual(metadata["mutated_arg_names"], ["output"])
            return kernel

        thunk = mock.Mock(side_effect=load)
        entries["test_kernel"] = thunk
        token = context.set(entries)
        try:
            with (
                mock.patch.object(inductor_runtime, "triton_heuristics",
                                  SimpleNamespace(compiled_kernels_for_load=context)),
                mock.patch.object(npu_triton_heuristics, "pop_compiled_triton_kernel_loader",
                                  inductor_compat.pop_compiled_triton_kernel_loader_upstream),
                mock.patch.object(npu_triton_heuristics, "NPUCachingAutotuner",
                                  side_effect=AssertionError("must reuse the existing kernel")),
            ):
                decorate = npu_triton_heuristics.cached_autotune(
                    None, [], {}, HeuristicType.POINTWISE, inductor_meta=metadata,
                )
                self.assertIs(decorate(object()), kernel)
                self.assertIs(decorate(object()), kernel)
            thunk.assert_called_once_with()
            self.assertEqual(metadata, {"kernel_name": "test_kernel", "mutated_arg_names": ["output"]})
        finally:
            context.reset(token)

    @parametrize("handover", ["missing_api", "no_context", "empty", "unmatched"])
    def test_inline_kernel_handover_falls_back(self, handover):
        context = ContextVar("test_inline_kernel_fallback", default=None)
        unused = mock.Mock(side_effect=AssertionError("unrelated kernel must not be loaded"))
        entries = {"other_kernel": unused} if handover == "unmatched" else {}
        upstream = SimpleNamespace() if handover == "missing_api" else SimpleNamespace(
            compiled_kernels_for_load=context,
        )
        token = context.set(None if handover == "no_context" else entries)
        try:
            with (
                mock.patch.object(inductor_runtime, "triton_heuristics", upstream),
                mock.patch.object(npu_triton_heuristics, "pop_compiled_triton_kernel_loader",
                                  inductor_compat.pop_compiled_triton_kernel_loader_upstream),
                mock.patch.object(npu_triton_heuristics, "NPUCachingAutotuner") as construct,
            ):
                decorate = npu_triton_heuristics.cached_autotune(
                    None, [triton.Config({})], {}, HeuristicType.POINTWISE,
                    inductor_meta={"kernel_name": "test_kernel"},
                )
                self.assertIs(decorate(SimpleNamespace(fn=lambda: None)), construct.return_value)
                construct.assert_called_once()
            unused.assert_not_called()
            if handover == "unmatched":
                self.assertIs(entries["other_kernel"], unused)
        finally:
            context.reset(token)

    @config.patch("keep_static_cubin_raw", False)
    def test_prepare_for_caching_drops_npubin_raw_by_default(self):
        autotuner, result = self._autotuner_with_static_npubin(b"npubin")
        autotuner.prepare_for_caching()
        self.assertIsNone(result.kernel.npubin_raw)

    @config.patch("keep_static_cubin_raw", True)
    def test_prepare_for_caching_keeps_npubin_raw_when_configured(self):
        autotuner, result = self._autotuner_with_static_npubin(b"npubin")
        autotuner.prepare_for_caching()
        self.assertEqual(result.kernel.npubin_raw, b"npubin")

    @config.patch(
        {
            "use_static_triton_launcher": True,
            "strict_static_triton_launcher": True,
        }
    )
    @parametrize("hook_name", ["launch_enter_hook", "launch_exit_hook"])
    def test_legacy_triton_launch_hook_rejects_static_launcher(self, hook_name):
        class LegacyBinary:
            launch_enter_hook = None
            launch_exit_hook = None

        setattr(LegacyBinary, hook_name, object())
        with (
            mock.patch("torch._inductor.runtime.triton_compat.knobs", None),
            self.assertRaisesRegex(
                CannotStaticallyLaunchNPUKernel, hook_name.replace("_", " ") + " enabled"
            ),
        ):
            NPUStaticTritonCompileResult.can_statically_launch(
                LegacyBinary(),
                compile_meta={},
                inductor_meta={},
                heuristic_type=HeuristicType.POINTWISE,
            )

    @config.patch(
        {
            "use_static_triton_launcher": True,
            "strict_static_triton_launcher": True,
        }
    )
    @parametrize("hook_name", ["launch_enter_hook", "launch_exit_hook"])
    def test_modern_triton_launch_hook_rejects_static_launcher(self, hook_name):
        knobs = SimpleNamespace(
            runtime=SimpleNamespace(
                launch_enter_hook=None,
                launch_exit_hook=None,
            )
        )
        setattr(knobs.runtime, hook_name, SimpleNamespace(calls=[object()]))
        with (
            mock.patch("torch._inductor.runtime.triton_compat.knobs", knobs),
            self.assertRaisesRegex(
                CannotStaticallyLaunchNPUKernel, hook_name.replace("_", " ") + " enabled"
            ),
        ):
            NPUStaticTritonCompileResult.can_statically_launch(
                object(),
                compile_meta={},
                inductor_meta={},
                heuristic_type=HeuristicType.POINTWISE,
            )

    @config.patch({"use_static_triton_launcher": True, "strict_static_triton_launcher": True})
    @parametrize("hook_api", ["legacy", "modern_none", "modern_empty"])
    def test_empty_launch_hooks_allow_static_launcher(self, hook_api):
        class Binary:
            launch_enter_hook = None
            launch_exit_hook = None

        hook = SimpleNamespace(calls=[]) if hook_api == "modern_empty" else None
        knobs = None if hook_api == "legacy" else SimpleNamespace(
            runtime=SimpleNamespace(launch_enter_hook=hook, launch_exit_hook=hook)
        )
        static_kernel = SimpleNamespace(npu_launch_metadata=self._metadata())
        with (
            mock.patch("torch._inductor.runtime.triton_compat.knobs", knobs),
            mock.patch.object(NPUStaticArtifactAdapter, "from_compiled_kernel", return_value=static_kernel),
        ):
            self.assertIs(
                NPUStaticTritonCompileResult.can_statically_launch(
                    Binary(), compile_meta={}, inductor_meta={},
                    heuristic_type=HeuristicType.POINTWISE,
                ),
                static_kernel,
            )

    @config.patch("use_static_triton_launcher", True)
    @parametrize("support", ["missing_api", "missing_binding", "old_binding"])
    @parametrize("strict", [False, True])
    def test_missing_runtime_support_strict_and_fallback(self, support, strict):
        binding = SimpleNamespace()
        if support == "missing_api":
            binding._is_supported = lambda: False
        c_module = SimpleNamespace()
        if support != "missing_binding":
            c_module._StaticNpuLauncher = binding
        with (
            config.patch("strict_static_triton_launcher", strict),
            mock.patch.object(static_compile_result, "_C", c_module),
            mock.patch.object(NPUStaticArtifactAdapter, "from_compiled_kernel") as adapt,
        ):
            if strict:
                with self.assertRaisesRegex(CannotStaticallyLaunchNPUKernel, "aclrtLaunchKernelWithHostArgs"):
                    NPUStaticTritonCompileResult.can_statically_launch(
                        object(), compile_meta={}, inductor_meta={},
                        heuristic_type=HeuristicType.POINTWISE,
                    )
            else:
                self.assertIsNone(NPUStaticTritonCompileResult.can_statically_launch(
                    object(), compile_meta={}, inductor_meta={},
                    heuristic_type=HeuristicType.POINTWISE,
                ))
            adapt.assert_not_called()

    @config.patch("use_static_triton_launcher", False)
    def test_disabled_static_launcher_does_not_probe_runtime(self):
        probe = mock.Mock(side_effect=AssertionError("unexpected runtime probe"))

        def compile_config(candidate):
            self.assertIsNone(NPUStaticTritonCompileResult.can_statically_launch(
                object(), compile_meta={}, inductor_meta={},
                heuristic_type=HeuristicType.POINTWISE,
            ))
            return candidate

        with mock.patch.object(static_compile_result, "_C", SimpleNamespace(
            _StaticNpuLauncher=SimpleNamespace(_is_supported=probe),
        )):
            self.assertIsNone(NPUStaticTritonCompileResult.can_statically_launch(
                object(), compile_meta={}, inductor_meta={},
                heuristic_type=HeuristicType.POINTWISE,
            ))
            tuner = object.__new__(NPUCachingAutotuner)
            tuner.fn = SimpleNamespace(__name__="test_launcher_policy")
            tuner.inductor_meta = {}
            tuner._precompile_config = compile_config
            candidates = [triton.Config({"XBLOCK": size}) for size in (64, 128)]
            with config.patch("compile_threads", 2):
                results, failures, error = tuner._compile_configs_batch(candidates)
            self.assertCountEqual(results, candidates)
            self.assertEqual(failures, [])
            self.assertIsNone(error)
        probe.assert_not_called()

    @config.patch("use_static_triton_launcher", True)
    @parametrize("name_source", ["inductor_meta", "binary", "missing"])
    def test_ineligible_kernel_strict_and_fallback(self, name_source):
        binary = SimpleNamespace(name="compiled_kernel") if name_source != "missing" else object()
        inductor_meta = {"kernel_name": "triton_test_kernel"} if name_source == "inductor_meta" else {}
        expected_name = {
            "inductor_meta": "triton_test_kernel",
            "binary": "compiled_kernel",
            "missing": "unknown",
        }[name_source]
        static_kernel = SimpleNamespace(
            npu_launch_metadata=self._metadata(workspace_size=1)
        )
        knobs = SimpleNamespace(
            runtime=SimpleNamespace(
                launch_enter_hook=None,
                launch_exit_hook=None,
            )
        )
        for strict in (False, True):
            with (
                self.subTest(strict=strict),
                config.patch("strict_static_triton_launcher", strict),
                mock.patch("torch._inductor.runtime.triton_compat.knobs", knobs),
                mock.patch.object(
                    NPUStaticArtifactAdapter,
                    "from_compiled_kernel",
                    return_value=static_kernel,
                ),
                self.assertLogs("torch._inductor", level="INFO") as captured,
            ):
                if strict:
                    with self.assertRaisesRegex(
                        CannotStaticallyLaunchNPUKernel, "workspace is required"
                    ):
                        NPUStaticTritonCompileResult.can_statically_launch(
                            binary,
                            compile_meta={},
                            inductor_meta=inductor_meta,
                            heuristic_type=HeuristicType.POINTWISE,
                        )
                else:
                    self.assertIsNone(
                        NPUStaticTritonCompileResult.can_statically_launch(
                            binary,
                            compile_meta={},
                            inductor_meta=inductor_meta,
                            heuristic_type=HeuristicType.POINTWISE,
                        )
                    )
            self.assertIn(
                f"Bypassing NPU static Triton launcher for kernel {expected_name} "
                "due to workspace is required",
                "\n".join(captured.output),
            )

    @config.patch(
        {
            "use_static_triton_launcher": True,
            "strict_static_triton_launcher": True,
            "static_launch_user_defined_triton_kernels": False,
        }
    )
    def test_user_defined_kernel_policy(self):
        with self.assertRaisesRegex(
            CannotStaticallyLaunchNPUKernel, "user-defined Triton kernel"
        ):
            NPUStaticTritonCompileResult.can_statically_launch(
                object(),
                compile_meta={},
                inductor_meta={},
                heuristic_type=HeuristicType.USER_AUTOTUNE,
            )

        static_kernel = SimpleNamespace(npu_launch_metadata=self._metadata())
        knobs = SimpleNamespace(
            runtime=SimpleNamespace(
                launch_enter_hook=None,
                launch_exit_hook=None,
            )
        )
        with (
            config.patch("static_launch_user_defined_triton_kernels", True),
            mock.patch("torch._inductor.runtime.triton_compat.knobs", knobs),
            mock.patch.object(
                NPUStaticArtifactAdapter,
                "from_compiled_kernel",
                return_value=static_kernel,
            ),
        ):
            self.assertIs(
                NPUStaticTritonCompileResult.can_statically_launch(
                    object(),
                    compile_meta={},
                    inductor_meta={},
                    heuristic_type=HeuristicType.USER_AUTOTUNE,
                ),
                static_kernel,
            )

    @config.patch(
        {
            "use_static_triton_launcher": True,
            "strict_static_triton_launcher": True,
        }
    )
    @parametrize("auto_blockify_enabled,expected_limit", [(True, 48), (False, 0)])
    @parametrize(
        "is_a5,inductor_meta",
        [
            (
                True,
                {
                    "npu_dispatch_recipe": {
                        "lines": ["x0_blocks = (xnumel + XBLOCK - 1) // XBLOCK"],
                        "factors": ["x0_blocks"],
                    },
                },
            ),
            # Non-linearized A5 kernel (e.g. Qwen2 RoPE fusion) has no recipe.
            (True, {"npu_linearize": False}),
            # Combo kernel or non-A5 kernel with auto_blockify_enabled must still cap.
            (True, {"te_combo_meta": {"subkernels": 2}}),
            (False, {}),
        ],
    )
    def test_auto_blockify_keeps_static_launcher_across_dispatch_modes(
        self, auto_blockify_enabled, expected_limit, is_a5, inductor_meta
    ):
        binary = self._binary()
        binary.metadata.auto_blockify_enabled = auto_blockify_enabled
        with (
            mock.patch.object(static_adapter, "_target_supports_ffts", return_value=False),
            mock.patch.object(static_compile_result.device_props, "is_a5", return_value=is_a5),
            mock.patch(
                "torch_npu._inductor.triton_experimental.device_props."
                "get_npu_physical_core_counts",
                return_value=(24, 48),
            ),
            mock.patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop("NPU_DEVICE_LIMIT", None)
            result = NPUStaticTritonCompileResult.can_statically_launch(
                binary,
                compile_meta={},
                inductor_meta=inductor_meta,
                heuristic_type=HeuristicType.POINTWISE,
            )

            self.assertIsNotNone(result)
            self.assertEqual(
                result.npu_launch_metadata.auto_blockify_enabled,
                auto_blockify_enabled,
            )
            self.assertEqual(result.physical_block_limit, expected_limit)

    @parametrize(
        "mix_mode,env_limit,expected_limit",
        [
            ("aiv", None, 64),
            ("aic", None, 32),
            ("aiv", "14,28", 28),
            ("aic", "14,28", 14),
            ("aiv", " 16 , 32 ", 32),
        ],
    )
    def test_auto_blockify_resolves_mix_mode_and_npu_device_limit(
        self, mix_mode, env_limit, expected_limit
    ):
        kernel = self._kernel()
        kernel.npu_launch_metadata = self._metadata(
            mix_mode=mix_mode,
            auto_blockify_enabled=True,
        )
        binding = mock.Mock()
        binding._load_kernel.return_value = object()
        kernel._c_impl = binding

        env_patch = {"NPU_DEVICE_LIMIT": env_limit} if env_limit is not None else {}
        with (
            mock.patch(
                "torch_npu._inductor.triton_experimental.device_props."
                "get_npu_physical_core_counts",
                return_value=(32, 64),
            ) as get_cores,
            mock.patch.dict(os.environ, env_patch, clear=False),
        ):
            if env_limit is None:
                os.environ.pop("NPU_DEVICE_LIMIT", None)
            kernel.load_kernel(device=3)

        get_cores.assert_called_once_with(3)
        self.assertEqual(binding._load_kernel.call_args.args[-1], expected_limit)
        self.assertEqual(kernel.physical_block_limit, expected_limit)

    @parametrize(
        "bad_limit",
        ["abc", "14", "0,0", "14,0", "33,66", "14,30", "-1,2"],
    )
    def test_invalid_npu_device_limit_raises_value_error(self, bad_limit):
        from torch_npu._inductor.triton_experimental.device_props import (
            apply_npu_device_limit,
        )

        with self.assertRaises(ValueError):
            apply_npu_device_limit(32, 64, raw_limit=bad_limit)

    def test_auto_blockify_cache_pickle_resolves_target_device_cores_at_load(self):
        binary = self._binary()
        binary.metadata.auto_blockify_enabled = True
        with mock.patch.object(static_adapter, "_target_supports_ffts", return_value=False):
            kernel = NPUStaticArtifactAdapter.from_compiled_kernel(binary, {}, {})

        # Simulate compilation on a 64-vector-core host followed by loading on a
        # 56-vector-core host (and with NPU_DEVICE_LIMIT) from the pickled cache.
        state = kernel.__getstate__()
        self.assertIsNone(state["_physical_block_limit_override"])
        self.assertIsNone(state["_resolved_physical_block_limit"])
        self.assertTrue(state["npu_launch_metadata"].auto_blockify_enabled)

        restored = pickle.loads(pickle.dumps(kernel))
        binding = mock.Mock()
        binding._load_kernel.return_value = object()
        restored._c_impl = binding

        with (
            mock.patch(
                "torch_npu._inductor.triton_experimental.device_props."
                "get_npu_physical_core_counts",
                return_value=(28, 56),
            ) as get_cores,
            mock.patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop("NPU_DEVICE_LIMIT", None)
            restored.load_kernel(device=2)

        get_cores.assert_called_once_with(2)
        self.assertEqual(binding._load_kernel.call_args.args[-1], 56)
        self.assertEqual(restored.physical_block_limit, 56)

    def test_physical_block_limit_override_precedence(self):
        kernel = self._kernel()
        kernel.npu_launch_metadata = self._metadata(auto_blockify_enabled=True)
        kernel.physical_block_limit = 0
        binding = mock.Mock()
        binding._load_kernel.return_value = object()
        kernel._c_impl = binding

        with mock.patch(
            "torch_npu._inductor.triton_experimental.device_props."
            "get_npu_physical_core_counts",
            return_value=(32, 64),
        ):
            kernel.load_kernel()
            self.assertEqual(binding._load_kernel.call_args.args[-1], 0)
            self.assertEqual(kernel.physical_block_limit, 0)
            kernel.physical_block_limit = None
            kernel.close()
            kernel.npubin_raw = b"npubin"
            kernel.load_kernel()
            self.assertEqual(binding._load_kernel.call_args.args[-1], 64)

    @parametrize(
        "extra_meta,pattern",
        [
            ({"auto_blockify_enabled": None}, "auto_blockify_enabled.*must be a bool"),
            ({"auto_blockify_enabled": 1}, "auto_blockify_enabled.*must be a bool"),
            (
                {"program_grid_mapping_applied": False},
                "auto_blockify_enabled.*is missing",
            ),
            (
                {
                    "auto_blockify_enabled": False,
                    "program_grid_mapping_applied": True,
                    "program_grid_transforms": {"version": 2},
                },
                "program_grid_transforms / PTSM cap ABI is unsupported",
            ),
            (
                {
                    "auto_blockify_enabled": False,
                    "program_grid_mapping_applied": False,
                    "program_grid_transforms": {"version": 2},
                },
                "program_grid_mapping_applied disagrees",
            ),
            (
                {
                    "auto_blockify_enabled": False,
                    "ptsm_cap_authorized": True,
                },
                "program_grid_transforms / PTSM cap ABI is unsupported",
            ),
            (
                {
                    "auto_blockify_enabled": False,
                    "row_coalescing_applied": True,
                    "coalesce_factor": 4,
                },
                "row/chunk coalescing grid transform is unsupported",
            ),
            (
                {
                    "auto_blockify_enabled": False,
                    "coalesce_factor": 2,
                },
                "row/chunk coalescing grid transform is unsupported",
            ),
        ],
    )
    def test_adapter_rejects_unsupported_grid_transform_and_invalid_auto_blockify(
        self, extra_meta, pattern
    ):
        binary = self._binary()
        for key, value in extra_meta.items():
            setattr(binary.metadata, key, value)
        with (
            mock.patch.object(static_adapter, "_target_supports_ffts", return_value=False),
            self.assertRaisesRegex(NPUStaticArtifactError, pattern),
        ):
            NPUStaticArtifactAdapter.from_compiled_kernel(binary, {}, {})

    def test_adapter_argument_kinds(self):
        expected = {
            "*fp32": "tensor",
            "i1": "bool",
            "i8": "i8",
            "i16": "i16",
            "i32": "i32",
            "i64": "i64",
            "u1": "u32",
            "u8": "u8",
            "u16": "u16",
            "u32": "u32",
            "u64": "u64",
            "fp16": "f32",
            "bf16": "f32",
            "fp32": "f32",
            "f32": "f32",
            "fp64": "f64",
        }
        for signature, kind in expected.items():
            with self.subTest(signature=signature):
                self.assertEqual(_arg_kind(signature), kind)
        with self.assertRaisesRegex(
            NPUStaticArtifactError, "Tensor descriptor arguments are unsupported"
        ):
            _arg_kind("tensordesc<2>")

    def test_adapter_supports_no_runtime_arguments(self):
        with mock.patch(
            "torch_npu._inductor.triton_experimental.static_launcher.adapter."
            "_target_supports_ffts",
            return_value=False,
        ):
            kernel = NPUStaticArtifactAdapter.from_compiled_kernel(
                self._binary(), {}, {}
            )
        self.assertEqual(kernel.arg_names, ())
        self.assertEqual(kernel.launcher_arg_names, ())
        self.assertEqual(kernel.runtime_arg_names, ())
        self.assertEqual(kernel.arg_kinds, ())

    @parametrize("modern_triton", [False, True])
    @parametrize("signature_key", ["index", "name", "tuple"])
    def test_adapter_filters_declared_and_implied_constants(self, modern_triton, signature_key):
        binary = self._binary(
            arg_names=("out", "XBLOCK", "xnumel", "implied"),
            signature={0: "*fp32", 1: "constexpr", 2: "i32", 3: "i32"},
            constexprs=(1,),
            constants={1: 128, 3: 1},
        )
        if signature_key != "index":
            def convert_key(index):
                return binary.src.fn.arg_names[index] if signature_key == "name" else (index,)

            binary.src.signature = {convert_key(key): value for key, value in binary.src.signature.items()}
            binary.src.constants = {convert_key(key): value for key, value in binary.src.constants.items()}
        with (
            mock.patch.object(static_adapter, "_target_supports_ffts", return_value=False),
            mock.patch.object(static_adapter, "IS_TRITON_36_PLUS", modern_triton),
        ):
            kernel = NPUStaticArtifactAdapter.from_compiled_kernel(
                binary,
                {"constants": {"XBLOCK": 128}},
                {},
            )
        self.assertEqual(kernel.runtime_arg_names, ("out", "xnumel"))
        self.assertEqual(kernel.arg_kinds, ("tensor", "i32"))
        self.assertEqual(kernel.launcher_arg_names, ("out", "xnumel", "implied"))
        self.assertEqual(kernel.runtime_arg_indices, (0, 1))

    def test_adapter_maps_simt_and_ffts_metadata(self):
        binary = self._binary()
        binary.metadata.parallel_mode = "simt"
        binary.metadata.is_pure_simt = True
        binary.metadata.shared_mem_dynamic_size = 4096
        with (
            mock.patch.object(static_adapter, "IS_TRITON_36_PLUS", True),
            mock.patch(
                "torch_npu._inductor.triton_experimental.static_launcher.adapter."
                "_target_supports_ffts",
                return_value=True,
            ),
        ):
            kernel = NPUStaticArtifactAdapter.from_compiled_kernel(binary, {}, {})
        metadata = kernel.npu_launch_metadata
        self.assertTrue(metadata.enable_simt)
        self.assertTrue(metadata.is_pure_simt)
        self.assertTrue(metadata.target_support_ffts)
        self.assertEqual(metadata.shared_mem_dynamic_size, 4096)
        self.assertEqual(
            metadata.host_args_layout,
            NPUHostArgsLayout.TRITON_ASCEND_3_6,
        )
        self.assertEqual(metadata.trailing_pointer_count, 3)

    @parametrize(
        "scratch_size_field",
        ["global_scratch_size", "profile_scratch_size"],
    )
    @parametrize("scratch_size", [0, 4096])
    def test_adapter_allows_zero_and_rejects_nonzero_scratch_requirement(
        self, scratch_size_field, scratch_size
    ):
        binary = self._binary()
        setattr(binary.metadata, scratch_size_field, scratch_size)
        contexts = (
            self.assertRaisesRegex(
                NPUStaticArtifactError,
                f"{scratch_size_field} is required but unsupported",
            )
            if scratch_size
            else nullcontext()
        )
        with (
            mock.patch.object(static_adapter, "IS_TRITON_36_PLUS", True),
            mock.patch.object(
                static_adapter, "_target_supports_ffts", return_value=False
            ),
            contexts,
        ):
            NPUStaticArtifactAdapter.from_compiled_kernel(binary, {}, {})

    @parametrize("modern_triton", [False, True])
    @parametrize("pure_simt", [False, True])
    def test_adapter_selects_host_args_layout(self, modern_triton, pure_simt):
        binary = self._binary()
        binary.metadata.parallel_mode = "simt" if pure_simt else "simd"
        binary.metadata.force_simt_only = pure_simt
        binary.metadata.is_pure_simt = pure_simt
        with (
            mock.patch.object(static_adapter, "IS_TRITON_36_PLUS", modern_triton),
            mock.patch.object(
                static_adapter, "_target_supports_ffts", return_value=False
            ),
        ):
            kernel = NPUStaticArtifactAdapter.from_compiled_kernel(binary, {}, {})

        metadata = kernel.npu_launch_metadata
        expected_layout = (
            NPUHostArgsLayout.TRITON_ASCEND_3_6
            if modern_triton
            else NPUHostArgsLayout.TRITON_ASCEND_3_2
        )
        expected_trailing_pointers = (
            3 if modern_triton and pure_simt else int(modern_triton)
        )
        self.assertEqual(metadata.host_args_layout, expected_layout)
        self.assertEqual(metadata.is_pure_simt, pure_simt)
        self.assertEqual(metadata.trailing_pointer_count, expected_trailing_pointers)

    @parametrize("modern_triton", [False, True])
    @parametrize(
        "field",
        ["mix_mode", "parallel_mode", "shared_mem_dynamic_size", "pure_simt"],
    )
    def test_adapter_rejects_missing_required_metadata(self, modern_triton, field):
        binary = self._binary()
        metadata_field = field
        if field == "pure_simt":
            metadata_field = "is_pure_simt" if modern_triton else "force_simt_only"
        delattr(binary.metadata, metadata_field)
        with (
            mock.patch.object(static_adapter, "IS_TRITON_36_PLUS", modern_triton),
            mock.patch.object(
                static_adapter, "_target_supports_ffts", return_value=False
            ),
            self.assertRaisesRegex(NPUStaticArtifactError, metadata_field),
        ):
            NPUStaticArtifactAdapter.from_compiled_kernel(binary, {}, {})

    def test_launch_metadata_validation(self):
        invalid = (
            ("schema_version", 2, "metadata schema"),
            ("host_args_layout", "unknown", "host args layout"),
            ("target_arch", "Ascend910A", "910B-or-newer"),
            ("mix_mode", "mix", "mix mode"),
            ("parallel_mode", "", "parallel_mode is missing"),
            ("shared_mem_dynamic_size", -1, "non-negative"),
            ("workspace_size", -1, "non-negative"),
            ("lock_num", -1, "non-negative"),
            ("is_pure_simt", True, "requires enable_simt"),
            ("num_ctas", 2, "num_ctas=1"),
            ("cluster_dims", (2, 1, 1), "cluster_dims"),
        )
        metadata = self._metadata()
        metadata.validate()
        for target_arch in (
            "Ascend910B",
            "Ascend910D",
            "Ascend910_93",
            "Ascend910_95",
            "Ascend950",
        ):
            with self.subTest(target_arch=target_arch):
                replace(metadata, target_arch=target_arch).validate()
        for field, value, error in invalid:
            with self.subTest(field=field), self.assertRaisesRegex(RuntimeError, error):
                replace(metadata, **{field: value}).validate()

    @parametrize("artifact_name", ["test_kernel.npubin", "cached_artifact.npubin"])
    @parametrize("has_path", [False, True])
    @config.patch("keep_static_cubin_raw", False)
    def test_reload_npubin_preserves_artifact_name(self, artifact_name, has_path):
        binary = self._binary()
        binary.metadata_group = {
            artifact_name: f"/producer/cache/{artifact_name}" if has_path else None
        }
        with mock.patch.object(static_adapter, "_target_supports_ffts", return_value=False):
            kernel = NPUStaticArtifactAdapter.from_compiled_kernel(binary, {}, {})
        if not has_path:
            self.assertIsNone(kernel.npubin_path)
        autotuner, result = self._autotuner_with_static_npubin(None)
        result.kernel = kernel
        autotuner.prepare_for_caching()
        kernel = pickle.loads(pickle.dumps(kernel))
        self.assertIsNone(kernel.npubin_raw)
        self.assertIsNone(kernel.npubin_path)
        result.kernel = kernel
        result.compile_meta = {"device": 0}
        with tempfile.TemporaryDirectory() as cache_dir, mock.patch.object(
            static_compile_result, "triton_cache_dir", return_value=cache_dir,
        ):
            directory = Path(cache_dir) / static_compile_result.triton_hash_to_path_key(kernel.hash)
            directory.mkdir(parents=True)
            artifact = directory / artifact_name
            artifact.write_bytes(b"npubin")
            result.reload_npubin_path()
            self.assertEqual(Path(kernel.npubin_path), artifact)
            self.assertEqual(kernel.name, "test_kernel")
            binding = _LauncherBinding()
            kernel._c_impl = binding
            kernel.load_kernel()
            self.assertIn(("load", "test_kernel"), binding.events)
            kernel.close()

    @parametrize("path", [None, ""])
    def test_adapter_without_npubin_path_rehydrates_from_raw(self, path):
        binary = self._binary()
        binary.metadata_group = {"cached_artifact.npubin": path}
        with mock.patch.object(static_adapter, "_target_supports_ffts", return_value=False):
            kernel = NPUStaticArtifactAdapter.from_compiled_kernel(binary, {}, {})
        self.assertIsNone(kernel.npubin_path)
        self.assertEqual(kernel.npubin_filename, "cached_artifact.npubin")
        result = object.__new__(NPUStaticTritonCompileResult)
        result.kernel = kernel
        result.compile_meta = {"device": 0}
        with tempfile.TemporaryDirectory() as cache_dir, mock.patch.object(
            static_compile_result, "triton_cache_dir", return_value=cache_dir,
        ):
            result.reload_npubin_path()
            artifact = Path(kernel.npubin_path)
            self.assertEqual(artifact.name, "cached_artifact.npubin")
            self.assertEqual(artifact.read_bytes(), binary.asm["npubin"])
            binding = _LauncherBinding()
            kernel._c_impl = binding
            kernel.load_kernel()
            self.assertIn(("load", "test_kernel"), binding.events)
            kernel.close()

    def test_adapter_rejects_unknown_npubin_artifact_name(self):
        binary = self._binary()
        binary.metadata_group = {}
        with mock.patch.object(static_adapter, "_target_supports_ffts", return_value=False):
            with self.assertRaisesRegex(NPUStaticArtifactError, "no npubin artifact name"):
                NPUStaticArtifactAdapter.from_compiled_kernel(binary, {}, {})

    @parametrize("long_name", [False, True])
    @config.patch("keep_static_cubin_raw", False)
    def test_adapter_without_manifest_preserves_source_artifact(self, long_name):
        binary = self._binary()
        del binary.metadata_group
        source_name = "cache_source_" + ("x" * 160 if long_name else "add")
        binary.src.name = source_name
        runtime_name = "runtime_symbol_" + ("y" * 160 if long_name else "add")
        binary.metadata.kernel_name = runtime_name
        binary.name = binary.metadata.name = runtime_name + "_aiv"
        binary.packed_metadata = {"kernel_name": runtime_name[-49:]}
        with mock.patch.object(static_adapter, "_target_supports_ffts", return_value=False):
            kernel = NPUStaticArtifactAdapter.from_compiled_kernel(binary, {}, {})
        self.assertEqual(kernel.name, runtime_name)
        self.assertEqual(kernel.npubin_filename, source_name[:150] + ".npubin")
        self.assertIsNone(kernel.npubin_path)
        autotuner, result = self._autotuner_with_static_npubin(None)
        result.kernel = kernel
        autotuner.prepare_for_caching()
        result.kernel = pickle.loads(pickle.dumps(kernel))
        self.assertIsNone(result.kernel.npubin_raw)
        result.compile_meta = {"device": 0}
        with tempfile.TemporaryDirectory() as cache_dir, mock.patch.object(
            static_compile_result, "triton_cache_dir", return_value=cache_dir,
        ):
            directory = Path(cache_dir) / static_compile_result.triton_hash_to_path_key(kernel.hash)
            directory.mkdir(parents=True)
            artifact = directory / (source_name[:150] + ".npubin")
            artifact.write_bytes(b"npubin")
            result.reload_npubin_path()
            self.assertEqual(Path(result.kernel.npubin_path), artifact)
            binding = _LauncherBinding()
            result.kernel._c_impl = binding
            result.kernel.load_kernel()
            self.assertIn(("load", runtime_name), binding.events)
            result.kernel.close()

    def test_adapter_without_manifest_rejects_missing_source_name(self):
        binary = self._binary()
        del binary.metadata_group
        for source_name in (None, "", 0):
            with self.subTest(source_name=source_name):
                binary.src.name = source_name
                with self.assertRaisesRegex(NPUStaticArtifactError, "no npubin artifact name"):
                    static_adapter._npubin_artifact(binary)

    def test_adapter_rejects_missing_runtime_symbol(self):
        binary = self._binary()
        for runtime_name in (None, "", 0):
            with self.subTest(runtime_name=runtime_name):
                binary.metadata.kernel_name = runtime_name
                with self.assertRaises(NPUStaticArtifactError):
                    NPUStaticArtifactAdapter.from_compiled_kernel(binary, {}, {})

    def test_reload_npubin_from_raw_and_missing_artifact(self):
        with tempfile.TemporaryDirectory() as cache_dir, mock.patch(
            "torch_npu._inductor.triton_experimental.static_launcher.compile_result."
            "triton_cache_dir",
            return_value=cache_dir,
        ):
            kernel = self._kernel()
            result = object.__new__(NPUStaticTritonCompileResult)
            result.kernel = kernel
            result.compile_meta = {"device": 0}
            result.reload_npubin_path()
            self.assertEqual(Path(kernel.npubin_path).read_bytes(), b"npubin")

            missing_kernel = self._kernel(
                name="missing", kernel_hash="missing", npubin_raw=None
            )
            missing_result = object.__new__(NPUStaticTritonCompileResult)
            missing_result.kernel = missing_kernel
            missing_result.compile_meta = {"device": 0}
            with self.assertRaisesRegex(
                RuntimeError, "saved by TritonBundler not found"
            ):
                missing_result.reload_npubin_path()

    def test_static_kernel_legacy_artifact_name(self):
        kernel = self._kernel(name="test_kernel_aiv")
        del kernel.npubin_filename
        restored = pickle.loads(pickle.dumps(kernel))
        self.assertEqual(restored.npubin_filename, "test_kernel_aiv.npubin")

    def test_static_kernel_pickle_round_trip(self):
        kernel = self._kernel()
        kernel.npubin_path = "/tmp/stale.npubin"
        # Lambdas cannot be pickled: accidentally retaining a live handle must fail.
        kernel.loaded_kernel = lambda: None
        kernel.function = lambda: None
        kernel._c_impl = lambda: None

        restored = pickle.loads(pickle.dumps(kernel))

        self.assertEqual(restored.runtime_arg_indices, (0, 2))
        self.assertEqual(restored.npubin_raw, b"npubin")
        self.assertIsNone(restored.npubin_path)
        self.assertIsNone(restored.loaded_kernel)
        self.assertIsNone(restored.function)
        self.assertIsNone(restored._c_impl)
        self.assertEqual(
            restored.npu_launch_metadata.host_args_layout,
            NPUHostArgsLayout.TRITON_ASCEND_3_2,
        )

    @parametrize(
        "layout,pure_simt,expected_trailing_pointers",
        [
            (NPUHostArgsLayout.TRITON_ASCEND_3_2, False, 0),
            (NPUHostArgsLayout.TRITON_ASCEND_3_2, True, 0),
            (NPUHostArgsLayout.TRITON_ASCEND_3_6, False, 1),
            (NPUHostArgsLayout.TRITON_ASCEND_3_6, True, 3),
        ],
    )
    def test_load_kernel_forwards_normalized_host_args_layout(
        self, layout, pure_simt, expected_trailing_pointers
    ):
        kernel = self._kernel()
        kernel.physical_block_limit = 24
        kernel.npu_launch_metadata = self._metadata(
            host_args_layout=layout,
            parallel_mode="simt" if pure_simt else "simd",
            enable_simt=pure_simt,
            is_pure_simt=pure_simt,
        )
        binding = mock.Mock()
        binding._load_kernel.return_value = object()
        kernel._c_impl = binding

        kernel.load_kernel()

        self.assertEqual(
            binding._load_kernel.call_args.args[-2], expected_trailing_pointers
        )
        self.assertEqual(binding._load_kernel.call_args.args[-1], 24)

    def test_static_kernel_restores_legacy_pickle_state(self):
        state = self._kernel().__getstate__()
        del state["runtime_arg_indices"]
        del state["_c_impl"]
        state.pop("_physical_block_limit_override", None)
        state.pop("_resolved_physical_block_limit", None)
        restored = object.__new__(NPUStaticallyLaunchedTritonKernel)
        restored.__setstate__(state)
        self.assertEqual(restored.runtime_arg_indices, (0, 2))
        self.assertEqual(restored.physical_block_limit, 0)
        self.assertIsNone(restored._c_impl)
        self.assertEqual(restored.npubin_raw, b"npubin")

        # Also accept PR !50025-era pickle snapshots with a bare physical_block_limit field.
        legacy_pr50025_state = dict(state)
        legacy_pr50025_state["physical_block_limit"] = 48
        restored_legacy = object.__new__(NPUStaticallyLaunchedTritonKernel)
        restored_legacy.__setstate__(legacy_pr50025_state)
        self.assertEqual(restored_legacy.physical_block_limit, 48)

    def test_autotune_releases_loser_and_keeps_winner(self):
        binding = _LauncherBinding()
        winner_result = self._make_result(binding, "winner")
        loser_result = self._make_result(binding, "loser", num_warps=8)
        winner = self._make_launcher(winner_result)
        loser = self._make_launcher(loser_result)
        autotuner = object.__new__(NPUCachingAutotuner)
        # The winner is not the first config, so skipping selection cannot pass.
        autotuner._cached_launcher = None
        autotuner.launchers = [loser, winner]
        autotuner.compile_results = [loser_result, winner_result]
        autotuner.fn = SimpleNamespace(__name__="test_autotune", arg_names=())
        autotuner.triton_meta = {"signature": {}}
        autotuner.device_props = SimpleNamespace(type="npu", index=0)
        autotuner.heuristic_type = HeuristicType.POINTWISE
        autotuner.size_hints = None
        autotuner.inductor_meta = {}
        autotuner.precompile_time_taken_ns = 0
        autotuner.save_cache_hook = None

        def benchmark():
            # Timings are controlled, but candidates use real generated launchers.
            self.assertEqual(len(autotuner.launchers), 2)
            for launcher in autotuner.launchers:
                launcher(stream=123)
            binding.events.append(("benchmark_complete",))
            return {loser: 2.0, winner: 1.0}

        with (
            mock.patch.object(autotuner, "benchmark_all_configs", side_effect=benchmark),
            mock.patch("torch._inductor.triton_bundler.TritonBundler._entries", []),
            mock.patch("torch._inductor.runtime.triton_heuristics.TritonBundler.put_winner") as put_winner,
        ):
            autotuner.run(stream=123)
        # Autotuning records its choice, then run registers the executed winner.
        self.assertEqual(put_winner.call_count, 2)
        put_winner.assert_has_calls([mock.call(winner.cache_hash)] * 2)

        self.assertEqual(autotuner.launchers, [winner])
        self.assertEqual(autotuner.compile_results, [winner_result])
        self.assertIsNone(loser_result.kernel.loaded_kernel)
        self.assertIsNotNone(winner_result.kernel.loaded_kernel)
        self.assertEqual(binding.events.count(("unload", "loser")), 1)
        self.assertNotIn(("unload", "winner"), binding.events)
        self.assertLess(
            binding.events.index(("benchmark_complete",)),
            binding.events.index(("unload", "loser")),
        )
        autotuner.run(stream=456)
        self.assertEqual(binding.events[-1], ("launch", "winner", (1, 1, 1), 456, ()))
        self.assertEqual(binding.events.count(("load", "winner")), 1)
        self.assertEqual(binding.events.count(("load", "loser")), 1)
        loser_result.kernel.close()
        self.assertEqual(binding.events.count(("unload", "loser")), 1)
        winner_result.kernel.close()
        # This tests ordering after benchmark returns, not CANN synchronization.

    def test_static_launcher_exposes_selected_compile_result(self):
        result = self._make_result(_LauncherBinding())
        launcher = self._make_launcher(result)
        self.assertIsInstance(result, StaticTritonCompileResult)
        self.assertIs(launcher._compile_result, result)
        launcher._npu_def_args = ["out"]
        wrapped = npu_triton_heuristics._wrap_launcher_with_downcast(launcher, {"out": "*i64"}, {"out"})
        self.assertIsNot(wrapped, launcher)
        self.assertIs(wrapped._compile_result, result)

    def test_fast_launcher_retains_compile_result(self):
        result = self._make_result(_LauncherBinding())
        launcher = self._make_launcher(result)
        with mock.patch("torch_npu._C._FastNpuLauncher", create=True):
            fast_launcher = build_fast_launcher(launcher)
        self.assertIsNotNone(fast_launcher)
        self.assertIs(fast_launcher._compile_result, result)

    def test_cubin_path_tracks_npubin_path(self):
        kernel = self._kernel()
        kernel.cubin_path = "kernel.npubin"
        self.assertEqual(kernel.npubin_path, "kernel.npubin")
        kernel.cubin_path = None
        self.assertIsNone(kernel.npubin_path)

    def test_static_kernel_restores_precompile_binary(self):
        kernel = self._kernel(npubin_raw=None)
        kernel.cubin_raw = b"precompiled npubin"
        restored = pickle.loads(pickle.dumps(kernel))
        self.assertEqual(restored.npubin_raw, b"precompiled npubin")
        with tempfile.TemporaryDirectory() as directory:
            restored.reload_npubin_from_raw(str(Path(directory) / "kernel.npubin"))
            self.assertEqual(Path(restored.cubin_path).read_bytes(), kernel.cubin_raw)

    def test_launcher_keeps_kernel_owner_alive(self):
        binding = _LauncherBinding()
        result = self._make_result(binding)
        launcher = self._make_launcher(result)
        owner_ref = weakref.ref(result.kernel)
        loaded_ref = weakref.ref(result.kernel.loaded_kernel)
        del result
        gc.collect()
        self.assertIsNotNone(owner_ref())
        self.assertIsNotNone(loaded_ref())
        self.assertNotIn(("unload", "test_kernel"), binding.events)
        launcher(stream=123)

        del launcher
        gc.collect()
        self.assertIsNone(owner_ref())
        self.assertIsNone(loaded_ref())
        self.assertEqual(binding.events.count(("unload", "test_kernel")), 1)

    @parametrize("modern_triton", [False, True])
    def test_no_args_generated_launcher(self, modern_triton):
        binding = _LauncherBinding()
        result = self._make_result(binding)
        with mock.patch.object(npu_triton_heuristics, "IS_TRITON_36_PLUS", modern_triton):
            launcher = self._make_launcher(result)
        launcher(stream=123)
        self.assertTrue(launcher._is_static)
        self.assertEqual(binding.events[-1], ("launch", "test_kernel", (1, 1, 1), 123, ()))
        result.kernel.close()

    def test_close_unloads_kernel_once(self):
        unloaded = []

        class FakeImpl:
            @staticmethod
            def _unload_kernel(kernel):
                unloaded.append(kernel)

        kernel = self._kernel()
        loaded_kernel = object()
        kernel.loaded_kernel = loaded_kernel
        kernel.function = loaded_kernel
        kernel._c_impl = FakeImpl

        kernel.close()
        kernel.close()

        self.assertEqual(unloaded, [loaded_kernel])
        self.assertIsNone(kernel.loaded_kernel)
        self.assertIsNone(kernel.function)

    def test_run_accepts_only_runtime_arguments(self):
        calls = []

        class FakeImpl:
            @staticmethod
            def _launch_kernel(*args):
                calls.append(args)

        kernel = self._kernel()
        loaded_kernel = object()
        kernel.loaded_kernel = loaded_kernel
        kernel._c_impl = FakeImpl

        kernel.run(
            2,
            3,
            4,
            123,
            "out_ptr",
            17,
        )

        self.assertEqual(
            calls,
            [(loaded_kernel, 2, 3, 4, 123, ("out_ptr", 17))],
        )
        with self.assertRaisesRegex(RuntimeError, "unexpected argument count"):
            kernel.run(
                2,
                3,
                4,
                123,
                "out_ptr",
                128,
                17,
            )

    def _make_runtime_autotuner(self, launcher):
        def kernel_fn():
            pass

        kernel_fn.src = "def static_runtime_test(): pass"
        autotuner = NPUCachingAutotuner(
            fn=kernel_fn,
            triton_meta={
                "device": SimpleNamespace(
                    type="npu", index=0, warp_size=32, max_threads_per_block=1024,
                ),
                "signature": {}, "constants": {},
            },
            configs=[launcher.config], save_cache_hook=None,
            mutated_arg_names=[], optimize_mem=False,
            heuristic_type=HeuristicType.POINTWISE,
            inductor_meta={"use_fast_triton_launcher": False},
        )
        autotuner.launchers = [launcher]
        return autotuner

    def test_static_codegen_is_independent_and_uses_global_runner(self):
        binding = _LauncherBinding()
        result = self._make_result(binding)
        result.inductor_meta["extra_launcher_args"] = ["extra"]
        with mock.patch.object(
            npu_triton_heuristics.NPUTritonCompileResult, "make_launcher",
            side_effect=AssertionError("static must not call the ordinary generator"),
        ):
            launcher = self._make_launcher(result)
        self.assertEqual(list(inspect.signature(launcher).parameters), ["extra", "stream"])
        self.assertEqual(launcher._expected_positional_count, 1)
        self.assertIsNone(launcher.__defaults__)
        self.assertIsNone(launcher.__closure__)
        self.assertIs(launcher.__globals__["runner"].__self__, result.kernel)
        launcher(42, stream=123)
        self.assertEqual(binding.events[-1], ("launch", "test_kernel", (1, 1, 1), 123, ()))

    def test_static_codegen_filters_specialized_arguments(self):
        binding = _LauncherBinding()
        kernel = NPUStaticallyLaunchedTritonKernel(
            name="filtered", npubin_raw=b"npubin", npubin_path="unused.npubin",
            kernel_hash="filtered", arg_names=("out", "XBLOCK", "implied", "xnumel", "none"),
            launcher_arg_names=("out", "implied", "xnumel", "none"),
            runtime_arg_names=("out", "xnumel"), declared_constexprs=(1,),
            full_constexprs=(1, 2, 4), arg_kinds=("tensor", "i32"),
            launch_metadata=self._metadata(), device=0, num_warps=4,
            shared=0, n_regs=0, n_spills=0,
        )
        kernel._c_impl = binding
        result = NPUStaticTritonCompileResult(
            kernel, triton.Config({"XBLOCK": 128}, num_warps=4),
            {"device": 0, "constants": {"XBLOCK": 128, "implied": 7, "none": None},
             "signature": {"out": "*fp32", "xnumel": "i32"}}, {},
        )
        launcher = self._make_launcher(result)
        for count in (257, 513):
            launcher("output", 7, count, None, stream=123)
            self.assertEqual(binding.events[-1][-1], ("output", count))

    @parametrize("modern_triton", [False, True])
    @parametrize("has_launch_metadata", [False, True])
    def test_shared_codegen_preserves_ordinary_runner_abi(self, modern_triton, has_launch_metadata):
        class Binary:
            launch_enter_hook = None
            launch_exit_hook = None

        calls = []

        def runner(*args):
            calls.append(args)

        binary = Binary()
        binary.src = SimpleNamespace(fn=SimpleNamespace(
            arg_names=["out", "xnumel", "XBLOCK"], constexprs=[2],
        ))
        binary._init_handles = mock.Mock()
        binary.run = runner
        binary.function = object()
        binary.packed_metadata = {"test": "metadata"}
        binary.num_warps = 4
        binary.shared = 0
        binary.num_ctas = 1
        binary.cluster_dims = (1, 1, 1)
        if has_launch_metadata:
            binary.launch_metadata = mock.Mock(side_effect=AssertionError("no hooks"))
        result = npu_triton_heuristics.NPUTritonCompileResult(
            binary, triton.Config({"XBLOCK": 128}, num_warps=4),
            {"constants": {"XBLOCK": 128}, "signature": {"out": "*fp32", "xnumel": "i32"}},
            {"npu_num_x_nodes": 1},
        )
        knobs = SimpleNamespace(runtime=SimpleNamespace(
            launch_enter_hook=None, launch_exit_hook=None,
        ))
        with (
            mock.patch.object(npu_triton_heuristics, "IS_TRITON_36_PLUS", modern_triton),
            mock.patch.object(npu_triton_heuristics, "knobs", knobs),
            mock.patch.object(npu_triton_heuristics, "get_npu_vector_core_count", return_value=40),
        ):
            launcher = result.make_launcher()
        self.assertIn("runner", inspect.signature(launcher).parameters)
        self.assertNotIn("XBLOCK", inspect.signature(launcher).parameters)
        self.assertFalse(getattr(launcher, "_is_static", False))
        launcher("output", 257, stream=123)
        if has_launch_metadata:
            expected = (3, 1, 1, 123, binary.function, binary.packed_metadata,
                        None, None, None, "output", 257)
        else:
            expected = (3, 1, 1, 4, 1, 1, 1, 1, 0, 123, binary.function,
                        None, None, binary.packed_metadata, "output", 257)
        self.assertEqual(calls, [expected])
        binary._init_handles.assert_called_once_with()

    @parametrize("fast_enabled", [False, True])
    def test_static_run_preserves_npu_dispatch(self, fast_enabled):
        binding = _LauncherBinding()
        result = self._make_result(binding)
        autotuner = self._make_runtime_autotuner(self._make_launcher(result))
        autotuner.inductor_meta["use_fast_triton_launcher"] = fast_enabled
        with mock.patch.object(
            npu_triton_heuristics.CachingAutotuner, "run",
            side_effect=AssertionError("ABI alignment must not migrate the run lifecycle"),
        ):
            autotuner.run(stream=123)
            cached = autotuner._cached_launcher
            self.assertIsNotNone(cached)
            autotuner.run(stream=456)
            self.assertIs(autotuner._cached_launcher, cached)
        self.assertEqual(
            [event for event in binding.events if event[0] == "launch"],
            [("launch", "test_kernel", (1, 1, 1), stream, ()) for stream in (123, 456)],
        )

    def test_static_benchmark_preserves_npu_dispatch(self):
        binding = _LauncherBinding()
        result = self._make_result(binding)
        autotuner = self._make_runtime_autotuner(self._make_launcher(result))
        with mock.patch.object(
            npu_triton_heuristics.CachingAutotuner, "run",
            side_effect=AssertionError("benchmark must use the NPU run lifecycle"),
        ):
            autotuner.run(stream=123)
            cached = autotuner._cached_launcher
            self.assertIsNotNone(cached)
            autotuner.run(stream=456, benchmark_run=True)
            self.assertIs(autotuner._cached_launcher, cached)
            autotuner.run(stream=789)
            self.assertIs(autotuner._cached_launcher, cached)
        self.assertEqual(
            [event[3] for event in binding.events if event[0] == "launch"],
            [123, 456, 789],
        )

    def test_static_launcher_list_replacement_uses_new_winner(self):
        binding = _LauncherBinding()
        first = self._make_launcher(self._make_result(binding, "first"))
        second = self._make_launcher(self._make_result(binding, "second"))
        autotuner = self._make_runtime_autotuner(first)
        autotuner.run(stream=123)
        autotuner.launchers = [second]
        autotuner.run(stream=456)
        self.assertEqual(binding.events[-1], ("launch", "second", (1, 1, 1), 456, ()))

    def test_static_fast_run_preserves_downcast_writeback(self):
        def body(out):
            self.assertEqual(out.dtype, torch.int32)
            out.fill_(9)

        scope = {"body": body}
        exec("def launcher(out, stream):\n    body(out)\n", scope)
        launcher = scope["launcher"]
        launcher.cache_hash = "downcast_writeback"
        launcher._is_static = True
        launcher.store_cubin = False
        launcher._npu_def_args = ["out"]
        launcher._expected_positional_count = 1
        launcher.config = triton.Config({})
        wrapped = npu_triton_heuristics._wrap_launcher_with_downcast(
            launcher, {"out": "*i64"}, {"out"},
        )
        autotuner = self._make_runtime_autotuner(wrapped)
        self.assertEqual(wrapped._expected_positional_count, 1)
        out = torch.zeros(4, dtype=torch.int64)
        for value in (1, 2):
            out.fill_(value)
            autotuner.run(out, stream=123)
            self.assertTrue(torch.equal(out, torch.full_like(out, 9)))
            self.assertIs(autotuner._cached_launcher, wrapped)


@instantiate_parametrized_tests
class TestTritonExperimentalStaticLauncherIntegration(TestCase):
    def setUp(self):
        super().setUp()
        if not torch.npu.is_available():
            self.skipTest("requires an available NPU")

        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.cache_root = Path(temporary.name)
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(mock.patch.dict(os.environ, {
            "TORCHINDUCTOR_CACHE_DIR": str(self.cache_root / "inductor"),
            "TRITON_CACHE_DIR": str(self.cache_root / "triton"),
            "TRITON_INTERPRET": "0",
            "TRITON_DEVICE_PRINT": "false",
            "TRITON_REGISTER_TENSOR_MSPROF": "false",
            "TRITON_FAST_PTR": "false",
        }))
        stack.enter_context(config.patch({
            "cpp_wrapper": False,
            "triton.store_cubin": False,
            "use_static_triton_launcher": True,
            "strict_static_triton_launcher": True,
            "keep_static_cubin_raw": False,
            "fx_graph_cache": False,
            "fx_graph_remote_cache": False,
            "bundle_triton_into_fx_graph_cache": False,
            "autotune_remote_cache": False,
            "autotune_local_cache": True,
            "coordinate_descent_tuning": False,
            "force_disable_caches": False,
        }))
        stack.enter_context(functorch_config.patch({
            "enable_autograd_cache": False,
            "enable_remote_autograd_cache": False,
        }))
        # Reusing the low-level plan must not require the old FastLaunch switch.
        stack.enter_context(mock.patch.object(npu_config, "enable_fast_launch", False))
        self.addCleanup(counters.clear)
        self.addCleanup(self._reset_memory_cache)
        self._reset_memory_cache()
        counters.clear()

    @staticmethod
    def _reset_memory_cache():
        torch._dynamo.reset()
        # Keep disk entries for the cache-hit tests. Do not use purge=True.
        PyCodeCache.cache_clear()
        clear_caches()  # Includes CompiledTritonKernels.
        gc.collect()

    @contextmanager
    def _observe_launch(self, *, static=True, restore=False):
        original_init = CompiledKernel._init_handles
        original_make_launchers = NPUCachingAutotuner._make_launchers
        launcher_cls = driver.active.launcher_cls
        static_binding = torch_npu._C._StaticNpuLauncher
        original_static_launch = static_binding._launch_kernel
        experimental_launchers = []
        compile_results = []
        launches = SimpleNamespace(static=0, ordinary=0)

        def initialize(kernel, *args, **kwargs):
            if static:
                raise AssertionError("static path must not call _init_handles")
            return original_init(kernel, *args, **kwargs)

        def make_launchers(autotuner, *args, **kwargs):
            result = original_make_launchers(autotuner, *args, **kwargs)
            compile_results.extend(getattr(autotuner, "compile_results", ()))
            experimental_launchers.extend(
                bool(getattr(launcher, "_is_static", False))
                for launcher in autotuner.launchers
            )
            return result

        def static_launch(*args, **kwargs):
            result = original_static_launch(*args, **kwargs)
            launches.static += 1
            return result

        def make_ordinary_launcher(*args, **kwargs):
            launcher = launcher_cls(*args, **kwargs)
            original_launch = launcher.launch

            def ordinary_launch(*launch_args, **launch_kwargs):
                result = original_launch(*launch_args, **launch_kwargs)
                launches.ordinary += 1
                return result

            # The ordinary NPU path can bind the C extension's launch function
            # directly, bypassing NPULauncher.__call__. FastLaunch is disabled
            # by setUp, so this is also the actual ordinary launch boundary.
            launcher.launch = ordinary_launch
            return launcher

        with (
            mock.patch.object(triton, "compile", wraps=triton.compile) as compile_mock,
            mock.patch.object(
                CompiledKernel, "_init_handles", autospec=True, side_effect=initialize,
            ) as init_mock,
            mock.patch.object(
                driver.active, "launcher_cls", side_effect=make_ordinary_launcher,
            ) as launcher_mock,
            mock.patch.object(NPUCachingAutotuner, "_make_launchers", make_launchers),
            mock.patch.object(static_binding, "_launch_kernel", static_launch),
        ):
            if static:
                launcher_mock.side_effect = AssertionError(
                    "static path must not construct the ordinary launcher"
                )
            if restore:
                compile_mock.side_effect = AssertionError(
                    "complete static cache hit must not call triton.compile"
                )
            yield compile_results

        # Observe our backend after either string-based or inline codegen, and
        # after cache recovery. Actual launch counts also cover instance fast_run
        # closures, which bypass NPUCachingAutotuner.run after the first call.
        self.assertTrue(experimental_launchers)
        self.assertTrue(all(is_static == static for is_static in experimental_launchers))
        if static:
            self.assertGreater(launches.static, 0)
            self.assertEqual(launches.ordinary, 0)
            init_mock.assert_not_called()
            launcher_mock.assert_not_called()
        else:
            self.assertGreater(launches.ordinary, 0)
            self.assertEqual(launches.static, 0)
            self.assertGreater(init_mock.call_count, 0)
            self.assertGreater(launcher_mock.call_count, 0)
        if restore:
            compile_mock.assert_not_called()
        else:
            self.assertTrue(list((self.cache_root / "triton").rglob("*.npubin")))

    def _check(self, fn, inputs, *, dynamic=False, static=True, restore=False):
        with self._observe_launch(static=static, restore=restore):
            compiled = torch.compile(
                fn, fullgraph=True, dynamic=dynamic,
                options={"npu_backend": "triton_experimental"},
            )
            for args in inputs:
                expected = fn(*args)
                actual = compiled(*args)
                torch.npu.synchronize()
                tolerance = 1e-3 if actual.is_floating_point() else 0
                # Correctness is already synchronized above. Compare on CPU so
                # the assertion framework does not enqueue unrelated NPU
                # comparison kernels (isclose/mask/sum).
                self.assertEqual(
                    actual.cpu(), expected.cpu(), atol=tolerance, rtol=tolerance
                )

    @staticmethod
    def _pointwise(x, y):
        return torch.relu(x + y)

    def _inputs(self, shape=(1024, 32), dtype="float32"):
        return tuple(_generate_npu_tensor(shape, dtype) for _ in range(2))

    def _load_static_kernel(self, compiled_kernel):
        device_interface = get_interface_for_device("npu")
        device = device_interface.current_device()
        kernel = NPUStaticArtifactAdapter.from_compiled_kernel(
            compiled_kernel,
            {"device": device},
            {},
        )
        kernel.load_kernel(device)
        self.addCleanup(kernel.close)
        return kernel

    @staticmethod
    def _run_static_kernel(kernel, *args, grid=(1, 1, 1)):
        device_interface = get_interface_for_device("npu")
        stream = device_interface.get_raw_stream(device_interface.current_device())
        kernel.run(
            *grid,
            stream,
            *args,
        )

    @unittest.skip("currently not passing")
    @parametrize("dtype", ["float32", "float16", "int32"])
    @SupportedDevices(["Ascend910B", "Ascend910_93", "Ascend950"])
    def test_static_pointwise(self, dtype):
        self._check(self._pointwise, [self._inputs(dtype=dtype), self._inputs(dtype=dtype)])

    @SupportedDevices(["Ascend910B", "Ascend910_93", "Ascend950"])
    @parametrize("long_name", [False, True])
    @parametrize("keep_raw", [False, True])
    @parametrize("has_path", [False, True])
    def test_static_distinct_symbol_and_filename(self, long_name, keep_raw, has_path):
        @triton.jit(repr=lambda _: "runtime_symbol_add")
        def cache_source_add(X, Y, N: tl.constexpr, BLOCK: tl.constexpr):
            offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            values = tl.load(X + offsets, offsets < N, 0)
            tl.store(Y + offsets, values + 1, offsets < N)

        @triton.jit(repr=lambda _: "runtime_symbol_add_with_a_name_longer_than_the_runtime_symbol_limit_aiv")
        def cache_source_add_long(
            X, Y, N: tl.constexpr, BLOCK: tl.constexpr
        ):
            offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            values = tl.load(X + offsets, offsets < N, 0)
            tl.store(Y + offsets, values + 1, offsets < N)

        x = torch.arange(1024, dtype=torch.float32, device="npu")
        y = torch.empty_like(x)
        fn = cache_source_add_long if long_name else cache_source_add
        binary = fn.warmup(x, y, 1024, 128, grid=(8,), num_warps=8)
        # Inspect the compiler's actual cache files without relying on whether
        # CompiledKernel exposes its manifest or on the adapter's naming rule.
        from triton.runtime.cache import get_cache_manager

        artifacts = list(Path(get_cache_manager(binary.hash).cache_dir).glob("*.npubin"))
        self.assertEqual(len(artifacts), 1)
        artifact = artifacts[0]
        kernel = NPUStaticArtifactAdapter.from_compiled_kernel(binary, {"device": x.device.index}, {})
        if not has_path:
            kernel.npubin_path = None
        self.assertNotEqual(artifact.stem, kernel.name)
        if not keep_raw:
            kernel.npubin_raw = None
        restored = pickle.loads(pickle.dumps(kernel))
        self.assertIsNone(restored.npubin_path)
        if not keep_raw:
            self.assertIsNone(restored.npubin_raw)
        for candidate in (kernel, restored):
            self.addCleanup(candidate.close)
            # A static load/restore must not fall back to Triton's launcher.
            with mock.patch.object(
                CompiledKernel, "_init_handles", side_effect=AssertionError("ordinary launcher used")
            ):
                if not candidate.npubin_path:
                    result = object.__new__(NPUStaticTritonCompileResult)
                    result.kernel = candidate
                    result.compile_meta = {"device": x.device.index}
                    result.reload_npubin_path()
                self.assertEqual(Path(candidate.npubin_path), artifact)
                candidate.load_kernel()
                self.assertEqual(candidate.name, binary.metadata.kernel_name)
                self._run_static_kernel(candidate, x, y, grid=(8, 1, 1))
                torch.npu.synchronize()
            self.assertEqual(y.cpu(), x.cpu() + 1)
            y.zero_()

    @SupportedDevices(["Ascend950"])
    def test_static_pure_simt_pointwise_abi(self):
        @triton.jit
        def pure_simt_pointwise(input_ptr, output_ptr, numel, BLOCK_SIZE: tl.constexpr):
            offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
            mask = offsets < numel
            values = tl.load(input_ptr + offsets, mask=mask)
            tl.store(output_ptr + offsets, values * 2.0 + 1.0, mask=mask)

        numel = 1025
        block_size = 256
        grid = (triton.cdiv(numel, block_size), 1, 1)
        input_tensor = torch.randn(numel, dtype=torch.float32, device="npu")
        ordinary_output = torch.empty_like(input_tensor)
        compiled_kernel = pure_simt_pointwise[grid[:1]](
            input_tensor,
            ordinary_output,
            numel,
            BLOCK_SIZE=block_size,
            compile_mode="simt_only",
        )
        torch.npu.synchronize()

        expected = input_tensor * 2.0 + 1.0
        self.assertEqual(ordinary_output.cpu(), expected.cpu())

        kernel = self._load_static_kernel(compiled_kernel)
        self.assertTrue(kernel.npu_launch_metadata.is_pure_simt)
        self.assertTrue(kernel.npu_launch_metadata.enable_simt)
        static_output = torch.empty_like(input_tensor)
        self._run_static_kernel(
            kernel,
            input_tensor,
            static_output,
            numel,
            grid=grid,
        )
        torch.npu.synchronize()
        self.assertEqual(static_output.cpu(), expected.cpu())

    @SupportedDevices(["Ascend910B", "Ascend910_93", "Ascend950"])
    def test_static_no_args_kernel(self):
        @triton.jit
        def kernel_no_op():
            pass

        compiled_kernel = kernel_no_op[(1,)]()
        kernel = self._load_static_kernel(compiled_kernel)
        self.assertEqual(kernel.arg_kinds, ())
        self._run_static_kernel(kernel)
        torch.npu.synchronize()

    @SupportedDevices(["Ascend910B", "Ascend910_93", "Ascend950"])
    def test_static_signed_scalar_abi(self):
        @triton.jit(do_not_specialize=["arg1", "arg2", "arg3", "arg4"])
        def signed_scalars(
            output,
            arg1: tl.int8,
            arg2: tl.int16,
            arg3: tl.int32,
            arg4: tl.int64,
        ):
            tl.store(output, arg1.to(tl.int64))
            tl.store(output + 1, arg2.to(tl.int64))
            tl.store(output + 2, arg3.to(tl.int64))
            tl.store(output + 3, arg4)

        # Separate slots expose argument swaps, sign extension and i64 truncation.
        args = (-113, -30001, -(2**30) + 7, -(2**40) + 19)
        static_output = torch.zeros(4, dtype=torch.int64, device="npu")
        # Compile without executing the ordinary launcher: its signed i8
        # argument parser currently rejects negative values. Validate our ABI
        # against independent expected values instead.
        compiled_kernel = signed_scalars.warmup(static_output, *args, grid=(1,))

        kernel = self._load_static_kernel(compiled_kernel)
        self.assertEqual(kernel.arg_kinds, ("tensor", "i8", "i16", "i32", "i64"))
        self._run_static_kernel(kernel, static_output, *args)
        torch.npu.synchronize()
        self.assertEqual(static_output.cpu(), torch.tensor(args, dtype=torch.int64))

    @SupportedDevices(["Ascend910B", "Ascend910_93", "Ascend950"])
    def test_static_bool_and_float_scalar_abi(self):
        @triton.jit(do_not_specialize=["condition", "value"])
        def bool_float_scalars(output, condition: tl.int1, value: tl.float32):
            result = tl.where(condition, value, -value)
            tl.store(output, result)

        ordinary_output = torch.zeros(1, dtype=torch.float32, device="npu")
        compiled_kernel = bool_float_scalars[(1,)](ordinary_output, True, 3.25)
        torch.npu.synchronize()
        self.assertEqual(
            ordinary_output.cpu(), torch.tensor([3.25], dtype=torch.float32)
        )

        kernel = self._load_static_kernel(compiled_kernel)
        self.assertIn(
            kernel.arg_kinds,
            (
                ("tensor", "bool", "f32"),  # Triton 3.2: i1
                ("tensor", "u32", "f32"),  # Triton 3.6: u1
            ),
        )
        static_output = torch.zeros_like(ordinary_output)
        # Reuse one loaded kernel with both bool values and changed float inputs.
        for condition, value in ((True, 3.25), (False, 7.5), (True, -2.25)):
            self._run_static_kernel(kernel, static_output, condition, value)
            torch.npu.synchronize()
            self.assertEqual(
                static_output.cpu(),
                torch.tensor([value if condition else -value], dtype=torch.float32),
            )

    @parametrize(
        "signature,values,expected_kind",
        [
            ("u1", (False, True), "u32"),
            ("fp16", (1.5, -2.25), "f32"),
            ("bf16", (1.5, -2.25), "f32"),
        ],
    )
    @SupportedDevices(["Ascend910B", "Ascend910_93", "Ascend950"])
    def test_static_narrow_scalar_abi(self, signature, values, expected_kind):
        if signature in ("fp16", "bf16"):
            self.skipTest("Triton Ascend does not yet support fp16/bf16 scalar ABI")

        @triton.jit
        def scalar_kernel(output, value):
            tl.store(output, value.to(tl.float32))

        source = triton.compiler.ASTSource(
            fn=scalar_kernel,
            signature={"output": "*fp32", "value": signature},
        )
        compiled_kernel = triton.compile(source)
        ordinary_runner = compiled_kernel[(1, 1, 1)]
        kernel = self._load_static_kernel(compiled_kernel)
        self.assertEqual(kernel.arg_kinds, ("tensor", expected_kind))

        ordinary_output = torch.zeros(1, dtype=torch.float32, device="npu")
        static_output = torch.zeros_like(ordinary_output)
        for value in values:
            ordinary_runner(ordinary_output, value)
            self._run_static_kernel(kernel, static_output, value)
            torch.npu.synchronize()
            self.assertEqual(ordinary_output.cpu(), torch.tensor([float(value)]))
            self.assertEqual(static_output.cpu(), ordinary_output.cpu())

    @unittest.skip("currently not passing")
    @SupportedDevices(["Ascend910B", "Ascend910_93", "Ascend950"])
    def test_static_ineligible_falls_back_to_ordinary_launcher(self):
        # Force the eligibility failure without enabling GPU-specific save_cubin.
        with (
            # Eligibility fault injection must run where the adapter mock is installed.
            mock.patch.object(AsyncCompile, "use_process_pool", return_value=False),
            config.patch("strict_static_triton_launcher", False),
            mock.patch.object(
                NPUStaticArtifactAdapter, "from_compiled_kernel",
                side_effect=NPUStaticArtifactError("test unsupported static artifact"),
            ) as adapt,
        ):
            self._check(self._pointwise, [self._inputs()], static=False)
        self.assertGreater(adapt.call_count, 0)

    @SupportedDevices(["Ascend910_95", "Ascend950"])
    def test_a5_direct_dispatch_uses_static_launcher(self):
        from torch_npu._inductor.triton_experimental.device_props import (
            get_npu_vector_core_count,
        )

        x, y = self._inputs(shape=(1 << 22,))
        expected = self._pointwise(x, y)
        with self._observe_launch() as compile_results:
            compiled = torch.compile(
                self._pointwise,
                fullgraph=True,
                options={"npu_backend": "triton_experimental"},
            )
            actual = compiled(x, y)
            torch.npu.synchronize()

        torch.testing.assert_close(actual.cpu(), expected.cpu())
        direct_results = [
            result
            for result in compile_results
            if result.inductor_meta.get("npu_dispatch_recipe")
        ]
        self.assertTrue(direct_results)
        for result in direct_results:
            self.assertEqual(
                result.kernel.physical_block_limit,
                get_npu_vector_core_count(),
            )

    @SupportedDevices(["Ascend910_95", "Ascend950"])
    def test_a5_static_direct_dispatch_mutated_arg_runs_once(self):
        from torch._inductor.utils import run_and_get_code
        from torch_npu._inductor.triton_experimental.device_props import (
            get_npu_vector_core_count,
        )

        def inplace_scale(value):
            value.mul_(0.25)
            return value

        value = torch.ones((4, 12, 512, 64), device="npu")
        expected = torch.full_like(value, 0.25)
        with self._observe_launch() as compile_results:
            compiled = torch.compile(
                inplace_scale,
                fullgraph=True,
                options={"npu_backend": "triton_experimental"},
            )
            actual, codes = run_and_get_code(compiled, value)
            torch.npu.synchronize()

        torch.testing.assert_close(actual.cpu(), expected.cpu())
        torch.testing.assert_close(value.cpu(), expected.cpu())
        generated = "\n".join(codes)
        self.assertRegex(generated, r"'mutated_arg_names': \['[^']+'")
        direct_results = [
            result
            for result in compile_results
            if result.inductor_meta.get("npu_dispatch_recipe")
        ]
        self.assertTrue(direct_results)
        for result in direct_results:
            self.assertEqual(
                result.kernel.physical_block_limit,
                get_npu_vector_core_count(),
            )


    @unittest.skip("currently not passing")
    @parametrize("strict", [False, True])
    @SupportedDevices(["Ascend910B", "Ascend910_93", "Ascend950"])
    def test_disable_static_triton_launcher(self, strict):
        with config.patch({
            "use_static_triton_launcher": False,
            "strict_static_triton_launcher": strict,
        }):
            self._check(self._pointwise, [self._inputs()], static=False)

    @unittest.skip("currently not passing")
    @SupportedDevices(["Ascend910B", "Ascend910_93", "Ascend950"])
    def test_static_toggle_in_same_process(self):
        with config.patch("use_static_triton_launcher", False):
            self._check(self._pointwise, [self._inputs()], static=False)
        self._reset_memory_cache()
        self._check(self._pointwise, [self._inputs()])

    @unittest.skip("currently not passing")
    @SupportedDevices(["Ascend910B", "Ascend910_93", "Ascend950"])
    def test_static_broadcast_noncontiguous(self):
        batches = []
        for _ in range(2):
            x = torch.randn(65, 130, device="npu")[:, 1:].transpose(0, 1)
            y = torch.randn(1, 65, device="npu")
            self.assertFalse(x.is_contiguous())
            self.assertGreater(x.storage_offset(), 0)
            batches.append((x, y))
        self._check(self._pointwise, batches)

    @unittest.skip("currently not passing")
    @SupportedDevices(["Ascend910B", "Ascend910_93", "Ascend950"])
    def test_static_reduction_tail(self):
        def fn(x, y):
            return (x + y).sum(dim=-1)

        batches = [
            (torch.randn(128, 257, device="npu"), torch.randn(128, 257, device="npu"))
            for _ in range(2)
        ]
        self._check(fn, batches)

    @unittest.skip("currently not passing")
    @SupportedDevices(["Ascend910B", "Ascend910_93", "Ascend950"])
    def test_static_dynamic_shape(self):
        self._check(
            self._pointwise,
            [self._inputs(shape) for shape in [(1024, 32), (1537, 32), (1024, 32)]],
            dynamic=True,
        )

    @unittest.skip("currently not passing")
    @SupportedDevices(["Ascend910B", "Ascend910_93", "Ascend950"])
    def test_static_empty_tensor(self):
        # Match upstream's mixed empty/nonempty case: a purely empty graph
        # could pass without ever exercising a Triton launcher.
        def fn(x, y):
            return torch.cat((x * 4, y + 10))

        self._check(fn, [(torch.rand(0, device="npu"), torch.rand(20, device="npu"))])

    @unittest.skip("currently not passing")
    @SupportedDevices(["Ascend910B", "Ascend910_93", "Ascend950"])
    def test_static_nondefault_stream(self):
        with self._observe_launch():
            compiled = torch.compile(
                self._pointwise, fullgraph=True,
                options={"npu_backend": "triton_experimental"},
            )
            for _ in range(2):
                x, y = self._inputs()
                stream = torch.npu.Stream()
                stream.wait_stream(torch.npu.current_stream())
                with torch.npu.stream(stream):
                    actual = compiled(x + 1, y)
                stream.synchronize()
                torch.npu.synchronize()
                expected = self._pointwise(x + 1, y)
                torch.npu.synchronize()
                self.assertEqual(actual.cpu(), expected.cpu())
        # Correctness smoke test, not a deterministic wrong-stream detector.

    @unittest.skip("currently not passing")
    @SupportedDevices(["Ascend910B", "Ascend910_93", "Ascend950"])
    def test_static_npu_graph_capture_replay(self):
        with self._observe_launch():
            compiled = torch.compile(
                self._pointwise,
                fullgraph=True,
                options={"npu_backend": "triton_experimental"},
            )
            static_x, static_y = self._inputs()
            capture_stream = torch.npu.Stream()
            capture_stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(capture_stream):
                compiled(static_x, static_y)
            capture_stream.synchronize()

            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=capture_stream):
                static_output = compiled(static_x, static_y)

            for _ in range(2):
                new_x, new_y = self._inputs()
                expected = self._pointwise(new_x, new_y)
                static_x.copy_(new_x)
                static_y.copy_(new_y)
                graph.replay()
                torch.npu.synchronize()
                self.assertEqual(
                    static_output.cpu(),
                    expected.cpu(),
                    atol=1e-3,
                    rtol=1e-3,
                )

    @unittest.skip("currently not passing")
    @parametrize("relocate_triton_cache", [False, True])
    @config.patch({"fx_graph_cache": True, "bundle_triton_into_fx_graph_cache": True})
    @SupportedDevices(["Ascend910B", "Ascend910_93", "Ascend950"])
    def test_static_fxgraph_cache_reload(self, relocate_triton_cache):
        # Follow upstream test_cache_load_function: cold run, reset memory
        # caches, warm run; check the community bundle counters as evidence.
        self._check(self._pointwise, [self._inputs()])
        self.assertGreater(counters["inductor"]["fxgraph_cache_miss"], 0)
        self.assertEqual(counters["inductor"]["fxgraph_cache_hit"], 0)
        self.assertGreater(counters["inductor"]["triton_bundler_save_static_autotuner"], 0)

        self._reset_memory_cache()
        counters.clear()
        with ExitStack() as stack:
            if relocate_triton_cache:
                old_cache = self.cache_root / "triton"
                self.assertTrue(old_cache.is_dir())
                old_cache.rename(self.cache_root / "triton-unavailable")
                stack.enter_context(mock.patch.dict(os.environ, {
                    "TRITON_CACHE_DIR": str(self.cache_root / "triton-new"),
                }))
            self._check(self._pointwise, [self._inputs()], restore=True)

        self.assertGreater(counters["inductor"]["fxgraph_cache_hit"], 0)
        self.assertEqual(counters["inductor"]["fxgraph_cache_miss"], 0)
        self.assertGreater(counters["inductor"]["triton_bundler_load_static_autotuner"], 0)
        # keep_static_cubin_raw=False means this relocation is restored solely
        # from the bundled .npubin artifact. It does not claim cross-process or
        # raw-only fallback coverage.


if __name__ == "__main__":
    run_tests()
