# Copyright (c) 2026, Huawei Technologies Co., Ltd
#
import os
import subprocess
import sys
import types
import unittest
from contextlib import ExitStack
from unittest import mock

os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "triton_experimental")

import torch
from torch._decomp import get_decompositions
from torch._inductor import config, metrics
from torch._inductor.codegen.triton import TritonScheduling
from torch._inductor.codegen.wrapper import PythonWrapperCodegen
from torch._inductor.utils import run_and_get_code
from torch.testing._internal.common_utils import TestCase, run_tests

import torch_npu  # noqa: F401

try:
    import torch_npu._inductor  # noqa: F401
    from torch_npu._inductor.triton_experimental import lowering, lowering_fallback_list as policy
    _BACKEND_ERROR = None
except RuntimeError as exc:
    # NPUTritonTemplate 模板钩子待适配，flex_attention 导入即抛，后端无法激活
    lowering = None
    policy = None
    _BACKEND_ERROR = exc

aten = torch.ops.aten
prims = torch.ops.prims


def _emitted_code(codes):
    """Strip comment lines so codegen assertions inspect only emitted statements."""
    return "\n".join(
        line
        for line in "\n".join(codes).splitlines()
        if not line.lstrip().startswith("#")
    )


@unittest.skipIf(
    _BACKEND_ERROR is not None,
    f"triton_experimental backend unavailable: {_BACKEND_ERROR}",
)
class TestLoweringFallbackBlacklist(TestCase):
    def test_convolution_bias_fallback_scope(self):
        # The name-matched policy list must not carry convolution at all: bias
        # preservation is handled via ExternKernelChoice(aten_convolution) in
        # lowering._register_convolution_bias_routing(), without FallbackKernel.
        for op in (aten.convolution, aten.convolution.default, aten.convolution.out):
            with self.subTest(op=op):
                self.assertFalse(policy.is_lowering_fallback(op))

    def test_convolution_bias_routing(self):
        # _is_fallback_handler and _npu_conv_bias_routing must be falsy: a bare
        # Mock auto-creates them as truthy child mocks and would be skipped.
        def make_upstream():
            return mock.Mock(
                _is_fallback_handler=False, _npu_conv_bias_routing=False
            )

        conv_up = make_upstream()
        conv_def_up = make_upstream()
        uconv_up = make_upstream()
        uconv_def_up = make_upstream()
        out_lowering = make_upstream()
        registered = {
            aten.convolution: conv_up,
            aten.convolution.default: conv_def_up,
            aten._convolution: uconv_up,
            aten._convolution.default: uconv_def_up,
            aten.convolution.out: out_lowering,
        }
        npu_x = mock.Mock()
        cpu_x = mock.Mock()

        def fake_device_type(node):
            return "npu" if node is npu_x else "cpu"

        with (
            mock.patch.object(lowering, "lowerings", registered),
            mock.patch.object(lowering, "fallback_handler") as fallback_ctor,
            mock.patch.object(lowering, "_npu_convolution_with_bias") as npu_conv,
            mock.patch.object(lowering.ir, "get_device_type", side_effect=fake_device_type),
        ):
            lowering._register_convolution_bias_routing()
            # Scheme A uses ExternKernelChoice(aten_convolution), never FallbackKernel.
            fallback_ctor.assert_not_called()
            # .out keeps whatever lowering it had; only the routed keys change.
            self.assertIs(registered[aten.convolution.out], out_lowering)

            conv_tail = ((1,), (0,), (1,), False, (0,), 1)
            uconv_tail = conv_tail + (False, False, True, True)
            specs = (
                (aten.convolution, conv_up, conv_tail),
                (aten.convolution.default, conv_def_up, conv_tail),
                (aten._convolution, uconv_up, uconv_tail),
                (aten._convolution.default, uconv_def_up, uconv_tail),
            )
            for key, upstream, tail in specs:
                with self.subTest(key=key):
                    routed = registered[key]
                    self.assertIsNot(routed, upstream)
                    self.assertTrue(getattr(routed, "_npu_conv_bias_routing", False))
                    upstream.reset_mock()
                    npu_conv.reset_mock()

                    # NPU bias is None -> upstream lowering.
                    routed(npu_x, "w", None, *tail)
                    upstream.assert_called_once_with(npu_x, "w", None, *tail)
                    npu_conv.assert_not_called()

                    # Non-NPU (CPU) bias is not None -> upstream lowering (no cross-device hijack).
                    routed(cpu_x, "w", "b", *tail)
                    self.assertEqual(upstream.call_count, 2)
                    npu_conv.assert_not_called()

                    # NPU bias is not None -> _npu_convolution_with_bias (first 9 conv args).
                    routed(npu_x, "w", "b", *tail)
                    npu_conv.assert_called_once_with(npu_x, "w", "b", *conv_tail)
                    self.assertEqual(upstream.call_count, 2)

                    # Unrecognised/short call form delegates safely to upstream.
                    routed(npu_x, "w")
                    self.assertEqual(upstream.call_count, 3)
                    self.assertEqual(npu_conv.call_count, 1)

    def test_convolution_bias_routing_is_idempotent(self):
        # Calling _register_convolution_bias_routing() a second time must not
        # double-wrap already-routed entries.
        registered = {
            key: mock.Mock(_is_fallback_handler=False, _npu_conv_bias_routing=False)
            for key in (
                aten.convolution,
                aten.convolution.default,
                aten._convolution,
                aten._convolution.default,
            )
        }
        with mock.patch.object(lowering, "lowerings", registered):
            lowering._register_convolution_bias_routing()
            first = dict(registered)
            lowering._register_convolution_bias_routing()
            for key, fn in first.items():
                with self.subTest(key=key):
                    self.assertIs(registered[key], fn)

    def test_convolution_bias_routing_skips_fallback_lowering(self):
        already_fallback = mock.Mock(
            _is_fallback_handler=True, _npu_conv_bias_routing=False
        )
        registered = {aten.convolution.default: already_fallback}
        with mock.patch.object(lowering, "lowerings", registered):
            lowering._register_convolution_bias_routing()
        self.assertIs(registered[aten.convolution.default], already_fallback)

    @unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
    def test_convolution_not_in_global_fallback_set(self):
        # Run backend activation in a fresh subprocess so this test never
        # mutates the parent process's global Inductor registries and never
        # depends on earlier test methods having activated triton_experimental.
        env = os.environ.copy()
        env["TORCHINDUCTOR_NPU_BACKEND"] = "triton_experimental"
        script = (
            "import torch, torch_npu, torch_npu._inductor\n"
            "from torch._inductor import lowering as upstream_lowering\n"
            "aten = torch.ops.aten\n"
            "torch_npu._inductor._load_backend()\n"
            "assert aten.reflection_pad2d.default in upstream_lowering.fallbacks\n"
            "assert aten.convolution.default not in upstream_lowering.fallbacks\n"
            "assert aten.convolution not in upstream_lowering.fallbacks\n"
            "assert aten._convolution.default not in upstream_lowering.fallbacks\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    @unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
    @config.patch({"implicit_fallbacks": False, "force_disable_caches": True})
    def test_convolution_keeps_bias_in_native_call(self):
        def fn(x, weight, bias):
            return torch.nn.functional.conv2d(x, weight, bias)

        for dtype in (torch.float16, torch.float32):
            with self.subTest(dtype=dtype):
                x = torch.full((1, 1, 4, 4), 1.00390625, device="npu", dtype=dtype)
                weight = torch.full((1, 1, 3, 3), 0.333251953125, device="npu", dtype=dtype)
                bias = torch.tensor([-3.0], device="npu", dtype=dtype)
                torch._dynamo.reset()
                try:
                    compiled = torch.compile(
                        fn, fullgraph=True, options={"npu_backend": "triton_experimental"})
                    actual, codes = run_and_get_code(compiled, x, weight, bias)
                    emitted = _emitted_code(codes)
                    self.assertRegex(
                        emitted,
                        r"extern_kernels\.convolution\([^\n]+,\s*(?!None\b)[A-Za-z_]\w*,\s*stride=",
                    )
                    self.assertNotIn("bias=None", emitted)
                    self.assertNotIn("aten.convolution.default(", emitted)
                    self.assertNotRegex(emitted, r"\btriton_\w+\.run\(")
                    torch.testing.assert_close(actual, fn(x, weight, bias), rtol=0, atol=0)
                finally:
                    torch._dynamo.reset()

    @unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
    @config.patch({"implicit_fallbacks": False, "force_disable_caches": True})
    def test_conv_transpose1d_float16_keeps_bias_in_native_call(self):
        """The one opinfo method this fix restores as a whole:
        test_comprehensive_nn_functional_conv_transpose1d_npu_float16."""
        def fn(x, weight, bias):
            return torch.nn.functional.conv_transpose1d(x, weight, bias)

        # Values chosen so the pre-bias accumulator cancels against the bias:
        # 9 * 1.00390625 * 0.333251953125 == 3.0109... and bias == -3.0, so the
        # peeled form (round to fp16, then add) loses the low bits that the
        # native in-kernel add keeps.
        x = torch.full((1, 1, 6), 1.00390625, device="npu", dtype=torch.float16)
        weight = torch.full((1, 1, 3), 0.333251953125, device="npu", dtype=torch.float16)
        bias = torch.tensor([-3.0], device="npu", dtype=torch.float16)
        torch._dynamo.reset()
        try:
            compiled = torch.compile(
                fn, fullgraph=True, options={"npu_backend": "triton_experimental"})
            actual, codes = run_and_get_code(compiled, x, weight, bias)
            emitted = _emitted_code(codes)
            self.assertRegex(
                emitted,
                r"extern_kernels\.convolution\([^\n]+,\s*(?!None\b)[A-Za-z_]\w*,\s*stride=",
            )
            # Non-vacuous negative checks: baseline peels bias into bias=None +
            # a separate triton bias-add kernel, neither of which may appear.
            self.assertNotIn("bias=None", emitted)
            self.assertNotIn("aten.convolution.default(", emitted)
            self.assertNotRegex(emitted, r"\btriton_\w+\.run\(")
            torch.testing.assert_close(actual, fn(x, weight, bias), rtol=0, atol=0)
        finally:
            torch._dynamo.reset()

    @unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
    @config.patch({"implicit_fallbacks": False, "force_disable_caches": True})
    def test_underscore_convolution_fp16_keeps_bias(self):
        def fn(x, weight, bias):
            return torch.ops.aten._convolution.default(
                x, weight, bias, [1, 1], [0, 0], [1, 1], False, [0, 0], 1,
                False, False, True, True,
            )

        x = torch.full((1, 1, 4, 4), 1.00390625, device="npu", dtype=torch.float16)
        weight = torch.full((1, 1, 3, 3), 0.333251953125, device="npu", dtype=torch.float16)
        bias = torch.tensor([-3.0], device="npu", dtype=torch.float16)
        torch._dynamo.reset()
        try:
            compiled = torch.compile(
                fn, fullgraph=True, options={"npu_backend": "triton_experimental"})
            actual, codes = run_and_get_code(compiled, x, weight, bias)
            emitted = _emitted_code(codes)
            self.assertRegex(
                emitted,
                r"extern_kernels\.convolution\([^\n]+,\s*(?!None\b)[A-Za-z_]\w*,\s*stride=",
            )
            self.assertNotIn("bias=None", emitted)
            self.assertNotIn("aten.convolution.default(", emitted)
            self.assertNotRegex(emitted, r"\btriton_\w+\.run\(")
            torch.testing.assert_close(actual, fn(x, weight, bias), rtol=0, atol=0)
        finally:
            torch._dynamo.reset()

    @unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
    @config.patch({"implicit_fallbacks": False, "force_disable_caches": True})
    def test_unbatched_convolution_keeps_bias(self):
        def fn(x, weight, bias):
            return torch.nn.functional.conv2d(x, weight, bias)

        x = torch.full((1, 4, 4), 1.00390625, device="npu", dtype=torch.float16)
        weight = torch.full((1, 1, 3, 3), 0.333251953125, device="npu", dtype=torch.float16)
        bias = torch.tensor([-3.0], device="npu", dtype=torch.float16)
        torch._dynamo.reset()
        try:
            compiled = torch.compile(
                fn, fullgraph=True, options={"npu_backend": "triton_experimental"})
            actual, codes = run_and_get_code(compiled, x, weight, bias)
            emitted = _emitted_code(codes)
            self.assertRegex(
                emitted,
                r"extern_kernels\.convolution\([^\n]+,\s*(?!None\b)[A-Za-z_]\w*,\s*stride=",
            )
            self.assertNotIn("bias=None", emitted)
            self.assertNotRegex(emitted, r"\btriton_\w+\.run\(")
            torch.testing.assert_close(actual, fn(x, weight, bias), rtol=0, atol=0)
        finally:
            torch._dynamo.reset()

    @unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
    @config.patch({"implicit_fallbacks": False, "force_disable_caches": True})
    def test_conv_bias_relu_uses_extern_convolution(self):
        def fn(x, weight, bias):
            return torch.relu(torch.nn.functional.conv2d(x, weight, bias, padding=1))

        torch.manual_seed(0)
        x = torch.randn(2, 8, 8, 8, device="npu", dtype=torch.float16)
        weight = torch.randn(8, 8, 3, 3, device="npu", dtype=torch.float16)
        bias = torch.randn(8, device="npu", dtype=torch.float16)
        torch._dynamo.reset()
        try:
            compiled = torch.compile(
                fn, fullgraph=True, options={"npu_backend": "triton_experimental"})
            actual, codes = run_and_get_code(compiled, x, weight, bias)
            emitted = _emitted_code(codes)
            self.assertRegex(
                emitted,
                r"extern_kernels\.convolution\([^\n]+,\s*(?!None\b)[A-Za-z_]\w*,\s*stride=",
            )
            self.assertNotIn("bias=None", emitted)
            self.assertNotIn("aten.convolution.default(", emitted)
            torch.testing.assert_close(actual, fn(x, weight, bias), rtol=0, atol=0)
        finally:
            torch._dynamo.reset()

    @unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
    @config.patch({"implicit_fallbacks": False, "force_disable_caches": True,
                   "conv_1x1_as_mm": True})
    def test_bias_less_1x1_convolution_still_becomes_mm(self):
        """The routing must preserve convert_1x1_conv_to_mm for both bias-less
        (mm) and bias-ful (addmm) 1x1 convolutions."""
        def fn_no_bias(x, weight):
            return torch.nn.functional.conv2d(x, weight)

        def fn_with_bias(x, weight, bias):
            return torch.nn.functional.conv2d(x, weight, bias)

        x = torch.randn(2, 8, 4, 4, device="npu", dtype=torch.float16)
        weight = torch.randn(16, 8, 1, 1, device="npu", dtype=torch.float16)
        bias = torch.randn(16, device="npu", dtype=torch.float16)
        torch._dynamo.reset()
        try:
            compiled = torch.compile(
                fn_no_bias, fullgraph=True, options={"npu_backend": "triton_experimental"})
            actual, codes = run_and_get_code(compiled, x, weight)
            emitted = _emitted_code(codes)
            self.assertIn("extern_kernels.mm(", emitted)
            self.assertNotIn("aten.convolution.default(", emitted)
            self.assertEqual(actual, fn_no_bias(x, weight))

            compiled_b = torch.compile(
                fn_with_bias, fullgraph=True, options={"npu_backend": "triton_experimental"})
            actual_b, codes_b = run_and_get_code(compiled_b, x, weight, bias)
            emitted_b = _emitted_code(codes_b)
            self.assertIn("extern_kernels.addmm(", emitted_b)
            self.assertNotIn("aten.convolution.default(", emitted_b)
            self.assertNotIn("bias=None", emitted_b)
            self.assertEqual(actual_b, fn_with_bias(x, weight, bias))
        finally:
            torch._dynamo.reset()

    @unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
    @config.patch({"implicit_fallbacks": False, "force_disable_caches": True})
    def test_dynamic_depthwise_convolution_keeps_bias(self):
        def fn(x, weight, bias):
            return torch.nn.functional.conv2d(
                x, weight, bias, padding=1, groups=x.shape[1]
            )

        torch._dynamo.reset()
        try:
            compiled = torch.compile(
                fn,
                fullgraph=True,
                dynamic=True,
                options={"npu_backend": "triton_experimental"},
            )
            for channels in (4, 8):
                with self.subTest(channels=channels):
                    x = torch.full(
                        (2, channels, 4, 4),
                        1.00390625,
                        device="npu",
                        dtype=torch.float16,
                    )
                    weight = torch.full(
                        (channels, 1, 3, 3),
                        0.333251953125,
                        device="npu",
                        dtype=torch.float16,
                    )
                    bias = torch.full(
                        (channels,), -3.0, device="npu", dtype=torch.float16
                    )
                    actual, codes = run_and_get_code(compiled, x, weight, bias)
                    emitted = _emitted_code(codes)
                    self.assertRegex(
                        emitted,
                        r"extern_kernels\.convolution\([^\n]+,\s*(?!None\b)[A-Za-z_]\w*,\s*stride=",
                    )
                    self.assertNotIn("bias=None", emitted)
                    self.assertNotIn("aten.convolution.default(", emitted)
                    self.assertNotRegex(emitted, r"\btriton_\w+\.run\(")
                    torch.testing.assert_close(
                        actual, fn(x, weight, bias), rtol=0, atol=0
                    )
        finally:
            torch._dynamo.reset()

    @unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
    def test_cpu_convolution_not_hijacked_after_te_activation(self):
        # Run backend activation in a fresh subprocess so parent registries
        # remain untouched.
        env = os.environ.copy()
        env["TORCHINDUCTOR_NPU_BACKEND"] = "triton_experimental"
        script = (
            "import torch, torch_npu, torch_npu._inductor\n"
            "from torch._inductor import config\n"
            "from torch._inductor.utils import run_and_get_code\n"
            "torch_npu._inductor._load_backend()\n"
            "def fn(x, w, b):\n"
            "    return torch.nn.functional.conv2d(x, w, b, padding=1)\n"
            "x = torch.randn(1, 2, 4, 4, device='cpu', dtype=torch.float32)\n"
            "w = torch.randn(2, 2, 3, 3, device='cpu', dtype=torch.float32)\n"
            "b = torch.randn(2, device='cpu', dtype=torch.float32)\n"
            "with config.patch({'force_disable_caches': True}):\n"
            "    compiled = torch.compile(fn, fullgraph=True)\n"
            "    actual, codes = run_and_get_code(compiled, x, w, b)\n"
            "emitted = '\\n'.join(\n"
            "    line for line in '\\n'.join(codes).splitlines()\n"
            "    if not line.lstrip().startswith('#')\n"
            ")\n"
            "assert 'aten.convolution.default(' not in emitted, emitted\n"
            "torch.testing.assert_close(actual, fn(x, w, b))\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_policy(self):
        for expected, ops in (
            (False, (aten.logical_and, aten.logical_and.default, aten.logical_and.out,
                     torch.ops._c10d_functional.all_reduce.default,
                     torch.ops._c10d_functional.all_reduce_.default,
                     torch.ops._c10d_functional.reduce_scatter_tensor_coalesced.default,
                     torch.ops._c10d_functional.wait_tensor.default,
                     aten.hypot.default, aten.contiguous.default, aten.mul_.Scalar,
                     # released by batch B11 (with !50750's int64 bitwise exemption)
                     aten.bitwise_left_shift.Tensor, prims.bitwise_xor.default)),
            (True, (aten.embedding.default, aten.cumprod.default, aten.frexp.Tensor,
                    aten.frexp.Tensor_out,
                    prims.inductor_seed.default, prims.inductor_seeds.default,
                    prims.inductor_random.default, aten.add_.Tensor, aten.mul_.Tensor,
                    aten.randn_like.default, aten._unsafe_index_put.default)),
        ):
            for op in ops:
                with self.subTest(op=op):
                    self.assertEqual(policy.is_lowering_fallback(op), expected)

    def test_registration(self):
        from torch._inductor.fx_passes.control_dependencies import control_deps

        def expected_call(op, decompositions):
            # Only expected registrations reach this helper. A packet entry
            # forces fallback even when Inductor already decomposes this overload.
            if op in decompositions:
                return mock.call(op, override_decomp=True)
            # warn=False is passed only when PyTorch's global registry alone
            # has a decomposition for the op.
            return mock.call(op, warn=False) if get_decompositions([op]) else mock.call(op)

        packet, explicit = aten.logical_and, torch.ops.npu._npu_dropout.default
        # Each case supplies lowering keys, blacklist names, active decompositions,
        # explicit fallbacks and the expected registration order.
        cases = [
            ((packet,), {str(packet.default)}, {}, (), [packet.default]),
            ((packet, packet.default), {str(packet.default)}, {}, (), [packet.default]),
            # A packet entry resolves to its overloads; each is registered once.
            ((packet, packet.default), {str(packet)}, {}, (),
             [packet.default, packet.out]),
            # Both cases below have an active decomposition for default.
            # Selecting the packet overrides it. Selecting default alone keeps it.
            ((packet, packet.default), {str(packet)}, {packet.default: object()}, (),
             [packet.default, packet.out]),
            ((packet, packet.default), {str(packet.default)}, {packet.default: object()}, (), []),
            ((aten.hypot, aten.hypot.default), set(), {}, (), []),
            ((), set(), {}, (explicit,), [explicit]),
            ((control_deps,), {f"higher_order.{control_deps}"}, {}, (), [control_deps]),
        ]
        for keys, names, decompositions, explicit_ops, expected in cases:
            with self.subTest(keys=keys, names=names), ExitStack() as stack:
                original = dict.fromkeys(keys, object())
                registered, recorded, calls = original.copy(), [], mock.Mock()
                patches = dict(lowerings=registered, decompositions=decompositions,
                               EXPLICIT_FALLBACK_LIST=explicit_ops, FALLBACK_LIST=recorded,
                               make_fallback=calls, overwrite_lowering=mock.Mock())
                for name, value in patches.items():
                    stack.enter_context(mock.patch.object(lowering, name, value))
                stack.enter_context(mock.patch.object(policy, "LOWERING_FALLBACK_NAMES", names))
                lowering._register_npu_inductor_fallbacks()
                # Check the arguments as well as the targets: skipping the CI
                # warning (warn=False) cannot override an active decomposition.
                calls.assert_has_calls([expected_call(op, decompositions) for op in expected])
                self.assertEqual(calls.call_count, len(expected))
                self.assertEqual(recorded, expected)
                self.assertEqual(registered, original)

    def test_activation_completes_under_ci(self):
        # Activate the real backend under CI=1 without hardcoding ops (#6411).
        code = (
            "import torch, torch_npu; "
            "from torch_npu.utils._dynamo import register_inductor_npu; "
            "register_inductor_npu()"
        )
        env = dict(
            os.environ,
            TORCHINDUCTOR_NPU_BACKEND="triton_experimental",
            CI="1",
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=120,
            env=env,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_precision_guard(self):
        op, blocked = prims.acos.default, aten.add_.Tensor
        upstream, native, existing = mock.Mock(), mock.Mock(), mock.Mock()
        registered = {op: upstream, blocked: existing}
        with (mock.patch.object(lowering, "lowerings", registered),
              mock.patch.object(lowering, "fallback_handler", return_value=native) as fallback):
            lowering._register_precision_fallbacks()
        fallback.assert_called_once_with(op, add_to_fallback_set=False)
        self.assertIs(registered[blocked], existing)
        narrow = mock.Mock(get_dtype=mock.Mock(return_value=torch.float32))
        registered[op]([narrow])
        upstream.assert_called_once_with([narrow])
        native.assert_not_called()
        for dtype in (torch.int64, torch.float64, torch.complex64, torch.complex128):
            with self.subTest(dtype=dtype):
                wide = mock.Mock(get_dtype=mock.Mock(return_value=dtype))
                registered[op]([narrow, {"value": wide}])
                native.assert_called_with([narrow, {"value": wide}])
                registered[op](narrow, dtype=dtype)
                native.assert_called_with(narrow, dtype=dtype)
        registered[op](narrow, alpha=1j)
        native.assert_called_with(narrow, alpha=1j)
        self.assertEqual(upstream.call_count, 1)

    def _compile(self, fn, args):
        defined_kernels = {}
        launched_triton = []
        fallback_ops = []

        orig_define_kernel = TritonScheduling.define_kernel
        orig_generate_kernel_call = PythonWrapperCodegen.generate_kernel_call
        orig_generate_fallback_kernel = PythonWrapperCodegen.generate_fallback_kernel

        def capture_define_kernel(sched, src_code, node_schedule, kernel, *extra, **kw):
            kernel_name = orig_define_kernel(sched, src_code, node_schedule, kernel, *extra, **kw)
            defined_kernels[kernel_name] = src_code
            return kernel_name

        def capture_kernel_call(wrapper, kernel_name, call_args, *posargs, **kwargs):
            if kwargs.get("triton", True):
                launched_triton.append(kernel_name)
            return orig_generate_kernel_call(wrapper, kernel_name, call_args, *posargs, **kwargs)

        def capture_fallback_kernel(wrapper, node, *extra, **kw):
            fallback_ops.append(getattr(node, "op_overload", None))
            return orig_generate_fallback_kernel(wrapper, node, *extra, **kw)

        torch._dynamo.reset()
        metrics.reset()
        compiled = torch.compile(fn, fullgraph=True, options={"npu_backend": "triton_experimental"})
        with ExitStack() as stack:
            stack.enter_context(config.patch("force_disable_caches", True))
            stack.enter_context(config.patch("implicit_fallbacks", False))
            stack.enter_context(mock.patch.object(TritonScheduling, "define_kernel", capture_define_kernel))
            stack.enter_context(mock.patch.object(PythonWrapperCodegen, "generate_kernel_call", capture_kernel_call))
            stack.enter_context(mock.patch.object(
                PythonWrapperCodegen, "generate_fallback_kernel", capture_fallback_kernel
            ))
            try:
                actual = compiled(*args)
            finally:
                gen_count = metrics.generated_kernel_count
                torch._dynamo.reset()
        torch.npu.synchronize()
        trace = types.SimpleNamespace(
            defined_kernels=defined_kernels,
            launched_triton=launched_triton,
            fallback_ops=fallback_ops,
            generated_kernel_count=gen_count,
        )
        return actual, trace

    @unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
    def test_logical_and_codegen_and_fusion(self):
        def fused(x, y):
            return torch.where(aten.logical_and.default(x > 0, y < 1), x, y)

        args = (torch.randn(257, 513, device="npu"), torch.randn(257, 513, device="npu"))
        for fn in (aten.logical_and.default, fused):
            with self.subTest(fn=fn):
                actual, trace = self._compile(fn, args)
                torch.testing.assert_close(actual, fn(*args), rtol=0, atol=0)
                self.assertNotIn(aten.logical_and.default, trace.fallback_ops)
                self.assertEqual(len(trace.defined_kernels), 1, trace.defined_kernels.keys())
                self.assertEqual(trace.launched_triton, list(trace.defined_kernels))
                self.assertEqual(trace.generated_kernel_count, 1)
                if fn is fused:
                    kernel_src = next(iter(trace.defined_kernels.values()))
                    self.assertRegex(kernel_src, r"tmp\d+ & tmp\d+")
                    self.assertIn("tl.where(", kernel_src)

    @unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
    def test_native_precision(self):
        integers = torch.tensor([0, 1, -1, 2**31, 2**32, 2**40, -(2**40), 2**62], dtype=torch.int64)
        tiny = torch.tensor([0, 1e-300, -1e-300, 1e300, -1e300], dtype=torch.float64)
        cases = [(op, (x, torch.zeros_like(x))) for x in (integers, tiny)
                 for op in (aten.logical_or.default, aten.logical_xor.default)]
        cases += [(op, (integers,)) for op in (aten.sign.default, aten.signbit.default)]
        cases.append((prims.add.default, (integers, torch.ones_like(integers))))
        for op, host_args in cases:
            with self.subTest(op=op, dtype=host_args[0].dtype):
                expected = op(*host_args)
                actual, trace = self._compile(op, tuple(t.npu() for t in host_args))
                torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
                self.assertIn(op, trace.fallback_ops)
                self.assertFalse(trace.defined_kernels)
                self.assertFalse(trace.launched_triton)
                self.assertEqual(trace.generated_kernel_count, 0)

    @unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
    def test_mutation_and_alias(self):
        x, y = torch.randn(17, 31, device="npu"), torch.randn(1, 31, device="npu")
        out = torch.empty_like(x, dtype=torch.bool)
        actual, _ = self._compile(lambda a, b, c: aten.logical_and.out(a, b, out=c), (x, y, out))
        self.assertEqual(actual.data_ptr(), out.data_ptr())
        torch.testing.assert_close(out, torch.logical_and(x, y), rtol=0, atol=0)
        values = [torch.ones_like(x), torch.full((11, 13), 2.0, device="npu")]
        increments = [torch.full_like(t, 0.5) for t in values]
        expected = [t.cpu() + 0.5 for t in values]

        def update(tensors, additions):
            aten._foreach_add_.List(tensors, additions)

        actual, trace = self._compile(update, (values, increments))
        self.assertIsNone(actual)
        for actual, reference in zip(values, expected):
            torch.testing.assert_close(actual.cpu(), reference, rtol=0, atol=0)
        self.assertTrue(trace.defined_kernels)
        self.assertEqual(set(trace.launched_triton), set(trace.defined_kernels))
        self.assertGreater(trace.generated_kernel_count, 0)
        self.assertEqual(trace.fallback_ops, [])

    @unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
    def test_integer_and_dim_overloads_keep_original_semantics(self):
        x = torch.arange(2048 * 4096, dtype=torch.int32, device="npu").reshape(2048, 4096)

        def fn(t):
            return t.amax(), t.amin(), t.max(dim=1), t.min(dim=0)

        actual, trace = self._compile(fn, (x,))
        actual = torch.utils._pytree.tree_map(lambda t: t.cpu(), actual)
        torch.testing.assert_close(actual, fn(x.cpu()), rtol=0, atol=0)
        self.assertEqual(trace.fallback_ops, [])

    @unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
    def test_int32_dim_minmax_outputs(self):
        limits = torch.iinfo(torch.int32)
        host = torch.tensor([
            [0, limits.max, limits.min, limits.max, limits.min],
            [limits.min + 1, limits.max - 1, 0, limits.min, limits.max],
            [limits.min] * 5,
            [limits.max] * 5,
        ], dtype=torch.int32)
        x = host.npu()
        for reduce, op in ((torch.max, aten.max.dim), (torch.min, aten.min.dim)):
            for output in ("both", "values", "indices"):
                with self.subTest(op=op, output=output):
                    def fn(t, reduce=reduce, output=output):
                        result = reduce(t, dim=-1, keepdim=True)
                        return result if output == "both" else getattr(result, output)

                    actual, trace = self._compile(fn, (x,))
                    actual = torch.utils._pytree.tree_map(lambda t: t.cpu(), actual)
                    torch.testing.assert_close(actual, fn(host), rtol=0, atol=0)
                    self.assertNotIn(op, trace.fallback_ops)

    @unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
    def test_max_min_dim_multitile_regression(self):
        rows = torch.zeros(32, 16384, dtype=torch.int32)
        rows[:, [8191, 12288]] = 1
        rows[:, [8190, 12289]] = -1
        floats = rows.float()
        floats[0, [8191, 12288]] = float("nan")
        floats[1].fill_(float("-inf"))
        floats[2].fill_(float("inf"))
        ties = torch.zeros(10007, dtype=torch.int32)
        ties[[4095, 8192]] = 1
        ties[[4094, 8193]] = -1

        for host, dim in (
            (rows, 1), (floats, 1), (rows.bfloat16(), 1),
            (rows.t().contiguous(), 0), (ties, 0),
        ):
            with self.subTest(dtype=host.dtype, shape=tuple(host.shape), dim=dim):

                def fn(t, dim=dim):
                    return t.max(dim=dim), t.min(dim=dim)

                actual, trace = self._compile(fn, (host.npu(),))
                actual = torch.utils._pytree.tree_map(lambda t: t.cpu(), actual)
                torch.testing.assert_close(actual, fn(host), rtol=0, atol=0, equal_nan=True)
                self.assertEqual(trace.fallback_ops, [])

    @unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
    def test_int32_fused_add_max_dim(self):
        host = torch.arange(256 * 16384, dtype=torch.int32).reshape(256, 16384)
        x = host.npu()

        def fn(t):
            return (t + 1).max(dim=1)

        actual, trace = self._compile(fn, (x,))
        actual = torch.utils._pytree.tree_map(lambda t: t.cpu(), actual)
        torch.testing.assert_close(actual, fn(host), rtol=0, atol=0)
        self.assertEqual(trace.fallback_ops, [])
        self.assertEqual(len(trace.defined_kernels), 1, trace.defined_kernels.keys())
        self.assertEqual(trace.launched_triton, list(trace.defined_kernels))


if __name__ == "__main__":
    run_tests()
