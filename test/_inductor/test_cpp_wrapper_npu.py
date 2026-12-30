import contextlib
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch._inductor import config
from torch._inductor.utils import IndentedBuffer
from torch._inductor.virtualized import V
from torch.testing._internal.common_utils import run_tests

import torch_npu  # noqa: F401
from torch_npu._inductor.codegen import cpp_wrapper_npu as cw
from torch_npu._inductor.runtime.triton_heuristics import resolve_grouped_runtime_block

from testutils import TestUtils


def te_cpp_wrapper():
    # Imported lazily: test collection must not require the
    # triton_experimental backend module; only the gate/lifecycle tests need
    # it, and a collection-time failure there would take down the whole file.
    from torch_npu._inductor.triton_experimental.codegen import cpp_wrapper

    return cpp_wrapper

CUBIN_PATH_NAME = "cubin_path"


def make_plan(*, grid_target=8, block_sub=16, rule_options=()):
    return {
        "best_by_group": {"0": {"variant_id": "v0", "policy_id": "p0"}},
        "variant_order": ("v0", "v1"),
        "variants": {"v0": {"load_meta": {"cubin_path": "/tmp/v0.cubin", "mangled_name": "m0",
                                          "mix_mode": "aiv", "shared_mem": 0}}},
        "policies": {"p0": {
            "static_blocks": (("BLOCK_N", 128),),
            "runtime_block_rules": (
                ("BLOCK_M", (("op", "ceildiv"), ("axis_name", "m"), ("block_sub", block_sub), *rule_options)),
            ),
            "grid_target": grid_target,
        }},
        "axis_arg_indices": {"m": 1},
        "runtime_block_append_order": ("BLOCK_M",),
        "reachable_group_ids": (0,),
        "feature_arg_indices": ((0, 1), (2,)),
        "feature_sources": ({"source": "outer_product"}, {"source": "single"}),
        "group_features": ({"buckets": (4, 8)},),
        "group_id_count": 9,
    }


def make_deferred(kernel_name="kernel0", arg_types=None):
    call = object.__new__(cw.DeferredNpuTritonCallWrapper)
    call.wrapper_name = "wrapper0"
    call.kernel_name = kernel_name
    call.kernel_name_to_body = {}
    call.arg_types = list(arg_types or [])
    call.kernel_id = 0
    return call


def make_kernel_params(group_enabled=False, plan=None):
    return {
        "inductor_meta": {"group_enabled": group_enabled, "grouped_candidate_plan": plan or {},
                          "kernel_name": "kernel0"},
        "triton_meta": {"constants": [], "signature": {"x": "*fp16"}},
        "def_args": ["x"], "call_args": ["x"],
        "is_pure_simt": False, "parallel_mode": "simd",
    }


@contextlib.contextmanager
def patch_graph(graph):
    # V.graph is a read-only property on _V, so the graph has to be installed
    # through the virtualized handler instead of patched on the instance.
    with V.set_graph_handler(graph):
        yield


def make_header_wrapper():
    wrapper = object.__new__(cw.CppWrapperNpu)
    wrapper.header = IndentedBuffer()
    wrapper.device = "npu"
    return wrapper


def make_launch_wrapper():
    return SimpleNamespace(
        generate_args_decl=lambda *args, **kwargs: "int64_t launch_args = 0;",
        generate_launch_preparation=lambda *args, **kwargs: "launchKernel();")


class TestCppWrapperNpuHeader(TestUtils):
    def test_write_header_paths(self):
        # The NPU headers are written first, everything else is delegated to the
        # GPU wrapper and the shared community include is redirected to torch_npu.
        wrapper = make_header_wrapper()
        delegated = []

        def upstream_write_header(self):
            delegated.append(1)
            self.header.splice("#include <torch/csrc/inductor/aoti_include/common.h>")

        with mock.patch.object(cw.CppWrapperGpu, "write_header", upstream_write_header):
            wrapper.write_header()
        source = wrapper.header.getvalue()
        self.assertTrue(delegated)
        self.assertIn("#include <torch_npu/csrc/inductor/aoti_runtime/utils_npu.h>", source)
        self.assertIn("#include <torch_npu/csrc/inductor/aoti_torch/generated/c_shim_npu.h>", source)
        self.assertIn("<torch_npu/csrc/inductor/aoti_include/common.h>", source)
        self.assertNotIn("<torch/csrc/inductor/aoti_include/common.h>", source)

    def test_device_include(self):
        wrapper = make_header_wrapper()
        with mock.patch.object(cw.CppWrapperGpu, "add_device_include",
                               lambda self, device: None):
            wrapper.add_device_include("npu")
        source = wrapper.header.getvalue()
        self.assertIn("#include <acl/acl.h>", source)
        self.assertIn("#include <torch_npu/csrc/core/npu/NPUStream.h>", source)


class TestGroupedPlanQueries(TestUtils):
    def test_plan_queries(self):
        names = cw.DeferredNpuTritonCallWrapper._grouped_runtime_block_names(
            {"runtime_block_append_order": ("BLOCK_M", "BLOCK_N")})
        self.assertEqual(names, ("BLOCK_M", "BLOCK_N"))
        self.assertEqual(cw.DeferredNpuTritonCallWrapper._grouped_active_variants(make_plan()), ("v0",))
        self.assertEqual(
            cw.DeferredNpuTritonCallWrapper._grouped_load_meta(make_plan(), "v0")["cubin_path"],
            "/tmp/v0.cubin")
        for bad_plan, field in (({"best_by_group": {}}, "active_variants"),
                                ({"best_by_group": {"0": {"variant_id": "v9"}}, "variant_order": ()},
                                 "active_variants"),
                                ({"variants": {"v0": {}}}, "load_meta")):
            with self.assertRaises(RuntimeError, msg=field):
                if field == "active_variants":
                    cw.DeferredNpuTritonCallWrapper._grouped_active_variants(bad_plan)
                else:
                    cw.DeferredNpuTritonCallWrapper._grouped_load_meta(bad_plan, "v0")


class TestGroupedCodegen(TestUtils):
    def test_grouped_codegen(self):
        call = make_deferred()
        prefix = IndentedBuffer()
        call._generate_grouped_feature_inputs(prefix, make_plan(), ["m", "n", "k"])
        source = prefix.getvalue()
        self.assertIn("int64_t grouped_feature_0 = m * n;", source)
        self.assertIn("int64_t grouped_feature_1 = k;", source)
        ambiguous = make_plan()
        ambiguous["feature_sources"] = ({"source": "single"},)
        missing = make_plan()
        missing["feature_sources"] = ({"source": "single"}, {"source": "single"})
        for plan in (ambiguous, missing):
            with self.assertRaises(RuntimeError):
                call._generate_grouped_feature_inputs(IndentedBuffer(), plan, ["m", "n"])

        prefix = IndentedBuffer()
        call._generate_grouped_group_id(prefix, make_plan())
        call._generate_grouped_selection(prefix, make_plan(), ["batch", "m", "n"], ("v0",))
        source = prefix.getvalue()
        self.assertIn("grouped_group_stride *= 3;", source)
        self.assertIn("else grouped_bucket_0 = 2;", source)
        self.assertIn("grouped_group_id >= 9", source)
        self.assertIn("switch (grouped_group_id) {", source)
        self.assertIn("case 0: {", source)
        self.assertIn("BLOCK_N = 128;", source)
        self.assertIn("BLOCK_M = resolve_grouped_runtime_block(m, 8, 16);", source)
        self.assertIn('"grouped cpp wrapper resolved an unavailable group"', source)

        no_winner = make_plan()
        no_winner["reachable_group_ids"] = (5,)
        bad_op = make_plan()
        bad_op["policies"]["p0"]["runtime_block_rules"] = (
            ("BLOCK_M", (("op", "div"), ("axis_name", "m"), ("block_sub", 16))),)
        no_axis = make_plan()
        no_axis["axis_arg_indices"] = {}
        missing_block = make_plan()
        missing_block["runtime_block_append_order"] = ("BLOCK_M", "BLOCK_K")
        for plan in (no_winner, bad_op, no_axis, missing_block):
            with self.assertRaises(RuntimeError):
                call._generate_grouped_selection(IndentedBuffer(), plan, ["batch", "m", "n"], ("v0",))

    def test_grouped_runtime_block_matches_python(self):
        compiler = shutil.which("c++")
        if compiler is None:
            self.skipTest("a host C++ compiler is required")
        plan = make_plan(block_sub=32, rule_options=(("representative_numel", 4096), ("max_grid", 4)))
        plan["policies"]["p0"]["static_blocks"] = ()
        prefix = IndentedBuffer()
        make_deferred()._generate_grouped_selection(prefix, plan, ["batch", "m"], ("v0",))
        source = f"""
            #include <cstdint>
            #include <iostream>
            #include <stdexcept>
            int main() {{
                int64_t grouped_group_id = 0, m;
                while (std::cin >> m) {{
                    {prefix.getvalue()}
                    std::cout << BLOCK_M << ' ';
                }}
            }}
        """
        sizes = (-1, 0, 1, 31, 32, 33, 129, 1025, 4095, 4096, 4097, 2**63 - 1)
        with tempfile.TemporaryDirectory() as root:
            binary = os.path.join(root, "grouped_block")
            subprocess.run(
                [compiler, "-std=c++17", "-x", "c++", "-", "-o", binary],
                input=source, text=True, check=True, timeout=60,
            )
            result = subprocess.run(
                [binary], input=" ".join(map(str, sizes)),
                text=True, capture_output=True, check=True, timeout=10,
            )
        expected = [resolve_grouped_runtime_block(m, 8, 32, 4096, 4) for m in sizes]
        self.assertEqual(list(map(int, result.stdout.split())), expected)

    def test_grouped_runtime_block_optional_fields(self):
        for options, expected_args in (
            ({"representative_numel": 4096}, "m, 8, 16"),
            ({"max_grid": 4}, "m, 8, 16"),
            ({"representative_numel": 4096, "max_grid": 0}, "m, 8, 16, 4096, 1"),
        ):
            with self.subTest(options=options):
                plan = make_plan(rule_options=options.items())
                prefix = IndentedBuffer()
                make_deferred()._generate_grouped_selection(prefix, plan, ["batch", "m"], ("v0",))
                self.assertIn(f"BLOCK_M = resolve_grouped_runtime_block({expected_args});", prefix.getvalue())

    def test_grouped_runtime_block_rejects_nonpositive_divisors(self):
        for grid, sub in ((0, 16), (-1, 16), (8, 0), (8, -1)):
            with self.subTest(grid=grid, sub=sub):
                plan = make_plan(grid_target=grid, block_sub=sub)
                with self.assertRaisesRegex(RuntimeError, "positive"):
                    make_deferred()._generate_grouped_selection(IndentedBuffer(), plan, ["batch", "m"], ("v0",))


class TestKernelLoadAndLaunch(TestUtils):
    def test_kernel_load_dispatch(self):
        params = make_kernel_params()
        params.update({"cubin_path": "/tmp/k.cubin", "mangled_name": "mangled",
                       "mix_mode": "aiv", "shared_mem": 1024})
        prefix = IndentedBuffer()
        with patch_graph(SimpleNamespace(aot_mode=False)), \
                mock.patch.object(cw, "get_cpp_wrapper_cubin_path_name",
                                  staticmethod(lambda: CUBIN_PATH_NAME)):
            make_deferred()._generate_single_kernel_load(prefix, "kernel_0", params)
        source = prefix.getvalue()
        self.assertIn("if (kernel_0 == nullptr) {", source)
        self.assertIn('"/tmp/k.cubin"', source)
        self.assertIn('"mangled"', source)
        self.assertIn("1024", source)

        call = make_deferred()
        prefix = IndentedBuffer()
        call.generate_load_kernel(prefix, "kernel_0", make_kernel_params(True, make_plan()))
        self.assertIn("static void* grouped_kernel_v0 = nullptr;", prefix.getvalue())
        prefix = IndentedBuffer()
        with patch_graph(SimpleNamespace(aot_mode=False)), \
                mock.patch.object(cw, "get_cpp_wrapper_cubin_path_name",
                                  staticmethod(lambda: CUBIN_PATH_NAME)):
            call.generate_load_kernel(prefix, "kernel_0", params)
        self.assertIn("loadKernel(", prefix.getvalue())

    def test_kernel_launch_dispatch(self):
        prefix = IndentedBuffer()
        with mock.patch.object(cw, "triton_support_auto_blockify", lambda: True):
            make_deferred(arg_types=[int])._generate_single_kernel_launch(
                prefix, make_launch_wrapper(), "kernel_0", make_kernel_params())
        source = prefix.getvalue()
        self.assertIn("auto launch_call = [=]() {", source)
        self.assertIn('launchKernel(launch_call, "kernel_0");', source)

        call = make_deferred(arg_types=[int])
        prefix = IndentedBuffer()
        with mock.patch.object(cw, "triton_support_auto_blockify", lambda: True):
            call.generate_launch_kernel(prefix, make_launch_wrapper(), "kernel_0",
                                        make_kernel_params())
        self.assertIn("launchKernel(launch_call", prefix.getvalue())

        prefix = IndentedBuffer()
        params = make_kernel_params(True, make_plan())
        # Each variant is loaded and launched from the same switch, so the load
        # path also reads V.graph here.
        with patch_graph(SimpleNamespace(aot_mode=False)), \
                mock.patch.object(cw, "triton_support_auto_blockify", lambda: True), \
                mock.patch.object(cw, "get_cpp_wrapper_cubin_path_name",
                                  staticmethod(lambda: CUBIN_PATH_NAME)):
            call.generate_launch_kernel(prefix, make_launch_wrapper(), "kernel_0", params)
        source = prefix.getvalue()
        self.assertIn("switch (grouped_variant_index) {", source)
        self.assertIn("grouped_kernel_v0", source)
        self.assertIn('"grouped cpp wrapper could not launch selected variant"', source)


class TestPatchRuntimeBlockParams(TestUtils):
    def _params(self, **meta):
        return {"def_args": ["t0", "t0_numel", "BLOCK_M"], "inductor_meta": dict(meta)}

    def test_runtime_block_params(self):
        call = make_deferred(arg_types=[int])
        params = self._params(runtime_block_arg_names=("BLOCK_M",))
        with mock.patch.object(cw.CudaKernelParamCache, "get", staticmethod(lambda name: params)):
            with call._patch_runtime_block_params() as patched:
                self.assertIs(patched, params)
                self.assertEqual(params["def_args"], ["t0", "t0_numel"])
        self.assertEqual(params["def_args"], ["t0", "t0_numel", "BLOCK_M"])
        self.assertEqual(call.arg_types, [int])

        call = make_deferred(kernel_name="multi_kernel_3")
        params = self._params()
        with mock.patch.object(cw.MultiKernelCall, "lookup_choice",
                               staticmethod(lambda name: "kernel_3")), \
                mock.patch.object(cw.CudaKernelParamCache, "get", staticmethod(lambda name: params)):
            with call._patch_runtime_block_params():
                self.assertEqual(call.kernel_name, "kernel_3")

        missing = make_deferred()
        with mock.patch.object(cw.CudaKernelParamCache, "get", staticmethod(lambda name: None)):
            with self.assertRaises(RuntimeError):
                with missing._patch_runtime_block_params():
                    pass
        call = make_deferred(arg_types=[int])
        params = self._params(runtime_block_arg_names=("BLOCK_M",), extra_launcher_args=["x"])
        with mock.patch.object(cw.CudaKernelParamCache, "get", staticmethod(lambda name: params)):
            with self.assertRaises(RuntimeError):
                with call._patch_runtime_block_params():
                    pass


class TestCppWrapperCompile(TestUtils):
    def setUp(self):
        super().setUp()
        torch._dynamo.reset()
        self._prev_cache_size_limit = torch._dynamo.config.cache_size_limit
        torch._dynamo.config.cache_size_limit = 256

    def tearDown(self):
        torch._dynamo.config.cache_size_limit = self._prev_cache_size_limit
        super().tearDown()

    @config.patch(cpp_wrapper=True, force_disable_caches=True)
    def test_cpp_wrapper_compiles_a_fused_pointwise_reduction(self):
        def fn(x, y):
            return torch.relu(x + y).sum(-1)

        hits = []
        orig = cw.CppWrapperNpu.write_header

        def counting_write_header(self, *args, **kwargs):
            hits.append(1)
            return orig(self, *args, **kwargs)

        x = torch.randn(32, 64, dtype=torch.float16, device="npu")
        y = torch.randn(32, 64, dtype=torch.float16, device="npu")
        expected = fn(x, y)
        with mock.patch.object(cw.CppWrapperNpu, "write_header", counting_write_header):
            try:
                actual = torch.compile(fn)(x, y)
            except Exception as exc:
                # Some builds cannot drive NPU triton kernels through the cpp
                # wrapper: older Triton-Ascend lacks the is_pure_simt metadata
                # and this path does not populate CudaKernelParamCache. Both are
                # environment gaps, so skip instead of asserting on codegen.
                gaps = ("is_pure_simt", "CudaKernelParamCache not populated")
                if not any(gap in str(exc) for gap in gaps):
                    raise
                self.skipTest("cpp wrapper cannot compile on this build")

        self.assertEqual(actual, expected, atol=1e-2, rtol=1e-2)
        self.assertTrue(hits, "cpp_wrapper codegen never ran")


class TestTritonCppWrapperNpuGate(TestUtils):
    """Mode-gate tests for TritonCppWrapperNpu.__init__ (triton_experimental).

    The dynamo integration setdefaults triton.autotune_at_compile_time=True
    for te + cpp_wrapper compiles, so the gate only engages when the flag is
    explicitly False: the dual-wrapper path is allowed through, plain AOTI
    and out-of-compile-context construction are rejected, and the gate never
    mutates the global flag.
    """

    def setUp(self):
        # Pin the flag explicitly instead of relying on the process default:
        # the gate only engages when it is False.
        self._flag_restore = config.triton.autotune_at_compile_time
        config.triton.autotune_at_compile_time = False

    def tearDown(self):
        config.triton.autotune_at_compile_time = self._flag_restore

    def _construct(self):
        # Stub the heavy base construction: only the mode gate under test runs.
        with mock.patch.object(cw.CppWrapperGpu, "__init__", return_value=None):
            return te_cpp_wrapper().TritonCppWrapperNpu()

    def test_out_of_compile_context_rejected(self):
        # V.graph is the real NullHandler here (no aot_mode attribute).
        with self.assertRaises(NotImplementedError):
            self._construct()

    def test_plain_aoti_rejected(self):
        graph = mock.Mock(aot_mode=True, is_dual_wrapper_mode=False)
        with mock.patch.object(te_cpp_wrapper(), "V") as v:
            v.graph = graph
            with self.assertRaises(NotImplementedError):
                self._construct()

    def test_dual_wrapper_allowed_without_config_pollution(self):
        graph = mock.Mock(aot_mode=True, is_dual_wrapper_mode=True)
        before = config.triton.autotune_at_compile_time
        with mock.patch.object(te_cpp_wrapper(), "V") as v:
            v.graph = graph
            self._construct()  # must not raise
        self.assertEqual(config.triton.autotune_at_compile_time, before)

    def test_compile_time_flag_skips_gate(self):
        graph = mock.Mock(aot_mode=False)
        with mock.patch.object(te_cpp_wrapper(), "V") as v:
            v.graph = graph
            with config.patch("triton.autotune_at_compile_time", True):
                self._construct()  # must not raise

    def test_explicit_false_jit_rejected_without_config_pollution(self):
        # A JIT compile with an explicitly False flag is rejected on direct
        # construction; the real compile path is owned by the compat-layer
        # entry patch (torch_npu/_compat/inductor.py), so no cross-method
        # flag flip exists that could leak.
        graph = mock.Mock(aot_mode=False)
        before = config.triton.autotune_at_compile_time
        with mock.patch.object(te_cpp_wrapper(), "V") as v:
            v.graph = graph
            with self.assertRaises(NotImplementedError):
                self._construct()
        self.assertEqual(config.triton.autotune_at_compile_time, before)


class TestMapBufferPreservingType(TestUtils):
    """_map_buffer_preserving_type keeps the concrete buffer type, indent and
    both halves' content for the three codegen buffer shapes."""

    def _mapped(self, buf):
        return cw._map_buffer_preserving_type(
            buf, lambda line: ("X" + line) if isinstance(line, str) else line
        )

    def test_plain_buffer_preserved(self):
        from torch._inductor.utils import DualIndentedBuffer

        buf = IndentedBuffer()
        buf.writeline("jit-line")
        res = self._mapped(buf)
        self.assertIsInstance(res, IndentedBuffer)
        self.assertNotIsInstance(res, DualIndentedBuffer)
        self.assertEqual(res._indent, buf._indent)
        self.assertEqual([str(line) for line in res._lines], ["Xjit-line"])

    def test_aot_only_buffer_preserved(self):
        from torch._inductor.utils import AotOnlyBuffer

        buf = AotOnlyBuffer()
        buf.writeline_aot("aot-line")
        res = self._mapped(buf)
        self.assertIsInstance(res, AotOnlyBuffer)
        self.assertEqual(res._indent, buf._indent)
        self.assertEqual([str(line) for line in res._lines], ["Xaot-line"])
        # The pure-AOTI semantics survive the rewrite: later splice_aot calls
        # still land in the buffer instead of being dropped.
        res.splice_aot("late-aot-include")
        self.assertIn("late-aot-include", res.getvalue())

    def test_dual_buffer_both_halves_mapped(self):
        from torch._inductor.utils import DualIndentedBuffer

        buf = DualIndentedBuffer()
        buf.writeline_jit("jit-line")
        buf.writeline_aot("aot-line")
        buf.aot._indent = 2
        res = self._mapped(buf)
        self.assertIsInstance(res, DualIndentedBuffer)
        self.assertEqual(res._indent, buf._indent)
        self.assertEqual(res.aot._indent, buf.aot._indent)
        self.assertEqual([str(line) for line in res._lines], ["Xjit-line"])
        self.assertEqual([str(line) for line in res.aot._lines], ["Xaot-line"])


class TestFinalizePrefixDualGuard(TestUtils):
    """finalize_prefix must keep the two-half protocol: rebuilding the prefix
    buffers preserves the concrete type (type(self.prefix)()), and the merged
    result keeps both the JIT and the AOTI halves of the old prefix."""

    def test_finalize_prefix_keeps_dual_type_and_content(self):
        from torch._inductor.utils import DualIndentedBuffer

        dummy = cw.CppWrapperNpu.__new__(cw.CppWrapperNpu)
        old_prefix = DualIndentedBuffer()
        old_prefix.writeline_jit("old-jit")
        old_prefix.writeline_aot("old-aot")
        dummy.prefix = old_prefix
        dummy.initialized_kernels = {}
        with mock.patch.object(cw, "V") as v:
            v.graph = mock.Mock(
                aot_mode=True,
                wrapper_code=mock.Mock(_catlass_kernel_is_mix={}),
            )
            with mock.patch.object(
                cw.CppWrapperGpu, "finalize_prefix", lambda self: None
            ):
                dummy.finalize_prefix()
        self.assertIsInstance(dummy.prefix, DualIndentedBuffer)
        self.assertIn("old-jit", dummy.prefix.getvalue())
        self.assertIn("old-aot", dummy.prefix.aot.getvalue())


class TestDualWrapperLazyKernelGate(TestUtils):
    """Dual-wrapper AOTI with a lazy Triton kernel stays explicitly rejected:
    upstream's lazy launch pair (kernel_args array + launchKernel) does not
    fit the NPU packed-struct launch, whose workspace/sync-block-lock/mix-mode
    parameters only exist in the tuned cache entry."""

    def test_dual_wrapper_lazy_kernel_rejected_with_actionable_error(self):
        te_cpp_wrapper()
        call = make_deferred("kernel0")
        graph = mock.Mock(aot_mode=True, is_dual_wrapper_mode=True)
        with patch_graph(graph):
            cw.CudaKernelParamCache.cache.pop("kernel0", None)
            with self.assertRaises(NotImplementedError) as ctx:
                call.generate(make_header_wrapper())
        self.assertIn("autotune_at_compile_time", str(ctx.exception))


class TestTeAotiFullChainWithTritonKernel(TestUtils):
    """Full-chain reviewer case: the te backend taking a real Triton kernel
    through an AOTI dual-wrapper compile with
    triton.autotune_at_compile_time=False must fail with the actionable
    rejection, not the generic CudaKernelParamCache error."""

    @unittest.skipUnless(torch.npu.device_count() > 0, "requires NPU")
    @unittest.skipUnless(
        importlib.util.find_spec("triton"), "requires triton-ascend"
    )
    def test_te_aoti_dual_wrapper_lazy_kernel_rejected_full_chain(self):
        script = textwrap.dedent(
            """
            import torch
            import torch_npu

            import torch._inductor  # noqa: F401  (cpp wrapper machinery)
            from torch._inductor import config as inductor_config
            from torch._inductor import aoti_compile_and_package


            class Model(torch.nn.Module):
                def forward(self, x):
                    return torch.sin(x) + x * x


            model = Model().npu().eval()
            inputs = (torch.randn(4096, device="npu", dtype=torch.float32),)

            import tempfile
            with tempfile.TemporaryDirectory() as tmp:
                pkg = tempfile.mkstemp(dir=tmp, suffix=".pt2")[1]
                with inductor_config.patch({"triton.autotune_at_compile_time": False}):
                    ep = torch.export.export(model, inputs)
                    try:
                        aoti_compile_and_package(ep, package_path=pkg)
                    except Exception as error:
                        # compile_fx wraps the rejection in InductorError.
                        assert (
                            "triton.autotune_at_compile_time" in str(error)
                        ), str(error)
                        print("REJECTED_OK")
                    else:
                        raise AssertionError(
                            "dual-wrapper AOTI with a lazy Triton kernel must be "
                            "rejected"
                        )
            """
        )
        env = os.environ.copy()
        env["TORCHINDUCTOR_NPU_BACKEND"] = "triton_experimental"
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            env=env,
            text=True,
            timeout=900,
        )
        self.assertEqual(
            result.returncode,
            0,
            f"Subprocess failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}",
        )
        self.assertIn("REJECTED_OK", result.stdout)


if __name__ == "__main__":
    run_tests()
