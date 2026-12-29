import ast
import contextlib
import textwrap
from io import StringIO
from types import SimpleNamespace
from unittest import mock

import sympy
import torch
from torch._inductor import config, ir
from torch._inductor.codegen.common import ArgName, SizeArg
from torch._inductor.codegen.triton import TritonKernel, TritonScheduling
from torch._inductor.runtime.hints import DeviceProperties
from torch._inductor.select_algorithm import (
    AlgorithmSelectorCache,
    autotune_select_algorithm,
)
from torch._inductor.utils import run_and_get_code, run_and_get_kernels
from torch._inductor.virtualized import V
from torch._prims_common import ELEMENTWISE_TYPE_PROMOTION_KIND
from torch.testing import FileCheck
from torch.testing._internal.common_utils import run_tests

from testutils import TestUtils

import torch_npu  # noqa: F401
from torch_npu._inductor import select_algorithm as sa
from torch_npu._inductor.config import catlass as catlass_config
from torch_npu._inductor.select_algorithm import (
    NPUTemplateCompileOption,
    NPUTritonBenchmarkRequest,
    NPUTritonRuntimeRenderer,
    NPUTritonTemplate,
    _add_npu_template_compile_options_to_triton_meta,
    _add_npu_template_meta_to_inductor_meta,
    _extract_choice_debug_config,
    _format_choice_debug_label,
    _gen_npu_template_triton_imports,
    _log_autotune_error,
    _select_first_usable_choice_in_order,
    _summarize_autotune_error,
    _tiling_sort_key,
)


@contextlib.contextmanager
def patch_lowering(lowering_overrides):
    import torch._inductor.lowering as inductor_lowering

    saved = {}
    for op, (
        fn,
        broadcast,
        type_promotion_kind,
        convert_input_to_bool,
    ) in lowering_overrides.items():
        saved[op] = inductor_lowering.lowerings.get(op)
        inductor_lowering._register_lowering(
            op,
            fn,
            broadcast,
            type_promotion_kind,
            convert_input_to_bool,
            inductor_lowering.lowerings,
        )
    try:
        yield
    finally:
        for op, old in saved.items():
            if old is None:
                inductor_lowering.lowerings.pop(op, None)
            else:
                inductor_lowering.lowerings[op] = old


class _Choice:
    """Choice stand-in exposing the attributes the selection helpers read."""

    def __init__(self, name, config_info=None, hash_key=None):
        self.name = name
        self.config = config_info
        self._hash_key = hash_key if hash_key is not None else name

    def hash_key(self):
        return self._hash_key


class TestTemplateMetaHelpers(TestUtils):
    def test_template_meta_helpers(self):
        option = NPUTemplateCompileOption({"ENABLE_COMPILE_HINT": True, "BLOCK_M": 64})
        meta = {"BLOCK_M": 32}
        option.apply(meta)
        self.assertEqual(meta, {"BLOCK_M": 32, "ENABLE_COMPILE_HINT": True})

        inductor_meta = {}
        meta = {"ENABLE_COMPILE_HINT": True, "BLOCK_M": 16, "BLOCK_N": 32, "other": 1}
        _add_npu_template_meta_to_inductor_meta(inductor_meta, meta)
        self.assertEqual(inductor_meta, {"ENABLE_COMPILE_HINT": True, "BLOCK_M": 16, "BLOCK_N": 32})

        # Compile options are filtered against the allowed keys and then merged.
        triton_meta = {"npu_compile_options": {"EXISTING": 1}}
        _add_npu_template_compile_options_to_triton_meta(triton_meta, {"A": 1, "B": 2, "C": 3},
                                                         frozenset({"A", "C"}))
        self.assertEqual(triton_meta["npu_compile_options"], {"EXISTING": 1, "A": 1, "C": 3})
        triton_meta = {}
        _add_npu_template_compile_options_to_triton_meta(triton_meta, {"A": 1}, frozenset({"B"}))
        self.assertNotIn("npu_compile_options", triton_meta)

        first = _gen_npu_template_triton_imports()
        self.assertIn("torch_npu._inductor.runtime", first)
        self.assertIn("triton_heuristics", first)
        self.assertEqual(first, _gen_npu_template_triton_imports())


class TestChoiceDebugHelpers(TestUtils):
    def test_choice_debug_helpers(self):
        choice = SimpleNamespace(_sparse_mask_report_config=None, log_info="autotune-log",
                                 config={"BLOCK_M": 8})
        self.assertEqual(_extract_choice_debug_config(choice), "autotune-log")
        choice.log_info = None
        self.assertEqual(_extract_choice_debug_config(choice), {"BLOCK_M": 8})
        self.assertIsNone(_extract_choice_debug_config(SimpleNamespace(config=None)))

        choice = SimpleNamespace(name="triton_mm", config={"BLOCK_M": 32})
        self.assertEqual(_format_choice_debug_label(choice), "triton_mm config={'BLOCK_M': 32}")
        # An object without any debug config must fall back to str(choice).
        plain = object()
        label = _format_choice_debug_label(plain)
        self.assertNotIn("config=", label)
        self.assertEqual(label, str(plain))

        error = "\n".join("line%d" % index for index in range(1, 13))
        summary = _summarize_autotune_error(error, max_lines=8)
        self.assertTrue(summary.startswith("... <earlier compiler diagnostic suppressed>"))
        self.assertIn("line12", summary)
        self.assertNotIn("line3", summary)
        self.assertEqual(_summarize_autotune_error("only line"), "only line")
        self.assertEqual(_summarize_autotune_error(ValueError("")), "ValueError")
        self.assertEqual(_summarize_autotune_error("  \n\n"), "empty error")


class TestTilingSelection(TestUtils):
    def test_sort_key(self):
        self.assertEqual(_tiling_sort_key(_Choice("single", {"BLOCK_M": 32, "BLOCK_N": 64})),
                         (2048, 32, 64))
        self.assertEqual(_tiling_sort_key(_Choice("masked", {"MASK_BLOCK_M": 16, "MASK_BLOCK_N": 32,
                                                             "BLOCK_M": 64})), (512, 16, 32))
        self.assertEqual(_tiling_sort_key(_Choice("partial", {"BLOCK_M": "32"})), (32, 32, 1))
        self.assertEqual(_tiling_sort_key(_Choice("dual", {"BLOCK_M": 32, "BLOCK_N": 64,
                                                           "BLOCK_M2": 16, "BLOCK_N2": 32})),
                         (2048 + 512, 2048, 512, 32, 64, 16, 32))
        self.assertIsNone(_tiling_sort_key(_Choice("empty", None)))
        self.assertIsNone(_tiling_sort_key(_Choice("second", {"BLOCK_M2": 16})))
        self.assertIsNone(_tiling_sort_key(_Choice("scalar", 7)))

    def test_selection(self):
        measured, other = _Choice("measured"), _Choice("other")
        self.assertIs(_select_first_usable_choice_in_order([measured, other], {other: 1.0}, set()),
                      other)
        first, second = _Choice("first"), _Choice("second", hash_key="precompiled")
        self.assertIs(_select_first_usable_choice_in_order([first, second], {}, {"precompiled"}),
                      second)
        small = _Choice("small", {"BLOCK_M": 32, "BLOCK_N": 64})
        large = _Choice("large", {"BLOCK_M": 64, "BLOCK_N": 64})
        self.assertIs(_select_first_usable_choice_in_order([small, large], {}, set()), large)
        self.assertIsNone(_select_first_usable_choice_in_order([_Choice("a", None),
                                                               _Choice("b", None)], {}, set()))


class TestAutotuneLogging(TestUtils):
    def test_error_log_marks_ignored_choice(self):
        choice = SimpleNamespace(name="triton_mm", config={"BLOCK_M": 32})
        with self.assertLogs("torch._inductor", level="ERROR") as logs:
            _log_autotune_error("benchmark failed", "first\nsecond", choice, ignored=True)
        self.assertEqual(len(logs.records), 1)
        message = logs.output[0]
        self.assertIn("triton_mm config={'BLOCK_M': 32}", message)
        self.assertIn("ignoring this choice", message)
        self.assertIn("second", message)

    def test_full_diagnostic_only_logged_at_debug(self):
        choice = SimpleNamespace(name="triton_mm", config={"BLOCK_M": 32})
        with self.assertLogs("torch._inductor", level="DEBUG") as logs:
            _log_autotune_error("benchmark failed", RuntimeError("bad kernel"), choice, ignored=False)
        self.assertEqual(len(logs.records), 2)
        self.assertNotIn("ignoring this choice", logs.output[0])


class TestRuntimeRenderer(TestUtils):
    def setUp(self):
        graph = SimpleNamespace(
            get_dtype=lambda name: "graph-dtype:%s" % name,
            get_buffer=lambda name: "graph-buffer:%s" % name,
            scheduler=SimpleNamespace(get_buffer_layout=lambda name: "graph-layout:%s" % name),
        )
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(V.set_graph_handler(graph))
        self.runtime_buffer = SimpleNamespace(get_layout=lambda: "runtime-layout")
        self.renderer = NPUTritonRuntimeRenderer(
            kernel=SimpleNamespace(args=SimpleNamespace(python_argdefs=lambda: ("args", "defs"))),
            render=lambda: None,
            runtime_arg_names={"arg1": "runtime1"},
            runtime_arg_dtypes={"arg1": torch.float16},
            runtime_arg_buffers={"arg1": self.runtime_buffer},
        )

    def test_runtime_args_override_graph_lookups(self):
        with self.renderer.patch_runtime_args():
            self.assertEqual(V.graph.get_dtype("arg1"), torch.float16)
            self.assertEqual(V.graph.get_dtype("other"), "graph-dtype:other")
            self.assertIs(V.graph.get_buffer("arg1"), self.runtime_buffer)
            self.assertEqual(V.graph.scheduler.get_buffer_layout("arg1"), "runtime-layout")
            self.assertEqual(V.graph.scheduler.get_buffer_layout("other"), "graph-layout:other")
        # The graph lookups are restored when the context exits.
        self.assertEqual(V.graph.get_dtype("arg1"), "graph-dtype:arg1")
        self.assertEqual(V.graph.scheduler.get_buffer_layout("arg1"), "graph-layout:arg1")

    def test_python_argdefs_runs_under_patched_args(self):
        self.assertEqual(self.renderer.python_argdefs(), ("args", "defs"))


class TestBenchmarkRequestValidation(TestUtils):
    def test_bad_output_tensors_are_rejected(self):
        request = object.__new__(NPUTritonBenchmarkRequest)
        with self.assertRaises(ValueError):
            request.make_run_fn(out=torch.zeros(4), output_tensor=torch.zeros(4))
        with self.assertRaises(ValueError):
            request.make_run_fn()


class TestIndexDtypeDefine(TestUtils):
    def test_index_dtype_defines(self):
        template = object.__new__(NPUTritonTemplate)
        template.name = "mm_template"
        defines = StringIO()
        with mock.patch.object(TritonScheduling, "can_use_32bit_indexing", return_value=True):
            template._write_index_dtype_define(defines, sympy.Integer(64), {})
        self.assertEqual(defines.getvalue(), "INDEX_DTYPE : tl.constexpr = tl.int32\n")

        template = object.__new__(NPUTritonTemplate)
        template.name = "flex_attention_fwd"
        defines = StringIO()
        with mock.patch.object(TritonScheduling, "can_use_32bit_indexing", return_value=False):
            template._write_index_dtype_define(defines, sympy.Integer(1 << 33), {})
        self.assertEqual(defines.getvalue(), "INDEX_DTYPE : tl.constexpr = tl.int64\n")

        # A symbolic extent cannot be proven to fit in 32 bits, so it falls back
        # to 64-bit indexing instead of failing the compile.
        template = object.__new__(NPUTritonTemplate)
        template.name = "mm_template"
        defines = StringIO()
        with mock.patch.object(TritonScheduling, "can_use_32bit_indexing", return_value=False):
            index_dtype = template._write_index_dtype_define(defines, sympy.Symbol("s0"), {})
        self.assertEqual(index_dtype, "tl.int64")
        self.assertEqual(defines.getvalue(), "INDEX_DTYPE : tl.constexpr = tl.int64\n")


class TestNPUTritonTemplateHook(TestUtils):
    def _make_template(self, cls=NPUTritonTemplate):
        template = object.__new__(cls)
        template.name = "mm"
        template.manual_output_buffer = None
        template.compile_options = NPUTemplateCompileOption()
        template.grid = lambda *args: (1, 1, 1)
        template.template = object()
        template.debug = False
        template.prologue_loads_all_inputs = False
        return template

    def test_default_kernel_type(self):
        self.assertIs(NPUTritonTemplate.kernel_type, sa.NPUTritonTemplateKernel)

    def test_custom_kernel_type_and_make_kernel_render_hint_override(self):
        layout = ir.FixedLayout(torch.device("cpu"), torch.float32, [16])
        kernel = mock.MagicMock()
        kernel.__enter__.return_value = kernel
        kernel.args.input_buffers = {}
        kernel.args.output_buffers = {}
        kernel.args.sizevars = {}
        kernel.render.return_value.finalize_all.return_value = "code"
        ctor = mock.MagicMock(return_value=kernel)

        class CustomTemplate(NPUTritonTemplate):
            pass

        CustomTemplate.kernel_type = ctor
        template = self._make_template(CustomTemplate)
        graph = mock.Mock()
        graph.set_current_device.return_value = contextlib.nullcontext()
        graph.sizevars.optimization_hints.return_value = []
        module = SimpleNamespace(__file__="unused.py", key="key")
        out_node = ir.Buffer(name="final_out", layout=layout)
        with (
            V.set_graph_handler(graph),
            mock.patch.object(sa.PyCodeCache, "load", return_value=module),
            mock.patch.object(sa, "TritonCPUBenchmarkRequest"),
            mock.patch.object(sa.TensorMeta, "from_irnodes"),
            mock.patch.object(sa, "TritonTemplateCaller") as caller,
        ):
            template.generate([], layout, 1, 4, call_sizes=[32], hint_override=5)
            make_kernel_render = caller.call_args.args[3]
            make_kernel_render(out_node)
            make_kernel_render(out_node, hint_override=7)
        self.assertEqual(ctor.call_count, 3)
        self.assertEqual(ctor.call_args_list[0].kwargs["hint_override"], 5)
        self.assertEqual(ctor.call_args_list[1].kwargs["hint_override"], 5)
        self.assertEqual(ctor.call_args_list[2].kwargs["hint_override"], 7)
        self.assertIs(ctor.call_args_list[2].kwargs["output_node"], out_node)

        with mock.patch.object(sa.TritonScheduling, "can_use_32bit_indexing", return_value=True):
            factory = template.make_runtime_renderer_factory(
                input_nodes=[], runtime_args=[], layout=layout, num_stages=1, num_warps=4,
            )
            factory(out_node)
        self.assertEqual(ctor.call_count, 4)

    def test_jit_lines_merges_triton_meta_and_emits_config_args(self):
        layout = ir.FixedLayout(torch.device("cpu"), torch.float32, [16])
        kernel = object.__new__(sa.NPUTritonTemplateKernel)
        kernel._index_dtype_override = "tl.int32"
        signature = [SizeArg(f"ks{i}", sympy.Symbol(f"s{i}", positive=True)) for i in range(2)]
        kernel.args = mock.Mock()
        kernel.args.python_argdefs.return_value = (
            [ArgName(f"ks{i}") for i in range(2)], [], signature, []
        )
        kernel.use_jit = False
        kernel.output_node = ir.Buffer(name="out", layout=layout)
        kernel.meta = {"BLOCK_M": 32, "COMPILE_A": 7}
        kernel.triton_meta = {
            "custom_key": "keep",
            "npu_compile_options": {"USER_OPT": 1},
        }
        kernel.compile_option_keys = frozenset({"COMPILE_A"})
        kernel.reset_to_zero_arg_names = None
        kernel.num_stages = 1
        kernel.num_warps = 4
        with (
            V.set_graph_handler(mock.Mock()),
            sa.config.patch({"profile_bandwidth": False, "benchmark_kernel": False}),
            mock.patch.object(DeviceProperties, "create", return_value=None),
            mock.patch.object(TritonKernel, "inductor_meta_common", return_value={}),
            mock.patch("torch._inductor.codegen.triton_utils.config_of", return_value={}),
        ):
            code = kernel.jit_lines()

        self.assertEqual(kernel.triton_meta["custom_key"], "keep")
        self.assertEqual(
            kernel.triton_meta["npu_compile_options"],
            {"USER_OPT": 1, "COMPILE_A": 7},
        )
        # jit_lines() only emits the decorators, so append a placeholder function
        # body to make the snippet parseable.
        decorator = ast.parse(
            textwrap.dedent(code) + "\ndef _fn():\n    pass\n"
        ).body[0].decorator_list[0]
        kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in decorator.keywords}
        self.assertEqual(kwargs["triton_meta"]["custom_key"], "keep")
        self.assertEqual(
            kwargs["triton_meta"]["npu_compile_options"],
            {"USER_OPT": 1, "COMPILE_A": 7},
        )
        self.assertEqual(kwargs["inductor_meta"]["config_args"], kernel.meta)

    @config.patch(force_disable_caches=True)
    def test_finalized_subclass_hooks(self):
        hook_identifier = "# CUSTOM_HOOK"

        class ExtensionTritonTemplateKernel(sa.NPUTritonTemplateKernel):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self._register_extra_template_env_fns(self.custom_hook)

            def custom_hook(self) -> str:
                def hook() -> str:
                    return hook_identifier

                return self._register_hook("<CUSTOM_HOOK>", hook)

            def inductor_meta_common(self):
                return super().inductor_meta_common()

        class ExtensionTritonTemplate(NPUTritonTemplate):
            kernel_type = ExtensionTritonTemplateKernel

        # ExtensionTritonTemplate registers itself in the process-global
        # TritonTemplate.all_templates; drop the entry after the test so a
        # re-run in the same process cannot collide on the name.
        self.addCleanup(sa.TritonTemplate.all_templates.pop, "add_hook_test", None)
        add_template = ExtensionTritonTemplate(
            name="add_hook_test",
            grid=lambda *args, **kwargs: (1, 1, 1),
            source=(
                r"""
{{def_kernel("A", "B")}}
    {{custom_hook()}}
    xoffset = tl.program_id(0)
    xindex = xoffset + tl.arange(0, XBLOCK)
    xmask = tl.full([XBLOCK], True, tl.int1)
    tmp0 = tl.load(A + xindex)
    tmp1 = tl.load(B + xindex)
    tmp2 = tmp0 + tmp1
    {{store_output(("xindex",), "tmp2", mask="xmask", val_shape=("XBLOCK",))}}
    """
            ),
        )

        XBLOCK = 32
        custom_triton_meta = {"foo": "bar"}

        def add_override(a, b, alpha=None):
            layout = ir.FixedLayout(a.get_device(), a.get_dtype(), a.get_size())
            choices = []
            add_template.maybe_append_choice(
                choices,
                input_nodes=(a, b),
                layout=layout,
                num_stages=1,
                num_warps=2,
                XBLOCK=XBLOCK,
                triton_meta=custom_triton_meta,
            )
            node, _ = autotune_select_algorithm("add", choices, [a, b], layout)
            return node

        with patch_lowering(
            {
                torch.ops.aten.add.Tensor: (
                    add_override,
                    True,
                    ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT,
                    False,
                )
            }
        ):
            @torch.compile
            def add(a, b):
                return a + b

            a = torch.zeros((XBLOCK,), device="npu")
            b = torch.zeros((XBLOCK,), device="npu")
            _result, kernels = run_and_get_kernels(add, a, b)

        self.assertEqual(len(kernels), 1)
        self.assertIn(hook_identifier, kernels[0])
        FileCheck().check("triton_meta=").check(str(custom_triton_meta)).run(
            kernels[0]
        )


class TestSelectAlgorithmCompile(TestUtils):
    @config.patch(max_autotune=True, force_disable_caches=True)
    def test_max_autotune_mm_compiles_and_matches(self):
        def fn(mat1, mat2):
            return torch.mm(mat1, mat2)

        mat1 = torch.randn(128, 256, dtype=torch.float16, device="npu")
        mat2 = torch.randn(256, 128, dtype=torch.float16, device="npu")
        expected = fn(mat1, mat2)
        # Numerics alone cannot tell autotuning apart from a silent fallback:
        # observe the selection path and the candidates it was handed.
        benchmark_calls = []
        orig_make_benchmark_fn = AlgorithmSelectorCache.make_benchmark_fn

        def counting_make_benchmark_fn(cls, choices, *args, **kwargs):
            benchmark_calls.append(choices)
            return orig_make_benchmark_fn(choices, *args, **kwargs)

        with mock.patch.object(AlgorithmSelectorCache, "make_benchmark_fn",
                               classmethod(counting_make_benchmark_fn)):
            actual, _ = run_and_get_code(torch.compile(fn), mat1, mat2)

        self.assertTrue(torch.allclose(actual, expected, atol=1e-2, rtol=1e-2))
        # A silent eager fallback would match numerically but never offer choices.
        self.assertTrue(benchmark_calls, "autotune never built a benchmark")
        self.assertTrue(benchmark_calls[0], "autotune was offered no candidates")


class TestBenchmarkStrategySelection(TestUtils):
    """make_benchmark_fn() dispatches to mutually exclusive strategies."""

    def _strategy(self):
        return AlgorithmSelectorCache.make_benchmark_fn([], [], None)

    def test_default_and_profiling_strategies(self):
        self.assertEqual(self._strategy().__name__, "benchmark_in_current_process")
        with mock.patch.object(catlass_config, "catlass_bench_use_profiling", True):
            strategy = self._strategy()
        self.assertEqual(strategy.__name__, "profiling_choices_in_current_process")

    @config.patch(autotune_in_subproc=True)
    def test_autotune_in_subproc_selects_the_subprocess_strategy(self):
        self.assertEqual(self._strategy().__name__, "benchmark_in_sub_process")


if __name__ == "__main__":
    run_tests()
