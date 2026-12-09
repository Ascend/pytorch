import ast
import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch

import sympy
import torch
import torch_npu  # noqa: F401 - register the NPU device backend
from torch._inductor import config
from torch._inductor.sizevars import SizeVarAllocator
from torch._inductor.virtualized import V

from torch_npu._inductor import config as npu_config
from torch_npu._inductor.codegen import triton_combo_kernel as combo_codegen
from torch_npu._inductor.codegen.npu_combined_scheduling import NPUCombinedScheduling
from torch_npu._inductor.codegen.scheduling import NPUTritonScheduling
from torch_npu._inductor.codegen.split_tiling import SplitTiling
from torch_npu._inductor.codegen.triton import (
    IterationRangesRootNPUIndex,
    NPUIndexTritonKernel,
)
from torch_npu._inductor.codegen.triton_combo_kernel import NPUComboKernel
from torch_npu._inductor.codegen.triton_utils import get_aligned_numel, NPUKernelType
from torch_npu._inductor.runtime.triton_heuristics import SequentialComboKernelGrid


def make_axis(name, length, order=0):
    symbol = sympy.Symbol(name, integer=True)
    return SimpleNamespace(
        name=name,
        prefix=name[0],
        length=sympy.sympify(length),
        expr=symbol,
        symbol=lambda: symbol,
        sorted_order=order,
        is_reduction=name.startswith("r"),
        is_split_axis=False,
        is_tiling_axis=True,
        is_no_loop_axis=False,
    )


class TestComboKernelCodegen(unittest.TestCase):
    def test_horizontal_partition_requires_same_kernel_type(self):
        kinds = [NPUKernelType.SIMD_SIMT_MIX, NPUKernelType.SIMT_TEMPLATE,
                 NPUKernelType.SIMT_ONLY, NPUKernelType.SIMD] * 2
        nodes = [Mock(read_writes=SimpleNamespace(reads=(), writes=())) for _ in kinds]
        kernels = {node: SimpleNamespace(npu_kernel_type=kind) for node, kind in zip(nodes, kinds)}
        node_info = {node: (None, {"x": 128, "r": 1}, 128, 1) for node in nodes}
        expected = [[nodes[i], nodes[i + 4]] for i in range(4)]

        for custom_algorithm in (True, False):
            with self.subTest(custom_algorithm=custom_algorithm):
                self.assertEqual(
                    NPUComboKernel.horizontal_partition(
                        nodes, None, kernels, node_info,
                        custom_algorithm=custom_algorithm, per_subkernel_blocks=True,
                    ),
                    expected,
                )

    def test_numel_partition_regroups_large_outliers(self):
        nodes = list(range(6))
        ratio = 4 * npu_config.num_vector_core
        sizes = [ratio + 1, 2 * (ratio + 1), 1, 1, 1, 1]
        kernels = {i: SimpleNamespace(sorted_axis=[make_axis('x0', n)])
                   for i, n in enumerate(sizes)}
        groups = NPUComboKernel._partition_by_numel(nodes, kernels)
        self.assertEqual(groups, [[2, 3, 4, 5], [0, 1]])

    def test_numel_partition_includes_reduction_extent(self):
        nodes = list(range(5))
        ratio = 4 * npu_config.num_vector_core
        shapes = [(1, ratio + 1), (1, ratio + 1), (1, ratio + 1),
                  (1, 1), (1, ratio + 1)]
        kernels = {i: SimpleNamespace(sorted_axis=[make_axis('x0', x),
                                                   make_axis('r1', r, 1)])
                   for i, (x, r) in enumerate(shapes)}
        groups = NPUComboKernel._partition_by_numel(nodes, kernels)
        self.assertEqual(groups, [[3], [0, 1, 2, 4]])

    def test_numel_partition_strict_boundary(self):
        ratio = 4 * npu_config.num_vector_core
        step = ratio + 1
        for sizes, expected in [([1, ratio, ratio], [[0, 1, 2]]),
                                ([1, step, step], [[0], [1, 2]])]:
            with self.subTest(sizes=sizes):
                nodes = list(range(len(sizes)))
                kernels = {i: SimpleNamespace(sorted_axis=[make_axis('x0', n)])
                           for i, n in enumerate(sizes)}
                self.assertEqual(NPUComboKernel._partition_by_numel(nodes, kernels),
                                 expected)

    def test_numel_partition_preserves_dynamic_group(self):
        nodes = [0, 1, 2]
        kernels = {i: SimpleNamespace(sorted_axis=[make_axis('x0', n)])
                   for i, n in enumerate([1, sympy.Symbol('s0', positive=True), 1000000])}
        self.assertEqual(NPUComboKernel._partition_by_numel(nodes, kernels), [nodes])

    def test_long_axis_dispatch_checks_access_layout(self):
        for layout, expected in [('contiguous', 'x2'), ('transposed', 'x1'),
                                 ('stride2', 'x1'), ('conflicting', 'x1'),
                                 ('unknown', 'x1')]:
            with self.subTest(layout=layout):
                axes = [make_axis('x1', 2), make_axis('x2', 16)]
                for axis in axes:
                    axis.is_split_axis = True
                x1, x2 = [axis.symbol() for axis in axes]
                indexings = {'contiguous': [16*x1+x2],
                             'transposed': [x1+2*x2],
                             'stride2': [32*x1+2*x2],
                             'conflicting': [16*x1+x2, x1+2*x2],
                             'unknown': []}[layout]
                member = SimpleNamespace(split_axis=axes.copy(), sorted_axis=axes,
                                         persistent_reduction=False, no_x_dim=False,
                                         load_store_indexing=indexings, low_dims=set())
                with patch.object(combo_codegen, 'NPUIndexTritonKernel', return_value=member):
                    actual = NPUComboKernel.create_triton_kernel({}, Mock(), True)
                self.assertEqual([axis.name for axis in actual.split_axis], [expected])
                self.assertEqual([axis.name for axis in axes if axis.is_split_axis], [expected])

    def test_dynamic_split_order_is_preserved(self):
        axes = [make_axis('x1', sympy.Symbol('s0', positive=True)), make_axis('x2', 16)]
        for axis in axes:
            axis.is_split_axis = True
        member = SimpleNamespace(split_axis=axes.copy(), sorted_axis=axes,
                                 persistent_reduction=False, no_x_dim=False,
                                 load_store_indexing=[axes[1].symbol()], low_dims=set())
        with patch.object(combo_codegen, 'NPUIndexTritonKernel', return_value=member):
            actual = NPUComboKernel.create_triton_kernel({}, Mock(), True)
        self.assertEqual([axis.name for axis in actual.split_axis], ['x1'])

    def test_low_axis_alignment_boundary_and_single_axis_fallback(self):
        max_programs = npu_config.num_vector_core * npu_config.combo_kernel_max_waves
        boundary = (get_aligned_numel(torch.float32) - 1) * max_programs
        for inner, expected in ((boundary, 'x1'), (boundary + 1, 'x0')):
            axes = [make_axis('x1', 2, 0), make_axis('x0', inner, 1)]
            x1, x0 = [axis.symbol() for axis in axes]
            member = SimpleNamespace(
                split_axis=axes.copy(), sorted_axis=axes, low_dims={1},
                persistent_reduction=False, no_x_dim=False,
                get_axis_dtype=lambda axis: torch.float32,
                load_store_indexing=[inner*x1+x0],
            )
            with patch.object(combo_codegen, 'NPUIndexTritonKernel', return_value=member):
                actual = NPUComboKernel.create_triton_kernel({}, Mock(), True)
            self.assertEqual([axis.name for axis in actual.split_axis], [expected])
        axis = make_axis('x0', 16, 0)
        member = SimpleNamespace(
            split_axis=[axis], sorted_axis=[axis], low_dims={0},
            persistent_reduction=False, no_x_dim=False,
            get_axis_dtype=lambda axis: torch.float32,
            load_store_indexing=[axis.symbol()],
        )
        with patch.object(combo_codegen, 'NPUIndexTritonKernel', return_value=member):
            actual = NPUComboKernel.create_triton_kernel({}, Mock(), True)
        self.assertEqual(actual.split_axis, [axis])

    def test_regroup_fused_subkernels(self):
        def node(name, sizes, reduction=False):
            n = SimpleNamespace(
                name=name,
                _sizes=sizes,
                group=("npu", (999, 999)),
                is_reduction=lambda: reduction,
            )
            n.get_nodes = lambda: [n]
            return n
        a = node("reduce", ((7, 208), (113,)), True)
        b = node("epilogue", ((7, 208), ()))
        c = node("next_reduce", ((2,), (60,)), True)
        fused = SimpleNamespace(get_nodes=lambda: [a, b], group=a.group)
        combo = SimpleNamespace(get_subkernel_nodes=lambda: [fused, c])
        backend = SimpleNamespace(
            node_can_linear=lambda: True,
            _nolinear_triton_scheduling=SimpleNamespace(
                group_fn=lambda sizes: tuple(sympy.prod(s) for s in sizes)
            ),
            _triton_scheduling=Mock(prepare_combo_kernel=Mock(return_value=[])),
        )
        NPUCombinedScheduling.codegen_combo_kernel(backend, combo)
        self.assertEqual(fused.group, ("npu", (1456, 113)))
        self.assertEqual(c.group, ("npu", (2, 60)))
        self.assertEqual(b.group, ("npu", (1456, 1)))

    def test_lookup_removed_combo_axis(self):
        symbol = sympy.Symbol("x0", integer=True)
        root = SimpleNamespace(
            numel=sympy.Integer(16),
            prefix="x",
            nodes={},
            pid_cache={"pid": 0},
        )
        removed = SimpleNamespace(
            parent=root,
            divisor=sympy.S.One,
            length=sympy.Integer(16),
            is_sub_kernel=False,
            symbol=lambda: symbol,
        )
        root._find_removed_node = lambda divisor, length: removed
        kernel = SimpleNamespace(
            axioms_index_map={},
            range_tree_nodes_removed={symbol: removed},
            iter_vars_count=itertools.count(),
        )
        with (
            V.set_graph_handler(SimpleNamespace(sizevars=SizeVarAllocator())),
            V.set_kernel_handler(kernel),
        ):
            result = IterationRangesRootNPUIndex.lookup(root, 1, 16)
        self.assertIs(result, removed)
        self.assertTrue(result.is_sub_kernel)

    def test_independent_grid_matches_isolated_and_whole_dispatch(self):
        metadata = {"subkernel_grids": [
            [(11, "XBLOCK_0"), ("y_numel_0", "YBLOCK_0")],
            [(9, "ZBLOCK_1")],
            [],
        ]}
        for selector, expected in [(-1, 19), (0, 15), (1, 3), (2, 1)]:
            grid = SequentialComboKernelGrid(inductor_meta={"combo_grid_meta": metadata})
            grid.generate({"NPU_SUBKERNEL": selector, "XBLOCK_0": 4,
                           "YBLOCK_0": 3, "ZBLOCK_1": 4})
            self.assertEqual(grid.eval_slow({"y_numel_0": 14}), (expected, 1, 1))

    def test_y_axis_grid_is_one_dimensional(self):
        grid = SequentialComboKernelGrid(
            inductor_meta={
                "combo_grid_meta": {
                    "split_numels": [15360, 15360, 1],
                    "no_split": [False, False, True],
                    "split_block": "Y0BLOCK",
                }
            }
        )
        grid.generate({"Y0BLOCK": 256})
        self.assertEqual((grid.x_grid, grid.y_grid, grid.z_grid), (121, 1, 1))

    def test_dynamic_grid_uses_axis_argument(self):
        grid = SequentialComboKernelGrid(
            inductor_meta={
                "combo_grid_meta": {
                    "split_numels": ["y0_numel_0", "y0_numel_1"],
                    "no_split": [False, False],
                    "split_block": "Y0BLOCK",
                }
            }
        )
        grid.generate({})
        for size in (31, 257):
            result = eval(
                grid.x_grid,
                {},
                {
                    "y0_numel_0": size,
                    "y0_numel_1": size + 1,
                    "Y0BLOCK": 32,
                },
            )
            self.assertEqual(result, (size + 31) // 32 + (size + 32) // 32)
        self.assertEqual((grid.y_grid, grid.z_grid), (1, 1))

    def test_dynamic_benchmark_arguments_match_normal_call(self):
        s0, s1 = sympy.symbols("s0 s1", integer=True, positive=True)
        sizevars = SizeVarAllocator()
        sizevars.shape_env.var_to_val.update({s0: 31, s1: 257})
        combo = object.__new__(NPUComboKernel)
        combo.dynamic_shape_args = []
        combo.sub_kernels = [
            SimpleNamespace(sorted_axis=[make_axis("x0", s0), make_axis("y1", 16)]),
            SimpleNamespace(sorted_axis=[make_axis("x0", s1), make_axis("y1", 2 * s1 + 1)]),
        ]
        argdefs, signature, call_args, arg_types = [], [], [], []
        with V.set_graph_handler(SimpleNamespace(sizevars=sizevars)):
            combo.add_numel_to_args(argdefs, signature)
            combo.add_numel_to_call_args("combo", call_args, arg_types)
            benchmark_args = combo.kernel_benchmark_extra_args()
        self.assertEqual(
            [arg.name for arg in argdefs],
            ["x0_numel_0", "x0_numel_1", "y1_numel_1"],
        )
        self.assertEqual([arg.expr for arg in signature], call_args)
        self.assertEqual(call_args, [s0, s1, 2 * s1 + 1])
        self.assertEqual(benchmark_args, ["31", "257", "515"])
        self.assertEqual(len(benchmark_args), len(argdefs))

    def test_member_preserves_constexpr_abi(self):
        combo = object.__new__(NPUComboKernel)
        combo.sub_kernels = [SimpleNamespace(helper_functions=[])]
        combo.block_args = ["XBLOCK_0"]
        combo.dynamic_shape_args = []
        meta = {"combo_grid_meta": {"subkernel_grids": [[(64, "XBLOCK_0")]]}, "mutated_arg_names": []}
        argdefs = [combo_codegen.ArgName("ptr"), combo_codegen.ArgName("XBLOCK_0"),
                   combo_codegen.ArgName("XBLOCK_SUB_0", is_constexpr=True)]
        for explicit_constexpr in (False, True):
            signature = {"ptr": "*fp32", "XBLOCK_0": "i32"}
            if explicit_constexpr:
                signature["XBLOCK_SUB_0"] = "constexpr"
            with self.subTest(explicit_constexpr=explicit_constexpr), patch.object(
                combo_codegen, "config_of", return_value={}
            ) as descriptor:
                source, positions = combo.local_kernel_source(
                    0, "tl.load(ptr + tl.arange(0, XBLOCK_SUB_0))", argdefs, list(signature),
                    {"signature": signature, "constants": {}}, meta,
                )
                descriptor.assert_called_once_with(list(signature))
                tree = ast.parse(source)
                fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef))
                self.assertEqual(ast.unparse(fn.args.args[-1].annotation), "tl.constexpr")
                local_meta = ast.literal_eval(tree.body[-1].value.args[1])
                self.assertEqual("XBLOCK_SUB" in local_meta["signature"], explicit_constexpr)
                self.assertEqual(positions, (0,))

    def test_static_members_have_no_benchmark_numel_arguments(self):
        combo = object.__new__(NPUComboKernel)
        combo.dynamic_shape_args = []
        combo.sub_kernels = [SimpleNamespace(sorted_axis=[make_axis("x0", 128)])]
        argdefs, signature = [], []
        with V.set_graph_handler(SimpleNamespace(sizevars=SizeVarAllocator())):
            combo.add_numel_to_args(argdefs, signature)
            self.assertEqual(combo.kernel_benchmark_extra_args(), [])
        self.assertEqual(argdefs, [])
        self.assertEqual(signature, [])

    def test_unified_simt_members_use_exact_static_blocks(self):
        x, r = make_axis("x0", 3), make_axis("r1", 229)
        x.is_no_loop_axis = True
        for per_subkernel in (False, True):
            with self.subTest(per_subkernel=per_subkernel):
                combo = NPUComboKernel(per_subkernel_blocks=per_subkernel)
                member = SimpleNamespace(
                    sorted_axis=[x, r],
                    split_axis=[],
                    tiling_axis=[x, r],
                    persistent_reduction=True,
                    is_unified_simt_kernel=lambda: True,
                )
                code = combo_codegen.IndentedBuffer()
                with V.set_graph_handler(SimpleNamespace(sizevars=SizeVarAllocator())):
                    combo.codegen_static_numels_sub_kernel(code, member, 0)
                self.assertIn("X0BLOCK_SUB: tl.constexpr = 3\n", code.getvalue())
                self.assertIn("R1BLOCK_SUB: tl.constexpr = 229\n", code.getvalue())

    def test_combo_disables_grouped_rewrite_without_changing_global_config(self):
        selector = object.__new__(SplitTiling)
        selector.kernel = SimpleNamespace(
            allow_grouped_autotune=False,
            grouped_autotune_meta=object(),
        )
        selector._is_grouped_template_enabled = Mock(return_value=True)
        grouped_meta = object()
        selector._build_grouped_meta = Mock(return_value=grouped_meta)
        with patch.object(npu_config, "enable_symbolic_shape_group_autotune", True):
            selector.apply_grouped_rewrite_if_needed()
            self.assertIsNone(selector.kernel.grouped_autotune_meta)
            selector._is_grouped_template_enabled.assert_not_called()
            selector._build_grouped_meta.assert_not_called()
            self.assertTrue(npu_config.enable_symbolic_shape_group_autotune)
            # The next ordinary kernel must still take the global grouped path.
            selector.kernel = SimpleNamespace(allow_grouped_autotune=True)
            selector.apply_grouped_rewrite_if_needed()
            self.assertIs(selector.kernel.grouped_autotune_meta, grouped_meta)
            selector._build_grouped_meta.assert_called_once_with()

    def test_combo_disables_grouped_split_early_stop(self):
        size = sympy.Symbol("s0", integer=True, positive=True)
        sizevars = SizeVarAllocator()
        sizevars.shape_env.var_to_val[size] = 2
        def selected_axes(allow_grouped):
            axes = [make_axis("y0", size, 0), make_axis("x1", 64, 1), make_axis("r2", 64, 2)]
            selector = object.__new__(SplitTiling)
            selector.kernel = SimpleNamespace(
                allow_grouped_autotune=allow_grouped,
                sorted_axis=axes,
                split_axis=[],
                low_dims={1},
            )
            selector.select_split_axis()
            return [axis.name for axis in selector.kernel.split_axis]
        with (
            V.set_graph_handler(SimpleNamespace(sizevars=sizevars)),
            patch.object(npu_config, "num_vector_core", 48),
            patch.object(npu_config, "enable_symbolic_shape_group_autotune", True),
        ):
            self.assertEqual(selected_axes(True), ["y0"])
            self.assertEqual(selected_axes(False), ["y0", "x1"])
            self.assertTrue(npu_config.enable_symbolic_shape_group_autotune)
            with patch.object(npu_config, "enable_symbolic_shape_group_autotune", False):
                self.assertEqual(selected_axes(True), ["y0", "x1"])

    def test_combo_metadata_keeps_only_its_actual_runtime_blocks(self):
        # An old member plan must never re-enable grouping or add stale blocks
        # to the Combo launch ABI. This also covers non-first-member mutations.
        metadata = {
            "kernel_name": "combo_test",
            "group_enabled": True,
            "group_template": "pointwise",
            "group_workload": "elementwise",
            "primary_group_axis": "x0",
            "static_split_axes": ("y0",),
            "secondary_runtime_symbolic_axes": ("x0",),
            "group_features": ({"name": "pointwise"},),
            "runtime_block_arg_names": ("Y0BLOCK", "X0BLOCK"),
            "mutated_arg_names": [],
        }
        member = object.__new__(NPUIndexTritonKernel)
        member.create_inductor_meta = lambda: metadata
        other_member = object.__new__(NPUIndexTritonKernel)
        shared_args = SimpleNamespace(
            input_buffers={"buf1": "in_ptr1"}, inplace_buffers={}, output_buffers={}
        )
        member.args = other_member.args = shared_args
        member.mutations = set()
        other_member.mutations = {"buf1"}
        combo = object.__new__(NPUComboKernel)
        combo.per_subkernel_blocks = False
        combo.sub_kernels = [member, other_member]
        combo.block_args = ["Y0BLOCK"]
        combo.dispatch_class = NPUComboKernel.SIMDDispatch
        combo.num_warps = 8
        combo.min_x_blocks_sub_kernel = Mock()
        combo.combo_grid_meta = Mock(return_value={"num_kernels": 2})
        combo.autotune_subkernel_meta = Mock(return_value=[])
        graph = SimpleNamespace(get_current_device_or_throw=lambda: torch.device("npu"))
        with (
            V.set_graph_handler(graph),
            patch.object(combo_codegen.DeviceProperties, "create", return_value=None),
            patch.object(combo_codegen, "config_of", return_value={}),
            patch.object(NPUIndexTritonKernel, "index_dtype", new_callable=PropertyMock,
                         return_value="tl.int32"),
        ):
            combo.jit_line("foreach", {"y0": 128}, member, [], [])
        self.assertFalse(metadata["group_enabled"])
        self.assertIsNone(metadata["group_template"])
        self.assertIsNone(metadata["primary_group_axis"])
        self.assertEqual(metadata["group_features"], ())
        self.assertEqual(metadata["runtime_block_arg_names"], ("Y0BLOCK",))
        self.assertEqual(metadata["mutated_arg_names"], ["in_ptr1"])


@unittest.skipUnless(torch.npu.is_available(), "NPU is required")
class TestComboKernelNPU(unittest.TestCase):
    def tearDown(self):
        torch._dynamo.reset()
        super().tearDown()

    def test_combo_fallback_only_splits_failed_partition(self):
        from torch._inductor.utils import run_and_get_code

        def model(xs):
            torch._foreach_mul_(xs, 2.0)
            return xs

        check_ttir = NPUTritonScheduling.make_ttir_for_check
        normal_calls = []
        for fail_second in (False, True):
            partition_sizes = []

            def check(backend, src):
                if isinstance(V.kernel, NPUComboKernel):
                    partition_sizes.append(len(V.kernel.sub_kernels))
                    if fail_second and len(partition_sizes) == 2:
                        raise RuntimeError("injected TTIR failure in second combo partition")
                return check_ttir(backend, src)

            torch._dynamo.reset()
            inputs = [torch.full((n,), 3.0, device="npu") for n in (64, 64, 64, 65536, 65536)]
            expected = model([x.clone() for x in inputs])
            with (
                config.patch(combo_kernels=True, force_disable_caches=True),
                # Exercise partition-local fallback independently of the tiling heuristic.
                patch.object(NPUComboKernel, "horizontal_partition",
                             side_effect=lambda nodes, **kwargs: [nodes[:3], nodes[3:]]),
                patch.object(NPUTritonScheduling, "make_ttir_for_check", check),
            ):
                result, wrappers = run_and_get_code(torch.compile(model, fullgraph=True), inputs)
            self.assertEqual(partition_sizes, [3, 2])
            for actual, mutated, ref in zip(result, inputs, expected):
                torch.testing.assert_close(actual, ref)
                torch.testing.assert_close(mutated, ref)
            calls = [line.strip() for code in wrappers for line in code.splitlines() if ".run(" in line]
            if fail_second:
                self.assertEqual(len(calls), 3)
                self.assertEqual(calls[0], normal_calls[0])
            else:
                self.assertEqual(len(calls), 2)
                normal_calls = calls

    def test_matching_foreach_members_share_compilation_and_timings(self):
        from torch._inductor.async_compile import AsyncCompile
        from torch._inductor.utils import fresh_cache
        from torch_npu._inductor.runtime.combo_subkernel_autotune import (
            LocalAutotuner, NPUComboSubkernelAutotuner,
        )

        observed = []
        wait = AsyncCompile.wait
        measure = LocalAutotuner.measure
        compiled_before_wait = {}

        def observe_wait(compiler, scope):
            wait(compiler, scope)
            for kernel in scope.values():
                if isinstance(kernel, NPUComboSubkernelAutotuner) and kernel._use_local_trials():
                    for tuner in kernel._local_modules():
                        compiled_before_wait[tuner] = set(tuner.variants)

        def observe(tuner, *args, **kwargs):
            self.assertTrue(compiled_before_wait.get(tuner))
            with patch.object(tuner, "_precompile_config", wraps=tuner._precompile_config) as compile_one:
                result = measure(tuner, *args, **kwargs)
            compile_one.assert_not_called()
            observed.append((tuner, len(tuner.variants),
                             sum(len(pre) for pre, _ in tuner.timings.values()),
                             sum(len(bench) for _, bench in tuner.timings.values())))
            return result

        def add(xs, ys):
            return torch._foreach_add(xs, ys)

        xs, ys = ([torch.randn(10, 10, device="npu") for _ in range(2)] for _ in range(2))
        with (
            fresh_cache(),
            patch.object(AsyncCompile, "wait", observe_wait),
            patch.object(LocalAutotuner, "measure", observe),
        ):
            actual = torch.compile(add, fullgraph=True)(xs, ys)
        torch.testing.assert_close(actual, add(xs, ys))
        self.assertTrue(observed)
        # For each common compile option the second member reuses both
        # stages of timing and all compiled variants of the first member.
        self.assertEqual(observed[::2], observed[1::2])
        self.assertGreater(observed[-1][3], 0)

    def test_explicit_foreach_without_automatic_combos(self):
        from torch._inductor.utils import run_and_get_code

        def fn(xs, ys):
            torch._foreach_mul_(xs, 2.0)
            torch._foreach_add_(xs, ys)
            return xs

        xs = [torch.randn(n, device="npu") for n in (1024, 4096)]
        ys = [torch.randn_like(x) for x in xs]
        expected = fn([x.clone() for x in xs], ys)
        self.assertTrue(npu_config.combo_kernel_per_subkernel_blocks)
        for per_subkernel in (False, True):
            with (
                self.subTest(per_subkernel=per_subkernel),
                config.patch(combo_kernels=False),
                patch.object(npu_config, "combo_kernel_per_subkernel_blocks", per_subkernel),
            ):
                inputs = [x.clone() for x in xs]
                actual, sources = run_and_get_code(torch.compile(fn, fullgraph=True), inputs, ys)
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(inputs, expected)
                source = "\n".join(sources)
                self.assertIn("'num_kernels': 2", source)
                self.assertIn("'combo_subkernel_meta'", source)
                self.assertIn(f"'npu_combo_per_subkernel': {per_subkernel}", source)
                self.assertEqual(source.count(".run("), 1)

    @unittest.skipUnless(npu_config.is_ascend950, "requires Ascend950")
    def test_independent_blocks_optimize_mixed_size_reduction_masks(self):
        from torch._inductor.utils import run_and_get_code

        def fn(a, b, c, d):
            return (
                (a.float().unsqueeze(-1) * b.float().unsqueeze(0)).sum(dim=1),
                (c.float().unsqueeze(-1) * d.float().unsqueeze(0)).sum(dim=1),
            )

        rng = torch.Generator().manual_seed(0)
        cpu_inputs = tuple(
            torch.randn(shape, generator=rng, dtype=torch.float16)
            for shape in ((41, 256), (256, 64), (67, 256), (256, 64))
        )
        inputs = tuple(value.npu() for value in cpu_inputs)
        expected = fn(*cpu_inputs)
        for independent in (True, False):
            with (
                self.subTest(independent=independent),
                config.patch(
                    combo_kernels=True,
                    benchmark_combo_kernel=False,
                    combo_kernel_allow_mixed_sizes=2,
                    max_autotune=True,
                    force_disable_caches=True,
                    cpp_wrapper=False,
                    compile_threads=1,
                ),
                patch.object(npu_config, "combo_kernel_per_subkernel_blocks", independent),
            ):
                actual, sources = run_and_get_code(torch.compile(fn, fullgraph=True), *inputs)
                torch.testing.assert_close(
                    tuple(value.cpu() for value in actual), expected, atol=1e-4, rtol=1e-5
                )
                source = "\n".join(sources)
                self.assertIn("'num_kernels': 2", source)
                self.assertIn(f"'npu_combo_per_subkernel': {independent}", source)
                self.assertIn("tl.sum(", source)
                self.assertRegex(source, r"tl.store\([^\n]*_mask")
                if independent:
                    self.assertNotIn("tl.where(", source)
                else:
                    self.assertIn("tl.where(", source)

    @unittest.skipUnless(npu_config.is_ascend950, "requires Ascend950")
    def test_reduction_cat_runtime_blocks(self):
        aten = torch.ops.aten

        def fn(x, y, pad):
            a = aten.reshape.default(aten.mean.dim(x, [2]), [199, 640])
            b = aten.reshape.default(aten.mean.dim(y, [2]), [199, 640])
            # Five inputs select ConcatKernel and preserve the strided cat writes.
            return a, b, aten.cat.default([pad, a, b, pad, pad], 1)

        generator = torch.Generator().manual_seed(0)
        inputs = tuple(
            torch.randn(shape, dtype=torch.float16, generator=generator).to("npu")
            for shape in ((199, 10, 6, 64), (199, 10, 10, 64), (199, 640))
        )
        expected = fn(*inputs)
        with config.patch(
            combo_kernels=True,
            max_autotune=True,
            cpp_wrapper=False,
            compile_threads=1,
            force_disable_caches=True,
        ):
            actual = torch.compile(fn, fullgraph=True, dynamic=False)(*inputs)
        torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-3)

    def test_dynamic_combo_ignores_global_grouped_autotune(self):
        torch.npu.set_device(0)
        torch._dynamo.reset()
        members = []
        combo_metadata = []
        create_member = NPUComboKernel.create_triton_kernel
        generate_jit = NPUComboKernel.jit_line
        def observe_member(*args, **kwargs):
            member = create_member(*args, **kwargs)
            members.append(member)
            return member
        def observe_jit(combo, *args, **kwargs):
            source = generate_jit(combo, *args, **kwargs)
            for line in source.splitlines():
                if line.strip().startswith("inductor_meta="):
                    expression = ast.parse(
                        line.strip().split("=", 1)[1].rstrip(","), mode="eval"
                    ).body
                    # Other fields contain torch.dtype expressions. Inspect
                    # only the literal fields required by the Combo contract.
                    self.assertIsInstance(expression, ast.Dict)
                    combo_metadata.append({
                        key.value: ast.literal_eval(value)
                        for key, value in zip(expression.keys, expression.values)
                        if isinstance(key, ast.Constant)
                        and key.value in ("group_enabled", "combo_grid_meta")
                    })
            return source
        def fn(a, b):
            return a.sin(), b.cos()
        with (
            patch.object(npu_config, "enable_symbolic_shape_group_autotune", True),
            config.patch(combo_kernels=True, benchmark_combo_kernel=False,
                         force_disable_caches=True,
                         combo_kernel_allow_mixed_sizes=2,
                         combo_kernel_foreach_dynamic_shapes=True),
            patch.object(NPUComboKernel, "create_triton_kernel", side_effect=observe_member),
            patch.object(NPUComboKernel, "jit_line", observe_jit),
        ):
            compiled = torch.compile(fn, fullgraph=True, dynamic=True)
            for rows in (31, 257):
                inputs = (torch.rand(rows, device="npu"), torch.rand(rows + 7, device="npu"))
                actual = compiled(*inputs)
                torch.npu.synchronize()
                torch.testing.assert_close(actual, fn(*inputs))
            self.assertTrue(npu_config.enable_symbolic_shape_group_autotune)
        self.assertTrue(members)
        self.assertTrue(all(not member.allow_grouped_autotune for member in members))
        self.assertTrue(all(member.grouped_autotune_meta is None for member in members))
        self.assertTrue(combo_metadata)
        self.assertTrue(all(not meta["group_enabled"] for meta in combo_metadata))
        self.assertTrue(any(meta["combo_grid_meta"]["num_kernels"] > 1 for meta in combo_metadata))


if __name__ == "__main__":
    unittest.main()
