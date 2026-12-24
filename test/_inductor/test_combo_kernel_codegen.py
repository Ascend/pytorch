import ast
import itertools
import re
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch

import sympy
import torch
import torch_npu  # noqa: F401 - register the NPU device backend
from torch._inductor import config, metrics
from torch._inductor.codegen.simd_kernel_features import SIMDKernelFeatures
from torch._inductor.sizevars import SizeVarAllocator
from torch._inductor.utils import IndentedBuffer
from torch._inductor.virtualized import V

from torch_npu._inductor import config as npu_config
from torch_npu._inductor.codegen import triton_combo_kernel as combo_codegen
from torch_npu._inductor.codegen.codegen_contracts import CoordinatePlan
from torch_npu._inductor.codegen.scheduling import NPUTritonScheduling, UnsupportedLinearSchedule
from torch_npu._inductor.codegen.split_tiling import SplitTiling
from torch_npu._inductor.codegen.triton import (
    NPUIterationRangesRoot,
    NPULinearTritonKernel,
)
from torch_npu._inductor.codegen.triton_combo_kernel import NPUComboKernel
from torch_npu._inductor.runtime.combo_grid import SequentialComboDispatch, SequentialComboKernelGrid
from torch_npu._inductor.runtime.triton_heuristics import _use_fasta_autotune
from version_mark import runIfVersion


def member_with_axes(*axes):
    entries = [SimpleNamespace(name=name, length=sympy.sympify(extent)) for name, extent in axes]
    return SimpleNamespace(ordered_entries=lambda: entries)


class TestComboKernelCodegen(unittest.TestCase):
    def test_shared_dispatch_axis_is_selected_before_building_roots(self):
        sizes = tuple(map(sympy.Integer, (2, 380928)))
        coordinate = CoordinatePlan("identity", (sizes, ()), ())
        sizevars = SizeVarAllocator()
        roots = SplitTiling.build_roots(coordinate, sizevars)
        x, y = (root.index for root in roots)
        for index, expected in ((380928 * x + y, 1), (2 * x + 2 * y, 0)):
            with self.subTest(index=index):
                def select(shared):
                    selection = SplitTiling.select_axes(
                        coordinate, [index], [x, y], sizevars, vector_core_count=56,
                        contiguous_reduction=False, shared_combo=shared,
                    )
                    execution = SplitTiling.build_execution(roots, selection)
                    return [i for i, root in enumerate(execution.roots) if root.grid_dim is not None]

                self.assertEqual(select(False), [0, 1])
                self.assertEqual(select(True), [expected])

    def test_numel_partition_regroups_large_outliers(self):
        nodes = list(range(6))
        sizes = [3055616, 6111232, 11936, 11936, 11936, 11936]
        kernels = {
            i: member_with_axes(("x0", size))
            for i, size in enumerate(sizes)
        }
        with patch.object(npu_config, "_get_core_nums", return_value=(None, 1, 56)):
            groups = NPUComboKernel._partition_by_numel(nodes, kernels)
        self.assertEqual(groups, [[2, 3, 4, 5], [0, 1]])

    def test_numel_partition_includes_reduction_extent(self):
        nodes = list(range(5))
        shapes = [(256, 1025), (35, 128), (256, 1025), (7, 128), (256, 1025)]
        kernels = {
            i: member_with_axes(("x0", x), ("r0_1", r))
            for i, (x, r) in enumerate(shapes)
        }
        with patch.object(npu_config, "_get_core_nums", return_value=(None, 1, 56)):
            groups = NPUComboKernel._partition_by_numel(nodes, kernels)
        self.assertEqual(groups, [[3], [0, 1, 2, 4]])

    def test_numel_partition_boundaries_and_recursive_outliers(self):
        cases = (
            ([1, 224, 224], [[0, 1, 2]]),
            ([1, 225, 225], [[0], [1, 2]]),
            ([1, 1000, 1000000, 1000000000, 1000000000], [[0], [1], [2], [3, 4]]),
        )
        with patch.object(npu_config, "_get_core_nums", return_value=(None, 1, 56)):
            for sizes, expected in cases:
                with self.subTest(sizes=sizes):
                    nodes = list(range(len(sizes)))
                    kernels = {
                        i: member_with_axes(("x0", size))
                        for i, size in enumerate(sizes)
                    }
                    self.assertEqual(NPUComboKernel._partition_by_numel(nodes, kernels), expected)

    def test_numel_partition_preserves_dynamic_groups(self):
        nodes = [0, 1, 2]
        sizes = [1, sympy.Symbol("s0", positive=True), 1000000]
        kernels = {
            i: member_with_axes(("x0", size))
            for i, size in enumerate(sizes)
        }
        self.assertEqual(NPUComboKernel._partition_by_numel(nodes, kernels), [nodes])

    def test_sync_removed_outputs_updates_combo_and_subkernels(self):
        combo = object.__new__(NPUComboKernel)
        combo.args = SimpleNamespace(
            output_buffers={"output": object()},
            inplace_buffers={"inplace": object()},
            is_removed=lambda name: name in {"output", "inplace"},
        )
        combo.removed_buffers = set()
        combo.sub_kernels = [SimpleNamespace(removed_buffers=set())]

        combo._sync_removed_outputs()

        expected = {"output", "inplace"}
        self.assertEqual(combo.removed_buffers, expected)
        self.assertEqual(combo.sub_kernels[0].removed_buffers, expected)

    def test_attached_kernel_keeps_bound_entry_ids_and_shares_arguments(self):
        member = SimpleNamespace(iter_vars_count=itertools.count(), range_tree_nodes={}, cse=SimpleNamespace())
        tree = NPUIterationRangesRoot(
            "xindex", sympy.Integer(16), "x", 0, member, is_loop=False,
            tensor_dim=0, grid_dim=0, has_zdim=False,
        )
        with (
            V.set_graph_handler(SimpleNamespace(sizevars=SizeVarAllocator())),
            V.set_kernel_handler(member),
            patch.object(metrics, "generated_kernel_count", 1),
        ):
            full = tree.full_range()
            combo = NPUComboKernel(NPULinearTritonKernel)
            combo.create_sub_kernel(member)
            part = tree.lookup(1, 4)
            self.assertIsNot(full, part)
            self.assertIs(member.range_tree_nodes[full.symbol()], full)
            self.assertIs(member.range_tree_nodes[part.symbol()], part)
            self.assertIs(member.args, combo.args)
            self.assertIs(member.helper_functions, combo.helper_functions)
            self.assertEqual(metrics.generated_kernel_count, 1)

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

    def test_planned_host_grid_matches_device_pid_ownership(self):
        grids = [[("rows", "YBLOCK_0"), (7, "XBLOCK_0")], [], [(17, "XBLOCK_2")]]
        meta = {"combo_grid_meta": {"subkernel_grids": grids}}
        kernel = SimpleNamespace(inductor_meta=meta)
        code = IndentedBuffer()
        member_bodies = []
        for num, axes in enumerate(grids):
            body = IndentedBuffer()
            SequentialComboDispatch.codegen_local_pids(body, axes)
            dims = [str(num), *(f"combo_pid_{dim}" for dim in range(len(axes)))]
            body.writeline(f"return ({', '.join(dims)},)")
            member_bodies.append(body.getvalue())
            code.writeline(f"def member_{num}(pid_offset, rows, YBLOCK_0, XBLOCK_0, XBLOCK_2):")
            with code.indent():
                code.splice(body)
        code.writeline("def owner(pid, rows, YBLOCK_0, XBLOCK_0, XBLOCK_2):")
        with code.indent():
            for num, body in enumerate(member_bodies):
                SequentialComboDispatch.codegen_pid_range(kernel, num, code)
                with code.indent():
                    code.splice(body)
        namespace = {}
        exec(code.getvalue(), namespace)
        grid = SequentialComboKernelGrid(inductor_meta=meta)
        blocks = {"YBLOCK_0": 4, "XBLOCK_0": 3, "XBLOCK_2": 8}
        for rows in (0, 1, 11):
            branches = [
                [(0, y, x) for x in range(3) for y in range((rows + 3) // 4)],
                [(1,)], [(2, x) for x in range(3)],
            ]
            launches = [(grid, "owner", list(itertools.chain.from_iterable(branches)))]
            for num, axes in enumerate(grids):
                member_grid = SequentialComboKernelGrid(inductor_meta={"combo_grid_meta": {"subkernel_grids": [axes]}})
                launches.append((member_grid, f"member_{num}", branches[num]))
            for launch, name, expected in launches:
                launch.generate(blocks)
                count = eval(str(launch.x_grid), {}, {"rows": rows})
                owners = [namespace[name](pid, rows, **blocks) for pid in range(count)]
                self.assertEqual(owners, expected)
                self.assertEqual((launch.y_grid, launch.z_grid), (1, 1))

    def test_fasta_keeps_combo_tile_selection(self):
        with patch.object(npu_config, "fasta_autotune", True):
            self.assertTrue(_use_fasta_autotune({}))
            self.assertFalse(_use_fasta_autotune({"combo_subkernel_meta": [{"axis_names": ["x0"]}]}))

    def test_combo_program_count_fits_at_int32_boundary(self):
        grid = SequentialComboKernelGrid(inductor_meta={
            "combo_grid_meta": {"subkernel_grids": [[("rows", "block")]]},
        })
        grid.generate({})
        rows = torch.tensor(2**31 - 1, dtype=torch.int32)
        count = eval(grid.x_grid, {}, {"rows": rows, "block": 32})
        self.assertEqual(count.item(), 2**26)

    def test_dynamic_benchmark_arguments_match_normal_call(self):
        s0, s1 = sympy.symbols("s0 s1", integer=True, positive=True)
        sizevars = SizeVarAllocator()
        sizevars.shape_env.var_to_val.update({s0: 31, s1: 257})
        combo = object.__new__(NPUComboKernel)
        combo.dynamic_shape_args = []
        combo.sub_kernels = [
            member_with_axes(("x0", s0), ("y1", 16)),
            member_with_axes(("x0", s1), ("y1", 2 * s1 + 1)),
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
        combo.triton_kernel_cls = Mock()
        combo.triton_kernel_cls.gen_common_triton_imports.return_value = ""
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
        combo.sub_kernels = [member_with_axes(("x0", 128))]
        argdefs, signature = [], []
        with V.set_graph_handler(SimpleNamespace(sizevars=SizeVarAllocator())):
            combo.add_numel_to_args(argdefs, signature)
            self.assertEqual(combo.kernel_benchmark_extra_args(), [])
        self.assertEqual(argdefs, [])
        self.assertEqual(signature, [])

    def test_combo_disables_grouping_before_split_selection(self):
        rows, cols = sympy.symbols("s0 s1", integer=True, positive=True)
        sizevars = SizeVarAllocator()
        sizevars.shape_env.backed_var_to_val.update({rows: 2, cols: 7})
        coordinate = CoordinatePlan("identity", ((rows, cols), ()), ())
        roots = SplitTiling.build_roots(coordinate, sizevars)
        with (
            V.set_graph_handler(SimpleNamespace(sizevars=sizevars)),
            patch.object(npu_config, "_get_core_nums", return_value=(None, 1, 56)),
            patch.object(npu_config, "enable_symbolic_shape_group_autotune", True),
        ):
            features = SIMDKernelFeatures([], rows * cols)
            for allow_grouped, grid_dims in ((True, (0, None)), (False, (0, 1)), (True, (0, None))):
                execution, _ = SplitTiling.execution_for_schedule(
                    coordinate, roots, features, False, allow_grouped_autotune=allow_grouped,
                )
                self.assertEqual(tuple(root.grid_dim for root in execution.roots), grid_dims)
                self.assertTrue(npu_config.enable_symbolic_shape_group_autotune)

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
            "runtime_grid_axes": (("Y0BLOCK", 0), ("X0BLOCK", 1)),
            "mutated_arg_names": [],
        }
        member = object.__new__(NPULinearTritonKernel)
        member.create_inductor_meta = lambda: metadata
        other_member = object.__new__(NPULinearTritonKernel)
        # object.__new__ bypasses SIMDKernel.__init__, so these stand-ins lack
        # the instance attributes jit_line now reads directly (persistent_reduction
        # and range_trees). Both are pointwise members here, so mark them
        # non-persistent with an empty range_trees.
        member.persistent_reduction = other_member.persistent_reduction = False
        member.range_trees = other_member.range_trees = []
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
        combo.dispatch_class = SequentialComboDispatch
        combo.num_warps = 8
        combo.combo_grid_meta = Mock(return_value={"num_kernels": 2})
        combo.autotune_subkernel_meta = Mock(return_value=[])
        graph = SimpleNamespace(
            get_current_device_or_throw=lambda: torch.device("npu"),
            is_inference=True,
            is_backward=False,
        )
        with (
            V.set_graph_handler(graph),
            patch.object(combo_codegen.DeviceProperties, "create", return_value=None),
            patch.object(combo_codegen, "config_of", return_value={}),
            patch.object(NPULinearTritonKernel, "index_dtype", new_callable=PropertyMock,
                         return_value="tl.int32"),
        ):
            combo.jit_line("foreach", {"y0": 128}, member, [], [])
        self.assertFalse(metadata["group_enabled"])
        self.assertIsNone(metadata["group_template"])
        self.assertIsNone(metadata["primary_group_axis"])
        self.assertEqual(metadata["group_features"], ())
        self.assertNotIn("runtime_grid_axes", metadata)
        self.assertEqual(metadata["runtime_block_arg_names"], ("Y0BLOCK",))
        self.assertEqual(metadata["mutated_arg_names"], ["in_ptr1"])


@unittest.skipUnless(torch.npu.is_available(), "NPU is required")
class TestComboKernelNPU(unittest.TestCase):
    def tearDown(self):
        torch._dynamo.reset()
        super().tearDown()

    @runIfVersion(max="2.13")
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
                        raise UnsupportedLinearSchedule("injected TTIR rejection in second combo partition")
                return check_ttir(backend, src)

            torch._dynamo.reset()
            inputs = [torch.full((n,), 3.0, device="npu") for n in (64, 64, 64, 65536, 65536)]
            expected = model([x.clone() for x in inputs])
            with (
                config.patch(combo_kernels=True, force_disable_caches=True),
                patch.object(NPUComboKernel, "horizontal_partition",  # Fix the split to isolate fallback.
                             side_effect=lambda nodes, **kwargs: [nodes[:3], nodes[3:]]),
                patch.object(npu_config, "enable_ttir_check", True),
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

    @runIfVersion(max="2.13")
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

    @runIfVersion(max="2.13")
    def test_aot_foreach_member_compile(self):
        from torch._export import aot_compile

        class PairAdd(torch.nn.Module):
            def forward(self, a, b, c, d):
                return tuple(torch._foreach_add([a, b], [c, d]))

        model = PairAdd().eval()
        inputs = tuple(torch.randn(10, 10, device="npu") for _ in range(4))
        expected = model(*inputs)
        for tune_at_compile in (True, False):
            with self.subTest(tune_at_compile=tune_at_compile), tempfile.TemporaryDirectory() as output_dir:
                library = aot_compile(model, inputs, options={
                    "triton.autotune_at_compile_time": tune_at_compile,
                    "aot_inductor.output_path": output_dir,
                })
                runner = torch._C._aoti.AOTIModelContainerRunnerNpu(library, 1, "npu")
                torch.testing.assert_close(tuple(runner.run(list(inputs))), expected)

    @runIfVersion(max="2.13")
    def test_rejected_member_preserves_healthy_foreach_partition(self):
        from torch._inductor.utils import run_and_get_code

        def model(xs):
            torch._foreach_mul_(xs, 2.0)
            return xs

        plan = NPUTritonScheduling._coordinate_plan

        def reject_one(backend, features):
            if features.numel == 17:
                raise UnsupportedLinearSchedule("injected member rejection")
            return plan(backend, features)

        inputs = [torch.randn(n, device="npu") for n in (31, 17, 47)]
        expected = model([value.clone() for value in inputs])
        with (
            config.patch(combo_kernels=False, force_disable_caches=True),
            patch.object(NPUTritonScheduling, "_coordinate_plan", reject_one),
        ):
            actual, sources = run_and_get_code(torch.compile(model, fullgraph=True, dynamic=False), inputs)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(inputs, expected)
        source = "\n".join(sources)
        self.assertIn("'num_kernels': 2", source)
        self.assertEqual(source.count(".run("), 2)

    @runIfVersion(max="2.13")
    @unittest.skipUnless(npu_config.is_ascend950, "requires Ascend 950")
    def test_deterministic_cat_combo_uses_template_for_each_member(self):
        from torch._inductor.utils import run_and_get_code

        def fn(a, b, c, d):
            return torch.cat((a, b)), torch.cat((c, d))

        inputs = [torch.randn(n, device="npu") for n in (31, 34, 29, 38)]
        # Exercise the foreach decorator independently of peak-memory partitioning.
        with config.patch(
            deterministic=True, combo_kernels=True, combo_kernels_autotune=0,
            combo_kernel_per_subkernel_blocks=True, benchmark_combo_kernel=False,
            combo_kernel_peak_memory_pct_threshold=None, combo_kernel_peak_memory_increase_gb=None,
        ):
            actual, sources = run_and_get_code(torch.compile(fn, fullgraph=True, dynamic=False), *inputs)
        torch.testing.assert_close(actual, fn(*inputs), rtol=0, atol=0)
        source = "\n".join(sources)
        self.assertIn("@triton_heuristics.foreach(", source)
        self.assertIn("'num_kernels': 2", source)
        self.assertEqual(source.count("'npu_kernel_type': 'simt_template'"), 3)

    @runIfVersion(max="2.13")
    def test_explicit_foreach_without_automatic_combos(self):
        from torch._inductor.utils import run_and_get_code

        def fn(xs, ys):
            torch._foreach_mul_(xs, 2.0)
            torch._foreach_add_(xs, ys)
            return xs

        for independent in (False, True):
            xs = [torch.randn(n, device="npu") for n in (1025, 4099)]
            ys = [torch.randn_like(x) for x in xs]
            expected = fn([x.clone() for x in xs], ys)
            with self.subTest(independent=independent), config.patch(
                combo_kernels=False, combo_kernel_per_subkernel_blocks=independent,
                force_disable_caches=True,
            ):
                torch._dynamo.reset()
                actual, sources = run_and_get_code(torch.compile(fn, fullgraph=True), xs, ys)
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(xs, expected)
                source = "\n".join(sources)
                self.assertIn("'num_kernels': 2", source)
                self.assertIn(f"'npu_combo_per_subkernel': {independent}", source)
                self.assertIn("combo_pid_0", source)
                self.assertEqual(source.count(".run("), 1)

    @runIfVersion(max="2.13")
    def test_planned_reduction_members_with_epilogues(self):
        from torch._inductor.utils import run_and_get_code

        def fn(a, b):
            return a.sum(-1).relu(), b.sum(-1).relu()

        inputs = [torch.randn(shape, device="npu") for shape in ((31, 67), (35, 131))]
        with config.patch(
            combo_kernels=True, combo_kernels_pointwise_only=False, benchmark_combo_kernel=False,
            # Exercise reduction codegen independently of the peak memory gate.
            combo_kernel_peak_memory_pct_threshold=None,
            combo_kernel_per_subkernel_blocks=True, force_disable_caches=True,
        ):
            actual, sources = run_and_get_code(torch.compile(fn, fullgraph=True), *inputs)
        torch.testing.assert_close(actual, fn(*inputs))
        source = "\n".join(sources)
        self.assertIn("'num_kernels': 2", source)
        self.assertIn("rnumel = r0_numel", source)
        self.assertIn("RBLOCK: tl.constexpr", source)
        self.assertEqual(source.count(".run("), 1)

    @runIfVersion(max="2.13")
    def test_outer_reduction_layout_is_selected_per_combo_member(self):
        from torch._inductor.utils import run_and_get_code

        def fn(a, b):
            return a.sum(0).relu(), b.sum(0).relu()

        a = torch.randn(17, 127, device="npu")
        for independent in (False, True):
            # Shared blocks use compatible layouts. Independent blocks can
            # combine a contiguous X member with a contiguous R member.
            b = torch.randn_like(a)
            if independent:
                b = b.t().contiguous().t()
            with self.subTest(independent=independent), config.patch(
                combo_kernels=True, combo_kernels_pointwise_only=False,
                benchmark_combo_kernel=False, combo_kernel_peak_memory_pct_threshold=None,
                combo_kernel_per_subkernel_blocks=independent, force_disable_caches=True,
            ):
                torch._dynamo.reset()
                actual, sources = run_and_get_code(torch.compile(fn, fullgraph=True), a, b)
                torch.testing.assert_close(actual, fn(a, b))
                source = "\n".join(sources)
                self.assertIn("'num_kernels': 2", source)
                self.assertIn(f"'npu_combo_per_subkernel': {independent}", source)
                self.assertEqual(source.count(".run("), 1)
                self.assertRegex(source, r"tl\.sum\(\w+, 0\)\[None, :\]")
                if independent:
                    self.assertRegex(source, r"tl\.sum\(\w+, 1\)\[:, None\]")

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
                    combo_kernel_per_subkernel_blocks=independent,
                ),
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

    @runIfVersion(max="2.13")
    def test_reordered_mean_cat_uses_unified_split_axis(self):
        from torch._inductor.utils import run_and_get_kernels

        if not npu_config.is_ascend950:
            self.skipTest("requires Ascend 950")

        def fn(x, y, pad):
            aten = torch.ops.aten
            a = aten.reshape.default(aten.mean.dim(x, [2]), [199, 640])
            b = aten.reshape.default(aten.mean.dim(y, [2]), [199, 640])
            return a, b, aten.cat.default([pad, a, b, pad, pad], 1)

        generator = torch.Generator().manual_seed(0)
        shapes = ((199, 10, 6, 64), (199, 10, 10, 64), (199, 640))
        inputs = tuple(torch.randn(shape, dtype=torch.float16, generator=generator).npu() for shape in shapes)
        expected = fn(*inputs)
        for combo in (True, False):
            with self.subTest(combo=combo), config.patch(
                combo_kernels=combo,
                combo_kernel_per_subkernel_blocks=True,
                max_autotune=True,
                cpp_wrapper=False,
                compile_threads=1,
                force_disable_caches=True,
            ):
                compiled = torch.compile(fn, fullgraph=True, dynamic=False)
                actual, kernels = run_and_get_kernels(compiled, *inputs)
                torch.npu.synchronize()
                torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-3)

                if combo:
                    # The three pad copies read a 640-wide row and write into
                    # a 3200-wide cat row. Check the linear kernel's split Root.
                    [kernel] = [src for src in kernels if "'num_kernels': 3" in src]
                    load = re.search(r"^ +tmp\d+ = tl\.load\([^\n]+640\*(\w+)\), \1_mask\)", kernel, re.M)
                    self.assertIsNotNone(load)
                    row = load.group(1)
                    for member in range(3):
                        block = f"{row.upper()}BLOCK_{member}"
                        tile = f"{row.upper()}BLOCK_SUB_{member}"
                        self.assertIn(f"(199, '{block}')", kernel)
                        self.assertIn(f"{row}_offset = combo_pid_0 * {block}", kernel)
                        self.assertIn(f"loops_{row} = ({block} + {tile} - 1) // {tile}", kernel)
                        self.assertIn(f"{row}_index_1d < min({block}+{row}_offset, {row}_numel)", kernel)
                    self.assertRegex(kernel, rf"(?m)^ +tl\.store\([^\n]+3200\*{row}\), tmp\d+, {row}_mask\)")

    @runIfVersion(max="2.13")
    def test_combo_decodes_multiple_spatial_roots(self):
        from torch._inductor.utils import run_and_get_code

        def model(a, b, c, d):
            return a[:, None] + b[None, :], c[:, None] * d[None, :]

        inputs = [torch.randn(n, device="npu") for n in (3, 7, 5, 11)]
        with config.patch(
            combo_kernels=True, combo_kernel_per_subkernel_blocks=True,
            benchmark_combo_kernel=False, force_disable_caches=True,
        ):
            actual, sources = run_and_get_code(torch.compile(model, fullgraph=True, dynamic=False), *inputs)
        torch.testing.assert_close(actual, model(*inputs))
        source = "\n".join(sources)
        self.assertIn("'num_kernels': 2", source)
        self.assertIn("combo_pid_1", source)
        self.assertNotIn("tl.program_id(1)", source)
        self.assertEqual(source.count(".run("), 1)

    @runIfVersion(max="2.13")
    def test_combo_benchmark_prepares_source_without_publishing(self):
        def model(a, b):
            return a.sin(), b.cos()

        previews = []
        generate = NPUTritonScheduling.generate_combo_kernel_code

        def observe(backend, *args, **kwargs):
            if not kwargs.get("only_gen_src_code"):
                return generate(backend, *args, **kwargs)
            graph = V.graph
            before_count = metrics.generated_kernel_count
            before_sizes = graph.sizevars.precomputed_replacements.copy()
            before_lines = list(graph.wrapper_code.lines)
            nodes = [node for member in kwargs["subkernel_nodes"] for node in member.get_nodes()]
            bodies = [node._body for node in nodes]
            result = generate(backend, *args, **kwargs)
            self.assertEqual(metrics.generated_kernel_count, before_count)
            self.assertEqual(graph.sizevars.precomputed_replacements, before_sizes)
            self.assertEqual(graph.wrapper_code.lines, before_lines)
            for node, original in zip(nodes, bodies, strict=True):
                self.assertIs(node._body, original)
            previews.extend(src for src, _, members in result if len(members) > 1)
            return result

        inputs = [torch.randn(n, device="npu") for n in (127, 259)]
        with (
            config.patch(combo_kernels=True, benchmark_combo_kernel=True, force_disable_caches=True),
            patch.object(NPUTritonScheduling, "generate_combo_kernel_code", observe),
        ):
            torch.testing.assert_close(torch.compile(model, fullgraph=True)(*inputs), model(*inputs))
        self.assertTrue(previews)
        for src in previews:
            self.assertIn("def get_args():", src)
            self.assertIn("combo_pid_0", src)

    @runIfVersion(max="2.13")
    def test_dynamic_combo_ignores_global_grouped_autotune(self):
        torch.npu.set_device(0)
        torch._dynamo.reset()
        members = []
        combo_metadata = []
        published = []
        attach_member = NPUComboKernel.create_sub_kernel
        publish = NPUComboKernel.call_kernel
        generate_jit = NPUComboKernel.jit_line

        def observe_member(combo, member):
            members.append(member)
            return attach_member(combo, member)

        def observe_call(combo, name):
            published.append(V.graph.cpp_wrapper)
            return publish(combo, name)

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
            patch.object(NPUComboKernel, "create_sub_kernel", observe_member),
            patch.object(NPUComboKernel, "jit_line", observe_jit),
            patch.object(NPUComboKernel, "call_kernel", observe_call),
        ):
            for cpp in (False, True):
                with self.subTest(cpp_wrapper=cpp), config.patch("cpp_wrapper", cpp):
                    torch._dynamo.reset()
                    previous = len(combo_metadata)
                    compiled = torch.compile(fn, fullgraph=True, dynamic=True)
                    for rows in (31, 257):
                        inputs = (torch.rand(rows, device="npu"), torch.rand(rows + 7, device="npu"))
                        actual = compiled(*inputs)
                        torch.npu.synchronize()
                        torch.testing.assert_close(actual, fn(*inputs))
                    self.assertGreater(len(combo_metadata), previous)
                    self.assertIn(cpp, published)
            self.assertTrue(npu_config.enable_symbolic_shape_group_autotune)
        self.assertTrue(members)
        self.assertTrue(all(not member.allow_grouped_autotune for member in members))
        self.assertTrue(all(not member.execution_plan.grouped_secondary_roots for member in members))
        self.assertTrue(combo_metadata)
        self.assertTrue(all(not meta["group_enabled"] for meta in combo_metadata))
        self.assertTrue(any(meta["combo_grid_meta"]["num_kernels"] > 1 for meta in combo_metadata))


if __name__ == "__main__":
    unittest.main()
