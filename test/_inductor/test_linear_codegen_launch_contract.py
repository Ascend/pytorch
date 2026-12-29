import contextlib
import unittest
from types import SimpleNamespace
from unittest import mock

import sympy
import torch
import torch_npu  # noqa: F401
from torch._inductor import config

from torch_npu._inductor.codegen.cpp_wrapper_npu import CppWrapperNpu
from torch_npu._inductor.codegen.npu_combined_scheduling import NPUCombinedScheduling
from torch_npu._inductor.codegen.triton import NPULinearTritonKernel
from torch_npu._inductor.codegen.wrapper import NPUPythonWrapperCodeGen
from torch_npu._inductor.runtime.triton_heuristics import GridExprNpu


class TestNpuLaunchWrappers(unittest.TestCase):
    def test_cpp_benchmark_numel_query_does_not_write_wrapper(self):
        wrapper = SimpleNamespace(kernel_numel_expr=set(), writeline=mock.Mock())
        extent = 6 * sympy.Symbol("s0", integer=True, positive=True)
        arg = CppWrapperNpu.generate_node_numel_expr(
            wrapper, "", SimpleNamespace(name="x0"), extent
        )
        self.assertEqual(arg.inner_expr, extent)
        self.assertFalse(wrapper.kernel_numel_expr)
        wrapper.writeline.assert_not_called()

    def test_planned_int64_coordinates_match_wrapper_argument_types(self):
        from torch._inductor.codegen.simd_kernel_features import SIMDKernelFeatures
        from torch._inductor.virtualized import V

        torch._dynamo.reset()
        self.addCleanup(torch._dynamo.reset)
        emit = NPULinearTritonKernel.codegen_kernel
        observed = []

        def check(kernel, *args, **kwargs):
            source = emit(kernel, *args, **kwargs)
            self.assertIsNotNone(kernel.execution_plan)
            self.assertEqual(kernel.index_dtype, "tl.int64")
            self.assertIn(".to(tl.int64)", source)
            signature = kernel.triton_meta["signature"]
            sizes = [kind for name, kind in signature.items() if name.endswith("_numel")]
            self.assertTrue(sizes)
            self.assertTrue(all(kind == "i64" for kind in sizes))
            observed.append(V.graph.cpp_wrapper)
            return source

        x = torch.linspace(-2, 2, 515, device="npu")
        with (
            config.patch({"fx_graph_cache": False, "fx_graph_remote_cache": False}),
            mock.patch.object(SIMDKernelFeatures, "select_index_dtype", return_value=torch.int64),
            mock.patch.object(NPULinearTritonKernel, "codegen_kernel", check),
            mock.patch.object(
                NPUCombinedScheduling, "_codegen_upstream",
                side_effect=AssertionError("unexpected community fallback"),
            ),
        ):
            for use_cpp in (False, True):
                with self.subTest(cpp_wrapper=use_cpp), config.patch("cpp_wrapper", use_cpp):
                    torch._dynamo.reset()
                    observed.clear()
                    actual = torch.compile(torch.sin, fullgraph=True, dynamic=True)(x)
                    torch.testing.assert_close(actual, x.sin())
                    self.assertIn(use_cpp, observed)

    def test_grid_uses_program_block_with_independent_vector_tile(self):
        meta = {
            "grid_type": "GridNpu",
            "runtime_block_arg_names": ("program_rows",),
            "runtime_grid_axes": (("program_rows", 1),),
        }
        blocks = {"vector_rows": 4}
        sizes = ["other_extent", "rows"]
        python = GridExprNpu.from_meta_and_set_numel(meta, blocks, sizes)
        cpp = GridExprNpu.from_meta_and_set_numel(meta, blocks, sizes, mode="cpp")
        grouped = GridExprNpu.from_grouped_meta_and_numel(
            meta, blocks, sizes, runtime_block_names=("program_rows",)
        )
        self.assertEqual(python.x_grid, "(rows + program_rows - 1) // program_rows")
        self.assertEqual(grouped.x_grid, python.x_grid)
        self.assertEqual(cpp.x_grid, "((rows + (program_rows - 1)) / (program_rows))")
        self.assertEqual(eval(python.x_grid, {"__builtins__": {}}, {"rows": 10, "program_rows": 8}), 2)
        self.assertEqual((python.y_grid, python.z_grid, cpp.y_grid, cpp.z_grid), ("1",) * 4)

    def test_device_launch_covers_tail_with_program_eight_vector_four(self):
        from triton import Config
        from torch_npu._inductor import config as npu_config
        from torch_npu._inductor.runtime.tile_generator import TileGenerator
        from torch_npu._inductor.runtime.triton_heuristics import NPUCachingAutotuner

        torch._dynamo.reset()
        self.addCleanup(torch._dynamo.reset)
        run = NPUCachingAutotuner.run
        tuners = []

        def observe(tuner, *args, **kwargs):
            tuners.append(tuner)
            return run(tuner, *args, **kwargs)

        def tilings(generator):
            [axis] = generator.split_axis
            return [Config(
                {
                    generator.block_name[axis]: 8,
                    generator.sub_block_name[axis]: 4,
                    "compile_mode": generator.npu_kernel_type.compile_mode(),
                    "multibuffer": False,
                },
                num_warps=1,
                num_stages=2,
            )]

        x = torch.arange(10, device="npu", dtype=torch.int64)
        with (
            # Compile in the parent process so the tiling mocks apply even with a warm worker pool.
            config.patch(fx_graph_cache=False, compile_threads=1),
            mock.patch.object(npu_config, "fasta_autotune", False),
            mock.patch.object(TileGenerator, "descend_split_tiling", tilings),
            mock.patch.object(NPUCachingAutotuner, "run", observe),
            mock.patch.object(
                NPUCombinedScheduling, "_codegen_upstream",
                side_effect=AssertionError("unexpected community fallback"),
            ),
        ):
            actual = torch.compile(lambda value: value + 3, fullgraph=True)(x)
        torch.testing.assert_close(actual, x + 3)
        [tuner] = tuners
        [(program, position)] = tuner.inductor_meta["runtime_grid_axes"]
        self.assertEqual(position, 0)
        [entry] = tuner.compiled_candidate_entries
        self.assertEqual(entry["candidate"]["full_config"][program], 8)
        self.assertEqual(entry["candidate"]["full_config"][program + "_SUB"], 4)

    def test_both_wrappers_run_planned_and_community_kernels(self):
        torch._dynamo.reset()
        self.addCleanup(torch._dynamo.reset)
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(config.patch({"fx_graph_cache": False, "fx_graph_remote_cache": False}))

        def fn(x):
            return x.sin() + 2

        def community(backend, node):
            return backend._codegen_upstream(node, reason="wrapper contract test")

        calls = []
        linear_plans = []
        emit = NPULinearTritonKernel.codegen_kernel

        def record_linear_kernel(kernel, *args, **kwargs):
            source = emit(kernel, *args, **kwargs)
            linear_plans.append(kernel.execution_plan)
            grid_axes = kernel.inductor_meta["runtime_grid_axes"]
            self.assertEqual(
                tuple(name for name, _ in grid_axes),
                kernel.inductor_meta["runtime_block_arg_names"],
            )
            for name, position in grid_axes:
                self.assertIn(name, kernel.triton_meta["signature"])
                axis = kernel.inductor_meta["axis_names"][position]
                self.assertIn(f"{axis}_numel", kernel.triton_meta["signature"])
            return source

        def observe(wrapper):
            generate = wrapper.generate_kernel_call

            def record(self, name, *args, **kwargs):
                if str(name).startswith("triton_"):
                    calls.append(wrapper)
                return generate(self, name, *args, **kwargs)

            return mock.patch.object(wrapper, "generate_kernel_call", record)

        stack.enter_context(observe(NPUPythonWrapperCodeGen))
        stack.enter_context(observe(CppWrapperNpu))
        stack.enter_context(mock.patch.object(NPULinearTritonKernel, "codegen_kernel", record_linear_kernel))
        inputs = [torch.linspace(-2, 2, n, device="npu") for n in (67, 131)]
        for use_cpp in (False, True):
            for use_community in (False, True):
                with self.subTest(cpp_wrapper=use_cpp, community=use_community):
                    torch._dynamo.reset()
                    calls.clear()
                    linear_plans.clear()
                    route = (
                        mock.patch.object(NPUCombinedScheduling, "codegen_node", community)
                        if use_community else
                        mock.patch.object(
                            NPUCombinedScheduling, "_codegen_upstream",
                            side_effect=AssertionError("unexpected community fallback"),
                        )
                    )
                    with config.patch("cpp_wrapper", use_cpp), route:
                        compiled = torch.compile(fn, fullgraph=True, dynamic=True)
                        for x in inputs:
                            torch.testing.assert_close(compiled(x), fn(x))
                    wrapper = CppWrapperNpu if use_cpp else NPUPythonWrapperCodeGen
                    self.assertIn(wrapper, calls)
                    if use_community:
                        self.assertFalse(linear_plans)
                    else:
                        self.assertTrue(linear_plans and all(plan is not None for plan in linear_plans))

    def test_grouped_launch_consumes_frozen_program_axes(self):
        from torch._inductor.virtualized import V
        from torch_npu._inductor import config as npu_config

        torch._dynamo.reset()
        self.addCleanup(torch._dynamo.reset)
        emit = NPULinearTritonKernel.codegen_kernel
        emitted = []

        def observe(kernel, *args, **kwargs):
            source = emit(kernel, *args, **kwargs)
            emitted.append((
                kernel.execution_plan, kernel.inductor_meta,
                kernel.triton_meta["signature"], V.graph.cpp_wrapper,
            ))
            return source

        def fn(x, y):
            return torch.relu(x + y) * 0.5

        x = torch.randn(257, 67, device="npu")
        y = torch.randn_like(x)
        torch._dynamo.mark_dynamic(x, 0)
        torch._dynamo.mark_dynamic(y, 0)
        next_x = torch.randn(263, 67, device="npu")
        next_y = torch.randn_like(next_x)
        for use_cpp in (False, True):
            with (
                self.subTest(cpp_wrapper=use_cpp),
                config.patch({"fx_graph_cache": False, "cpp_wrapper": use_cpp}),
                mock.patch.object(npu_config, "enable_symbolic_shape_group_autotune", True),
                mock.patch.object(NPULinearTritonKernel, "codegen_kernel", observe),
                mock.patch.object(
                    NPUCombinedScheduling, "_codegen_upstream",
                    side_effect=AssertionError("unexpected community fallback"),
                ),
            ):
                torch._dynamo.reset()
                emitted.clear()
                compiled = torch.compile(fn, fullgraph=True)
                torch.testing.assert_close(compiled(x, y), fn(x, y))
                torch.testing.assert_close(compiled(next_x, next_y), fn(next_x, next_y))
                self.assertIn(use_cpp, {cpp for _, _, _, cpp in emitted})
                for plan, meta, signature, _ in emitted:
                    self.assertIsNotNone(plan)
                    self.assertTrue(meta["group_enabled"])
                    self.assertEqual(meta["group_workload"], "elementwise")
                    # The contiguous rows and columns share one flattened loop.
                    [root] = [r for r in plan.roots if r.role == "spatial"]
                    factor, rows = root.extent.as_coeff_Mul()
                    self.assertEqual(factor, 67)
                    self.assertTrue(rows.is_Symbol)
                    self.assertEqual(root.grid_dim, 0)
                    [axis_name] = meta["axis_names"]
                    self.assertEqual(meta["primary_group_axis"], axis_name)
                    self.assertEqual(meta["axis_shape_multiples"], ((axis_name, 67),))
                    [feature] = meta["group_features"]
                    self.assertEqual(feature["axis_names"], (axis_name,))
                    block_name = f"{axis_name.upper()}BLOCK"
                    self.assertEqual(meta["runtime_grid_axes"], ((block_name, 0),))
                    self.assertEqual(meta["runtime_block_arg_names"], (block_name,))
                    self.assertIn(block_name, signature)
                    self.assertIn(f"{axis_name}_numel", signature)

    def test_group_representatives_respect_flattened_axis_multiples(self):
        from torch_npu._inductor.runtime.symbolic_grouping import build_group_representatives

        features = ({
            "name": "rows_and_columns",
            "source": "outer_product",
            "axis_names": ("outer", "columns"),
            "buckets": (64, 270),
        },)
        representatives = build_group_representatives(
            features, ("outer", "columns"), (("columns", 2),), (("outer", 67),)
        )
        self.assertEqual(representatives["reachable_group_ids"], (1, 2))
        closed = dict(representatives["benchmark_axis_values_by_group"][1])
        tail = dict(representatives["benchmark_axis_values_by_group"][2])
        self.assertEqual(closed, {"outer": 134, "columns": 2})
        self.assertEqual(tail, {"outer": 335, "columns": 2})


if __name__ == "__main__":
    unittest.main()
