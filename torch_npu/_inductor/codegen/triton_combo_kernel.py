import io
import math
import re
import tokenize
from typing import Any, Optional

import sympy
from sympy import Integer
from torch._inductor import config
from torch._inductor.codegen.common import ArgName, ConstexprArg, SizeArg
from torch._inductor.codegen.simd_kernel_features import SIMDKernelFeatures
from torch._inductor.codegen.triton import TritonKernel
from torch._inductor.codegen.triton_combo_kernel import ComboKernel
from torch._inductor.codegen.triton_utils import (
    config_of,
    equal_1_arg_indices,
    signature_to_meta,
)
from torch._inductor.runtime.hints import DeviceProperties
from torch._inductor.utils import cache_on_self, IndentedBuffer, Placeholder, triton_version_uses_attrs_dict
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet

from ..codegen.npu_kernel_features import NumelList
from ..codegen.triton import NPUIndexTritonKernel
from ..codegen.triton_utils import get_aligned_numel
from ..runtime.triton_heuristics import SequentialComboKernelGrid
from .. import config as npu_config


@cache_on_self
def _write_async_compile_combo_import(buffer: IndentedBuffer) -> None:
    buffer.writeline("from torch_npu._inductor.runtime.combo_subkernel_autotune import async_compile_combo")


class NPUComboKernel(ComboKernel):

    def __init__(
        self,
        triton_kernel_cls: type[TritonKernel],
        enable_autotune: bool = False,
        mixed_sizes: bool = False,
        per_subkernel_blocks: bool = False,
    ) -> None:
        super().__init__(triton_kernel_cls, enable_autotune, mixed_sizes, per_subkernel_blocks)
        self.block_size_1d = 4096

    @staticmethod
    def write_member_compile_call(wrapper, buffer, kernel_name, source, device_type):
        if not V.graph.cpp_wrapper:
            _write_async_compile_combo_import(wrapper.imports)
        if config.triton.autotune_at_compile_time:
            # The autotune script evaluates kernel definitions in its own Python scope.
            _write_async_compile_combo_import(wrapper.kernel_autotune_defs)
        buffer.writeline(f"async_compile_combo(async_compile, {kernel_name!r}, '''")
        # Preserve the member sources embedded as Python literals in the outer kernel.
        buffer.splice(source.replace("\\", "\\\\").replace("'''", "\\'\\'\\'"), strip=True)
        buffer.writeline(f"''', device_str={device_type!r})")

    def _sync_removed_outputs(self) -> None:
        # Source-only TTIR checks happen before graph removals are committed.
        # DeferredLine must see the same eliminated outputs as python_argdefs.
        removed = {
            name for name in (*self.args.output_buffers, *self.args.inplace_buffers)
            if self.args.is_removed(name)
        }
        self.removed_buffers.update(removed)
        for sub_kernel in self.sub_kernels:
            sub_kernel.removed_buffers.update(removed)

    @staticmethod
    def create_triton_kernel(
        tiling: dict[str, sympy.Expr],
        features: SIMDKernelFeatures,
        optimize_mask: bool,
        per_subkernel_blocks: bool = False,
    ) -> TritonKernel:
        kernel = NPUIndexTritonKernel(
            tiling,
            features=features,
            pid_cache={"tl.program_id(0)": "pid_offset"},
            optimize_mask=optimize_mask,
            # foreach kernels don't work with cooperative reductions
            override_cooperative_reduction=False,
            # Grouped plans use a single kernel's axis arguments and grid.
            allow_grouped_autotune=False,
        )
        split_axes = [
            axis for axis in kernel.split_axis
            if not (axis.is_reduction and kernel.persistent_reduction)
            and not (axis.prefix == "x" and kernel.no_x_dim)
        ]
        if per_subkernel_blocks:
            kernel.split_axis = split_axes
            kernel.combo_multi_axis = True
            for axis in kernel.sorted_axis:
                axis.is_split_axis = axis in split_axes
            return kernel
        selected = split_axes[:1]
        if split_axes and all(isinstance(axis.length, (Integer, int)) for axis in split_axes):
            max_programs = npu_config.num_vector_core * npu_config.combo_kernel_max_waves
            dispatch_axes = [
                axis for axis in split_axes
                if axis.sorted_order not in kernel.low_dims
                or (int(axis.length) + max_programs - 1) // max_programs
                >= get_aligned_numel(kernel.get_axis_dtype(axis))
            ]
            if not dispatch_axes:
                dispatch_axes = split_axes[:1]
            selected = dispatch_axes[:1]
            longest = max(dispatch_axes, key=lambda axis: int(axis.length))
            symbol = longest.symbol()
            accesses = [
                index for index in (kernel.load_store_indexing or ()) if index.has(symbol)
            ]
            if accesses and all(
                not sympy.expand(index - symbol).has(symbol) for index in accesses
            ):
                selected = [longest]
        kernel.split_axis = selected
        for axis in kernel.sorted_axis:
            if axis not in kernel.split_axis:
                axis.is_split_axis = False

        return kernel

    def select_heuristics(self, sub_kernel: TritonKernel) -> tuple[str, dict[str, int]]:
        assert sub_kernel is not NPUIndexTritonKernel
        heuristics = sub_kernel._get_heuristic()
        size_hints = sub_kernel.get_size_hints()
        if not isinstance(size_hints, dict):
            size_hints = dict(zip((axis.name for axis in sub_kernel.sorted_axis), size_hints))
        return heuristics, size_hints

    def select_dispatch_strategy(self) -> None:
        if self.dispatch_class is None:
            self.dispatch_class = NPUComboKernel.SIMDDispatch

    @staticmethod
    def _partition_by_numel(nodes, kernel_map):
        """Separate extreme static iteration sizes without changing block ABI."""
        numels = {}
        for node in nodes:
            axes = kernel_map[node].sorted_axis
            if any(
                not isinstance(axis.length, (Integer, int)) or axis.length <= 0
                for axis in axes
            ):
                return [nodes]
            numels[node] = math.prod(int(axis.length) for axis in axes)

        ratio = 4 * npu_config.num_vector_core

        def partition(group):
            if len(group) < 2:
                return [group] if group else []
            values = sorted(numels[node] for node in group)
            median2 = values[(len(values) - 1) // 2] + values[len(values) // 2]
            small, middle, large = [], [], []
            for node in group:
                if 2 * numels[node] * ratio < median2:
                    small.append(node)
                elif 2 * numels[node] > median2 * ratio:
                    large.append(node)
                else:
                    middle.append(node)
            if not small and not large:
                return [group]
            return partition(small) + partition(middle) + partition(large)

        return partition(nodes)

    @staticmethod
    def _partition_independent_blocks(nodes, kernel_map):
        # Keep MIX branches together so fusion preserves both compile choices.
        groups = {}
        for node in nodes:
            groups.setdefault(kernel_map[node].npu_kernel_type, []).append(node)
        partitions = []
        for group in groups.values():
            current, count = [], 0
            for node in group:
                rw = len(node.read_writes.reads) + len(node.read_writes.writes)
                if current and count + rw > config.combo_kernel_max_num_args:
                    partitions.append(current)
                    current, count = [], 0
                current.append(node)
                count += rw
            if current:
                partitions.append(current)
        return partitions

    @staticmethod
    def horizontal_partition(
        nodes, triton_scheduling, kernel_map, node_info_map, custom_algorithm=False,
        per_subkernel_blocks=False,
    ):
        if per_subkernel_blocks and custom_algorithm:
            return NPUComboKernel._partition_independent_blocks(nodes, kernel_map)
        original_groups = []
        try:
            if custom_algorithm:
                # Community partitioning expects scalar sizes; NPU codegen needs
                # the original per-axis groups after the partition is selected.
                for node in nodes:
                    device, sizes = node.group
                    if any(isinstance(size, NumelList) for size in sizes):
                        original_groups.append((node, node.group))
                        node.group = (
                            device,
                            tuple(
                                sympy.sympify(size.numels())
                                if isinstance(size, NumelList)
                                else size
                                for size in sizes
                            ),
                        )
            partitions = ComboKernel.horizontal_partition(
                nodes, triton_scheduling, node_info_map, custom_algorithm
            )
        finally:
            for node, group in original_groups:
                node.group = group
        compatible_partitions = []
        for partition in partitions:
            if per_subkernel_blocks:
                # Explicit foreach lists already satisfy upstream partition rules.
                compatible_partitions.extend(NPUComboKernel._partition_independent_blocks(partition, kernel_map))
                continue
            groups = {}
            for node in partition:
                kernel = kernel_map[node]
                # One launcher/autotuner supplies block arguments for the whole
                # combo. Only combine kernels with the same block ABI and mode.
                key = (
                    kernel.npu_kernel_type,
                    kernel.inside_reduction,
                    kernel.persistent_reduction,
                    tuple(
                        (
                            axis.name, axis.is_split_axis, axis.is_tiling_axis,
                            axis.is_no_loop_axis, axis.is_reduction,
                        )
                        for axis in kernel.sorted_axis
                    ),
                )
                groups.setdefault(key, []).append(node)
            for group in groups.values():
                compatible_partitions.extend(
                    NPUComboKernel._partition_by_numel(group, kernel_map)
                )
        return compatible_partitions

    def select_combo_heuristics(
        self, heuristics_list: list[str], size_hints_list: list[dict[str, int]]
    ) -> tuple[str, dict[str, int], TritonKernel]:
        # This shape only describes the shared search envelope. Preserve every
        # subkernel's actual shape separately for grid and resource calculations.
        size_hints = {}
        split_names = {axis.name for axis in self.sub_kernels[0].split_axis}
        for subkernel_hints in size_hints_list:
            for axis_name, extent in subkernel_hints.items():
                if axis_name in split_names:
                    size_hints[axis_name] = size_hints.get(axis_name, 0) + extent
                else:
                    size_hints[axis_name] = max(size_hints.get(axis_name, 1), extent)
        if not self.enable_autotune:
            return "foreach", size_hints, self.sub_kernels[0]
        return heuristics_list[0], size_hints, self.sub_kernels[0]

    def autotune_subkernel_meta(self) -> list[dict[str, Any]]:
        """Carry actual per-subkernel constraints into the shared tile search."""
        metadata = []
        fields = (
            "axis_names", "tiling_axis", "no_loop_axis", "split_axis",
            "low_dims", "split_axis_dtype", "dual_reduction", "npu_kernel_type",
        )
        for subkernel in self.sub_kernels:
            subkernel_meta = subkernel.create_inductor_meta()
            item = {field: subkernel_meta[field] for field in fields}
            _, item["size_hints"] = self.select_heuristics(subkernel)
            item["persistent_reduction"] = subkernel.persistent_reduction
            metadata.append(item)
        return metadata

    def codegen_static_numels_sub_kernel(
        self, code: IndentedBuffer, sub_kernel: TritonKernel, num: int
    ) -> list[str]:
        uniquify_block_sizes = []
        if self.per_subkernel_blocks:
            uniquify_block_sizes.extend(f"{axis.name.upper()}BLOCK" for axis in sub_kernel.split_axis)
            uniquify_block_sizes.extend(
                f"{axis.name.upper()}BLOCK_SUB" for axis in sub_kernel.tiling_axis
                if not axis.is_no_loop_axis and not (axis.is_reduction and sub_kernel.persistent_reduction)
            )
        for tree in sub_kernel.sorted_axis:
            simplified_tree_numel = V.graph.sizevars.simplify(tree.length)
            if isinstance(simplified_tree_numel, (Integer, int)):
                code.writeline(f"{tree.name}_numel = {int(simplified_tree_numel)}")
            else:
                assert f"{tree.name}_numel_{num}" in self.dynamic_shape_args
                code.writeline(f"{tree.name}_numel = {tree.name}_numel_{num}")

            if tree.is_no_loop_axis or (tree.is_reduction and sub_kernel.persistent_reduction):
                if isinstance(simplified_tree_numel, (sympy.Integer, int)):
                    val = int(simplified_tree_numel)
                else:
                    continue
                code.writeline(f"{tree.name.upper()}BLOCK_SUB: tl.constexpr = {val}")
        if self.per_subkernel_blocks:
            # Decode the branch's flattened grid without flattening its memory
            # indexing. Every axis keeps its own runtime BLOCK and constexpr SUB.
            code.writeline("local_pid = pid_offset")
            for index, axis in enumerate(sub_kernel.split_axis):
                blocks = f"tl.cdiv({axis.name}_numel, {axis.name.upper()}BLOCK_{num})"
                last = index == len(sub_kernel.split_axis) - 1
                code.writeline(f"pid_offset_{axis.name} = local_pid" + ("" if last else f" % {blocks}"))
                if not last:
                    code.writeline(f"local_pid = local_pid // {blocks}")
        return uniquify_block_sizes

    def uniquify_block_sizes(self, code, num_kernel, uniquify):
        if not self.per_subkernel_blocks or not uniquify:
            return super().uniquify_block_sizes(code, num_kernel, uniquify)
        # Match full identifiers: BLOCK is a prefix of BLOCK_SUB.
        pattern = re.compile(r"\b(" + "|".join(map(re.escape, uniquify)) + r")\b")
        result = IndentedBuffer()
        result.splice(pattern.sub(lambda m: f"{m.group(0)}_{num_kernel}", code.getvalue()))
        return result

    def local_kernel_source(self, idx, body, argdefs, signature, triton_meta, meta):
        """Render the same flattened member body with a standalone, position-independent ABI."""
        member = self.sub_kernels[idx]
        grid = meta["combo_grid_meta"]["subkernel_grids"][idx]
        tokens = list(tokenize.generate_tokens(io.StringIO(body).readline))
        identifiers = dict.fromkeys(t.string for t in tokens if t.type == tokenize.NAME)
        words = set(identifiers)
        words.update(str(item) for axis in grid for item in axis)
        indices = [i for i, arg in enumerate(argdefs) if arg.name in words]
        runtime = [argdefs[i].name for i in indices if argdefs[i].name in self.block_args]
        positions, names, params = [], {}, []
        local_signature = {}
        attribute_args = []
        constants = {}
        for i in indices:
            arg = argdefs[i]
            name = arg.name
            if name in runtime or arg.is_constexpr or name in self.dynamic_shape_args:
                local = name.removesuffix(f"_{idx}")
            else:
                local = f"arg{len(positions)}"
            names[name] = local
            params.append(ArgName(local, is_constexpr=arg.is_constexpr).full_name())
            # Older Triton ABIs omit trailing constexprs from the metadata
            # signature, but the JIT function still declares them.
            if not arg.is_constexpr or name in triton_meta["signature"]:
                local_signature[local] = triton_meta["signature"][name]
                attribute_args.append(signature[i])
            if name in triton_meta["constants"]:
                constants[local] = triton_meta["constants"][name]
            if not arg.is_constexpr and name not in runtime:
                positions.append(i)

        # Combo temporaries are numbered across members. Keep their dataflow,
        # while giving identical programs identical local names.
        for name in identifiers:
            if re.fullmatch(r"tmp[0-9]+", name):
                names[name] = f"local_{len(names)}"
        body = tokenize.untokenize(
            t._replace(string=names[t.string]) if t.type == tokenize.NAME and t.string in names else t
            for t in tokens
        )
        # Only fields consumed by compilation, cloning, benchmarking and this
        # member's launcher belong to the local compilation unit.
        fields = ("inductor_ascend_linear_mode", "enable_auto_blockify", "requires_no_linear_block_remap",
                  "assert_indirect_indexing",
                  "spill_threshold", "profile_bandwidth_with_do_bench_using_profiling",
                  "backend_hash", "are_deterministic_algorithms_enabled")
        local_meta = {k: meta[k] for k in fields if k in meta}
        axes = [(names.get(n, n), names[block]) for n, block in grid]
        local_meta.update(kernel_name="triton_combo_member", grid_type="SequentialComboKernelGrid",
                          combo_grid_meta={"subkernel_grids": [axes]},
                          runtime_block_arg_names=tuple(names[n] for n in runtime))
        local_triton = dict(triton_meta, signature=local_signature, constants=constants,
                            configs=[config_of(attribute_args)])
        mutated = [names[n] for n in meta["mutated_arg_names"] if n in names]
        code = IndentedBuffer()
        code.splice(self.triton_kernel_cls.gen_common_triton_imports())
        for helper in member.helper_functions:
            code.splice(helper)
        code.writeline("@triton.jit")
        code.writeline(f"def triton_combo_member({', '.join(params)}):")
        with code.indent():
            code.writeline("pid_offset = tl.program_id(0)")
            code.splice(body)
        code.writeline("from torch_npu._inductor.runtime.combo_subkernel_autotune import LocalAutotuner")
        code.writeline(f"tuner = LocalAutotuner(triton_combo_member, {local_triton!r}, "
                       f"{local_meta!r}, {mutated!r}, __file__)")
        return code.getvalue(), tuple(positions)

    def jit_line(
        self,
        heuristics: str,
        size_hints: dict[str, int],
        selected_kernel: TritonKernel,
        signature: list[Any],
        argdefs: list[ArgName],
        pointwise_with_reduce: bool = False,
        member_bodies=(),
    ) -> str:
        assert selected_kernel is not NPUIndexTritonKernel
        can_use_32bit = all(k.index_dtype == "tl.int32" for k in self.sub_kernels)
        size_dtype = "tl.int32" if can_use_32bit else "tl.int64"
        triton_meta = {
            "signature": signature_to_meta(
                signature, size_dtype=size_dtype, argdefs=argdefs
            ),
            "device": DeviceProperties.create(V.graph.get_current_device_or_throw()),
            "constants": {
                signature[index].name: 1 for index in equal_1_arg_indices(signature)
            },
            **TritonKernel.triton_meta_common(),
            "mix_mode": "aiv",
        }

        # Runtime BLOCK values are selected by autotune in both shared and
        # per-subkernel paths. Tensor extents cannot imply divisibility or
        # equal-to-one specialization for these arguments.
        attribute_signature = [
            SizeArg(arg.name, None)
            if isinstance(arg, SizeArg) and arg.name in self.block_args
            else arg
            for arg in signature
        ]
        for name in self.block_args:
            triton_meta["signature"][name] = "i32" if can_use_32bit else "i64"
            triton_meta["constants"].pop(name, None)
        triton_meta["configs"] = [config_of(attribute_signature)]
        mutated_args = self.get_mutated_args_sub_kernels()
        inductor_meta = self.sub_kernels[0].create_inductor_meta()
        self.sub_kernels[0]._disable_grouped_autotune(
            inductor_meta, "Combo kernels do not support grouped autotune"
        )
        # Keep runtime BLOCK arguments, but use the actual Combo signature
        # rather than a member's cached grouped plan.
        inductor_meta["runtime_block_arg_names"] = tuple(self.block_args)
        inductor_meta["mutated_arg_names"] = mutated_args
        # Match the upstream graph policy for inference, backward and training-forward graphs.
        inductor_meta["optimize_mem"] = V.graph.is_inference or V.graph.is_backward
        dispatch = self.dispatch_class
        assert dispatch is not None

        # Compute the max persistent R0_BLOCK across sub-kernels.
        # This is used by _reduction_configs() to avoid generating configs
        # where XBLOCK * max_persistent_rblock creates pathologically large
        # tiles that cause extreme ROCm compilation times.
        # The max_persistent_rblock mirrors how R0_BLOCK is computed in
        # codegen_static_numels_sub_kernel() for persistent reductions.
        #
        # The reduction-axis filter uses the upstream ``is_reduction`` predicate
        # (prefix_is_reduction(self.prefix), i.e. prefix[0] == "r"), matching the
        # axis-name convention used elsewhere in this class. Access the
        # attributes directly (no getattr fallback) so a genuine regression that
        # drops persistent_reduction / range_trees raises instead of silently
        # producing 0 and leaving the key unwritten; unit-test stand-ins set both
        # attributes explicitly.
        max_persistent_rblock = 0
        if not self.per_subkernel_blocks:
            max_persistent_rblock = max(
                (
                    TritonKernel._get_persistent_RBLOCK(sub_tree.numel)
                    for sub in self.sub_kernels
                    if sub.persistent_reduction
                    for sub_tree in sub.range_trees
                    if sub_tree.is_reduction
                ),
                default=0,
            )

        inductor_meta["grid_type"] = dispatch.grid_expr.__name__
        inductor_meta["combo_grid_meta"] = self.combo_grid_meta()
        inductor_meta["combo_subkernel_meta"] = self.autotune_subkernel_meta()
        inductor_meta["npu_combo_per_subkernel"] = self.per_subkernel_blocks
        if self.per_subkernel_blocks:
            sources, bindings = {}, []
            for i, body in enumerate(member_bodies):
                source, positions = self.local_kernel_source(
                    i, body, argdefs, attribute_signature, triton_meta, inductor_meta,
                )
                source_id = sources.setdefault(source, len(sources))
                bindings.append((source_id, positions))
            inductor_meta["combo_local_sources"] = tuple(sources)
            inductor_meta["combo_local_bindings"] = bindings
            inductor_meta["declared_constexpr_names"] = tuple(
                arg.name for arg in argdefs if arg.is_constexpr
            )
        if max_persistent_rblock > 0:
            inductor_meta["max_persistent_rblock"] = max_persistent_rblock

        sub_metas = [sub._kernel_cost_meta() for sub in self.sub_kernels]
        self._kernel_num_gb = sum(meta.get("kernel_num_gb") or 0 for meta in sub_metas)
        if config.benchmark_kernel or config.profile_bandwidth:
            inductor_meta["kernel_num_gb"] = self._kernel_num_gb
        if config.benchmark_kernel:
            inductor_meta["kernel_flop"] = sum(meta.get("kernel_flop") or 0 for meta in sub_metas)

        sub_kernel = selected_kernel
        if heuristics == "foreach":
            heuristics_line = f"""
                @triton_heuristics.foreach(
                    size_hints={size_hints!r},
                    num_warps={self.num_warps},
                    filename=__file__,
                    triton_meta={triton_meta!r},
                    inductor_meta={inductor_meta!r},
                )
                @triton.jit
            """
        elif sub_kernel.inside_reduction:
            reduction_hint = sub_kernel.features.get_reduction_hint()
            heuristics_line = f"""
                @triton_heuristics.{heuristics}(
                    size_hints={size_hints!r},
                    reduction_hint={reduction_hint},
                    filename=__file__,
                    triton_meta={triton_meta!r},
                    inductor_meta={inductor_meta!r}
                )
                @triton.jit
            """
        else:
            tile_hint = ""
            if len(size_hints) == 2:
                tile_hint = "tile_hint=TileHint.SQUARE,"
            else:
                tile_hint = "tile_hint=TileHint.DEFAULT,"
            heuristics_line = f"""
                @triton_heuristics.{heuristics}(
                    size_hints={size_hints!r}, {tile_hint}
                    filename=__file__,
                    triton_meta={triton_meta!r},
                    inductor_meta={inductor_meta!r}
                )
                @triton.jit
            """

        self.triton_meta = triton_meta
        self.inductor_meta = inductor_meta
        return heuristics_line

    class SIMDDispatch:

        grid_expr = SequentialComboKernelGrid

        @classmethod
        def codegen_pid_range(
            cls, kernel: "ComboKernel", num: int, code: IndentedBuffer
        ) -> None:
            if num == 0:
                cls._calculate_split_blocks(kernel, code)
            prefix = "if" if num == 0 else "elif"
            code.splice(f"{prefix} pid < num_blocks_{num}:")
            with code.indent():
                code.splice("pid_offset = pid" if num == 0 else f"pid_offset = pid - num_blocks_{num - 1}")

        @classmethod
        def _calculate_split_blocks(
                cls, kernel: "ComboKernel", code: IndentedBuffer
        ) -> None:
            if kernel.per_subkernel_blocks:
                for i, sub in enumerate(kernel.sub_kernels):
                    factors = []
                    for axis in sub.split_axis:
                        extent = V.graph.sizevars.simplify(axis.length)
                        if not isinstance(extent, (Integer, int)):
                            extent = f"{axis.name}_numel_{i}"
                        factors.append(f"tl.cdiv({extent}, {axis.name.upper()}BLOCK_{i})")
                    expression = " * ".join(factors) or "1"
                    previous = f"num_blocks_{i - 1} + " if i else ""
                    code.writeline(f"num_blocks_{i} = {previous}{expression}")
                return
            split_numels_list = []
            for i, sub_kernel in enumerate(kernel.sub_kernels):
                if len(sub_kernel.split_axis) == 0:
                    split_numels_list.append(None)
                    continue
                tree = sub_kernel.split_axis[0]
                simplified_tree_numel = V.graph.sizevars.simplify(tree.length)
                if isinstance(simplified_tree_numel, (Integer, int)):
                    split_numel = int(simplified_tree_numel)
                else:
                    split_numel = f"{tree.name}_numel_{i}"
                split_numels_list.append(split_numel)

            for i in range(len(split_numels_list)):
                if split_numels_list[i] is None:
                    block_str = "1"
                else:
                    block_arg = kernel.block_args[i] if kernel.per_subkernel_blocks else kernel.block_args[0]
                    block_str = f"tl.cdiv({split_numels_list[i]}, {block_arg})"
                if i == 0:
                    code.splice(f"num_blocks_{i} = {block_str}")
                else:
                    code.splice(f"num_blocks_{i} = num_blocks_{i - 1} + {block_str}")

    # BLOCK and SUB_BLOCK definitions
    def add_numel_to_args(self, argdefs, signature):
        self._dynamic_axis_numels = []
        for num, kernel in enumerate(self.sub_kernels):
            for axis in kernel.sorted_axis:
                length = V.graph.sizevars.simplify(axis.length)
                if not isinstance(length, (Integer, int)):
                    name = f"{axis.name}_numel_{num}"
                    signature.append(SizeArg(name, length))
                    argdefs.append(ArgName(name))
                    self.dynamic_shape_args.append(name)
                    self._dynamic_axis_numels.append((name, length))
        return argdefs

    def add_numel_to_call_args(self, name, call_args, arg_types):
        for _, length in self._dynamic_axis_numels:
            call_args.append(length)
            arg_types.append(type(length))

    def kernel_benchmark_extra_args(self) -> list[str]:
        return [
            str(
                V.graph.sizevars.optimization_hint(
                    length, fallback=config.unbacked_symint_fallback
                )
            )
            for _, length in self._dynamic_axis_numels
        ]

    def add_autotune_args(self, kernel, argdefs, signature):
        def add_constexpr_arg(arg_name):
            if triton_version_uses_attrs_dict():
                signature.append(ConstexprArg(arg_name))
            argdefs.append(ArgName(arg_name, is_constexpr=True))

        for block_arg in self.get_block_args():
            signature.append(block_arg)
            argdefs.append(ArgName(block_arg.name))

        kernels = enumerate(self.sub_kernels) if self.per_subkernel_blocks else [(None, kernel)]
        for num, member in kernels:
            for axis in member.tiling_axis:
                if (axis.name[0] == 'r' and member.persistent_reduction) or axis.is_no_loop_axis:
                    continue
                suffix = f"_{num}" if num is not None else ""
                add_constexpr_arg(f"{axis.name.upper()}BLOCK_SUB{suffix}")

    def codegen_blocks(self, code: IndentedBuffer) -> None:
        for block in self.block_args:
            if block.startswith("X"):
                code.splice(f"{block}: tl.constexpr = {self.block_size_1d}")
            if block.startswith("Y"):
                code.splice(f"{block}: tl.constexpr = {self.block_size_1d}")

    def get_block_args(self) -> list[SizeArg]:
        block_names = {}
        for num, sub_kernel in enumerate(self.sub_kernels):
            # The legacy path shares block sizes.
            for tree in sub_kernel.split_axis:
                if tree.is_reduction and (
                    not sub_kernel.inside_reduction or sub_kernel.persistent_reduction
                ):
                    continue
                if tree.prefix == "x" and sub_kernel.no_x_dim:
                    continue
                suffix = f"_{num}" if self.per_subkernel_blocks else ""
                block_names[f"{tree.name.upper()}BLOCK{suffix}"] = tree.length
        self.block_args = list(block_names.keys())

        return [SizeArg(name, length) for name, length in block_names.items()]

    def codegen_kernel(self, name: Optional[str] = None) -> str:
        heuristics_list, size_hints_list = [], []
        for subkernel in self.sub_kernels:
            self.removed_buffers |= subkernel.removed_buffers
            self.inplaced_to_remove |= subkernel.inplaced_to_remove
            h, s = self.select_heuristics(subkernel)
            heuristics_list.append(h)
            size_hints_list.append(s)
        heuristics, size_hints, selected_kernel = self.select_combo_heuristics(
            heuristics_list, size_hints_list
        )

        pointwise_with_reduction, heuristics = (
            (True, "pointwise")
            if heuristics == "pointwise_with_reduction"
            else (False, heuristics)
        )
        code = IndentedBuffer()

        code.splice(self.triton_kernel_cls.gen_common_triton_imports())
        if config.benchmark_combo_kernel:
            code.splice(self.imports_for_benchmark_kernel())

        # Render Triton helper functions (e.g. the combine helper generated for
        # tl.associative_scan / cumsum, ``_triton_helper_fn_addN``). The NPU
        # combo codegen previously dropped this block that upstream ComboKernel
        # has, so a fused reduction kernel referencing the helper called it but
        # never defined it -> NameError at ast_to_ttir and NoTritonConfigsError.
        seen_helpers: OrderedSet[str] = OrderedSet()
        for sub_kernel in self.sub_kernels:
            for helper in sub_kernel.helper_functions:
                if helper not in seen_helpers:
                    code.writeline("")
                    code.splice(helper)
                    seen_helpers.add(helper)

        self._sync_removed_outputs()
        argdefs, _, signature, _ = self.args.python_argdefs()
        argdefs = self.add_numel_to_args(argdefs, signature)
        # remove enable_autotune condition and add autotune args
        self.add_autotune_args(self.sub_kernels[0], argdefs, signature)

        for i, sub in enumerate(self.sub_kernels):
            self.min_x_blocks_sub_kernel(sub, i)
        self.select_dispatch_strategy()
        member_bodies = []
        for i, member in enumerate(self.sub_kernels):
            body = IndentedBuffer()
            with V.set_kernel_handler(member):
                blocks = self.codegen_static_numels_sub_kernel(body, member, i)
                if not member.range_tree_nodes:
                    member.write_scalar()
                else:
                    member.codegen_body()
                body.splice(self.uniquify_block_sizes(member.body, i, blocks).getvalue())
            member_bodies.append(body.getvalue())

        code.splice(
            self.jit_line(
                heuristics,
                size_hints,
                selected_kernel,
                pointwise_with_reduce=False,
                signature=signature,
                member_bodies=member_bodies,
                argdefs=argdefs,
            )
        )
        code.writeline(
            f"def {name or str(Placeholder.KERNEL_NAME)}({', '.join(x.full_name() for x in argdefs)}):"
        )

        with code.indent():
            code.splice("pid = tl.program_id(0)")

            for num, body in enumerate(member_bodies):
                assert self.dispatch_class is not None
                self.dispatch_class.codegen_pid_range(self, num, code)
                with code.indent():
                    code.splice(body)

            code.splice("else:")
            with code.indent():
                code.splice("pass")

        if config.benchmark_combo_kernel:
            code.splice(self.codegen_kernel_benchmark(num_gb=self._kernel_num_gb))

        # Deferred stores must see the subkernels' removed buffers.
        # Keep this state local until every partition passes validation.
        with V.set_kernel_handler(self):
            return code.getvalue()

    def combo_grid_meta(self) -> dict[str, Any]:
        dynamic_shape = bool(self.dynamic_shape_args)
        num_kernels = len(self.sub_kernels)
        min_blocks = (
            max(self.min_x_blocks_list) * num_kernels if not dynamic_shape else None
        )

        # NPU dispatch flattens the selected split axis onto program_id(0),
        # even when that axis is named Y0 or X1. Match that exact 1-D grid.
        default_config = {"XBLOCK": self.block_args[0]} if self.block_args else None

        meta = {
            "num_kernels": num_kernels,
            "min_blocks": min_blocks,
            "default_config": default_config,
            "split_numels": [],
            "no_split": [],
            "split_block": self.block_args[0] if self.block_args else None,
        }

        for num, sub_kernel in enumerate(self.sub_kernels):
            meta[f"no_x_dim_{num}"] = not sub_kernel.split_axis
            if sub_kernel.split_axis:
                extent = V.graph.sizevars.simplify(sub_kernel.split_axis[0].length)
                static = isinstance(extent, (Integer, int))
                meta[f"xnumel_{num}"] = int(extent) if static else None
                meta["split_numels"].append(
                    int(extent) if static
                    else f"{sub_kernel.split_axis[0].name}_numel_{num}"
                )
            else:
                meta[f"xnumel_{num}"] = 1
                meta["split_numels"].append(1)
            meta["no_split"].append(not sub_kernel.split_axis)

        if self.per_subkernel_blocks:
            meta["subkernel_grids"] = []
            for num, sub in enumerate(self.sub_kernels):
                axes = []
                for axis in sub.split_axis:
                    extent = V.graph.sizevars.simplify(axis.length)
                    if not isinstance(extent, (Integer, int)):
                        extent = f"{axis.name}_numel_{num}"
                    else:
                        extent = int(extent)
                    axes.append((extent, f"{axis.name.upper()}BLOCK_{num}"))
                meta["subkernel_grids"].append(axes)
        return meta
