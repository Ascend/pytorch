import io
import math
import re
import tokenize
from typing import Any, Optional

from sympy import Integer
from torch._inductor import config
from torch._inductor.codegen.common import ArgName, ConstexprArg, SizeArg
from torch._inductor.codegen.triton import HelperFunctions, TritonKernel
from torch._inductor.codegen.triton_combo_kernel import ComboKernel
from torch._inductor.codegen.triton_utils import (
    config_of,
    equal_1_arg_indices,
    signature_to_meta,
)
from torch._inductor.runtime.hints import DeviceProperties
from torch._inductor.utils import cache_on_self, IndentedBuffer, Placeholder, triton_version_uses_attrs_dict
from torch._inductor.virtualized import V

from ..runtime.combo_grid import SequentialComboDispatch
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
        self.helper_functions = HelperFunctions()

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

    def create_sub_kernel(self, sub_kernel):
        # Full Root entries already consumed IDs during kernel construction. A
        # branch's subsequent range lookups must continue that same sequence.
        entry_ids = sub_kernel.iter_vars_count
        super().create_sub_kernel(sub_kernel)
        sub_kernel.iter_vars_count = entry_ids
        sub_kernel.helper_functions = self.helper_functions
        return sub_kernel

    def select_heuristics(self, sub_kernel: TritonKernel) -> tuple[str, dict[str, int]]:
        return sub_kernel._get_heuristic(), sub_kernel.get_size_hints()

    def select_dispatch_strategy(self) -> None:
        if self.dispatch_class is None:
            self.dispatch_class = SequentialComboDispatch

    @staticmethod
    def _partition_by_numel(nodes, kernel_map):
        """Separate extreme static iteration sizes without changing block ABI."""
        numels = {}
        for node in nodes:
            axes = kernel_map[node].ordered_entries()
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
        partitions = ComboKernel.horizontal_partition(
            nodes, triton_scheduling, node_info_map, custom_algorithm
        )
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
                        (axis.name, axis.root.grid_dim, axis.root.tensor_dim, axis.root.plan.traversal)
                        for axis in kernel.ordered_entries()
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

    def _branch_grid(self, num, sub_kernel):
        suffix = f"_{num}" if self.per_subkernel_blocks else ""
        return [
            (self._numel_value(axis, num), f"{axis.name.upper()}BLOCK{suffix}")
            for axis in sub_kernel.split_axis
        ]

    @staticmethod
    def _numel_value(axis, num):
        extent = V.graph.sizevars.simplify(axis.length)
        return int(extent) if isinstance(extent, (int, Integer)) else f"{axis.name}_numel_{num}"

    def _codegen_branch(self, sub_kernel, num) -> str:
        branch = IndentedBuffer()
        SequentialComboDispatch.codegen_local_pids(branch, self._branch_grid(num, sub_kernel))
        for axis in sub_kernel.ordered_entries():
            branch.writeline(f"{axis.name}_numel = {self._numel_value(axis, num)}")
        # The linear kernel emits Root numel aliases, fixed whole tiles and
        # reduction constants, then finalizes LoopEmitter in both launch modes.
        sub_kernel.codegen_static_numels(branch)
        sub_kernel.codegen_body()
        branch.splice(sub_kernel.body)
        source = branch.getvalue()
        if self.per_subkernel_blocks:
            names = [f"{axis.name.upper()}BLOCK" for axis in sub_kernel.split_axis]
            names.extend(sub_kernel.autotune_tile_args())
            if names:
                pattern = r"\b(?:" + "|".join(map(re.escape, names)) + r")\b"
                source = re.sub(pattern, lambda match: f"{match.group()}_{num}", source)
        return source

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
        can_use_32bit = all(k.index_dtype == "tl.int32" for k in self.sub_kernels)
        size_dtype = "tl.int32" if can_use_32bit else "tl.int64"
        self.select_dispatch_strategy()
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
        inductor_meta.pop("runtime_grid_axes", None)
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

    # BLOCK and SUB_BLOCK definitions
    def add_numel_to_args(self, argdefs, signature):
        self._dynamic_axis_numels = []
        self.dynamic_shape_args.clear()
        for num, kernel in enumerate(self.sub_kernels):
            for axis in kernel.ordered_entries():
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
            suffix = f"_{num}" if num is not None else ""
            for name in member.autotune_tile_args():
                add_constexpr_arg(name + suffix)

    def get_block_args(self) -> list[SizeArg]:
        block_names = {}
        for num, sub_kernel in enumerate(self.sub_kernels):
            suffix = f"_{num}" if self.per_subkernel_blocks else ""
            for axis in sub_kernel.split_axis:
                block_names[f"{axis.name.upper()}BLOCK{suffix}"] = axis.length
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

        code = IndentedBuffer()

        code.splice(self.triton_kernel_cls.gen_common_triton_imports())
        if config.benchmark_combo_kernel:
            code.splice(self.imports_for_benchmark_kernel())

        for helper in self.helper_functions:
            code.writeline("")
            code.splice(helper)

        self._sync_removed_outputs()
        argdefs, _, signature, _ = self.args.python_argdefs()
        argdefs = self.add_numel_to_args(argdefs, signature)
        self.add_autotune_args(self.sub_kernels[0], argdefs, signature)

        member_bodies = []
        for i, member in enumerate(self.sub_kernels):
            # Resolve deferred stores against this member and use the same
            # Root layout for independent autotuning and the final dispatch.
            with V.set_kernel_handler(member):
                member_bodies.append(self._codegen_branch(member, i))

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
            for old, new in self.args.aliases():
                code.writeline(f"{old} = {new}")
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
        return {
            "num_kernels": len(self.sub_kernels),
            "subkernel_grids": [
                self._branch_grid(num, sub) for num, sub in enumerate(self.sub_kernels)
            ],
        }
