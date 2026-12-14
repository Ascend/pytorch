# Copyright (c) 2026, Huawei Technologies Co., Ltd
#
# Licensed under the Apache-2.0 License (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/pytorch/pytorch/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Code generation for TE combo kernels and their members.

Members are pointwise; static same-shape reduction members are also
admitted behind ``te_combo_allow_reduction`` and emit their reduction
loop inside the per-tile dispatch (``is_combo_kernel`` keeps them on
the vector path, so no scalar accumulators cross the tile boundary).

Each member uses a local tile index and slot-specific range-tree names.
``TEComboKernel`` emits the shared dispatch over all members' tiles.
"""

import sympy

from torch._inductor.codegen.common import ArgName, ConstexprArg
from torch._inductor.codegen.simd import IterationRangesEntry, IterationRangesRoot
from torch._inductor.codegen.triton_combo_kernel import ComboKernel
from torch._inductor.codegen.triton_utils import config_of, signature_to_meta
from torch._inductor.runtime.hints import DeviceProperties
from torch._inductor.utils import IndentedBuffer, Placeholder
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet

from ..compat import IS_TRITON_36_PLUS
from ..device_props import _soc_version_no_init, get_npu_vector_core_count
from .triton import NPUTritonKernel


_TE_COMBO_MAX_R_TRIPS = 16

__all__ = ["NPUComboKernel", "TEComboSubKernel", "TEComboKernel"]


def te_combo_reduction_tile(numel, rnumel, itemsize, num_load, num_members):
    """Combo tile (xblock, r_block, num_warps) for same-shape reduction members.

    Candidates come from the standalone reduction formula (already shaped by
    the x/r ratio and over-tile rules); UB feasibility is re-checked with the
    member's real itemsize with strict < because the combo kernel has no
    autotuner to prune infeasible configs. Candidates whose per-tile r loop
    would exceed _TE_COMBO_MAX_R_TRIPS are dropped: the combo dispatch pays
    its prologue once per tile, so a thin-r tile multiplies that cost by the
    trip count (the standalone hugex anchors are exactly such tiles). The x
    width is then shrunk until the combined tile space fills the vector cores.
    """
    if numel <= 0 or rnumel <= 0:
        # Degenerate reduction (empty tensor): the standalone formula's
        # ratio math is undefined here (log2 of a zero ratio) - route the
        # caller to the standalone fallback.
        return None
    from ..npu_triton_heuristics import (
        _NPU_UB_CAPACITY_BYTES,
        _NPU_UB_OVERHEAD_FACTOR,
        _red_formula_configs,
    )

    buffers = max(2, num_load + 2)
    ub_cap = max(
        1, _NPU_UB_CAPACITY_BYTES // (itemsize * buffers * _NPU_UB_OVERHEAD_FACTOR)
    )
    configs = _red_formula_configs(
        {"x": numel, "r0_": rnumel}, {}, {"num_load": num_load, "num_reduction": 1}
    )
    pairs = [
        (c.kwargs["XBLOCK"], c.kwargs["R0_BLOCK"], c.num_warps)
        for c in configs
        if c.kwargs["XBLOCK"] * c.kwargs["R0_BLOCK"] < ub_cap
        and -(-rnumel // c.kwargs["R0_BLOCK"]) <= _TE_COMBO_MAX_R_TRIPS
    ]
    if not pairs:
        # No candidate fits the UB budget / r-trips cap: fabricating a thin
        # tile here would defeat the caller's core-utilization fallback (an
        # xblock=1 tile makes the programs-below-cores check always false).
        # Return None so codegen_combo_kernel routes to the standalone
        # fallback.
        return None
    target = 2048 if itemsize <= 2 else 4096
    x, r, warps = max(pairs, key=lambda p: (min(p[0] * p[1], target), p[0], p[1]))
    while num_members * -(-numel // x) < get_npu_vector_core_count() and x > 1:
        x //= 2
    return x, r, warps

def _te_combo_rekey_entry(
    tree: IterationRangesRoot,
    node: IterationRangesEntry,
    old_symbol: sympy.Symbol,
) -> None:
    """Update the symbol maps populated by ``tree.lookup`` after renaming.

    ``tree.nodes`` is keyed by the index expression, which does not change.
    Other generated names are derived from ``node.name`` after this call.
    """
    new_symbol = node.symbol()
    if old_symbol == new_symbol:
        return

    range_tree_nodes = V.kernel.range_tree_nodes
    range_tree_nodes.pop(old_symbol, None)
    range_tree_nodes[new_symbol] = node

    # Find the entry registered by lookup; do not rely on its position.
    for i in range(len(tree.var_list) - 1, -1, -1):
        if tree.var_list[i] == old_symbol:
            tree.var_list[i] = new_symbol
            break

    if old_symbol in tree.var_ranges:
        tree.var_ranges[new_symbol] = tree.var_ranges.pop(old_symbol)


def _te_combo_suffix_tree(tree: IterationRangesRoot, num: int) -> None:
    """Suffix range-tree entries as ``lookup`` creates them.

    Keep ``tree.prefix`` unchanged because axis selection depends on it.
    Entries are created lazily, so the hook is installed before body codegen.
    """
    original = tree.lookup
    if getattr(original, "_te_combo_suffixed", False):
        # Avoid wrapping lookup twice and appending the slot suffix twice.
        return

    def lookup(divisor, length):
        known = len(tree.nodes)
        node = original(divisor, length)
        if len(tree.nodes) == known:
            # Existing entries already have their slot suffix.
            return node

        old_symbol = node.symbol()
        # set_name() replaces codegen(), which reduction entries still need
        # to emit their index assignment. Rename directly and clear its cache.
        node.name = f"{node.name}_{num}"
        node.codegen.cache_clear()
        _te_combo_rekey_entry(tree, node, old_symbol)
        return node

    lookup._te_combo_suffixed = True  # type: ignore[attr-defined]
    tree.lookup = lookup  # type: ignore[method-assign]


def _te_combo_suffix_nodes(kernel: NPUTritonKernel, num: int) -> None:
    """Install slot-specific naming on the member's range trees."""
    for tree in kernel.range_trees:
        _te_combo_suffix_tree(tree, num)


class TEComboSubKernel(NPUTritonKernel):
    """A TE pointwise kernel using slot-specific names and local tile indices."""

    _npu_is_te_combo_subkernel = True

    def __init__(self, *args, **kwargs):
        self._combo_num = None
        self._combo_local_tile = None
        super().__init__(*args, **kwargs)

    def set_combo_slot(self, num: int, local_tile_name: str) -> None:
        """Bind the member's slot before its range-tree entries are created."""
        self._combo_num = num
        self._combo_local_tile = local_tile_name
        _te_combo_suffix_nodes(self, num)

    def iteration_ranges_get_pid(self, entry: IterationRangesRoot) -> str:
        """Use the member-local tile for linearized combo dispatch."""
        if self._combo_local_tile is not None and self._npu_linearize:
            return self._combo_local_tile
        return super().iteration_ranges_get_pid(entry)


def _soc_supports_noinline_pointers() -> bool:
    """Whether the current SoC can legalize pointers in noinline device calls.

    triton-ascend 3.6.0 lowers noinline pointer arguments on 910B / 910_95
    (soc < 260), but Ascend950 (soc >= 260, compile-on-910-95=true) still fails
    TTIR->LinalgIR with ``memref<?xf32> -> !tt.ptr<f32>`` for every dtype.
    A ``None`` SoC (e.g. CPU-only unit tests) is allowed; a failed driver
    query fails closed and returns ``False``.
    """
    try:
        soc = _soc_version_no_init()
    except Exception:
        return False
    return soc is None or soc < 260


def _triton_supports_noinline_pointers() -> bool:
    """Whether this SoC + triton-ascend can lower a noinline body taking pointers.

    The per-subkernel-block path emits one device function per member, and a
    pointwise member's signature is pointers plus scalars. Up to triton-ascend
    3.2.2 that call does not survive TTIR->LinalgIR:

        failed to legalize unresolved materialization
          from ('memref<?xf32>') to '!tt.ptr<f32>'
        'tt.call' op ... does not reference a valid function

    Measured on 3.2.2 with a body doing nothing but ``load -> store``, so the
    failure is a property of the call shape, not of the ops inside.

    Probed by capability rather than version: the 3.2.2 wheel reports
    ``triton.__version__ == '3.2.0'`` while its dist metadata says 3.2.2.
    ``_is_non_scalar_tensor`` is the guard 3.6.0 added when it began admitting
    block values to noinline calls, and Ascend950 is gated out separately.
    """
    if not _soc_supports_noinline_pointers():
        return False
    try:
        import triton.compiler.code_generator as code_generator
    except ImportError:
        return False
    return hasattr(code_generator, "_is_non_scalar_tensor")


class NPUComboKernel(ComboKernel):
    """Add the linearize preamble to upstream generic combo sub-kernels.

    Upstream already assigns one local tile to each program.  Unlike standalone
    NPU kernels, generic combos therefore must not add another 40-core group
    loop: ``pid_offset`` (or ``local_pid`` for per-subkernel blocks) is the tile
    index, and the linearized body's loop variable is zero.
    """

    def __init__(self, *args, **kwargs) -> None:
        if (
            kwargs.get("per_subkernel_blocks")
            and not _triton_supports_noinline_pointers()
        ):
            # Demote before super().__init__ so upstream initialization sees
            # the same inline dispatch mode as the sub-kernels.
            kwargs = dict(kwargs)
            kwargs["per_subkernel_blocks"] = False
        super().__init__(*args, **kwargs)
        if self.per_subkernel_blocks and not _triton_supports_noinline_pointers():
            # Positional-argument fallback when constructed outside
            # _build_combo_kernel.
            self.per_subkernel_blocks = False

    def _can_share_body(self, heuristics_list):
        if any(sub._npu_linearize for sub in self.sub_kernels):
            # Each linearized member needs its own range-tree preamble.
            return False
        return super()._can_share_body(heuristics_list)

    def _prepare_noinline_sub_kernel_calls(self):
        super()._prepare_noinline_sub_kernel_calls()
        for sub, call in zip(self.sub_kernels, self.noinline_sub_kernel_calls):
            if sub._npu_linearize:
                # The upstream dispatcher computes local_pid in the main kernel;
                # pass it into the device function for the linearized body.
                call.params.append(ArgName("local_pid"))
                call.call_args.append("local_pid")
                call.signature_key += (("dispatch", "local_pid"),)

    def _codegen_sub_kernel_bodies(self):
        sub_kernel_codes = super()._codegen_sub_kernel_bodies()
        for sub, sub_code in zip(self.sub_kernels, sub_kernel_codes):
            if not sub._npu_linearize:
                continue
            body = IndentedBuffer()
            body.writeline(
                f"group_base = {'local_pid' if self.per_subkernel_blocks else 'pid_offset'}"
            )
            body.writeline("i = 0")
            for tree in sub.range_trees:
                if tree.is_reduction or tree.is_loop:
                    continue
                if not hasattr(tree, "pre_loop_code"):
                    raise AssertionError(
                        "generic combo member has no linearized header"
                    )
                body.splice(tree.pre_loop_code)
            body.splice(sub_code.body)
            sub_code.body = body
        return sub_kernel_codes


class TEComboKernel(ComboKernel):
    """Assemble linearized TE members over one concatenated tile space."""

    def __init__(self, xblock: int, num_warps: int = 8):
        super().__init__(TEComboSubKernel, enable_autotune=False)
        self.xblock = xblock
        self.num_warps = num_warps

    def codegen_kernel(self, name=None):
        if len(self.sub_kernels) < 2:
            raise AssertionError("TE combo needs at least two members")

        code = IndentedBuffer()
        code.splice(NPUTritonKernel.gen_common_triton_imports())
        code.splice(self.sub_kernels[0].gen_triton_ext_imports())
        seen_helpers = OrderedSet()
        for sub in self.sub_kernels:
            for helper in sub.helper_functions:
                if helper not in seen_helpers:
                    code.writeline("")
                    code.splice(helper)
                    seen_helpers.add(helper)

        argdefs, _, signature, _ = self.args.python_argdefs()
        self.triton_meta = {
            "signature": signature_to_meta(
                signature, size_dtype=self.sub_kernels[0].index_dtype,
                argdefs=argdefs,
            ),
            "device": DeviceProperties.create(V.graph.get_current_device_or_throw()),
            "constants": {},
            "mix_mode": "aiv",
            "configs": [config_of(signature)],
        }
        if IS_TRITON_36_PLUS:
            signature.append(ConstexprArg("XBLOCK"))
        argdefs.append(ArgName("XBLOCK", is_constexpr=True))

        counts = []
        for sub in self.sub_kernels:
            free_nodes = [
                node for tree in sub.range_trees
                if not tree.is_reduction and not tree.is_loop
                for node in tree.nodes.values()
                if node.name not in tree.tree_node_mapping
            ]
            count = 1
            for node in free_nodes:
                length = int(node.length)
                count *= (length + min(length, self.xblock) - 1) // min(length, self.xblock) if length else 0
            counts.append(count)
        offsets = []
        total = 0
        for count in counts:
            offsets.append(total)
            total += count

        self.inductor_meta = {
            "grid_type": "Grid1D",
            "autotune_hints": set(),
            "kernel_name": str(Placeholder.DESCRIPTIVE_NAME),
            "mutated_arg_names": [],
            "optimize_mem": V.graph.is_inference or V.graph.is_backward,
            "no_x_dim": False,
            "num_load": sum(sub.num_load for sub in self.sub_kernels),
            "num_reduction": sum(
                1 for sub in self.sub_kernels if sub.inside_reduction
            ),
            "npu_num_x_nodes": sum(len(sub._npu_free_blocks_names()) for sub in self.sub_kernels),
            "npu_linearize": False,
            "te_combo_meta": {
                "combo_num_kernels": len(self.sub_kernels),
                "combo_tile_offsets": offsets,
                "combo_tile_counts": counts,
                "combo_no_x_dim": [sub.no_x_dim for sub in self.sub_kernels],
                "combo_dynamic_args": [],
                "combo_dispatch_kind": "group_dispatch",
                "combo_xblock": self.xblock,
                "combo_num_warps": self.num_warps,
            },
            **NPUTritonKernel.inductor_meta_common(),
        }
        kernel_name = name or str(Placeholder.KERNEL_NAME)
        size_hints = {"x": max(1, total * self.xblock)}
        code.splice(
            f"@npu_triton_heuristics.foreach(size_hints={size_hints!r}, "
            f"filename=__file__, triton_meta={self.triton_meta!r}, "
            f"inductor_meta={self.inductor_meta!r})\n@triton.jit"
        )
        code.writeline(
            f"def {kernel_name}({', '.join(arg.full_name() for arg in argdefs)}):"
        )
        with code.indent():
            # Reduction members keep their own r-block constants; admission
            # requires identical tiling, so one shared define is unambiguous.
            r_blocks = {}
            for sub in self.sub_kernels:
                for axis_name, block in getattr(sub, "_combo_r_blocks", {}).items():
                    r_blocks.setdefault(axis_name, block)
            for axis_name, block in sorted(r_blocks.items()):
                code.writeline(f"{axis_name.upper()}BLOCK: tl.constexpr = {block}")
            # the member's r0 root is created during codegen_body, so the
            # static reduction numel must come from the admission stash
            for sub in self.sub_kernels:
                rnumel = getattr(sub, "_combo_r_numel", None)
                if rnumel is not None:
                    code.writeline(f"r0_numel = {rnumel}")
                    break
            code.writeline(f"total_thread = {get_npu_vector_core_count()}")
            code.writeline("group_id = tl.program_id(0)")
            for old, new in self.args.aliases():
                code.writeline(f"{old} = {new}")
            for num, sub in enumerate(self.sub_kernels):
                for tree in sub.range_trees:
                    if tree.is_loop:
                        continue
                    if not hasattr(tree, "pre_loop_code"):
                        raise AssertionError("TE combo member has no linearized header")
                    code.splice(tree.pre_loop_code)
                blocks = sub._npu_emit_total_blocks(code, f"num_blocks_{num}")
                if blocks != f"num_blocks_{num}":
                    code.writeline(f"num_blocks_{num} = {blocks}")
                code.writeline(
                    f"S_{num + 1} = "
                    f"{'0' if num == 0 else f'S_{num}'} + num_blocks_{num}"
                )
            code.writeline(f"tiles_per_core = S_{len(self.sub_kernels)} // total_thread")
            code.writeline(f"core_tail = S_{len(self.sub_kernels)} % total_thread")
            code.writeline("group_size = tiles_per_core + (group_id < core_tail)")
            code.writeline("group_base = group_id * tiles_per_core + tl.minimum(group_id, core_tail)")
            code.writeline("for i in range(group_size):")
            with code.indent():
                code.writeline("tile = group_base + i")
                for num, sub in enumerate(self.sub_kernels):
                    lo = "0" if num == 0 else f"S_{num}"
                    code.writeline(
                        f"{'if' if num == 0 else 'elif'} tile < S_{num + 1}:"
                    )
                    with code.indent():
                        code.writeline(f"local_tile_{num} = tile - {lo}")
                        sub.codegen_prologue(sub.body)
                        sub.codegen_body()
                        sub._filter_pdl(sub.body)
                        code.splice(sub.body)
        return code.getvalue()

    def call_kernel(self, name):
        # The TE launcher takes its grid from te_combo_meta, not the upstream
        # CUDA dispatch_class.
        _, call_args, _, arg_types = self.args.python_argdefs()
        V.graph.wrapper_code.generate_kernel_call(
            name, call_args, triton=True, arg_types=arg_types,
            triton_meta=self.triton_meta, inductor_meta=self.inductor_meta,
        )
