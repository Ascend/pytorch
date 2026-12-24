from __future__ import annotations

import contextlib

from torch._inductor.codegen.common import DeferredLine
from torch._inductor.utils import IndentedBuffer
from torch.utils._sympy.functions import CeilDiv

from .codegen_contracts import ExecutionPlan


class LoopEmitter:
    """Place planned kernel fragments in their spatial and reduction scopes."""

    def __init__(self, execution: ExecutionPlan):
        self.execution = execution
        self._state = "collecting"
        self._tile = IndentedBuffer()
        roots = {root.axis_id: root for root in execution.roots}
        ordered = tuple(roots[axis] for axis in execution.loop_order) + tuple(
            root for root in execution.roots if root.traversal == "whole"
        )
        self._spatial = tuple(root for root in ordered if root.role == "spatial")
        self._reduction = tuple(root for root in ordered if root.role == "reduction")
        self._has_reduction_loop = any(root.traversal == "loop" for root in self._reduction)

    @property
    def collecting(self):
        return self._state == "collecting"

    def begin_codegen(self):
        if not self.collecting:
            raise RuntimeError(f"cannot begin loop emission in state {self._state}")
        self._state = "emitting"

    def abort(self, kernel):
        self._state = "aborted"
        self._tile.clear()
        for fragment in (
            kernel.body, kernel.indexing_code, kernel.loads, kernel.compute,
            kernel.stores, kernel.post_loop_combine, kernel.post_loop_store,
        ):
            fragment.clear()
        kernel.inside_reduction = kernel.features.is_reduction()

    def _entries(self, kernel):
        return {
            root.axis_id: kernel.range_tree_nodes[symbol]
            for root, symbol in zip(
                self.execution.roots, kernel._planned_entry_symbols, strict=True
            )
        }

    @staticmethod
    def _pointer_advancements(kernel, tree):
        # PyTorch 2.16.0 (#204281) removed IterationRanges.symt and changed
        # pointer_advancements from a defaultdict keyed by tree.symt (SymT)
        # to a sparse dict keyed by tree.prefix (str).
        key = getattr(tree, "symt", tree.prefix)
        return kernel.pointer_advancements.get(key, {})

    @staticmethod
    @contextlib.contextmanager
    def _axis_scope(kernel, body, roots, entries):
        with contextlib.ExitStack() as scope:
            for root in roots:
                entry = entries[root.axis_id]
                name = entry.name
                if root.traversal == "loop":
                    body.writeline(f"for loop_{name} in range(loops_{name}):")
                    scope.enter_context(body.indent())
                elif root.traversal == "scalar":
                    if root.grid_dim is None:
                        bounds = f"{name}_numel"
                    else:
                        offset = f"{name}_offset"
                        bounds = f"{offset}, min({offset} + {name.upper()}BLOCK, {name}_numel)"
                    body.writeline(f"for scalar_{name} in range({bounds}):")
                    scope.enter_context(body.indent())
                if root.tensor_dim is not None:
                    LoopEmitter._emit_coordinate(kernel, body, root, entry)
                else:
                    # Scalar traversal still needs a tensor coordinate matching
                    # the value rank, as in the community no_x_dim path.
                    coordinate = kernel.iteration_ranges_scalar_code(entry.root, f"scalar_{name}")
                    body.writeline(f"{name} = {coordinate}")
                    body.writeline(f"{root.prefix}index = {name}")
                    body.writeline(f"{root.prefix}offset = scalar_{name}")
            yield
            if not kernel.pointer_advancements:
                return
            loop_roots = [root for root in roots if root.role == "reduction" and root.traversal == "loop"]
            for level, root in reversed(list(enumerate(loop_roots))):
                tree = entries[root.axis_id].root
                with body.indent(offset=level + 1 - len(loop_roots)):
                    for pointer, advancement in LoopEmitter._pointer_advancements(kernel, tree).items():
                        # The inner loop already advanced this pointer. Rewind
                        # its complete traversal before stepping the outer Root.
                        if level + 1 < len(loop_roots):
                            inner = entries[loop_roots[level + 1].axis_id].root
                            previous = LoopEmitter._pointer_advancements(kernel, inner).get(pointer)
                            if previous is not None:
                                count = CeilDiv(inner.numel, inner.block_size())
                                advancement = [
                                    current - step * count
                                    for current, step in zip(advancement, previous)
                                ]
                        body.writeline(DeferredLine(
                            kernel.block_ptr_to_buffer[pointer],
                            f"{pointer} = tl.advance({pointer}, {kernel.index_to_str(advancement)})",
                        ))

    @staticmethod
    def _emit_header(body, root, entry, index_cast):
        name = entry.name
        block = f"{name.upper()}BLOCK"
        tile = f"{block}_SUB"
        if root.grid_dim is not None:
            pid = f"tl.program_id({root.grid_dim})"
            pid = entry.root.pid_cache.get(pid, pid)
            body.writeline(f"{name}_offset = {pid}{index_cast} * {block}")
        if root.tensor_dim is not None:
            body.writeline(f"base_{name}= tl.arange(0, {tile}){index_cast}")
            if root.traversal == "loop":
                extent = block if root.grid_dim is not None else f"{name}_numel"
                body.writeline(f"loops_{name} = ({extent} + {tile} - 1) // {tile}")

    @staticmethod
    def _emit_coordinate(kernel, body, root, entry):
        name = entry.name
        block = f"{name.upper()}BLOCK"
        offset = "0"
        if root.traversal == "loop":
            offset = f"loop_{name} * {block}_SUB"
        if root.grid_dim is not None:
            offset = f"{name}_offset + {offset}"
        body.writeline(f"{root.prefix}offset = {offset}")
        index = f"{root.prefix}offset + base_{name}"
        direction = ""
        if kernel.triton_tensor_ndim() > 1:
            direction = kernel.indexing_size_str(root.tensor_dim)
            body.writeline(f"{name}_index_1d = {index}")
            index = f"{name}_index_1d"
        body.writeline(f"{name} = {index}{direction}")
        body.writeline(f"{root.prefix}index = {name}")
        if not kernel._has_constant_mask(entry.root):
            upper = f"{name}_numel"
            if root.grid_dim is not None:
                upper = f"min({block}+{name}_offset, {upper})"
            mask = f"{name}_mask"
            if direction:
                body.writeline(f"{mask}_1d = {index} < {upper}")
                body.writeline(f"{mask} = {mask}_1d{direction}")
            else:
                body.writeline(f"{mask} = {name} < {upper}")

    @contextlib.contextmanager
    def post_reduction(self, kernel):
        self.flush(kernel)
        kernel.inside_reduction = False
        try:
            yield
            self.flush(kernel)
        finally:
            kernel.inside_reduction = True

    def flush(self, kernel):
        if self._state == "aborted":
            raise RuntimeError("cannot flush an aborted loop emitter")
        main = (kernel.loads, kernel.compute, kernel.stores)
        completion = (kernel.post_loop_combine, kernel.post_loop_store)
        has_main = any(main)
        if self.collecting:
            if has_main or any(completion):
                raise RuntimeError("planned kernel has pending math during index collection")
            return
        # After finish(), body holds the assembled function, not a pending tile.
        if self._state == "finished":
            if has_main or any(completion) or kernel.indexing_code:
                raise RuntimeError("cannot emit new fragments after loop completion")
            return
        has_math = has_main or any((*completion, kernel.body, kernel.indexing_code))
        if not has_math:
            return

        entries = self._entries(kernel)
        reduction = self._reduction if kernel.inside_reduction else ()
        whole = tuple(root for root in reduction if root.traversal == "whole")
        loops = tuple(root for root in reduction if root.traversal != "whole")
        try:
            with self._axis_scope(kernel, self._tile, whole, entries):
                self._tile.splice(kernel.body)
            with self._axis_scope(kernel, self._tile, loops, entries):
                if reduction:
                    kernel.codegen_reduction_indices(self._tile)
                self._tile.splice(kernel.indexing_code)
                for fragment in main:
                    self._tile.splice(fragment)
            for fragment in completion:
                self._tile.splice(fragment)
            if reduction and self._has_reduction_loop:
                kernel.cse.invalidate(kernel.outside_loop_vars)
                for root in loops:
                    entries[root.axis_id].root.cache_clear()
        except BaseException:
            self.abort(kernel)
            raise

        for fragment in (*main, *completion, kernel.body, kernel.indexing_code):
            fragment.clear()

    def finish(self, kernel, *, index_cast=""):
        self.flush(kernel)
        if self._state != "emitting":
            return
        if not self._tile:
            self._state = "finished"
            return
        try:
            entries = self._entries(kernel)
            body = IndentedBuffer()
            for root in self.execution.roots:
                self._emit_header(body, root, entries[root.axis_id], index_cast)
            with self._axis_scope(kernel, body, self._spatial, entries):
                body.splice(self._tile)
            kernel.body = body
        except BaseException:
            self.abort(kernel)
            raise
        self._tile.clear()
        self._state = "finished"
