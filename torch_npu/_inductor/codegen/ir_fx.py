import typing
from collections.abc import Sequence
from typing import (
    Any,
    Callable,
    Union,
    Optional,
)
from unittest.mock import patch

import sympy
import torch
from sympy import Expr
from torch._inductor import config
from torch._inductor import ir
from torch._inductor.ir import TensorBox
from torch._inductor.virtualized import ops, OpsValue, V
from torch.utils._ordered_set import OrderedSet

from ..lowering import (
    fetch_graphs,
    merge_traced_graphs,
    node_id,
    clone,
    create_fake_input,
    subtract_graph
)
from ..lowering_common import TracedGraph
from ..lowering_fx import _boundary_graph_for_input, _boundary_graph_for_view

def _patch_loops_get_name(self):
    return self.node_name

def _patch_loops_get_traced_graph(self):
    return getattr(self, "traced_graph", None)

@classmethod
def _patch_loops_create(cls, *args, **kwargs):
    origin_node = kwargs.pop("origin_node", None)
    traced_graph = kwargs.pop("traced_graph", None)
    node_name = kwargs.pop("node_name", None)
    tb = kwargs.pop("traceback", None)
    r = cls(*args, **kwargs)
    # Need to explicitly set origin_node here to propagate it down.
    # todo(chilli): I think it would be better for IRNode to directly set
    # origin_node
    r._post_init_setattr("origin_node", origin_node)
    r._post_init_setattr("traceback", tb or r.traceback)
    r._post_init_setattr("traced_graph", traced_graph)
    r._post_init_setattr("node_name", node_name)
    return ir.TensorBox.create(r)

def _patch_pointwise_constant_to_device(self, device, traced_graph=None, node_name=None):
    """Move this to a given device. Requires that all reads are to constants."""
    loader = self.make_loader()
    loader = patch.object(ir.ConstantBuffer, "override_device", device)(loader)

    r = ir.Pointwise(device=device, dtype=self.dtype, inner_fn=loader, ranges=self.ranges)
    r._post_init_setattr("traced_graph", traced_graph)
    r._post_init_setattr("node_name", node_name)
    return r

@classmethod
def _patch_reduction_create(
        cls,
        device: torch.device,
        dst_dtype: torch.dtype,
        src_dtype: torch.dtype,
        inner_fn: Callable[..., Any],
        ranges: ir.Sequence[Expr],
        reduction_ranges: ir.Sequence[Expr],
        reduction_type: str,
        reduction_hint: ir.ReductionHint = ir.ReductionHint.DEFAULT,
        input_node: Optional[ir.IRNode] = None,
        traced_graph=None,
        node_name: str = None,
        strict_reduction: bool = False,
) -> ir.TensorBox:
    # strict_reduction selects the strict reduction layout inside the upstream
    # Reduction.create.  This traced variant builds the Reduction directly and
    # does not perform that selection, so the flag is accepted for signature
    # compatibility with upstream callers and intentionally not acted on.
    reduction_numel = V.graph.sizevars.simplify(ir.sympy_product(reduction_ranges))

    if reduction_numel == 0:
        # N.B. This is a hack to generate the literal of the given type
        # Ideally, we should be fixing `def constant` in triton.py
        # but it breaks due to hardcoded dtypes in other places
        def py_cnst(val: object) -> Union[bool, float, int]:
            if dst_dtype == torch.bool:
                return bool(val)
            elif dst_dtype.is_floating_point:
                if not isinstance(val, typing.SupportsFloat):
                    raise RuntimeError("assert val must support float conversion")
                return float(val)
            else:
                if not isinstance(val, typing.SupportsInt):
                    raise RuntimeError("assert val must support int conversion")
                return int(val)

        rtypes_to_inits = {
            "sum": py_cnst(0),
            "xor_sum": py_cnst(0),
            "prod": py_cnst(1),
            "any": py_cnst(0),
            # "all" is desugared to `!any(!val)`
        }

        if reduction_type not in rtypes_to_inits:
            raise RuntimeError(f"assert {reduction_type} not supported for zero-dimension tensors!")

        def const_fn(index: int) -> ir.OpsValue:
            return ops.constant(rtypes_to_inits[reduction_type], dst_dtype)

        return ir.Pointwise.create(
            device=device,
            dtype=src_dtype,
            inner_fn=const_fn,
            ranges=list(ranges),
            traced_graph=traced_graph,
            node_name=node_name
        )

    if reduction_numel == 1:
        # this reduction is actually a pointwise op
        if reduction_type in ("argmin", "argmax"):

            def fn(index: int) -> ir.OpsValue:
                return ops.constant(0, dst_dtype)

        else:

            def fn(index: int) -> ir.OpsValue:
                reduction_index = [sympy.S.Zero for _ in reduction_ranges]
                return inner_fn(index, reduction_index)

        return ir.Pointwise.create(
            device=device, dtype=dst_dtype, inner_fn=fn, ranges=ranges,
            traced_graph=traced_graph,
            node_name=node_name
        )

    if (
            isinstance(reduction_numel, ir.Integer)
            and V.graph.sizevars.optimization_hint(reduction_numel)
            < config.unroll_reductions_threshold
            and (ir.sympy_product(ranges) != 1 or ir.is_gpu(device.type))
    ):
        # NB: This works around pytorch issues 140457
        # since turning reductions into pointwise ops can exacerbate this problem
        return ir.Pointwise.create(
            device=device,
            dtype=dst_dtype,
            inner_fn=cls._unroll_reduction_fn(
                inner_fn, reduction_ranges, reduction_type, src_dtype
            ),
            ranges=ranges,
            traced_graph=traced_graph,
            node_name=node_name
        )

    # triton doesn't support reduce to single element well, so break it up
    hint, split = cls.num_splits(
        device,
        dst_dtype,
        src_dtype,
        inner_fn,
        ranges,
        reduction_ranges,
        reduction_type,
        reduction_numel,
        input_node,
    )
    # intermediate reduction in split can contain complex indexing,
    # and num_splits will fail to correctly set the hint
    # reuse the passed hint if available
    if reduction_hint == ir.ReductionHint.DEFAULT:
        reduction_hint = hint
    if split == -1:
        if input_node is None:
            raise RuntimeError("assert input_node cannot be None")
        new_ranges, new_reduction_ranges = ir.extract_input_node_reduction_ranges(
            input_node
        )
        if new_ranges is None:
            raise RuntimeError("assert new_ranges cannot be None")
        if new_reduction_ranges is None:
            raise RuntimeError("assert new_reduction_ranges cannot be None")
        r = cls.create_multilayer_existing_ranges(
            device,
            dst_dtype,
            src_dtype,
            inner_fn,
            ranges,
            reduction_ranges,
            new_ranges,
            new_reduction_ranges,
            reduction_type,
            reduction_hint,
        )
        r._post_init_setattr("traced_graph", traced_graph)
        r._post_init_setattr("node_name", node_name)
        r.data.data._post_init_setattr("traced_graph", traced_graph)
        r.data.data._post_init_setattr("node_name", node_name)
        return r
    elif split > 1:
        # triton doesn't support reduce to single element well, so break it up
        r = cls.create_multilayer(
            device,
            dst_dtype,
            src_dtype,
            inner_fn,
            ranges,
            reduction_ranges,
            reduction_type,
            split,
            reduction_hint,
            traced_graph=traced_graph,
            node_name=node_name,
        )
        r._post_init_setattr("traced_graph", traced_graph)
        r._post_init_setattr("node_name", node_name)
        r.data.data._post_init_setattr("traced_graph", traced_graph)
        r.data.data._post_init_setattr("node_name", node_name)
        return r

    r = ir.Reduction(
        device=device,
        dtype=dst_dtype,
        inner_fn=inner_fn,
        ranges=ranges,
        reduction_ranges=reduction_ranges,
        reduction_type=reduction_type,
        src_dtype=src_dtype,
        reduction_hint=reduction_hint,
    )
    r._post_init_setattr("traced_graph", traced_graph)
    r._post_init_setattr("node_name", node_name)

    return ir.TensorBox.create(r)

def _patch_baseview_get_traced_graph(self):
    if hasattr(self, 'traced_graph') and self.traced_graph is not None:
        return self.traced_graph
    return self.data.get_traced_graph()

def _patch_base_view_get_reads(self):
    with patch.object(ir.FlexibleLayout, "allow_indexing", True):
        r = ir.extract_read_writes(
            self.make_loader(),
            self.get_size(),
        ).reads
    for md in r:
        if md.index.has(ir.ModularIndexing):
            if md.index.has(ir.FloorDiv):
                self.realize()
                return r
            else:
                for m in md.index.find(ir.ModularIndexing):
                    for arg in m.args:
                        if arg.has(ir.ModularIndexing):
                            self.realize()
                            return r
    return r

def has_buffer(inp):
    if not hasattr(inp, 'data'):
        return False
    if isinstance(inp.data, ir.Buffer):
        return True
    return has_buffer(inp.data)

def try_get_buffer(inp):
    if not hasattr(inp, 'data'):
        return False
    if isinstance(inp.data, ir.Buffer):
        return inp.data
    return try_get_buffer(inp.data)

def _patch_baseview_realize(self):
    if hasattr(self, 'traced_graph') and self.traced_graph is not None:
        r = self.data.realize()
        buffer = try_get_buffer(self)
        if not buffer:
            return r
        # Guard: buffer-level objects (MultiTemplateBuffer / TemplateBuffer /
        # ComputedBuffer etc.) have no .data attribute, so their traced_graph
        # cannot be retrieved for graph subtraction — forcing it raises
        # AttributeError and breaks compilation (observed with max-autotune +
        # multi-GEMM backends, where a view wraps a MultiTemplateBuffer).
        # Skip subtraction honestly: the view keeps the full traced_graph, so
        # downstream FX recompute uses the real inputs and comparison accuracy
        # is unaffected. Matches the same guard in
        # ascend_npu_ir/npu/inductor_patch/ir.py.
        if isinstance(buffer, (ir.MultiOutput, ir.InputBuffer, ir.ConcatKernel,
                               ir.ExternKernelOut, ir.MultiTemplateBuffer)) or \
                not hasattr(buffer, 'data'):
            return r
        # A buffer may carry no usable traced_graph (stock-created None, or
        # stock Loops-family nodes without the attribute).  Skip subtraction:
        # the view keeps its own graph and the comparison stays exact.
        traced_graph = getattr(buffer.data, "traced_graph", None)
        if traced_graph is None:
            return r
        buf_name = buffer.get_name()
        new_traced_graph, placeholder = subtract_graph(self.traced_graph, traced_graph, node_name=buf_name)
        if placeholder is not None:
            placeholder.name = buf_name
            device = buffer.get_device()
            dtype = buffer.get_dtype()
            size = buffer.get_size()
            stride = buffer.get_stride()
            fake_input = create_fake_input(size, stride, device, dtype)
            placeholder.meta['val'] = fake_input
        self._post_init_setattr("traced_graph", new_traced_graph)
        return r
    else:
        return self.data.realize()

def _patch_baseview_realize_hint(self):
    if hasattr(self, 'traced_graph') and self.traced_graph is not None:
        r = self.data.realize_hint()
        buffer = try_get_buffer(self)
        if not buffer:
            return r
        # Guard, same as _patch_baseview_realize: buffer-level objects such as
        # MultiTemplateBuffer have no .data attribute and cannot be subtracted;
        # skip honestly to avoid an AttributeError breaking compilation.
        if isinstance(
            buffer,
            (ir.MultiOutput, ir.InputBuffer, ir.ConcatKernel, ir.ExternKernelOut, ir.MultiTemplateBuffer),
        ) or not hasattr(buffer, 'data'):
            return r
        # Same guard as _patch_baseview_realize.
        traced_graph = getattr(buffer.data, "traced_graph", None)
        if traced_graph is None:
            return r
        buf_name = buffer.get_name()
        new_traced_graph, placeholder = subtract_graph(self.traced_graph, traced_graph, node_name=buf_name)
        if placeholder is not None:
            placeholder.name = buf_name
            device = buffer.get_device()
            dtype = buffer.get_dtype()
            size = buffer.get_size()
            stride = buffer.get_stride()
            fake_input = create_fake_input(size, stride, device, dtype)
            placeholder.meta['val'] = fake_input
        self._post_init_setattr("traced_graph", new_traced_graph)
        return r
    else:
        return self.data.realize_hint()

def _patch_mark_reuse(self, users, **kwargs):
    if hasattr(self, 'traced_graph') and self.traced_graph is not None:
        r = self.data.mark_reuse(users, **kwargs)
        buffer = try_get_buffer(self)
        if not buffer:
            return r
        # Guard, same as _patch_baseview_realize: buffer-level objects such as
        # MultiTemplateBuffer have no .data attribute and cannot be subtracted;
        # skip honestly to avoid an AttributeError breaking compilation.
        if isinstance(
            buffer,
            (ir.MultiOutput, ir.InputBuffer, ir.ConcatKernel, ir.ExternKernelOut, ir.MultiTemplateBuffer),
        ) or not hasattr(buffer, 'data'):
            return r
        # Guard, same as _patch_baseview_realize: the buffer's data may carry
        # no traced_graph (stock Pointwise/Reduction have None; stock-built
        # Scan/Scatter lack the attribute) — skip subtraction honestly.
        traced_graph = getattr(buffer.data, "traced_graph", None)
        if traced_graph is None:
            return r
        buf_name = buffer.get_name()
        new_traced_graph, placeholder = subtract_graph(self.traced_graph, traced_graph, node_name=buf_name)
        if placeholder is not None:
            placeholder.name = buf_name
            device = buffer.get_device()
            dtype = buffer.get_dtype()
            size = buffer.get_size()
            stride = buffer.get_stride()
            fake_input = create_fake_input(size, stride, device, dtype)
            placeholder.meta['val'] = fake_input
        self._post_init_setattr("traced_graph", new_traced_graph)
        return r
    else:
        return self.data.mark_reuse(users, **kwargs)

@classmethod
def _patch_expandview_create(cls, x, new_size, traced_graph=None, node_name=None):
    new_size = cls._normalize_size(x, new_size)

    if ir.is_storage_and_layout(x):
        storage, old_layout = ir.as_storage_and_layout(x)
        skip = len(new_size) - len(old_layout.size)
        if skip < 0:
            raise RuntimeError(f"assert Internal error: skip must be non-negative, got {skip}")
        new_stride = [sympy.Integer(0)] * skip
        for stride, size in zip(old_layout.stride, old_layout.size):
            new_stride.append(
                stride
                if not V.graph.sizevars.shape_env.evaluate_expr(
                    sympy.Eq(size, 1), size_oblivious=True
                )
                else sympy.Integer(0)
            )
        new_layout = ir.FixedLayout(
            old_layout.device,
            old_layout.dtype,
            list(new_size),
            new_stride,
            old_layout.offset,
        )

        r = ir.ReinterpretView(data=storage, layout=new_layout)
        r._post_init_setattr("traced_graph", traced_graph)
        r._post_init_setattr("node_name", node_name)
        return r

    r = ir.ExpandView(data=x, size=new_size)
    r._post_init_setattr("traced_graph", traced_graph)
    r._post_init_setattr("node_name", node_name)

    return r

@classmethod
def _patch_permuteview_create(cls, x, dims, traced_graph=None, node_name=None):
    dims = cls._map_neg_dims(dims)
    if OrderedSet(dims) != OrderedSet(range(len(dims))):
        raise RuntimeError("assert OrderedSet(dims) != OrderedSet(range(len(dims)))")
    if ir.is_storage_and_layout(x):
        storage, old_layout = ir.as_storage_and_layout(x)
        new_layout = ir.FixedLayout(
            old_layout.device,
            old_layout.dtype,
            [old_layout.size[i] for i in dims],
            [old_layout.stride[i] for i in dims],
            old_layout.offset,
        )
        r = ir.ReinterpretView(data=storage, layout=new_layout)
        r._post_init_setattr("traced_graph", traced_graph)
        r._post_init_setattr("node_name", node_name)
        return r

    r = ir.PermuteView(data=x, dims=dims)
    r._post_init_setattr("traced_graph", traced_graph)
    r._post_init_setattr("node_name", node_name)
    return r

@classmethod
def _patch_view_create(cls, x, new_size, traced_graph=None, node_name=None):
    if not isinstance(new_size, (tuple, list)):
        raise RuntimeError("assert new_size must be tuple, list, or tuple")
    old_size, new_size = cls.resolve_negative_size(x.get_size(), new_size)
    # Skip pointless views
    if V.graph.sizevars.statically_known_list_equals(old_size, new_size):
        return x

    unbacked_symbols_in_sizes = False
    if (
            len(ir.free_unbacked_symbols(old_size)) > 0
            or len(ir.free_unbacked_symbols(new_size)) > 0
    ):
        unbacked_symbols_in_sizes = True

    if 0 in new_size:

        def fake_reindex(index):
            return tuple([0] * len(old_size))

        r = cls(data=x, size=list(new_size), reindex=fake_reindex)
        r._post_init_setattr("traced_graph", traced_graph)
        r._post_init_setattr("node_name", node_name)
        return r

    #  next: a new class for FixedTransferLayout that output layout is constrained by input layout
    elif (ir.is_contiguous_storage_and_layout(
            x) or unbacked_symbols_in_sizes):  # and not isinstance(x.data, ir.ReinterpretView):
        if unbacked_symbols_in_sizes and (not ir.is_contiguous_storage_and_layout(x)):
            # realize x; otherwise, the dynamic_reshape_indexer below will fail
            # due to the size_hint's inability to process unbacked SymInts
            x = ir.ExternKernel.realize_input(x)

        storage, old_layout = ir.as_storage_and_layout(x, want_contiguous=True)
        new_layout = ir.FixedLayout(
            old_layout.device,
            old_layout.dtype,
            new_size,
            ir.FlexibleLayout.contiguous_strides(new_size),
            old_layout.offset,
        )

        r = ir.ReinterpretView(data=storage, layout=new_layout)
        r._post_init_setattr("traced_graph", traced_graph)
        r._post_init_setattr("node_name", node_name)
        return r

    reindex = cls.dynamic_reshape_indexer(old_size, new_size)

    r = cls(data=x, size=list(new_size), reindex=reindex)
    r._post_init_setattr("traced_graph", traced_graph)
    r._post_init_setattr("node_name", node_name)
    return r

@classmethod
def _patch_sliceview_create(cls, x, dim, start, end, step=1, clamp=True, traced_graph=None,
                            node_name=None):  # next: crm, clamp=True
    step = sympy.expand(step)
    if not (isinstance(step, sympy.Expr) or step > 0):
        raise RuntimeError("assert step must be a sympy.Expr or a positive number")
    try:
        if start == 0 and end >= 2 ** 63 - 1 and step == 1:
            return x
    except TypeError:
        pass
    sizevars = V.graph.sizevars
    new_size = list(x.get_size())

    if clamp:
        start, end = cls.normalize_start_end(x, dim, start, end)

    new_size[dim] = ir.FloorDiv(end - start + (step - 1), step)

    if ir.is_storage_and_layout(x):
        # Fast path
        storage, old_layout = ir.as_storage_and_layout(x)
        new_stride = list(old_layout.stride)
        new_stride[dim] = new_stride[dim] * step
        new_layout = ir.FixedLayout(
            old_layout.device,
            old_layout.dtype,
            new_size,
            new_stride,
            old_layout.offset + old_layout.stride[dim] * start,
        )
        r = ir.ReinterpretView(data=storage, layout=new_layout)
        r._post_init_setattr("traced_graph", traced_graph)
        r._post_init_setattr("node_name", node_name)
        return r

    def reindex(index):
        if len(index) != len(new_size):
            raise RuntimeError(f"assert wrong ndim {index} {new_size}")
        index = list(index)
        index[dim] = index[dim] * step + start
        return index

    # redirect to a generic view
    r = ir.SliceView(data=x, size=new_size, reindex=reindex)
    r._post_init_setattr("traced_graph", traced_graph)
    r._post_init_setattr("node_name", node_name)
    return r

def _patch_buffer_get_traced_graph(self):
    # Consumers take the copy output as their argument: root their graph at a
    # placeholder named after it (layout copies preserve data).
    boundary = getattr(self, "copy_boundary_graph", None)
    if boundary is not None:
        return boundary
    producer = getattr(self, "data", None)
    is_copy_output = getattr(self, "is_copy_input_output", False) or (
        producer is not None and getattr(producer, "is_copy_input_output", False)
    )
    if not is_copy_output:
        return self.traced_graph
    try:
        name = self.get_name()
        if not name:
            return self.traced_graph
        boundary = TracedGraph()
        ph = boundary.graph.placeholder(name)
        ph.meta["val"] = create_fake_input(
            self.get_size(), self.get_stride(), self.get_device(), self.get_dtype()
        )
        boundary.last_node = ph
        self._post_init_setattr("copy_boundary_graph", boundary)
        ir.log.debug(
            "copy boundary graph attached: %s (fx recompute starts from the copy output)",
            name,
        )
        return boundary
    except Exception:
        return self.traced_graph

@classmethod
def _patch_concatkernel_create(cls, inputs, dim):
    device = inputs[0].get_device()
    dtype = inputs[0].get_dtype()
    new_size = list(inputs[0].get_size())
    offsets_start = [0]
    offsets_end = [new_size[dim]]
    if not (0 <= dim < len(new_size)):
        raise RuntimeError(f"assert dim ({dim}) must be between 0 and {len(new_size) - 1}")
    for i in range(1, len(inputs)):
        input_size = inputs[i].get_size()
        offsets_start.append(new_size[dim])
        if len(input_size) != len(new_size):
            raise RuntimeError(
                f"assert input_size and new_size is not same. Got {len(input_size)} vs {len(new_size)}")
        if inputs[i].get_dtype() != dtype:
            raise RuntimeError(f"assert Expected dtype {dtype}, but got {inputs[i].get_dtype()}")
        if inputs[i].get_device() != device:
            raise RuntimeError(f"assert Expected device {device}, but got {inputs[i].get_device()}")

        for j in range(len(new_size)):
            if j == dim:
                new_size[j] = new_size[j] + input_size[j]
            else:
                new_size[j] = V.graph.sizevars.check_equals_and_simplify(
                    new_size[j], input_size[j]
                )
        offsets_end.append(new_size[dim])

    output_stride = ir.FlexibleLayout.contiguous_strides(new_size)
    if config.comprehensive_padding:
        # Ensure the output stride matches the alignment requirements
        output_stride = ir.Layout._pad_strides(
            output_stride, new_size, inputs[0].dtype
        )
    # If any of the inputs is in CL format, use CL format for the output
    for i in range(len(inputs)):
        x = inputs[i]
        if ir.is_storage_and_layout(x):
            layout = x.get_layout()
            if (
                    isinstance(layout, ir.FixedLayout)
                    and layout.is_channels_last_contiguous(layout.size, layout.stride)
            ):
                # use CL stride for the output
                output_stride = ir.make_channels_last_strides_for(new_size)
                break

    any_input_is_storage_and_layout = any(ir.is_storage_and_layout(x) for x in inputs)
    fx_node_args = V.graph.current_node.args[0]
    if not isinstance(fx_node_args, list):
        raise RuntimeError("assert fx_node_args must be a list")
    # If any of the inputs has meta tensor and the meta tensor is in CL format, use CL format for the output
    if any_input_is_storage_and_layout is False and any(
            "val" in arg.meta
            and (
                arg.meta["val"].is_contiguous(memory_format=torch.channels_last)
                or arg.meta["val"].is_contiguous(memory_format=torch.channels_last_3d)
            )
            for arg in fx_node_args
    ):
        output_stride = ir.make_channels_last_strides_for(new_size)

    is_pinned = all(
        ir.is_storage_and_layout(x) and x.get_layout().is_pinned for x in inputs
    )
    concat_kernel = ir.ConcatKernel(
        name=None,
        layout=ir.FixedLayout(
            device=device,
            dtype=dtype,
            size=new_size,
            stride=output_stride,
            is_pinned=is_pinned,
        ),
        inputs=[],
    )

    kernel = ir.StorageBox(concat_kernel)
    op_names = []
    for i in range(len(inputs)):
        input_buffer = cls.realize_into(
            inputs[i],
            ir.SliceView.create(
                kernel, dim, offsets_start[i], offsets_end[i], clamp=False
            ),
        )
        concat_kernel.inputs.append(input_buffer)

        if isinstance(inputs[i].data, ir.BaseView):
            input_unwrapped = inputs[i].data.unwrap_view()
        else:
            input_unwrapped = inputs[i].data

        if (
                isinstance(input_unwrapped, ir.StorageBox)
                and input_unwrapped.is_input_buffer()
                and (dev := inputs[i].get_device()) is not None
                and ir.is_gpu(dev.type)
                and not ir.is_dynamic(input_buffer)
        ):
            op_names.append(input_buffer.get_operation_name())

    if len(op_names) > 1 and V.graph.has_feature(device, ir.BackendFeature.FOREACH):
        V.graph.register_operation_list(op_names)

    cat_inputs = [ir.TensorBox(ir.StorageBox(inp)) for inp in concat_kernel.inputs]
    input_graphs = fetch_graphs([cat_inputs])
    node_name = f'cat_{next(node_id)}'
    new_graph = merge_traced_graphs(input_graphs, torch.ops.aten.cat, node_name, dim=dim)

    concat_kernel._post_init_setattr("name", V.graph.register_buffer(concat_kernel))
    concat_kernel._post_init_setattr("inputs", cls.unwrap_storage(concat_kernel.inputs))
    concat_kernel._post_init_setattr("traced_graph", new_graph)
    concat_kernel._post_init_setattr("node_name", node_name)
    V.graph.register_operation(concat_kernel)

    return kernel

def _patch_concatkernel_get_traced_graph(self):
    return self.traced_graph

@classmethod
def _patch_concatkernel_realize_into(cls, src, dst):
    # Attempt to turn this into a ReinterpretView rather than assert.
    # This has concessions around layout, as as_storage_and_layout
    # can cause us to go from flexible to fixed layout.
    if not isinstance(dst, ir.ReinterpretView):
        if ir.is_storage_and_layout(dst):
            storage, layout = ir.as_storage_and_layout(dst)
            dst = ir.ReinterpretView(data=storage, layout=layout)
    if not isinstance(dst, ir.ReinterpretView):
        raise RuntimeError(f"assert Expected dst to be an instance of ir.ReinterpretView. Got: {dst}")
    if isinstance(src, ir.TensorBox):
        # unwrap a TensorBox
        return cls.realize_into(src.data, dst)
    if isinstance(src, ir.StorageBox):
        src.realize()
        # ExternKernelAlloc has specific requirements for output layout, should create a copy
        if not hasattr(src.data, "layout"):
            raise RuntimeError("assert src.data has no attribute 'layout'")
        if cls.can_realize_into_without_copy(src):
            src.data.layout = ir.NonOwningLayout(dst)
            return src.data
    pw = clone(src, memory_format=torch.contiguous_format)
    return cls.realize_into(pw, dst)

def _patch_externkernel_copy_input(x):
    traced_graph = x.get_traced_graph()
    node_name = x.get_name()
    if traced_graph is None:
        try:
            traced_graph = fetch_graphs([x])[0]
        except Exception:
            # fetch_graphs needs fixed strides; an unrealized Pointwise/
            # Reduction has a flexible layout and raises NotImplementedError.
            # Rebuild a view as base placeholder + view op when possible; the
            # plain placeholder remains the last-resort boundary.
            if not node_name:
                node_name = f"acc_boundary_input_{next(node_id)}"
            traced_graph = _boundary_graph_for_view(x, node_name)
            if traced_graph is None:
                traced_graph = _boundary_graph_for_input(x, node_name)
        node_name = f'getitem_{next(node_id)}'

    pw = ir.Pointwise.create(
        device=x.get_device(),
        dtype=x.get_dtype(),
        inner_fn=x.make_loader(),
        ranges=x.get_size(),
        origin_node=x.get_origin_node(),
        traceback=x.get_traceback(),
        traced_graph=traced_graph,
        node_name=node_name
    )
    pw.realize()
    # Re-root the stale graph, add an identity copy for dedup, and mark the
# producer node to serve consumers a boundary graph.  New graphs only.
    data = pw.data.data if isinstance(pw.data, ir.StorageBox) else pw.data
    out_name = data.get_name() if data is not None and hasattr(data, "get_name") else None
    producer_node = getattr(data, "data", None)
    if traced_graph is not None and out_name and producer_node is not None \
            and hasattr(producer_node, "_post_init_setattr"):
        buffer = try_get_buffer(x)
        if buffer is not None and hasattr(buffer, "get_name"):
            buf_name = buffer.get_name()
            graph_node_names = {nd.name for nd in traced_graph.graph.nodes}
            buf_graph = None
            if hasattr(buffer, "data"):
                buf_graph = getattr(buffer.data, "traced_graph", None)
            if buf_name and buf_name not in graph_node_names and buf_graph is not None:
                re_rooted, placeholder = subtract_graph(traced_graph, buf_graph, node_name=buf_name)
                if placeholder is not None:
                    placeholder.name = buf_name
                    placeholder.meta["val"] = create_fake_input(
                        buffer.get_size(), buffer.get_stride(),
                        buffer.get_device(), buffer.get_dtype(),
                    )
                if re_rooted is not None and re_rooted.last_node is not None:
                    traced_graph = re_rooted
                    ir.log.debug(
                        "copy input graph re-rooted at realized buffer %s (%d stale nodes dropped)",
                        buf_name, len(graph_node_names))
        traced_graph = merge_traced_graphs([traced_graph], torch.ops.aten.clone, out_name)
        producer_node._post_init_setattr("traced_graph", traced_graph)
        producer_node._post_init_setattr("is_copy_input_output", True)
    return pw

@classmethod
def _patch_externkernel_convert_to_reinterpret_view(cls, x):
    """
    In order to pass this to an extern kernel we need a
    ReinterpretView not a View.  This allows us to avoid some
    unneeded copies.
    """
    if not isinstance(x, ir.BaseView):
        raise RuntimeError(f"assert Expected type {ir.BaseView}, got {type(x)}")
    if isinstance(x, ir.ReinterpretView):
        return x

    # NOTE: Don't use extract_read_writes here as it fails when
    # make_loader() inlines the computation
    x_unwrap_view = x.unwrap_view()
    buf = V.graph.get_buffer(x_unwrap_view.get_name())
    if buf is None:
        raise RuntimeError("assert buf cannot be None")
    x_unwrap_view_fx_node = buf.get_origin_node()
    # Prefer channels last format according to how the format is set from eager.
    if (
        x_unwrap_view_fx_node is not None
        and "val" in x_unwrap_view_fx_node.meta
        and isinstance(x_unwrap_view.layout, ir.FlexibleLayout)
        and (
            x_unwrap_view_fx_node.meta["val"].is_contiguous(
                memory_format=torch.channels_last
            )
            or x_unwrap_view_fx_node.meta["val"].is_contiguous(
                memory_format=torch.channels_last_3d
            )
        )
    ):
        x_unwrap_view.freeze_layout_with_same_order(
            ir.make_channels_last_strides_for(x_unwrap_view.get_size())
        )
    else:
        x_unwrap_view.freeze_layout()

    index_args, var_ranges = ir.dependencies.index_vars_squeeze(
        x.get_size(), prefix="r"
    )
    range_vars = index_args[0]
    index = x.make_indexer()(range_vars)

    index = V.graph.sizevars.simplify_with_ranges(index, var_ranges)
    strides = V.graph.sizevars.stride_vars(index, range_vars)
    offset = V.graph.sizevars.offset_var(index, range_vars)
    expected = ir.sympy_dot(range_vars, strides) + offset

    if index != expected:
        ir.log.debug(
            "convert_to_reinterpret_view failed: stride=%s offset=%s index=%s",
            strides,
            offset,
            index,
        )
        raise NotImplementedError

    r = ir.ReinterpretView(
        data=x.data,
        layout=ir.FixedLayout(
            device=x.get_device(),
            dtype=x.get_dtype(),
            size=x.get_size(),
            stride=strides,
            offset=offset,
        ),
    )
    r._post_init_setattr("traced_graph", x.get_traced_graph())
    r._post_init_setattr("node_name", x.get_name())
    return r

@classmethod
def _patch_devicecopy_create(cls, x, device, non_blocking, traced_graph=None, node_name=None):
    if (
            not x.is_extern()
            and all(r in V.graph.constants for r in x.get_read_names())
            and not config.aot_inductor.use_runtime_constant_folding
    ):
        return x.constant_to_device(device)

    V.graph.add_device_info(device)
    V.graph.add_device_info(x.get_device())

    ir.developer_warning("DeviceCopy in input program")
    constant_args = (non_blocking,)
    r = ir.DeviceCopy(
        ir.FlexibleLayout(
            device=device,
            dtype=x.get_dtype(),
            size=x.get_size(),
        ),
        [cls.realize_input(x)],
        constant_args,
    )
    r._post_init_setattr("traced_graph", traced_graph)
    r._post_init_setattr("node_name", node_name)
    return r

def _patch_devicecopy_get_traced_graph(self):
    return self.traced_graph

def _patch_multioutput_get_traced_graph(self):
    return None

ir.MultiOutput.get_traced_graph = _patch_multioutput_get_traced_graph

def _patch_mutablebox_get_name(self):
    return self.data.get_name()

def _patch_mutablebox_get_traced_graph(self):
    return self.data.get_traced_graph()

@classmethod
def _patch_mutationlayout_realize_into(cls, src, dst, unsafe_alias=False):
    dst.realize()
    # NOTE: We must realize users of `dst` before we realize `src`, since
    # realization order determines scheduling order. Otherwise, src's
    # mutation would be scheduled before the existing users of dst!
    V.graph.mark_buffer_mutated(dst.get_name())

    if isinstance(src, ir.TensorBox):
        src = src.data

    # We copy the contents of src into dst. In most cases this should
    # be fused into a single kernel by the scheduler.
    # NOTE: We cannot change src's layout to mutate dst directly as this
    # would alias src to dst, which is not correct as further s to
    # dst would effect users of src. However if there are no more users of
    # dst, we can alias src to dst.
    src.realize_hint()

    if not unsafe_alias:
        input_graphs = fetch_graphs([dst, src])
        node_name = f'copy__{next(node_id)}'
        new_graph = merge_traced_graphs(input_graphs, torch.ops.aten.copy, node_name)

        src = ir.Pointwise.create(
            device=src.get_device(),
            dtype=src.get_dtype(),
            inner_fn=src.make_loader(),
            ranges=[
                V.graph.sizevars.check_equals_and_simplify(a, b)
                for a, b in zip(src.get_size(), dst.get_size())
            ],
            traced_graph=new_graph,
            node_name=node_name,
        ).data

    src.realize()
    if not isinstance(src.data.layout, ir.FlexibleLayout):
        raise RuntimeError("assert src.data.layout should be isinstance if ir.FlexibleLayout")
    src.data.layout = ir.MutationLayoutSHOULDREMOVE(dst)
    return src.data

@classmethod
def _patch_Reduction_create_multilayer_helper(
    cls,
    device: torch.device,
    dst_dtype: torch.dtype,
    src_dtype: torch.dtype,
    wrapper_fn: Callable[..., Any],
    original_ranges: Sequence[Expr],
    original_reduction_ranges: Sequence[Expr],
    new_ranges: list[Expr],
    new_reduction_ranges: list[ir.Integer],
    reduction_type: ir.ReductionType,
    split: ir._IntLike,
    reduction_hint: ir.ReductionHint,
    traced_graph=None,
    node_name=None,
    strict_reduction: bool = False,
) -> ir.TensorBox:
    """
    Break a large reduction up into multiple smaller reductions
    recursively.

    ``strict_reduction`` is accepted for signature compatibility with the
    upstream caller.  This traced variant builds the Reduction directly and
    does not perform the strict layout selection, so the flag is not acted on.
    """
    intermediate_dtype = (
        dst_dtype
        if dst_dtype not in (torch.float16, torch.bfloat16)
        else torch.float
    )
    intermediate = ir.Reduction.create(
        device,
        intermediate_dtype,
        src_dtype,
        wrapper_fn,
        new_ranges,
        new_reduction_ranges,
        reduction_type,
        reduction_hint,
        traced_graph=traced_graph,
        node_name=node_name,
    )
    intermediate.realize()
    intermediate_loader = intermediate.make_loader()

    def intermediate_fn(
        index: Sequence[ir._IntLike], reduction_index: Sequence[ir._IntLike]
    ) -> OpsValue:
        return intermediate_loader([*index, *reduction_index])

    numel_hint = V.graph.sizevars.optimization_hint(ir.sympy_product(original_ranges))
    reduction_hint = cls._multilayer_second_step_hint(
        split, numel_hint, reduction_hint
    )

    if not (len(new_ranges) >= len(original_ranges) and
            all(a == b for a, b in zip(original_ranges, new_ranges))):
        raise ValueError(
            f"Ranges prefix mismatch: expected {original_ranges}, "
            f"got {new_ranges[:len(original_ranges)]}"
        )
    return TensorBox.create(
        ir.Reduction(
            device=device,
            dtype=dst_dtype,
            inner_fn=intermediate_fn,
            ranges=original_ranges,
            reduction_ranges=new_ranges[len(original_ranges) :],
            reduction_type=reduction_type,
            src_dtype=src_dtype,
            reduction_hint=reduction_hint,
        )
    )

@classmethod
def _patch_Reduction_create_multilayer(
    cls,
    device: torch.device,
    dst_dtype: torch.dtype,
    src_dtype: torch.dtype,
    inner_fn: Callable[..., Any],
    ranges: Sequence[Expr],
    reduction_ranges: Sequence[Expr],
    reduction_type: ir.ReductionType,
    split: ir._IntLike,
    reduction_hint: ir.ReductionHint,
    traced_graph=None,
    node_name=None,
    strict_reduction: bool = False,
) -> ir.TensorBox:
    """
    Break a large reduction up into multiple smaller reductions
    recursively.

    ``strict_reduction`` is accepted for signature compatibility with the
    upstream caller.  This traced variant builds the Reduction directly and
    does not perform the strict layout selection, so the flag is not acted on.
    """
    reduction_numel = ir.sympy_product(reduction_ranges)
    block_size = ir.FloorDiv(reduction_numel + (split - 1), split)
    default = cls.default_value(reduction_type, dst_dtype)
    wrapper_fn = cls._multilayer_wrap_loader(
        inner_fn, reduction_ranges, reduction_numel, split, block_size, default
    )

    return cls.create_multilayer_helper(
        device,
        dst_dtype,
        src_dtype,
        wrapper_fn,
        ranges,
        reduction_ranges,
        [*ranges, split],
        [block_size],
        reduction_type,
        split,
        reduction_hint,
        traced_graph=traced_graph,
        node_name=node_name,
    )

def _patch_triton_no_linear_meta():
    from .. import config as npu_config
    from .triton import NPUTritonKernel

    orig = NPUTritonKernel.add_npu_inductor_meta
    if getattr(orig, "_acc_dump_meta", False):
        return

    def _add_dump_meta(self, inductor_meta):
        ret = orig(self, inductor_meta)
        meta = ret if ret is not None else inductor_meta
        if npu_config.dump_fx_graph:
            meta["traced_graph_hash"] = "TRACED_GRAPH_HASH"
            meta["traced_graph_dir"] = "TRACED_GRAPH_DIR"
        return ret

    _add_dump_meta._acc_dump_meta = True
    NPUTritonKernel.add_npu_inductor_meta = _add_dump_meta


def _patch_no_linear_define_kernel():
    """Rebuild the fx graph for no_linear kernels at define_kernel."""
    import os

    from .. import config as npu_config
    from ..config import log
    from ..lowering import (
        create_fx_from_snodes_by_traced_graph,
        create_compile_kwargs,
        generate_fx_graph_code,
        dump_fx_graph_code,
    )
    from torch._inductor.codecache import code_hash
    from torch._inductor.codegen.triton import Placeholder, TritonScheduling
    from torch._inductor.scheduler import BaseSchedulerNode
    from .scheduling import NPUNoLinearTritonScheduling, NPUTritonScheduling

    if getattr(NPUNoLinearTritonScheduling.define_kernel, "_acc_dump_hook", False):
        return

    def _define_kernel(self, src_code, node_schedule, kernel,
                       traced_graph_hash=None, kernel_graph_hash=None):
        if not npu_config.dump_fx_graph:
            return TritonScheduling.define_kernel(
                self, src_code, node_schedule, kernel)
        if traced_graph_hash is not None:
            return NPUTritonScheduling.define_kernel(
                self, src_code, node_schedule, kernel,
                traced_graph_hash, kernel_graph_hash)

        traced_graph = None
        fx_call_args = None
        fx_args = None
        compile_kwargs = {}
        dump_dir = npu_config.traced_fx_graph_cache
        nodes = [n for n in node_schedule if isinstance(n, BaseSchedulerNode)]
        # Same bookkeeping the index path does before rebuilding.
        V.graph.removed_buffers |= kernel.removed_buffers
        V.graph.inplaced_to_remove |= kernel.inplaced_to_remove
        if not dump_dir:
            dump_dir = os.path.join(
                os.getenv("TORCHINDUCTOR_CACHE_DIR") or ".",
                "traced_fx_graph_cache")
            npu_config.traced_fx_graph_cache = dump_dir
        try:
            os.makedirs(dump_dir, exist_ok=True)
            traced_graph, fx_call_args, fx_args, compile_kwargs = (
                create_fx_from_snodes_by_traced_graph(nodes))
        except Exception as e:  # noqa: BLE001
            traced_graph = None
            log.warning(
                "fx graph dump prep failed for %s, comparison disabled for this kernel: %s",
                nodes, repr(e))  # noqa: G200

        if traced_graph is None:
            log.warning("For nodes %s, could not gen fx graph while dump-graph.", nodes)
            # Never leave the literal placeholders in inductor_meta.
            src_code = src_code.replace(
                ", 'traced_graph_hash': 'TRACED_GRAPH_HASH', "
                "'traced_graph_dir': 'TRACED_GRAPH_DIR'", "")
        else:
            fx_arg_shapes_str = str([getattr(a, "shape", a) for a in fx_args])
            traced_graph_hash = code_hash(
                src_code + traced_graph.code + fx_arg_shapes_str)
            src_code = src_code.replace('TRACED_GRAPH_HASH', traced_graph_hash)
            src_code = src_code.replace('TRACED_GRAPH_DIR', dump_dir)

        kernel_name = TritonScheduling.define_kernel(
            self, src_code, node_schedule, kernel)
        kernel.kernel_name = kernel_name

        if traced_graph is not None:
            try:
                final_src = src_code.replace(
                    str(Placeholder.DESCRIPTIVE_NAME), kernel_name)
                subs_name = (kernel_name if config.triton.unique_kernel_names
                             else "triton_")
                final_src = final_src.replace(str(Placeholder.KERNEL_NAME), subs_name)
                final_src = final_src.replace("#pragma CMT", "#")
                new_compile_kwargs = create_compile_kwargs(
                    kernel, fx_call_args, fx_args,
                    view_offsets=compile_kwargs.get("view_offsets"))
                if new_compile_kwargs:
                    compile_kwargs |= new_compile_kwargs
                    fx_code = generate_fx_graph_code(
                        traced_graph.code, final_src, kernel_name, compile_kwargs)
                    fx_dump_path = os.path.join(dump_dir, traced_graph_hash)
                    os.makedirs(fx_dump_path, exist_ok=True)
                    dump_fx_graph_code(fx_code, fx_dump_path, traced_graph_hash)
            except Exception as e:  # noqa: BLE001
                log.warning(
                    "fx graph dump failed for kernel %s, comparison disabled for this kernel: %s",
                    kernel_name, repr(e))  # noqa: G200
        return kernel_name

    _define_kernel._acc_dump_hook = True
    NPUNoLinearTritonScheduling.define_kernel = _define_kernel


def _patch_npu_inductor_ir():
    # aten.contiguous lowers through torch_npu's contiguous() -> stock
    # clone_pt, which bypasses the traced aten.clone lowering. Replace that
    # module-global with the traced clone so the copy_input that follows sees
    # a graph instead of falling back to a view-shaped boundary placeholder.
    from .. import lowering as npu_lowering
    from ..lowering_fx import clone as _traced_clone
    from torch._inductor.lowering import clone as _stock_clone

    def _acc_clone_pt(x, *, memory_format=None):
        try:
            return _traced_clone(x, memory_format=memory_format)
        except Exception:
            return _stock_clone(x, memory_format=memory_format)

    npu_lowering.clone_pt = _acc_clone_pt

    ir.Reduction.create = _patch_reduction_create
    ir.BaseView.get_traced_graph = _patch_baseview_get_traced_graph
    ir.BaseView.get_reads = _patch_base_view_get_reads
    ir.BaseView.realize = _patch_baseview_realize
    ir.BaseView.realize_hint = _patch_baseview_realize_hint
    ir.BaseView.mark_reuse = _patch_mark_reuse
    ir.ExpandView.create = _patch_expandview_create
    ir.PermuteView.create = _patch_permuteview_create
    ir.View.create = _patch_view_create
    ir.SliceView.create = _patch_sliceview_create
    ir.Buffer.traced_graph = None
    ir.Buffer.get_traced_graph = _patch_buffer_get_traced_graph
    ir.ConcatKernel.create = _patch_concatkernel_create
    ir.ConcatKernel.get_traced_graph = _patch_concatkernel_get_traced_graph
    ir.ConcatKernel.realize_into = _patch_concatkernel_realize_into
    ir.ExternKernel.copy_input = _patch_externkernel_copy_input
    ir.ExternKernel.convert_to_reinterpret_view = _patch_externkernel_convert_to_reinterpret_view
    ir.DeviceCopy.create = _patch_devicecopy_create
    ir.DeviceCopy.get_traced_graph = _patch_devicecopy_get_traced_graph
    ir.MutableBox.get_name = _patch_mutablebox_get_name
    ir.MutableBox.get_traced_graph = _patch_mutablebox_get_traced_graph
    ir.Loops.get_name = _patch_loops_get_name
    ir.Loops.get_traced_graph = _patch_loops_get_traced_graph
    ir.Loops.create = _patch_loops_create
    ir.Pointwise.constant_to_device = _patch_pointwise_constant_to_device
    ir.MutationLayoutSHOULDREMOVE.realize_into = _patch_mutationlayout_realize_into
    ir.Reduction.create_multilayer_helper = _patch_Reduction_create_multilayer_helper
    ir.Reduction.create_multilayer = _patch_Reduction_create_multilayer
    _patch_triton_no_linear_meta()
    _patch_no_linear_define_kernel()
