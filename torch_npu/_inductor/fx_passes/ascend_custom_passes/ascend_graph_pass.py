import contextlib
import functools
import hashlib
import math
import operator
from collections import Counter, deque
from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.fx
from torch._dynamo.utils import counters
from torch._inductor.pattern_matcher import is_mutation_op
from torch._prims_common import check_contiguous_sizes_strides, is_integer_dtype, make_contiguous_strides_for
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx import Graph, Node
from torch.fx.node import map_arg
from torch.fx.passes.shape_prop import _extract_tensor_metadata
from torch.utils._python_dispatch import _disable_current_modes
from torch.utils._ordered_set import OrderedSet
from torch.fx.operator_schemas import normalize_function

from ... import config as npu_config
from ...config import is_ascend950, log
from ..utils.check_op_util import (
    _get_tensor_meta,
    check_act_op,
    check_add_op,
    check_cat_op,
    check_mul_op,
    check_op,
    check_op_by_targets,
    check_squeeze_op,
    check_sub_op,
    check_support_op,
    check_unsqueeze_op,
    check_view,
    check_where_op,
    get_cast_dtype,
    get_input_kw_node,
    get_input_node,
    get_node_dtype,
    is_cast_node,
    is_one_like,
    is_single_user,
    is_zero_like,
    match,
    normalize_dim,
    normalize_dtype,
    try_match,
)
from ..utils.fx_pass_level import FxPassLevel, PassType
from ..utils.get_binary_fold_result import (
    _fold_slice,
    _fold_slice_scatter,
    _get_fold_result,
    get_binary_fold_result,
    get_node_meta,
    get_node_shape,
    get_node_unique_id,
    get_pad_dim_and_size,
    get_slice_dim,
    has_storage_or_layout,
    propagate_fake_tensor,
)
from ..utils.symbolic_shape_util import (
    get_fake_mode,
    has_free_symbols,
    is_statically_one,
    materialize_shape,
    refresh_fake_meta,
    resolve_size_arg,
    resolve_size_list,
    shapes_statically_equal,
    statically_fits_int32,
    statically_known_eq,
    statically_known_geq,
    statically_known_leq,
)
from .register_custom_pass import register_custom_pass


torch.library.define(
    "npu_ext::masked_fill_inf", "(Tensor x, Tensor mask, float value) -> Tensor"
)


torch.library.define(
    "npu_ext::multi_slice_concat",
    "(Tensor[] srcs, Tensor[] masks, int[] src_idx, int[] offsets, int[] widths, "
    "int[] mask_idx, int cat_dim=1) -> Tensor",
)

# Dtypes whose itemsize is exactly one addressable element; packed, sub-byte and
# complex dtypes are excluded. A whitelist, so new dtypes fall back to aten.cat.
MULTI_SLICE_CONCAT_DTYPES = frozenset(
    {
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.bool,
    }
)


def _multi_slice_concat_ref(srcs, masks, src_idx, offsets, widths, mask_idx, cat_dim=1):
    n = len(offsets)
    if cat_dim not in (0, 1):
        raise RuntimeError(f"multi_slice_concat: cat_dim={cat_dim} is not 0 or 1")
    if cat_dim == 0 and len(set(widths)) > 1:
        raise RuntimeError(
            f"multi_slice_concat: cat_dim=0 needs one width for all segments, got {widths}"
        )
    if not (len(src_idx) == len(widths) == len(mask_idx) == n):
        raise RuntimeError(
            "multi_slice_concat: segment arrays disagree in length "
            f"src_idx={len(src_idx)} offsets={n} widths={len(widths)} "
            f"mask_idx={len(mask_idx)}"
        )
    if n == 0:
        raise RuntimeError("multi_slice_concat: needs at least one segment")
    if not srcs:
        raise RuntimeError("multi_slice_concat: source tensor list is empty")

    parts = []
    for i in range(n):
        si, off, width, mi = src_idx[i], offsets[i], widths[i], mask_idx[i]
        if not 0 <= si < len(srcs):
            raise RuntimeError(f"multi_slice_concat: segment {i} src_idx={si} out of range")
        src = srcs[si]
        if src.dim() != 2:
            raise RuntimeError(f"multi_slice_concat: segment {i} source is not 2D")
        if width <= 0 or off < 0:
            raise RuntimeError(
                f"multi_slice_concat: segment {i} has invalid offset={off} width={width}"
            )
        limit = src.shape[-1]
        if isinstance(limit, int) and off + width > limit:
            raise RuntimeError(
                f"multi_slice_concat: segment {i} spans [{off}, {off + width}) "
                f"beyond last dim {limit}"
            )
        part = torch.ops.aten.slice.Tensor(src, -1, off, off + width)
        if mi >= 0:
            if mi >= len(masks):
                raise RuntimeError(f"multi_slice_concat: segment {i} mask_idx={mi} out of range")
            mask = masks[mi]
            # A row mask must be [rows, 1] to broadcast across columns. A 1D mask would
            # broadcast along columns instead, inverting the meaning, so reject it.
            if mask.dim() != 2 or (
                isinstance(mask.shape[1], int) and mask.shape[1] != 1
            ):
                raise RuntimeError(
                    f"multi_slice_concat: segment {i} mask shape {tuple(mask.shape)} "
                    "is not [rows, 1]"
                )
            part = torch.ops.aten.where.self(
                mask, torch.ops.aten.zeros_like.default(part), part
            )
        parts.append(part)
    return torch.ops.aten.cat.default(parts, -1 if cat_dim == 1 else 0)


# CompositeExplicitAutograd also covers the Meta key, and the reference is built purely
# from aten ops, so fake propagation follows without a separate fake kernel.
torch.library.impl(
    "npu_ext::multi_slice_concat", "CompositeExplicitAutograd"
)(_multi_slice_concat_ref)

MULTI_SLICE_CONCAT_TARGET = torch.ops.npu_ext.multi_slice_concat.default

torch.library.define(
    "npu_ext::indexed_slice_concat",
    '(Tensor src, Tensor table, int offset, int count, ScalarType dtype) -> Tensor',
)


def _indexed_slice_concat_ref(src, table, offset, count, dtype):
    # The table says which source column each output column reads, so the slice
    # bounds it was built from need not travel with the node. One table serves
    # several cats, hence the window: the columns this call reads start at offset.
    # The pass validates the source and table window before inserting this op;
    # unsupported candidates keep their original slice-cat graph.
    # The table holds column numbers, not data, so where it lives says nothing
    # about where the gather runs; the generated kernel reads it beside the source.
    window = table[offset:offset + count].to(device=src.device, dtype=torch.int64)
    return src.index_select(1, window).to(dtype=dtype)


torch.library.impl(
    "npu_ext::indexed_slice_concat", "CompositeExplicitAutograd"
)(_indexed_slice_concat_ref)
INDEXED_SLICE_CONCAT_TARGET = torch.ops.npu_ext.indexed_slice_concat.default


def index_plan_columns(offsets, widths):
    """The source column of every output column the plan describes."""
    return [offset + i for offset, width in zip(offsets, widths) for i in range(width)]


INDEX_TABLE_PREFIX = "_npu_index_table_"

# Keep the immutable column plans for matching table windows without reading
# device tensors. The compiled artifact owns the real table; reload does not
# depend on this compile-time dictionary.
INDEX_TABLE_COLUMNS = {}


def rebuild_index_table(columns, device, dtype):
    """Recreate an index table while saving and loading a compiled artifact.

    The device belongs in the payload. A reloaded artifact goes straight to the
    kernel launcher, long after lowering ran, so nothing downstream is left to
    move the table where the kernel expects it. Building on the host instead
    would hand that kernel a host pointer, so an absent device has to raise.
    """
    with _disable_current_modes(), torch.inference_mode(False):
        return torch.tensor(columns, dtype=dtype, device=device).as_subclass(IndexTable)


class IndexTable(torch.Tensor):
    """A compiler-owned index table that pickles as its column plan.

    The table holds compile-time column numbers, so an artifact only has to
    carry those numbers. Saving the device storage instead would ask the
    serializer for a device-to-host copy, which the compiler's fake mode
    refuses, and would make every save depend on the device serialization path.

    The kernel launcher reads device pointer, dtype and shape on every call.
    A subclass routes those reads through __torch_function__, which costs more
    than the launch itself, so the table opts out of that protocol.
    """

    __torch_function__ = torch._C._disabled_torch_function_impl

    def _plan(self):
        # Saving happens inside compilation, where a fake mode is installed.
        # Reading our own real values is not an operation that mode should see.
        with _disable_current_modes():
            return tuple(int(column) for column in self.detach().flatten().tolist())

    def __reduce_ex__(self, protocol):
        return rebuild_index_table, (self._plan(), str(self.device), self.dtype)

    def __deepcopy__(self, memo):
        # The table is read-only compile-time data, so a copy is the same plan.
        return rebuild_index_table(self._plan(), str(self.device), self.dtype)


def _msc_node_shape(node):
    """Read candidate metadata before any graph edits; unavailable shapes skip fusion."""
    if not isinstance(node, torch.fx.Node):
        return None
    try:
        return get_node_shape(node, allow_symbolic=True)
    except (AssertionError, AttributeError, KeyError, RuntimeError, TypeError, ValueError):
        log.debug("[inductor_fx] slice_cat skip: cannot read tensor metadata", exc_info=True)
        return None


def _msc_valid_index_columns(value, columns):
    # Validate the compile-time plan, never read values from a fake/lifted table.
    if (not isinstance(value, torch.Tensor) or value.dim() != 2
            or not columns or not isinstance(value.shape[1], int)
            or any(not isinstance(column, int) or column < 0
                   or column >= value.shape[1] for column in columns)):
        log.debug("[inductor_fx] indexed_slice_concat skip: invalid source or columns")
        return False
    return True


def _msc_valid_index_table(table, offset, count):
    if (not isinstance(table, torch.Tensor) or table.dim() != 1
            or table.dtype not in (torch.int32, torch.int64)
            or not statically_known_eq(table.stride(0), 1)
            or offset < 0 or count <= 0
            or not statically_known_leq(offset + count, table.numel())):
        log.debug("[inductor_fx] indexed_slice_concat skip: invalid table or window")
        return False
    return True


def index_table_name(columns):
    """Buffer name of a column table, derived from the columns themselves."""
    digest = hashlib.sha256(repr(list(columns)).encode()).hexdigest()[:16]
    return INDEX_TABLE_PREFIX + digest


# The table pass reads a post_grad graph, where a concat is always the aten op.
# Matching the python level forms as well would let the pass register buffers on
# a module that AOT has not lifted yet, which the caller cannot bind at runtime.
_POST_CAT_TARGETS = (torch.ops.aten.cat.default,)


def _pre_column_bounds(node, dim):
    """The (source, slice) a column slice reads, in either form dynamo emits."""
    if node.target is operator.getitem and len(node.args) == 2:
        source, index = node.args
        if isinstance(index, tuple) and get_slice_dim(index, dim) == dim:
            return source, index[dim]
        return None, None
    if node.target is _MSC_SLICE_TARGET and len(node.args) >= 2:
        if normalize_dim(node.args[1], 2) != dim:
            return None, None
        start = node.args[2] if len(node.args) > 2 else node.kwargs.get("start")
        stop = node.args[3] if len(node.args) > 3 else node.kwargs.get("end")
        step = node.args[4] if len(node.args) > 4 else node.kwargs.get("step", 1)
        return node.args[0], slice(start, stop, step)
    return None, None


def _pre_column_slice(node, dim):
    """(source, start, width) for a 2D column slice of the dynamo graph, else None."""
    if not isinstance(node, torch.fx.Node) or node.op != "call_function":
        return None
    source, column = _pre_column_bounds(node, dim)
    if not isinstance(column, slice) or column.step not in (1, None):
        return None
    shape = _msc_node_shape(source)
    if shape is None or len(shape) != 2:
        return None
    limit = shape[dim]
    if not isinstance(limit, int):
        return None
    # Bounds are normalized the way the post_grad pass normalizes them, or the
    # columns recorded here would not be the columns it later looks for.
    start = _msc_bound(resolve_size_arg(column.start), limit, 0)
    stop = _msc_bound(resolve_size_arg(column.stop), limit, limit)
    if start is None or stop is None or stop <= start:
        return None
    return source, start, stop - start


def _pre_tensor_value(node):
    """The traced tensor of a node; dynamo and aten graphs name it differently."""
    return node.meta.get("example_value", node.meta.get("val"))


def _pre_slice_through_pointwise(node, dim, depth=4):
    """The column slice feeding a cat input, looking through elementwise nodes.

    An elementwise op changes the values but not which source column each of them
    came from, so the widest reading of a cat is the one that ignores them. The
    post_grad pass may well group the same cat more finely, and it finds its own
    columns inside this one.
    """
    for _ in range(depth):
        segment = _pre_column_slice(node, dim)
        if segment is not None:
            return segment
        # Dynamo writes ``t.float()`` as a method call and ``torch.abs(t)`` as a
        # function call; both take their tensor first and neither moves a column.
        if not isinstance(node, torch.fx.Node) or node.op not in (
                "call_function", "call_method"):
            return None
        source = node.args[0] if node.args else None
        if not isinstance(source, torch.fx.Node):
            return None
        shape, source_shape = (_msc_node_shape(n)
                               for n in (node, source))
        if shape is None or source_shape is None:
            return None
        if not shapes_statically_equal(shape, source_shape):
            return None
        node = source
    return None


def _pre_index_runs(cat):
    """Runs of two or more adjacent column slices that share one source."""
    shape = _msc_node_shape(cat)
    inputs = cat.args[0] if cat.args else None
    if shape is None or len(shape) != 2 or not isinstance(inputs, (list, tuple)):
        return []
    dim = cat.kwargs.get("dim", cat.args[1] if len(cat.args) > 1 else 0)
    if dim not in (1, -1):
        return []
    runs, current = [], []
    for node in list(inputs) + [None]:
        segment = _pre_slice_through_pointwise(node, 1)
        if current and (segment is None or segment[0] is not current[0][0]):
            if len(current) >= 2:
                runs.append(current)
            current = []
        if segment is not None:
            current.append(segment)
    return runs


# Run before multi_slice_concat_pass at the same POST level. Tables registered
# after AOT input collection become get_attr constants owned by Inductor.
@register_custom_pass(PassType.POST, FxPassLevel.LEVEL1, ignore_inference_check=True)
def indexed_slice_concat_table_pass(graph: torch.fx.Graph) -> None:
    """Register candidate index tables on the post-grad module as constants.

    The fusion pass reads a window through get_attr. Inductor retains the table
    in the compiled artifact, so bundled reload needs no extra caller input.
    """
    module = graph.owning_module
    if module is None:
        return
    for node in graph.nodes:
        if node.op != "call_function" or node.target not in _POST_CAT_TARGETS:
            continue
        for run in _pre_index_runs(node):
            columns = index_plan_columns([segment[1] for segment in run],
                                         [segment[2] for segment in run])
            value = _pre_tensor_value(run[0][0])
            if not _msc_valid_index_columns(value, columns):
                continue
            name = index_table_name(columns)
            if hasattr(module, name):
                if _msc_valid_index_table(getattr(module, name), 0, len(columns)):
                    INDEX_TABLE_COLUMNS[name] = tuple(columns)
                continue
            try:
                table = rebuild_index_table(tuple(columns), value.device, torch.int32)
                module.register_buffer(name, table, persistent=False)
            except (AssertionError, RuntimeError, TypeError, ValueError):
                log.debug("[inductor_fx] indexed_slice_concat skip: cannot register table", exc_info=True)
                continue
            INDEX_TABLE_COLUMNS[name] = tuple(columns)


@register_custom_pass(PassType.PRE)
def cat_slice_cat_fold_pass(graph: torch.fx.Graph) -> None:
    """Fold the redundant cat -> slice -> cat pattern: when the later cat takes contiguous
    slices of the earlier cat that fully cover it, reuse the earlier cat's result."""
    changed = False
    for node in reversed(list(graph.nodes)):
        if node.op != "call_function" or node.target not in (torch.cat, torch.concat):
            continue
        cat2_node = node
        cat2_inputs = cat2_node.args[0]
        cat2_dim = cat2_node.kwargs.get("dim", -1)
        cat2_shape = get_node_shape(cat2_node, allow_symbolic=True)
        if not cat2_shape:
            continue
        cat2_rank = len(cat2_shape)
        cat2_dim = cat2_dim + cat2_rank if cat2_dim == -1 else cat2_dim
        all_slices = True
        slice_inputs = []
        slice_ranges = []
        for inp in cat2_inputs:
            if inp.op != "call_function" or inp.target != operator.getitem:
                all_slices = False
                break
            if len(inp.args) < 2 or not isinstance(inp.args[1], tuple):
                all_slices = False
                break
            slice_input = inp.args[0]
            slice_args = inp.args[1]
            slice_dim = get_slice_dim(slice_args, cat2_dim)
            if slice_dim is None or slice_dim != cat2_dim:
                all_slices = False
                break
            slice_ranges.append(slice_args[cat2_dim])
            slice_inputs.append(slice_input)
        if not all_slices:
            continue
        cat1_node = slice_inputs[0]
        if not all(s == cat1_node for s in slice_inputs):
            continue
        if cat1_node.op != "call_function" or cat1_node.target not in (
            torch.cat,
            torch.concat,
        ):
            continue
        cat1_inputs = cat1_node.args[0]
        cat1_dim = cat1_node.kwargs.get("dim", -1)
        cat1_shape = get_node_shape(cat1_node, allow_symbolic=True)
        if not cat1_shape:
            continue
        cat1_rank = len(cat1_shape)
        cat1_dim = cat1_dim + cat1_rank if cat1_dim == -1 else cat1_dim
        if cat1_dim != cat2_dim or not shapes_statically_equal(cat1_shape, cat2_shape):
            continue
        # Normalize each slice's (start, stop), allowing symbolic bounds (step must be 1).
        resolved_ranges = []
        valid_ranges = True
        for sl in slice_ranges:
            if sl.step not in (1, None):
                valid_ranges = False
                break
            start = resolve_size_arg(0 if sl.start is None else sl.start)
            stop = resolve_size_arg(sl.stop) if sl.stop is not None else None
            if start is None or stop is None:
                valid_ranges = False
                break
            resolved_ranges.append((start, stop))
        if not valid_ranges or len(resolved_ranges) != len(cat1_inputs):
            continue
        # Chained coverage proof: start_0==0, start_i==stop_{i-1}, last stop covers the full dim length.
        ranges_match = True
        expected_start = 0
        for start, stop in resolved_ranges:
            if not statically_known_eq(start, expected_start):
                ranges_match = False
                break
            expected_start = stop
        if ranges_match and not statically_known_eq(
            expected_start, cat2_shape[cat2_dim]
        ):
            ranges_match = False

        if not ranges_match:
            continue
        with graph.inserting_before(cat2_node):
            cat2_node.replace_all_uses_with(cat1_node)
        graph.erase_node(cat2_node)
        for slice_node in cat2_inputs:
            graph.erase_node(slice_node)
        changed = True
    eliminate_dead_code(graph, changed, cat_slice_cat_fold_pass.__name__, False)


@register_custom_pass(PassType.PRE)
def pad_slice_fold(graph: torch.fx.Graph) -> None:
    """Fold the pad -> slice pattern: when the slice range lies inside the valid data
    region ahead of the pad, slice the original input directly and drop the pad node."""
    # padding -> slice
    changed = False
    for node in reversed(list(graph.nodes)):
        # check whether this is a linear node
        if node.op != "call_function" or node.target != torch._C._nn.pad:
            continue
        # get the pad node's inputs and arguments
        input_tensor = node.args[0]
        pad = node.args[1]
        input_shape = get_node_shape(input_tensor, allow_symbolic=True)
        if input_shape is None:
            continue
        pad_dim, _ = get_pad_dim_and_size(pad, input_shape)
        if pad_dim is None:
            continue
        # find the consumers of the pad node
        # check every downstream slice node
        all_slices_valid = True
        slice_nodes = []
        for user in list(node.users):
            if user.op != "call_function" or user.target != operator.getitem:
                all_slices_valid = False
                break
            # take out the index tuple
            idx = user.args[1]
            if not isinstance(idx, (tuple, list)) or len(idx) <= pad_dim:
                all_slices_valid = False
                break
            start = idx[pad_dim].start
            end = idx[pad_dim].stop
            step = idx[pad_dim].step
            slice_start = 0 if start is None else resolve_size_arg(start)
            slice_end = None if end is None else resolve_size_arg(end)
            slice_step = step if isinstance(step, int) else 1
            # The slice upper bound must be provably within the valid pre-pad data region (not touching padding).
            is_valid_prefix = (
                slice_start is not None
                and slice_end is not None
                and slice_step in (1, None)
                and statically_known_leq(slice_end, input_shape[pad_dim])
                and statically_known_leq(slice_start, slice_end)
            )
            if not is_valid_prefix:
                all_slices_valid = False
                break
            slice_nodes.append((user, (input_tensor, idx)))

        # if every slice node qualifies, replace pad + slice with a direct slice
        if all_slices_valid and slice_nodes:
            for user, new_args in slice_nodes:
                user.args = new_args
            graph.erase_node(node)  # erase the pad node
            changed = True
    eliminate_dead_code(graph, changed, pad_slice_fold.__name__, False)


@register_custom_pass(PassType.POST)
def fold_four_op_pass(graph: torch.fx.Graph) -> None:
    """Remove identity arithmetic such as x+0, x-0, 0-x, x*1 and x/1 by replacing
    the whole binary op node with the non-zero / non-one operand."""
    changed = False
    add_ops = (torch.add, torch.ops.aten.add.Tensor, torch.ops.aten.add.Scalar)
    sub_ops = (torch.sub, torch.ops.aten.sub.Tensor, torch.ops.aten.sub.Scalar)
    rsub_ops = (torch.rsub, torch.ops.aten.rsub.Tensor, torch.ops.aten.rsub.Scalar)
    mul_ops = (torch.mul, torch.ops.aten.mul.Tensor, torch.ops.aten.mul.Scalar)
    div_ops = (torch.div, torch.ops.aten.div.Tensor, torch.ops.aten.div.Scalar)
    changed = True
    total_changed = False
    while changed:
        changed = False
        for node in reversed(list(graph.nodes)):
            if node.op != "call_function" or node.target not in (
                add_ops + sub_ops + rsub_ops + mul_ops + div_ops
            ):
                continue
            if len(node.args) < 2:
                continue
            inp0 = node.args[0]
            inp1 = node.args[1]
            target_val = None
            is_match = False
            if check_op_by_targets(node, add_ops):
                is_match, target_val = try_match(inp0, inp1, is_zero_like)
            elif check_op_by_targets(node, sub_ops):
                is_match, target_val = try_match(inp0, inp1, is_zero_like, "right")
            elif check_op_by_targets(node, rsub_ops):
                is_match, target_val = try_match(inp0, inp1, is_zero_like, "left")
            elif check_op_by_targets(node, div_ops):
                is_match, target_val = try_match(inp0, inp1, is_one_like, "right")
            elif check_op_by_targets(node, mul_ops):
                is_match, target_val = try_match(inp0, inp1, is_one_like)

            if is_match:
                with graph.inserting_before(node):
                    fold_res = get_binary_fold_result(graph, target_val, node.meta)
                if fold_res is not None:
                    node.replace_all_uses_with(fold_res)
                    graph.erase_node(node)
                    changed = True
                    total_changed = True
    if total_changed:
        eliminate_dead_code(graph, total_changed, fold_four_op_pass.__name__)


@register_custom_pass(PassType.POST)
def fold_cast(graph: torch.fx.Graph) -> None:
    """Remove identity casts: when the cast target dtype equals the input dtype,
    replace the cast node with its input."""
    changed = False

    for node in list(graph.nodes):
        if not is_cast_node(node):
            continue

        src_cast = node
        if len(src_cast.args) == 0 or not isinstance(src_cast.args[0], torch.fx.Node):
            continue
        src_input = src_cast.args[0]
        src_input_dtype = normalize_dtype(get_node_dtype(src_input))
        cur_cast_dtype = normalize_dtype(get_cast_dtype(src_cast))

        if src_input_dtype is None or cur_cast_dtype is None:
            continue
        if src_input_dtype == cur_cast_dtype:
            with graph.inserting_before(src_cast):
                src_cast.replace_all_uses_with(src_input)
                propagate_fake_tensor(src_input, src_cast, lambda x: x)
            graph.erase_node(src_cast)
            changed = True
    eliminate_dead_code(graph, changed, fold_cast.__name__)


@register_custom_pass(PassType.POST, FxPassLevel.LEVEL2)
def fold_cat(graph: torch.fx.Graph) -> None:
    """Merge nested cats: when a cat input is itself a single-use cat on the same dim,
    flatten the inner cat's inputs into the outer one to save a concatenation.

    LEVEL2 so cat_cast_pass (LEVEL1) runs first: packing a
    same-dtype nested cat under one convert installs a cast barrier that this
    pass must not flatten away, or the conversion collapses back into per-input
    aclnn casts.
    """
    changed = False
    flag = True
    while flag:
        flag = False
        for node in list(graph.nodes):
            is_cat, cat_axis = check_cat_op(node)
            if not is_cat:
                continue
            node_shape = get_node_shape(node, allow_symbolic=True)
            if not node_shape:
                continue
            if cat_axis == len(node_shape) - 1:
                cat_axis = -1
            cat_input = []
            foldable = False
            for inp in node.args[0]:
                is_input_cat, input_cat_axis = check_cat_op(inp)
                if is_input_cat:
                    if len(inp.users) == 1:
                        inp_shape = get_node_shape(inp, allow_symbolic=True)
                        effective_input_axis = input_cat_axis
                        if inp_shape and input_cat_axis == len(inp_shape) - 1:
                            effective_input_axis = -1

                        if cat_axis == effective_input_axis:
                            cat_input += inp.args[0]
                            foldable = True
                        else:
                            cat_input.append(inp)
                    else:
                        cat_input.append(inp)
                else:
                    cat_input.append(inp)
            if foldable:
                with graph.inserting_before(node):
                    concat_node = graph.create_node(
                        op="call_function",
                        target=torch.ops.aten.cat.default,
                        args=(cat_input, cat_axis),
                        name=node.name + "_1",
                    )
                    propagate_fake_tensor(
                        concat_node,
                        cat_input,
                        lambda fake: concat_node.target(fake, cat_axis),
                    )
                node.replace_all_uses_with(concat_node)
                graph.erase_node(node)
                changed = True
                flag = True
    eliminate_dead_code(graph, changed, fold_cat.__name__)


@register_custom_pass(PassType.POST)
def fold_clone(graph: torch.fx.Graph) -> None:
    """Remove clones that keep memory_format and are not graph outputs: when the clone
    does not affect storage semantics, replace it with its input."""
    changed = False
    output_node: torch.fx.Node = list(graph.nodes)[-1]
    if output_node.op != "output":
        return
    output_storages = OrderedSet()
    for n in output_node.all_input_nodes:
        identity = get_node_unique_id(n)
        if identity is not None:
            output_storages.add(identity)
    if not output_storages:
        return

    candidates = [
        node
        for node in graph.nodes
        if node.op == "call_function"
        and node.target == torch.ops.aten.clone.default
        and has_storage_or_layout(node)
        and get_node_unique_id(node) not in output_storages
    ]
    for clone in candidates:
        inp = clone.args[0]
        if "tensor_meta" not in inp.meta:
            continue
        org_memoryformat = inp.meta["tensor_meta"].memory_format
        target_memoryformat = clone.kwargs.get("memory_format", org_memoryformat)
        if org_memoryformat == target_memoryformat:
            clone.replace_all_uses_with(inp)
            propagate_fake_tensor(inp, clone, lambda x: x)
            graph.erase_node(clone)
            changed = True
    eliminate_dead_code(graph, changed, fold_clone.__name__)


@register_custom_pass(PassType.POST)
def fold_detach(graph: torch.fx.Graph) -> None:
    """Remove detach nodes in inference graphs: detach does not change forward values,
    so it can be replaced by its input."""
    changed = False
    candidates = [
        node
        for node in graph.nodes
        if node.op == "call_function" and node.target == torch.ops.aten.detach.default
    ]
    for detach in candidates:
        inp = detach.args[0]
        detach.replace_all_uses_with(inp)
        propagate_fake_tensor(inp, detach, lambda x: x)
        graph.erase_node(detach)
        changed = True
    eliminate_dead_code(graph, changed, fold_detach.__name__)


@register_custom_pass(PassType.POST)
def fold_expand(graph: torch.fx.Graph) -> None:
    """Remove identity expands: when the target shape matches the input shape (-1 counts
    as equal), replace the expand node with its input."""
    changed = False
    candidates = [
        node
        for node in graph.nodes
        if node.op == "call_function" and node.target == torch.ops.aten.expand.default
    ]

    def _same_shape(org_shape, target_shape) -> bool:
        """Tell whether two shapes are equivalent (-1 in the target matches the original dim)."""
        if len(org_shape) != len(target_shape):
            return False
        for os, ts in zip(org_shape, target_shape):
            if isinstance(ts, int) and ts == -1:
                continue
            if not statically_known_eq(os, ts):
                return False
        return True

    for expand in candidates:
        inp = expand.args[0]
        target_shape = expand.args[1]
        if not isinstance(target_shape, (list, tuple)):
            continue
        target_shape = resolve_size_list(target_shape)
        if target_shape is None:
            continue
        inp_shape = get_node_shape(inp, allow_symbolic=True)
        if inp_shape is None:
            continue
        org_shape = list(inp_shape)
        if _same_shape(org_shape, target_shape):
            expand.replace_all_uses_with(inp)
            propagate_fake_tensor(inp, expand, lambda x: x)
            graph.erase_node(expand)
            changed = True
    eliminate_dead_code(graph, changed, fold_expand.__name__)


@register_custom_pass(PassType.POST)
def fold_reduce(graph: torch.fx.Graph) -> None:
    """Remove reduces (such as sum) over size-1 dims: they do not change the values,
    so they can be replaced by the equivalent view op."""
    changed = False
    reduce_tup = (
        torch.ops.aten.sum.dim_IntList,
        torch.ops.aten.mean.dim,
        torch.ops.aten.amax.default,
        torch.ops.aten.amin.default,
        torch.ops.aten.prod.dim_int,
    )
    candidates = [
        node
        for node in graph.nodes
        if node.op == "call_function" and node.target in reduce_tup
    ]

    for reduce in reversed(candidates):
        inp = get_input_node(reduce, 0)
        shape = get_node_shape(inp, allow_symbolic=True)
        if shape is None or len(shape) == 0:
            continue
        # A singleton reduction can still convert the dtype (for example bool to
        # float32 in vector_norm(ord=0)); a view cannot preserve that cast.
        input_dtype = get_node_dtype(inp)
        output_dtype = get_node_dtype(reduce)
        if input_dtype is None or output_dtype is None or input_dtype != output_dtype:
            continue
        dims = get_input_kw_node(reduce, "dim")
        if dims is None or dims == []:
            dims = list(range(len(shape)))
        elif not isinstance(dims, list):
            dims = [dims]
        keep_dim = get_input_kw_node(reduce, "keepdim") or False
        if all(is_statically_one(shape[dim]) for dim in dims):
            with graph.inserting_before(reduce):
                fold_res = _get_fold_result(graph, inp, dims, keep_dim)
            if fold_res:
                reduce.replace_all_uses_with(fold_res)
                graph.erase_node(reduce)
                changed = True
    eliminate_dead_code(graph, changed, fold_reduce.__name__)


@register_custom_pass(PassType.POST)
def fold_sink_view(graph: torch.fx.Graph) -> None:
    """Sink a view past the following activation / pointwise op: compute on the original
    shape first and view afterwards, which helps fusion without changing values."""
    changed = False
    for node in reversed(graph.nodes):
        if not check_view(node):
            continue
        if len(node.users) != 1:
            continue
        view_shape = get_node_shape(node, allow_symbolic=True)
        if view_shape is None:
            continue
        user = next(iter(node.users))
        if check_act_op(user)[0]:
            with graph.inserting_before(user):
                new_act = graph.create_node(
                    op="call_function",
                    target=user.target,
                    args=(node.args[0],),
                    kwargs=user.kwargs,
                    name=user.name + "_replacement",
                )
                propagate_fake_tensor(
                    new_act, node.args[0], lambda fake: user.target(fake, **user.kwargs)
                )
                new_act_view = graph.create_node(
                    op="call_function",
                    target=node.target,
                    args=(new_act, node.args[1]),
                    kwargs=node.kwargs,
                    name=node.name + "_replacement",
                )
                propagate_fake_tensor(
                    new_act_view, new_act, lambda fake: node.target(fake, view_shape)
                )
            user.replace_all_uses_with(new_act_view)
            graph.erase_node(user)
            changed = True
        elif check_support_op(user):
            if user.args[0] is node:
                other_node = user.args[1]
            else:
                other_node = user.args[0]
            if isinstance(other_node, (float, int, bool)):
                other_shape = []
                other_val = other_node
            else:
                other_shape = get_node_shape(other_node, allow_symbolic=True)
                other_val = get_node_meta(other_node)
            result_shape = get_node_shape(user, allow_symbolic=True)
            orig_shape = get_node_shape(node.args[0], allow_symbolic=True)
            if (
                other_shape is not None
                and result_shape is not None
                and view_shape is not None
                and orig_shape is not None
            ):
                no_broadcast_dims = min(len(other_shape), len(orig_shape))
                if shapes_statically_equal(result_shape, view_shape) and (
                    len(other_shape) == 0
                    or shapes_statically_equal(
                        orig_shape[-no_broadcast_dims:],
                        view_shape[-no_broadcast_dims:],
                    )
                ):
                    with graph.inserting_before(user):
                        new_args = list(user.args)
                        for x, arg in enumerate(new_args):
                            if arg is node:
                                new_args[x] = node.args[0]
                                view_index = x
                        new_add = graph.create_node(
                            op="call_function",
                            target=user.target,
                            args=tuple(new_args),
                            kwargs=user.kwargs,
                            name=user.name + "_replacement",
                        )
                        if view_index == 0:
                            propagate_fake_tensor(
                                new_add,
                                node.args[0],
                                lambda fake: user.target(fake, other_val, **user.kwargs),
                            )
                        else:
                            propagate_fake_tensor(
                                new_add,
                                node.args[0],
                                lambda fake: user.target(other_val, fake, **user.kwargs),
                            )
                        new_add_view = graph.create_node(
                            op="call_function",
                            target=node.target,
                            args=(new_add, node.args[1]),
                            kwargs=node.kwargs,
                            name=node.name + "_replacement",
                        )

                        propagate_fake_tensor(
                            new_add_view,
                            new_add,
                            lambda fake: node.target(fake, view_shape),
                        )
                    user.replace_all_uses_with(new_add_view)
                    graph.erase_node(user)
                    changed = True
    eliminate_dead_code(graph, changed, fold_sink_view.__name__)


@register_custom_pass(PassType.POST)
def fold_slice(graph: torch.fx.Graph) -> None:
    """Fold no-op slice / slice_scatter: when the slice range covers the full range,
    replace it with the input to drop the redundant slice."""
    changed = False
    for node in graph.nodes:
        if node.op != "call_function":
            continue

        if node.target == torch.ops.aten.slice.Tensor:
            if _fold_slice(node, graph):
                changed = True
                log.info("FoldSliceLike: Folded slice node %s", node.name)
        elif node.target == torch.ops.aten.slice_scatter.default:
            if _fold_slice_scatter(node, graph):
                log.info("FoldSliceLike: Folded slice_scatter node %s", node.name)
                changed = True
    eliminate_dead_code(graph, changed, fold_slice.__name__)


@register_custom_pass(PassType.POST)
def fold_squeeze(graph: torch.fx.Graph) -> None:
    """Merge adjacent squeeze/unsqueeze: handles chained squeeze->squeeze and the
    mutually inverse squeeze->unsqueeze, both redundant reshapes."""
    changed = False
    for node in reversed(graph.nodes):
        if not check_squeeze_op(node):
            continue
        prev = node.args[0]
        if len(prev.users) > 1:
            continue
        # case1: squeeze -> squeeze
        if check_squeeze_op(prev):
            if len(node.args) == 1:
                node.replace_input_with(prev, prev.args[0])
                changed = True
            elif len(prev.args) == 1:
                node.replace_all_uses_with(prev)
                propagate_fake_tensor(prev, node, lambda x: x)
                graph.erase_node(node)
                changed = True
        # case2: squeeze -> unsqueeze
        elif check_unsqueeze_op(prev):
            if len(node.args) == 1:
                node.replace_input_with(prev, prev.args[0])
                changed = True
            elif match(prev.args[1], node.args[1]):
                node.replace_all_uses_with(prev.args[0])
                propagate_fake_tensor(prev.args[0], node, lambda x: x)
                changed = True
    eliminate_dead_code(graph, changed, fold_squeeze.__name__)


@register_custom_pass(PassType.POST)
def fold_to_copy(graph: torch.fx.Graph) -> None:
    """Remove side-effect-free _to_copy: when dtype/device/memory_format are unchanged
    and the result is not a graph output, replace it with its input."""
    changed = False
    output_node: torch.fx.Node = list(graph.nodes)[-1]
    if output_node.op != "output":
        return
    output_storages = OrderedSet()
    for n in output_node.all_input_nodes:
        identity = get_node_unique_id(n)
        if identity is not None:
            output_storages.add(identity)
    if not output_storages:
        return
    candidates = [
        node
        for node in graph.nodes
        if node.op == "call_function"
        and node.target == torch.ops.aten._to_copy.default
        and has_storage_or_layout(node)
        and get_node_unique_id(node) not in output_storages
    ]

    def _useless_to_copy(copy: torch.fx.Node) -> bool:
        """Tell whether a _to_copy node is a no-op copy: every observable attribute
        (dtype, device, layout, memory_format and so on) matches the input."""
        inp = copy.args[0]
        copy_dtype = copy.kwargs.get("dtype", None)
        copy_meta = get_node_meta(copy)
        in_meta = get_node_meta(inp)
        if copy_meta is None or in_meta is None:
            return False
        if copy_dtype is not None and copy_dtype != in_meta.dtype:
            return False
        if in_meta.dtype != copy_meta.dtype:
            return False
        if "layout" in copy.kwargs:
            return False

        if hasattr(copy_meta, "device") and hasattr(in_meta, "device"):
            if in_meta.device != copy_meta.device:
                return False

        if "pin_memory" in copy.kwargs or "non_blocking" in copy.kwargs:
            return False
        if "memory_format" in copy.kwargs:
            return (
                "tensor_meta" in inp.meta
                and "tensor_meta" in copy.meta
                and inp.meta["tensor_meta"].memory_format
                == copy.meta["tensor_meta"].memory_format
            )
        return True

    for _to_copy in candidates:
        if _useless_to_copy(_to_copy):
            _to_copy.replace_all_uses_with(_to_copy.args[0])
            propagate_fake_tensor(_to_copy.args[0], _to_copy, lambda x: x)
            graph.erase_node(_to_copy)
            changed = True
    eliminate_dead_code(graph, changed, fold_to_copy.__name__)


@register_custom_pass(PassType.POST)
def view_fold_pass(graph) -> None:
    """Fold chained view-like ops: collapse a view/reshape/squeeze/unsqueeze chain into a
    single reshape, and drop identity views whose target shape equals the input shape."""
    changed = False
    view_tup = (
        torch.ops.aten.view.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten._unsafe_view.default,
    )
    _view_like_ops = (
        torch.ops.aten.view.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten._unsafe_view.default,
        torch.ops.aten.squeeze.default,
        torch.ops.aten.squeeze.dim,
        torch.ops.aten.squeeze.dims,
        torch.ops.aten.unsqueeze.default,
    )
    candidates = [
        node
        for node in graph.nodes
        if node.op == "call_function" and node.target in view_tup
    ]
    for view in candidates:
        inp = view.args[0]
        if (
            isinstance(inp, torch.fx.Node)
            and inp.op == "call_function"
            and inp.target in _view_like_ops
        ):
            view.replace_input_with(inp, inp.args[0])
            changed = True
        else:
            target_shape = view.args[1]
            if not isinstance(target_shape, (list, tuple)):
                continue
            target_shape = resolve_size_list(target_shape)
            if target_shape is None:
                continue
            inp_shape = get_node_shape(inp, allow_symbolic=True)
            if inp_shape is not None:
                if shapes_statically_equal(target_shape, list(inp_shape)):
                    view.replace_all_uses_with(inp)
                    propagate_fake_tensor(inp, view, lambda x: x)
                    graph.erase_node(view)
                    changed = True
    eliminate_dead_code(graph, changed, view_fold_pass.__name__)


@register_custom_pass(PassType.POST)
def fold_where(graph: torch.fx.Graph) -> None:
    """Fold a where whose branches are identical: when the true / false branches hold the
    same value (or are both all-0 / all-1), replace the where with either branch."""
    changed = False

    for where in reversed(graph.nodes):
        if not check_where_op(where):
            continue
        inp = where.args[1]
        other = where.args[2]
        if (
            (inp == other)
            or (is_one_like(inp) and is_one_like(other))
            or (is_zero_like(inp) and is_zero_like(other))
        ):
            with graph.inserting_before(where):
                res = get_binary_fold_result(graph, inp, where.meta)

            if res is not None:
                where.replace_all_uses_with(res)
                graph.erase_node(where)
                changed = True
    eliminate_dead_code(graph, changed, fold_where.__name__)


@register_custom_pass(PassType.POST)
def fold_redundant_ops(graph: torch.fx.Graph):
    """Remove a redundant view->squeeze pair: when the squeeze output shape/dtype after
    the view matches the view input exactly, replace the whole chain with that input."""
    changed = False
    while True:
        any_removed = False
        nodes = list(graph.nodes)
        for node in nodes:
            if node.op != "call_function":
                continue
            if node.target not in (
                torch.ops.aten.view.default,
                torch.ops.aten.reshape.default,
            ):
                continue

            view_node = node
            if not view_node.args:
                continue
            first_arg = view_node.args[0]
            if not isinstance(first_arg, torch.fx.Node):
                continue
            users = list(view_node.users)
            for user in users:
                if (
                    user.op != "call_function"
                    or user.target != torch.ops.aten.squeeze.dim
                ):
                    continue
                squeeze_node = user
                if not squeeze_node.args:
                    continue
                if squeeze_node.args[0] is not view_node:
                    continue
                in_meta = _get_tensor_meta(first_arg)
                squeeze_out_meta = _get_tensor_meta(squeeze_node)
                in_shape = get_node_shape(first_arg, allow_symbolic=True)
                squeeze_out_shape = get_node_shape(squeeze_node, allow_symbolic=True)
                if in_meta is None or squeeze_out_meta is None:
                    continue
                if in_shape is None or squeeze_out_shape is None:
                    continue
                if not shapes_statically_equal(in_shape, squeeze_out_shape):
                    continue
                if in_meta.dtype != squeeze_out_meta.dtype:
                    continue
                squeeze_node.replace_all_uses_with(first_arg)
                propagate_fake_tensor(first_arg, squeeze_node, lambda x: x)
                graph.erase_node(squeeze_node)
                if not list(view_node.users):
                    graph.erase_node(view_node)

                any_removed = True
                changed = True
                break

            if any_removed:
                break

        if not any_removed:
            break
    eliminate_dead_code(graph, changed, fold_redundant_ops.__name__)


def _collect_output_feeding_nodes(graph):
    output_node = list(graph.nodes)[-1]
    if output_node.op != "output":
        return set()
    reachable = set()
    stack = list(output_node.all_input_nodes)
    while stack:
        cur = stack.pop()
        if cur in reachable:
            continue
        reachable.add(cur)
        for inp in cur.all_input_nodes:
            if inp not in reachable:
                stack.append(inp)
    return reachable


@register_custom_pass(PassType.PRE)
def dtype_optimal_pass(graph: torch.fx.Graph) -> None:
    """Narrow unnecessary int64 to int32: if the values of torch.arange or to(int64)
    fit safely in int32, downgrade the dtype to cut memory traffic and compute cost."""
    output_feeders = _collect_output_feeding_nodes(graph)
    cast_dtype_limit = [torch.float32, torch.int32, torch.bool, torch.int16, torch.int8]
    changed = False
    for node in list(graph.nodes):  # use list to avoid mutating while iterating
        # filter out the output node
        if node in output_feeders:
            continue
        if (
            node.op == "call_function"
            and node.target == torch.arange
            and node.kwargs.get("dtype", None) == torch.int64
        ):
            # step 1: extract start/end/step dynamically (handles different args lengths)
            args_len = len(node.args)
            start = 0
            end = None
            step = 1
            if args_len == 1:
                end = node.args[0]  # arange(end)
            elif args_len == 2:
                start = node.args[0]
                end = node.args[1]  # arange(start, end)
            elif args_len >= 3:
                start = node.args[0]
                end = node.args[1]
                step = node.args[2]  # arange(start, end, step)
            # merge kwargs overrides (e.g. a user-specified kwargs['start'])
            start = node.kwargs.get("start", start)
            end = node.kwargs.get("end", end)
            step = node.kwargs.get("step", step)
            # if end is None, treat it as unbounded and skip (rare, but safe)
            if end is None:
                continue
            # Normalize start/end/step (symbolic allowed); elements always lie in
            # [start, end), so downgrade is safe once both bounds provably fit int32; step must be a nonzero int.
            r_start = resolve_size_arg(start)
            r_end = resolve_size_arg(end)
            r_step = resolve_size_arg(step)
            if r_start is None or r_end is None or r_step is None:
                continue
            if not isinstance(r_step, int) or r_step == 0:
                continue
            if statically_fits_int32(r_start, r_end):
                node.kwargs = {**node.kwargs, "dtype": torch.int32}
                changed = True
        if node.op == "call_method":
            input_node = node.args[0]
            input_fake = (
                input_node.meta.get("example_value", None)
                if hasattr(input_node, "meta")
                else None
            )
            input_dtype = (
                input_fake.dtype if isinstance(input_fake, torch.Tensor) else None
            )
            target_dtype = (
                node.args[1] if len(node.args) > 1 else node.kwargs.get("dtype", None)
            )
            if (
                input_dtype in cast_dtype_limit
                and node.target == "to"
                and target_dtype == torch.int64
            ):
                if len(node.args) > 1:
                    node.args = (node.args[0], torch.int32)  # update the positional dtype
                else:
                    node.kwargs = {
                        **node.kwargs,
                        "dtype": torch.int32,
                    }  # update the kwargs dtype
                changed = True
    eliminate_dead_code(graph, changed, dtype_optimal_pass.__name__, False)


@register_custom_pass(PassType.PRE)
def fusion_attention_v3_pass(graph: torch.fx.Graph) -> None:
    """Upgrade npu_fusion_attention to v3: replace the node with the equivalent v3 op,
    keeping all arguments and metadata, to enable the faster implementation."""
    changed = False
    for node in list(graph.nodes):  # use list to avoid mutating the graph while iterating
        if (
            node.op == "call_function"
            and node.target == torch.ops.npu.npu_fusion_attention.default
        ):
            # create a new node calling the v3 version
            with graph.inserting_before(node):
                new_node = graph.call_function(
                    torch.ops.npu.npu_fusion_attention_v3.default,
                    args=node.args,
                    kwargs=node.kwargs,
                )
                new_node.meta.update(node.meta)
            node.replace_all_uses_with(new_node)
            graph.erase_node(node)
            changed = True
    eliminate_dead_code(graph, changed, fusion_attention_v3_pass.__name__, False)


@register_custom_pass(PassType.POST)
def cat_to_view_pass(graph: torch.fx.Graph) -> None:
    """Turn a cat of slices from one parent tensor into a view or roll: when the slices
    fully cover a dim the cat is an identity view or a cyclic shift, so no data moves."""
    target_cat = torch.ops.aten.cat.default
    target_slice = torch.ops.aten.slice.Tensor
    changed = False

    for cat in list(graph.nodes):
        if cat.op != "call_function" or cat.target != target_cat:
            continue
        if not cat.args:
            continue
        cat_inputs = cat.args[0]
        if not isinstance(cat_inputs, (list, tuple)) or len(cat_inputs) < 2:
            continue
        cat_shape = get_node_shape(cat, allow_symbolic=True)
        if cat_shape is None:
            continue
        rank = len(cat_shape)
        cat_dim_raw = cat.args[1] if len(cat.args) > 1 else cat.kwargs.get("dim", 0)
        if not isinstance(cat_dim_raw, int):
            continue
        cat_dim = cat_dim_raw + rank if cat_dim_raw < 0 else cat_dim_raw

        parent = None
        intervals = []
        valid = True
        all_static = True
        for inp in cat_inputs:
            if not (
                isinstance(inp, torch.fx.Node)
                and inp.op == "call_function"
                and inp.target == target_slice
                and len(inp.args) >= 2
            ):
                valid = False
                break
            p = inp.args[0]
            sl_dim_raw = inp.args[1]
            if not isinstance(sl_dim_raw, int):
                valid = False
                break
            sl_dim = sl_dim_raw + rank if sl_dim_raw < 0 else sl_dim_raw
            if sl_dim != cat_dim:
                valid = False
                break
            sl_step = inp.args[4] if len(inp.args) > 4 else 1
            if sl_step not in (1, None):
                valid = False
                break
            sl_start = inp.args[2] if len(inp.args) > 2 else 0
            sl_end = inp.args[3] if len(inp.args) > 3 else None
            r_start = resolve_size_arg(0 if sl_start is None else sl_start)
            r_end = None if sl_end is None else resolve_size_arg(sl_end)
            if r_start is None or (sl_end is not None and r_end is None):
                valid = False
                break
            if not isinstance(r_start, int) or (
                r_end is not None and not isinstance(r_end, int)
            ):
                all_static = False
            if parent is None:
                parent = p
            elif parent is not p:
                valid = False
                break
            intervals.append((r_start, r_end))

        if not valid or parent is None:
            continue
        parent_shape = get_node_shape(parent, allow_symbolic=True)
        if parent_shape is None or len(parent_shape) != rank:
            continue
        if not shapes_statically_equal(parent_shape, cat_shape):
            continue
        dim_size = parent_shape[cat_dim]

        if not (all_static and isinstance(dim_size, int)):
            # Symbolic path: negative indices cannot be reliably normalized under
            # symbols; only fold when the slices, in cat input order, contiguously
            # cover the full dim length from 0 (identity view); skip rotation cases.
            expected = 0
            ok_sym = True
            for s, e in intervals:
                e_eff = dim_size if e is None else e
                if not statically_known_geq(s, 0) or not statically_known_eq(
                    s, expected
                ):
                    ok_sym = False
                    break
                expected = e_eff
            if ok_sym and statically_known_eq(expected, dim_size):
                cat.replace_all_uses_with(parent)
                changed = True
                log.info(
                    "cat_to_view_pass: collapsed cat(%d slices, dim=%d) of %s "
                    "-> identity view (dynamic full cover)",
                    len(cat_inputs),
                    cat_dim,
                    parent.name,
                )
            continue

        dim_size = int(dim_size)

        normalised = []
        ok = True
        for s, e in intervals:
            s_norm = s if s >= 0 else s + dim_size
            e_norm = dim_size if e is None else (e if e >= 0 else e + dim_size)
            e_norm = min(e_norm, dim_size)
            if s_norm < 0 or e_norm <= s_norm:
                ok = False
                break
            normalised.append((s_norm, e_norm))
        if not ok:
            continue

        sorted_intervals = sorted(normalised, key=lambda se: se[0])
        expected = 0
        full_cover = True
        for s, e in sorted_intervals:
            if s != expected:
                full_cover = False
                break
            expected = e
        if not full_cover or expected != dim_size:
            continue

        if normalised == sorted_intervals:
            cat.replace_all_uses_with(parent)
            changed = True
            log.info(
                "cat_to_view_pass: collapsed cat(%d slices, dim=%d) of %s "
                "-> identity view (full cover [0, %d))",
                len(cat_inputs),
                cat_dim,
                parent.name,
                dim_size,
            )
            continue

        rotation = None
        n_blocks = len(sorted_intervals)
        for i in range(1, n_blocks):
            if normalised == sorted_intervals[i:] + sorted_intervals[:i]:
                rotation = i
                break
        if rotation is None:
            continue

        shift = -normalised[0][0]

        parent_fake = parent.meta.get("val")
        fake_mode = (
            getattr(parent_fake, "fake_mode", None) if parent_fake is not None else None
        )
        roll_fake = None
        if fake_mode is not None and parent_fake is not None:
            try:
                with fake_mode:
                    roll_fake = torch.ops.aten.roll.default(
                        parent_fake,
                        [shift],
                        [cat_dim],
                    )
            except Exception:
                roll_fake = None

        with graph.inserting_before(cat):
            roll_node = graph.call_function(
                torch.ops.aten.roll.default,
                args=(parent, [shift], [cat_dim]),
            )
            if roll_fake is not None:
                roll_node.meta["val"] = roll_fake
            elif "val" in cat.meta:
                roll_node.meta["val"] = cat.meta["val"]

        cat.replace_all_uses_with(roll_node)
        changed = True
        log.info(
            "cat_to_view_pass: collapsed cat(%d slices, dim=%d) of %s "
            "-> roll(shift=%d) (cyclic rotation of full cover [0, %d))",
            len(cat_inputs),
            cat_dim,
            parent.name,
            shift,
            dim_size,
        )

    eliminate_dead_code(graph, changed, cat_to_view_pass.__name__)


_REPEAT_BROADCAST_FRIENDLY_OPS = frozenset(
    (
        torch.ops.aten.mul.Tensor,
        torch.ops.aten.add.Tensor,
        torch.ops.aten.sub.Tensor,
        torch.ops.aten.div.Tensor,
        torch.ops.aten.where.self,
        torch.ops.aten.eq.Tensor,
        torch.ops.aten.ne.Tensor,
        torch.ops.aten.lt.Tensor,
        torch.ops.aten.le.Tensor,
        torch.ops.aten.gt.Tensor,
        torch.ops.aten.ge.Tensor,
        torch.ops.aten.eq.Scalar,
        torch.ops.aten.ne.Scalar,
        torch.ops.aten.lt.Scalar,
        torch.ops.aten.le.Scalar,
        torch.ops.aten.gt.Scalar,
        torch.ops.aten.ge.Scalar,
        torch.ops.aten.logical_and.default,
        torch.ops.aten.logical_or.default,
        torch.ops.aten.logical_xor.default,
        torch.ops.aten.logical_not.default,
        torch.ops.aten.bitwise_and.Tensor,
        torch.ops.aten.bitwise_or.Tensor,
        torch.ops.aten.bitwise_xor.Tensor,
        torch.ops.aten.bitwise_not.default,
        torch.ops.aten.maximum.default,
        torch.ops.aten.minimum.default,
        torch.ops.aten.fmod.Tensor,
        torch.ops.aten.pow.Tensor_Tensor,
        torch.ops.aten.masked_fill.Scalar,
        torch.ops.aten.masked_fill.Tensor,
    )
)


@register_custom_pass(PassType.POST)
def repeat_to_expand_pass(graph: torch.fx.Graph) -> None:
    """Rewrite a broadcast-only repeat as expand: when every user supports broadcasting,
    replace the physically copying repeat with a zero-copy expand."""
    target_repeat = torch.ops.aten.repeat.default
    changed = False

    for rpt in list(graph.nodes):
        if rpt.op != "call_function" or rpt.target is not target_repeat:
            continue
        if len(rpt.args) < 2:
            continue
        inp = rpt.args[0]
        repeats = rpt.args[1]
        if not isinstance(inp, torch.fx.Node):
            continue
        if not isinstance(repeats, (list, tuple)):
            continue

        in_shape = get_node_shape(inp, allow_symbolic=True)
        if in_shape is None:
            continue
        if len(repeats) != len(in_shape):
            continue

        # Only broadcast (no physical copy) can be rewritten: each dim either is
        # not repeated (r==1, output keeps the original dim, may be symbolic) or the
        # original dim is provably 1 (output dim is r). repeats must be int constants.
        valid = True
        out_shape = []
        for r, s in zip(repeats, in_shape):
            r = resolve_size_arg(r)
            if not isinstance(r, int):
                valid = False
                break
            if r == 1:
                out_shape.append(s)
            elif is_statically_one(s):
                out_shape.append(r)
            else:
                valid = False
                break
        if not valid:
            continue

        users_ok = all(
            (u.op == "call_function" and u.target in _REPEAT_BROADCAST_FRIENDLY_OPS)
            for u in rpt.users
        )
        if not users_ok or not list(rpt.users):
            continue

        inp_fake = inp.meta.get("val")
        fake_mode = (
            getattr(inp_fake, "fake_mode", None) if inp_fake is not None else None
        )

        with graph.inserting_before(rpt):
            # Symbolic dims in the output shape all come from inp itself; materialize as sym_size refs.
            expand_shape = materialize_shape(graph, out_shape, inp)
            if expand_shape is None:
                continue
            exp = graph.call_function(
                torch.ops.aten.expand.default,
                args=(inp, expand_shape),
            )
        if "val" in rpt.meta:
            exp.meta["val"] = rpt.meta["val"]
        elif fake_mode is not None and inp_fake is not None:
            try:
                with fake_mode:
                    exp.meta["val"] = torch.ops.aten.expand.default(
                        inp_fake,
                        out_shape,
                    )
            except Exception:
                pass

        rpt.replace_all_uses_with(exp)
        changed = True
        log.info(
            "repeat_to_expand_pass: rewrote repeat(%s, %s) -> "
            "expand(%s, %s) (broadcast-only, %d consumer%s)",
            inp.name,
            list(repeats),
            inp.name,
            out_shape,
            len(exp.users),
            "" if len(exp.users) == 1 else "s",
        )

    eliminate_dead_code(graph, changed, repeat_to_expand_pass.__name__)


_IOTA_DTYPE_TRANSPARENT_OPS = frozenset(
    (
        torch.ops.aten.view.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten._unsafe_view.default,
        torch.ops.aten.unsqueeze.default,
        torch.ops.aten.squeeze.default,
        torch.ops.aten.squeeze.dim,
        torch.ops.aten.squeeze.dims,
        torch.ops.aten.permute.default,
        torch.ops.aten.transpose.int,
        torch.ops.aten.expand.default,
        torch.ops.aten.broadcast_to.default,
        torch.ops.aten.clone.default,
        torch.ops.aten.add.Tensor,
        torch.ops.aten.sub.Tensor,
        torch.ops.aten.mul.Tensor,
        torch.ops.aten.neg.default,
        torch.ops.aten.abs.default,
    )
)

_IOTA_DTYPE_CLOSING_OPS = frozenset(
    (
        torch.ops.aten.ge.Scalar,
        torch.ops.aten.ge.Tensor,
        torch.ops.aten.gt.Scalar,
        torch.ops.aten.gt.Tensor,
        torch.ops.aten.le.Scalar,
        torch.ops.aten.le.Tensor,
        torch.ops.aten.lt.Scalar,
        torch.ops.aten.lt.Tensor,
        torch.ops.aten.eq.Scalar,
        torch.ops.aten.eq.Tensor,
        torch.ops.aten.ne.Scalar,
        torch.ops.aten.ne.Tensor,
        torch.ops.aten._to_copy.default,
        torch.ops.prims.convert_element_type.default,
    )
)


def _prims_iota_endpoints(node):
    """Return the two endpoints (start, last) of a prims.iota sequence (may be symbolic);
    all elements lie within [min(start,last), max(start,last)]. None if args are unresolvable."""
    if not (
        node.op == "call_function"
        and node.target is torch.ops.prims.iota.default
        and node.args
    ):
        return None
    length = resolve_size_arg(node.args[0])
    start = resolve_size_arg(node.kwargs.get("start", 0))
    step = resolve_size_arg(node.kwargs.get("step", 1))
    if length is None or start is None or step is None:
        return None
    if isinstance(length, int) and length <= 0:
        return (start, start)
    last = start + (length - 1) * step
    return (start, last)


def _collect_iota_downcast_closure(iota_node):
    """Collect every intermediate node from iota through dtype-transparent ops up to a
    terminating op; return None if an unsupported op appears and narrowing is unsafe."""
    middle_ids = OrderedSet()
    queue = [iota_node]
    while queue:
        cur = queue.pop(0)
        for user in cur.users:
            if user.op != "call_function":
                return None
            t = user.target
            if t in _IOTA_DTYPE_CLOSING_OPS:
                continue
            if t in _IOTA_DTYPE_TRANSPARENT_OPS:
                if id(user) in middle_ids:
                    continue
                middle_ids.add(id(user))
                queue.append(user)
                continue
            return None
    return middle_ids


def _hashable_const_key(value):
    """Turn constant args (including nested list/tuple/dict) into a hashable key for CSE."""
    if isinstance(value, list):
        return ("__list__",) + tuple(_hashable_const_key(v) for v in value)
    if isinstance(value, tuple):
        return ("__tuple__",) + tuple(_hashable_const_key(v) for v in value)
    if isinstance(value, dict):
        return ("__dict__",) + tuple(
            sorted((k, _hashable_const_key(v)) for k, v in value.items())
        )
    hash(value)
    return value


def _collect_mutation_buffer_ids(graph):
    """Collect buffer ids that must stay distinct for mutation and reinplacing.
    For auto_functionalized_v2, only the writable bases need protection.
    Matches triton_kernel_wrapper_mutation, triton_kernel_wrapper_functional and
    ATen in-place ops (detected through both __name__ and _schema.name).
    Walks args/kwargs (including nested dict/list) rather than relying on node.users."""

    def _is_mutation_node(n):
        if n.op != "call_function":
            return False
        target = n.target
        name = getattr(target, "__name__", "") or ""
        if name.startswith("triton_kernel_wrapper") or name.endswith("_"):
            return True
        if isinstance(target, torch._ops.OpOverload):
            schema_name = getattr(getattr(target, "_schema", None), "name", "")
            if schema_name.endswith("_"):
                return True
        return False

    def _collect_nodes(val, out):
        if isinstance(val, torch.fx.Node):
            out.add(id(val))
        elif isinstance(val, dict):
            for v in val.values():
                _collect_nodes(v, out)
        elif isinstance(val, (list, tuple)):
            for v in val:
                _collect_nodes(v, out)

    ids = set()
    for n in graph.nodes:
        if (
            n.op == "call_function"
            and n.target is torch.ops.higher_order.auto_functionalized_v2
        ):
            # Sharing a base across calls forces reinplacing to clone it.
            _collect_nodes(n.kwargs.get("_all_bases", ()), ids)
            continue
        if not _is_mutation_node(n):
            continue
        for a in n.args:
            _collect_nodes(a, ids)
        for v in n.kwargs.values():
            _collect_nodes(v, ids)
    return ids


def _cse_constant_call(graph, target, mutation_buf_ids=None):
    """Common subexpression elimination over constant-argument calls of a given target:
    repeated calls with the same args/kwargs keep the first and reuse its result.
    Nodes referenced by mutations are excluded, so several mutations never share a buffer."""
    if mutation_buf_ids is None:
        mutation_buf_ids = _collect_mutation_buffer_ids(graph)
    seen = {}
    changed = False
    for n in list(graph.nodes):
        if n.op != "call_function" or n.target is not target:
            continue
        if id(n) in mutation_buf_ids:
            continue
        try:
            key = (
                tuple(_hashable_const_key(a) for a in n.args),
                tuple(sorted((k, _hashable_const_key(v)) for k, v in n.kwargs.items())),
            )
        except TypeError:
            continue
        if key in seen:
            n.replace_all_uses_with(seen[key])
            changed = True
        else:
            seen[key] = n
    return changed


@register_custom_pass(PassType.POST)
def fold_iota_arithmetic_pass(graph: torch.fx.Graph) -> None:
    """Run constant CSE over iota/arange/full and try to narrow an int64 iota whose range
    fits in int32; also simplify cmp(sub(a,b),0) into cmp(a,b)."""
    changed = False

    iota_target = torch.ops.prims.iota.default
    mutation_buf_ids = _collect_mutation_buffer_ids(graph)
    for tgt in (
        iota_target,
        torch.ops.aten.arange.default,
        torch.ops.aten.full.default,
    ):
        if _cse_constant_call(graph, tgt, mutation_buf_ids):
            changed = True

    for iota in list(graph.nodes):
        if iota.op != "call_function" or iota.target is not iota_target:
            continue
        if iota.kwargs.get("dtype") is not torch.int64:
            continue
        endpoints = _prims_iota_endpoints(iota)
        if endpoints is None:
            continue
        if not statically_fits_int32(*endpoints):
            continue

        fake = iota.meta.get("val")
        fake_mode = getattr(fake, "fake_mode", None) if fake is not None else None
        if fake_mode is None:
            continue

        middle_ids = _collect_iota_downcast_closure(iota)
        if middle_ids is None:
            continue

        new_kwargs = dict(iota.kwargs)
        new_kwargs["dtype"] = torch.int32
        iota.kwargs = new_kwargs
        refresh_fake_meta(iota, fake_mode)
        if iota.meta.get("val") is None or iota.meta["val"].dtype is not torch.int32:
            new_kwargs["dtype"] = torch.int64
            iota.kwargs = new_kwargs
            refresh_fake_meta(iota, fake_mode)
            continue

        middle_nodes_in_topo = [n for n in graph.nodes if id(n) in middle_ids]
        for n in middle_nodes_in_topo:
            refresh_fake_meta(n, fake_mode)
        for n in list(graph.nodes):
            if (
                n.op == "call_function"
                and n.target in _IOTA_DTYPE_CLOSING_OPS
                and any(u is iota or id(u) in middle_ids for u in n.all_input_nodes)
            ):
                refresh_fake_meta(n, fake_mode)

        changed = True
        log.info(
            "fold_iota_arithmetic_pass: downcast iota int64 -> int32"
            " (%d transparent user%s in closure)",
            len(middle_ids),
            "" if len(middle_ids) == 1 else "s",
        )

    cmp_scalar_to_tensor = {
        torch.ops.aten.ge.Scalar: torch.ops.aten.ge.Tensor,
        torch.ops.aten.gt.Scalar: torch.ops.aten.gt.Tensor,
        torch.ops.aten.le.Scalar: torch.ops.aten.le.Tensor,
        torch.ops.aten.lt.Scalar: torch.ops.aten.lt.Tensor,
        torch.ops.aten.eq.Scalar: torch.ops.aten.eq.Tensor,
        torch.ops.aten.ne.Scalar: torch.ops.aten.ne.Tensor,
    }

    for cmp in list(graph.nodes):
        if cmp.op != "call_function" or cmp.target not in cmp_scalar_to_tensor:
            continue
        if len(cmp.args) < 2:
            continue
        sub = cmp.args[0]
        rhs = cmp.args[1]
        if not (isinstance(rhs, (int, float)) and rhs == 0):
            continue
        if not (
            isinstance(sub, torch.fx.Node)
            and sub.op == "call_function"
            and sub.target == torch.ops.aten.sub.Tensor
        ):
            continue
        if len(sub.args) < 2:
            continue
        alpha = sub.kwargs.get("alpha", 1)
        if alpha != 1:
            continue

        a, b = sub.args[0], sub.args[1]
        # the identity cmp(a - b, 0) == cmp(a, b) holds whether b is a tensor or a scalar,
        # but the aten comparison overload must match: use .Tensor when b is a tensor and
        # keep .Scalar when b is a scalar (int/float), otherwise this raises
        # "Expected a value of type 'Tensor' ... but instead found type 'float'".
        b_is_tensor = isinstance(b, torch.fx.Node) and isinstance(
            b.meta.get("val"), torch.Tensor
        )
        if b_is_tensor:
            new_target = cmp_scalar_to_tensor[cmp.target]
        elif isinstance(b, (int, float, bool)):
            new_target = cmp.target
        else:
            continue
        with graph.inserting_before(cmp):
            new_cmp = graph.call_function(new_target, args=(a, b))
        if "val" in cmp.meta:
            new_cmp.meta["val"] = cmp.meta["val"]
        cmp.replace_all_uses_with(new_cmp)
        changed = True
        log.info(
            "fold_iota_arithmetic_pass: folded %s(sub(a, b), 0) -> %s(a, b)",
            cmp.target,
            new_target,
        )

    eliminate_dead_code(graph, changed, fold_iota_arithmetic_pass.__name__)


def _extract_const_full_scalar(node):
    """Extract the constant fill scalar from an aten.full node;
    return None if the node is not a full or the fill value is not a scalar."""
    if not (
        isinstance(node, torch.fx.Node)
        and node.op == "call_function"
        and node.target == torch.ops.aten.full.default
    ):
        return None
    if len(node.args) < 2:
        return None
    v = node.args[1]
    return v if isinstance(v, (int, float, bool)) else None


@register_custom_pass(PassType.POST)
def broadcast_const_mask_compress(graph: torch.fx.Graph) -> None:
    """Collapse cast(where(bool_mask, full(c1), full(c2))): when the two constants form a
    0/1 choice, replace the where+cast with the mask itself (or logical_not(mask))."""
    changed = False

    for node in list(graph.nodes):
        if not is_cast_node(node):
            continue
        target_dtype = normalize_dtype(get_cast_dtype(node))
        if target_dtype is None:
            continue

        w = node.args[0] if node.args else None
        if not (
            isinstance(w, torch.fx.Node)
            and w.op == "call_function"
            and w.target == torch.ops.aten.where.self
        ):
            continue
        if len(w.args) < 3:
            continue

        w_users = [u for u in w.users if u.op != "output"]
        if len(w_users) != 1 or w_users[0] is not node:
            continue

        cond, full_t, full_f = w.args[0], w.args[1], w.args[2]
        if not (isinstance(cond, torch.fx.Node) and get_node_dtype(cond) == torch.bool):
            continue

        t_val = _extract_const_full_scalar(full_t)
        f_val = _extract_const_full_scalar(full_f)
        if t_val is None or f_val is None:
            continue

        t_true = bool(t_val)
        f_true = bool(f_val)
        if t_true == f_true:
            continue

        if target_dtype != torch.bool:
            if not ((t_val == 1 and f_val == 0) or (t_val == 0 and f_val == 1)):
                continue

        if t_true:
            new_cond = cond
            replacement_kind = "mask"
        else:
            cond_fake = cond.meta.get("val")
            fake_mode = (
                getattr(cond_fake, "fake_mode", None) if cond_fake is not None else None
            )

            with graph.inserting_before(node):
                new_cond = graph.call_function(
                    torch.ops.aten.logical_not.default,
                    args=(cond,),
                )
            if fake_mode is not None:
                try:
                    with fake_mode:
                        new_cond.meta["val"] = torch.ops.aten.logical_not.default(
                            cond_fake
                        )
                except Exception:
                    pass
            replacement_kind = "logical_not(mask)"

        if target_dtype == torch.bool:
            node.replace_all_uses_with(new_cond)
            action = "drop cast, substitute mask"
        else:
            node.replace_input_with(w, new_cond)
            action = "rewire cast input from where -> mask"

        changed = True

        log.info(
            "broadcast_const_mask_compress: collapsed "
            "cast[%s](where(bool_mask, full(%s), full(%s))) -> %s "
            "(%s; dropping explicit broadcast to %s)",
            target_dtype,
            t_val,
            f_val,
            replacement_kind,
            action,
            get_node_shape(w, allow_symbolic=True),
        )

    eliminate_dead_code(graph, changed, broadcast_const_mask_compress.__name__)


def _is_zero_tensor_source(node):
    """Tell whether a node is an all-zero source: scalar 0, or zeros / zeros_like / full(0)."""
    if isinstance(node, (int, float)) and node == 0:
        return True
    if not isinstance(node, torch.fx.Node):
        return False
    if node.op != "call_function":
        return False
    if node.target in (
        torch.ops.aten.zeros.default,
        torch.ops.aten.zeros_like.default,
    ):
        return True
    if node.target is torch.ops.aten.full.default:
        fill = node.args[1] if len(node.args) > 1 else None
        return isinstance(fill, (int, float, bool)) and fill == 0
    return False


def _strip_logical_not(node):
    """Strip the outermost logical / bitwise not and return (inner node, was_negated);
    if there is no not, return the node unchanged with False."""
    if not isinstance(node, torch.fx.Node) or node.op != "call_function":
        return node, False
    if node.target is torch.ops.aten.logical_not.default:
        return node.args[0], True
    if (
        node.target is torch.ops.aten.bitwise_not.default
        and get_node_dtype(node.args[0]) == torch.bool
    ):
        return node.args[0], True
    return node, False


def _are_logically_negated_masks(m1, m2):
    """Tell whether two masks are exact complements: same base node, not on one side only."""
    if m1 is m2:
        return False
    s1, neg1 = _strip_logical_not(m1)
    s2, neg2 = _strip_logical_not(m2)
    return s1 is s2 and (neg1 ^ neg2)


def _match_masked_zero_where(node):
    """Match where(mask, val, 0) and return (mask, val), otherwise None."""
    if not (
        isinstance(node, torch.fx.Node)
        and node.op == "call_function"
        and node.target is torch.ops.aten.where.self
        and len(node.args) == 3
    ):
        return None
    cond, val, other = node.args
    if not isinstance(cond, torch.fx.Node):
        return None
    if not isinstance(val, torch.fx.Node):
        return None
    if not _is_zero_tensor_source(other):
        return None
    return cond, val


@register_custom_pass(PassType.POST)
def masked_add_compose_pass(graph: torch.fx.Graph) -> None:
    """Fuse where(m, a, 0) + where(~m, b, 0) into a single where(m, a, b):
    adding two complementary masked values equals one select, saving an add and a where."""
    changed = False

    for add in list(graph.nodes):
        if add.op != "call_function" or add.target is not torch.ops.aten.add.Tensor:
            continue
        if len(add.args) < 2:
            continue
        alpha = add.kwargs.get("alpha", 1)
        if alpha != 1:
            continue

        lhs_match = _match_masked_zero_where(add.args[0])
        rhs_match = _match_masked_zero_where(add.args[1])
        if lhs_match is None or rhs_match is None:
            continue
        w_lhs, w_rhs = add.args[0], add.args[1]
        if len(w_lhs.users) != 1 or len(w_rhs.users) != 1:
            continue
        m_lhs, v_lhs = lhs_match
        m_rhs, v_rhs = rhs_match
        if not _are_logically_negated_masks(m_lhs, m_rhs):
            continue

        _, m_lhs_is_neg = _strip_logical_not(m_lhs)
        if m_lhs_is_neg:
            mask_pos, val_pos, val_neg = m_rhs, v_rhs, v_lhs
        else:
            mask_pos, val_pos, val_neg = m_lhs, v_lhs, v_rhs

        pos_fake = val_pos.meta.get("val")
        fake_mode = (
            getattr(pos_fake, "fake_mode", None) if pos_fake is not None else None
        )

        with graph.inserting_before(add):
            new_where = graph.call_function(
                torch.ops.aten.where.self,
                args=(mask_pos, val_pos, val_neg),
            )
        if fake_mode is not None:
            try:
                mp_fake = mask_pos.meta.get("val")
                vp_fake = val_pos.meta.get("val")
                vn_fake = val_neg.meta.get("val")
                if None not in (mp_fake, vp_fake, vn_fake):
                    with fake_mode:
                        new_where.meta["val"] = torch.ops.aten.where.self(
                            mp_fake, vp_fake, vn_fake
                        )
            except Exception:
                pass
        if "val" not in new_where.meta and "val" in add.meta:
            new_where.meta["val"] = add.meta["val"]

        add.replace_all_uses_with(new_where)
        changed = True
        log.info(
            "masked_add_compose_pass: folded "
            "where(m, a, 0) + where(~m, b, 0) -> where(m, a, b) "
            "(mask=%s)",
            mask_pos.name,
        )

    eliminate_dead_code(graph, changed, masked_add_compose_pass.__name__)


_BCM_VIEW_CHAIN_OPS = frozenset(
    (
        torch.ops.aten.unsqueeze.default,
        torch.ops.aten.squeeze.default,
        torch.ops.aten.squeeze.dim,
        torch.ops.aten.squeeze.dims,
        torch.ops.aten.view.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten._unsafe_view.default,
        torch.ops.aten.expand.default,
        torch.ops.aten.broadcast_to.default,
        torch.ops.aten.flatten.using_ints,
    )
)


def _walk_back_view_chain_to_cast(node):
    """Walk backwards from node along a single-user view chain until a cast node:
    return (view chain, cast node), or (None, None) when the match fails."""
    chain = []
    cur = node
    visited = OrderedSet()
    while True:
        if not isinstance(cur, torch.fx.Node) or cur.op != "call_function":
            return None, None
        if id(cur) in visited:
            return None, None
        visited.add(id(cur))
        if is_cast_node(cur):
            return chain, cur
        if cur.target not in _BCM_VIEW_CHAIN_OPS:
            return None, None
        if len(cur.users) != 1:
            return None, None
        chain.append(cur)
        if not cur.args:
            return None, None
        cur = cur.args[0]


def _replay_view_chain(graph, fake_mode, base_node, chain):
    """Replay the given view chain in the same order starting from base_node,
    creating an equivalent node chain in the graph and refreshing its fake meta."""
    cur = base_node
    for view in reversed(chain):
        new_args = (cur,) + tuple(view.args[1:])
        new_node = graph.call_function(
            view.target,
            args=new_args,
            kwargs=dict(view.kwargs),
        )
        if fake_mode is not None:
            try:
                cur_fake = cur.meta.get("val")
                if cur_fake is not None:

                    def _resolve(arg, fm=fake_mode):
                        if isinstance(arg, torch.fx.Node):
                            return arg.meta.get("val", arg)
                        if isinstance(arg, (list, tuple)):
                            return type(arg)(_resolve(x, fm) for x in arg)
                        return arg

                    with fake_mode:
                        new_node.meta["val"] = view.target(
                            *[_resolve(a) for a in new_args],
                            **{k: _resolve(v) for k, v in view.kwargs.items()},
                        )
            except Exception:
                pass
        cur = new_node
    return cur


@register_custom_pass(PassType.POST)
def bool_cast_mul_to_where_pass(graph: torch.fx.Graph) -> None:
    """Rewrite cast[dtype](bool_mask) * x into where(bool_mask, x, 0):
    this drops an explicit bool->numeric cast and a broadcast multiply, leaving the backend more room to fuse."""
    changed = False

    for mul in list(graph.nodes):
        if mul.op != "call_function" or mul.target is not torch.ops.aten.mul.Tensor:
            continue
        if len(mul.args) != 2:
            continue
        a, b = mul.args

        a_is_node = isinstance(a, torch.fx.Node)
        b_is_node = isinstance(b, torch.fx.Node)

        chain, cast_node, other = None, None, None
        if a_is_node:
            chain_a, cast_a = _walk_back_view_chain_to_cast(a)
            if cast_a is not None and b_is_node:
                chain, cast_node, other = chain_a, cast_a, b
        if cast_node is None and b_is_node:
            chain_b, cast_b = _walk_back_view_chain_to_cast(b)
            if cast_b is not None and a_is_node:
                chain, cast_node, other = chain_b, cast_b, a
        if cast_node is None or other is None:
            continue

        if len(cast_node.users) != 1:
            continue

        cast_src = cast_node.args[0] if cast_node.args else None
        if not (
            isinstance(cast_src, torch.fx.Node)
            and get_node_dtype(cast_src) == torch.bool
        ):
            continue

        cast_target_dtype = normalize_dtype(get_cast_dtype(cast_node))
        other_dtype = get_node_dtype(other)
        if cast_target_dtype is None or other_dtype is None:
            continue
        if cast_target_dtype != other_dtype:
            continue

        other_fake = other.meta.get("val")
        if other_fake is None:
            continue
        fake_mode = getattr(other_fake, "fake_mode", None)
        if fake_mode is None:
            continue
        device = getattr(other_fake, "device", None)

        try:
            with fake_mode:
                zero_fake = torch.ops.aten.full.default(
                    [],
                    0,
                    dtype=other_dtype,
                    device=device,
                )
        except Exception:
            continue

        with graph.inserting_before(mul):
            new_cond = _replay_view_chain(
                graph,
                fake_mode,
                cast_src,
                chain,
            )
            zero_node = graph.call_function(
                torch.ops.aten.full.default,
                args=([], 0),
                kwargs={"dtype": other_dtype, "device": device},
            )
            zero_node.meta["val"] = zero_fake
            new_where = graph.call_function(
                torch.ops.aten.where.self,
                args=(new_cond, other, zero_node),
            )

        try:
            with fake_mode:
                nc_fake = new_cond.meta.get("val")
                if nc_fake is not None:
                    new_where.meta["val"] = torch.ops.aten.where.self(
                        nc_fake,
                        other_fake,
                        zero_fake,
                    )
        except Exception:
            pass
        if "val" not in new_where.meta and "val" in mul.meta:
            new_where.meta["val"] = mul.meta["val"]

        mul.replace_all_uses_with(new_where)
        changed = True
        chain_desc = " -> ".join(v.target.__name__ for v in chain) if chain else "direct"
        log.info(
            "bool_cast_mul_to_where_pass: folded "
            "cast[%s](bool_mask) * x -> where(bool_mask, x, 0) "
            "(mask=%s, view-chain=[%s], shape=%s)",
            cast_target_dtype,
            cast_src.name,
            chain_desc,
            get_node_shape(other, allow_symbolic=True),
        )

    eliminate_dead_code(graph, changed, bool_cast_mul_to_where_pass.__name__)


def _peel_single_user_relu_sign(node):
    """Match and strip a single-user relu(sign(x)) chain, returning the inner x, else None."""
    if not (
        isinstance(node, torch.fx.Node)
        and node.op == "call_function"
        and node.target is torch.ops.aten.relu.default
        and len(node.users) == 1
        and node.args
    ):
        return None
    sign = node.args[0]
    if not (
        isinstance(sign, torch.fx.Node)
        and sign.op == "call_function"
        and sign.target is torch.ops.aten.sign.default
        and len(sign.users) == 1
        and sign.args
    ):
        return None
    return sign.args[0]


@register_custom_pass(PassType.POST)
def sign_diff_hamming_fuse_pass(graph: torch.fx.Graph) -> None:
    """Fuse sum(abs(relu(sign(x)) - relu(sign(y)))) into a Hamming distance over sign bits:
    the equivalent sum(ne(gt(x,0), gt(y,0))) shortens the op chain and drops intermediates."""
    changed = False
    for sum_node in list(graph.nodes):
        if (
            sum_node.op != "call_function"
            or sum_node.target is not torch.ops.aten.sum.dim_IntList
        ):
            continue
        if len(sum_node.args) < 2:
            continue
        abs_node = sum_node.args[0]
        if not (
            isinstance(abs_node, torch.fx.Node)
            and abs_node.op == "call_function"
            and abs_node.target is torch.ops.aten.abs.default
            and len(abs_node.users) == 1
            and abs_node.args
        ):
            continue
        sub_node = abs_node.args[0]
        if not (
            isinstance(sub_node, torch.fx.Node)
            and sub_node.op == "call_function"
            and sub_node.target is torch.ops.aten.sub.Tensor
            and len(sub_node.users) == 1
            and len(sub_node.args) == 2
            and sub_node.kwargs.get("alpha", 1) == 1
        ):
            continue

        a, b = sub_node.args
        x_src = _peel_single_user_relu_sign(a)
        y_src = _peel_single_user_relu_sign(b)
        if x_src is None or y_src is None:
            continue
        # gt.Scalar requires self to be a tensor; the input of relu(sign(x)) always is one,
        # but guard explicitly so a scalar can never reach gt.Scalar(self, 0).
        if not (
            isinstance(x_src, torch.fx.Node) and isinstance(y_src, torch.fx.Node)
        ):
            continue

        out_dtype = get_node_dtype(sum_node)
        if out_dtype is None:
            continue

        dim_arg = sum_node.args[1]
        keepdim_arg = (
            sum_node.args[2]
            if len(sum_node.args) > 2
            else sum_node.kwargs.get("keepdim", False)
        )

        # Resolve fake_mode for meta refresh from any incoming tensor.
        src_fake = x_src.meta.get("val") if isinstance(x_src, torch.fx.Node) else None
        fake_mode = (
            getattr(src_fake, "fake_mode", None) if src_fake is not None else None
        )

        with graph.inserting_before(sum_node):
            gt_x = graph.call_function(torch.ops.aten.gt.Scalar, args=(x_src, 0))
            gt_y = graph.call_function(torch.ops.aten.gt.Scalar, args=(y_src, 0))
            ne_node = graph.call_function(torch.ops.aten.ne.Tensor, args=(gt_x, gt_y))
            new_sum = graph.call_function(
                torch.ops.aten.sum.dim_IntList,
                args=(ne_node, dim_arg, keepdim_arg),
                kwargs={"dtype": out_dtype},
            )

        if fake_mode is not None:
            for n in (gt_x, gt_y, ne_node, new_sum):
                refresh_fake_meta(n, fake_mode)
        if "val" not in new_sum.meta and "val" in sum_node.meta:
            new_sum.meta["val"] = sum_node.meta["val"]

        sum_node.replace_all_uses_with(new_sum)
        changed = True
        log.info(
            "sign_diff_hamming_fuse_pass: folded "
            "sum(abs(sub(relu(sign(%s)), relu(sign(%s))))) -> "
            "sum(ne(gt(.,0), gt(.,0)), dtype=%s) "
            "(dim=%s, keepdim=%s)",
            x_src.name if isinstance(x_src, torch.fx.Node) else x_src,
            y_src.name if isinstance(y_src, torch.fx.Node) else y_src,
            out_dtype,
            dim_arg,
            keepdim_arg,
        )

    eliminate_dead_code(graph, changed, sign_diff_hamming_fuse_pass.__name__)


def _has_default_embedding_args(node):
    """Tell whether an aten.embedding call uses all default arguments
    (padding_idx=-1, scale_grad_by_freq and sparse both off)."""
    if len(node.args) > 2 and node.args[2] != -1:
        return False
    if len(node.args) > 3 and node.args[3]:
        return False
    if len(node.args) > 4 and node.args[4]:
        return False
    for k, v in node.kwargs.items():
        if k == "padding_idx" and v != -1:
            return False
        if k in ("scale_grad_by_freq", "sparse") and v:
            return False
    return True


def _symbolic_shape_key(shape):
    """Build a hashable shape key: SymInt dims use the canonical sympy expr string
    (so s0+s0 and 2*s0 group together), other dims become int, for embedding grouping."""

    def _dim_key(d):
        if isinstance(d, torch.SymInt):
            try:
                return f"sym:{d.node.expr}"
            except Exception:
                return f"sym:{d}"
        return int(d)

    return tuple(_dim_key(d) for d in shape)


def _weight_node_key(w):
    """Build an identity key for an embedding weight: params/constants share (op, target), others go by id."""
    if w.op in ("get_attr", "placeholder"):
        return (w.op, w.target)
    return id(w)


_REDUCE_OPS_DIM_LIST = {
    torch.ops.aten.sum.dim_IntList: "sum",
    torch.ops.aten.mean.dim: "mean",
    torch.ops.aten.amax.default: "amax",
    torch.ops.aten.amin.default: "amin",
}

_REDUCE_OPS_DIM_INT = {
    torch.ops.aten.prod.dim_int: "prod",
}


def _reduce_call_args(target, input_node, reduce_dim):
    """Build the reduce dim argument from the op signature: dim_int takes an int, dim_list a list."""
    if target in _REDUCE_OPS_DIM_INT:
        return (input_node, reduce_dim)
    return (input_node, [reduce_dim])


def _detect_reduce_pattern(nodes, cat_dim):
    """Check that every embedding node's sole user is the same reduce along cat_dim with keepdim=False;
    return (reduce_target, reduce_nodes) when they agree, otherwise None."""
    reduce_target = None
    reduce_nodes = []
    for node in nodes:
        users = [u for u in node.users if u.op != "output"]
        if len(users) != 1:
            return None
        user = users[0]
        if user.op != "call_function":
            return None

        target = user.target
        if target in _REDUCE_OPS_DIM_LIST:
            dims = user.args[1] if len(user.args) > 1 else None
            if dims != [cat_dim]:
                return None
            keepdim = (
                user.args[2]
                if len(user.args) > 2
                else user.kwargs.get("keepdim", False)
            )
        elif target in _REDUCE_OPS_DIM_INT:
            dim_arg = user.args[1] if len(user.args) > 1 else None
            if dim_arg != cat_dim:
                return None
            keepdim = (
                user.args[2]
                if len(user.args) > 2
                else user.kwargs.get("keepdim", False)
            )
        else:
            return None

        if keepdim:
            return None
        if reduce_target is None:
            reduce_target = target
        elif reduce_target is not target:
            return None
        reduce_nodes.append(user)
    return reduce_target, reduce_nodes


def _detect_indices_parent(nodes):
    """Detect whether the indices of a group of embedding nodes are contiguous slices of one
    parent along the same dim, covering it fully without overlap; if so return (parent, slice_dim)."""
    if not nodes:
        return None, None

    parent = None
    slice_dim = None
    slices_info = []

    for node in nodes:
        idx = node.args[1]
        if not (
            isinstance(idx, torch.fx.Node)
            and idx.op == "call_function"
            and idx.target == torch.ops.aten.slice.Tensor
        ):
            return None, None

        src = idx.args[0]
        dim = idx.args[1] if len(idx.args) > 1 else 0
        start = idx.args[2] if len(idx.args) > 2 else 0
        end = idx.args[3] if len(idx.args) > 3 else None

        if isinstance(dim, torch.fx.Node):
            return None, None
        dim = int(dim)

        if parent is None:
            parent = src
            slice_dim = dim
        elif src is not parent or dim != slice_dim:
            return None, None

        if isinstance(start, torch.fx.Node) or isinstance(end, torch.fx.Node):
            return None, None
        slices_info.append((int(start) if start is not None else 0, end))

    parent_shape = get_node_shape(parent, allow_symbolic=True)
    if parent_shape is None or slice_dim >= len(parent_shape):
        return None, None
    dim_size = parent_shape[slice_dim]
    # The sliced field dim must be static (the N*L coverage proof needs a concrete length); batch dim may be symbolic.
    if isinstance(dim_size, torch.SymInt):
        return None, None
    dim_size = int(dim_size)

    resolved = [(s, int(e) if e is not None else dim_size) for s, e in slices_info]
    resolved_sorted = sorted(resolved, key=lambda x: x[0])
    expected = 0
    for s, e in resolved_sorted:
        if s != expected:
            return None, None
        expected = e
    if expected != dim_size:
        return None, None

    return parent, slice_dim


def _fuse_embedding_subgroup(graph, nodes, node_order, D):
    """Batch-fuse embedding calls sharing a weight: after checking the index source and the
    downstream reduce pattern, forward to the Pattern C reshape-first implementation."""
    if len(nodes) < 2:
        return False

    weight_node = nodes[0].args[0]
    w_fake = weight_node.meta.get("val")
    if w_fake is None:
        return False
    V = int(get_node_shape(weight_node)[0])

    fake_mode = getattr(w_fake, "fake_mode", None)
    if fake_mode is None:
        return False

    parent_node, slice_dim = _detect_indices_parent(nodes)
    if parent_node is None:
        return False
    parent_fake = parent_node.meta.get("val")
    if parent_fake is None:
        return False

    reduce_info = _detect_reduce_pattern(nodes, slice_dim)
    if reduce_info is None:
        return False
    reduce_target, reduce_nodes = reduce_info

    return _apply_pattern_c_reshape_first(
        graph,
        nodes,
        reduce_nodes,
        weight_node,
        parent_node,
        reduce_target,
        slice_dim,
        fake_mode,
        w_fake,
        parent_fake,
        V,
        D,
    )


def _try_collapse_select_chain_into_cat_reshape(
    graph,
    source_node,
    source_fake,
    ordered_chain_nodes,
    source_axis,
    fake_mode,
):
    """Try to collapse a downstream chain of N selects feeding one cat into a reshape:
    when the selects appear in order along the cat's last dim, a flattening reshape feeds the cat directly."""
    src_shape = get_node_shape(source_node)
    if src_shape is None:
        return False
    ndim = len(src_shape)
    if source_axis != ndim - 2:
        return False

    cat_node = None
    for cn in ordered_chain_nodes:
        if len(cn.users) != 1:
            return False
        user = next(iter(cn.users.keys()))
        if user.op != "call_function" or user.target != torch.ops.aten.cat.default:
            return False
        if cat_node is None:
            cat_node = user
        elif user is not cat_node:
            return False
    if cat_node is None:
        return False

    cat_args_in = cat_node.args
    cat_inputs = list(cat_args_in[0])
    cat_dim = cat_args_in[1] if len(cat_args_in) > 1 else 0
    chain_out_ndim = ndim - 1
    if cat_dim not in (-1, chain_out_ndim - 1):
        return False

    for cn in ordered_chain_nodes:
        if sum(1 for x in cat_inputs if x is cn) != 1:
            return False

    N = len(ordered_chain_nodes)
    try:
        start = cat_inputs.index(ordered_chain_nodes[0])
    except ValueError:
        return False
    if start + N > len(cat_inputs):
        return False
    for i in range(N):
        if cat_inputs[start + i] is not ordered_chain_nodes[i]:
            return False

    D = src_shape[-1]
    new_shape = list(src_shape[:-2]) + [src_shape[-2] * D]
    try:
        with fake_mode:
            flat_fake = torch.ops.aten.reshape.default(
                source_fake,
                list(new_shape),
            )
    except Exception:
        return False

    with graph.inserting_after(source_node):
        flat = graph.call_function(
            torch.ops.aten.reshape.default,
            args=(source_node, list(new_shape)),
        )
        flat.meta["val"] = flat_fake

    new_cat_inputs = cat_inputs[:start] + [flat] + cat_inputs[start + N :]
    cat_node.args = (new_cat_inputs,) + tuple(cat_args_in[1:])
    return True


def _apply_pattern_c_reshape_first(
    graph,
    nodes,
    reduce_nodes,
    weight_node,
    parent_node,
    reduce_target,
    slice_dim,
    fake_mode,
    w_fake,
    parent_fake,
    V,
    D,
):
    """Pattern C batch embedding fusion: reshape the parent indices to add an extra N dim,
    run one embedding + reduce, then reconnect the original users with select (or a collapsed cat)."""
    N = len(nodes)

    parent_shape = get_node_shape(parent_node, allow_symbolic=True)
    if parent_shape is None:
        return False
    if slice_dim >= len(parent_shape):
        return False
    dim_size_raw = parent_shape[slice_dim]
    if isinstance(dim_size_raw, torch.SymInt):
        return False
    dim_size = int(dim_size_raw)

    lengths = OrderedSet()
    starts = []
    for node in nodes:
        idx = node.args[1]
        start = idx.args[2] if len(idx.args) > 2 else 0
        end = idx.args[3] if len(idx.args) > 3 else None
        if isinstance(start, torch.fx.Node) or isinstance(end, torch.fx.Node):
            return False
        start_i = int(start) if start is not None else 0
        end_i = int(end) if end is not None else dim_size
        lengths.add(end_i - start_i)
        starts.append((node, start_i))
    if len(lengths) != 1:
        return False
    L = lengths.pop()
    if L <= 0 or N * L != dim_size:
        return False

    new_idx_shape = list(parent_shape)
    new_idx_shape[slice_dim] = N
    new_idx_shape.insert(slice_dim + 1, L)
    new_reduce_dim = slice_dim + 1

    order = sorted(range(N), key=lambda i: starts[i][1])
    ordered_emb_nodes = [nodes[i] for i in order]
    ordered_reduce_nodes = [reduce_nodes[i] for i in order]

    try:
        with fake_mode:
            new_idx_fake = torch.ops.aten.reshape.default(
                parent_fake,
                list(new_idx_shape),
            )
            new_emb_fake = torch.ops.aten.embedding.default(
                w_fake,
                new_idx_fake,
            )
            new_reduce_fake = reduce_target(
                *_reduce_call_args(reduce_target, new_emb_fake, new_reduce_dim),
            )
    except Exception:
        return False

    with graph.inserting_before(ordered_emb_nodes[0]):
        # Symbolic dims of new_idx_shape (e.g. batch dim) all come from parent;
        # materialize as sym_size refs to parent instead of writing raw SymInt into node args.
        materialized_idx_shape = materialize_shape(
            graph, list(new_idx_shape), parent_node
        )
        if materialized_idx_shape is None:
            return False
        reshaped_parent = graph.call_function(
            torch.ops.aten.reshape.default,
            args=(parent_node, materialized_idx_shape),
        )
        reshaped_parent.meta["val"] = new_idx_fake

        new_emb = graph.call_function(
            torch.ops.aten.embedding.default,
            args=(weight_node, reshaped_parent),
        )
        new_emb.meta["val"] = new_emb_fake

        new_reduce = graph.call_function(
            reduce_target,
            args=_reduce_call_args(reduce_target, new_emb, new_reduce_dim),
        )
        new_reduce.meta["val"] = new_reduce_fake

    collapsed = _try_collapse_select_chain_into_cat_reshape(
        graph,
        new_reduce,
        new_reduce_fake,
        ordered_reduce_nodes,
        slice_dim,
        fake_mode,
    )

    if not collapsed:
        for i, rn in enumerate(ordered_reduce_nodes):
            try:
                with fake_mode:
                    sel_fake = torch.ops.aten.select.int(
                        new_reduce_fake,
                        slice_dim,
                        i,
                    )
            except Exception:
                return False

            with graph.inserting_before(rn):
                sel = graph.call_function(
                    torch.ops.aten.select.int,
                    args=(new_reduce, slice_dim, i),
                )
                sel.meta["val"] = sel_fake

            rn.replace_all_uses_with(sel)

    for rn in reversed(ordered_reduce_nodes):
        if len(rn.users) == 0:
            graph.erase_node(rn)
    for en in reversed(ordered_emb_nodes):
        if len(en.users) == 0:
            graph.erase_node(en)

    if collapsed:
        log.info(
            "batch_embedding_fusion_pass: Pattern C "
            "(reshape-first + cat-collapse) - replaced %d "
            "(slice+emb+reduce) + %d downstream selects with "
            "1 reshape + 1 emb + 1 reduce + 1 reshape "
            "(N=%d, L=%d, V=%d, D=%d)",
            N,
            N,
            N,
            L,
            V,
            D,
        )
    else:
        log.info(
            "batch_embedding_fusion_pass: Pattern C (reshape-first) "
            "- replaced %d (slice+emb+reduce) with "
            "1 reshape + 1 emb + 1 reduce + %d select "
            "(N=%d, L=%d, V=%d, D=%d)",
            N,
            N,
            N,
            L,
            V,
            D,
        )
    return True


@register_custom_pass(PassType.POST)
def batch_embedding_fusion_pass(graph: torch.fx.Graph) -> None:
    """Batch-fuse embedding calls: group by weight and index shape, then merge each group's
    repeated embedding+reduce into one reshape->embedding->reduce, cutting dispatch and memory cost."""
    changed = False

    emb_nodes = [
        n
        for n in graph.nodes
        if n.op == "call_function" and n.target == torch.ops.aten.embedding.default
    ]
    if len(emb_nodes) < 2:
        return

    groups = {}
    for node in emb_nodes:
        if not _has_default_embedding_args(node):
            continue

        weight = node.args[0]
        indices = node.args[1]

        # The weight table (V, D) must be static; indices may contain symbolic dims (e.g. dynamic batch).
        w_shape = get_node_shape(weight)
        idx_shape = get_node_shape(indices, allow_symbolic=True)
        if w_shape is None or idx_shape is None or len(w_shape) != 2:
            continue
        if len(idx_shape) < 1:
            continue
        if any(isinstance(d, torch.SymInt) for d in w_shape):
            continue

        D = int(w_shape[1])
        key = (_weight_node_key(weight), D, _symbolic_shape_key(idx_shape))
        groups.setdefault(key, []).append(node)

    node_order = {n: i for i, n in enumerate(graph.nodes)}

    for key, all_nodes in groups.items():
        if len(all_nodes) < 2:
            continue
        all_nodes.sort(key=lambda n: node_order.get(n, 0))

        if _fuse_embedding_subgroup(graph, all_nodes, node_order, key[1]):
            changed = True

    eliminate_dead_code(graph, changed, batch_embedding_fusion_pass.__name__)


# the post_grad graph is already AOT-normalized to aten form: linear is decomposed into
# permute+addmm, so only addmm / mm / mm+add match here; w is already (K, N), no transpose.
_FMM_ADDMM_TARGETS = (torch.ops.aten.addmm.default,)
_FMM_MATMUL_TARGETS = (torch.ops.aten.mm.default,)
_FMM_ADD_TARGETS = (torch.ops.aten.add.Tensor,)
_FMM_RELU_TARGETS = (torch.ops.aten.relu.default,)

# fp32 would need HF32 on at call time, which the pass cannot guarantee, so only fp16/bf16.
_FMM_RELU_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)
_FMM_RELU_OP_TYPE = "relu"
_FMM_REQUIRED_RANK = 2


def _is_relu_node(node):
    return (
        isinstance(node, torch.fx.Node)
        and node.op == "call_function"
        and node.target in _FMM_RELU_TARGETS
    )


@functools.lru_cache(maxsize=1)
def _resolve_npu_fused_matmul():
    """Resolve the npu_fused_matmul OpOverload; return None so the pass degrades to no fusion.

    The post_grad graph must hold an OpOverload (torch.ops.npu.*) rather than the Python
    wrapper under torch_npu, otherwise inductor cannot route it as an extern fallback call.
    """
    if not is_ascend950:
        return None
    op = getattr(torch.ops.npu, "npu_fused_matmul", None)
    op = getattr(op, "default", None)
    if op is None:
        log.warning(
            "fused_matmul_relu_pass disabled: "
            "torch.ops.npu.npu_fused_matmul unavailable"
        )
    return op


def _fmm_node_meta(node):
    """Read a node's tensor meta. post_grad uses val, pre_grad (dynamo) uses example_value."""
    if not isinstance(node, torch.fx.Node):
        return None
    for key in ("val", "example_value", "tensor_meta"):
        meta = node.meta.get(key, None)
        if meta is not None and hasattr(meta, "dtype") and hasattr(meta, "shape"):
            return meta
    return None


def _is_provably_contiguous(meta):
    """Return False when undecidable; the npu_fused_matmul bias rejects non-contiguous input."""
    if meta is None or not hasattr(meta, "is_contiguous"):
        return False
    try:
        return bool(meta.is_contiguous())
    except Exception:
        return False


def _fused_matmul_form(node):
    """Identify which fusable form the node is: addmm / mm / add(mm), else None."""
    if not (isinstance(node, torch.fx.Node) and node.op == "call_function"):
        return None
    if node.target in _FMM_ADDMM_TARGETS:
        return "addmm"
    if node.target in _FMM_MATMUL_TARGETS:
        return "mm"
    if node.target in _FMM_ADD_TARGETS:
        return "add"
    return None


def _is_matmul_node(node):
    return (
        isinstance(node, torch.fx.Node)
        and node.op == "call_function"
        and node.target in _FMM_MATMUL_TARGETS
    )


def _fmm_reject(node, reason):
    """Record why a match failed. Use INDUCTOR_ASCEND_LOG_LEVEL=DEBUG to see it."""
    log.debug("fused_matmul_relu_pass: skip %s, %s", node, reason)
    return None


def _fmm_is_mutation_node(node):
    """Whether the node writes in place. The name test matches _collect_mutation_buffer_ids,
    plus the schema write alias catches mutating ops that do not end in an underscore."""
    if not (isinstance(node, torch.fx.Node) and node.op == "call_function"):
        return False
    target = node.target
    name = getattr(target, "__name__", "") or ""
    if name.startswith("triton_kernel_wrapper") or name.endswith("_"):
        return True
    if not isinstance(target, torch._ops.OpOverload):
        return False
    try:
        schema = target._schema
        if schema.name.endswith("_"):
            return True
        return any(
            arg.alias_info is not None and arg.alias_info.is_write
            for arg in schema.arguments
        )
    except Exception:
        # undecidable when the schema is unreadable, so assume the worst and treat it as a mutation.
        return True


def _has_mutation_between(start, end):
    """Whether an in-place write happens strictly between start and end.

    The fused node is inserted at end but reads start's inputs; if anything overwrites them
    in that window the fusion reads the new values. If end does not follow start, return True.
    """
    node = start.next
    while node is not end:
        # the node list is circular, so reaching the sentinel root means end is not after start;
        # node is None only if the list is corrupted. Neither case can judge the window, so assume the worst.
        if node is None or node.op == "root":
            return True
        if _fmm_is_mutation_node(node):
            return True
        node = node.next
    return False


def _match_fused_matmul_relu_operands(node, form):
    """Match a fusable node and return (x1, x2, bias); bias is None when there is none.

    addmm(b, x, w) and mm(x, w) + b are both b + x @ w, while mm(x, w) has no bias;
    w is already (K, N), matching the op's x1 @ x2 + bias directly, so no transpose is needed.
    """
    if form == "addmm":
        if len(node.args) != 3:
            return _fmm_reject(node, "addmm operands passed as kwargs")
        # only fuse default beta/alpha, otherwise this is not equivalent to relu(x1@x2+bias).
        if node.kwargs.get("beta", 1) != 1 or node.kwargs.get("alpha", 1) != 1:
            return _fmm_reject(node, "addmm beta/alpha != 1")
        bias, x1, x2 = node.args
    elif form == "mm":
        if len(node.args) != 2:
            return _fmm_reject(node, "mm operands passed as kwargs")
        x1, x2 = node.args
        # the op's bias is optional, so leave it at the default None when absent.
        bias = None
    else:
        # add is commutative so the matmul may be on either side; an add with no matmul on either
        # side is unrelated to this pass, so skip it silently (relu(a + b) is common).
        if len(node.args) != 2:
            return None
        lhs, rhs = node.args
        if _is_matmul_node(lhs):
            mm_node, bias = lhs, rhs
        elif _is_matmul_node(rhs):
            mm_node, bias = rhs, lhs
        else:
            return None
        if node.kwargs.get("alpha", 1) != 1:
            return _fmm_reject(node, "add alpha != 1")
        if len(mm_node.users) != 1:
            return _fmm_reject(
                mm_node, f"has {len(mm_node.users)} users, expect only add"
            )
        if len(mm_node.args) != 2:
            return _fmm_reject(mm_node, "matmul operands passed as kwargs")
        # the fused node is inserted at the add, so an in-place write in the window would feed it rewritten x1/x2.
        if _has_mutation_between(mm_node, node):
            return _fmm_reject(node, "in-place write between mm and add")
        x1, x2 = mm_node.args

    if not (isinstance(x1, torch.fx.Node) and isinstance(x2, torch.fx.Node)):
        return _fmm_reject(node, "x1/x2 are not tensor nodes")
    x1_meta = _fmm_node_meta(x1)
    x2_meta = _fmm_node_meta(x2)
    if x1_meta is None or x2_meta is None:
        return _fmm_reject(node, "missing tensor meta on x1/x2")

    if x1_meta.dtype not in _FMM_RELU_SUPPORTED_DTYPES:
        return _fmm_reject(node, f"x1 dtype {x1_meta.dtype} not in fp16/bf16")
    if x2_meta.dtype != x1_meta.dtype:
        return _fmm_reject(
            node, f"dtype mismatch x1={x1_meta.dtype} x2={x2_meta.dtype}"
        )
    if len(x1_meta.shape) != _FMM_REQUIRED_RANK:
        return _fmm_reject(node, f"x1 shape {tuple(x1_meta.shape)} is not 2-D")
    if len(x2_meta.shape) != _FMM_REQUIRED_RANK:
        return _fmm_reject(node, f"weight shape {tuple(x2_meta.shape)} is not 2-D")

    if bias is None:
        return x1, x2, None
    if not isinstance(bias, torch.fx.Node):
        return _fmm_reject(node, "bias is not a tensor node")
    bias_meta = _fmm_node_meta(bias)
    if bias_meta is None:
        return _fmm_reject(node, "missing tensor meta on bias")
    if bias_meta.dtype != x1_meta.dtype:
        return _fmm_reject(
            node, f"dtype mismatch x1={x1_meta.dtype} bias={bias_meta.dtype}"
        )
    if len(bias_meta.shape) != 1:
        return _fmm_reject(node, f"bias shape {tuple(bias_meta.shape)} is not 1-D")
    if not _is_provably_contiguous(bias_meta):
        return _fmm_reject(node, "bias is not provably contiguous")
    return x1, x2, bias


def _fmm_peel_view(relu_node):
    """Strip one view between relu and matmul and return (view_node, mm_node).

    AOT splits a 3-D linear into view->addmm->view->relu->view, so relu sits on the view
    rather than the addmm. relu is pointwise and relu(view(t)) == view(relu(t)), so it can
    be absorbed into the fused op, letting the original view carry the output. Returns (None, relu's input) with no view.
    """
    inner = relu_node.args[0]
    if not check_view(inner):
        return None, inner
    if len(inner.users) != 1 or not inner.args:
        return None, inner
    return inner, inner.args[0]


@register_custom_pass(PassType.POST, ignore_inference_check=True)
def fused_matmul_relu_pass(graph: torch.fx.Graph) -> None:
    """Fuse relu(addmm) into npu_fused_matmul, which maps to aclnnFusedMatmul with
    fusedOpType="relu" (y = relu(x1@x2 + bias)).

    Pattern1: relu(addmm(bias, x, w))       -> npu_fused_matmul(x, w, bias, "relu")
    Pattern2: view(relu(view(addmm(...))))  -> view(npu_fused_matmul(...))
              AOT splits a 3-D linear into this shape with relu on the view; relu is
              pointwise, so absorb it into the op and let the original view carry the output.
    Pattern3: relu(mm(x, w) + bias)         -> npu_fused_matmul(x, w, bias, "relu")
              the shape seen when inductor did not fold mm+add into addmm.
    Pattern4: relu(mm(x, w))                -> npu_fused_matmul(x, w, "relu")
              linear/matmul without bias; the op's bias is optional, so leave it None.

    Runs at POST: in the post_grad graph linear is already decomposed and addmm's w is
    already (K, N), matching the op's x2 directly, so no transpose or reshape is inserted.

    Off by default; set TORCHINDUCTOR_ENABLE_FUSED_MATMUL_RELU=1 to enable. When off it is not registered.

    Gating (strict): only A5 (Ascend 950) has the op; x1 and w must both be 2-D (x2's rank
    must equal x1's and broadcasting is unsupported); dtypes must all match and be fp16/bf16;
    a bias must be 1-D and contiguous; replaced nodes must be single-user. Otherwise the graph is left as is.
    """
    fused_op = _resolve_npu_fused_matmul()
    if fused_op is None:
        return

    changed = False
    for relu_node in list(graph.nodes):
        if not _is_relu_node(relu_node):
            continue
        if not relu_node.args or not isinstance(relu_node.args[0], torch.fx.Node):
            continue
        view_node, mm_node = _fmm_peel_view(relu_node)
        form = _fused_matmul_form(mm_node)
        if form is None:
            continue
        if len(mm_node.users) != 1:
            _fmm_reject(mm_node, f"has {len(mm_node.users)} users, expect one")
            continue

        matched = _match_fused_matmul_relu_operands(mm_node, form)
        if matched is None:
            continue
        x1, x2, bias = matched

        # bias and fused_op_type come after * in the schema and must be passed by keyword; bias
        # is optional so it is omitted when absent; in relu mode x3 must be None, also omitted.
        kwargs = {"fused_op_type": _FMM_RELU_OP_TYPE}
        if bias is not None:
            kwargs["bias"] = bias
        with graph.inserting_before(mm_node):
            fused_node = graph.call_function(
                fused_op,
                args=(x1, x2),
                kwargs=kwargs,
                name=f"{mm_node.name}_fused_relu",
            )
            # the fused result matches the replaced matmul output in shape and dtype, so reuse its meta to keep symbolic dims.
            fused_node.meta.update(mm_node.meta)

        if view_node is None:
            relu_node.replace_all_uses_with(fused_node)
        else:
            # point the original view at the fused result; its output then equals the original relu's.
            view_node.replace_input_with(mm_node, fused_node)
            relu_node.replace_all_uses_with(view_node)
        graph.erase_node(relu_node)
        changed = True
        log.info(
            "fused_matmul_relu_pass: fused relu(%s) into "
            'npu_fused_matmul(fused_op_type="relu") (form=%s, through_view=%s)',
            mm_node.name,
            form,
            view_node is not None,
        )

    eliminate_dead_code(graph, changed, fused_matmul_relu_pass.__name__)


_MSC_SLICE_TARGET = torch.ops.aten.slice.Tensor
_MSC_WHERE_TARGET = torch.ops.aten.where.self
_MSC_FULL_TARGET = torch.ops.aten.full.default
# A where condition is usually reshaped or expanded to the segment width first. Those
# are pure broadcasts, and peeling them off reveals whether it is a row mask.
_MSC_BROADCAST_TARGETS = (
    torch.ops.aten.reshape.default,
    torch.ops.aten.view.default,
    torch.ops.aten.expand.default,
    torch.ops.aten.clone.default,
)


def _msc_static_last_dim(node):
    shape = _msc_node_shape(node)
    if shape is None or len(shape) != 2:
        return None
    last = shape[-1]
    return last if isinstance(last, int) else None


def _msc_bound(value, limit, default):
    """Normalize a slice start/end into a plain int within [0, limit], else None."""
    if value is None:
        return default
    if not isinstance(value, int) or isinstance(value, bool):
        return None
    if value < 0:
        value += limit
    return max(0, min(value, limit))


def _msc_base_limit(base, cat_dtype, rows):
    """Validate a graph input without forcing an intermediate producer to materialize."""
    if not isinstance(base, torch.fx.Node) or base.op != "placeholder":
        return None
    shape = _msc_node_shape(base)
    if shape is None or len(shape) != 2:
        return None
    # Rows may be symbolic, so dynamic batch works; it just has to match the cat output.
    if not statically_known_eq(shape[0], rows):
        return None
    if get_node_dtype(base) != cat_dtype:
        return None
    return _msc_static_last_dim(base)


def _msc_plain(node, cat_dtype, rows):
    """Match a unit-step column slice or whole graph input as (base, offset, width, limit)."""
    if isinstance(node, torch.fx.Node) and node.op == "placeholder":
        limit = _msc_base_limit(node, cat_dtype, rows)
        return None if limit is None else (node, 0, limit, limit)

    if not isinstance(node, torch.fx.Node) or node.op != "call_function":
        return None
    if node.target is not _MSC_SLICE_TARGET or len(node.args) < 2:
        return None
    if len(node.args) > 4 and node.args[4] not in (None, 1):
        return None

    base = node.args[0]
    limit = _msc_base_limit(base, cat_dtype, rows)
    if limit is None:
        return None

    if normalize_dim(node.args[1], 2) != 1:
        return None

    start = _msc_bound(node.args[2] if len(node.args) > 2 else None, limit, 0)
    end = _msc_bound(node.args[3] if len(node.args) > 3 else None, limit, limit)
    if start is None or end is None:
        return None

    width = end - start
    # Cross-check the width against the slice's own meta in case normalization diverged.
    if width <= 0 or width != _msc_static_last_dim(node):
        return None
    return base, start, width, limit


def _msc_row_mask(node, rows):
    """Find the deepest [rows, 1] boolean mask through broadcast/view operations.

    A 1D condition broadcasts along columns and is not a row mask.
    """

    def qualifies(candidate):
        if not isinstance(candidate, torch.fx.Node):
            return False
        shape = _msc_node_shape(candidate)
        if shape is None or len(shape) != 2:
            return False
        if not statically_known_eq(shape[0], rows):
            return False
        if not statically_known_eq(shape[1], 1):
            return False
        return get_node_dtype(candidate) is torch.bool

    deepest = None
    for _ in range(5):
        if qualifies(node):
            deepest = node
        if (
            isinstance(node, torch.fx.Node)
            and node.op == "call_function"
            and node.target in _MSC_BROADCAST_TARGETS
            and node.args
        ):
            node = node.args[0]
        else:
            break
    return deepest


def _msc_is_zero_fill(node, dtype):
    """The true branch must be an all-zero constant of the segment dtype."""
    if not isinstance(node, torch.fx.Node) or node.op != "call_function":
        return False
    if node.target is not _MSC_FULL_TARGET or len(node.args) < 2:
        return False
    fill = node.args[1]
    if isinstance(fill, bool) or not isinstance(fill, (int, float)):
        return False
    return fill == 0 and get_node_dtype(node) == dtype


def _msc_segment(node, cat_dtype, rows):
    """Return (base, offset, width, mask, estimated_copy_cost) for a supported segment.

    Whole inputs cost zero; partial slices and row-masked slices cost one. This is
    a static routing estimate, not a guarantee of runtime savings.
    """
    if (
        isinstance(node, torch.fx.Node)
        and node.op == "call_function"
        and node.target is _MSC_WHERE_TARGET
        and len(node.args) == 3
    ):
        cond, on_true, on_false = node.args
        if not _msc_is_zero_fill(on_true, cat_dtype):
            return None
        mask = _msc_row_mask(cond, rows)
        if mask is None:
            return None
        plain = _msc_plain(on_false, cat_dtype, rows)
        if plain is None:
            return None
        base, off, width, _ = plain
        # A differing where output width means another broadcast, not a per-row zeroing.
        if width != _msc_static_last_dim(node):
            return None
        return base, off, width, mask, 1

    plain = _msc_plain(node, cat_dtype, rows)
    if plain is None:
        return None
    base, off, width, limit = plain
    contiguous = off == 0 and width == limit
    return base, off, width, None, 0 if contiguous else 1


def _msc_runs(inputs, cat_dtype, rows, cat_dim, max_segments, max_sources, max_masks):
    """Group adjacent supported segments, preserving order and bounding arguments.

    An unsupported input or a source/mask/segment limit ends the current run.
    """
    runs = []
    cur = []       # segments accumulated so far
    start = 0      # index where cur begins in the cat argument list
    srcs = []      # base tensors used by cur, deduplicated in first-seen order
    masks = []     # row masks used by cur, likewise

    def worth(segs):
        # Merging costs one dispatch against sum(cost) today. Below that, leave it to
        # aten.cat: contiguous inputs need no extra kernel and folding them would add one.
        return len(segs) >= 2 and sum(seg[4] for seg in segs) >= 2

    for idx, inp in enumerate(inputs):
        seg = _msc_segment(inp, cat_dtype, rows)
        if seg is not None and seg[3] is not None and max_masks <= 0:
            seg = None
        if seg is None:
            if worth(cur):
                runs.append((start, cur))
            cur, srcs, masks = [], [], []
            continue

        base, mask = seg[0], seg[3]
        if cur and (
            (max_segments is not None and len(cur) >= max_segments)
            or (base not in srcs and len(srcs) >= max_sources)
            or (mask is not None and mask not in masks and len(masks) >= max_masks)
            or (cat_dim == 0 and seg[2] != cur[0][2])
        ):
            # At the cap, close the run and start the next one from this segment.
            if worth(cur):
                runs.append((start, cur))
            cur, srcs, masks = [], [], []

        if not cur:
            start = idx
        cur.append(seg)
        if base not in srcs:
            srcs.append(base)
        if mask is not None and mask not in masks:
            masks.append(mask)

    if worth(cur):
        runs.append((start, cur))
    return runs


def _msc_build_node(graph, cat, run, cat_dim):
    """Emit one multi_slice_concat node for a run, or None if self-validation fails."""
    srcs = []
    masks = []
    for base, _, _, mask, _ in run:
        if base not in srcs:
            srcs.append(base)
        if mask is not None and mask not in masks:
            masks.append(mask)

    src_idx = [srcs.index(base) for base, _, _, _, _ in run]
    offsets = [off for _, off, _, _, _ in run]
    widths = [width for _, _, width, _, _ in run]
    mask_idx = [-1 if mask is None else masks.index(mask) for _, _, _, mask, _ in run]

    fake_srcs = [node.meta.get("val") for node in srcs]
    fake_masks = [node.meta.get("val") for node in masks]
    if any(val is None for val in fake_srcs) or any(val is None for val in fake_masks):
        return None
    # zeros_like in the reference allocates, so it has to run under the sources' own
    # fake mode; otherwise the following where raises "Mixing fake modes".
    fake_mode = getattr(fake_srcs[0], "fake_mode", None)
    try:
        # Running the reference on fake tensors yields the output meta and validates
        # that the plan is self-consistent.
        with contextlib.ExitStack() as stack:
            if fake_mode is not None:
                stack.enter_context(fake_mode)
            fake_out = _multi_slice_concat_ref(
                fake_srcs, fake_masks, src_idx, offsets, widths, mask_idx, cat_dim
            )
    except Exception:  # a gap in matching; skip rather than emit a wrong graph
        log.debug("[inductor_fx] multi_slice_concat segment plan validation failed", exc_info=True)
        return None

    with graph.inserting_before(cat):
        node = graph.call_function(
            MULTI_SLICE_CONCAT_TARGET,
            args=(srcs, masks, src_idx, offsets, widths, mask_idx, cat_dim),
        )
    node.meta["val"] = fake_out
    return node


def _cat_cast_smaller_dtype(dtype, other_dtype):
    same_kind = (dtype.is_floating_point and other_dtype.is_floating_point
                 or is_integer_dtype(dtype) and is_integer_dtype(other_dtype))
    return same_kind and dtype.itemsize < other_dtype.itemsize


def _rcasc_tensor(node, dtype=None, device=None):
    """Require float or integer tensor metadata on NPU without device work."""

    val = node.meta.get("val") if isinstance(node, torch.fx.Node) else None
    if not isinstance(val, FakeTensor):
        return None
    if (
        not (val.dtype.is_floating_point or is_integer_dtype(val.dtype))
        or (dtype is not None and val.dtype != dtype)
        or val.layout != torch.strided
        or val.ndim < 1
        or val.device.type not in ("npu", "privateuseone")
        or (device is not None and val.device != device)
    ):
        return None
    return val


def _rcasc_compatible(val, out, cat_dim):
    """All non-concat dimensions must be provably equal, including symbolic ones."""
    return val.ndim == out.ndim and all(
        i == cat_dim or statically_known_eq(size, out.shape[i])
        for i, size in enumerate(val.shape)
    )


def _rcasc_slice(node, dtype, out, cat_dim):
    """Match static, nonempty unit-step slices rooted in graph inputs, at any rank.

    Slice chains include the full-axis slices emitted by make_fx. Keep intermediate
    producers out of this rewrite: forcing them into a packed cat can block fusion.
    Slice and concat axes may differ; the non-concat shape check preserves cat order.
    """
    val = _rcasc_tensor(node, dtype, out.device)
    if val is None or not _rcasc_compatible(val, out, cat_dim):
        return None
    current = node
    while isinstance(current, torch.fx.Node) and current.op == "call_function":
        if (
            current.target is not _MSC_SLICE_TARGET
            or current.kwargs
            or not 2 <= len(current.args) <= 5
            or (len(current.args) == 5 and current.args[4] not in (None, 1))
        ):
            return None
        base = current.args[0]
        cur_val = _rcasc_tensor(current, dtype, out.device)
        base_val = _rcasc_tensor(base, dtype, out.device)
        if cur_val is None or base_val is None or cur_val.ndim != base_val.ndim:
            return None
        axis = normalize_dim(current.args[1], base_val.ndim)
        if not isinstance(axis, int) or not 0 <= axis < base_val.ndim:
            return None
        # Do not force symbolic slice lengths to Python integers or add guards.
        limit = base_val.shape[axis]
        if not isinstance(limit, int) or isinstance(limit, bool):
            return None
        start = _msc_bound(current.args[2] if len(current.args) > 2 else None, limit, 0)
        end = _msc_bound(
            current.args[3] if len(current.args) > 3 else None, limit, limit
        )
        if start is None or end is None or end <= start:
            return None
        if not statically_known_eq(cur_val.shape[axis], end - start):
            return None
        current = base
    return node if current.op == "placeholder" and current is not node else None


def _rcasc_packable(node, dtype, out, cat_dim):
    """Same-dtype operand that can join a pack ahead of one conversion.

    Placeholder-rooted slices stay as before. A dtype-preserving clone is pierced
    when this cat is its only user. A sole-use ``aten.index`` is also accepted:
    production cats often gather short columns that way, and folding those under
    one convert is the same elementwise cast aten.cat would apply per input.
    Multi-user intermediates stay out so packing cannot steal a producer.
    """
    if not isinstance(node, torch.fx.Node) or node.op != "call_function":
        return None
    while (
        node.target is torch.ops.aten.clone.default
        and len(node.args) == 1
        and not node.kwargs
        and len(node.users) == 1
        and isinstance(node.args[0], torch.fx.Node)
    ):
        node = node.args[0]
        if node.op != "call_function":
            return None
    if _rcasc_slice(node, dtype, out, cat_dim) is not None:
        return node
    if (
        node.target is torch.ops.aten.index.Tensor
        and len(node.users) == 1
        and _rcasc_tensor(node, dtype, out.device) is not None
        and _rcasc_compatible(node.meta["val"], out, cat_dim)
    ):
        return node
    return None


def _rcasc_parts(node, out, cat_dim):
    """Return (source dtype, slices) for an implicit/explicit conversion run.

    Group adjacent inputs by source dtype so the pack uses that dtype directly.
    Already packed cat -> cast nodes remain barriers so this rewrite is idempotent.
    """
    val = _rcasc_tensor(node, device=out.device)
    if val is None or not _rcasc_compatible(val, out, cat_dim):
        return None
    candidate = node
    if node.op == "call_function":
        if node.target is torch.ops.prims.convert_element_type.default:
            if len(node.args) != 2 or node.args[1] != out.dtype or node.kwargs:
                return None
            candidate = node.args[0]
        elif node.target is torch.ops.aten._to_copy.default:
            if len(node.args) != 1 or dict(node.kwargs) != {"dtype": out.dtype}:
                return None
            candidate = node.args[0]
    source = _rcasc_tensor(candidate, device=out.device)
    if source is None or not _cat_cast_smaller_dtype(source.dtype, out.dtype):
        return None
    if candidate is not node:
        if val.dtype != out.dtype:
            return None
    else:
        try:
            if torch.promote_types(source.dtype, out.dtype) != out.dtype:
                return None
        except RuntimeError:
            return None
    packable = _rcasc_packable(candidate, source.dtype, out, cat_dim)
    if packable is not None:
        return source.dtype, [packable]
    if candidate is not node:
        return None
    is_cat, dim = check_cat_op(candidate)
    if (
        not is_cat
        or normalize_dim(dim, source.ndim) != cat_dim
        or not candidate.args
        or set(candidate.kwargs) - {"dim"}
    ):
        return None
    parts = candidate.args[0]
    if not isinstance(parts, (list, tuple)) or len(parts) < 2:
        return None
    packed = [_rcasc_packable(p, source.dtype, out, cat_dim) for p in parts]
    if any(p is None for p in packed):
        return None
    return source.dtype, packed


@register_custom_pass(PassType.POST)
def cat_reduce_cat_pass(graph: torch.fx.Graph) -> None:
    """Eliminate a feature Cat feeding segmented temporal reductions and a temporal Cat."""
    if _has_mutable_op(graph):
        return
    changed = 0
    for pool in reversed(list(graph.find_nodes(op='call_function', target=_CAT_REWRITE_CAT))):
        if not pool.users:
            continue
        match = _cat_reduce_cat_match(pool)
        if match is None:
            continue
        sources, segments, interior = match
        try:
            candidate = _cat_reduce_cat_build(pool, sources, segments)
        except (AssertionError, RuntimeError, TypeError, ValueError):
            log.debug('Cat–Reduce–Cat: unsupported fake layout', exc_info=True)
            continue
        if candidate is not None:
            _cat_rewrite_replace(pool, *candidate, interior)
            changed += 1
    if changed:
        log.debug("[inductor_fx] cat_reduce_cat matched %d regions", changed)


def _move_cast_before_cat(cat: Node, out: FakeTensor) -> bool:
    """Distribute a sole narrowing cast onto the Cat inputs."""
    if len(cat.users) != 1:
        return False
    cast = next(iter(cat.users))
    if (cast.op != 'call_function' or cast.target != _CAT_REWRITE_CAST
            or len(cast.args) != 2 or cast.args[0] is not cat or cast.kwargs):
        return False
    expected = _cat_rewrite_tensor(cast, cast.args[1])
    if (expected is None or expected.device != out.device
            or not _cat_cast_smaller_dtype(expected.dtype, out.dtype)):
        return False
    try:
        candidate = _cast_before_cat_build(cast, out.dtype, expected)
    except (AssertionError, RuntimeError, TypeError, ValueError):
        log.debug('Cat Cast: skip narrowing move', exc_info=True)
        return False
    if candidate is None:
        return False
    _cat_rewrite_replace(cast, *candidate)
    return True


def _move_cast_after_cat(cat: Node, out: FakeTensor) -> bool:
    """Pack adjacent same-dtype slices before converting to the cat output dtype."""
    if not cat.args or 'tensors' in cat.kwargs:
        return False
    cat_dim = normalize_dim(_cat_rewrite_arg(cat, 1, 'dim', 0), out.ndim)
    if cat_dim is None:
        return False
    inputs = cat.args[0]
    if not isinstance(inputs, (list, tuple)) or len(inputs) < 2:
        return False

    vals = [_rcasc_tensor(n, device=out.device) for n in inputs]
    if any(v is None or not _rcasc_compatible(v, out, cat_dim) for v in vals):
        return False
    promoted = vals[0].dtype
    try:
        for val in vals[1:]:
            promoted = torch.promote_types(promoted, val.dtype)
    except RuntimeError:
        return False
    if promoted != out.dtype:
        return False

    runs, parts, start, source_dtype = [], [], 0, None
    for i, inp in enumerate(list(inputs) + [None]):
        matched = _rcasc_parts(inp, out, cat_dim)
        if matched is None or matched[0] != source_dtype:
            if len(parts) >= 2:
                runs.append((start, i, parts))
            parts, source_dtype = [], None
        if matched is not None:
            if not parts:
                start, source_dtype = i, matched[0]
            parts.extend(matched[1])
    graph = cat.graph
    new_inputs = list(inputs)
    for start, end, parts in reversed(runs):
        try:
            with out.fake_mode:
                packed_val = torch.ops.aten.cat.default(
                    [p.meta["val"] for p in parts], cat_dim
                )
                cast_val = torch.ops.prims.convert_element_type.default(
                    packed_val, out.dtype
                )
        except (AssertionError, RuntimeError, TypeError, ValueError):
            log.debug("Cat Cast: skip widening move", exc_info=True)
            continue
        with graph.inserting_before(cat):
            packed = graph.call_function(
                torch.ops.aten.cat.default, (parts, cat_dim)
            )
            packed.meta["val"] = packed_val
            cast = graph.call_function(
                torch.ops.prims.convert_element_type.default,
                (packed, out.dtype),
            )
            cast.meta["val"] = cast_val
        new_inputs[start:end] = [cast]
        log.info(
            "[inductor_fx] cat_cast_pass: %s packed "
            "%d %s slices into one %s conversion (rank=%d, dim=%d)",
            cat.name,
            len(parts),
            packed_val.dtype,
            out.dtype,
            out.ndim,
            cat_dim,
        )
    if new_inputs != list(inputs):
        cat.args = (new_inputs,) + tuple(cat.args[1:])
        return True
    return False


@register_custom_pass(PassType.POST)
def cat_cast_pass(graph: torch.fx.Graph) -> None:
    """Place Cat on the smaller dtype side of a conversion."""
    if _has_mutable_op(graph):
        return
    changed = False
    for cat in graph.find_nodes(op='call_function', target=_CAT_REWRITE_CAT):
        out = _rcasc_tensor(cat)
        if out is None or set(cat.kwargs) - {'tensors', 'dim'}:
            continue
        # Move an output cast before Cat when its target dtype has a smaller itemsize.
        # cat([slice0_fp32, slice1_fp32]).bfloat16()
        #     -> cat([slice0_fp32.bfloat16(), slice1_fp32.bfloat16()])
        # Move input casts with a larger target itemsize after packing the narrower inputs.
        # cat([slice0_bf16.float(), slice1_bf16.float(), bias_fp32])
        #     -> cat([cat([slice0_bf16, slice1_bf16]).float(), bias_fp32])
        # A successful cast-before-Cat rewrite replaces the original Cat.
        if _move_cast_before_cat(cat, out) or _move_cast_after_cat(cat, out):
            changed = True
    eliminate_dead_code(graph, changed, cat_cast_pass.__name__)


_CAT_POINTWISE_ARGS = {
    torch.ops.prims.convert_element_type.default: (0,),
    torch.ops.aten.clamp.default: (0,),
    torch.ops.aten.clamp_min.default: (0,),
    torch.ops.aten.clamp_max.default: (0,),
    torch.ops.aten.abs.default: (0,),
    torch.ops.aten.neg.default: (0,),
    torch.ops.aten.add.Tensor: (0, 1),
    torch.ops.aten.mul.Tensor: (0, 1),
    torch.ops.aten.where.self: (1, 2),
}


def _cat_rounding_cast(node):
    if node.target is not torch.ops.prims.convert_element_type.default:
        return 0
    src, dst = get_node_dtype(node.args[0]), get_node_dtype(node)
    # FP16/BF16 -> FP32 is exact, including clamp's decomposition around FP32 math.
    return int(src != dst and not (dst == torch.float32 and src in (torch.float16, torch.bfloat16)))


def _cat_zero_clamp(node):
    # Zero bounds have not passed NPU eager signed-zero equivalence.
    return node.target in (torch.ops.aten.clamp.default, torch.ops.aten.clamp_min.default,
                           torch.ops.aten.clamp_max.default) and any(
        value == 0 for value in (*node.args[1:], *node.kwargs.values())
        if isinstance(value, (int, float)))


def _cat_pointwise_candidate(node, dim, arg_index, from_slice):
    if not isinstance(node, torch.fx.Node) or node.op != "call_function":
        return None
    if (arg_index not in _CAT_POINTWISE_ARGS.get(node.target, ())
            or len(node.users) != 1 or _cat_zero_clamp(node)):
        return None
    try:
        normalized = normalize_function(node.target, node.args, node.kwargs)
    except (AssertionError, RuntimeError, TypeError, ValueError):
        log.debug("[inductor_fx] sink_pointwise_cat skip: cannot normalize candidate", exc_info=True)
        return None
    if normalized is None or arg_index >= len(normalized.args):
        return None
    args, kwargs = normalized
    inp = args[arg_index]
    if not isinstance(inp, torch.fx.Node):
        return None
    path = from_slice(inp)
    # Keep rounding inside a branch: only its final operation may narrow dtype.
    if path is None or path[0]:
        return None
    shape = _msc_node_shape(inp)
    result_shape = _msc_node_shape(node)
    if shape is None or result_shape is None or not shapes_statically_equal(shape, result_shape):
        return None
    src_dtype, dst_dtype = get_node_dtype(inp), get_node_dtype(node)
    supported = (torch.float16, torch.bfloat16, torch.float32)
    if src_dtype not in supported or dst_dtype not in supported:
        return None
    shared = list(args)
    shared[arg_index] = None
    for value in (*shared, *kwargs.values()):
        if isinstance(value, torch.fx.Node):
            other = _msc_node_shape(value)
            if other is None or len(other) > len(shape):
                return None
            axis = dim - (len(shape) - len(other))
            if axis >= 0 and not statically_known_eq(other[axis], 1):
                return None
        elif not isinstance(value, (type(None), bool, int, float, torch.dtype)):
            return None
    return (node.target, tuple(shared), kwargs, src_dtype, dst_dtype, path[2], path[1]), inp, args


@register_custom_pass(PassType.POST, ignore_inference_check=True)
def sink_pointwise_cat_pass(graph: torch.fx.Graph) -> None:
    """Move identical, broadcast-invariant pointwise operations after slice cats.

    Combine at least three adjacent, single-use branches with identical chains
    over supported same-source column slices. Cast-only chains stay with SliceCat.
    Only a final rounding cast is allowed: FX nodes alone do not guarantee
    intermediate rounding in generated kernels. No stack/split is introduced.
    """
    @functools.lru_cache(None)
    def from_slice(node, dim):
        if not isinstance(node, torch.fx.Node) or node.op != "call_function":
            return None
        if node.target is _MSC_SLICE_TARGET:
            shape = _msc_node_shape(node)
            if shape is None or len(shape) != 2:
                return None
            segment = _msc_index_segment(node, get_node_dtype(node), shape[0])
            return (0, (), segment[0]) if segment is not None else None
        for arg_index in _CAT_POINTWISE_ARGS.get(node.target, ()):
            entry = _cat_pointwise_candidate(
                node, dim, arg_index, lambda inp: from_slice(inp, dim))
            if entry is not None:
                signature, inp, _ = entry
                path = from_slice(inp, dim)
                return path[0] + _cat_rounding_cast(node), signature, path[2]
        return None

    pending = [(n, False) for n in graph.nodes if n.target is torch.ops.aten.cat.default]
    changed = False
    while pending:
        cat, inside_chain = pending.pop()
        shape = _msc_node_shape(cat)
        if (shape is None or len(shape) != 2 or not cat.args
                or not isinstance(cat.args[0], (list, tuple)) or len(cat.args[0]) < 2):
            continue
        inputs = list(cat.args[0])
        input_counts = Counter(inputs)
        dim = normalize_dim(cat.args[1] if len(cat.args) > 1 else cat.kwargs.get("dim", 0), len(shape))
        if dim != 1:
            continue
        trace_slice = functools.partial(from_slice, dim=dim)
        start = 0
        while start < len(inputs):
            if input_counts[inputs[start]] != 1:
                start += 1
                continue
            match = None
            for arg_index in _CAT_POINTWISE_ARGS.get(getattr(inputs[start], "target", None), ()):
                first = _cat_pointwise_candidate(inputs[start], dim, arg_index, trace_slice)
                if first is None:
                    continue
                chain = first[0]
                while chain and chain[0] is torch.ops.prims.convert_element_type.default:
                    chain = chain[-1]
                if not chain and not inside_chain:
                    # SliceCat already handles a final Cast in its output store.
                    continue
                run = [first]
                for node in inputs[start + 1:]:
                    if input_counts[node] != 1:
                        break
                    entry = _cat_pointwise_candidate(node, dim, arg_index, trace_slice)
                    if entry is None or entry[0] != first[0]:
                        break
                    run.append(entry)
                if len(run) >= 3:
                    match = arg_index, run
                    break
            if match is None:
                start += 1
                continue
            arg_index, run = match
            target, _, kwargs, _, _, _, _ = run[0][0]
            sources = [entry[1] for entry in run]
            args = list(run[0][2])
            try:
                values = [n.meta["val"] for n in sources]
                fake_mode = getattr(values[0], "fake_mode", None)
                if fake_mode is None:
                    start += 1
                    continue
                with contextlib.ExitStack() as stack:
                    stack.enter_context(fake_mode)
                    joined_value = torch.cat(values, dim)
                    fake_args = torch.fx.node.map_arg(tuple(args), lambda n: n.meta["val"])
                    fake_args = list(fake_args)
                    fake_args[arg_index] = joined_value
                    result_value = target(*fake_args, **torch.fx.node.map_arg(kwargs, lambda n: n.meta["val"]))
            except (AssertionError, KeyError, RuntimeError, TypeError, ValueError):
                log.debug("[inductor_fx] sink_pointwise_cat skip: cannot infer metadata", exc_info=True)
                start += 1
                continue
            with graph.inserting_before(cat):
                joined = graph.call_function(torch.ops.aten.cat.default, (sources, dim))
                joined.meta["val"] = joined_value
                args[arg_index] = joined
                result = graph.call_function(target, tuple(args), kwargs)
                result.meta["val"] = result_value
            old = inputs[start:start + len(run)]
            inputs[start:start + len(run)] = [result]
            cat.args = (inputs,) + tuple(cat.args[1:])
            for node in old:
                graph.erase_node(node)
            pending.append((joined, True))
            changed = True
            start += 1
        if len(inputs) == 1:
            cat.replace_all_uses_with(inputs[0])
            graph.erase_node(cat)
    eliminate_dead_code(graph, changed, sink_pointwise_cat_pass.__name__)


def _msc_index_segment(node, cat_dtype, rows):
    """Match a column slice with at most one cast to the final cat dtype.

    Intermediate sources are allowed; multiple rounding steps must remain intact.
    """
    supported = (torch.float16, torch.bfloat16, torch.float32)
    if cat_dtype not in supported or not isinstance(node, torch.fx.Node):
        return None
    if node.target is torch.ops.prims.convert_element_type.default:
        if len(node.args) != 2 or node.args[1] != cat_dtype:
            return None
        node = node.args[0]
    if not isinstance(node, torch.fx.Node) or node.target is not _MSC_SLICE_TARGET:
        return None
    if len(node.args) < 2 or normalize_dim(node.args[1], 2) != 1:
        return None
    step = node.args[4] if len(node.args) > 4 else node.kwargs.get("step", 1)
    if step != 1:
        return None
    base = node.args[0]
    shape = _msc_node_shape(base)
    if shape is None or len(shape) != 2:
        return None
    dtype = get_node_dtype(base)
    if dtype not in supported:
        return None
    if not statically_known_eq(shape[0], rows):
        return None
    limit = _msc_static_last_dim(base)
    if limit is None:
        return None
    start = _msc_bound(node.args[2] if len(node.args) > 2 else node.kwargs.get("start"), limit, 0)
    end = _msc_bound(node.args[3] if len(node.args) > 3 else node.kwargs.get("end"), limit, limit)
    if start is None or end is None or end <= start:
        return None
    if _msc_static_last_dim(node) != end - start:
        return None
    return base, start, end - start


def _msc_index_runs(inputs, cat_dtype, rows, max_columns=1048576):
    """Group adjacent slices of one source, preserving order and duplicate columns.

    Bound the index table by output width rather than the number of slices.
    """
    runs, current, start, columns = [], [], 0, 0
    for index, node in enumerate(inputs):
        segment = _msc_index_segment(node, cat_dtype, rows)
        if current and (segment is None or segment[0] is not current[0][0]
                        or columns + segment[2] > max_columns):
            if len(current) >= 2:
                runs.append((start, current))
            current, columns = [], 0
        if segment is None or segment[2] > max_columns:
            continue
        if not current:
            start = index
        current.append(segment)
        columns += segment[2]
    if len(current) >= 2:
        runs.append((start, current))
    return runs


def _msc_covers_whole_cat(runs, inputs):
    return len(runs) == 1 and len(runs[0][1]) == len(inputs)


def _msc_column_window(name, columns):
    """Where these columns sit inside the named table, if they sit in it at all."""
    table = INDEX_TABLE_COLUMNS.get(name)
    if table is None or len(columns) > len(table):
        return None
    for offset in range(len(table) - len(columns) + 1):
        if table[offset:offset + len(columns)] == columns:
            return offset
    return None


def _msc_index_window(graph, columns):
    """Find the window in a registered index table.

    The POST table pass registers real constants on the owning module. A get_attr
    node exposes each constant to Inductor; its metadata uses the graph's fake
    mode. Existing lifted tables remain readable for directly supplied graphs.
    """
    columns = tuple(columns)
    placeholders = []
    for node in graph.nodes:
        if node.op != "placeholder":
            break
        placeholders.append(node)
        offset = _msc_column_window(
            getattr(node.meta.get("desc"), "target", None), columns)
        if offset is not None and _msc_valid_index_table(
                node.meta.get("val"), offset, len(columns)):
            return node, offset
    module = graph.owning_module
    if module is None:
        return None
    for name in INDEX_TABLE_COLUMNS:
        if not hasattr(module, name):
            continue
        offset = _msc_column_window(name, columns)
        value = getattr(module, name)
        if offset is None or not _msc_valid_index_table(value, offset, len(columns)):
            continue
        try:
            fake_mode = get_fake_mode(graph)
            table_meta = (fake_mode.from_tensor(value, static_shapes=True)
                          if fake_mode is not None else value)
        except (AssertionError, RuntimeError, TypeError, ValueError):
            log.debug("[inductor_fx] indexed_slice_concat skip: cannot infer table metadata", exc_info=True)
            continue
        existing = next((node for node in graph.nodes
                         if node.op == "get_attr" and node.target == name), None)
        if existing is not None:
            if _msc_valid_index_table(existing.meta.get("val", value), offset, len(columns)):
                existing.meta["val"] = table_meta
                return existing, offset
            continue
        with graph.inserting_after(placeholders[-1] if placeholders else None):
            table = graph.get_attr(name)
        table.meta["val"] = table_meta
        return table, offset
    return None


def _msc_has_cast_embedding(base, before):
    """Find early embedding indices read from a dtype-converted cat input."""
    is_cat, dim = check_cat_op(base)
    shape = _msc_node_shape(base)
    if (not is_cat or shape is None or len(shape) != 2
            or normalize_dim(dim, 2) != 1 or not base.args):
        return False
    inputs = base.args[0]
    if not isinstance(inputs, (list, tuple)) or not 2 <= len(inputs) <= npu_config.max_pointwise_cat_inputs:
        return False
    cat_dtype = get_node_dtype(base)
    if cat_dtype is None:
        return False
    cast = torch.ops.prims.convert_element_type.default
    offset, converted_ranges = 0, []
    for inp in inputs:
        width = _msc_static_last_dim(inp)
        if width is None:
            return False
        if inp.target is cast and inp.all_input_nodes:
            source_dtype = get_node_dtype(inp.all_input_nodes[0])
            # Reusing the cat buffer must not widen the embedding's source reads.
            if (source_dtype is not None and source_dtype != get_node_dtype(inp)
                    and source_dtype.itemsize > cat_dtype.itemsize):
                converted_ranges.append((offset, offset + width, get_node_dtype(inp)))
        offset += width
    if not converted_ranges:
        return False
    sources = deque([(base, 0, offset)])
    while sources:
        source, start, end = sources.popleft()
        for user in source.users:
            if user >= before:
                continue
            target_dtype = get_node_dtype(user)
            if user.target is _MSC_SLICE_TARGET:
                segment = _msc_index_segment(user, get_node_dtype(source), source.meta["val"].shape[0])
                if segment is not None:
                    sources.append((user, start + segment[1], start + segment[1] + segment[2]))
            elif (user.target is cast and target_dtype is not None
                    and target_dtype != get_node_dtype(source)
                    and any(lo <= start and end <= hi and target_dtype != dtype
                            for lo, hi, dtype in converted_ranges)):
                for reader in user.users:
                    if reader.target is not torch.ops.aten.embedding.default or reader >= before:
                        continue
                    indices = reader.args[1] if len(reader.args) > 1 else reader.kwargs.get("indices")
                    if indices is user:
                        return True
    return False


def _msc_realize_cast_sources(graph):
    if not is_ascend950:
        return
    seen = set()
    for node in graph.nodes:
        if node.target is INDEXED_SLICE_CONCAT_TARGET:
            base = node.args[0]
            if base in seen:
                continue
            seen.add(base)
            value = base.meta.get("val")
            if value is not None and value.device.type == "npu" and _msc_has_cast_embedding(base, node):
                # This gather already requires the full source buffer.
                base.meta["inductor_realize_to_strides"] = True


def _msc_fold_index_runs(graph, cat, inputs, dtype, rows, native_cat_limit,
                         legacy_covers_cat=False):
    runs = _msc_index_runs(inputs, dtype, rows)
    # Legacy reads every source of a cat in one kernel. An indexed run covering
    # the whole cat still beats that, but splitting the same cat into one gather
    # per source only adds operators and their intermediate buffers.
    if legacy_covers_cat and not _msc_covers_whole_cat(runs, inputs):
        return list(inputs), False
    new_inputs = list(inputs)
    changed = False
    for start, run in reversed(runs):
        base = run[0][0]
        value = base.meta.get("val")
        if value is None:
            continue
        # Keep a complete native Cat within the existing copy-free input budget.
        native_cat = not is_ascend950 or len(inputs) > npu_config.max_cat_fallback_inputs
        if (native_cat and len(run) == len(inputs) <= native_cat_limit
                and get_node_dtype(base) == dtype):
            continue
        # Within the pointwise budget the Cat lowers to one fused kernel reading
        # every input directly, so a run covering only part of it keeps that Cat
        # and merely adds a gather plus its intermediate buffer.
        if not native_cat and native_cat_limit and len(run) != len(inputs):
            continue
        columns = index_plan_columns([segment[1] for segment in run],
                                     [segment[2] for segment in run])
        # Finish candidate validation and fake propagation before inserting even
        # a get_attr node, so a rejected candidate leaves the original graph intact.
        if not _msc_valid_index_columns(value, columns):
            continue
        try:
            with contextlib.ExitStack() as stack:
                fake_mode = getattr(value, "fake_mode", None)
                if fake_mode is not None:
                    stack.enter_context(fake_mode)
                meta = value.new_empty((value.shape[0], len(columns)), dtype=dtype)
        except (AssertionError, RuntimeError, TypeError, ValueError):
            log.debug("[inductor_fx] indexed_slice_concat skip: cannot infer metadata", exc_info=True)
            continue
        window = _msc_index_window(graph, columns)
        if window is None:
            log.debug("[inductor_fx] indexed_slice_concat skip: no usable table window")
            continue
        table, offset = window
        with graph.inserting_before(cat):
            fused = graph.call_function(
                INDEXED_SLICE_CONCAT_TARGET,
                (base, table, offset, len(columns), dtype),
            )
        fused.meta["val"] = meta
        new_inputs[start:start + len(run)] = [fused]
        changed = True
    return new_inputs, changed


def _msc_replace_cat(graph, cat, inputs):
    if len(inputs) == 1:
        cat.replace_all_uses_with(inputs[0])
        graph.erase_node(cat)
    else:
        cat.args = (inputs,) + tuple(cat.args[1:])


_CAT_REWRITE_CAT = torch.ops.aten.cat.default
_CAT_REWRITE_REDUCTIONS = _REDUCE_OPS_DIM_LIST.keys() | _REDUCE_OPS_DIM_INT.keys()
_CAT_REWRITE_VIEWS = (torch.ops.aten.view.default, torch.ops.aten.reshape.default)
_CAT_REWRITE_MAX_BRANCHES = 64


@dataclass(frozen=True)
class _CatReduceCatSegment:
    start: int
    stop: int
    rows: int
    window: int
    reduction: Node | None


def _cat_rewrite_arg(node, index, name, default=None):
    return node.args[index] if index < len(node.args) else node.kwargs.get(name, default)


def _cat_rewrite_tensor(node, dtype=None):
    value = node.meta.get('val') if isinstance(node, Node) else None
    if (isinstance(value, FakeTensor) and value.layout == torch.strided and value.ndim > 0
            and (dtype is None or value.dtype == dtype)
            and all(type(size) is int and size > 0 for size in value.shape)
            and all(type(stride) is int for stride in value.stride())):
        return value
    return None


def _cat_reduce_cat_shape(node, rank=3):
    value = _cat_rewrite_tensor(node, torch.float32)
    return tuple(value.shape) if value is not None and value.ndim == rank else None


def _cat_rewrite_inputs(node, dim):
    if not isinstance(node, Node) or node.op != 'call_function' or node.target != _CAT_REWRITE_CAT:
        return None
    values = _cat_rewrite_arg(node, 0, 'tensors')
    if (isinstance(values, (tuple, list)) and len(values) >= 2
            and normalize_dim(_cat_rewrite_arg(node, 1, 'dim', 0), 3) == dim):
        return values
    return None


def _cat_reduce_cat_slice_bounds(node):
    if not isinstance(node, Node) or node.op != 'call_function' or node.target != _MSC_SLICE_TARGET:
        return None
    source = _cat_rewrite_arg(node, 0, 'self')
    shape = _cat_reduce_cat_shape(source)
    axis = normalize_dim(_cat_rewrite_arg(node, 1, 'dim', 0), 3)
    step = _cat_rewrite_arg(node, 4, 'step', 1)
    if shape is None or axis is None or type(step) is not int or step != 1:
        return None
    length = shape[axis]
    start = _msc_bound(_cat_rewrite_arg(node, 2, 'start'), length, 0)
    stop = _msc_bound(_cat_rewrite_arg(node, 3, 'end'), length, length)
    if start is None or stop is None:
        return None
    return source, axis, start, stop, length


def _cat_reduce_cat_strip_full_slices(node, interior):
    while (bounds := _cat_reduce_cat_slice_bounds(node)) is not None:
        source, _, start, stop, length = bounds
        if start != 0 or stop != length:
            break
        interior.add(node)
        node = source
    return node


def _cat_reduce_cat_match_segment(part, interior):
    shape = _cat_reduce_cat_shape(part)
    if shape is None:
        return None
    batch, rows, width = shape
    node = _cat_reduce_cat_strip_full_slices(part, interior)
    reduction = None
    window = 1
    if node.target in _CAT_REWRITE_REDUCTIONS:
        reduction = node
        axis = _cat_rewrite_arg(reduction, 1, 'dim')
        if isinstance(axis, (tuple, list)):
            axis = axis[0] if len(axis) == 1 else None
        view = _cat_rewrite_arg(reduction, 0, 'self')
        view_shape = _cat_reduce_cat_shape(view, rank=4)
        if (normalize_dim(axis, 4) != 2 or _cat_rewrite_arg(reduction, 2, 'keepdim', False)
                or reduction.kwargs.get('dtype') not in (None, torch.float32)
                or view_shape is None or view.target not in _CAT_REWRITE_VIEWS):
            return None
        window = view_shape[2]
        if window < 2 or view_shape != (batch, rows, window, width):
            return None
        interior.update((view, reduction))
        node = _cat_reduce_cat_strip_full_slices(_cat_rewrite_arg(view, 0, 'self'), interior)

    bounds = _cat_reduce_cat_slice_bounds(node)
    if bounds is None:
        return None
    source, axis, start, stop, _ = bounds
    if (axis != 1 or stop - start != rows * window
            or _cat_reduce_cat_shape(node) != (batch, rows * window, width)):
        return None
    pack = _cat_reduce_cat_strip_full_slices(source, interior)
    shape = _cat_reduce_cat_shape(pack)
    if shape is None or (shape[0], shape[2]) != (batch, width):
        return None
    interior.update((node, pack))
    return pack, _CatReduceCatSegment(start, stop, rows, window, reduction)


def _cat_reduce_cat_match(pool):
    value = _cat_rewrite_tensor(pool, torch.float32)
    if value is None or value.ndim != 3 or value.device.type != 'npu':
        return None
    parts = _cat_rewrite_inputs(pool, 1)
    if parts is None:
        return None
    interior = set()
    pack = None
    segments = []
    for part in parts:
        match = _cat_reduce_cat_match_segment(part, interior)
        if match is None:
            return None
        source_pack, segment = match
        if pack is None:
            pack = source_pack
        elif source_pack is not pack:
            return None
        segments.append(segment)
    sources = _cat_rewrite_inputs(pack, 2)
    if sources is None or len(sources) * len(parts) > _CAT_REWRITE_MAX_BRANCHES:
        return None
    batch, length, width = _cat_reduce_cat_shape(pack)
    total_width = 0
    for source in sources:
        operand = _cat_rewrite_tensor(source, torch.float32)
        if (operand is None or operand.ndim != 3 or operand.shape[:2] != (batch, length)
                or operand.device != value.device or operand.fake_mode is not value.fake_mode):
            return None
        # Restrict replay to affine slices of an already available input.
        base = source
        while (bounds := _cat_reduce_cat_slice_bounds(base)) is not None:
            base = bounds[0]
        if base.op not in ('placeholder', 'get_attr'):
            return None
        total_width += operand.shape[2]
    if total_width != width:
        return None
    if value.shape != (batch, sum(s.rows for s in segments), width):
        return None
    if not any(s.reduction is not None for s in segments):
        return None
    # Avoid repeating reads, while preserving the actual Cat operand order.
    end = 0
    for segment in sorted(segments, key=lambda s: s.start):
        if segment.start < end:
            return None
        end = segment.stop
    if any(user not in interior and user is not pool for n in interior for user in n.users):
        return None
    return sources, tuple(segments), interior


def _has_mutable_op(graph):
    return any(node.op == 'call_function'
               and getattr(getattr(node.target, '_schema', None), 'is_mutable', False)
               for node in graph.nodes)


def _cat_rewrite_emit(graph, target, args, kwargs, reference):
    value = target(*map_arg(args, _cat_rewrite_tensor), **map_arg(kwargs, _cat_rewrite_tensor))
    node = graph.call_function(target, args, kwargs)
    node.meta = {key: reference.meta[key] for key in
                 ('stack_trace', 'nn_module_stack', 'source_fn_stack') if key in reference.meta}
    node.meta.update(val=value, tensor_meta=_extract_tensor_metadata(value))
    return node


def _cat_rewrite_same_layout(value, expected):
    return (value.dtype == expected.dtype and value.device == expected.device
            and value.shape == expected.shape and value.stride() == expected.stride()
            and value.storage_offset() == expected.storage_offset())


def _cat_reduce_cat_build(pool, sources, segments):
    fragment = Graph()
    inputs = {}
    expected = _cat_rewrite_tensor(pool)
    with expected.fake_mode:
        columns = []
        for source in sources:
            arg = fragment.placeholder(source.name)
            value = _cat_rewrite_tensor(source)
            arg.meta['val'] = value
            inputs[arg] = source
            batch, _, width = value.shape
            parts = []
            for segment in segments:
                part = _cat_rewrite_emit(
                    fragment, _MSC_SLICE_TARGET, (arg, 1, segment.start, segment.stop, 1), {}, pool
                )
                reduction = segment.reduction
                if reduction is not None:
                    # view proves there is no hidden reshape copy on a strided input.
                    part = _cat_rewrite_emit(
                        fragment, torch.ops.aten.view.default,
                        (part, [batch, segment.rows, segment.window, width]), {}, reduction,
                    )
                    args = _reduce_call_args(reduction.target, part, 2)
                    dtype = reduction.kwargs.get('dtype')
                    part = _cat_rewrite_emit(
                        fragment, reduction.target, (*args, False),
                        {'dtype': dtype} if dtype is not None else {}, reduction,
                    )
                parts.append(part)
            columns.append(_cat_rewrite_emit(fragment, _CAT_REWRITE_CAT, (parts, 1), {}, pool))
        result = _cat_rewrite_emit(fragment, _CAT_REWRITE_CAT, (columns, 2), {}, pool)
        if not _cat_rewrite_same_layout(_cat_rewrite_tensor(result), expected):
            return None
        fragment.output(result)
    return fragment, inputs


def _cat_rewrite_replace(pool, fragment, inputs, interior):
    graph = pool.graph
    with graph.inserting_before(pool):
        replacement = graph.graph_copy(fragment, inputs)
    pool.replace_all_uses_with(replacement)
    graph.erase_node(pool)
    for node in sorted(interior, reverse=True):
        graph.erase_node(node)


_CAT_REWRITE_CAST = torch.ops.prims.convert_element_type.default


def _cast_before_cat_build(cast, source_dtype, expected):
    """Move a narrowing cast through one or two consecutive Cat levels."""
    fragment = Graph()
    inputs = {}
    emitted = {}
    interior = set()

    def distribute(node, depth):
        if node in emitted:
            return emitted[node]
        # Preserve the source Cat's dtype. A promoted operand needs its original cast.
        value = _cat_rewrite_tensor(node, source_dtype)
        if value is None or value.device != expected.device or value.fake_mode is not expected.fake_mode:
            return None
        if node.target != _CAT_REWRITE_CAT:
            # Cast the producer's output without changing its computation.
            arg = fragment.placeholder(node.name)
            arg.meta['val'] = value
            inputs[arg] = node
            emitted[node] = _cat_rewrite_emit(fragment, _CAT_REWRITE_CAST, (arg, expected.dtype), {}, cast)
            return emitted[node]
        if depth > 2 or len(node.users) != 1:
            return None
        axis = normalize_dim(_cat_rewrite_arg(node, 1, 'dim', 0), value.ndim)
        operands = _cat_rewrite_arg(node, 0, 'tensors')
        if axis is None or not isinstance(operands, (list, tuple)) or len(operands) < 2:
            return None
        parts = []
        for operand in operands:
            part = distribute(operand, depth + 1)
            if part is None:
                return None
            parts.append(part)
        result = _cat_rewrite_emit(fragment, _CAT_REWRITE_CAT, (parts, axis), {}, node)
        interior.add(node)
        emitted[node] = result
        return result

    with expected.fake_mode:
        result = distribute(cast.args[0], depth=1)
        if result is None or not _cat_rewrite_same_layout(_cat_rewrite_tensor(result), expected):
            return None
        fragment.output(result)
    return fragment, inputs, interior


@register_custom_pass(PassType.POST, ignore_inference_check=True)
def multi_slice_concat_pass(
    graph: torch.fx.Graph,
    *,
    max_segments: Optional[int] = 128,
    max_sources: int = 32,
    max_masks: int = 4,
    aclnn_copy_free_inputs: int = 32,
    indexed_same_source: bool = True,
) -> None:
    """Fuse supported 2D slice-cat runs without reordering other operands.

    Same-source column slices use index-addressed loads and may include one final
    dtype conversion. Small complete native cats stay unchanged. Arbitrary
    pointwise chains are excluded.

    Other runs retain the multi-source/row-mask template, including row cat and
    its existing dtype support. Limits and the copy-free gate apply to that route.
    Set indexed_same_source=False to exercise it independently.
    """
    changed = False
    for cat in list(graph.nodes):
        is_cat, dim = check_cat_op(cat)
        if not is_cat or not cat.args:
            continue
        inputs = cat.args[0]
        if not isinstance(inputs, (list, tuple)) or len(inputs) < 2:
            continue
        cat_shape = _msc_node_shape(cat)
        cat_dtype = get_node_dtype(cat)
        if cat_shape is None or cat_dtype is None or len(cat_shape) != 2:
            continue
        if cat_dtype not in MULTI_SLICE_CONCAT_DTYPES:
            continue
        cat_dim = normalize_dim(dim, 2)
        if cat_dim not in (0, 1):
            continue

        if cat_dim == 1:
            rows = cat_shape[0]
        else:
            in_shapes = [_msc_node_shape(inp) for inp in inputs]
            if any(shape is None or len(shape) != 2 for shape in in_shapes):
                continue
            rows = in_shapes[0][0]
            if not all(statically_known_eq(shape[0], rows) for shape in in_shapes):
                continue

        if indexed_same_source and cat_dim == 1:
            # The copy-free gate below reads the folded input count, so whether
            # legacy could have taken this cat has to be decided beforehand.
            legacy_covers_cat = len(inputs) > aclnn_copy_free_inputs and _msc_covers_whole_cat(
                _msc_runs(inputs, cat_dtype, rows, cat_dim,
                          max_segments, max_sources, max_masks),
                inputs,
            )
            inputs, indexed_changed = _msc_fold_index_runs(
                graph, cat, inputs, cat_dtype, rows, aclnn_copy_free_inputs,
                legacy_covers_cat,
            )
            if indexed_changed:
                changed = True
                _msc_replace_cat(graph, cat, inputs)
                if len(inputs) == 1:
                    continue

        # Keep the upstream copy-free gate for the remaining legacy route.
        # A rejected or row-cat match must not enter the column-only indexed op.
        if cat_dim == 1 and len(inputs) <= aclnn_copy_free_inputs:
            continue

        runs = _msc_runs(
            inputs,
            cat_dtype,
            rows,
            cat_dim,
            max_segments,
            max_sources,
            max_masks,
        )
        if not runs:
            continue

        new_inputs = list(inputs)
        # Replace back to front so earlier run indices stay valid.
        replaced = segments_replaced = 0
        for start, run in reversed(runs):
            node = _msc_build_node(graph, cat, run, cat_dim)
            if node is None:
                continue
            new_inputs[start:start + len(run)] = [node]
            replaced += 1
            segments_replaced += len(run)
        if replaced == 0:
            continue

        _msc_replace_cat(graph, cat, new_inputs)
        changed = True
        log.info(
            "[inductor_fx] multi_slice_concat_pass folded %d run(s) covering %d "
            "segments out of %d cat inputs",
            replaced,
            segments_replaced,
            len(inputs),
        )

    eliminate_dead_code(graph, changed, multi_slice_concat_pass.__name__)
    _msc_realize_cast_sources(graph)


_SSA_SUM_TARGET = torch.ops.aten.sum.dim_IntList
_SSA_STACK_TARGET = torch.ops.aten.stack.default
_SSA_ADD_TARGET = torch.ops.aten.add.Tensor
_SSA_CONVERT_TARGET = torch.ops.prims.convert_element_type.default
_SSA_UNSQUEEZE_TARGET = torch.ops.aten.unsqueeze.default
_SSA_LOW_PRECISION_FLOATS = (torch.float16, torch.bfloat16)


def _ssa_get_sum_dims(node: torch.fx.Node):
    dims = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim")
    if isinstance(dims, int):
        return [dims]
    if isinstance(dims, (list, tuple)) and all(isinstance(d, int) for d in dims):
        return list(dims)
    return None


def _ssa_get_keepdim(node: torch.fx.Node) -> bool:
    if len(node.args) > 2:
        return bool(node.args[2])
    return bool(node.kwargs.get("keepdim", False))


def _ssa_match_unsqueeze_cat(cat: torch.fx.Node, cat_dim):
    """Original stack form: cat([unsqueeze(x_i, d), ...], d)."""
    inputs = cat.args[0]
    cat_shape = get_node_shape(cat, allow_symbolic=True)
    if cat_shape is None:
        return None
    stack_dim = normalize_dim(cat_dim, len(cat_shape))
    if stack_dim is None:
        return None

    operands = []
    operand_shape = None
    for inp in inputs:
        if not check_unsqueeze_op(inp) or not is_single_user(inp):
            return None
        unsqueeze_dim = normalize_dim(
            inp.args[1] if len(inp.args) > 1 else 0, len(cat_shape)
        )
        if unsqueeze_dim != stack_dim:
            return None
        operand = inp.args[0]
        if not isinstance(operand, torch.fx.Node):
            return None
        shape = get_node_shape(operand, allow_symbolic=True)
        if shape is None:
            return None
        if operand_shape is None:
            operand_shape = shape
        elif not shapes_statically_equal(operand_shape, shape):
            return None
        operands.append(operand)
    return operands, stack_dim


def _ssa_match_view_cat(view: torch.fx.Node, cat: torch.fx.Node, cat_dim):
    """Simplified form: reshape(cat([x_i, ...], 0), [N, *x_shape]).

    Concatenating N equally shaped tensors along axis 0 and reshaping to [N, *x_shape]
    puts the i-th input on row i, which is exactly stack(xs, 0).
    """
    if cat_dim != 0:
        return None
    inputs = cat.args[0]
    view_shape = get_node_shape(view, allow_symbolic=True)
    if view_shape is None or len(view_shape) < 1:
        return None
    if not statically_known_eq(view_shape[0], len(inputs)):
        return None

    operands = []
    for inp in inputs:
        if not isinstance(inp, torch.fx.Node):
            return None
        shape = get_node_shape(inp, allow_symbolic=True)
        if not shapes_statically_equal(view_shape[1:], shape):
            return None
        operands.append(inp)
    return operands, 0


def _ssa_match_plain_stack(stack: torch.fx.Node):
    """Undecomposed form: aten.stack.default(xs, d)."""
    inputs = stack.args[0]
    stack_shape = get_node_shape(stack, allow_symbolic=True)
    if stack_shape is None:
        return None
    stack_dim = normalize_dim(
        stack.args[1] if len(stack.args) > 1 else stack.kwargs.get("dim", 0),
        len(stack_shape),
    )
    if stack_dim is None:
        return None
    if any(not isinstance(inp, torch.fx.Node) for inp in inputs):
        return None
    return list(inputs), stack_dim


def _ssa_match_stack_operands(sum_node: torch.fx.Node, max_inputs: int):
    """Match sum(stack(xs, d), d), returning (operands, d) or None."""
    src = sum_node.args[0] if sum_node.args else None
    if not isinstance(src, torch.fx.Node) or not is_single_user(src):
        return None

    if src.op == "call_function" and src.target == _SSA_STACK_TARGET:
        if not src.args or not isinstance(src.args[0], (list, tuple)):
            return None
        if not 2 <= len(src.args[0]) <= max_inputs:
            return None
        matched = _ssa_match_plain_stack(src)
        return _ssa_check_reduced_dim(sum_node, src, matched)

    cat = src
    view = None
    if check_view(src):
        cat = src.args[0] if src.args else None
        view = src
        if not isinstance(cat, torch.fx.Node) or not is_single_user(cat):
            return None

    is_cat, cat_dim = check_cat_op(cat)
    if not is_cat or not cat.args or not isinstance(cat.args[0], (list, tuple)):
        return None
    if not 2 <= len(cat.args[0]) <= max_inputs:
        return None

    matched = (
        _ssa_match_view_cat(view, cat, cat_dim)
        if view is not None
        else _ssa_match_unsqueeze_cat(cat, cat_dim)
    )
    return _ssa_check_reduced_dim(sum_node, src, matched)


def _ssa_check_reduced_dim(sum_node: torch.fx.Node, src: torch.fx.Node, matched):
    """The reduced axis must be the stack axis, otherwise the add chain differs."""
    if matched is None:
        return None
    operands, stack_dim = matched
    sum_dims = _ssa_get_sum_dims(sum_node)
    src_shape = get_node_shape(src, allow_symbolic=True)
    if sum_dims is None or len(sum_dims) != 1 or src_shape is None:
        return None
    if normalize_dim(sum_dims[0], len(src_shape)) != stack_dim:
        return None
    return operands, stack_dim


def _ssa_insert_cast(graph: torch.fx.Graph, node: torch.fx.Node, dtype):
    cast = graph.call_function(_SSA_CONVERT_TARGET, (node, dtype))
    propagate_fake_tensor(cast, node, lambda fake: _SSA_CONVERT_TARGET(fake, dtype))
    return cast


def _ssa_build_add_chain(graph, sum_node, operands, stack_dim):
    in_dtype = get_node_dtype(operands[0])
    if in_dtype is None or not in_dtype.is_floating_point:
        return None
    out_dtype = sum_node.kwargs.get("dtype") or get_node_dtype(sum_node) or in_dtype
    acc_dtype = torch.float32 if in_dtype in _SSA_LOW_PRECISION_FLOATS else in_dtype

    with graph.inserting_before(sum_node):
        terms = operands
        if acc_dtype != in_dtype:
            terms = [_ssa_insert_cast(graph, operand, acc_dtype) for operand in operands]

        acc = terms[0]
        for term in terms[1:]:
            add = graph.call_function(_SSA_ADD_TARGET, (acc, term))
            propagate_fake_tensor(
                add, [acc, term], lambda fakes: _SSA_ADD_TARGET(fakes[0], fakes[1])
            )
            acc = add

        if acc_dtype != out_dtype:
            acc = _ssa_insert_cast(graph, acc, out_dtype)
        if _ssa_get_keepdim(sum_node):
            unsqueeze = graph.call_function(_SSA_UNSQUEEZE_TARGET, (acc, stack_dim))
            propagate_fake_tensor(
                unsqueeze, acc, lambda fake: _SSA_UNSQUEEZE_TARGET(fake, stack_dim)
            )
            acc = unsqueeze
    return acc


@register_custom_pass(PassType.POST, ignore_inference_check=True)
def stack_sum_to_add_chain_pass(
    graph: torch.fx.Graph, *, max_add_chain_inputs: int = 64
) -> None:
    """Rewrite sum(stack(xs, d), d) into an add chain over xs.

    max_add_chain_inputs bounds the chain width: more operands mean more concurrent
    loads in one kernel, so the cap keeps register pressure in check.
    """
    changed = False
    for node in list(graph.nodes):
        if node.op != "call_function" or node.target != _SSA_SUM_TARGET:
            continue
        matched = _ssa_match_stack_operands(node, max_add_chain_inputs)
        if matched is None:
            continue
        operands, stack_dim = matched
        replacement = _ssa_build_add_chain(graph, node, operands, stack_dim)
        if replacement is None:
            continue
        node.replace_all_uses_with(replacement)
        graph.erase_node(node)
        changed = True
        log.debug(
            "[inductor_fx] stack_sum_to_add_chain_pass folded %d-way stack into add chain",
            len(operands),
        )

    eliminate_dead_code(graph, changed, stack_sum_to_add_chain_pass.__name__)


_GMM_ADDMM_TARGET = torch.ops.aten.addmm.default
_GMM_MM_TARGET = torch.ops.aten.mm.default

# split_item=0 gives one output tensor per group, matching the separate matmuls.
# group_type=-1 means the groups share nothing and no dimension is split.
_GMM_SPLIT_ITEM_PER_GROUP = 0
_GMM_GROUP_TYPE_INDEPENDENT = -1


@dataclass
class _GmmMember:
    """One projection among the cat inputs."""

    node: torch.fx.Node
    x: torch.fx.Node
    w: torch.fx.Node
    bias: Optional[torch.fx.Node]


@functools.lru_cache(maxsize=1)
def _resolve_npu_grouped_matmul():
    """Resolve the OpOverload, or None so the pass degrades to not fusing.

    Must stay lazy: this module loads unconditionally with the pass package, so
    reading torch.ops.npu.<name> at module level would take every pass down with an
    AttributeError whenever the op is absent.
    """
    op = getattr(torch.ops.npu, "npu_grouped_matmul", None)
    op = getattr(op, "default", None)
    if op is None:
        log.warning(
            "grouped_matmul_fusion_pass disabled: "
            "torch.ops.npu.npu_grouped_matmul unavailable"
        )
    return op


def _gmm_match_projection(node: torch.fx.Node):
    """Return (x, w, bias); bias is None for a plain mm."""
    if node.op != "call_function":
        return None
    # addmm with beta/alpha is not plain x @ w + b, which the grouped op cannot express.
    if node.kwargs:
        return None
    if node.target is _GMM_ADDMM_TARGET:
        if len(node.args) != 3:
            return None
        bias, x, w = node.args
    elif node.target is _GMM_MM_TARGET:
        if len(node.args) != 2:
            return None
        bias = None
        x, w = node.args
    else:
        return None
    if not isinstance(x, torch.fx.Node) or not isinstance(w, torch.fx.Node):
        return None
    if bias is not None and not isinstance(bias, torch.fx.Node):
        return None
    return x, w, bias


def _gmm_bucket_key(
    node: torch.fx.Node, x: torch.fx.Node, w: torch.fx.Node, bias, max_rows: int
):
    """Attributes a batch must share. K may differ, which is what group_type=-1 is for.

    Symbolic dims go into the key as strings, which only pre-sorts candidates: two
    distinct symbols can print the same, so membership is confirmed separately.
    """
    out_shape = get_node_shape(node, allow_symbolic=True)
    x_shape = get_node_shape(x, allow_symbolic=True)
    w_shape = get_node_shape(w, allow_symbolic=True)
    if out_shape is None or x_shape is None or w_shape is None:
        return None
    if len(out_shape) != 2 or len(x_shape) != 2 or len(w_shape) != 2:
        return None
    # K comes from the x and w meta independently; disagreement means untrustworthy meta.
    if not statically_known_eq(x_shape[1], w_shape[0]):
        return None
    if not statically_known_eq(out_shape[0], x_shape[0]):
        return None
    if not statically_known_eq(out_shape[1], w_shape[1]):
        return None
    if bias is not None:
        bias_shape = get_node_shape(bias, allow_symbolic=True)
        if bias_shape is None or len(bias_shape) != 1:
            return None
        if not statically_known_eq(bias_shape[0], out_shape[1]):
            return None

    rows = out_shape[0]
    if not isinstance(rows, torch.SymInt) and not statically_known_leq(rows, max_rows):
        return None

    dtype = get_node_dtype(node)
    if dtype is None or get_node_dtype(x) != dtype or get_node_dtype(w) != dtype:
        return None
    if bias is not None and get_node_dtype(bias) != dtype:
        return None
    return str(rows), str(out_shape[1]), dtype, bias is not None


def _gmm_collect_buckets(
    cat: torch.fx.Node, inputs, max_rows: int
) -> List[List[_GmmMember]]:
    """Bucket the foldable cat inputs by (rows, output width, dtype, has bias).

    Members need not be adjacent in the cat: each one is replaced by its own getitem
    in place, so the concat order survives even with other inputs interleaved.
    """
    buckets = {}
    reference = {}
    seen = set()
    for inp in inputs:
        if not isinstance(inp, torch.fx.Node):
            continue
        # With other consumers the grouped call would have to move ahead of the
        # earliest one rather than the cat, and the saving is no longer clear.
        if not is_single_user(inp) or cat not in inp.users:
            continue
        # A matmul listed twice in the cat still has one user, but it can only be
        # replaced once; treating it as two members breaks on the second erase.
        if inp in seen:
            continue
        seen.add(inp)
        matched = _gmm_match_projection(inp)
        if matched is None:
            continue
        x, w, bias = matched
        key = _gmm_bucket_key(inp, x, w, bias, max_rows)
        if key is None:
            continue
        member = _GmmMember(node=inp, x=x, w=w, bias=bias)
        if key not in buckets:
            buckets[key] = []
            reference[key] = get_node_shape(inp, allow_symbolic=True)
        elif not shapes_statically_equal(
            get_node_shape(inp, allow_symbolic=True), reference[key]
        ):
            # Equal key strings do not prove equal symbols, so confirm here.
            continue
        buckets[key].append(member)
    return list(buckets.values())


def _gmm_plan_batch_size(total: int, max_groups_per_call: int) -> int:
    """Minimize the batch count first, then split evenly, leaving no short tail.

    Cutting at the cap leaves one: 80 at 32 gives 32/32/16, and that last batch pays
    a full fixed cost for little work. Even 27/27/26 measured 14% faster in wall clock.
    """
    upper = max(1, max_groups_per_call)
    batches = math.ceil(total / upper)
    return math.ceil(total / batches)


def _gmm_build_calls(
    graph: torch.fx.Graph, cat: torch.fx.Node, members, grouped_op, max_groups_per_call: int
):
    """Issue npu_grouped_matmul per batch, returning each member's getitem node."""
    size = _gmm_plan_batch_size(len(members), max_groups_per_call)
    has_bias = members[0].bias is not None
    replacements = []
    with graph.inserting_before(cat):
        for start in range(0, len(members), size):
            batch = members[start:start + size]
            kwargs = {
                "split_item": _GMM_SPLIT_ITEM_PER_GROUP,
                "group_type": _GMM_GROUP_TYPE_INDEPENDENT,
            }
            if has_bias:
                kwargs["bias"] = [m.bias for m in batch]
            grouped = graph.call_function(
                grouped_op,
                ([m.x for m in batch], [m.w for m in batch]),
                kwargs,
            )
            # Each group's output matches the matmul it replaces, so reuse the original
            # fake tensors instead of running the op again.
            grouped.meta["val"] = [m.node.meta["val"] for m in batch]
            for offset, member in enumerate(batch):
                item = graph.call_function(operator.getitem, (grouped, offset))
                item.meta["val"] = member.node.meta["val"]
                replacements.append(item)
    return replacements


@register_custom_pass(PassType.POST, ignore_inference_check=True)
def grouped_matmul_fusion_pass(
    graph: torch.fx.Graph,
    *,
    min_groups: int = 8,
    max_groups_per_call: int = 32,
    max_rows: int = 4096,
) -> None:
    """Batch the independent small GEMMs feeding one cat into npu_grouped_matmul.

    min_groups keeps wide GEMMs out: a cat over few branches tends to be the wide kind
    (QKV projections and friends), where the grouped kernel measured 12% slower than
    separate matmuls. max_groups_per_call splits large groups, since past 32 groups the
    op takes a much more expensive host path, measured 2.18 us per group jumping to
    6.90 us. max_rows is a secondary guard against GEMMs that already fill the cube; it
    only applies when the row count is static, which the batch dim usually is not, so
    min_groups carries the decision in practice.
    """
    grouped_op = _resolve_npu_grouped_matmul()
    if grouped_op is None:
        return

    changed = False
    for cat in list(graph.nodes):
        is_cat, dim = check_cat_op(cat)
        if not is_cat or not cat.args:
            continue
        inputs = cat.args[0]
        if not isinstance(inputs, (list, tuple)):
            continue
        if len(inputs) < min_groups:
            continue
        cat_shape = get_node_shape(cat, allow_symbolic=True)
        if cat_shape is None or len(cat_shape) != 2:
            continue
        # Feature-dim concat only: grouped outputs stay [M, N], which axis 0 would not match.
        if normalize_dim(dim, 2) != 1:
            continue

        for members in _gmm_collect_buckets(cat, inputs, max_rows):
            if len(members) < min_groups:
                continue
            replacements = _gmm_build_calls(
                graph, cat, members, grouped_op, max_groups_per_call
            )
            for member, replacement in zip(members, replacements):
                member.node.replace_all_uses_with(replacement)
                graph.erase_node(member.node)
            changed = True
            log.debug(
                "[inductor_fx] grouped_matmul_fusion_pass folded %d matmuls into "
                "%d npu_grouped_matmul call(s) before %s",
                len(members),
                math.ceil(len(members) / _gmm_plan_batch_size(len(members), max_groups_per_call)),
                cat,
            )

    eliminate_dead_code(graph, changed, grouped_matmul_fusion_pass.__name__)


def _is_2d_permute(node: torch.fx.Node) -> bool:
    dims = node.args[1] if len(node.args) == 2 else None
    return (
        node.op == "call_function"
        and node.target == torch.ops.aten.permute.default
        and isinstance(dims, (list, tuple))
        and tuple(dims) == (1, 0)
    )


def _transpose_2d_for_grad_mm(
    graph: torch.fx.Graph,
    node: torch.fx.Node,
    fake_val: torch.Tensor,
    insert_before: torch.fx.Node,
) -> torch.fx.Node:
    # Cancel an existing 2-D transpose instead of leaving a redundant pair of views.
    if _is_2d_permute(node) and isinstance(node.args[0], torch.fx.Node):
        return node.args[0]

    with graph.inserting_before(insert_before):
        transposed = graph.call_function(
            torch.ops.aten.permute.default,
            args=(node, [1, 0]),
        )
    transposed.meta.update(node.meta)
    transposed.meta["val"] = fake_val
    return transposed


@register_custom_pass(PassType.POST, ignore_inference_check=True)
def grad_matmul_transpose_opt_pass(graph: torch.fx.Graph) -> None:
    """Produce square parameter gradients directly in contiguous layout.

    Rewrite a direct backward output ``permute(mm(lhs, rhs), [1, 0])`` to
    ``mm(rhs.T, lhs.T)``. Restricting the first version to square outputs keeps
    M/N/K unchanged and limits the performance risk from changing GEMM operands.
    """
    output_nodes = [node for node in graph.nodes if node.op == "output"]
    if len(output_nodes) != 1:
        return
    output_node = output_nodes[0]

    # This metadata is installed by compile_fx_backward. Its presence both identifies
    # a backward graph and lets this pass relax only the matched output stride contract.
    user_visible_idxs = output_node.meta.get("user_visible_output_idxs")
    original_strides = output_node.meta.get("original_output_strides")
    if not isinstance(user_visible_idxs, (list, tuple)) or not isinstance(original_strides, list):
        return

    output_args = output_node.args[0]
    if isinstance(output_args, torch.fx.Node):
        output_args = (output_args,)
    if not isinstance(output_args, (list, tuple)) or len(original_strides) != len(output_args):
        return

    fake_mode = get_fake_mode(graph)
    if fake_mode is None:
        return

    output_positions = {}
    for idx, node in enumerate(output_args):
        if idx in user_visible_idxs and isinstance(node, torch.fx.Node):
            output_positions.setdefault(node, []).append(idx)

    changed = False
    supported_dtypes = (torch.float16, torch.bfloat16, torch.float32)
    for permute_node, positions in output_positions.items():
        if not _is_2d_permute(permute_node):
            continue
        if len(permute_node.users) != 1 or output_node not in permute_node.users:
            continue

        mm_node = permute_node.args[0]
        if (
            not isinstance(mm_node, torch.fx.Node)
            or mm_node.op != "call_function"
            or mm_node.target != torch.ops.aten.mm.default
            or len(mm_node.args) < 2
            or len(mm_node.users) != 1
        ):
            continue
        lhs, rhs = mm_node.args[:2]
        if not isinstance(lhs, torch.fx.Node) or not isinstance(rhs, torch.fx.Node):
            continue
        if not _is_2d_permute(lhs) or not isinstance(lhs.args[0], torch.fx.Node):
            continue

        lhs_val = lhs.meta.get("val")
        rhs_val = rhs.meta.get("val")
        result_val = permute_node.meta.get("val")
        lhs_base_val = lhs.args[0].meta.get("val")
        if not all(isinstance(val, torch.Tensor) and val.ndim == 2 for val in (lhs_val, rhs_val, result_val)):
            continue
        if not isinstance(lhs_base_val, torch.Tensor) or lhs_base_val.ndim != 2:
            continue
        if any(val.device.type != "npu" for val in (lhs_val, rhs_val, result_val)):
            continue
        if result_val.dtype not in supported_dtypes:
            continue
        if not statically_known_eq(result_val.shape[0], result_val.shape[1]):
            continue
        if not lhs_base_val.is_contiguous() or not rhs_val.is_contiguous() or result_val.is_contiguous():
            continue

        try:
            with fake_mode:
                rhs_t_val = rhs_val.permute(1, 0)
                lhs_t_val = lhs_val.permute(1, 0)
                new_result_val = torch.ops.aten.mm.default(rhs_t_val, lhs_t_val)
        except Exception:
            continue

        rhs_t = _transpose_2d_for_grad_mm(graph, rhs, rhs_t_val, mm_node)
        lhs_t = _transpose_2d_for_grad_mm(graph, lhs, lhs_t_val, mm_node)
        with graph.inserting_before(mm_node):
            new_mm = graph.call_function(
                torch.ops.aten.mm.default,
                args=(rhs_t, lhs_t),
            )
        new_mm.meta.update(permute_node.meta)
        new_mm.meta["val"] = new_result_val

        permute_node.replace_all_uses_with(new_mm)
        for idx in positions:
            original_strides[idx] = new_result_val.stride()
        graph.erase_node(permute_node)
        graph.erase_node(mm_node)
        changed = True

    eliminate_dead_code(graph, changed, grad_matmul_transpose_opt_pass.__name__)


def eliminate_dead_code(graph, changed, fn_name, POST=True):
    """Shared epilogue for all passes: if anything changed, run lint and DCE as needed and log it."""
    if changed:
        if POST:
            graph.lint()
            graph.eliminate_dead_code()
        log.info("[inductor_fx] %s works", fn_name)


def _singleton_index_arguments(node):
    """Parse the two supported overloads without inspecting index data."""
    if node.op != "call_function":
        return None
    if node.target == torch.ops.aten.index.Tensor:
        names = ("self", "indices")
    elif node.target == torch.ops.aten.index_select.default:
        names = ("self", "dim", "index")
    else:
        return None
    if len(node.args) > len(names) or any(k not in names for k in node.kwargs):
        return None
    arguments = dict(zip(names, node.args))
    if any(k in arguments for k in node.kwargs):
        return None
    arguments.update(node.kwargs)
    if any(k not in arguments for k in names):
        return None
    source = arguments["self"]
    if node.target == torch.ops.aten.index.Tensor:
        indices = arguments["indices"]
        if not isinstance(indices, (list, tuple)):
            return None
        indexed = [(dim, index) for dim, index in enumerate(indices) if index is not None]
        if len(indexed) != 1:
            return None
        dim, index = indexed[0]
        source_val = source.meta.get("val") if isinstance(source, torch.fx.Node) else None
        if not isinstance(source_val, torch.Tensor) or len(indices) > source_val.ndim:
            return None
    else:
        dim, index = arguments["dim"], arguments["index"]
    if not isinstance(source, torch.fx.Node) or not isinstance(index, torch.fx.Node):
        return None
    if type(dim) is not int:
        return None
    return source, index, dim


def _singleton_index_meta_key(value):
    """Require concrete layout metadata; never specialize a symbolic example."""
    if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
        return None
    if value.is_quantized:
        return None
    shape, strides, offset = tuple(value.shape), tuple(value.stride()), value.storage_offset()
    if not all(type(d) is int for d in (*shape, *strides, offset)):
        return None
    return shape, strides, offset, value.dtype, value.device, value.layout


def _singleton_index_eligible(node, arguments, fake_mode):
    source, index, dim = arguments
    source_val, index_val, result_val = (n.meta.get("val") for n in (source, index, node))
    if any(not isinstance(v, torch.Tensor) for v in (source_val, index_val, result_val)):
        return None
    if any(getattr(v, "fake_mode", None) is not fake_mode for v in (source_val, index_val, result_val)):
        return None
    source_key, result_key = _singleton_index_meta_key(source_val), _singleton_index_meta_key(result_val)
    if source_key is None or result_key is None or source_val.ndim < 1:
        return None
    if source_val.device.type != "npu" or result_val.device != source_val.device:
        return None
    if not -source_val.ndim <= dim < source_val.ndim:
        return None
    dim %= source_val.ndim
    if index_val.ndim != 1 or index_val.dtype not in (torch.int32, torch.int64):
        return None
    if not all(type(d) is int for d in index_val.shape) or index_val.shape[0] <= 0:
        return None
    if not is_statically_one(source_val.shape[dim]):
        return None
    out_shape = list(source_val.shape)
    out_shape[dim] = index_val.shape[0]
    if math.prod(out_shape) <= 0 or tuple(out_shape) != tuple(result_val.shape):
        return None
    if source_val.dtype != result_val.dtype:
        return None
    return source, index, dim, source_val, result_val, out_shape


def _singleton_index_clone_user(node, positions, nodes):
    """Reuse a clone only when copying cannot cross any write/unknown effect."""
    if len(node.users) != 1:
        return None
    user = next(iter(node.users))
    if user.op != "call_function" or user.target != torch.ops.aten.clone.default:
        return None
    if user.args != (node,) or any(k != "memory_format" for k in user.kwargs):
        return None
    start, stop = positions[node], positions[user]
    if stop <= start:
        return None
    for between in nodes[start + 1:stop]:
        if between.op == "get_attr":
            continue
        if between.op != "call_function":
            return None
        schema = getattr(between.target, "_schema", None)
        if schema is None or schema.is_mutable or between.is_impure():
            return None
    return user


def _singleton_index_candidate(node, eligible, fake_mode, clone_user):
    source, index, dim, source_val, result_val, out_shape = eligible
    try:
        with fake_mode:
            expanded_val = torch.ops.aten.expand.default(source_val, out_shape)
    except Exception:
        return None
    if clone_user is not None:
        try:
            with fake_mode:
                copied_val = torch.ops.aten.clone.default(expanded_val, **clone_user.kwargs)
            expected = _singleton_index_meta_key(clone_user.meta.get("val"))
            if expected is not None and _singleton_index_meta_key(copied_val) == expected:
                return expanded_val, copied_val, clone_user, None
        except Exception:
            pass
    # Native NPU advanced indexing materializes a standard-contiguous result,
    # while FakeTensor currently preserves some non-contiguous source strides.
    # Only the explicit-clone path above has a trustworthy boundary there.
    if node.target == torch.ops.aten.index.Tensor and not source_val.is_contiguous():
        return None
    memory_format = (torch.contiguous_format if node.target == torch.ops.aten.index_select.default
                     else torch.preserve_format)
    try:
        with fake_mode:
            copied_val = torch.ops.aten.clone.default(expanded_val, memory_format=memory_format)
    except Exception:
        return None
    if _singleton_index_meta_key(copied_val) != _singleton_index_meta_key(result_val):
        return None
    return expanded_val, copied_val, None, memory_format


def _singleton_index_source_meta(node, value):
    """Carry provenance, but compute tensor/layout/storage metadata afresh."""
    keys = ("stack_trace", "source_fn_stack", "nn_module_stack", "from_node")
    metadata = {key: node.meta[key] for key in keys if key in node.meta}
    metadata["val"] = value
    return metadata


@register_custom_pass(PassType.POST)
def singleton_index_broadcast_pass(graph: torch.fx.Graph) -> None:
    """Broadcast integer indexing on an axis of size one without reading indices.

    Bounds-error semantics are intentionally waived for matched nodes. The
    replacement depends only on static index shape and preserves value, layout
    and independent storage for valid inputs. This pass is inference-only.
    """
    if hasattr(graph, "graph"):
        graph = graph.graph
    fake_mode = get_fake_mode(graph)
    if fake_mode is None:
        return
    from torch._dynamo.utils import counters

    nodes = list(graph.nodes)
    positions = {node: position for position, node in enumerate(nodes)}
    changed = False
    for node in nodes:
        arguments = _singleton_index_arguments(node)
        if arguments is None:
            continue
        eligible = _singleton_index_eligible(node, arguments, fake_mode)
        if eligible is None:
            log.debug("singleton_index_broadcast: skip unsupported metadata on %s", node.name)
            continue
        clone_user = _singleton_index_clone_user(node, positions, nodes)
        candidate = _singleton_index_candidate(node, eligible, fake_mode, clone_user)
        if candidate is None:
            log.debug("singleton_index_broadcast: skip incompatible layout on %s", node.name)
            continue
        source, index, dim, source_val, result_val, out_shape = eligible
        expanded_val, copied_val, reused_clone, memory_format = candidate
        with graph.inserting_before(node):
            expanded = graph.call_function(torch.ops.aten.expand.default, (source, out_shape))
            expanded.meta = _singleton_index_source_meta(node, expanded_val)
            if reused_clone is None:
                replacement = graph.call_function(torch.ops.aten.clone.default, (expanded,),
                                                  {"memory_format": memory_format})
                replacement.meta = _singleton_index_source_meta(node, copied_val)
            else:
                replacement = expanded
        if reused_clone is not None:
            reused_clone.meta["val"] = copied_val
        node.replace_all_uses_with(replacement)
        graph.erase_node(node)
        changed = True
        kind = "index_select" if node.target == torch.ops.aten.index_select.default else "index"
        counters["inductor"]["npu_singleton_index_broadcast"] += 1
        counters["inductor"]["npu_singleton_index_broadcast_" + kind] += 1
        if reused_clone is not None:
            counters["inductor"]["npu_singleton_index_broadcast_reuse_clone"] += 1
        log.debug("singleton_index_broadcast: %s axis=%s shape=%s reuse_clone=%s",
                  node.name, dim, out_shape, reused_clone is not None)
    eliminate_dead_code(graph, changed, singleton_index_broadcast_pass.__name__)
    if changed:
        graph.lint()


_REPEAT_INDEX_FLOATS = (torch.float16, torch.bfloat16, torch.float32)


def _repeat_index_tensor(node, fake_mode=None):
    if not isinstance(node, torch.fx.Node):
        return None
    value = get_node_meta(node)
    if not isinstance(value, FakeTensor) or value.layout != torch.strided:
        return None
    if fake_mode is not None and value.fake_mode is not fake_mode:
        return None
    if has_free_symbols(value.shape) or has_free_symbols(value.stride()):
        return None
    return value


def _repeat_index_rows(ids, min_expansion):
    if len(ids.args) != 1 or ids.kwargs.get("output_size") is None:
        return None
    indices = _repeat_index_tensor(ids)
    if indices is None or indices.ndim != 1 or indices.device.type != "npu":
        return None
    counts = _repeat_index_tensor(ids.args[0], indices.fake_mode)
    if counts is None or counts.ndim != 1 or counts.device != indices.device:
        return None
    if counts.dtype not in (torch.int32, torch.int64) or not counts.numel():
        return None
    if indices.numel() < min_expansion * counts.numel():
        log.debug("[inductor_fx] repeat_index_pass skip %s: insufficient expansion", ids.name)
        return None
    return counts.numel()


def _repeat_index_source(node, ids, rows):
    """Match a single-use table[ids] with one source row per repeat count."""
    if not check_op(node, torch.ops.aten.index.Tensor) or not is_single_user(node):
        return None
    arguments = _singleton_index_arguments(node)
    if arguments is None:
        return None
    table, index, dim = arguments
    if index is not ids or dim != 0:
        return None
    indices = get_node_meta(ids)
    value = _repeat_index_tensor(table, indices.fake_mode)
    if value is None or value.device != indices.device or value.ndim == 0:
        return None
    if value.shape[0] != rows or value.dtype not in _REPEAT_INDEX_FLOATS:
        return None
    return table


def _repeat_index_operand(arg, current, ids, rows):
    """A second operand must use the same row mapping or broadcast across rows."""
    if not isinstance(arg, torch.fx.Node):
        return arg if type(arg) in (int, float) else None
    value = _repeat_index_tensor(arg, current.fake_mode)
    if value is None or value.device != current.device or value.dtype not in _REPEAT_INDEX_FLOATS:
        return None
    if value.ndim < current.ndim or (value.ndim == current.ndim and value.shape[0] == 1):
        return arg
    if value.ndim != current.ndim:
        return None
    if check_op(arg, torch.ops.aten.expand.default) and arg.args and value.shape == current.shape:
        base = _repeat_index_tensor(arg.args[0], current.fake_mode)
        # Removing an expand of a scalar changes tensor-tensor promotion to
        # scalar promotion. A later cast may hide the intermediate precision loss.
        if base is None or base.ndim == 0:
            return None
        if base.ndim < current.ndim or base.shape[0] == 1:
            return arg.args[0]
    return _repeat_index_source(arg, ids, rows)


def _match_repeat_index_chain(index, ids, rows):
    """Collect a row-wise prefix and the inputs to substitute on the small table."""
    source = _repeat_index_source(index, ids, rows)
    if source is None:
        return None
    before = _repeat_index_tensor(index, get_node_meta(ids).fake_mode)
    if before is None:
        return None
    inputs = {index: source}
    steps = []
    current = index
    while is_single_user(current):
        user = next(iter(current.users))
        if len(user.args) != 2 or any(type(v) not in (int, float) for v in user.kwargs.values()):
            break
        after = _repeat_index_tensor(user, before.fake_mode)
        if after is None or after.ndim != before.ndim or after.dtype not in _REPEAT_INDEX_FLOATS:
            break

        lhs, rhs = user.args
        if check_op(user, torch.ops.prims.convert_element_type.default):
            if lhs is not current or not isinstance(rhs, torch.dtype) or rhs == before.dtype:
                break
        elif check_op(user, torch.ops.aten.permute.default):
            if (lhs is not current or not isinstance(rhs, (list, tuple)) or not rhs
                    or any(type(dim) is not int for dim in rhs) or rhs[0] != 0):
                break
        elif check_add_op(user) or check_sub_op(user) or check_mul_op(user):
            if lhs is not current and rhs is not current:
                break
            other = rhs if lhs is current else lhs
            operand = other if other is current else _repeat_index_operand(other, before, ids, rows)
            if operand is None:
                break
            # Explicitly retain broadcast tensors. node_copy requires a mapping
            # for every FX input, including an operand used on both sides.
            if isinstance(other, torch.fx.Node) and other is not current:
                inputs[other] = operand
        else:
            break
        steps.append(user)
        current, before = user, after

    # A trailing view saves no work and must keep aliasing its input.
    while steps and check_op(steps[-1], torch.ops.aten.permute.default):
        steps.pop()
    if not steps or not steps[-1].users:
        return None

    # Check delayed reads without caching mutation region IDs on the original
    # nodes. Include method writes, out= arguments and Triton wrappers.
    first = min(node for node, replacement in inputs.items() if node is not replacement)
    cursor = first.next
    while cursor is not steps[-1]:
        if cursor.op == "root" or _fmm_is_mutation_node(cursor) or is_mutation_op(cursor):
            log.debug("[inductor_fx] repeat_index_pass skip %s: intervening write", index.name)
            return None
        cursor = cursor.next
    return steps, inputs


def _repeat_index_row_order(value):
    """A dim-0 gather can reproduce only dense layouts with consecutive rows."""
    strides = value.stride()
    order = [0, *sorted(range(1, value.ndim), key=strides.__getitem__, reverse=True)]
    sizes = [value.size(dim) for dim in order]
    if not check_contiguous_sizes_strides(sizes, [strides[dim] for dim in order]):
        return None
    return order


def _validate_repeat_index(steps, inputs, created, value, rows):
    """Verify every small result before replacing any use of the original chain."""
    for node in created:
        if not refresh_fake_meta(node, value.fake_mode):
            return False
    for original in steps:
        old = get_node_meta(original)
        new = get_node_meta(inputs[original])
        if new.dtype != old.dtype or new.device != old.device or new.shape != (rows, *old.shape[1:]):
            return False
        inputs[original].meta = _singleton_index_source_meta(original, new)
    expected = _singleton_index_meta_key(value)
    return expected is not None and _singleton_index_meta_key(get_node_meta(created[-1])) == expected


def _build_repeat_index(graph, ids, steps, inputs, order, rows):
    end = steps[-1]
    value = get_node_meta(end)
    created = []

    def emit(target, args):
        node = graph.call_function(target, args=args)
        created.append(node)
        return node

    with graph.inserting_before(end):
        for node in steps:
            inputs[node] = graph.node_copy(node, inputs.__getitem__)
            created.append(inputs[node])

        # Materialize the small table in physical row order, then restore the
        # original logical shape and strides with a view of the gathered rows.
        table = inputs[end]
        if order != list(range(value.ndim)):
            table = emit(torch.ops.aten.permute.default, (table, order))
        table = emit(torch.ops.aten.contiguous.default, (table,))
        result = emit(torch.ops.aten.index.Tensor, (table, [ids]))
        if value.stride() != make_contiguous_strides_for(value.shape):
            result = emit(
                torch.ops.aten.as_strided.default, (result, list(value.shape), list(value.stride()))
            )

    if not _validate_repeat_index(steps, inputs, created, value, rows):
        log.debug("[inductor_fx] repeat_index_pass skip %s: incompatible metadata", end.name)
        for node in reversed(created):
            graph.erase_node(node)
        return None
    result.meta = _singleton_index_source_meta(end, get_node_meta(result))
    return result


# Run after the level-1 index rewrites, including index_reshape_index_pass.
@register_custom_pass(PassType.POST, FxPassLevel.LEVEL2)
def repeat_index_pass(
    graph: torch.fx.Graph,
    *,
    # Ascend950 broadcast-mul measurements showed a gain at 32 MiB and 16x reuse.
    min_output_bytes: int = 32 * 1024**2,
    # At 16x expansion the final small table is at most 1/16 of its output size.
    min_expansion: int = 16,
) -> None:
    """Compute row-wise operations once per source row before repeat-index expansion.

    For ids = repeat_interleave(counts), rewrite f(x[ids], w) as f(x, w)[ids]
    when w broadcasts across rows. A second table y[ids] can likewise become y.
    Only hoist static, single-use chains from contiguous tables. Stop at
    the first operation that mixes rows. Leave rejected candidates untouched.
    """
    changed = False
    for ids in graph.find_nodes(op="call_function", target=torch.ops.aten.repeat_interleave.Tensor):
        rows = _repeat_index_rows(ids, min_expansion)
        if rows is None:
            continue
        for index in list(ids.users):
            match = _match_repeat_index_chain(index, ids, rows)
            if match is None:
                continue
            steps, inputs = match
            if any(not get_node_meta(table).is_contiguous() for node, table in inputs.items()
                   if check_op(node, torch.ops.aten.index.Tensor) and table is not node):
                log.debug("[inductor_fx] repeat_index_pass skip %s: non-contiguous table", index.name)
                continue
            end = steps[-1]
            value = get_node_meta(end)
            if value.nbytes < min_output_bytes:
                log.debug("[inductor_fx] repeat_index_pass skip %s: small output (%d bytes)", index.name, value.nbytes)
                continue
            order = _repeat_index_row_order(value)
            if order is None:
                log.debug("[inductor_fx] repeat_index_pass skip %s: incompatible row layout", end.name)
                continue
            result = _build_repeat_index(graph, ids, steps, inputs, order, rows)
            if result is None:
                continue
            end.replace_all_uses_with(result)
            counters["inductor"]["npu_repeat_index"] += 1
            changed = True
            log.debug(
                "[inductor_fx] repeat_index_pass moved %d ops before %s, rows=%d -> %d",
                len(steps), index.name, rows, value.size(0),
            )

    eliminate_dead_code(graph, changed, repeat_index_pass.__name__)
