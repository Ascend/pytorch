import os
import sys
import operator
from typing import Optional
from functools import wraps, reduce, lru_cache
from typing import Callable, Optional
import torch
from torch import Tensor
from torch._ops import OpOverload, OpOverloadPacket
from torch._subclasses import fake_tensor as _subclasses_fake_tensor
from torch._C import DispatchKey
from torch._refs import div as refs_div, _broadcast_shapes
from torch._inductor import decomposition as inductor_decompo
from torch._prims_common import corresponding_real_dtype, corresponding_complex_dtype
from torch._prims_common.wrappers import out_wrapper
from torch._decomp import decomposition_table, decompositions_for_rng, get_decompositions
from torch._dynamo.symbolic_convert import break_graph_if_unsupported, InstructionTranslatorBase, stack_op
from torch._dynamo.exc import Unsupported
from torch._dynamo.variables.lists import TupleVariable
from torch._dynamo.variables.nn_module import NNModuleVariable
from torch._decomp import meta_table
from torch._meta_registrations import device_hint
import torch_npu

aten = torch.ops.aten
npu = torch.ops.npu

META_BLACKLIST = {
    "aten::empty_strided",  # causing infinite recursion, test_meta.py
    "aten::clone",  # causing infinite recursion
    "aten::copy_",  # Exception not raised, test_torch.py -k test_storage_meta_errors_cpu_int64  # noqa: B950
    "aten::constant_pad_nd",  # requires_grad mismatch, test_ops.py -k test_fake_crossref_backward_amp_istft_cuda_float32  # noqa: B950
    "aten::rot90",  # requires_grad mismatch! test_ops.py -k test_fake_crossref_backward_amp_rot90_cuda_float32  # noqa: B950
    "aten::as_strided_scatter",  # requires_grad mismatch, test_ops.py -k test_fake_crossref_backward_no_amp_as_strided_scatter_cuda_float32  # noqa: B950
}

INDUCTOR_DECOMP_OVERRIDE_OPS = {
    "aten::_to_copy",
}


def run_once(f):
    """Runs a function (successfully) only once.
    The running can be reset by setting the `has_run` attribute to False
    """
    @wraps(f)
    def wrapper(*args, **kwargs):
        if not wrapper.has_run:
            result = f(*args, **kwargs)
            wrapper.has_run = True
            return result
        return None
    wrapper.has_run = False
    return wrapper


npu_meta_table = {}
break_fn_table = {}
avoid_make_fallback_table = []
inductor_decomp_table = []


def _add_op_to_meta_table(op, fn, avoid_fallback_flag=False, inductor_decomp=False):
    overloads = []
    if isinstance(op, OpOverload):
        overloads.append(op)
    else:
        if not isinstance(op, OpOverloadPacket):
            raise AssertionError("op must be instance of OpOverloadPacket.")
        for ol in op.overloads():
            overloads.append(getattr(op, ol))

    for op_overload in overloads:
        if op_overload in npu_meta_table:
            raise RuntimeError(f"duplicate registrations for npu_meta_table {op_overload}")
        npu_meta_table[op_overload] = fn
        if avoid_fallback_flag:
            avoid_make_fallback_table.append(op_overload)
        if inductor_decomp:
            inductor_decomp_table.append(op_overload)


def patch_torch_inductor_decompositions():
    '''
    TorchInductor traces compiled backward with its own decomposition table.
    Only patch ops that explicitly opted in via inductor_decomp=True so we
    don't accidentally overwrite unrelated inductor decompositions.
    '''
    import torch._inductor.decomposition as inductor_decomposition

    for op_overload in inductor_decomp_table:
        if op_overload in npu_meta_table:
            inductor_decomposition.decompositions[op_overload] = npu_meta_table[op_overload]


def patch_torch_decomp_decompositions():
    '''
    Because source torch_decomp_decompositions only enable the decompositions in
    torch/_decomp/decompositions.py. Patch it to make decompositions in this file work.
    '''
    src_func = _subclasses_fake_tensor.torch_decomp_decompositions

    @lru_cache(None)
    def torch_decomp_decompositions_new(func):
        if func in npu_meta_table.keys():
            return True
        return src_func(func)
    _subclasses_fake_tensor.torch_decomp_decompositions = torch_decomp_decompositions_new


def register_meta_npu(op, avoid_fallback_flag=False, inductor_decomp=False):
    def meta_decorator(fn: Callable):
        ops = op if isinstance(op, list) else [op]
        for single_op in ops:
            _add_op_to_meta_table(single_op, fn, avoid_fallback_flag, inductor_decomp)
        return fn

    return meta_decorator


@run_once
def npu_patch_meta():
    '''
    Torch official register decompostions and meta func for some aten ops,
    which will raise conflict when npu outputs' dtype and shape are different
    from native impl. Delete decompositions and meta func of these ops and add
    npu decompositions and meta func.
    '''
    for op_overload, fn in npu_meta_table.items():
        if not isinstance(op_overload, OpOverload):
            raise AssertionError("op_overload must be instance of OpOverload.")
        op_name = op_overload.name()
        if op_overload not in avoid_make_fallback_table:
            if op_name in INDUCTOR_DECOMP_OVERRIDE_OPS:
                inductor_decompo.decompositions[op_overload] = fn
            decomposition_table[op_overload] = fn
        op_overload.py_kernels.pop(DispatchKey.Meta, None)
        op_overload.py_impl(DispatchKey.Meta)(fn)

        _meta_library = torch.library.Library("aten", "IMPL", "Meta")
        op_name = op_overload.name()
        if op_name not in META_BLACKLIST:
            meta_table[op_overload] = fn
            key = _meta_library.ns + "/" + op_name.split("::")[-1] + "/" + _meta_library.dispatch_key
            if key in torch.library._impls:
                torch.library._impls.remove(key)
                _meta_library.impl(op_overload, fn)

    inductor_decompo.fast_random_decomps.cache_clear()
    patch_torch_decomp_decompositions()
    patch_torch_inductor_decompositions()


@register_meta_npu(aten.expm1.default, avoid_fallback_flag=True)
def meta_expm1(self):
    if device_hint(self) == "npu" and not self.dtype.is_complex:
        # Match the functional op-plugin allocator: contiguous output,
        # preserving floating dtypes and promoting integral/bool to float32.
        dtype = self.dtype if self.dtype.is_floating_point else torch.float32
        return torch.empty(self.shape, dtype=dtype, device=self.device)

    from torch._refs import expm1

    return expm1(self)


@register_meta_npu(
    [
        aten.sort.default,
        aten.sort.stable,
        aten.sort.values,
        aten.sort.values_stable,
    ]
    , avoid_fallback_flag=True
)
def meta_sort(self, stable=None, dim=-1, descending=False, values=None, indices=None):
    if device_hint(self) == "npu":
        v = torch.empty(self.shape, dtype=self.dtype, device=self.device)
        i = torch.empty(self.shape, dtype=torch.int64, device=self.device)

        return v, i
    else:
        from torch._meta_registrations import meta_sort
        return meta_sort(self, stable=stable, dim=dim, descending=descending, values=values, indices=indices)

@register_meta_npu(aten.linalg_solve_triangular.default, avoid_fallback_flag=True)
def meta_linalg_solve_triangular(
    A: Tensor, B: Tensor, *, upper: bool, left: bool = True, unitriangular: bool = False
):
    from torch._meta_registrations import linalg_solve_triangular_meta

    result = linalg_solve_triangular_meta(
        A, B, upper=upper, left=left, unitriangular=unitriangular
    )
    if device_hint(A) == "npu":
        from torch._prims_common import make_contiguous_strides_for

        # NPU solves left-sided systems in row-major order. Right-sided
        # systems are implemented by transposing the solution, so their
        # last two dimensions are column-major.
        return torch.empty_strided(
            result.shape,
            make_contiguous_strides_for(result.shape, row_major=left),
            dtype=result.dtype,
            device=result.device,
        )
    return result

@register_meta_npu(aten.index_put.default)
def meta_index_put_patch(self, indices, values, accumulate=False):
    return self.new_empty(self.shape)


@register_meta_npu(aten.native_dropout, inductor_decomp=True)
@out_wrapper("out0", "out1")
def meta_native_dropout_patch(tensor_input: Tensor, p: float, train: Optional[bool]):
    if torch._inductor.config.fallback_random:
        if train and p != 0:
            if tensor_input.is_meta:
                numel = reduce(operator.mul, tensor_input.shape)
                numel = (numel + 128 - 1) // 128 * 128
                numel = numel // 8
                return (
                    torch.empty_like(tensor_input),
                    torch.empty(numel, dtype=torch.uint8, device=tensor_input.device),
                )
            return torch.ops.npu._npu_dropout(tensor_input, p)
        return (tensor_input, torch.ones_like(tensor_input, dtype=torch.bool))
    else:
        from torch._decomp.decompositions import native_dropout
        return native_dropout(tensor_input, p, train)


@register_meta_npu(aten.native_dropout_backward, inductor_decomp=True)
@out_wrapper()
def meta_native_dropout_backward_patch(grad_output: Tensor, mask: Tensor, scale: float):
    if torch._inductor.config.fallback_random:
        if grad_output.is_meta:
            return torch.empty_like(grad_output)
        p = 1 if scale == 0 else (1 - 1 / scale)
        return torch.ops.npu.npu_dropout_backward(grad_output, mask, p)
    else:
        from torch._decomp.decompositions import native_dropout_backward
        return native_dropout_backward(grad_output, mask, scale)
