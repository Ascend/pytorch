import operator
from collections.abc import Callable
from functools import lru_cache, reduce, wraps

import torch
import torch_npu  # noqa: F401
from torch import Tensor
from torch._C import DispatchKey
from torch._decomp import decomposition_table, meta_table
from torch._inductor import decomposition as inductor_decompo
from torch._meta_registrations import device_hint, upsample_common_check
from torch._ops import OpOverload, OpOverloadPacket
from torch._prims_common import make_contiguous_strides_for, suggest_memory_format
from torch._prims_common.wrappers import out_wrapper
from torch._subclasses import fake_tensor as _subclasses_fake_tensor
from torch.fx.experimental.symbolic_shapes import statically_known_true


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
            raise RuntimeError(
                f"duplicate registrations for npu_meta_table {op_overload}"
            )
        npu_meta_table[op_overload] = fn
        if avoid_fallback_flag:
            avoid_make_fallback_table.append(op_overload)
        if inductor_decomp:
            inductor_decomp_table.append(op_overload)


def patch_torch_inductor_decompositions():
    """
    TorchInductor traces compiled backward with its own decomposition table.
    Only patch ops that explicitly opted in via inductor_decomp=True so we
    don't accidentally overwrite unrelated inductor decompositions.
    """
    import torch._inductor.decomposition as inductor_decomposition

    for op_overload in inductor_decomp_table:
        if op_overload in npu_meta_table:
            inductor_decomposition.decompositions[op_overload] = npu_meta_table[
                op_overload
            ]


def patch_torch_decomp_decompositions():
    """
    Because source torch_decomp_decompositions only enable the decompositions in
    torch/_decomp/decompositions.py. Patch it to make decompositions in this file work.
    """
    src_func = _subclasses_fake_tensor.torch_decomp_decompositions

    @lru_cache(None)
    def torch_decomp_decompositions_new(func):
        if func in npu_meta_table:
            return True
        return src_func(func)

    _subclasses_fake_tensor.torch_decomp_decompositions = (
        torch_decomp_decompositions_new
    )


def register_meta_npu(op, avoid_fallback_flag=False, inductor_decomp=False):
    def meta_decorator(fn: Callable):
        ops = op if isinstance(op, list) else [op]
        for single_op in ops:
            _add_op_to_meta_table(single_op, fn, avoid_fallback_flag, inductor_decomp)
        return fn

    return meta_decorator


_npu_meta_library = None


@run_once
def npu_patch_meta():
    """
    Torch official register decompostions and meta func for some aten ops,
    which will raise conflict when npu outputs' dtype and shape are different
    from native impl. Delete decompositions and meta func of these ops and add
    npu decompositions and meta func.
    """
    global _npu_meta_library
    if _npu_meta_library is None:
        _npu_meta_library = torch.library.Library("aten", "IMPL", "Meta")
    for op_overload, fn in npu_meta_table.items():
        if not isinstance(op_overload, OpOverload):
            raise AssertionError("op_overload must be instance of OpOverload.")
        op_name = op_overload.name()
        if op_overload not in avoid_make_fallback_table:
            decomposition_table[op_overload] = fn
        op_overload.py_kernels.pop(DispatchKey.Meta, None)
        op_overload.py_impl(DispatchKey.Meta)(fn)

        if op_name not in META_BLACKLIST:
            meta_table[op_overload] = fn
            if op_name.startswith("aten::"):
                key = (
                    _npu_meta_library.ns
                    + "/"
                    + op_name.split("::")[-1]
                    + "/"
                    + _npu_meta_library.dispatch_key
                )
                if key in torch.library._impls:
                    torch.library._impls.remove(key)
                _npu_meta_library.impl(op_overload, fn)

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
    aten.max_pool2d_with_indices_backward.default,
    avoid_fallback_flag=True,
)
def meta_max_pool2d_with_indices_backward_patch(
    grad_output: Tensor,
    self: Tensor,
    kernel_size,
    stride,
    padding,
    dilation,
    ceil_mode: bool,
    indices: Tensor,
):
    if device_hint(self) == "npu":
        # NPU (aclnn) max_pool2d backward returns a contiguous (NCHW) grad_input
        # matching self's shape. The upstream ATen meta kernel declares a
        # channels-last (NHWC) stride for NCHW inputs, which mismatches the
        # device allocation and trips Inductor's assert_size_stride on NPU.
        return torch.empty(
            self.shape,
            dtype=self.dtype,
            device=self.device,
        )

    from torch._meta_registrations import (
        meta_max_pool2d_with_indices_backward as _upstream,
    )
    return _upstream(
        grad_output, self, kernel_size, stride, padding, dilation, ceil_mode, indices
    )

@register_meta_npu(
    aten.max_pool2d_with_indices.default,
    avoid_fallback_flag=True,
)
def meta_max_pool2d_with_indices_patch(
    self: Tensor,
    kernel_size,
    stride=(),
    padding=(0,),
    dilation=(1,),
    ceil_mode: bool = False,
):
    from torch._meta_registrations import (
        meta_max_pool2d_with_indices as _upstream,
    )

    if device_hint(self) == "npu":
        # Use the upstream meta only to compute shape (it correctly normalizes
        # kernel_size/stride/padding/dilation/ceil_mode), then discard the
        # channels-last layout it returns and rebuild as the contiguous NCHW
        # layout that NPU actually returns.
        out, _indices = _upstream(
            self, kernel_size, stride, padding, dilation, ceil_mode
        )
        return (
            torch.empty(out.shape, dtype=self.dtype, device=self.device),
            torch.empty(out.shape, dtype=torch.int64, device=self.device),
        )

    return _upstream(self, kernel_size, stride, padding, dilation, ceil_mode)

@register_meta_npu(
    aten.avg_pool2d_backward.default,
    avoid_fallback_flag=True,
)
def meta_avg_pool2d_backward_patch(
    gradOutput: Tensor,
    input: Tensor,
    kernel_size,
    stride,
    padding,
    ceil_mode: bool,
    count_include_pad: bool,
    divisor_override,
):
    if device_hint(input) == "npu":
        # NPU (aclnn) avg_pool2d backward returns a contiguous NCHW grad_input
        # whose shape/dtype equal input's. Upstream ATen meta declares a
        # channels-last (NHWC) stride via utils.suggest_memory_format(input),
        # which mismatches the device allocation and trips Inductor's
        # assert_size_stride on NPU.
        return torch.empty(input.shape, dtype=input.dtype, device=input.device)

    from torch._meta_registrations import (
        meta_avg_pool2d_backward as _upstream,
    )
    return _upstream(
        gradOutput,
        input,
        kernel_size,
        stride,
        padding,
        ceil_mode,
        count_include_pad,
        divisor_override,
    )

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

@register_meta_npu(
    [aten.nonzero_static.default, aten.nonzero_static.out],
    avoid_fallback_flag=True,
)
@out_wrapper()
def meta_nonzero_static(self, *, size, fill_value: int = -1):
    if device_hint(self) == "npu":
        return self.new_empty((size, self.dim()), dtype=torch.long)

    from torch._meta_registrations import nonzero_static

    return nonzero_static(self, size=size, fill_value=fill_value)


@register_meta_npu(aten._linalg_svd.default, avoid_fallback_flag=True)
def meta__linalg_svd(
    A: Tensor,
    full_matrices: bool = False,
    compute_uv: bool = True,
    driver: str | None = None,
):
    from torch._meta_registrations import _linalg_svd_meta

    U, S, Vh = _linalg_svd_meta(A, full_matrices, compute_uv, driver)
    if device_hint(A) == "npu" and compute_uv:
        # The ATen meta declares U with the LAPACK/cuSolver column-major
        # convention, but the npu kernel returns U row-major (Vh stays
        # column-major), so the declared layout follows the device.
        U = torch.empty_strided(
            U.shape,
            make_contiguous_strides_for(U.shape),
            dtype=U.dtype,
            device=U.device,
        )
    return U, S, Vh


@register_meta_npu(aten.index_put.default, avoid_fallback_flag=True)
def meta_index_put_patch(self, indices, values, accumulate=False):
    return self.new_empty(self.shape)


@register_meta_npu(aten.native_dropout, inductor_decomp=True)
@out_wrapper("out0", "out1")
def meta_native_dropout_patch(tensor_input: Tensor, p: float, train: bool | None):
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


def _replace_qr_fallback_example_output(result, example_output):
    import dataclasses

    # PyTorch 2.13 returns a positional 5-tuple here; 2.14+ returns a
    # ProcessKernelResult dataclass. Keep the patch compatible with both
    # upstream contracts.
    if dataclasses.is_dataclass(result):
        return dataclasses.replace(result, example_output=example_output)
    if isinstance(result, tuple) and result:
        return (example_output, *result[1:])
    return result


def _npu_fix_generator_state_fallback():
    # Upstream Inductor materializes GeneratorState through
    # torch.cuda.default_generators while building fallback kernels. For NPU
    # GeneratorState, reuse the upstream code path with a temporary same-name
    # CUDA sentinel and an NPU generator clone installed at the matching slot.
    from torch._inductor import ir
    from torch.utils import _pytree as pytree
    from torch_npu._compat.accelerator import get_default_generator

    orig = ir.ExternKernel.__dict__["process_kernel"].__func__
    if getattr(orig, "_npu_generator_state_patched", False):
        return

    def clone_npu_generator_state(device):
        if device.type != "npu":
            return None
        device_index = torch.npu.current_device() if device.index is None else device.index
        return device_index, get_default_generator(device_index).clone_state()

    def process_kernel(cls, kernel, *args, **kwargs):
        npu_generator_states = {}

        def replace_npu_generator_state(x):
            if not isinstance(x, ir.GeneratorState):
                return x
            cloned = clone_npu_generator_state(x.device)
            if cloned is None:
                return x
            device_index, generator_state = cloned
            npu_generator_states[device_index] = generator_state
            return ir.GeneratorState(
                name=x.name, device=torch.device("cuda", device_index)
            )

        new_args = pytree.tree_map(replace_npu_generator_state, args)
        new_kwargs = pytree.tree_map(replace_npu_generator_state, kwargs)
        if not npu_generator_states:
            return orig(cls, kernel, *args, **kwargs)

        old_default_generators = torch.cuda.default_generators
        max_device_index = max(npu_generator_states)
        default_generators = list(old_default_generators)
        if len(default_generators) <= max_device_index:
            default_generators.extend(
                [None] * (max_device_index + 1 - len(default_generators))
            )
        for device_index, generator_state in npu_generator_states.items():
            default_generators[device_index] = generator_state

        torch.cuda.default_generators = tuple(default_generators)
        try:
            return orig(cls, kernel, *new_args, **new_kwargs)
        finally:
            torch.cuda.default_generators = old_default_generators

    process_kernel._npu_generator_state_patched = True
    process_kernel._npu_generator_state_orig = orig
    ir.ExternKernel.process_kernel = classmethod(process_kernel)


def _npu_fix_qr_fallback_layouts():
    # torch_npu's eager linalg_qr (aclnn) returns row-major Q/R, while the
    # ATen meta kernel declares the LAPACK column-major convention. Inductor
    # builds fallback output layouts from that meta execution, so compiled
    # consumers read QR outputs with transposed strides and miscompute (the
    # svd_lowrank / pca_lowrank spectrum collapse, #5072). On npu, override
    # that declared layout with the one the device actually returns.
    from torch._inductor import ir

    qr_ops = (aten.linalg_qr.default, aten.linalg_qr.out)
    pointwise_ops = (
        aten.sin.default,
        aten.cos.default,
        aten.asin.default,
        aten.erfc.default,
        aten.atan2.default,
        aten.fmod.Tensor,
        aten.mul.Tensor,
    )
    # Same mismatch, single-tensor output: the ATen meta for prims.rev allocates with
    # MemoryFormat::Preserve, so for a non-contiguous input it declares the input's
    # stride permutation, while the eager kernel returns a row-major contiguous buffer.
    # Inductor then expresses the permutation as a reinterpret of that buffer, which
    # reads the storage in the wrong order (silent wrong values). torch.rot90's backward
    # hits this: prims.rev on a transposed tangent.
    #
    # Restricted to a non-empty `dims`, where both op-plugin implementations allocate the
    # output from sizes alone and are therefore row-major whichever one is live: the opapi
    # path via `gen_opapi out: size: self`, the aclop path via OpPreparation::apply_tensor
    # -> unsafe_empty_with_format. For an empty `dims` they disagree -- aclop returns
    # self.clone(), which keeps the input's permutation -- so that case is not normalised
    # here and is handled on the input side instead.
    #
    # For an empty `dims` the declared layout is made true rather than guessed.
    # The two op-plugin implementations disagree there and which one runs is decided at
    # run time -- op_plugin::flip picks op_api only when jit compile is disabled AND the
    # input is in base ACL format, and op_api::flip itself falls back to acl_op when the
    # aclnnFlip symbols do not resolve -- so the compiled graph cannot know the eager
    # output layout: an ACL format or a jit_compile setting is not part of the fake
    # tensors or the guards. Realize the input contiguous first; then self.clone() and a
    # from-sizes allocation agree (both contiguous row-major), which is exactly what the
    # ATen MemoryFormat::Preserve meta declares for a contiguous input. Values are
    # untouched (rev over an empty dims is a copy); the cost is one copy of an input that
    # was not already contiguous.
    preserve_ops = (torch.ops.prims.rev.default,)
    orig = ir.FallbackKernel.process_kernel.__func__

    def _dims_arg(args, kwargs):
        return args[1] if len(args) > 1 else kwargs.get("dims")

    def _has_nonempty_dims(args, kwargs):
        dims = _dims_arg(args, kwargs)
        return isinstance(dims, (tuple, list)) and len(dims) > 0

    def _has_empty_dims(args, kwargs):
        dims = _dims_arg(args, kwargs)
        return isinstance(dims, (tuple, list)) and len(dims) == 0

    def _npu_input(x):
        # npu only: a CPU node in a mixed graph keeps the upstream behaviour.
        if not isinstance(x, ir.IRNode):
            return None
        device = x.get_device()
        return x if device is not None and device.type == "npu" else None

    def _with_contiguous_input(args, kwargs):
        # prims.rev's schema is rev(Tensor a, int[] dims), so the tensor may be spelled
        # either way. require_contiguous returns the node unchanged when it is already
        # contiguous (or still flexible), so this only copies a genuinely permuted input.
        if args and _npu_input(args[0]) is not None:
            return (ir.ExternKernel.require_contiguous(args[0]), *args[1:]), kwargs
        x = _npu_input(kwargs.get("a"))
        if x is not None:
            return args, {**kwargs, "a": ir.ExternKernel.require_contiguous(x)}
        return args, kwargs

    def _rowmajor(t):
        if not isinstance(t, torch.Tensor) or t.dim() == 0:
            return t
        if t.device.type != "npu":
            return t
        strides = make_contiguous_strides_for(t.shape)
        if all(statically_known_true(actual == expected) for actual, expected in zip(t.stride(), strides)):
            return t
        return t.as_strided(t.shape, strides, t.storage_offset())

    def process_kernel(cls, kernel, *args, **kwargs):
        if kernel in preserve_ops and _has_empty_dims(args, kwargs):
            args, kwargs = _with_contiguous_input(args, kwargs)
        result = orig(cls, kernel, *args, **kwargs)
        # These functional NPU kernels allocate dense row-major outputs from
        # sizes. FakeTensor pointwise propagation can instead preserve a
        # transposed input's strides, which misdirects compiled consumers.
        if kernel in pointwise_ops:
            eo = (
                result.example_output
                if hasattr(result, "example_output")
                else result[0]
            )
            fixed = _rowmajor(eo)
            if fixed is not eo:
                return _replace_qr_fallback_example_output(result, fixed)
        if kernel in qr_ops:
            eo = (
                result.example_output
                if hasattr(result, "example_output")
                else result[0]
            )
            if isinstance(eo, (tuple, list)):
                fixed = type(eo)(_rowmajor(t) for t in eo)
                result = _replace_qr_fallback_example_output(result, fixed)
        elif kernel in preserve_ops and _has_nonempty_dims(args, kwargs):
            eo = (
                result.example_output
                if hasattr(result, "example_output")
                else result[0]
            )
            if isinstance(eo, torch.Tensor) and eo.device.type == "npu":
                contiguous = make_contiguous_strides_for(eo.shape)
                if not all(statically_known_true(actual == expected)
                           for actual, expected in zip(eo.stride(), contiguous)):
                    result = _replace_qr_fallback_example_output(
                        result, _rowmajor(eo)
                    )
        return result

    ir.FallbackKernel.process_kernel = classmethod(process_kernel)


_npu_fix_generator_state_fallback()
_npu_fix_qr_fallback_layouts()


@register_meta_npu(
    aten.native_layer_norm_backward.default,
    avoid_fallback_flag=True,
)
def meta_native_layer_norm_backward_npu(
    grad_out,
    input,
    normalized_shape,
    mean,
    rstd,
    weight,
    bias,
    output_mask,
):
    if device_hint(input) == "npu":
        # The NPU backward operator returns contiguous gradient tensors even
        # when the input is a non-contiguous channels-last view.
        grad_input = (
            torch.empty(input.shape, dtype=input.dtype, device=input.device)
            if output_mask[0]
            else None
        )
        grad_weight = (
            torch.empty(normalized_shape, dtype=weight.dtype, device=input.device)
            if output_mask[1] and weight is not None
            else None
        )
        grad_bias = (
            torch.empty(normalized_shape, dtype=bias.dtype, device=input.device)
            if output_mask[2] and bias is not None
            else None
        )
        return grad_input, grad_weight, grad_bias

    from torch._decomp.decompositions import native_layer_norm_backward

    return native_layer_norm_backward(
        grad_out, input, normalized_shape, mean, rstd, weight, bias, output_mask
    )


@register_meta_npu(
    aten.upsample_bilinear2d.default,
    avoid_fallback_flag=True,
)
def meta_upsample_bilinear2d_npu(
    input,
    output_size,
    align_corners,
    scales_h=None,
    scales_w=None,
):
    full_output_size = upsample_common_check(
        input.size(), output_size, num_spatial_dims=2
    )
    torch._check(
        input.numel() != 0 or all(size > 0 for size in input.size()[1:]),
        lambda: (
            "Non-empty 4D data tensor expected "
            f"but got a tensor with sizes {input.size()}"
        ),
    )
    if device_hint(input) == "npu":
        return input.new_empty(full_output_size)
    return input.new_empty(full_output_size).to(
        memory_format=suggest_memory_format(input)
    )


@register_meta_npu(
    aten.upsample_bilinear2d_backward.default,
    avoid_fallback_flag=True,
)
def meta_upsample_bilinear2d_backward_npu(
    grad_output,
    output_size,
    input_size,
    align_corners,
    scales_h=None,
    scales_w=None,
):
    full_output_size = upsample_common_check(
        input_size, output_size, num_spatial_dims=2
    )
    torch._check(
        grad_output.ndim == 4,
        lambda: (
            "Expected grad_output to be a tensor of dimension 4 "
            f"but got: dimension {grad_output.ndim}"
        ),
    )
    for i in range(4):
        torch._check(
            grad_output.size(i) == full_output_size[i],
            lambda: (
                f"Expected grad_output to have the same shape as output; "
                f"output.size({i}) = {full_output_size[i]} "
                f"but got grad_output.size({i}) = {grad_output.size(i)}"
            ),
        )
    if device_hint(grad_output) == "npu":
        return grad_output.new_empty(input_size)
    return grad_output.new_empty(input_size).to(
        memory_format=suggest_memory_format(grad_output)
    )
