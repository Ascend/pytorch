import logging
import os
import functools
import operator
from typing import Optional, Tuple
import torch
import torch._ops
from torch import Tensor
from torch._inductor import config as inductor_config, decomposition as inductor_decomp
from torch._inductor.decomposition import decompositions, register_decomposition
from torch._C import DispatchKey
from torch._decomp import decomposition_table, remove_decompositions
from torch._inductor.utils import _use_autotune_backend, sympy_product
from torch._prims_common.wrappers import out_wrapper  # noqa: F401
import torch.nn.functional as F
from . import config as npu_config


aten = torch.ops.aten
npu = torch.ops.npu
log = logging.getLogger(__name__)


def _should_register_layer_norm_decomposition():
    """Check whether LayerNorm may use the dedicated var_mean lowering."""
    return (
        npu_config.is_ascend950
        and npu_config.enable_welford
        and npu_config.enable_full_lowering_fallback.strip() != "allfallback"
        and aten.var_mean.correction not in decompositions
    )


def _native_layer_norm_decomposition(input, normalized_shape, weight, bias, eps):
    """Arithmetic used by the post-AOT LayerNorm pass, after policy selection."""
    from torch._prims_common import get_computation_dtype
    from torch.fx.experimental.symbolic_shapes import sym_eq

    # Match the upstream reference's shape checks and contiguous layout.
    normalized_shape = tuple(normalized_shape)
    normalized_ndim = len(normalized_shape)
    torch._check(normalized_ndim >= 1, lambda: "normalized_shape must contain at least one dimension")
    for parameter in (weight, bias):
        torch._check(
            parameter is None or sym_eq(parameter.shape, normalized_shape),
            lambda: "LayerNorm weight and bias must have the same shape as normalized_shape",
        )
    torch._check(
        input.ndim >= normalized_ndim
        and sym_eq(input.shape[input.ndim - normalized_ndim :], normalized_shape),
        lambda: "LayerNorm input's trailing dimensions must match normalized_shape",
    )
    input = input.contiguous()
    dims = list(range(input.ndim - normalized_ndim, input.ndim))

    # var_mean returns its input dtype. Low precision needs FP32 statistics;
    # FP32 remains FP32 without introducing another cast.
    compute_dtype = get_computation_dtype(input.dtype)
    var, mean = aten.var_mean.correction(input.to(compute_dtype), dims, correction=0, keepdim=True)
    rstd = aten.rsqrt.default(aten.add.Scalar(var, eps))
    # sub promotes input to mean's FP32 dtype. Using the original input here
    # exposes its reuse *before* the cast, so GraphLowering can materialize a
    # costly low-precision producer instead of its transposed FP32 conversion.
    # todo：The community has improved accuracy here, maybe needs to be synchronized
    centered = aten.sub.Tensor(input, mean)
    output = aten.mul.Tensor(centered, rstd)
    if weight is not None:
        output = aten.mul.Tensor(output, weight.contiguous())
    if bias is not None:
        output = aten.add.Tensor(output, bias.contiguous())
    return output.to(input.dtype), mean, rstd


def _can_fold_padded_matmul_input(tensor):
    """Check for row-major layouts that reshape can compact before matmul."""
    from torch.fx.experimental.symbolic_shapes import guard_or_false

    if guard_or_false(tensor.numel() == 0):
        return True
    if not guard_or_false(tensor.stride(-1) == 1):
        return False

    # Accept dense row-major suffixes separated only by padding.
    expected_stride = tensor.size(-1)
    for size, stride in zip(reversed(tensor.shape[:-1]), reversed(tensor.stride()[:-1])):
        if guard_or_false(size == 1):
            continue
        if not guard_or_false(stride >= expected_stride):
            return False
        expected_stride = stride * size
    return True


def _bmm_triton(self, batch2, out_dtype=None):
    from torch.fx.experimental.symbolic_shapes import statically_known_true
    from .kernel.mm_common import use_shared_bmm

    # Inspect strides before pw_cast_for_opmath can turn an expanded operand
    # into a dense cast. Defer the GPU mul/sum rule so Cube can reuse
    # the weight across batches if mm_args preserves the zero stride.
    if (
        self.device.type == "npu"
        and self.ndim == batch2.ndim == 3
        and self.dtype == batch2.dtype
        and self.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and statically_known_true(self.size(0) > 1)
    ):
        batch, m, k = self.shape
        n = batch2.size(2)
        shared_a = statically_known_true(self.stride(0) == 0)
        shared_b = statically_known_true(batch2.stride(0) == 0)
        if (
            inductor_config.max_autotune
            and _use_autotune_backend("TRITON")
            and statically_known_true(k > 1)
            and (
                (shared_a and use_shared_bmm(batch, n, m, statically_known_true))
                or (shared_b and use_shared_bmm(batch, m, n, statically_known_true))
            )
        ):
            return NotImplemented
        # The upstream opmath wrapper infers the result dtype from the
        # inputs. Preserve an explicit FP32 result on the upstream path.
        if out_dtype == torch.float32 and (shared_a or shared_b):
            self, batch2 = self.float(), batch2.float()
    return inductor_decomp.bmm(self, batch2, out_dtype=out_dtype)


def _matmul_triton(self, other):
    """Extend generic ND x 2D folding to padded row-major NPU inputs."""
    from torch._decomp.decompositions import matmul as generic_matmul, should_fold

    if (
        npu_config.enable_matmul_triton
        and self.device.type == "npu"
        and self.dim() >= 3
        and other.dim() == 2
        and not should_fold(self, other, False)
        and _can_fold_padded_matmul_input(self)
    ):
        output_shape = list(self.size()[:-1]) + [other.size(-1)]
        folded_rows = functools.reduce(operator.mul, self.size()[:-1], 1)
        self_2d = self.reshape(folded_rows, self.size(-1))
        return aten._unsafe_view.default(torch.mm(self_2d, other), output_shape)

    return generic_matmul(self, other)


def _matmul_backward_inductor(grad, self, other, mask):
    """Decompose matmul backward locally for the Triton Inductor backend."""
    from torch.fx.experimental.symbolic_shapes import guard_or_false

    dim_self = self.dim()
    dim_other = other.dim()

    size_grad = grad.size()
    size_self = self.size()
    size_other = other.size()
    grad_self = None
    grad_other = None

    if dim_self >= 3 and dim_other >= 3:
        if all(guard_or_false(size == 1) for size in size_self[:-2]):
            grad_self, grad_other = _matmul_backward_inductor(
                grad, self.reshape(size_self[-2:]), other, mask
            )
            return (grad_self.reshape(size_self) if mask[0] else None), grad_other
        if all(guard_or_false(size == 1) for size in size_other[:-2]):
            grad_self, grad_other = _matmul_backward_inductor(
                grad, self, other.reshape(size_other[-2:]), mask
            )
            return grad_self, (grad_other.reshape(size_other) if mask[1] else None)

    def matmul_backward_1d_1d():
        nonlocal grad_self, grad_other
        grad_self = other.mul(grad) if mask[0] else grad_self
        grad_other = self.mul(grad) if mask[1] else grad_other
        return grad_self, grad_other

    def matmul_backward_2d_1d():
        nonlocal grad_self, grad_other
        grad_self = grad.unsqueeze(1).mm(other.unsqueeze(0)) if mask[0] else grad_self
        grad_other = (
            self.transpose(-1, -2).mm(grad.unsqueeze(1)).squeeze(1)
            if mask[1]
            else grad_other
        )
        return grad_self, grad_other

    def matmul_backward_1d_2d():
        nonlocal grad_self, grad_other
        grad_self = (
            grad.unsqueeze(0).mm(other.transpose(-1, -2)).squeeze(0)
            if mask[0]
            else grad_self
        )
        grad_other = self.unsqueeze(1).mm(grad.unsqueeze(0)) if mask[1] else grad_other
        return grad_self, grad_other

    def matmul_backward_nd_lt3d():
        nonlocal grad_self, grad_other
        view_size = 1 if dim_other == 1 else size_grad[-1]
        folded_rows = functools.reduce(operator.mul, size_self[:-1], 1)
        unfolded_grad = (
            (grad.unsqueeze(-1) if dim_other == 1 else grad)
            .contiguous()
            .view(folded_rows, view_size)
        )
        if mask[0]:
            unfolded_other = (
                other.unsqueeze(0) if dim_other == 1 else other.transpose(-1, -2)
            )
            grad_self = unfolded_grad.mm(unfolded_other).view(size_self)

        if mask[1]:
            unfolded_self = self.contiguous().view(folded_rows, size_self[-1])
            grad_other = (
                unfolded_self.transpose(-1, -2).mm(unfolded_grad).view(size_other)
            )
        return grad_self, grad_other

    def matmul_backward_lt3d_nd():
        nonlocal grad_self, grad_other
        view_size = 1 if dim_self == 1 else size_grad[-2]
        folded_rows = functools.reduce(operator.mul, size_other[:-2], 1) * size_other[-1]
        unfolded_grad_t = (
            grad.view(folded_rows, view_size)
            if dim_self == 1
            else grad.transpose(-1, -2).contiguous().view(folded_rows, view_size)
        )
        if mask[0]:
            unfolded_other_t = (
                other.transpose(-1, -2)
                .contiguous()
                .view(folded_rows, size_other[-2])
                .transpose(-1, -2)
            )
            grad_self = (
                unfolded_other_t.mm(unfolded_grad_t).transpose(-1, -2).view(size_self)
            )

        if mask[1]:
            size_other_t = list(size_other[:-2])
            size_other_t.extend([size_other[dim_other - 1], size_other[dim_other - 2]])
            unfolded_self = self.unsqueeze(0) if dim_self == 1 else self
            grad_other = (
                unfolded_grad_t.mm(unfolded_self).view(size_other_t).transpose(-1, -2)
            )
        return grad_self, grad_other

    if dim_self == 1 and dim_other == 1:
        grad_self, grad_other = matmul_backward_1d_1d()
    elif dim_self == 2 and dim_other == 1:
        grad_self, grad_other = matmul_backward_2d_1d()
    elif dim_self == 1 and dim_other == 2:
        grad_self, grad_other = matmul_backward_1d_2d()
    elif dim_self >= 3 and (dim_other == 1 or dim_other == 2):
        grad_self, grad_other = matmul_backward_nd_lt3d()
    elif (dim_self == 1 or dim_self == 2) and dim_other >= 3:
        grad_self, grad_other = matmul_backward_lt3d_nd()
    else:
        grad_self = (
            torch.matmul(grad, other.transpose(-1, -2)) if mask[0] else grad_self
        )
        grad_other = (
            torch.matmul(self.transpose(-1, -2), grad) if mask[1] else grad_other
        )

    return grad_self, grad_other


def _batch_norm_with_update_inductor(
    input, weight, bias, running_mean, running_var, momentum, eps, *, functional=False
):
    from torch._decomp.decompositions import (
        _batch_norm_with_update,
        _batch_norm_with_update_functional,
    )

    generic = _batch_norm_with_update_functional if functional else _batch_norm_with_update
    result = generic(input, weight, bias, running_mean, running_var, momentum, eps)
    if (
        input.device.type != "npu"
        or input.dtype != torch.float16
        or running_mean.dtype != torch.float16
    ):
        return result

    # The NPU CPU fallback normalizes with saved statistics rounded to input dtype.
    mean = result[1].to(input.dtype)
    rstd = result[2].to(input.dtype)
    shape = [1, input.shape[1]] + [1] * (input.dim() - 2)
    output = (input.float() - mean.float().reshape(shape)) * rstd.float().reshape(shape)
    if weight is not None:
        output = output * weight.float().reshape(shape)
    if bias is not None:
        output = output + bias.float().reshape(shape)
    if functional:
        result = (
            *result[:4],
            result[4].to(running_mean.dtype),
            result[5].to(running_var.dtype),
        )
    return (output.to(input.dtype), mean, rstd, *result[3:])


def _native_batch_norm_inductor(
    input, weight, bias, running_mean, running_var, training, momentum, eps,
    *, functional=False
):
    from torch._decomp.decompositions import native_batch_norm_helper

    result = native_batch_norm_helper(
        input, weight, bias, running_mean, running_var, training, momentum, eps, functional
    )
    if (
        input.device.type == "npu" and training
        and input.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        # Native NPU training forward/backward exchange biased variance.
        reduction_dims = [0] + list(range(2, input.dim()))
        variance = torch.var_mean(input.float(), dim=reduction_dims, correction=0, keepdim=True)[0]
        variance = torch.squeeze(variance, reduction_dims)
        result = (result[0], result[1], variance, *result[3:])
    if input.device.type == "npu" and input.dtype in (torch.float16, torch.bfloat16, torch.float32):
        if not training:
            result = (result[0], result[1].to(input.dtype), result[2].to(input.dtype), *result[3:])
        if functional:
            result = (*result[:3], result[3].to(running_mean.dtype), result[4].to(running_var.dtype))
    return result if functional else result[:3]


def _native_batch_norm_backward_inductor(
    grad_out, input, weight, running_mean, running_var, save_mean, save_invstd,
    train, eps, output_mask
):
    from torch._decomp.decompositions import native_batch_norm_backward

    if (
        input.device.type == "npu" and train and save_invstd is not None
        and input.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        save_invstd = torch.rsqrt(save_invstd + eps)
    return native_batch_norm_backward(
        grad_out, input, weight, running_mean, running_var, save_mean, save_invstd,
        train, eps, output_mask
    )


def _register_triton_decompositions():
    from .config import (
        is_ascend950,
        enable_fast_gelu,
        allow_embedding_dense_backward_lowering,
    )
    DECOMPOSITION_OVERLOAD_OP = [
        aten.nll_loss_forward,
        aten.nll_loss_backward,
        aten._log_softmax_backward_data,
        aten.addmm,
        aten.gelu,                      # register decomposition
        aten.erfc,                      # register decomposition
        aten.native_layer_norm,
        aten.repeat_interleave.Tensor,  # perf issue
        aten.log_softmax,
        aten._log_softmax,
        aten.native_layer_norm_backward,
        aten.upsample_bilinear2d,
        aten.slice_backward,
        aten.select_backward,           # Avoid narrow select_scatter kernels for real/imaginary gradients.
        *(
            [aten.embedding_dense_backward]
            if not allow_embedding_dense_backward_lowering
            else []
        ),
        aten.bmm.default,
        aten.bmm.dtype,
        aten.matmul.default,
        aten.matmul_backward.default,
    ]

    if is_ascend950:
        DECOMPOSITION_OVERLOAD_OP.append(aten.max_pool2d_with_indices)

    def _register_npu_triton_decompositions():
        remove_decompositions(decompositions, DECOMPOSITION_OVERLOAD_OP)

        def _npu_decomposition(op_list):
            """Register a decomposition, dropping any earlier entry first.

            ``register_decomposition`` raises `duplicate registrations` when
            the op is already in the table, and this registrar does run more
            than once in one process (``_load_backend`` re-enters it, #5681).
            Popping right here, next to the register, keeps the two paired:
            a registration added below is covered automatically, instead of
            needing a hand-kept list of op names. The unpaired ``aten.erfc``
            entry in such a list is what let #5681 through.

            ``remove_decompositions`` is the same operation this module already
            uses to drop ops wholesale; reusing it keeps one notion of "take
            these overloads out of the table" instead of two.
            """
            def _decorator(fn):
                remove_decompositions(decompositions, op_list)
                return register_decomposition(op_list)(fn)

            return _decorator

        # LayerNorm decomposition is only installed when its var_mean producer
        # can use the dedicated lowering. Full fallback retains the original
        # native_layer_norm lowering.
        if _should_register_layer_norm_decomposition():
            from . import _get_backend

            @_npu_decomposition([aten.native_layer_norm.default])
            def native_layer_norm(input, normalized_shape, weight, bias, eps):
                if (
                    _get_backend() != "default"
                    or input.device.type != "npu"
                    or input.dtype not in (torch.float16, torch.bfloat16)
                ):
                    return NotImplemented
                from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols

                # Preserve unbacked shapes for lowering's fallback policy.
                # Backed symbols on non-R axes remain eligible for arithmetic
                # decomposition, since some Welford fusion cases depend on it.
                if free_unbacked_symbols(input.shape) or free_unbacked_symbols(normalized_shape):
                    return NotImplemented
                # Preserve the aten op for the V4-controlled large-R fallback.
                # The native_layer_norm lowering makes the actual fallback
                # decision after this decomposition declines the op. A
                # symbolic R must also be deferred: its SymPy comparison is
                # a Relational, not a bool/SymBool accepted by guard_or_false.
                if npu_config.enable_layernorm_v4:
                    reduction_numel = sympy_product(normalized_shape)
                    # Only R determines the 4096 policy. Defer symbolic R to
                    # lowering's sizevars query, but allow symbols on outer
                    # dimensions (e.g. s0) to keep the decomposition path.
                    if getattr(reduction_numel, "free_symbols", ()):
                        return NotImplemented
                    # Mixed affine dtypes require the decomposition's explicit output cast.
                    if reduction_numel > 4096 and all(
                        t is None or t.dtype == input.dtype for t in (weight, bias)
                    ):
                        return NotImplemented
                return _native_layer_norm_decomposition(
                    input, normalized_shape, weight, bias, eps
                )

        @_npu_decomposition([aten.erfc])
        def erfc(x):
            tensor = torch.ones_like(x) - torch.erf(x)
            return tensor

        if enable_fast_gelu:
            @_npu_decomposition([aten.gelu])
            def gelu(x, approximate: str = "none"):
                if approximate not in ("none", "tanh"):
                    raise RuntimeError("approximate argument must be either none or tanh.")
                # Fast mode uses the tanh approximation for both GELU modes.
                two_sqrt_2_over_pi = 1.5957691216057308
                coeff = 0.044715
                x_cubed = x * x * x
                z = two_sqrt_2_over_pi * (x + coeff * x_cubed)
                sigmoid_z = torch.sigmoid(z)
                result = x * sigmoid_z
                return result

        _npu_decomposition([aten.bmm.default, aten.bmm.dtype])(_bmm_triton)
        _npu_decomposition([aten.matmul.default])(_matmul_triton)
        _npu_decomposition([aten.matmul_backward.default])(_matmul_backward_inductor)


    _register_npu_triton_decompositions()
    # Avoid prims.fma in _softmax_backward_data (default backend falls back prims.fma
    # to unfused aclnnMul + aclnnAdd).
    _override_softmax_backward_decomp_no_fma()
    # Prevent AOTAutograd/ProxyTensor from eagerly decomposing upsample_bilinear2d
    # before Inductor sees it: removing it from DECOMPOSITION_OVERLOAD_OP alone is
    # not enough because upsample_bilinear2d.{vec,default} register implicit Python
    # kernels on DispatchKey.Autograd / CompositeImplicitAutograd (op.py_kernels).
    # Only disable upsample_bilinear2d here (not upsample_nearest{1,2,3}d, whose
    # C++ CompositeImplicitAutograd .vec kernels specialize dynamic batch dims via
    # guard_int when their Python py_kernels are popped), then forward .vec to
    # .default so the op reaches Inductor intact and falls back to aclnn
    # ResizeBilinearV2 / ResizeBilinearV2Grad.
    disable_implicit_decomposition(
        ('aten.upsample_bilinear2d.vec', 'aten.upsample_bilinear2d.default')
    )
    _register_upsample_bilinear2d_vec_dispatcher()

def _register_mlir_dvm_decompositions():
    # Import anir config lazily here only: this module is imported by every NPU
    # backend, while anir config.py sets torch._inductor.config.allow_buffer_reuse
    # = False at import time (the MLIR codegen does not support buffer reuse).
    # A module-level import would leak that disable into the Triton backend.
    from .ascend_npu_ir.ascend_npu_ir import config as anir_config

    exclude_list = anir_config.decomps_to_exclude_npu
    if os.getenv("TORCHINDUCTOR_NPU_BACKEND", "default") == "mlir":
        exclude_list.append(torch.ops.aten._safe_softmax)
    remove_decompositions(inductor_decomp.decompositions, exclude_list)

    # Batch_norm_decomposition function registered to fix dynamic shape dynamo tracing issue.
    @aten.batch_norm.default.py_impl(DispatchKey.Autograd)
    @aten.batch_norm.default.py_impl(DispatchKey.AutogradPrivateUse1)
    def batch_norm_decomposition(
        input: Tensor,
        weight: Optional[Tensor],
        bias: Optional[Tensor],
        running_mean: Optional[Tensor],
        running_var: Optional[Tensor],
        training: bool,
        momentum: float,
        eps: float,
        cudnn_enabled: bool,
    ) -> Tensor:
        if input.numel() == 0:
            out = input.clone()
            if weight is not None:
                out *= weight[0]
            if bias is not None:
                out += bias[0]
            return out
        return aten._batch_norm_impl_index.default(
            input,
            weight,
            bias,
            running_mean,
            running_var,
            training,
            momentum,
            eps,
            cudnn_enabled,
        )[0]

    def npu_convolution_backward(
        grad_output,
        input,
        weight,
        bias_sizes,
        stride,
        padding,
        dilation,
        transposed,
        output_padding,
        groups,
        output_mask,
    ):
        if not output_mask[2]:
            return NotImplemented
        grad_bias = torch.ops.aten.sum(grad_output, [0] + list(range(2, grad_output.dim())))
        grad_inp, grad_weight, _ = torch.ops.aten.convolution_backward(
            grad_output,
            input,
            weight,
            bias_sizes,
            stride,
            padding,
            dilation,
            transposed,
            output_padding,
            groups,
            [output_mask[0], output_mask[1], False],
        )
        return (grad_inp, grad_weight, grad_bias)

    def npu__softmax_backward_data(
        grad_output: torch.Tensor,
        output: torch.Tensor,
        dim: int,
        input_dtype: torch.dtype,
    ) -> torch.Tensor:
        new_grad_output = grad_output * output
        sum_new_grad = torch.sum(new_grad_output, dim=dim, keepdim=True)
        grad_input = new_grad_output - output * sum_new_grad
        # grad_input = inductor_prims.fma(-output, sum_new_grad, new_grad_output)

        # CPU kernel doesn't respect input_dtype, but following check doesn't work for meta tensor
        # if grad_output.device == torch.device("cpu"):
        #     return grad_input.contiguous()

        if grad_output.dtype != input_dtype:
            grad_input = grad_input.to(input_dtype)
        return grad_input.contiguous()

    def npu_rms_norm(
        x: torch.Tensor,
        weight: torch.Tensor,
        epsilon=1e-6
    ) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        rsqrt = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + epsilon)
        output = (x * rsqrt * weight).to(dtype)
        return output, rsqrt

    def npu_rms_norm_backward(
        grad_output: torch.Tensor,
        x: torch.Tensor,
        weight: torch.Tensor,
        rsqrt: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dx = (grad_output * weight - x * rsqrt * (grad_output * weight * x * rsqrt).mean(-1, keepdim=True)) * rsqrt
        # gamma is broadcast over every dim except the last, so its gradient must
        # reduce over all leading dims. sum(0) only handles rank-2 input and
        # leaves the middle dims un-reduced for rank>2 (shape mismatch vs the op).
        reduce_dims = tuple(range(grad_output.dim() - 1))
        dgamma = (grad_output * x * rsqrt).sum(reduce_dims, keepdim=False)
        return dx, dgamma

    def npu_swiglu(x, dim=-1):
        x = torch.chunk(x, 2, dim=dim)
        return F.silu(x[0]) * x[1]

    def npu_swiglu_backward(grad_output, x, dim=-1):
        x0, x1 = torch.chunk(x, 2, dim=dim)

        # 计算 x0 的梯度
        sigmoid_x0 = torch.sigmoid(x0)
        silu_grad = sigmoid_x0 * (1 + x0 * (1 - sigmoid_x0))  # SiLU 的导数
        grad_x0 = grad_output * x1 * silu_grad

        # 计算 x1 的梯度
        grad_x1 = grad_output * F.silu(x0)
        grad_x = torch.cat([grad_x0, grad_x1], dim=dim)
        return grad_x

    def _rotate_half(x: Tensor) -> Tensor:
        x1, x2 = torch.chunk(x, 2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    def npu_rotary_mul(t, cos_, sin_):
        t = (t * cos_) + (_rotate_half(t) * sin_)
        return t

    def npu_rotary_mul_backward(grad_output, t, cos_, sin_):
        rotated_t = _rotate_half(t)
        grad_t = cos_ * grad_output
        grad_rotated_part = grad_output * sin_
        a, b = torch.chunk(grad_rotated_part, 2, dim=-1)
        grad_rotated_t = torch.cat((b, -a), dim=-1)
        grad_t = grad_t + grad_rotated_t

        grad_cos = t * grad_output
        grad_sin = rotated_t * grad_output

        return grad_t, grad_cos, grad_sin

    # Constants from cann/ops-nn gelu / gelu_grad
    _GELU_BETA = 1.595769121605730711759  # sqrt(8/pi)
    _GELU_KAPPA = 0.044715
    _GELU_AN = -0.0713548162726002527220  # -BETA * KAPPA
    _GELU_A3 = 0.2140644488178007  # BETA * 3 * KAPPA
    _M_SQRT1_2 = 0.70710678118654752440
    _INV_SQRT_2PI = 0.3989422804

    # AscendC Erf PADE (adv_api/detail/math/erf/erf_common_impl.h)
    _ERF_CLIP = 3.92
    _ERF_P5 = 0.053443748819
    _ERF_P4 = 0.75517016694e1
    _ERF_P3 = 0.10162808918e3
    _ERF_P2 = 0.13938061484e4
    _ERF_P1 = 0.50637915060e4
    _ERF_P0 = 0.29639384698e5
    _ERF_Q4 = 0.31212858877e2
    _ERF_Q3 = 0.39856963806e3
    _ERF_Q2 = 0.30231248150e4
    _ERF_Q1 = 0.13243365831e5
    _ERF_Q0 = 0.26267224157e5

    def _npu_use_compatible_gelu_v2() -> bool:
        try:
            from torch_npu.npu import are_compatible_impl_enabled

            return are_compatible_impl_enabled()
        except Exception:
            return False

    def _gelu_use_tanh_approx(approximate: str) -> bool:
        if approximate == "tanh":
            return True
        if approximate == "none":
            return not _npu_use_compatible_gelu_v2()
        raise RuntimeError(
            f"approximate argument must be either none or tanh, but got {approximate!r}."
        )

    def _erf_clip_fp32(x: Tensor) -> Tensor:
        """AscendC ErfClip: Mins(x, 3.92) then Maxs(..., -3.92)."""
        x = torch.clamp_max(x, _ERF_CLIP)
        x = torch.clamp_min(x, -_ERF_CLIP)
        return x

    def _erf_compute_p_fp32(x: Tensor, x2: Tensor) -> Tensor:
        """AscendC ErfComputeP: P(x) Horner (Muls/Adds/Mul)."""
        t = x2 * _ERF_P5
        t = t + _ERF_P4
        t = x2 * t
        t = t + _ERF_P3
        t = x2 * t
        t = t + _ERF_P2
        t = x2 * t
        t = t + _ERF_P1
        t = x2 * t
        t = t + _ERF_P0
        return x * t

    def _erf_compute_q_fp32(x2: Tensor) -> Tensor:
        """AscendC ErfComputeQ: Q(x) Horner (Adds/Mul)."""
        t = x2 + _ERF_Q4
        t = x2 * t
        t = t + _ERF_Q3
        t = x2 * t
        t = t + _ERF_Q2
        t = x2 * t
        t = t + _ERF_Q1
        t = x2 * t
        t = t + _ERF_Q0
        return t

    def _erf_pade_fp32(x: Tensor) -> Tensor:
        """AscendC ErfCompute: clip then P(x)/Q(x)."""
        x = _erf_clip_fp32(x)
        x2 = x * x
        p = _erf_compute_p_fp32(x, x2)
        q = _erf_compute_q_fp32(x2)
        return p / q

    def erf(a: Tensor) -> Tensor:
        """Match AscendC ErfImpl; fp16: cast up CAST_NONE, compute in fp32, cast down."""
        orig_dtype = a.dtype
        if orig_dtype != torch.float32:
            a = a.to(torch.float32)
        out = _erf_pade_fp32(a)
        if orig_dtype != torch.float32:
            out = out.to(orig_dtype)
        return out

    def gelu(a, approximate: str = "none"):
        """Match eager gelu; see cann/ops-nn gelu decomp."""
        orig_dtype = a.dtype
        if orig_dtype != torch.float32:
            a = a.to(torch.float32)
        if _gelu_use_tanh_approx(approximate):
            a_cube = a * a * a
            out = a / (1.0 + torch.exp(-_GELU_BETA * (a + _GELU_KAPPA * a_cube)))
        else:
            # GeluV2ErfPost: (1 + erf) * (0.5 * x)
            out = (1.0 + _erf_pade_fp32(a * _M_SQRT1_2)) * (0.5 * a)
        if orig_dtype != torch.float32:
            out = out.to(orig_dtype)
        return out

    def gelu_backward(grad: Tensor, self: Tensor, approximate: str = "none"):
        """Match eager gelu_backward; see cann/ops-nn gelu_grad decomp."""
        orig_dtype = grad.dtype
        if orig_dtype != torch.float32:
            grad = grad.to(torch.float32)
            self = self.to(torch.float32)
        if _gelu_use_tanh_approx(approximate):
            x_sq = self * self
            px = torch.exp((-_GELU_BETA + _GELU_AN * x_sq) * self)
            res0 = (_GELU_BETA + _GELU_A3 * x_sq) * self
            div = 1.0 / (1.0 + px)
            resp = px * div * res0 * div
            resp = torch.where(torch.isnan(resp), torch.zeros_like(resp), resp)
            out = grad * (resp + div)
        else:
            cdf = 0.5 * (1.0 + _erf_pade_fp32(self * _M_SQRT1_2))
            pdf = _INV_SQRT_2PI * torch.exp(self * self * -0.5)
            out = grad * (cdf + self * pdf)
        if orig_dtype != torch.float32:
            out = out.to(orig_dtype)
        return out

    def expm1(x):
        tensor = torch.exp(x) - torch.ones_like(x)
        return tensor
    register_decomposition(torch.ops.aten.expm1)(expm1)
    register_decomposition(torch.ops.aten.convolution_backward)(npu_convolution_backward)
    register_decomposition(torch.ops.aten._softmax_backward_data.default)(npu__softmax_backward_data)
    register_decomposition(torch.ops.aten.erf.default)(erf)
    register_decomposition(torch.ops.aten.gelu.default)(gelu)
    register_decomposition(torch.ops.aten.gelu_backward.default)(gelu_backward)
    # register_decomposition(torch.ops.npu.npu_rms_norm.default)(npu_rms_norm)
    # register_decomposition(torch.ops.npu.npu_rms_norm_backward.default)(npu_rms_norm_backward)
    # register_decomposition(torch.ops.npu.npu_swiglu.default)(npu_swiglu)
    # register_decomposition(torch.ops.npu.npu_swiglu_backward.default)(npu_swiglu_backward)
    # register_decomposition(torch.ops.npu.npu_rotary_mul.default)(npu_rotary_mul)
    # register_decomposition(torch.ops.npu.npu_rotary_mul_backward.default)(npu_rotary_mul_backward)


# ---------------------------------------------------------------------------
# triton_experimental backend decomposition / dispatcher overrides.
#
# Physically these used to live in
# ``torch_npu/_inductor/triton_experimental/decomposition.py``. They are grouped
# here alongside the other per-backend decomposition registrars
# (``_register_triton_decompositions`` / ``_register_mlir_dvm_decompositions``);
# the loader ``_load_triton_experimental_backend`` calls
# ``_register_triton_experimental_decompositions`` directly, so nothing runs unless
# the triton_experimental backend is actually selected.
# ---------------------------------------------------------------------------

# Keeps the PythonDispatcher Library alive for the process lifetime. Created lazily
# (call-time, not import-time) so importing this shared module under other backends
# never registers these aten dispatcher impls.
_te_python_dispatcher_lib = None


_DEFAULT_IMPLICIT_DECOMP_DISABLE_OPS = (
    'aten.upsample_nearest1d.vec', 'aten.upsample_nearest1d.default',
    'aten.upsample_nearest2d.vec', 'aten.upsample_nearest2d.default',
    'aten.upsample_nearest3d.vec', 'aten.upsample_nearest3d.default',
    'aten.upsample_bilinear2d.vec', 'aten.upsample_bilinear2d.default',
)
_DISABLED_IMPLICIT_DECOMP_OPS = set()


def disable_implicit_decomposition(disable_aten_ops=None):
    '''
    Disable implicit decomposition of some aten ops to avoid poor performance.
    '''
    target_ops = (
        set(_DEFAULT_IMPLICIT_DECOMP_DISABLE_OPS)
        if disable_aten_ops is None
        else set(disable_aten_ops)
    )
    pending_ops = target_ops - _DISABLED_IMPLICIT_DECOMP_OPS
    if not pending_ops:
        return

    for op_override in decomposition_table.keys():
        if str(op_override) in pending_ops:
            op_override.py_kernels.pop(DispatchKey.Autograd, None)
            op_override.py_kernels.pop(DispatchKey.CompositeImplicitAutograd, None)
    _DISABLED_IMPLICIT_DECOMP_OPS.update(pending_ops)


def _override_matmul_should_fold_for_npu():
    """Force `aten.matmul([S,B,E], [E,N])` to fold into a 2D `mm` on NPU.

    Upstream should_fold returns False for a non-contiguous 3D LHS (seq-first
    attention query.transpose(0,1)), routing to the pathological bmm branch that
    broadcasts the 2D weight to [S,E,N] then runs an S-batch BMM (CLIP QKV ~24x
    slower: 775us bmm vs 32us mm). Folding costs only a contiguous() copy, so fold
    any (>=3D LHS) x (<=2D RHS). NOT a blanket True: the fold branch reshapes the
    LHS to 2D and needs t2.ndim <= 2, so true batched matmuls must keep upstream.
    Patched on the module attribute (the decomposition calls it by global name).
    """
    import torch._decomp.decompositions as _decomp_mod

    orig_should_fold = _decomp_mod.should_fold

    # Idempotent: don't re-wrap if already patched (re-import / re-init).
    if getattr(orig_should_fold, "_npu_fold_3d_2d", False):
        return

    def should_fold(tensor1, tensor2, is_out):
        t1, t2 = (
            (tensor1, tensor2)
            if tensor1.ndim >= tensor2.ndim
            else (tensor2, tensor1)
        )
        # Any (>=3D LHS) x (<=2D RHS): fold regardless of contiguity (the fold
        # branch's own invariant), avoiding the upstream broadcast+bmm path.
        if t1.ndim >= 3 and t2.ndim <= 2:
            return True
        return orig_should_fold(tensor1, tensor2, is_out)

    should_fold._npu_fold_3d_2d = True
    _decomp_mod.should_fold = should_fold


def _override_softmax_backward_decomp_no_fma():
    """Replace inductor's ``_softmax_backward_data`` decomposition so it avoids
    ``inductor_prims.fma`` (materialised as prims.fma on NPU). Use the equivalent
    ``new_grad_output - output * sum_new_grad`` so the kernel stays on mul/sub."""
    from torch._inductor.decomposition import (
        decompositions as _ind_decomps,
        pw_cast_for_opmath,
    )

    @pw_cast_for_opmath
    def _softmax_backward_data_no_fma(
        grad_output: torch.Tensor,
        output: torch.Tensor,
        dim: int,
        input_dtype: torch.dtype,
    ) -> torch.Tensor:
        new_grad_output = grad_output * output
        sum_new_grad = torch.sum(new_grad_output, dim=dim, keepdim=True)
        grad_input = new_grad_output - output * sum_new_grad
        if grad_output.dtype != input_dtype:
            grad_input = grad_input.to(input_dtype)
        return grad_input.contiguous()

    _ind_decomps[aten._softmax_backward_data.default] = _softmax_backward_data_no_fma


def _override_safe_softmax_decomp():
    """Keep ``aten._safe_softmax``'s fully-masked-row guard while routing the
    plain softmax through the width router.

    ONE implementation path for every rank and width: a nonempty
    floating-point row has ``amax == -inf`` exactly when all of its elements
    are ``-inf``. ``amax`` propagates NaN, so a ``[-inf, nan]`` row yields NaN
    != -inf and stays unmasked -- identical to upstream's
    ``all(self.eq(-inf), dim)``, including on mixed ``-inf``/NaN rows.

    Reusing the row maximum (instead of upstream's ``eq`` -> ``all``) keeps the
    guard off a full-size boolean temporary and lets it CSE with the max
    reduction ``aten._softmax``'s own decomposition already computes, so for
    the Triton-fused narrow-row route the guard adds no reduction at all. For
    the wide-row aclnn route the guard is one reduction plus a pointwise
    epilogue; it cannot be gated away, because ``_safe_softmax`` takes no mask
    operand (SDPA has already added the mask into ``x``) so nothing at this
    layer can prove a row is not fully masked.

    Shapes where ``amax`` is not defined (an empty reduction axis) and
    non-floating inputs keep upstream's decomposition verbatim, as do non-NPU
    tensors (importing torch_npu must not divert their compile path, #4939).

    The optional ``dtype`` follows upstream ``torch.softmax(self, dim, dtype)``
    semantics: the guard is evaluated on the ORIGINAL input and the compute
    cast is applied afterwards, so a finite value that underflows to ``-inf``
    in a narrower compute dtype does not count as masked."""
    from .triton_experimental import config as te_cfg

    if not te_cfg.safe_softmax_aclnn_fallback:
        return

    from torch._inductor.lowering import lowerings
    from torch._decomp.decompositions import safe_softmax
    from torch.fx.experimental.symbolic_shapes import guard_or_false

    def _safe_softmax_to_softmax(x, dim, dtype=None):
        # A 0-d input must short-circuit BEFORE ``x.shape[dim]``: indexing an
        # empty shape raises IndexError here, and the upstream decomposition
        # keeps scalar semantics anyway (finite -> 1, all -inf -> 0), so rank 0
        # delegates instead of being rewritten into aclnnSoftmax.
        if not (
            x.device.type == "npu"
            and x.is_floating_point()
            and x.ndim > 0
            and guard_or_false(x.shape[dim] != 0)
        ):
            return safe_softmax(x, dim, dtype)
        masked_rows = x.amax(dim=dim, keepdim=True).eq(float("-inf"))
        if dtype is not None:
            x = x.to(dtype)
        out = aten._softmax(x, dim, False)
        return torch.where(masked_rows, torch.zeros_like(out), out)

    decompositions[aten._safe_softmax.default] = _safe_softmax_to_softmax
    decompositions.pop(aten._safe_softmax, None)
    lowerings.pop(aten._safe_softmax, None)
    lowerings.pop(aten._safe_softmax.default, None)


def _npu_multi_kernel_softmax_triton_eligible(x, dim, width, te_cfg):
    """Whether an explicit Triton multi-kernel compile can keep a plain
    softmax in the decomposed form.

    The default width router sends rows wider than
    ``softmax_aclnn_max_fuse_numel`` to aclnnSoftmax. Under explicit
    ``config.triton.multi_kernel`` that decision must only be overridden for
    the narrow persistent-reduction window where TE actually emits a legal
    persistent/non-persistent candidate pair: A5 (existing window) and the
    verified Ascend910B4 A2 capability from
    ``device_props.get_known_persistent_reduction_capability()``; otherwise
    the wide multivariate scan/perf contract is left untouched. Static-only,
    last-axis contiguous rows in fp16/bf16/fp32 within both the historical
    <=1024 row boundary and the configured persistent-reduction budget, within
    the same static RBLOCK/UB estimate as
    ``NPUTritonKernel.should_use_persistent_reduction``, and with a proven
    static positive row count > 1 matching the kernel scheduler's ``xnumel``
    gate (single-row/empty/symbolic-outer inputs keep the original aclnn
    route because no candidate pair can be generated).
    """
    try:
        from torch._inductor import config as inductor_config

        from .triton_experimental import device_props
        from .triton_experimental.persistent_reduction_limits import (
            MAX_SOFTMAX_MULTI_KERNEL_WIDTH,
            PERSISTENT_REDUCTION_MAX_BUFFERS,
            persistent_reduction_rblock,
            persistent_reduction_ub_bytes,
        )

        if x.device.type != "npu":
            return False
        if device_props.is_a5():
            ub_bytes = device_props.get_npu_ub_size_bytes()
        else:
            if not bool(getattr(inductor_config, "online_softmax", False)):
                # The A2 admission requires the online reduction produced by
                # post-grad; without it, keep the raw wide-row softmax route.
                return False
            capability = device_props.get_known_persistent_reduction_capability()
            if (
                not capability.supported
                or capability.ub_bytes is None
                or capability.ub_bytes <= 0
            ):
                return False
            ub_bytes = capability.ub_bytes
        if not getattr(te_cfg, "enable_persistent_reduction", False):
            return False
        if getattr(inductor_config, "batch_invariant", False):
            return False
        max_r = getattr(te_cfg, "persistent_reduction_max_rnumel", 0)
        if not isinstance(max_r, int) or max_r <= 0:
            return False
        # Historical wide-row aclnn boundary (rows >1024 stay on aclnn) plus
        # the live persistent-reduction budget.
        if width <= 0 or width > min(MAX_SOFTMAX_MULTI_KERNEL_WIDTH, max_r):
            return False
        r_block = persistent_reduction_rblock(width)
        if r_block > max_r:
            return False
        # Decomposition runs before reduction nodes are fused/known, so use
        # the 5-buffer upper bound (covers multi-node Welford/softmax) rather
        # than the scheduler's 4-buffer single-node estimate.
        if (
            persistent_reduction_ub_bytes(
                r_block, PERSISTENT_REDUCTION_MAX_BUFFERS
            )
            > ub_bytes
        ):
            return False
        ndim = x.dim()
        if ndim < 1 or not isinstance(dim, int) or not (-ndim <= dim < ndim):
            return False
        last_dim = dim if dim >= 0 else ndim + dim
        if last_dim != ndim - 1:
            return False
        sizes = x.size()
        width_val = sizes[last_dim]
        if not isinstance(width_val, int) or isinstance(width_val, bool):
            return False
        if width_val != width:
            return False
        # Prove the scheduler's xnumel > 1 condition from the static outer
        # extents; zero/one/unknown outer extent cannot produce both candidates.
        rows = 1
        for idx, size in enumerate(sizes):
            if idx == last_dim:
                continue
            if not isinstance(size, int) or isinstance(size, bool):
                return False
            if size <= 0:
                return False
            rows *= size
        if rows <= 1:
            return False
        if not x.is_contiguous():
            return False
        if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            return False
        return True
    except Exception:
        log.debug(
            "multi-kernel softmax eligibility check failed; keeping aclnn route",
            exc_info=True,
        )
        return False


def _override_plain_softmax_width_decomp():
    """Route plain ``aten._softmax`` by reduction width at decomposition time.

    Upstream lowers softmax purely through its decomposition (amax/exp/sum
    fused by the scheduler into a persistent-reduction kernel). Rows wider
    than the persistent-reduction budget lose that eligibility while TE keeps
    ``split_reductions`` off, degrading to a serial per-row scan — 2.5-2.8x
    slower than aclnnSoftmax at vocab widths (30k/50k, msprof on 910B2).
    ``_softmax.default`` is a leaf op (direct NPU kernel = aclnnSoftmax, no
    C++ composite key), so for wide rows emit it as a RAW node — temporarily
    lifting this wrapper out of the decomposition tables the tracer consults —
    and the node survives tracing; the fallback lowering installed below then
    routes it to aclnnSoftmax at runtime. Narrow rows keep the upstream
    decomposition verbatim (fusion with neighbours is profitable,
    BertForMaskedLM). Dynamic/symbolic widths fall back to the upstream
    decomposition (conservative). Device-gated: non-NPU tensors always take
    the upstream decomposition so importing torch_npu cannot divert their
    compile path (same gate as the native_dropout override, #4939)."""
    from .triton_experimental import config as te_cfg

    orig = decompositions.get(aten._softmax.default)
    if orig is None:
        return

    def _softmax_width_routed(x, dim, half_to_float=False):
        # Non-NPU tensors keep the upstream decomposition; wide-row aclnn
        # direct-dispatch is an NPU-only optimization (device gate follows
        # the native_dropout override, #4939).
        if x.device.type != "npu":
            return orig(x, dim, half_to_float)
        bound = te_cfg.softmax_aclnn_max_fuse_numel
        if bound > 0:
            try:
                sizes = x.size()
                width = sizes[dim if dim >= 0 else len(sizes) + dim]
            except Exception:
                width = None
            if isinstance(width, int) and width > bound:
                # Explicit multi-kernel compilation needs the decomposed op so
                # persistent/non-persistent Triton candidates are generated and
                # benchmarked, but only inside the narrow persistent window
                # (A5 and the verified Ascend910B4 A2 capability) that can
                # actually produce both candidates; every other row keeps the
                # historical wide-row aclnn route.
                from torch._inductor import config as inductor_config

                if inductor_config.triton.multi_kernel and (
                    _npu_multi_kernel_softmax_triton_eligible(
                        x, dim, width, te_cfg
                    )
                ):
                    return orig(x, dim, half_to_float)
                # Emit a raw _softmax.default node: without a table entry the
                # tracer keeps the leaf op intact (decompose() likewise
                # returns NotImplemented for it). Lift the wrapper out of
                # every table the tracer consults — the proxy mode's own
                # decomposition_table (the snapshot AOT built the mode with),
                # plus the live dict and select_decomp_table() — and restore
                # them once the node is traced.
                from torch._inductor.decomposition import select_decomp_table
                from torch.fx.experimental.proxy_tensor import get_proxy_mode
                tables = {id(decompositions): decompositions,
                          id(t := select_decomp_table()): t}
                try:
                    mode = get_proxy_mode()
                except Exception:
                    mode = None
                if mode is not None:
                    mt = getattr(mode, "decomposition_table", None)
                    if mt is not None:
                        tables[id(mt)] = mt
                saved = {}
                try:
                    for tbl in tables.values():
                        saved[id(tbl)] = tbl.pop(aten._softmax.default, None)
                    return aten._softmax(x, dim, half_to_float)
                finally:
                    for tbl in tables.values():
                        s = saved.get(id(tbl))
                        if s is not None:
                            tbl[aten._softmax.default] = s
        return orig(x, dim, half_to_float)

    decompositions[aten._softmax.default] = _softmax_width_routed

    # Wide-row raw nodes reach lowering with no entry of their own; unknown-op
    # handling calls make_fallback, which asserts against an op having BOTH a
    # fallback and a decomposition (we keep the decomposition for narrow
    # rows). Install the fallback lowering directly — narrow rows are always
    # decomposed at trace time and never consume it.
    from torch._inductor.lowering import lowerings, fallback_handler
    lowerings[aten._softmax.default] = fallback_handler(
        aten._softmax.default, add_to_fallback_set=True
    )


def _override_gelu_decomp():
    # Align default Inductor gelu with cann/ops-nn gelu decomp
    from torch._inductor.decomposition import decompositions as _ind_decomps

    _GELU_BETA = 1.595769121605730711759
    _GELU_KAPPA = 0.044715
    _GELU_AN = -0.0713548162726002527220
    _GELU_A3 = 0.2140644488178007
    _M_SQRT1_2 = 0.70710678118654752440
    _INV_SQRT_2PI = 0.3989422804

    _ERF_CLIP = 3.92
    _ERF_P5 = 0.053443748819
    _ERF_P4 = 0.75517016694e1
    _ERF_P3 = 0.10162808918e3
    _ERF_P2 = 0.13938061484e4
    _ERF_P1 = 0.50637915060e4
    _ERF_P0 = 0.29639384698e5
    _ERF_Q4 = 0.31212858877e2
    _ERF_Q3 = 0.39856963806e3
    _ERF_Q2 = 0.30231248150e4
    _ERF_Q1 = 0.13243365831e5
    _ERF_Q0 = 0.26267224157e5

    def _use_compatible_gelu_v2() -> bool:
        try:
            from torch_npu.npu import are_compatible_impl_enabled

            return are_compatible_impl_enabled()
        except Exception:
            return False

    def _use_tanh_approx(approximate: str) -> bool:
        if approximate == "tanh":
            return True
        if approximate == "none":
            return not _use_compatible_gelu_v2()
        raise RuntimeError(
            f"approximate argument must be either none or tanh, but got {approximate!r}."
        )

    def _erf_clip_fp32(x: torch.Tensor) -> torch.Tensor:
        """AscendC ErfClip: Mins(x, 3.92) then Maxs(..., -3.92)."""
        x = torch.clamp_max(x, _ERF_CLIP)
        x = torch.clamp_min(x, -_ERF_CLIP)
        return x

    def _erf_compute_p_fp32(x: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """AscendC ErfComputeP: P(x) Horner (Muls/Adds/Mul)."""
        t = x2 * _ERF_P5
        t = t + _ERF_P4
        t = x2 * t
        t = t + _ERF_P3
        t = x2 * t
        t = t + _ERF_P2
        t = x2 * t
        t = t + _ERF_P1
        t = x2 * t
        t = t + _ERF_P0
        return x * t

    def _erf_compute_q_fp32(x2: torch.Tensor) -> torch.Tensor:
        """AscendC ErfComputeQ: Q(x) Horner (Adds/Mul)."""
        t = x2 + _ERF_Q4
        t = x2 * t
        t = t + _ERF_Q3
        t = x2 * t
        t = t + _ERF_Q2
        t = x2 * t
        t = t + _ERF_Q1
        t = x2 * t
        t = t + _ERF_Q0
        return t

    def _erf_pade_fp32(x: torch.Tensor) -> torch.Tensor:
        """AscendC ErfCompute: clip then P(x)/Q(x)."""
        x = _erf_clip_fp32(x)
        x2 = x * x
        p = _erf_compute_p_fp32(x, x2)
        q = _erf_compute_q_fp32(x2)
        return p / q

    def _erf(a: torch.Tensor) -> torch.Tensor:
        """Floating dtypes stay on the lowering path; integral/bool take PADE in fp32."""
        if a.dtype.is_floating_point:
            return NotImplemented
        return _erf_pade_fp32(a.to(torch.float32))
    _ind_decomps[aten.erf.default] = _erf

    def _expm1(x: torch.Tensor) -> torch.Tensor:
        """f16/bf16/bool stay on the lowering path; other dtypes take the exp-1
        decomposition (ATen promotes the output to float32, matching eager).
        bool must not take exp-1: ones_like keeps the bool dtype and ATen
        sub_check rejects bool operands during fake-tensor propagation."""
        if x.dtype in (torch.float16, torch.bfloat16, torch.bool):
            return NotImplemented
        return torch.exp(x) - torch.ones_like(x)
    _ind_decomps[aten.expm1.default] = _expm1

    def _gelu(x: torch.Tensor, approximate: str = "none"):
        orig_dtype = x.dtype
        if orig_dtype != torch.float32:
            x = x.to(torch.float32)
        if _use_tanh_approx(approximate):
            x_cubed = x * x * x
            out = x / (1.0 + torch.exp(-_GELU_BETA * (x + _GELU_KAPPA * x_cubed)))
        else:
            # GeluV2ErfPost: (1 + erf) * (0.5 * x)
            out = (1.0 + _erf_pade_fp32(x * _M_SQRT1_2)) * (0.5 * x)
        if orig_dtype != torch.float32:
            out = out.to(orig_dtype)
        return out

    def _gelu_backward(grad: torch.Tensor, self: torch.Tensor, approximate: str = "none"):
        orig_dtype = grad.dtype
        if orig_dtype != torch.float32:
            grad = grad.to(torch.float32)
            self = self.to(torch.float32)
        if _use_tanh_approx(approximate):
            x_sq = self * self
            px = torch.exp((-_GELU_BETA + _GELU_AN * x_sq) * self)
            res0 = (_GELU_BETA + _GELU_A3 * x_sq) * self
            div = 1.0 / (1.0 + px)
            resp = px * div * res0 * div
            resp = torch.where(torch.isnan(resp), torch.zeros_like(resp), resp)
            out = grad * (resp + div)
        else:
            cdf = 0.5 * (1.0 + _erf_pade_fp32(self * _M_SQRT1_2))
            pdf = _INV_SQRT_2PI * torch.exp(self * self * -0.5)
            out = grad * (cdf + self * pdf)
        if orig_dtype != torch.float32:
            out = out.to(orig_dtype)
        return out

    _ind_decomps[aten.gelu.default] = _gelu
    _ind_decomps[aten.gelu_backward.default] = _gelu_backward

def _override_rms_norm_decomp():
    from torch._inductor.decomposition import decompositions as _ind_decomps

    def npu_rms_norm(
        x: torch.Tensor,
        weight: torch.Tensor,
        epsilon=1e-6
    ) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        rsqrt = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + epsilon)
        output = (x * rsqrt * weight).to(dtype)
        return output, rsqrt

    def npu_rms_norm_backward(grad_output: torch.Tensor,
                              x: torch.Tensor,
                              weight: torch.Tensor,
                              rsqrt: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        dx = (grad_output * weight - x * rsqrt * (grad_output * weight * x * rsqrt).mean(-1, keepdim=True)) * rsqrt
        # gamma is broadcast over every dim except the last, so its gradient must
        # reduce over all leading dims. sum(0) only handles rank-2 input and
        # leaves the middle dims un-reduced for rank>2 (shape mismatch vs the op).
        reduce_dims = tuple(range(grad_output.dim() - 1))
        dgamma = (grad_output * x * rsqrt).sum(reduce_dims, keepdim=False)
        # FP32 rsqrt promotes dx, but npu_rms_norm_backward returns dx in x's dtype.
        return dx.to(x.dtype), dgamma

    _ind_decomps[npu.npu_rms_norm.default] = npu_rms_norm
    _ind_decomps[npu.npu_rms_norm_backward.default] = npu_rms_norm_backward


def _override_kl_div_backward_decomp():
    """Fuse the KLDiv backward instead of falling back to the private ops.

    op-plugin overrides ``aten::kl_div`` for PrivateUse1 and registers an
    explicit autograd formula, so the grad graph carries
    ``npu.kl_div_backward`` / ``npu.kl_div_target_backward`` as leaf nodes with
    no upstream lowering. Decomposing them into the same primitives upstream
    autograd would use when differentiating the CompositeImplicitAutograd
    ``aten::kl_div`` composite (``Loss.cpp``: ``xlogy(t,t) - t*x``, or
    ``exp(t)*(t-x)`` when ``log_target``) lets both gradients be computed in one
    Triton kernel, and removes the need for a Meta kernel on the target-grad op.

    Two details are load-bearing and were established on device, not assumed:

    * Accumulation ORDER. Putting the ``- t*x`` contribution first -- the order
      autograd itself accumulates, since the ``sub`` node's backward runs before
      ``xlogy``'s -- is what makes the result bitwise equal to the native op.
      ``part + g*t/t - g*x`` differs on 1/6 elements by 7.45e-09 for
      float32/mean/log_target=False.
    * fp32 opmath for fp16/bf16. Without it the fp16 ``log_target=False``
      (xlogy) branch differs from eager: grad_target 3/6 maxabs=4.88e-04
      (reduction=none) and 2/6 maxabs=6.10e-05 (mean).

    Zero/negative-target and NaN semantics follow upstream exactly: at
    ``target == 0`` the ``xlogy`` self-grad is masked to 0 while ``g*t/t``
    yields NaN, which is what the native op produces as well.
    """
    from torch._inductor.decomposition import (
        decompositions as _ind_decomps,
        fast_random_decomps,
    )

    _MEAN = 1

    def _numel(shape):
        n = 1
        for d in shape:
            n *= d
        return n

    def _up(t):
        if t.dtype in (torch.float16, torch.bfloat16):
            return t.to(torch.float32)
        return t

    def _grad_elem(grad_output, out_shape, reduction):
        g = grad_output
        if g.shape != out_shape:
            g = g.expand(out_shape)
        if reduction == _MEAN:
            g = g / _numel(out_shape)
        return g

    def _reduce_to(res, shape, dtype):
        if tuple(res.shape) != tuple(shape):
            res = res.sum_to_size(shape)
        return res.to(dtype)

    def kl_div_backward(grad_output, self, target, reduction=_MEAN, log_target=False):
        out_shape = torch.broadcast_shapes(self.shape, target.shape)
        g = _grad_elem(_up(grad_output), out_shape, reduction)
        t = _up(target)
        res = -(g * torch.exp(t)) if log_target else -(g * t)
        return _reduce_to(res, self.shape, self.dtype)

    def kl_div_target_backward(grad_output, self, target, reduction=_MEAN, log_target=False):
        out_shape = torch.broadcast_shapes(self.shape, target.shape)
        g = _grad_elem(_up(grad_output), out_shape, reduction)
        x = _up(self)
        t = _up(target)
        if log_target:
            # out = exp(t) * (t - x): exp-grad part + sub-grad part
            res = g * (t - x) * torch.exp(t) + g * torch.exp(t)
        else:
            # out = xlogy(t, t) - t * x; see the accumulation-order note above
            part = torch.xlogy(g, t).masked_fill((t == 0.) & (t <= 0.), 0.)
            res = (-(g * x) + part) + g * t / t
        return _reduce_to(res, target.shape, target.dtype)

    _ind_decomps[npu.kl_div_backward.default] = kl_div_backward
    _ind_decomps[npu.kl_div_target_backward.default] = kl_div_target_backward
    # select_decomp_table() returns fast_random_decomps() when fallback_random is
    # off, and that is functools.cache'd over a snapshot of `decompositions`;
    # clear it so these entries are visible to the tracer.
    fast_random_decomps.cache_clear()


def _override_native_dropout_decomp():
    """Override aten.native_dropout / native_dropout_backward for NPU. The core
    aten decomposition produces a bool mask, but this CANN's dropout backward
    (aclnnDropoutDoMask) rejects DT_BOOL and needs the packed uint8 bitmask from
    npu._npu_dropout. Forward calls _npu_dropout for training p∈(0,1); backward
    routes packed masks to npu.npu_dropout_backward and bool masks to the math
    form (grad * mask * scale).

    Device-gated: non-NPU inputs delegate to the vanilla-torch decomposition
    captured before the override, so importing torch_npu._inductor cannot
    divert a CPU graph onto private npu kernels (#4939)."""
    from torch._inductor.decomposition import decompositions as _ind_decomps
    from torch._decomp.decompositions_for_rng import extra_random_decomps

    # Snapshot the vanilla-torch entries that non-NPU inputs delegate to.  The
    # forward base-table entry is None (vanilla inductor carries no
    # aten.native_dropout forward decomp -- it lives in extra_random_decomps),
    # so the gate returns NotImplemented there.  Re-applying on a backend
    # switch just chains the snapshots, terminating at the vanilla entry.
    vanilla_ind_dropout = _ind_decomps.get(aten.native_dropout.default)
    vanilla_ind_dropout_backward = _ind_decomps.get(aten.native_dropout_backward.default)
    vanilla_rng_dropout = extra_random_decomps.get(aten.native_dropout.default)

    def _is_npu(tensor) -> bool:
        # Gate is "non-npu, do not touch" -- no device whitelist to extend.
        return isinstance(tensor, torch.Tensor) and tensor.device.type == "npu"

    def native_dropout(input: torch.Tensor, p: float, train: Optional[bool]):
        if not _is_npu(input):
            if vanilla_ind_dropout is None:
                return NotImplemented
            return vanilla_ind_dropout(input, p, train)
        dropout_train = True if train is None else train
        if p == 0 or not dropout_train:
            mask = torch.ones_like(input, dtype=torch.bool)
            return input.clone(), mask
        if p == 1:
            output = torch.zeros_like(input)
            mask = torch.zeros_like(input, dtype=torch.bool)
            return output, mask
        # _npu_dropout returns (result, packed uint8 mask)
        return torch.ops.npu._npu_dropout(input, p)

    def native_dropout_backward(grad_output: torch.Tensor, mask: torch.Tensor, scale: float):
        if not _is_npu(grad_output):
            if vanilla_ind_dropout_backward is None:
                return NotImplemented
            return vanilla_ind_dropout_backward(grad_output, mask, scale)
        # aten.native_dropout_backward's third arg is scale = 1 / (1 - p),
        # while npu.npu_dropout_backward expects p. Fast paths match
        # NativeDropoutKernelNpuOpApi.cpp.
        p = 1.0 if scale == 0.0 else (1.0 - 1.0 / scale)
        if p == 0:
            return grad_output.clone()
        if p == 1:
            return torch.zeros_like(grad_output)
        if tuple(mask.shape) == tuple(grad_output.shape):
            return grad_output * mask.to(dtype=grad_output.dtype) * scale
        # The packed uint8 mask from _npu_dropout is bit-packed in the C-order
        # memory traversal of the dropout input, while aclnnDropoutDoMask
        # unpacks it in the grad's physical traversal order.  A grad whose
        # physical layout differs (e.g. an FX-level permute view kept by
        # inductor as a stride-only reinterpretation) silently misaligns the
        # mask bits and corrupts the gradients.  Materialize the grad to
        # contiguous so both sides traverse in the same order.  No-op when the
        # grad is already contiguous.
        grad_output = grad_output.contiguous()
        return torch.ops.npu.npu_dropout_backward(grad_output, mask, p)

    def native_dropout_fast_random(input: torch.Tensor, p: float, train: Optional[bool]):
        if not _is_npu(input):
            if vanilla_rng_dropout is None:
                return NotImplemented
            return vanilla_rng_dropout(input, p, train)
        return native_dropout(input, p, train)

    # Marker attribute so tests detect the override without string-matching
    # __module__ (which goes stale if this module is moved or renamed).
    native_dropout._npu_decomp_override = True
    native_dropout_backward._npu_decomp_override = True
    native_dropout_fast_random._npu_decomp_override = True

    _ind_decomps[aten.native_dropout.default] = native_dropout
    _ind_decomps[aten.native_dropout_backward.default] = native_dropout_backward
    # select_decomp_table() uses fast_random_decomps() =
    # {**decompositions, **extra_random_decomps}. Since extra_random_decomps
    # contains aten.native_dropout, it would otherwise override _ind_decomps and
    # keep emitting inductor_random_default + bool gt masks.
    extra_random_decomps[aten.native_dropout.default] = native_dropout_fast_random


def _register_upsample_bilinear2d_vec_dispatcher():
    """Route the vec overload to the native NPU-compatible default overload."""
    # _load_backend() re-runs on backend switches; this dispatcher
    # registration is process-global and torch library rejects a second
    # py_impl for the same op + key, so only register once per process.
    if getattr(_register_upsample_bilinear2d_vec_dispatcher, "_done", False):
        return
    from torch._decomp.decompositions import upsample_compute_output_size

    def upsample_bilinear2d_vec(
        input, output_size, align_corners, scale_factors
    ):
        osize = upsample_compute_output_size(
            input.size(), output_size, scale_factors
        )
        scales = scale_factors if scale_factors else (None, None)
        return aten.upsample_bilinear2d.default(
            input, osize, align_corners, scales[0], scales[1]
        )

    for dispatch_key in (DispatchKey.Autograd, DispatchKey.CompositeImplicitAutograd):
        aten.upsample_bilinear2d.vec.py_impl(dispatch_key)(
            upsample_bilinear2d_vec
        )
    _register_upsample_bilinear2d_vec_dispatcher._done = True


def _npu_rng_gate():
    """Device-gate the philox-fed RNG decompositions for NPU (issue 5249).

    The NPU generator is not philox-replayable, so compiled dropout-family
    masks diverge from eager: npu inputs return ``NotImplemented`` to land on
    the eager aclnn fallback (bit-exact).  These tables are process-global
    (opinfo CPU/NPU variants share one process), so non-npu inputs pass
    through the original decomposition rather than a table edit.
    """
    from torch._inductor.decomposition import decompositions
    from torch._decomp.decompositions_for_rng import extra_random_decomps
    from torch._inductor.lowering import fallback_handler, lowerings

    aten = torch.ops.aten

    rng_packets = [
        aten.uniform,
        aten.uniform_,
        aten.rrelu_with_noise,
        aten.rrelu_with_noise_,
        aten.rrelu_with_noise_functional,
        # dropout-family masks build on aten.bernoulli; its core
        # decomposition (rand + lt) is their philox entry point.
        aten.bernoulli,
    ]

    def _first_tensor(args, kwargs):
        for arg in args:
            if isinstance(arg, torch.Tensor):
                return arg
        for arg in kwargs.values():
            if isinstance(arg, torch.Tensor):
                return arg
        return None

    def _gate(orig):
        @functools.wraps(orig)
        def gated(*args, **kwargs):
            tensor_arg = _first_tensor(args, kwargs)
            if tensor_arg is not None and tensor_arg.device.type == "npu":
                return NotImplemented
            return orig(*args, **kwargs)

        gated._npu_rng_gate = True
        return gated

    for table in (decompositions, extra_random_decomps):
        for packet in rng_packets:
            if not hasattr(packet, "overloads"):
                continue
            for overload in packet.overloads():
                op = getattr(packet, overload)
                orig = table.get(op)
                if orig is not None and not hasattr(orig, "_npu_rng_gate"):
                    table[op] = _gate(orig)

    # Strict mode (implicit_fallbacks=False) needs a lowering for the surviving
    # aten op; only bernoulli.default lacks one upstream.  Register it directly
    # in lowerings (not make_fallback(), which mutates CPU-visible global tables).
    for op in (aten.bernoulli.default,):
        if op not in lowerings:
            lowerings[op] = fallback_handler(op, add_to_fallback_set=False)


def _binary_cross_entropy_with_logits_inductor(
    self, target, weight=None, pos_weight=None, reduction=1
):
    from torch._decomp.decompositions import binary_cross_entropy_with_logits

    return binary_cross_entropy_with_logits(self, target, weight, pos_weight, reduction)


def _binary_cross_entropy_with_logits_backward_inductor(
    grad_output, self, target, weight_opt, pos_weight_opt, reduction
):
    from torch._decomp.decompositions import pw_cast_for_opmath

    @pw_cast_for_opmath
    def backward(grad_output, self, target, weight, pos_weight):
        if pos_weight is None:
            grad_input = self.sigmoid() - target
        else:
            positive_target = pos_weight * target
            grad_input = (positive_target + 1 - target) * self.sigmoid() - positive_target
        grad_input = grad_input * grad_output
        if weight is not None:
            grad_input = grad_input * weight
        if reduction == 1:
            grad_input = grad_input / self.numel()
        return grad_input

    return backward(grad_output, self, target, weight_opt, pos_weight_opt).to(target.dtype)


def _override_isclose_decomp():
    """Override aten.isclose.default with the functional form of its
    CompositeImplicitAutograd implementation.

    The C++ CIA implementation (aten/src/ATen/native/TensorCompare.cpp)
    accumulates the boolean lanes with in-place ``bitwise_and_`` /
    ``bitwise_or_``, so letting AOT trace through it produces a graph that
    aot_autograd rejects ("expected to have an entirely functional graph").
    Excluding the op from decomposition and routing it through an explicit
    fallback keeps compiles working, but turns isclose into an opaque node
    that cuts the pointwise/reduction fusion boundary around it.

    This override mirrors the Python reference ``torch._refs.isclose``:
    the dtype / rtol / atol validation, the ``equal_nan`` NaN pairing gated
    on float-or-complex inputs, the zero-tolerance short-circuit (an
    int-to-float lift with ``rtol == atol == 0`` would otherwise report
    ``2**30`` equal to ``2**30 + 1`` for int64), and the default-dtype lift
    for operands that are neither floating point nor complex -- complex
    operands keep their dtype, the reference only lifts integer/bool
    inputs. Only the two in-place accumulators are replaced, by functional
    ``bitwise_and`` / ``bitwise_or``.

    Non-NPU tensors never reach this override's math. ``aten.isclose`` is
    CompositeImplicitAutograd and upstream registers no decomposition for
    it anywhere (``torch._refs`` deliberately does not), so a CPU trace
    decomposes the op through its C++ composite during fake-tensor tracing
    and inductor fuses the resulting formula: with torch_npu imported the
    generated code stays that same fused kernel, with no ``aten.isclose``
    leaf and no fallback site (#4939). The device gate below is the belt
    for the path where this table entry is consulted with non-NPU tensors
    (a mixed-device graph compiled by this backend): it lifts the entry
    out of every table the tracer consults and re-dispatches the raw op,
    which traces through the C++ composite exactly as upstream does.
    """
    from torch._inductor.decomposition import decompositions as _ind_decomps


    def _isclose(self, other, rtol=1e-05, atol=1e-08, equal_nan=False):
        if self.device.type != "npu" or self.is_complex() or other.is_complex():
            # Keep the upstream trace for non-NPU tensors and for complex
            # operands: temporarily lift this entry out of every
            # decomposition table the tracer consults (the live dict,
            # select_decomp_table(), and the proxy mode's snapshot) so the
            # raw op below falls through to its CompositeImplicitAutograd
            # composite -- the same sub-op formula a CPU trace produces
            # without this entry -- then restore.
            # For complex the constraint is a capability boundary, not a
            # device one: aclnnIsClose has no DT_COMPLEX64 kernel (see
            # agent_space/opinfo/CONSTRAINTS.md), and computing the
            # comparison out of eq/abs/le sub-ops here would be exactly the
            # self-assembled compensation that boundary forbids. Complex
            # operands therefore keep the pre-override behaviour (the
            # in-place composite trace that AOT rejects) instead of gaining
            # a new capability through this formula. Same device gate as the
            # native_dropout / softmax overrides.
            from torch._inductor.decomposition import select_decomp_table
            from torch.fx.experimental.proxy_tensor import get_proxy_mode

            tables = {id(_ind_decomps): _ind_decomps}
            t = select_decomp_table()
            tables[id(t)] = t
            try:
                mode = get_proxy_mode()
            except Exception:
                mode = None
            if mode is not None:
                mt = getattr(mode, "decomposition_table", None)
                if mt is not None:
                    tables[id(mt)] = mt
            saved = {}
            try:
                for tbl in tables.values():
                    saved[id(tbl)] = tbl.pop(aten.isclose.default, None)
                return aten.isclose(self, other, rtol, atol, equal_nan)
            finally:
                for tbl in tables.values():
                    s = saved.get(id(tbl))
                    if s is not None:
                        tbl[aten.isclose.default] = s

        # Mirror torch._refs._check_close_args: reject mixed dtypes and
        # non-negative-tolerances instead of silently type-promoting. The
        # predicate must be the ATen form (``rtol >= 0`` negated), NOT
        # ``rtol < 0``: a NaN tolerance fails every comparison, so ``< 0``
        # is False for it and would let it through, while ATen's
        # TORCH_CHECK(rtol >= 0, ...) rejects it.
        if self.dtype != other.dtype:
            raise RuntimeError(
                f"torch.isclose: Attempting to compare tensors of different "
                f"dtypes {self.dtype} and {other.dtype}!"
            )
        if not (rtol >= 0):
            raise RuntimeError(
                f"torch.isclose: rtol must be greater than or equal to "
                f"zero, but got {rtol}!"
            )
        if not (atol >= 0):
            raise RuntimeError(
                f"torch.isclose: atol must be greater than or equal to "
                f"zero, but got {atol}!"
            )

        a, b = self, other
        eq = torch.eq(a, b)
        if equal_nan and (a.is_floating_point() or a.is_complex()):
            eq = torch.bitwise_or(
                eq, torch.bitwise_and(torch.isnan(a), torch.isnan(b))
            )
        # Zero tolerances degenerate to an equality check; short-circuit so
        # the int-to-float lift below cannot produce false positives.
        if rtol == 0 and atol == 0:
            return eq
        if not a.is_floating_point() and not a.is_complex():
            a = a.to(torch.get_default_dtype())
            b = b.to(torch.get_default_dtype())
        tol = torch.add(torch.abs(torch.mul(b, rtol)), atol)
        diff = torch.abs(torch.sub(a, b))
        finite = torch.bitwise_and(
            torch.eq(diff, diff), torch.ne(torch.abs(diff), float("inf"))
        )
        return torch.bitwise_or(eq, torch.bitwise_and(finite, torch.le(diff, tol)))

    _ind_decomps[aten.isclose.default] = _isclose

    # This override removes aten.isclose.default from both the exclusion
    # list and EXPLICIT_FALLBACK_LIST, so make_fallback no longer registers
    # it (and would in any case assert against an op having BOTH a fallback
    # and a decomposition). Keep the strict-mode registration the fallback
    # list used to provide by installing the lowering directly, as the
    # softmax override does: decomposed traces never emit the leaf, but a
    # trace region that skips this decomposition (implicit_fallbacks=False)
    # still lowers instead of erroring with MissingOperatorWithoutDecomp.
    from torch._inductor.lowering import fallback_handler, lowerings

    lowerings[aten.isclose.default] = fallback_handler(
        aten.isclose.default, add_to_fallback_set=True
    )


def _register_triton_experimental_decompositions():
    """Install all triton_experimental decomposition-table overrides and prune the
    exclusion list. Called directly by ``_load_triton_experimental_backend``.

    Mirrors the original in-order sequence: install the aten dispatcher impls,
    remove the fallback-preferred decompositions, clear the ``fast_random_decomps``
    lru cache (materialised with the old table), then install each override and
    clear the cache again so ``select_decomp_table`` rebuilds from the new table.
    """
    npu_decomps_to_exclude = [
        aten.convolution_backward,
        aten.native_dropout,
        aten.max_pool2d_with_indices,
        aten.max_pool2d_with_indices_backward,
        # adaptive_max_pool2d decomposes (evenly-divisible case) into
        # max_pool2d_with_indices, whose NPU op-plugin returns an int8 bit-mask
        # (aclnnMaxPool2dWithMask) instead of the aten-contract int64 argmax --
        # leaking an internal fwd/bwd repr through a public op. Keep adaptive
        # un-decomposed so it falls back to its own aclnnAdaptiveMaxPool2d (int64).
        aten.adaptive_max_pool2d,
        aten.embedding,
        aten.embedding_dense_backward,
        aten.expm1,
        aten.reflection_pad2d,
        aten.reflection_pad2d_backward,
        aten.upsample_bilinear2d,
        aten.upsample_bilinear2d_backward,
    ]
    # On A5 (910_95), let these ops go through decomposition instead of
    # falling back, so drop them from the exclusion list.
    a5_decomps_to_include = [
        aten.embedding,
        aten.embedding_dense_backward,
    ]
    from .triton_experimental import device_props as _device_props
    if _device_props.is_a5():
        for op in a5_decomps_to_include:
            npu_decomps_to_exclude.remove(op)

    disable_implicit_decomposition()
    _register_upsample_bilinear2d_vec_dispatcher()
    remove_decompositions(decompositions, npu_decomps_to_exclude)

    # Also remove from fast_random_decomps cache (used by select_decomp_table
    # when config.fallback_random=False). The lru_cache means the dict may
    # already be materialized with the old decompositions.
    from torch._inductor.decomposition import fast_random_decomps
    fast_random_decomps.cache_clear()

    _override_matmul_should_fold_for_npu()
    _override_softmax_backward_decomp_no_fma()
    _override_safe_softmax_decomp()
    _override_plain_softmax_width_decomp()
    _override_gelu_decomp()
    _override_rms_norm_decomp()
    _override_kl_div_backward_decomp()
    _override_native_dropout_decomp()
    _override_isclose_decomp()
    decompositions[aten.binary_cross_entropy_with_logits.default] = _binary_cross_entropy_with_logits_inductor
    decompositions[npu.npu_binary_cross_entropy_with_logits_backward.default] = (
        _binary_cross_entropy_with_logits_backward_inductor
    )

    decompositions[aten._batch_norm_with_update.default] = _batch_norm_with_update_inductor
    decompositions[aten._batch_norm_with_update_functional.default] = functools.partial(
        _batch_norm_with_update_inductor, functional=True
    )
    for op in (aten.native_batch_norm.default, aten._native_batch_norm_legit.default):
        decompositions[op] = _native_batch_norm_inductor
    decompositions[aten._native_batch_norm_legit.no_stats] = (
        lambda input, weight, bias, training, momentum, eps: _native_batch_norm_inductor(
            input, weight, bias, None, None, training, momentum, eps
        )
    )
    decompositions[aten._native_batch_norm_legit_functional.default] = functools.partial(
        _native_batch_norm_inductor, functional=True
    )
    decompositions[aten.native_batch_norm_backward.default] = _native_batch_norm_backward_inductor

    _npu_rng_gate()

    # Default backend registers matmul_backward; TE must reuse it, otherwise
    # TE strict mode raises MissingOperatorWithoutDecomp on matmul grad.
    if aten.matmul_backward.default not in decompositions:
        register_decomposition([aten.matmul_backward.default])(
            _matmul_backward_inductor
        )

    fast_random_decomps.cache_clear()
