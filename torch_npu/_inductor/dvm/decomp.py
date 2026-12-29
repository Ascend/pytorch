import struct
from typing import Optional

import torch
from torch import Tensor
from torch._C import DispatchKey
from torch._decomp import get_decompositions, remove_decompositions
from torch._decomp.decompositions import (
    compute_only_pw_cast_for_opmath,
    native_batch_norm_helper,
    native_layer_norm_backward,
)
from torch._inductor import decomposition as inductor_decomp
from torch._inductor import inductor_prims
from torch._inductor.decomposition import pw_cast_for_opmath
from torch._refs import native_layer_norm
from torch_npu.utils._dynamo import run_once

from . import config as dvm_config, is_ascend950
from ..decomposition import _native_batch_norm_backward_inductor

aten = torch.ops.aten

# Operators whose decompositions DVM overrides by default.
dvm_decomp = [
    aten._native_batch_norm_legit_no_training.default,
    aten._softmax_backward_data.default,
    aten.erf.default,
    aten.sigmoid.default,
    aten.silu.default,
    aten.silu_backward.default,
    aten.gelu_backward.default,
    aten.gelu.default,
    aten.native_batch_norm_backward.default,
    aten.tanh.default,
    torch.ops.npu.npu_rms_norm.default,
]

decomps_to_exclude_npu = [
    *dvm_decomp,
    aten.lerp.Scalar,
    aten.lerp.Tensor,
    aten.round.decimals,
    aten.reflection_pad1d_backward,
    aten.reflection_pad3d_backward,
    aten._batch_norm_no_update,
    aten._batch_norm_with_update,
    aten._batch_norm_with_update_functional,
    aten._log_softmax,
    aten._log_softmax_backward_data,
    aten._native_batch_norm_legit,
    aten._native_batch_norm_legit_functional,
    aten._native_batch_norm_legit_no_training,
    aten._trilinear,
    aten.batch_norm_backward,
    aten.convolution_backward,
    aten.embedding,
    aten.embedding_backward,
    aten.embedding_dense_backward,
    aten.expm1,
    aten.index_select,
    aten.grid_sampler_2d,
    aten.grid_sampler_2d_backward,
    aten.im2col,
    aten.linalg_vector_norm,
    aten.max_pool2d_with_indices,
    aten.max_pool2d_with_indices_backward,
    aten.native_batch_norm,
    aten.native_batch_norm_backward,
    aten.native_dropout.default,
    aten.native_dropout_backward.default,
    aten.nll_loss2d_backward,
    aten.nll_loss2d_forward,
    aten.nll_loss_backward,
    aten.nll_loss_forward,
    aten.reflection_pad2d,
    aten.reflection_pad2d_backward,
    aten.slice.Tensor,
    aten.triu,
    aten.upsample_bilinear2d,
    aten.upsample_bilinear2d_backward,
    aten.upsample_nearest1d,
    aten.upsample_nearest1d_backward,
    aten.upsample_nearest2d,
    aten.upsample_nearest2d_backward,
    aten.upsample_nearest3d,
    aten.upsample_nearest3d_backward,
    torch.ops.npu.npu_rms_norm_backward.default,
    torch.ops.npu.npu_rotary_mul,
    torch.ops.npu.npu_rotary_mul_backward,
]

decomps_to_exclude_npu_950 = [
    aten.native_layer_norm,
    aten.native_layer_norm_backward,
]

if is_ascend950:
    dvm_decomp.append(aten.lerp.Scalar)  # A2/A3 eager round the weight to the input dtype.

cia_decomps_to_exclude_npu = [
    aten.silu_backward.default,
]

FP32_MIN_V2 = -8.8
FP32_MAX_V2 = 8.8
DOUBLE_X = 2.0


@pw_cast_for_opmath
def tanh(a):
    """
    y = (exp(2x) - 1) / (exp(2x) + 1)
    with x clipped to [-8.8, 8.8] in float32 before multiply-by-2.
    """
    x = torch.clamp(a, min=FP32_MIN_V2, max=FP32_MAX_V2)
    x2 = x * DOUBLE_X
    e2x = torch.exp(x2)
    return (e2x - 1.0) / (e2x + 1.0)


@pw_cast_for_opmath
def sigmoid(a: torch.Tensor) -> torch.Tensor:
    return aten.reciprocal(1.0 + torch.exp(torch.neg(a)))


@pw_cast_for_opmath
def silu(a: torch.Tensor) -> torch.Tensor:
    return a / (1.0 + torch.exp(torch.neg(a)))


@pw_cast_for_opmath
def silu_backward(grad: torch.Tensor, self: torch.Tensor) -> torch.Tensor:
    sigmoid = aten.reciprocal(1.0 + torch.exp(torch.neg(self)))
    return grad * (sigmoid * (1.0 + (1.0 - sigmoid) * self))


@compute_only_pw_cast_for_opmath
def _npu_rms_norm_fp32(
    x: torch.Tensor, gamma: torch.Tensor, epsilon: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    norm_dims = tuple(range(x.ndim - gamma.ndim, x.ndim))
    rstd = torch.rsqrt((x * x).mean(dim=norm_dims, keepdim=True) + epsilon)
    y = (x * rstd) * gamma
    return y, rstd


def npu_rms_norm(
    x: torch.Tensor, gamma: torch.Tensor, epsilon: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor]:
    y, rstd = _npu_rms_norm_fp32(x, gamma, epsilon)
    return y.to(x.dtype), rstd


@compute_only_pw_cast_for_opmath
def _npu_rms_norm_backward_fp32(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    gamma: torch.Tensor,
    rstd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    norm_dims = tuple(range(x.ndim - gamma.ndim, x.ndim))
    batch_dims = tuple(range(x.ndim - gamma.ndim))
    x_normalized = x * rstd
    grad_scaled = grad_output * gamma
    correction = (grad_scaled * x_normalized).mean(dim=norm_dims, keepdim=True)
    dx = (grad_scaled - x_normalized * correction) * rstd
    dgamma = grad_output * x_normalized
    if batch_dims:
        dgamma = dgamma.sum(dim=batch_dims)
    return dx, dgamma


def npu_rms_norm_backward(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    gamma: torch.Tensor,
    rstd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    dx, dgamma = _npu_rms_norm_backward_fp32(grad_output, x, gamma, rstd)
    return dx.to(x.dtype), dgamma


def _disable_cia_decompositions():
    """Keep FunctionalTensorMode from expanding ops before DVM decompositions."""
    dispatch_key = torch._C.DispatchKey.CompositeImplicitAutograd

    def preserve_for_explicit_decomposition(*_args, **_kwargs):
        return NotImplemented

    for op in cia_decomps_to_exclude_npu:
        op.py_kernels.pop(dispatch_key, None)
        op.py_impl(dispatch_key)(preserve_for_explicit_decomposition)


# Constants from cann/ops-nn gelu / gelu_grad
_GELU_BETA = 1.595769121605730711759  # sqrt(8/pi)
_GELU_KAPPA = 0.044715
_GELU_AN = -0.0713548162726002527220  # -BETA * KAPPA
_GELU_A3 = 0.2140644488178007  # BETA * 3 * KAPPA
_M_SQRT1_2 = 0.70710678118654752440
_INV_SQRT_2PI = 0.3989422804

# AscendC Erf PADE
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
        # ACLNN-only devices use GeluV2 regardless of the compatibility flag.
        return not (dvm_config.is_ascend950 or _npu_use_compatible_gelu_v2())
    raise RuntimeError(
        f"approximate argument must be either none or tanh, but got {approximate!r}."
    )


def _erf_clip_fp32(x: torch.Tensor) -> torch.Tensor:
    x = torch.clamp_max(x, _ERF_CLIP)
    x = torch.clamp_min(x, -_ERF_CLIP)
    return x


def _erf_compute_p_fp32(x: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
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
    x = _erf_clip_fp32(x)
    x2 = x * x
    p = _erf_compute_p_fp32(x, x2)
    q = _erf_compute_q_fp32(x2)
    return p / q


def _fp32_from_bits(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


# AscendC ErfSubsectionCompute; keep the exact FP32 coefficient bit patterns.
_ERF_SUBSECTION_THRESHOLD = _fp32_from_bits(0x3F8060FE)
_ERF_SUBSECTION_LARGE = tuple(map(_fp32_from_bits, (
    0x38EB4C3A, 0xBAAE005B, 0x3C09919F, 0xBD24D99A,
    0x3E235519, 0x3F69B4F9, 0x3F210A14,
)))
_ERF_SUBSECTION_SMALL = tuple(map(_fp32_from_bits, (
    0x38B1E96A, 0xBA574D20, 0x3BAAD5EA, 0xBCDC1BE7,
    0x3DE718AF, 0xBEC093AC, 0x3E0375D3,
)))


def _erf_subsection_fp32(x: torch.Tensor) -> torch.Tensor:
    abs_x = torch.abs(x)
    large = abs_x >= _ERF_SUBSECTION_THRESHOLD
    base = torch.where(large, abs_x, x * x)
    polynomial = torch.where(
        large, _ERF_SUBSECTION_LARGE[0], _ERF_SUBSECTION_SMALL[0]
    )
    for large_coefficient, small_coefficient in zip(
        _ERF_SUBSECTION_LARGE[1:], _ERF_SUBSECTION_SMALL[1:]
    ):
        coefficient = torch.where(large, large_coefficient, small_coefficient)
        polynomial = inductor_prims.fma(polynomial, base, coefficient)
    tail_input = torch.where(large, -abs_x, x)
    polynomial = inductor_prims.fma(polynomial, tail_input, tail_input)
    tail = 1.0 - torch.exp(polynomial * 0.6931471805599453)
    tail = torch.where(x < 0, -tail, tail)
    return torch.where(large, tail, polynomial)


@pw_cast_for_opmath
def _gelu(a: torch.Tensor, approximate: str, erf_fn):
    """Match eager gelu; DVM path uses resp==resp NaN clear in backward."""
    if _gelu_use_tanh_approx(approximate):
        a_cube = a * a * a
        out = a / (1.0 + torch.exp(-_GELU_BETA * (a + _GELU_KAPPA * a_cube)))
    else:
        out = (1.0 + erf_fn(a * _M_SQRT1_2)) * (0.5 * a)
    return out


def gelu(a: torch.Tensor, approximate: str = "none"):
    erf_fn = (
        _erf_subsection_fp32
        if dvm_config.is_ascend950 and a.dtype == torch.float32
        else _erf_pade_fp32
    )
    return _gelu(a, approximate, erf_fn)


@pw_cast_for_opmath
def _gelu_backward(grad: torch.Tensor, self: torch.Tensor, approximate: str, erf_fn):
    """Match eager gelu_backward; NaN clear via resp==resp (CANN Compare EQ)."""
    if _gelu_use_tanh_approx(approximate):
        x_sq = self * self
        px = torch.exp((-_GELU_BETA + _GELU_AN * x_sq) * self)
        res0 = (_GELU_BETA + _GELU_A3 * x_sq) * self
        div = 1.0 / (1.0 + px)
        resp = px * div * res0 * div
        resp = torch.where(resp == resp, resp, torch.zeros_like(resp))
        out = grad * (resp + div)
    else:
        erf_result = erf_fn(self * _M_SQRT1_2)
        cdf = erf_result * 0.5 + 0.5
        pdf = torch.exp((self * self) * -0.5) * _INV_SQRT_2PI
        out = (cdf + pdf * self) * grad
    return out


def gelu_backward(grad: torch.Tensor, self: torch.Tensor, approximate: str = "none"):
    erf_fn = (
        _erf_subsection_fp32
        if dvm_config.is_ascend950
        and grad.dtype == torch.float32
        and self.dtype == torch.float32
        else _erf_pade_fp32
    )
    return _gelu_backward(grad, self, approximate, erf_fn)


@pw_cast_for_opmath
def lerp_scalar(start: Tensor, end: Tensor, weight: float) -> Tensor:
    return inductor_decomp._lerp_scalar(start, end, weight)


@compute_only_pw_cast_for_opmath
def npu__softmax_backward_data(
    grad_output: torch.Tensor,
    output: torch.Tensor,
    dim: int,
    input_dtype: torch.dtype,
) -> torch.Tensor:
    new_grad_output = grad_output * output
    sum_new_grad = torch.sum(new_grad_output, dim=dim, keepdim=True)
    if is_ascend950:
        grad_input = inductor_prims.fma(-output, sum_new_grad, new_grad_output)
    else:
        grad_input = new_grad_output - output * sum_new_grad

    # CPU kernel doesn't respect input_dtype, but following check doesn't work for meta tensor
    # if grad_output.device == torch.device("cpu"):
    #     return grad_input.contiguous()

    if grad_output.dtype != input_dtype:
        grad_input = grad_input.to(input_dtype)
    return grad_input.contiguous()


def erf(a: Tensor) -> Tensor:
    """Match AscendC ErfImpl; fp16: cast up CAST_NONE, compute in fp32, cast down."""
    orig_dtype = a.dtype
    if orig_dtype != torch.float32:
        a = a.to(torch.float32)
    out = _erf_pade_fp32(a)
    if orig_dtype != torch.float32:
        out = out.to(orig_dtype)
    return out


def _native_batch_norm_legit_no_training_dvm(
    input: Tensor,
    weight: Optional[Tensor],
    bias: Optional[Tensor],
    running_mean: Tensor,
    running_var: Tensor,
    momentum: float,
    eps: float,
) -> tuple[Tensor, Tensor, Tensor]:
    if (
        input.dim() < 2
        or input.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return NotImplemented
    out, save_mean, save_rstd, _, _ = native_batch_norm_helper(
        input,
        weight,
        bias,
        running_mean,
        running_var,
        False,
        momentum,
        eps,
        False,
    )
    # Match NPU eager output dtypes for inference batch norm.
    return out, save_mean.to(input.dtype), save_rstd.to(input.dtype)


def _native_batch_norm_backward_dvm(
    grad_out: Tensor,
    input: Tensor,
    weight: Optional[Tensor],
    running_mean: Optional[Tensor],
    running_var: Optional[Tensor],
    save_mean: Optional[Tensor],
    save_invstd: Optional[Tensor],
    train: bool,
    eps: float,
    output_mask: list[bool],
):
    # On Ascend 950, keep training-mode BN backward on native ACLNN;
    # decompose eval-mode BN backward so DVM fuses it with upstream
    # ReluGrad / elementwise ops. Non-Ascend 950 keeps full decomposition
    # via _native_batch_norm_backward_inductor.
    if dvm_config.is_ascend950 and (
        train
        or input.dim() < 2
        or running_mean is None
        or running_var is None
        or input.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return NotImplemented
    return _native_batch_norm_backward_inductor(
        grad_out,
        input,
        weight,
        running_mean,
        running_var,
        save_mean,
        save_invstd,
        train,
        eps,
        output_mask,
    )


# Operator-to-decomposition mapping, including opt-in decompositions.
dvm_decompositions = {
    aten._native_batch_norm_legit_no_training.default: _native_batch_norm_legit_no_training_dvm,
    aten.native_batch_norm_backward.default: _native_batch_norm_backward_dvm,
    aten.native_layer_norm.default: native_layer_norm,
    aten.native_layer_norm_backward.default: native_layer_norm_backward,
    aten._softmax_backward_data.default: npu__softmax_backward_data,
    aten.lerp.Scalar: lerp_scalar,
    aten.erf.default: erf,
    aten.sigmoid.default: sigmoid,
    aten.silu.default: silu,
    aten.silu_backward.default: silu_backward,
    aten.gelu_backward.default: gelu_backward,
    aten.gelu.default: gelu,
    aten.tanh.default: tanh,
    torch.ops.npu.npu_rms_norm.default: npu_rms_norm,
    torch.ops.npu.npu_rms_norm_backward.default: npu_rms_norm_backward,
}


def _register_inductor_decomposition_safe(overloads, fn):
    """Register a custom Inductor decomposition; ignore duplicate registration."""
    try:
        inductor_decomp.register_decomposition(overloads)(fn)
    except (RuntimeError, ValueError) as e:
        msg = str(e).lower()
        if any(
            s in msg
            for s in (
                "duplicate",
                "already",
                "exists",
                "re-register",
                "re_register",
            )
        ):
            return
        raise


def _remove_extra_random_decomps():
    """Keep RNG ops native so dropout retains its packed uint8 mask."""
    inductor_decomp.extra_random_decomps.clear()
    inductor_decomp.fast_random_decomps.cache_clear()


@run_once
def _register_default_decompositions():
    """Install the default DVM decompositions at backend initialization."""
    from torch._inductor.lowering import make_fallback
    from ..decomposition import _override_matmul_should_fold_for_npu

    _override_matmul_should_fold_for_npu()
    _disable_cia_decompositions()
    remove_decompositions(inductor_decomp.decompositions, decomps_to_exclude_npu)
    for op, fn in dvm_decompositions.items():
        if op in dvm_decomp:
            _register_inductor_decomposition_safe([op], fn)
    if is_ascend950:
        remove_decompositions(inductor_decomp.decompositions, decomps_to_exclude_npu_950)
    # Conditional DVM decomps (e.g. eval-only BN) may return NotImplemented for
    # unsupported modes (such as training=True on Ascend 950); pre-register
    # fallback lowerings so Inductor does not hit the default
    # make_fallback(override_decomp=False) assert.
    for op in (
        aten._native_batch_norm_legit_no_training.default,
        aten.native_batch_norm_backward.default,
    ):
        make_fallback(op, warn=False, override_decomp=True)
    _remove_extra_random_decomps()


@run_once
def _patch_custom_decomp():
    """Apply user overrides before the first AOT fallback registration."""
    enabled = dvm_config.enable_decomp_list
    disabled = dvm_config.disable_decomp_list
    if not (enabled or disabled):
        return

    for op, fn in get_decompositions(enabled).items():
        inductor_decomp.decompositions.setdefault(op, fn)
    for op, fn in dvm_decompositions.items():
        if op in enabled or op.overloadpacket in enabled:
            inductor_decomp.decompositions[op] = fn
    remove_decompositions(inductor_decomp.decompositions, disabled)


def _register_dvm_decompositions():
    """Install prerequisite exclusions and batch-norm dispatcher hooks."""
    exclude_list = dvm_config.decomps_to_exclude_npu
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
