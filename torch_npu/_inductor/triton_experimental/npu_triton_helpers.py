# Copyright (c) Meta Platforms, Inc. and affiliates.
# Copyright (c) 2026, Huawei Technologies Co., Ltd
# Copyright (c) 2013 the respective contributors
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

import triton
import triton.language as tl
from triton.language import core
from torch._inductor.runtime import triton_helpers
from torch._inductor.runtime.triton_helpers import promote_to_tensor

try:
    libdevice = tl.extra.cann.libdevice
except AttributeError:
    libdevice = tl.extra.ascend.libdevice
math = tl.math


@triton.jit
def maximum(a, b):
    if a.dtype.is_bool():
        return a | b
    mask = a > b
    if a.dtype.is_floating():
        mask |= a != a
    return tl.where(mask, a, b)


@triton.jit
def minimum(a, b):
    if a.dtype.is_bool():
        return a & b
    mask = a < b
    if a.dtype.is_floating():
        mask |= a != a
    return tl.where(mask, a, b)


@triton.jit
def max2(a, dim):
    return tl.max(a, dim, propagate_nan=True)


@triton.jit
def _min_prop_nan(a, b):
    return core.minimum(a, b, propagate_nan=core.PropagateNan.ALL)


@triton.jit
def min2(a, dim):
    return tl.reduce(a, dim, _min_prop_nan)


@triton.jit
def _argreduce_with_index(value, index, dim: tl.constexpr, is_max: tl.constexpr):
    if value.dtype.is_floating():
        val = max2(value, dim) if is_max else min2(value, dim)
    elif value.dtype.is_bool():
        val_i8 = value.to(tl.int8)
        val = (tl.max(val_i8, dim) if is_max else tl.min(val_i8, dim)).to(tl.int1)
    else:
        val = tl.max(value, dim) if is_max else tl.min(value, dim)

    val_bcast = tl.expand_dims(val, dim) if len(value.shape) > 1 else val
    is_best = value == val_bcast
    if value.dtype.is_floating():
        is_best = is_best | (value != value)

    if index.dtype == tl.int64:
        sentinel = tl.full([1], 9223372036854775807, tl.int64)
    else:
        sentinel = tl.full([1], 2147483647, tl.int32)
    return val, tl.min(tl.where(is_best, index, sentinel), dim)


@triton.jit
def max_with_index(value, index, dim: tl.constexpr):
    return _argreduce_with_index(value, index, dim, True)


@triton.jit
def min_with_index(value, index, dim: tl.constexpr):
    return _argreduce_with_index(value, index, dim, False)


@triton.jit
def lt(a, b):
    if a.dtype.is_bool():
        return b & (a != b)
    return a < b


@triton.jit
def gt(a, b):
    if a.dtype.is_bool():
        return a & (a != b)
    return a > b


@triton.jit
def le(a, b):
    if a.dtype.is_bool():
        return b | (a == b)
    return a <= b


@triton.jit
def ge(a, b):
    if a.dtype.is_bool():
        return a | (a == b)
    return a >= b


@triton.jit
def log1p(x):
    """Accurate ``log(1 + x)`` for the vector path.

    CANN's ``libdevice.log1p`` is implemented as ``log(1 + x)``: the addition
    is rounded to the input dtype before the log is applied, so inputs below
    half an ulp of 1 collapse to 0 and the next decades lose most of their
    bits (fp32: 1e-8 -> 0, 1e-7 -> 19% high). ``u = 1 + x`` keeps only the leading bits of x;
    ``delta = x - (u - 1)`` is exactly the part the addition dropped and
    ``log(u) + delta / u`` restores ``log1p`` to about 1 ulp.

    ``x = -1`` gives ``u = 0``; the divisor is forced away from 0 so that
    ``log(0) + 0 / 0`` stays ``-inf`` instead of becoming NaN. ``x = +inf``
    gives ``u = +inf`` and ``delta = inf - inf = NaN``; the correction is
    dropped for non-finite ``u`` so the result stays ``+inf`` (``-inf`` and
    NaN still produce NaN).

    ``x = -0.0`` needs one more fix-up: ``log1p(-0.0)`` is ``-0.0``, but the
    compensated form evaluates ``log(1) + 0 - 0``, and every term of that is
    ``+0``, so the sign of the input zero is lost. That changes
    ``1 / log1p(-0.0)`` from ``-inf`` to ``+inf``. Return the argument itself
    for zero inputs (it already carries the sign) and the compensated result
    everywhere else.
    """
    u = 1.0 + x
    delta = x - (u - 1.0)
    # u is non-finite for x = +-inf/NaN. log(u) already carries the correct
    # +inf/NaN then, while delta would poison it with NaN (inf - inf).
    # u - u == 0 holds for finite u only.
    delta = tl.where(u - u == 0.0, delta, 0.0)
    result = tl.log(u) + delta / tl.where(u == 0.0, 1.0, u)
    return tl.where(x == 0.0, x, result)


# The upstream online-softmax helpers call exp() through the module-global
# libdevice imported by triton_compat, which on triton-ascend resolves to the
# signature-only stub ``triton.language.extra.libdevice`` and fails JIT type
# inference. Define explicit local helpers with the backend's native libdevice
# bound instead of rewriting the shared upstream module attributes: generated
# TE kernels import this module as ``triton_helpers`` (see
# ``NPUTritonKernel.gen_triton_ext_imports``), so GPU and non-TE kernels keep
# the upstream helpers unchanged.
@triton.jit
def exp(x, use_fast_math: tl.constexpr):
    if use_fast_math:
        return math.exp(x)
    else:
        return libdevice.exp(x)


@triton.jit
def _is_floating(x):
    return promote_to_tensor(x).dtype.is_floating()


@triton.jit
def _maximum_reduce(a, b):
    value = maximum(a, b)
    if _is_floating(a):
        value = tl.where(a == b, b, value)
    return value


@triton.jit
def max2_strict(a, dim):
    return tl.reduce(a, dim, _maximum_reduce)


@triton.jit
def online_softmax_reduce(
    lhs_max,
    lhs_sum,
    dim,
    use_fast_math: tl.constexpr,
    strict_signed_zero: tl.constexpr = False,
):
    if strict_signed_zero:
        out_max = max2_strict(lhs_max, dim)
    else:
        out_max = max2(lhs_max, dim)
    out_max_keepdim = tl.expand_dims(out_max, dim)
    delta = tl.where(out_max_keepdim == float("-inf"), 0, lhs_max - out_max_keepdim)
    out_sum = tl.sum(lhs_sum * exp(delta, use_fast_math), dim)
    return out_max, out_sum


@triton.jit
def online_softmax_combine(
    lhs_max,
    lhs_sum,
    rhs_max,
    use_fast_math: tl.constexpr,
    strict_signed_zero: tl.constexpr = False,
):
    """
    When we do combine, we assume lhs is the accumulator and rhs is the next
    block of data.
    Then rhs_sum is always 1. With that assumption, we can save some registers
    and computation.
    """
    if strict_signed_zero:
        out_max = _maximum_reduce(lhs_max, rhs_max)
    else:
        out_max = maximum(lhs_max, rhs_max)

    scale = exp(-tl.abs(lhs_max - rhs_max), use_fast_math)
    lhs_scale = tl.where(lhs_max == out_max, 1.0, scale)
    rhs_scale = tl.where(rhs_max == out_max, 1.0, scale)

    # Should be
    #   out_sum = lhs_sum * lhs_scale + rhs_sum * rhs_scale
    # but since rhs_sum is all 1, we can simplify it.
    out_sum = lhs_sum * lhs_scale + rhs_scale
    out_sum = tl.where(out_max == float("inf"), float("nan"), out_sum)
    return out_max, out_sum


@triton.jit
def online_softmax_reduce_scalar_combine(
    lhs_max,
    lhs_sum,
    rhs,
    rhs_mask,
    dim,
    use_fast_math: tl.constexpr,
    strict_signed_zero: tl.constexpr = False,
):
    """
    Reduce a block of values along `dim` and fold it into a per-row (max, sum)
    state, so only one max/sum per output row stays live across the loop.
    """
    rhs = tl.where(rhs_mask, rhs, float("-inf")).to(lhs_max.dtype)
    if strict_signed_zero:
        rhs_max = max2_strict(rhs, dim)
    else:
        rhs_max = max2(rhs, dim)
    rhs_max_keepdim = tl.expand_dims(rhs_max, dim)
    delta = tl.where(rhs_max_keepdim == float("-inf"), 0, rhs - rhs_max_keepdim)
    # Same sum as weighting each exp by a 0/1 mask, without the multiply.
    rhs_sum = tl.sum(tl.where(rhs_mask, exp(delta, use_fast_math), 0.0), dim)
    return online_softmax_combine_with_sum(
        lhs_max, lhs_sum, rhs_max, rhs_sum, use_fast_math, strict_signed_zero
    )


@triton.jit
def online_softmax_combine_with_sum(
    lhs_max,
    lhs_sum,
    rhs_max,
    rhs_sum,
    use_fast_math: tl.constexpr,
    strict_signed_zero: tl.constexpr = False,
):
    if strict_signed_zero:
        out_max = _maximum_reduce(lhs_max, rhs_max)
    else:
        out_max = maximum(lhs_max, rhs_max)

    scale = exp(-tl.abs(lhs_max - rhs_max), use_fast_math)
    lhs_scale = tl.where(lhs_max == out_max, 1.0, scale)
    rhs_scale = tl.where(rhs_max == out_max, 1.0, scale)

    out_sum = lhs_sum * lhs_scale + rhs_sum * rhs_scale
    out_sum = tl.where(out_max == float("inf"), float("nan"), out_sum)
    return out_max, out_sum


# Every name this module binds that also exists in upstream
# ``triton_helpers``. Only names absent from this module reach ``__getattr__``
# below and fall through to upstream, so this tuple is the module's shadowing
# surface: renaming or dropping one of these definitions silently turns a
# deliberate NPU binding into upstream's implementation, which changes emitted
# kernel semantics with no import error and no call-site error.
# ``promote_to_tensor`` is listed because it is re-exported from upstream by
# name, not because it is reimplemented here.
# ``test_npu_triton_helpers_overrides`` pins this tuple against the module's
# actual contents, so a rename fails loudly in the test suite instead.
_NPU_SHADOWED_UPSTREAM_NAMES = (
    "_maximum_reduce",
    "exp",
    "max2",
    "max2_strict",
    "max_with_index",
    "min2",
    "min_with_index",
    "minimum",
    "maximum",
    "online_softmax_combine",
    "online_softmax_combine_with_sum",
    "online_softmax_reduce",
    "online_softmax_reduce_scalar_combine",
    "promote_to_tensor",
    "randint64",
)


def __getattr__(name):
    # Reached only for names this module does not bind; see
    # ``_NPU_SHADOWED_UPSTREAM_NAMES`` for the ones it does.
    return getattr(triton_helpers, name)


@triton.jit
def randint64(seed, offset, low, high):
    # Signed-i64 randint for SoCs without u64 div/rem (910B family), bound
    # only through NPUTritonKernelOverrides on those SoCs. Bitwise-equal to
    # the upstream u64 implementation on the whole span domain
    # 0 < high - low <= 2**64 - 1: the draw decomposes as r = 2*q0 + b with
    # q0 in [0, 2**63) and b in {0, 1}. A narrow span (0 < high - low <
    # 2**63) takes a single signed i64 modulo of q0 and re-injects the bit
    # b with one conditional correction: (2*m + b) mod s == 2*m + b - s iff
    # 2*m + b >= s, m = q0 % s. A wide span (high - low >= 2**63, the i64
    # difference wraps negative) resolves in the bitcast domain, where i64
    # and u64 agree on subtraction, comparison and wraparound. No u64
    # div/rem/compare and no i64 overflow on any path; dynamic bounds
    # sample exactly like static ones and no span ever leaves the triton
    # route. The integer semantics are locked by the pure-Python mirror
    # test in test_rng_randint64_signed_modulo.py.
    r0, r1, _r2, _r3 = tl.randint4x(seed, offset)
    r = r0.to(tl.uint64) | (r1.to(tl.uint64) << 32)
    r_i64 = r.to(tl.int64, bitcast=True)
    q0 = (r >> 1).to(tl.int64)          # [0, 2**63 - 1]
    b = r_i64 & 1                       # bit 0 of the draw: {0, 1}
    s_i64 = (high - low).to(tl.int64)   # wraps negative iff span >= 2**63
    is_narrow = s_i64 > 0
    s_safe = tl.where(is_narrow, s_i64, 1)
    m = q0 % s_safe                     # 0 <= m < s_safe
    sub = (s_safe - m) - b              # 0 <= sub <= s_safe, no overflow
    rem_narrow = tl.where(m >= sub, m - sub, m + m + b)
    rem_wide = tl.where((r_i64 < 0) & (r_i64 >= s_i64), r_i64 - s_i64,
                        r_i64)
    return tl.where(is_narrow, rem_narrow, rem_wide) + low
