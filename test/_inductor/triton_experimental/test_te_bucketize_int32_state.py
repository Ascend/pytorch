"""TE bucketize keeps its binary-search state in int32 (AIV perf).

AIV does not emulate int64 arithmetic cheaply, so the TE codegen demotes int64
to int32 wherever it can. ``aten.bucketize`` escaped that policy: the upstream
``triton_helpers.bucketize_binary_search`` carries ``low``/``high`` in
``indexing_dtype``, which is ``tl.int64`` whenever the result is int64, so every
one of the ``log2(BOUNDARIES_SIZE)`` iterations paid an int64 add / divide /
compare on the whole tile.

``NPUTritonKernel.bucketize`` delegates to the upstream helper with
``torch.int32`` state and widens the result back to int64 when the boundaries'
compile-time bounds prove the state fits; otherwise it keeps the upstream int64
state. These tests pin the codegen text, the returned values/dtype, and the
static-bounds guard.
"""

import contextlib
import os

os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "triton_experimental")

import pytest
import sympy
import torch
import torch._inductor.lowering as _tl

# Snapshot the pristine lowering before torch_npu's fallback sweep replaces it.
_NATIVE_BUCKETIZE = {
    op: _tl.lowerings.get(op)
    for op in (torch.ops.aten.bucketize, torch.ops.aten.bucketize.Tensor)
}
_NATIVE_BUCKETIZE_ENTRY = _NATIVE_BUCKETIZE[torch.ops.aten.bucketize.Tensor]
_NATIVE_BUCKETIZE_OK = _NATIVE_BUCKETIZE_ENTRY is not None and not getattr(
    _NATIVE_BUCKETIZE_ENTRY, "_is_fallback_handler", False
)

import torch_npu  # noqa: F401
import torch_npu._inductor  # noqa: F401
from torch._inductor import config
from torch._inductor.utils import run_and_get_code
from torch_npu._inductor.triton_experimental.codegen.triton import (
    _bucketize_int32_state_ok,
)

requires_npu = pytest.mark.skipif(
    not torch.npu.is_available(), reason="requires an NPU device"
)
requires_native = pytest.mark.skipif(
    not _NATIVE_BUCKETIZE_OK,
    reason="native bucketize lowering unavailable (torch_npu imported first)",
)


class _FakeSizeVars:
    """Conservative ``statically_known_lt/equals`` for pure guard unit tests."""

    @staticmethod
    def statically_known_lt(a, b):
        a = sympy.sympify(a)
        return bool(a.is_number and int(a) < b)

    @staticmethod
    def statically_known_equals(a, b):
        a = sympy.sympify(a)
        return bool(a.is_number and int(a) == b)


@contextlib.contextmanager
def _native_bucketize_lowering():
    saved = {op: _tl.lowerings.get(op) for op in _NATIVE_BUCKETIZE}
    with (
        config.patch(force_disable_caches=True),
        config.patch("implicit_fallbacks", False),
    ):
        for op, entry in _NATIVE_BUCKETIZE.items():
            if entry is not None:
                _tl.lowerings[op] = entry
        try:
            yield
        finally:
            for op, entry in saved.items():
                if entry is not None:
                    _tl.lowerings[op] = entry


def _compile_bucketize(right=False, dynamic=False):
    return torch.compile(
        lambda v, b: torch.bucketize(v, b, right=right),
        backend="inductor",
        dynamic=dynamic,
        fullgraph=True,
        options={"npu_backend": "triton_experimental"},
    )


def _run_and_get_code(compiled, *args):
    with _native_bucketize_lowering():
        return run_and_get_code(compiled, *args)


def _bucketize_call_line(codes):
    for line in "\n".join(codes).splitlines():
        if "triton_helpers.bucketize_binary_search(" in line:
            return line
    raise AssertionError("no bucketize_binary_search call in generated code")


def test_state_guard_requires_static_int32_bounds():
    def bounds(size, underlying=None, stride=1):
        return ("buf", size, size if underlying is None else underlying, stride)

    sizevars = _FakeSizeVars
    assert _bucketize_int32_state_ok(bounds(sympy.Integer(1024)), sizevars)
    assert _bucketize_int32_state_ok(
        bounds(sympy.Integer(1024), underlying=sympy.Integer(4096)), sizevars
    )
    assert _bucketize_int32_state_ok(
        bounds(sympy.Integer(2**29), underlying=sympy.Integer(2**29)), sizevars
    )
    # ``high + low`` reaches 2 * size, so size must stay below 2**30.
    assert not _bucketize_int32_state_ok(bounds(sympy.Integer(2**30)), sizevars)
    # The second guard term ``size + underlying < 2**31`` must trip on its own:
    # ``size`` can sit well below 2**30 while a larger storage extent (a sliced
    # or expanded boundaries buffer) pushes the load range over the int32 limit.
    assert _bucketize_int32_state_ok(
        bounds(sympy.Integer(2**29), underlying=sympy.Integer(2**30)), sizevars
    )  # 2**29 + 2**30 == 3 * 2**29 < 2**31 (still fits)
    assert not _bucketize_int32_state_ok(
        bounds(sympy.Integer(1024), underlying=sympy.Integer(2**31 - 1024)), sizevars
    )  # 1024 + (2**31 - 1024) == 2**31 (rejected by the sum term alone)
    assert _bucketize_int32_state_ok(
        bounds(sympy.Integer(1024), underlying=sympy.Integer(2**31 - 1025)), sizevars
    )  # 1024 + (2**31 - 1025) == 2**31 - 1 (just fits)
    # Symbolic sizes or storage extents fall back to the upstream int64 state.
    sym = sympy.Symbol("s0")
    assert not _bucketize_int32_state_ok(bounds(sym), sizevars)
    assert not _bucketize_int32_state_ok(
        bounds(sympy.Integer(1024), underlying=sym), sizevars
    )
    # Non-unit stride keeps mid * BOUNDARIES_STRIDE off the int32 path.
    assert not _bucketize_int32_state_ok(
        bounds(sympy.Integer(1024), stride=sympy.Integer(2)), sizevars
    )
    assert not _bucketize_int32_state_ok(
        bounds(sympy.Integer(1024), stride=sym), sizevars
    )


@requires_npu
@requires_native
def test_static_boundaries_codegen_uses_int32_state():
    compiled = _compile_bucketize()
    generator = torch.Generator().manual_seed(0)
    boundaries = (torch.rand(1024, generator=generator) * 100.0).sort().values
    values = torch.rand(4096, generator=generator) * 105.0
    boundaries = boundaries.to("npu")
    values = values.to("npu")

    got, codes = _run_and_get_code(compiled, values, boundaries)

    call = _bucketize_call_line(codes)
    assert ", tl.int32," in call
    assert any(".to(tl.int64)" in code for code in codes)
    assert torch.equal(got, torch.bucketize(values, boundaries))
    assert got.dtype == torch.int64


@requires_npu
@requires_native
@pytest.mark.parametrize("right", [False, True])
def test_boundary_edges_match_eager(right):
    # One static boundary set covering ties, NaN, +-inf and both clamped ends:
    # only an exact boundary separates right=False from right=True.
    compiled = _compile_bucketize(right=right)
    boundaries = torch.tensor([-1.0, 0.0, 2.5, 5.0]).to("npu")
    values = torch.tensor(
        [
            float("nan"),
            1.0,
            0.0,
            float("-inf"),
            float("inf"),
            -1.0,
            2.5,
            5.0,
            -2.0,
            6.0,
        ]
    ).to("npu")

    got, _ = _run_and_get_code(compiled, values, boundaries)

    assert torch.equal(got, torch.bucketize(values, boundaries, right=right))
    assert got.dtype == torch.int64


@requires_npu
@requires_native
def test_symbolic_boundaries_keep_int64_state():
    # dynamic=True makes the boundaries dimension symbolic, so the guard must
    # fall back to the upstream int64 state instead of guessing int32.
    compiled = _compile_bucketize(dynamic=True)
    generator = torch.Generator().manual_seed(0)
    boundaries = (torch.rand(1024, generator=generator) * 100.0).sort().values.to(
        "npu"
    )
    values = (torch.rand(4096, generator=generator) * 105.0).to("npu")

    got, codes = _run_and_get_code(compiled, values, boundaries)

    call = _bucketize_call_line(codes)
    assert ", tl.int64," in call
    assert torch.equal(got, torch.bucketize(values, boundaries))
    assert got.dtype == torch.int64

    # The same compiled graph must stay correct for a second element count.
    values2 = (torch.rand(65536, generator=generator) * 105.0).to("npu")
    with _native_bucketize_lowering():
        got2 = compiled(values2, boundaries)
    assert torch.equal(got2, torch.bucketize(values2, boundaries))
    assert got2.dtype == torch.int64
    # A second (different) boundary length re-runs the symbolic boundary dim:
    # the int64 fallback must hold for any concrete size, not just the first.
    boundaries2 = (torch.rand(2048, generator=generator) * 100.0).sort().values.to(
        "npu"
    )
    values3 = (torch.rand(512, generator=generator) * 105.0).to("npu")
    with _native_bucketize_lowering():
        got3 = compiled(values3, boundaries2)
    assert torch.equal(got3, torch.bucketize(values3, boundaries2))
    assert got3.dtype == torch.int64
