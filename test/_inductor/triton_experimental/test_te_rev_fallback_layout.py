"""Fallback-layout guard for ``prims.rev`` (the ``MemoryFormat::Preserve`` half).

Same mismatch as the QR fix in ``test_te_qr_fallback_layout_out.py``, reached from
the other direction: the ATen meta for ``flip``/``prims.rev`` allocates with
``MemoryFormat::Preserve``, so for a **non-contiguous** input it declares the
input's stride permutation, while torch_npu's eager kernel returns a row-major
contiguous buffer -- for a non-empty ``dims`` that holds on either op-plugin
implementation, since both allocate the output from sizes alone.  Inductor then
expresses the needed permutation as a ``reinterpret_tensor`` of that buffer, which
re-labels the storage instead of permuting it -- silently wrong values, no error.

``torch.rot90``'s backward is exactly this shape: ``rot90(x)`` is a permuted view,
so the incoming tangent is non-contiguous and the backward lowers to
``prims.rev`` on it.  Without the fix the compiled gradient is flip-only (the
transpose is dropped) and 100/125 elements differ for a ``(5, 5, 5)`` input; the
25 survivors are exactly the anti-diagonal ``i + j == 4`` where the two index
mappings coincide.

Guards:

1. ``test_rot90_backward_matches_eager`` -- the OpInfo failure itself
   (``test_comprehensive_rot90_npu_{float16,float32,float64}`` sample 0).  This is
   the red/green guard: all three dtypes fail without the fix and pass with it.
2. ``test_flip_on_noncontiguous_input_matches_eager`` -- the same lowering
   (``prims.rev`` over a transposed input) where the re-label never happens, so
   the values come out right either way.  Measured green on both sides; it is here
   to pin that the fix does not disturb the plain non-contiguous path, not as a
   red/green guard.
3. ``test_eager_rev_returns_row_major_premise`` -- pins the premise the fix rests on
   (eager returns row-major) for a non-empty ``dims``, which holds on either op-plugin
   implementation.  Tripwire, not a red/green guard.  Empty ``dims`` is excluded on
   purpose: the two implementations disagree there (aclop returns ``self.clone()``,
   keeping the permutation), so no single eager layout can be pinned for it.
4. ``test_compiled_rev_matches_eager_on_noncontiguous_input`` -- empty-dims
   ``prims.rev`` does reach the compiled fallback.  There the declared layout is not
   guessed: the input is realized contiguous first, after which ``self.clone()`` and a
   from-sizes allocation agree (both contiguous row-major) and that is also what the
   ``MemoryFormat::Preserve`` meta declares, so the generated metadata assert holds on
   either op-plugin implementation.  ``dims=[]`` is the red/green guard for that half
   (it fails with ``stride 25==5 at dim=0`` without it); ``dims=[0]`` is green on both
   sides and pins that the non-empty path is unchanged.
5. ``test_flip_on_contiguous_input_unchanged`` -- the no-op side: a contiguous
   input is already row-major, so the fix must not touch that path.  Also green on
   both sides by construction.
6. ``test_eager_rev_row_major_premise_on_degenerate_sizes`` and
   ``test_compiled_rev_on_degenerate_size_{input,ingraph_permuted_...}_matches_eager``
   -- degenerate sizes are where ``make_contiguous_strides_for`` (the c10
   contiguous convention, ``sym_max(size, 1)``) and the previously used
   ``FlexibleLayout.contiguous_strides`` (plain products) part ways: on a
   0-size dim plain products propagate a stride 0 (e.g. ``(0, 2, 1)`` for
   shape ``(3, 0, 2)``) while ATen allocation and the device kernel keep the
   c10 convention (there ``(2, 2, 1)``); on 1-size dims the two agree.  The
   premise test pins the device side of that equivalence (tripwire); both
   compiled tests are green on both sides -- an in-graph permuted view is
   realized contiguous before the fallback lands, same as guard 2 -- and pin
   that the guard leaves the degenerate input-side and in-graph paths alone.
   The red/green guard for the re-declaration half stays with rot90's backward
   (guard 1), where the permuted view comes from the autograd transpose.
"""

import functools
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import torch_npu  # noqa: F401
from torch._prims_common import make_contiguous_strides_for

_SUBPROCESS_ENV = "_TORCH_NPU_REV_FALLBACK_TEST_SUBPROCESS"
_CURRENT_NODEID = None


def _run_node_in_subprocess(nodeid: str) -> None:
    env = os.environ.copy()
    env[_SUBPROCESS_ENV] = "1"
    env["TORCHINDUCTOR_NPU_BACKEND"] = "triton_experimental"
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", f"{Path(__file__).resolve()}::{nodeid}", "-v"],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def _isolated_npu(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if os.environ.get(_SUBPROCESS_ENV) != "1":
            assert _CURRENT_NODEID is not None, "expected pytest nodeid from autouse fixture"
            _run_node_in_subprocess(_CURRENT_NODEID)
            return None
        return fn(*args, **kwargs)

    return wrapper


@pytest.fixture(autouse=True)
def _npu_inductor_backend(request):
    global _CURRENT_NODEID
    if os.environ.get(_SUBPROCESS_ENV) == "1":
        # Dedicated child process for this test file/item: installing the
        # un-unregisterable torch_npu._inductor backend tables/hooks here
        # cannot leak into any caller pytest session.
        if torch.npu.is_available():
            import torch_npu._inductor  # noqa: F401
        yield
        return
    # Parent pytest process: do not import torch_npu._inductor here. Each NPU
    # test item re-enters in a fresh subprocess via _isolated_npu, while
    # CPU-only runs skip before this fixture runs.
    _CURRENT_NODEID = request.node.nodeid.split("::", 1)[1]
    try:
        yield
    finally:
        _CURRENT_NODEID = None


needs_npu = pytest.mark.skipif(
    not torch.npu.is_available(), reason="requires an NPU device"
)


@needs_npu
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
@_isolated_npu
@torch._inductor.config.patch({"force_disable_caches": True})
def test_rot90_backward_matches_eager(dtype):
    torch.manual_seed(0)
    base = torch.randn(5, 5, 5, device="npu")
    tangent = torch.randn(5, 5, 5, device="npu")
    tangent = (tangent / tangent.norm()).to(dtype)

    def grad_of(fn):
        x = base.clone().detach().to(dtype).requires_grad_(True)
        (grad,) = torch.autograd.grad([fn(x)], [x], [tangent])
        return grad.detach()

    torch._dynamo.reset()
    expected = grad_of(torch.rot90)
    actual = grad_of(torch.compile(
        torch.rot90, backend="inductor", fullgraph=True,
        options={"npu_backend": "triton_experimental"}))

    # Exact: rot90's backward is pure data movement, so any difference is a
    # wrong index mapping rather than arithmetic error.
    assert torch.equal(actual.cpu(), expected.cpu())


@needs_npu
@_isolated_npu
@torch._inductor.config.patch({"force_disable_caches": True})
def test_flip_on_noncontiguous_input_matches_eager():
    torch.manual_seed(0)
    x = torch.randn(5, 5, 5, device="npu").transpose(0, 1)
    assert not x.is_contiguous()

    torch._dynamo.reset()
    compiled = torch.compile(
        lambda t: torch.flip(t, [0]), backend="inductor", fullgraph=True,
        options={"npu_backend": "triton_experimental"})(x)
    assert torch.equal(compiled.cpu(), torch.flip(x.cpu(), [0]))


@needs_npu
@_isolated_npu
def test_eager_rev_returns_row_major_premise():
    # The fix declares the fallback output row-major because that is what the eager
    # kernel returns for a NON-EMPTY dims, on either op-plugin implementation: the opapi
    # path allocates via `gen_opapi out: size: self`, the aclop path via
    # OpPreparation::apply_tensor -> unsafe_empty_with_format, and neither copies the
    # input's strides.  Pin that premise; if it ever stops holding, the normalisation is
    # no longer valid and this is the tripwire.
    #
    # Empty dims is deliberately NOT asserted here: the two implementations disagree
    # (aclop short-circuits to self.clone(), which keeps the permutation), so there is no
    # single layout to pin, and the fix leaves that case alone.
    x = torch.arange(125, dtype=torch.float32, device="npu").reshape(5, 5, 5).transpose(0, 1)
    assert not x.is_contiguous()

    out = torch.ops.prims.rev.default(x, [0])
    assert out.stride() == (25, 5, 1), (
        f"eager prims.rev(dims=[0]) returned stride {out.stride()}, not row-major; "
        "the fallback layout normalisation in _npu_fix_qr_fallback_layouts is no longer valid"
    )
    assert torch.equal(out.cpu(), torch.ops.prims.rev.default(x.cpu(), [0]))


@needs_npu
@pytest.mark.parametrize("dims", [[], [0]])
@_isolated_npu
@torch._inductor.config.patch({"force_disable_caches": True})
def test_compiled_rev_matches_eager_on_noncontiguous_input(dims):
    x = torch.arange(125, dtype=torch.float32, device="npu").reshape(5, 5, 5).transpose(0, 1)

    torch._dynamo.reset()
    compiled = torch.compile(
        lambda t: torch.ops.prims.rev.default(t, dims), backend="inductor", fullgraph=True,
        options={"npu_backend": "triton_experimental"})(x)
    assert torch.equal(compiled.cpu(), torch.ops.prims.rev.default(x.cpu(), dims))


@needs_npu
@_isolated_npu
@torch._inductor.config.patch({"force_disable_caches": True})
def test_flip_on_contiguous_input_unchanged():
    torch.manual_seed(0)
    x = torch.randn(5, 5, 5, device="npu")

    torch._dynamo.reset()
    compiled = torch.compile(
        lambda t: torch.flip(t, [0]), backend="inductor", fullgraph=True,
        options={"npu_backend": "triton_experimental"})(x)
    assert torch.equal(compiled.cpu(), torch.flip(x.cpu(), [0]))


def _degenerate_base_tensor(base):
    numel = base[0] * base[1] * base[2]
    if numel:
        return torch.arange(numel, dtype=torch.float32, device="npu").reshape(base)
    return torch.empty(base, device="npu")


def _degenerate_rev_input(base):
    return _degenerate_base_tensor(base).transpose(0, 2)


@needs_npu
@pytest.mark.parametrize("base", [(2, 1, 3), (2, 0, 3), (2, 0, 0)])
@_isolated_npu
def test_eager_rev_row_major_premise_on_degenerate_sizes(base):
    # The fallback layout is declared with make_contiguous_strides_for (the c10
    # contiguous convention, sym_max(size, 1)) rather than the previous
    # FlexibleLayout.contiguous_strides (plain products).  The two agree while
    # every dim is 1 or larger and disagree exactly on 0-size dims: plain
    # products propagate a stride 0 (e.g. (0, 2, 1) for shape (3, 0, 2)) where
    # ATen allocation and the device kernel keep max(size, 1) (there (2, 2, 1)).
    # Pin the device side of that equivalence, so the declared layout keeps
    # matching what the kernel returns; (2, 1, 3) covers the agree side, the
    # other two the disagree side.  0-size dims also make torch report the
    # permuted view as contiguous, so these shapes cover the comparison the
    # guard performs on a degenerate-contiguous example output too.
    x = _degenerate_rev_input(base)
    out = torch.ops.prims.rev.default(x, [0])
    expected = tuple(int(s) for s in make_contiguous_strides_for(tuple(x.shape)))
    assert out.stride() == expected, (
        f"eager prims.rev(dims=[0]) on {tuple(x.shape)} returned stride "
        f"{out.stride()}, expected the c10 contiguous convention {expected}; "
        "the fallback layout declaration in _npu_fix_qr_fallback_layouts "
        "no longer matches the device"
    )


@needs_npu
@pytest.mark.parametrize("base", [(2, 1, 3), (2, 0, 3)])
@_isolated_npu
@torch._inductor.config.patch({"force_disable_caches": True})
def test_compiled_rev_on_degenerate_size_input_matches_eager(base):
    # (2, 1, 3) transposed is genuinely non-contiguous with a 1-size dim, so
    # this exercises the re-declaration path itself; (2, 0, 3) transposed is
    # degenerate-contiguous, and the guard's comparison against the c10
    # convention is what keeps a plain-product stride 0 from being declared
    # for the empty output.  Both must agree with eager.
    x = _degenerate_rev_input(base)

    torch._dynamo.reset()
    compiled = torch.compile(
        lambda t: torch.ops.prims.rev.default(t, [0]), backend="inductor", fullgraph=True,
        options={"npu_backend": "triton_experimental"})(x)
    assert torch.equal(compiled.cpu(), torch.ops.prims.rev.default(x.cpu(), [0]))
    assert compiled.shape == x.shape


@needs_npu
@pytest.mark.parametrize("base", [(2, 1, 3), (2, 0, 3)])
@_isolated_npu
@torch._inductor.config.patch({"force_disable_caches": True})
def test_compiled_rev_on_ingraph_permuted_degenerate_view_matches_eager(base):
    # An in-graph permuted view is also realized contiguous before the fallback
    # lands (same mechanism as guard 2), so this stays green on both sides;
    # measured green pre-fix and post-fix on 910B4 / CANN 9.3.0-beta.1.  The
    # red/green for the re-declaration half remains rot90's backward, where the
    # permuted view comes from the autograd transpose rather than a view of the
    # graph input.  This pins that the guard leaves the degenerate in-graph
    # path alone on both the 1-size (agree side) and 0-size (degenerate-
    # contiguous) shapes.
    x = _degenerate_base_tensor(base)

    torch._dynamo.reset()
    compiled = torch.compile(
        lambda t: torch.ops.prims.rev.default(t.transpose(0, 2), [0]),
        backend="inductor", fullgraph=True,
        options={"npu_backend": "triton_experimental"})(x)
    expected = torch.ops.prims.rev.default(x.transpose(0, 2), [0])
    assert torch.equal(compiled.cpu(), expected.cpu())


if __name__ == "__main__":
    # Direct script execution (used by test/run_test.py in CI): run all tests
    # inside one dedicated pytest child process with the TE backend fixed
    # before import, avoiding per-test interpreter startup overhead in CI.
    env = os.environ.copy()
    env[_SUBPROCESS_ENV] = "1"
    env["TORCHINDUCTOR_NPU_BACKEND"] = "triton_experimental"
    extra_args = sys.argv[1:] or ["-v"]
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", str(Path(__file__).resolve()), *extra_args],
        env=env,
    )
    sys.exit(proc.returncode)
