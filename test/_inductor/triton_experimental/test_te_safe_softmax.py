import functools
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import torch_npu  # noqa: F401

_SUBPROCESS_ENV = "_TORCH_NPU_SAFE_SOFTMAX_TEST_SUBPROCESS"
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


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires an NPU device")
@pytest.mark.parametrize("width", [3, 512])
@_isolated_npu
def test_safe_softmax_preserves_fully_masked_rows(width):
    torch.manual_seed(0)
    x = torch.randn(2, width, 4, device="npu")
    x[0, :, 3] = float("-inf")
    x[1, 0, 2] = float("-inf")
    x.requires_grad_(True)
    grad_output = torch.randn_like(x)

    def fn(t):
        return torch.ops.aten._safe_softmax.default(t, 1)

    def forward_backward(f):
        y = f(x)
        (grad,) = torch.autograd.grad(y, x, grad_output)
        return y.cpu(), grad.cpu()

    torch._dynamo.reset()
    eager = forward_backward(fn)
    compiled = forward_backward(
        torch.compile(fn, fullgraph=True, options={"npu_backend": "triton_experimental"})
    )
    torch.testing.assert_close(compiled, eager)
    assert torch.count_nonzero(compiled[0][0, :, 3]) == 0
    assert torch.count_nonzero(compiled[1][0, :, 3]) == 0


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires an NPU device")
@_isolated_npu
def test_safe_softmax_single_masked_row_with_shape_checks():
    x = torch.full((10,), float("-inf"), device="npu", requires_grad=True)
    fn = torch.ops.aten._safe_softmax.default
    with torch._inductor.config.patch(
        {
            "test_configs.runtime_triton_dtype_assert": True,
            "test_configs.runtime_triton_shape_assert": True,
            # Pinned off, unrelated to this guard: the online-softmax codegen
            # path (prepare_softmax_online / online_softmax_combine) cannot
            # compile these single-row reductions and fails the whole config
            # list with NoTritonConfigsError. It reproduces on a bare
            # torch.softmax of the same shapes with no _safe_softmax in the
            # graph, so it is not introduced here. Drop this pin once the
            # online-softmax path compiles for single-row reductions again.
            "online_softmax": False,
        }
    ):
        compiled = torch.compile(
            fn, fullgraph=True, options={"npu_backend": "triton_experimental"}
        )
        actual = compiled(x, 0)
        (grad,) = torch.autograd.grad(actual, x, torch.ones_like(actual))
    torch.testing.assert_close(actual.cpu(), torch.zeros(10))
    torch.testing.assert_close(grad.cpu(), torch.zeros(10))


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires an NPU device")
@_isolated_npu
def test_safe_softmax_single_row_2d_with_shape_checks():
    # Same single-row reduction as the 1-D case above, but at rank 2: the
    # decomposition must take the SAME path for both (no rank special case).
    x = torch.full((1, 16), float("-inf"), device="npu", requires_grad=True)
    fn = torch.ops.aten._safe_softmax.default
    with torch._inductor.config.patch(
        {
            "test_configs.runtime_triton_dtype_assert": True,
            "test_configs.runtime_triton_shape_assert": True,
            # Pinned off, unrelated to this guard: the online-softmax codegen
            # path (prepare_softmax_online / online_softmax_combine) cannot
            # compile these single-row reductions and fails the whole config
            # list with NoTritonConfigsError. It reproduces on a bare
            # torch.softmax of the same shapes with no _safe_softmax in the
            # graph, so it is not introduced here. Drop this pin once the
            # online-softmax path compiles for single-row reductions again.
            "online_softmax": False,
        }
    ):
        torch._dynamo.reset()
        compiled = torch.compile(
            fn, fullgraph=True, options={"npu_backend": "triton_experimental"}
        )
        actual = compiled(x, 1)
        (grad,) = torch.autograd.grad(actual, x, torch.ones_like(actual))
    torch.testing.assert_close(actual.cpu(), torch.zeros(1, 16))
    torch.testing.assert_close(grad.cpu(), torch.zeros(1, 16))


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires an NPU device")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@_isolated_npu
def test_safe_softmax_mixed_inf_nan_rows(dtype):
    # Row 0 is fully masked -> zeros. Row 1 mixes -inf with NaN and is NOT
    # fully masked: upstream's all(eq(-inf)) is False there and so is
    # amax(...)==-inf (amax propagates NaN), so the guard must not fire and
    # the NaN must survive into the output exactly as in eager.
    neg = float("-inf")
    nan = float("nan")
    x = torch.tensor(
        [[neg, neg, neg], [neg, nan, neg], [1.0, 2.0, neg]],
        device="npu",
        dtype=dtype,
    )
    fn = torch.ops.aten._safe_softmax.default
    expected = fn(x, 1)
    torch._dynamo.reset()
    compiled = torch.compile(
        fn, fullgraph=True, options={"npu_backend": "triton_experimental"}
    )(x, 1)
    assert compiled.dtype == expected.dtype
    torch.testing.assert_close(
        compiled.float().cpu(), expected.float().cpu(), equal_nan=True
    )
    assert torch.count_nonzero(compiled[0]) == 0
    assert torch.isnan(compiled[1]).any(), "the -inf/NaN row must not be zeroed"


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires an NPU device")
@_isolated_npu
def test_safe_softmax_narrowing_compute_dtype():
    # dtype=float16 on a float32 input: the guard runs on the ORIGINAL input
    # (upstream torch.softmax(self, dim, dtype) semantics) and zeros_like/where
    # follow the COMPUTE dtype.
    #
    # Note on what is deliberately NOT asserted here: a value that is finite in
    # float32 but overflows to -inf in float16 (e.g. -3.0e38) would discriminate
    # a pre-cast from a post-cast guard, but it cannot be used as an oracle in a
    # compiled test. With the default torch._inductor.config.triton.
    # codegen_upcast_to_fp32=True, Inductor fuses the narrowing cast into the
    # softmax and keeps the opmath in float32, so the f32->f16->f32 round trip is
    # elided and the compiled result differs from eager for such a value. That is
    # upstream dtype-propagation behaviour, independent of this guard (it
    # reproduces on torch.ops.aten._softmax(x.to(float16), ...) with no
    # _safe_softmax involved), so it is not pinned down by this test.
    x = torch.tensor(
        [[float("-inf"), float("-inf")], [1.0, 2.0]],
        device="npu",
        dtype=torch.float32,
    )
    fn = torch.ops.aten._safe_softmax.default
    expected = fn(x, 1, torch.float16)
    torch._dynamo.reset()
    compiled = torch.compile(
        fn, fullgraph=True, options={"npu_backend": "triton_experimental"}
    )(x, 1, torch.float16)
    assert compiled.dtype == torch.float16 == expected.dtype
    torch.testing.assert_close(
        compiled.float().cpu(), expected.float().cpu(), equal_nan=True
    )
    assert torch.count_nonzero(compiled[0]) == 0


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires an NPU device")
@pytest.mark.parametrize("src_dtype", [torch.float16, torch.bfloat16])
@_isolated_npu
def test_safe_softmax_widening_compute_dtype(src_dtype):
    # dtype=float32 on a half input: zeros_like/where must follow the COMPUTE
    # dtype, not the input dtype.
    x = torch.tensor(
        [[float("-inf"), float("-inf")], [1.0, 2.0]], device="npu", dtype=src_dtype
    )
    fn = torch.ops.aten._safe_softmax.default
    expected = fn(x, 1, torch.float32)
    torch._dynamo.reset()
    compiled = torch.compile(
        fn, fullgraph=True, options={"npu_backend": "triton_experimental"}
    )(x, 1, torch.float32)
    assert compiled.dtype == torch.float32 == expected.dtype
    torch.testing.assert_close(compiled.cpu(), expected.cpu(), equal_nan=True)
    assert torch.count_nonzero(compiled[0]) == 0


@pytest.mark.skipif(not torch.npu.is_available(), reason="requires an NPU device")
@pytest.mark.parametrize("dim", [0, -1])
@pytest.mark.parametrize("value", [3.0, float("-inf")])
@_isolated_npu
def test_safe_softmax_rank0_scalar_matches_upstream(dim, value):
    # A 0-d input must not be indexed shape-first: the pre-fix gate evaluated
    # ``x.shape[dim]`` on the empty shape and raised IndexError before the
    # guard could delegate. Upstream keeps scalar semantics (finite -> 1,
    # all -inf -> 0 for BOTH dim values), so the compiled path must agree with
    # eager instead of crashing during decomposition.
    x = torch.tensor(value, device="npu")
    fn = torch.ops.aten._safe_softmax.default
    expected = fn(x, dim)
    torch._dynamo.reset()
    compiled = torch.compile(
        fn, fullgraph=True, options={"npu_backend": "triton_experimental"}
    )(x, dim)
    torch.testing.assert_close(compiled.cpu(), expected.cpu(), equal_nan=True)
    expected_value = 0.0 if value == float("-inf") else 1.0
    assert compiled.item() == expected_value


if __name__ == "__main__":
    # Direct script execution (used by test/run_test.py in CI): run all tests
    # inside one dedicated pytest child process with the TE backend fixed
    # before import, so CI executes the test suite instead of exiting cleanly
    # without running any tests.
    env = os.environ.copy()
    env[_SUBPROCESS_ENV] = "1"
    env["TORCHINDUCTOR_NPU_BACKEND"] = "triton_experimental"
    extra_args = sys.argv[1:] or ["-v"]
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", str(Path(__file__).resolve()), *extra_args],
        env=env,
    )
    sys.exit(proc.returncode)
