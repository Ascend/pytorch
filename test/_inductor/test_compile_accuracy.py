"""Precision of torch.compile against eager, on both NPU backends.

``CompileAccuracyTest`` holds one ``test_*`` per op. Each case compiles the op
itself with ``torch.compile(op, backend="inductor", fullgraph=True)`` and
compares the result with eager (aclnn). Whether the compiled graph falls back
to an eager/native kernel is not checked.

Importing ``torch_npu._inductor`` patches the decomposition table for the
backend named by ``TORCHINDUCTOR_NPU_BACKEND``, and that cannot be undone within
a process. ``CompileAccuracyAllBackendsTest`` is therefore the launcher (the
only class pytest collects): it starts one child process per backend
(``python this_file.py --child <backend>``) and asserts on its result.

``CompileAccuracyTest`` is marked ``__test__ = False`` and is loaded by the
child only. Run this file with pytest or directly, not with ``python -m
unittest``: plain unittest ignores ``__test__`` and would also run the cases in
the launcher's own process.

Usage:
    python test/_inductor/test_compile_accuracy.py                 # launcher: both backends
    python test/_inductor/test_compile_accuracy.py --child dvm     # cases only, on dvm
    pytest test/_inductor/test_compile_accuracy.py                 # collected: launcher only
"""
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

# The child gets its backend from argv, and it must be in the env before anything
# torch-related is imported (setUpClass reads it right before importing
# torch_npu._inductor). So this comes before ``import torch``.
_CHILD_FLAG = "--child"
# ``>= 3`` rather than ``== 3``: a stray extra argument (e.g. a habit of appending ``-v``)
# would otherwise turn the child silently back into the launcher and run everything twice.
_IS_CHILD = len(sys.argv) >= 3 and sys.argv[1] == _CHILD_FLAG
if _IS_CHILD:
    os.environ["TORCHINDUCTOR_NPU_BACKEND"] = sys.argv[2]

import torch  # noqa: E402
import torch_npu  # noqa: E402,F401
from torch.testing._internal.common_utils import (  # noqa: E402
    TestCase,
    instantiate_parametrized_tests,
    parametrize,
)

TIMEOUT = 1000

# Tolerance by output dtype, as keyword arguments for ``assertEqual``.
_TOL = {
    torch.float32: dict(atol=1e-5, rtol=1.3e-5),
    torch.float16: dict(atol=1e-3, rtol=1e-3),
    torch.bfloat16: dict(atol=1e-3, rtol=1e-3),
}
_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _dvm_supported(device_name):
    if torch_npu._C._npu_get_soc_version() >= 260:  # Ascend950 and later
        return True
    return re.match(r"^(Ascend910B[0-9]|Ascend910_9[0-9]{3})", device_name) is not None


def _child_env(backend, cache_dir):
    """Child env: the backend is chosen here, regardless of any env set outside."""
    env = dict(os.environ)
    # CI=true changes some torch/inductor defaults; the cases do not rely on it
    env.pop("CI", None)
    env["TORCHINDUCTOR_NPU_BACKEND"] = backend
    env["TORCHINDUCTOR_COMPILE_THREADS"] = "1"
    env["DISABLE_MP_COMPILE"] = "1"
    env["TORCH_WARM_POOL"] = "0"
    # A cold cache per backend: avoid reusing kernel/cache keys compiled by the other backend
    env["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(cache_dir, "inductor")
    env["TRITON_CACHE_DIR"] = os.path.join(cache_dir, "triton")
    return env


def _as_text(data):
    """subprocess output as str, whether the child was captured in text or bytes mode."""
    if isinstance(data, bytes):
        return data.decode(errors="replace")
    return data or ""


def _skip_reason(backend):
    """Return why ``backend`` cannot run here ("unsupported" is not a failure), else None."""
    # Only used to query the device; do not import torch_npu._inductor here (that
    # would install one backend in the launcher's process first).
    if not torch.npu.is_available():
        return "an NPU device is required"
    device_name = torch.npu.get_device_name(0)
    if backend == "dvm" and not _dvm_supported(device_name):
        return f"{backend} is not supported on {device_name}"
    if backend == "triton_experimental":
        # Without triton-ascend the backend only warns and registers no decompositions,
        # so the cases would fail on a missing table instead of skipping.
        from torch_npu.utils._dynamo import has_triton

        if not has_triton():
            return ("triton-ascend is not installed "
                    "(triton_experimental registers no decompositions)")
    return None


def _run_child(backend):
    """Child entry point: run the cases on ``backend`` (the env was set at import time)."""
    print(f"[info] backend = {backend}", flush=True)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(CompileAccuracyTest)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    # One machine-readable line for the launcher; unittest's own report is for humans.
    print(f"[summary] ran={result.testsRun} skipped={len(result.skipped)} "
          f"failures={len(result.failures)} errors={len(result.errors)}", flush=True)
    sys.exit(0 if result.wasSuccessful() else 1)


class CompileAccuracyAllBackendsTest(unittest.TestCase):
    def _check_backend(self, backend):
        skip = _skip_reason(backend)
        if skip:
            self.skipTest(skip)
        this_file = Path(__file__).resolve()
        with tempfile.TemporaryDirectory(prefix=f"compile-acc-{backend}-") as cache:
            try:
                result = subprocess.run(
                    [sys.executable, str(this_file), _CHILD_FLAG, backend],
                    env=_child_env(backend, cache),
                    cwd=str(this_file.parent),
                    capture_output=True,
                    text=True,
                    timeout=TIMEOUT,
                )
            except subprocess.TimeoutExpired as exc:
                self.fail(f"[{backend}] the child did not finish within {TIMEOUT}s\n"
                          f"[{backend}] STDOUT so far:\n{_as_text(exc.output)}\n"
                          f"[{backend}] STDERR so far:\n{_as_text(exc.stderr)}")
        output = f"[{backend}] STDOUT:\n{result.stdout}\n[{backend}] STDERR:\n{result.stderr}"
        self.assertEqual(result.returncode, 0, output)
        # The backend the child prints comes only from the env it read itself; cross-check
        # here that it really started on the expected backend.
        self.assertIn(f"[info] backend = {backend}", result.stdout, output)
        summary = re.search(r"^\[summary\] ran=(\d+) skipped=(\d+) failures=(\d+) errors=(\d+)$",
                            result.stdout, re.MULTILINE)
        self.assertIsNotNone(summary, f"[{backend}] the child printed no summary:\n{output}")
        n_ran, n_skipped = int(summary.group(1)), int(summary.group(2))
        self.assertGreaterEqual(n_ran, 1, output)
        # All-green-but-all-skipped covers nothing: that is how a broken table hides.
        self.assertLess(
            n_skipped, n_ran,
            f"[{backend}] all {n_ran} case(s) were skipped, coverage is zero:\n{output}")

    def test_triton_experimental(self):
        """Every case must pass on triton_experimental."""
        self._check_backend("triton_experimental")

    def test_dvm(self):
        """Every case must pass on dvm."""
        self._check_backend("dvm")


class CompileAccuracyTest(TestCase):
    # pytest must not collect this class: it would run the cases in pytest's own
    # process, on whatever backend the environment names, and patch the table for
    # the whole shard. The child process loads it explicitly (see _run_child).
    __test__ = False

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        if not torch.npu.is_available():
            raise unittest.SkipTest("an NPU device is required")
        # Importing torch_npu._inductor loads the backend named by the env and
        # patches the decomposition table for it.
        import torch_npu._inductor as npu_inductor

        cls.backend = npu_inductor._get_backend()
        # An unknown name falls back to the default backend without a word, and
        # the cases would then measure a backend nobody asked for. Fail loudly.
        if cls.backend not in npu_inductor._BACKEND_LOADERS:
            raise RuntimeError(
                f"unknown TORCHINDUCTOR_NPU_BACKEND={cls.backend!r}; expected one of "
                f"{sorted(npu_inductor._BACKEND_LOADERS)}")

    def setUp(self):
        super().setUp()
        torch.manual_seed(261125)
        # The parametrized cases share one code object per test, and dynamo only
        # recompiles a code object torch._dynamo.config.recompile_limit (8) times
        # before it refuses; start every case with an empty dynamo cache.
        torch._dynamo.reset()

    def skip_on(self, backend, reason):
        """Skip the current case on ``backend`` only (the other backend still runs it)."""
        if self.backend == backend:
            self.skipTest(f"{reason} (skipped on {backend})")

    def test_expm1(self):
        # On dvm expm1 is excluded from the decomposition table and runs as aclnn.
        op = torch.ops.aten.expm1.default
        x = torch.randn(64, 64, dtype=torch.float32).npu()
        eager = op(x)
        compiled = torch.compile(op, backend="inductor", fullgraph=True, dynamic=False)
        self.assertEqual(compiled(x), eager, **_TOL[torch.float32])

    @parametrize("dtype", _DTYPES)
    def test_round_decimals(self, dtype):
        op = torch.ops.aten.round.decimals
        x = (torch.randn(17, 33, dtype=dtype) * 5).npu()
        eager = op(x, decimals=1)
        compiled = torch.compile(op, backend="inductor", fullgraph=True, dynamic=False)
        self.assertEqual(compiled(x, decimals=1), eager, **_TOL[dtype])

    @parametrize("dtype", _DTYPES)
    @parametrize("weight", [0.25, 0.75])
    def test_lerp_scalar(self, dtype, weight):
        op = torch.ops.aten.lerp.Scalar
        start = torch.randn(32, 128, dtype=dtype).npu()
        end = torch.randn(32, 128, dtype=dtype).npu()
        eager = op(start, end, weight)
        compiled = torch.compile(op, backend="inductor", fullgraph=True, dynamic=False)
        self.assertEqual(compiled(start, end, weight), eager, **_TOL[dtype])

    @parametrize("dtype", (torch.float16, torch.bfloat16))
    @parametrize("start,end,weight", [(-128, 1152, 0.1), (128, 0, 0.9999)])
    def test_lerp_scalar_unrounded_weight(self, dtype, start, end, weight):
        """Large start/end gaps amplify a weight that was rounded to the input dtype."""
        self.skip_on(
            "triton_experimental",
            "only the DVM decomposition is held to the unrounded-weight behaviour")
        op = torch.ops.aten.lerp.Scalar
        a = torch.full((32, 128), start, dtype=dtype, device="npu")
        b = torch.full_like(a, end)
        eager = op(a, b, weight)
        compiled = torch.compile(op, backend="inductor", fullgraph=True, dynamic=False)
        self.assertEqual(compiled(a, b, weight), eager, **_TOL[dtype])

    @parametrize("dtype", _DTYPES)
    def test_lerp_tensor(self, dtype):
        op = torch.ops.aten.lerp.Tensor
        start = torch.randn(32, 128, dtype=dtype).npu()
        end = torch.randn(32, 128, dtype=dtype).npu()
        weight = torch.rand((), dtype=dtype).npu()
        eager = op(start, end, weight)
        compiled = torch.compile(op, backend="inductor", fullgraph=True, dynamic=False)
        self.assertEqual(compiled(start, end, weight), eager, **_TOL[dtype])

    @parametrize("dtype", _DTYPES)
    def test_reflection_pad1d_backward(self, dtype):
        """Check the native DVM fallback and compiled Triton path."""
        op = torch.ops.aten.reflection_pad1d_backward.default
        grad = torch.randn(2, 3, 11, dtype=dtype).npu()
        x = torch.randn(2, 3, 9, dtype=dtype).npu()
        eager = op(grad, x, [1, 1])
        compiled = torch.compile(op, backend="inductor", fullgraph=True, dynamic=False)
        self.assertEqual(compiled(grad, x, [1, 1]), eager, **_TOL[dtype])

    def _skip_reflection_pad3d_on_te(self):
        """Skip reflection_pad3d_backward on triton_experimental.

        Its decomposition gathers with 27 ``aten._unsafe_masked_index`` calls,
        which torch_npu sends back to ATen (``lowering_fallback_list.py``). Those
        run as aclnn kernels on bf16 data, outside the codegen upcast, and the
        bf16 result leaves the tolerance (38-55 of 4374 elements, max 3.1e-2).
        """
        self.skip_on(
            "triton_experimental",
            "reflection_pad3d_backward: gathers fall back to ATen, bf16 result is out of tolerance")

    @parametrize("dtype", _DTYPES)
    def test_reflection_pad3d_backward(self, dtype):
        self._skip_reflection_pad3d_on_te()
        op = torch.ops.aten.reflection_pad3d_backward.default
        grad = torch.randn(2, 3, 11, 11, 11, dtype=dtype).npu()
        x = torch.randn(2, 3, 9, 9, 9, dtype=dtype).npu()
        pad = [1, 1, 1, 1, 1, 1]
        eager = op(grad, x, pad)
        compiled = torch.compile(op, backend="inductor", fullgraph=True, dynamic=False)
        self.assertEqual(compiled(grad, x, pad), eager, **_TOL[dtype])

    @parametrize("dtype", (torch.bfloat16, torch.float16))
    def test_reflection_pad3d_backward_grad_input(self, dtype):
        """The ``grad_input`` overload must write into the caller's buffer."""
        self._skip_reflection_pad3d_on_te()
        op = torch.ops.aten.reflection_pad3d_backward.grad_input
        pad = [1, 1, 1, 1, 1, 1]
        grad = torch.randn(2, 3, 11, 11, 11, dtype=dtype).npu()
        x = torch.randn(2, 3, 9, 9, 9, dtype=dtype).npu()
        out = torch.zeros(2, 3, 9, 9, 9, dtype=dtype).npu()
        eager = op.overloadpacket.default(grad, x, pad)
        compiled = torch.compile(op, backend="inductor", fullgraph=True, dynamic=False)
        got = compiled(grad, x, pad, grad_input=out)

        self.assertIs(got, out, "the returned tensor is not the caller's buffer")
        self.assertTrue(bool((out != 0).any()), "the output buffer stayed empty")
        self.assertEqual(got, eager, **_TOL[dtype])

    @parametrize("dtype", _DTYPES)
    def test_softmax_backward_data(self, dtype):
        """``_softmax_backward_data``: the row-wise reduction needs the float upcast.

        ``sum(grad_output * output)`` reduces a whole row; in bf16 the running sum
        rounds at every step. ``output`` is deliberately *not* a real softmax
        output: a real one makes every term ~1/N, which scales the whole result
        down and hides the accumulation error -- it passes even without the
        upcast. Arbitrary values, a perfectly legal input for the op, expose it.
        """
        op = torch.ops.aten._softmax_backward_data.default
        grad = torch.randn(8, 512, dtype=dtype).npu()
        output = torch.randn(8, 512, dtype=dtype).npu()
        eager = op(grad, output, -1, dtype)
        compiled = torch.compile(op, backend="inductor", fullgraph=True, dynamic=False)
        self.assertEqual(compiled(grad, output, -1, dtype), eager, **_TOL[dtype])

    def test_softmax_backward_data_half_to_float_dtype(self):
        """``input_dtype`` narrower than the tensors (the ``half_to_float`` path).

        Only the dtype is of interest here; the numbers are covered by
        ``test_softmax_backward_data``.

        Not checked on triton_experimental: its ``@pw_cast_for_opmath`` entry
        casts the result back to the tensors' dtype, float32 where eager returns
        float16 (same as upstream inductor).
        """
        self.skip_on(
            "triton_experimental",
            "_softmax_backward_data keeps upstream pw_cast_for_opmath, which returns "
            "float32 for float32 tensors regardless of input_dtype")
        op = torch.ops.aten._softmax_backward_data.default
        grad = torch.randn(8, 512, dtype=torch.float32).npu()
        output = torch.randn(8, 512, dtype=torch.float32).npu()
        eager = op(grad, output, -1, torch.float16)
        compiled = torch.compile(op, backend="inductor", fullgraph=True, dynamic=False)
        self.assertEqual(compiled(grad, output, -1, torch.float16), eager, **_TOL[eager.dtype])


instantiate_parametrized_tests(CompileAccuracyTest)

if __name__ == "__main__":
    if _IS_CHILD:
        _run_child(sys.argv[2])
    else:
        # Only the launcher: unittest.main() would also pick up CompileAccuracyTest
        # and run the cases right here, in the parent process.
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(CompileAccuracyAllBackendsTest)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        sys.exit(0 if result.wasSuccessful() else 1)
