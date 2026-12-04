"""Decompose-only precision comparison: framework, cases and launcher in one file.

Three parts:

* ``DecomposeAccuracyBase``: the assertions and the two runners;
* ``DecomposeAccuracyTest``: one case per op, comparing the decomposed formulas
  against the eager (aclnn) op;
* ``DecomposeAccuracyAllBackendsTest``: the launcher, i.e. the only class pytest
  collects; it spawns one child process per backend and asserts on the child's
  result.

The cases themselves (``DecomposeAccuracyTest``) sit at the bottom of the file,
so that "which ops are covered" is one scroll away from the end.

The cases must run in a child process per backend: importing
``torch_npu._inductor`` patches the decomposition table for the backend named
by ``TORCHINDUCTOR_NPU_BACKEND``, and that cannot be undone within a process
(te's ``disable_implicit_decomposition`` is ``@run_once``, dvm's ``patch_decomp``
has an idempotence lock, ``restore_inductor_baseline()`` only resets
lowering/scheduler and never touches the table, and upstream entries removed by
``remove_decompositions`` have no way back). So:

* pytest collects only ``DecomposeAccuracyAllBackendsTest``, which spawns
  ``python this_file.py --child <backend>`` for each backend;
* ``DecomposeAccuracyTest`` is marked ``__test__ = False`` for pytest's sake and
  is loaded explicitly by the child. Run this file with pytest or directly, not
  with ``python -m unittest``: plain unittest ignores ``__test__`` and would run
  the cases in the parent as well.

Two modes, matching the two layers of the torch.compile pipeline:

* ``decompose-only`` (most cases, ``run_decomposed``): use aot_autograd to
  decompose the op and then execute the resulting graph as-is (the sub-ops go to
  aclnn native kernels), bypassing inductor's lowering/fusion/codegen entirely.
  Once it fails, the problem is definitely in the decomposition table/formulas
  and is not masked by codegen accuracy differences.
* ``full compile`` (``run_compiled``): go through real ``torch.compile``; use it
  only when "the decompose-only mode shows no problem and the issue is confirmed
  to be in the backend's own codegen (op emitter / MLIR reduction)", to tell such
  issues apart from decomposition-level ones.

Usage:
    python test/_inductor/test_decompose_accuracy.py                 # launcher: both backends
    python test/_inductor/test_decompose_accuracy.py --child dvm     # cases only, on dvm
    pytest test/_inductor/test_decompose_accuracy.py                 # collected: launcher only
"""
import functools
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

# The child gets its backend from argv, and it must be in the env before anything
# torch-related is imported (the base class reads it in setUpClass, right before
# importing torch_npu._inductor). So this comes before ``import torch``.
_CHILD_FLAG = "--child"
# ``>= 3`` rather than ``== 3``: a stray extra argument (e.g. a habit of appending ``-v``)
# would otherwise turn the child silently back into the launcher and run everything twice.
_IS_CHILD = len(sys.argv) >= 3 and sys.argv[1] == _CHILD_FLAG
if _IS_CHILD:
    os.environ["TORCHINDUCTOR_NPU_BACKEND"] = sys.argv[2]

import torch  # noqa: E402

TIMEOUT = 1000

class DecomposeAccuracyBase(unittest.TestCase):
    """Assertions and runners for decompose-only precision cases.

    Do not add ``test_*`` methods here; the cases belong to
    ``DecomposeAccuracyTest`` below.
    """

    @classmethod
    def setUpClass(cls):
        # Imported explicitly: with TORCH_DEVICE_BACKEND_AUTOLOAD=0 (setup.py sets it
        # for builds) a bare ``import torch`` leaves ``torch.npu`` undefined, and the
        # check below would raise AttributeError instead of skipping cleanly.
        import torch_npu  # noqa: F401

        if not torch.npu.is_available():
            raise unittest.SkipTest("an NPU device is required")

        # Importing torch_npu._inductor is intentional: it triggers _load_backend(),
        # which patches the decomposition table according to env (F401 expected).
        import torch_npu._inductor  # noqa: F401

        cls.backend = os.environ.get("TORCHINDUCTOR_NPU_BACKEND")
        # ``_BACKEND_LOADERS.get(backend, _load_triton_backend)`` maps any unknown name
        # (e.g. the typo "triton_experiment") to the default backend without a word,
        # and every case would then be skipped as "upstream decomposition" while the
        # "[info] backend = ..." line still reads fine. Fail loudly instead.
        if cls.backend not in torch_npu._inductor._BACKEND_LOADERS:
            raise RuntimeError(
                f"unknown TORCHINDUCTOR_NPU_BACKEND={cls.backend!r}; expected one of "
                f"{sorted(torch_npu._inductor._BACKEND_LOADERS)}")

        cls.TOL = {
            torch.float32: dict(atol=1e-5, rtol=1.3e-5),
            torch.float16: dict(atol=1e-3, rtol=1e-3),
            torch.bfloat16: dict(atol=1e-3, rtol=1e-3),
        }

    def setUp(self):
        torch.manual_seed(261125)
        self._idx = 0

    def tearDown(self):
        # Every case compiles its own generated function body (see _bind), so the
        # dynamo cache only grows; drop it between cases.
        torch._dynamo.reset()

    def _next(self):
        self._idx += 1
        return self._idx

    # -- assertions ---------------------------------------------------------
    def assert_matches(self, ref, got, msg="", tight=True):
        """``got`` must match the eager reference ``ref`` (dtype/shape strict, numerics per tol).

        Every elementwise decision (tolerance, NaN pairing, mismatched Inf, empty tensors,
        shape) is left to ``torch.testing.assert_close`` / ``torch.isclose``. What is
        written here is only what torch has no API for: looking up the tolerance by dtype
        and, in the relaxed mode, counting how many elements are off.
        """
        g_list = got if isinstance(got, (tuple, list)) else (got,)
        r_list = ref if isinstance(ref, (tuple, list)) else (ref,)
        self.assertEqual(len(g_list), len(r_list), f"{msg}: output count mismatch")
        for k, (g, r) in enumerate(zip(g_list, r_list)):
            g_is_tensor, r_is_tensor = isinstance(g, torch.Tensor), isinstance(r, torch.Tensor)
            # A decomposition that returns None (or a scalar) where the eager op returns a
            # tensor must fail, not be skipped by the tensor-only branch below.
            self.assertEqual(g_is_tensor, r_is_tensor,
                             f"{msg}: output {k} is {type(g).__name__}, "
                             f"reference is {type(r).__name__}")
            if not g_is_tensor:
                self.assertEqual(g, r, f"{msg}: output {k} value mismatch")
                continue
            self.assertEqual(g.dtype, r.dtype, f"{msg}: output {k} dtype {g.dtype} != {r.dtype}")
            # torch.isclose broadcasts, so a shape mismatch would silently compare
            # unrelated element pairs in the relaxed branch below.
            self.assertEqual(tuple(g.shape), tuple(r.shape),
                             f"{msg}: output {k} shape {tuple(g.shape)} != {tuple(r.shape)}")
            if r.dtype not in self.TOL:
                # Non-float outputs (e.g. batch_norm's uint8 reserve) have no tolerance:
                # they must match bit-exactly. A float/complex dtype without an entry is a
                # gap in TOL, not a request for bit-exactness: complex tensors report
                # is_floating_point() == False and would otherwise land here unnoticed.
                if r.is_floating_point() or r.is_complex():
                    self.fail(f"{msg}: output {k} dtype {r.dtype} has no tolerance in TOL")
                torch.testing.assert_close(
                    g, r, msg=lambda err: f"{msg}: output {k} is not bit-exact\n{err}")
                continue
            tol = self.TOL[r.dtype]
            # Compare in fp32: fp16/bf16 arithmetic would round the difference and the
            # thresholds to the very precision the criterion is about.
            gf, rf = g.float(), r.float()
            if tight:
                # NaN pairing (equal_nan), mismatched Inf, empty tensors and the diagnostic
                # message all come from torch; equal_nan defaults to False there.
                torch.testing.assert_close(
                    gf, rf, rtol=tol["rtol"], atol=tol["atol"], equal_nan=True,
                    check_stride=False,
                    # A callable keeps torch's own mismatch count / max-diff / index
                    # report; a plain string would replace it entirely.
                    msg=lambda err: f"{msg}: output {k}\n{err}")
                continue
            # Relaxed to "a 1-ulp (unit in the last place) difference is allowed, and such
            # differences must be very few". Intended for ops where eager itself jitters by
            # 1-2 ulp at low precision and the output must be quantized to bf16 (bf16 has an
            # ulp of 0.0625 around 8.0): bit-exact equality is then neither possible nor
            # needed, but "large-area / multi-ulp deviation" must still be caught.
            finfo = torch.finfo(r.dtype)
            within_tol = torch.isclose(
                gf, rf, rtol=tol["rtol"], atol=tol["atol"], equal_nan=True)
            # The same threshold lifted by one ulp of the output dtype at each element's
            # magnitude, i.e. atol + rtol * |ref| + eps * |ref|.
            within_1ulp = torch.isclose(
                gf, rf, rtol=tol["rtol"] + finfo.eps,
                atol=tol["atol"] + finfo.eps * finfo.tiny, equal_nan=True)
            n_hard = int((~within_1ulp).sum())
            if n_hard:
                # Only a failing case pays for this extra reduction.
                diff = (gf - rf).abs().masked_fill(~torch.isfinite(gf - rf), 0)
                self.fail(
                    f"{msg}: output {k} has {n_hard} elements deviating by more than 1 ulp, "
                    f"max finite abs diff {float(diff.max()):.3e}")
            n_soft = int((~within_tol & within_1ulp).sum())
            self.assertLessEqual(
                n_soft, max(8, r.numel() // 1000),
                f"{msg}: output {k} has {n_soft}/{r.numel()} elements out of tolerance "
                f"(<1 ulp), which exceeds the 0.1% threshold")

    def assert_close_to_eager(self, op_fn, args, msg="", tight=True, forbid_op=None):
        """decompose-only mode: decomposed formulas must match eager (aclnn op).

        ``tight=False`` only relaxes the **numeric** criterion (the dtype/shape contract
        stays strict); for ops where eager itself jitters by 1-2 ulp and cannot be
        reproduced bit-exactly.

        ``forbid_op``: an OpOverload that must be gone from the decomposed graph. Being
        in the table is not enough: a decomposition may return NotImplemented for some
        dtypes at run time, the graph then keeps the op, and the case only proves
        eager == eager.
        """
        i = self._next()
        with torch.no_grad():
            ref = op_fn(*_clone_args(args))
            got, gm = self.run_decomposed(op_fn, args, i)
        self.assertIsNotNone(gm, f"{msg}: no decomposed graph was captured")
        if forbid_op is not None:
            self.assertNotIn(
                forbid_op, _graph_targets(gm),
                f"{msg}: {forbid_op} is still in the decomposed graph, so the case "
                f"would only compare eager against eager")
        self.assert_matches(ref, got, msg, tight=tight)

    def assert_compiled_close_to_eager(self, op_fn, args, msg="", tight=True):
        """full compile mode: the kernel built by the real backend must match eager."""
        i = self._next()
        with torch.no_grad():
            ref = op_fn(*_clone_args(args))
            got = self.run_compiled(op_fn, args, i)
        self.assert_matches(ref, got, msg, tight=tight)

    def _skip_if_not_decomposed(self, op):
        """Skip this case when ``op`` has no NPU decomposition on the current backend.

        Both of the following make the case always green without constituting
        coverage, so we must skip instead of pretending it passed:

        1. The op is not in the table at all. For instance no ``batch_norm``
           overload is in dvm's table (it goes to aclnn), so the decomposition
           code never runs.
        2. The entry in the table is the upstream copy bundled with torch.
           Decompositions such as ``aten.native_batch_norm.default`` also exist
           in the upstream table, and on the ``default`` (deprecated) backend
           torch_npu does not override it, so the case would run the upstream
           formulas and not a single line of the decomposition functions changed
           in this repo.

        Note: a torch_npu fix that merely *wraps* an upstream formula (e.g.
        ``pw_cast_for_opmath`` keeps ``__module__`` of the wrapped function) is
        invisible to this check and would be skipped as "upstream". Cases that
        cover such a fix must not go through here.
        """
        fn = self.lookup_decomp(op)
        if fn is None:
            self.skipTest(f"{op} is not decomposed on backend {self.backend} (goes to a native kernel)")
        if not _is_npu_decomp(fn):
            self.skipTest(
                f"{op} uses the upstream decomposition on backend {self.backend}"
                f" ({_decomp_owner(fn)}); no decomposition code from this repo ran")

    @staticmethod
    def lookup_decomp(op):
        """Return the decomposition registered for an *OpOverload*, or None.

        The table is keyed by OpOverload only, never by OpOverloadPacket, and two
        overloads of one op can have different owners (on triton_experimental
        ``native_batch_norm.default`` is NPU but ``native_batch_norm.out`` is
        upstream). So the exact overload must be given; a packet is rejected.
        """
        from torch._inductor.decomposition import select_decomp_table

        if not isinstance(op, torch._ops.OpOverload):
            raise TypeError(
                f"pass an OpOverload (e.g. {op}.default), not {type(op).__name__} {op}")
        return select_decomp_table().get(op)

    # -- runners ------------------------------------------------------------
    @staticmethod
    def run_decomposed(fn_factory, args, idx):
        """Compile fn_factory into a "decompose-only" version and run it."""
        from torch._dynamo.backends.common import aot_autograd
        from torch._inductor.decomposition import select_decomp_table

        record = []

        def _eager_fw(gm, example_inputs):
            record.append(gm)
            return gm.forward

        backend = aot_autograd(fw_compiler=_eager_fw, decompositions=select_decomp_table)
        # fullgraph=True: a graph break would compile several sub-graphs, and only the
        # inspected one goes through aot_autograd decomposition.
        compiled = torch.compile(_bind(fn_factory, idx), backend=backend, fullgraph=True)
        with torch.no_grad():
            out = compiled(*_clone_args(args))
        return out, record[0] if record else None

    @staticmethod
    def run_compiled(fn_factory, args, idx):
        """Go through the real compilation pipeline (current backend), for dvm codegen-layer issues."""
        compiled = torch.compile(_bind(fn_factory, idx), backend="inductor", fullgraph=True)
        with torch.no_grad():
            return compiled(*_clone_args(args))


def _clone_args(args):
    """Clone tensor arguments; leave scalars/None (e.g. bias=None, dim=1) untouched."""
    return [a.clone() if isinstance(a, torch.Tensor) else a for a in args]


def _graph_targets(gm):
    """Call targets of the decomposed graph (post-AOTAutograd, pre-lowering)."""
    return {n.target for n in gm.graph.nodes if n.op == "call_function"}


def _bind(fn_factory, idx):
    """Give every case its own function body so dynamo's code-object cache does not cross graphs."""
    ns = {"_fn": fn_factory}
    exec(f"def _case_{idx}(*a):\n    return _fn(*a)\n", ns)
    return ns[f"_case_{idx}"]


def _unwrap_decomp(fn):
    """Strip ``functools.partial`` to get the real decomposition function."""
    while isinstance(fn, functools.partial):
        fn = fn.func
    return fn


def _decomp_owner(fn):
    return getattr(_unwrap_decomp(fn), "__module__", "?") or "?"


def _is_npu_decomp(fn):
    """Whether the decomposition is registered by torch_npu, not by upstream torch."""
    return _decomp_owner(fn).startswith("torch_npu")


def _dvm_supported(device_name):
    import torch_npu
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
    import torch_npu  # noqa: F401  only used to query the device; do not import torch_npu._inductor
    # (that would install one backend in the parent process first, costing an extra cold
    # start and making "who installed which table" harder to reason about)

    if not torch.npu.is_available():
        return "an NPU device is required"
    device_name = torch.npu.get_device_name(0)
    if backend == "dvm" and not _dvm_supported(device_name):
        return f"{backend} is not supported on {device_name}"
    if backend == "triton_experimental":
        # _load_triton_experimental_backend() only warns and returns *before*
        # _register_triton_experimental_decompositions() when triton-ascend is
        # missing, so the cases would fail on a missing table instead of skipping.
        from torch_npu.utils._dynamo import has_triton

        if not has_triton():
            return ("triton-ascend is not installed "
                    "(triton_experimental registers no decompositions)")
    return None


def _run_child(backend):
    """Child entry point: run the cases on ``backend`` (the env was set at import time)."""
    print(f"[info] backend = {backend}", flush=True)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(DecomposeAccuracyTest)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    # One machine-readable line for the launcher; unittest's own report is for humans.
    print(f"[summary] ran={result.testsRun} skipped={len(result.skipped)} "
          f"failures={len(result.failures)} errors={len(result.errors)}", flush=True)
    sys.exit(0 if result.wasSuccessful() else 1)


class DecomposeAccuracyAllBackendsTest(unittest.TestCase):
    def _check_backend(self, backend):
        skip = _skip_reason(backend)
        if skip:
            self.skipTest(skip)
        this_file = Path(__file__).resolve()
        with tempfile.TemporaryDirectory(prefix=f"decompose-acc-{backend}-") as cache:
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
        # here that it really started on the expected backend (otherwise the conclusion
        # "dvm was covered" is fake).
        self.assertIn(f"[info] backend = {backend}", result.stdout, output)
        # Parsing unittest's human-facing text is fragile; the child prints its own
        # counters on one stable line instead.
        summary = re.search(r"^\[summary\] ran=(\d+) skipped=(\d+) failures=(\d+) errors=(\d+)$",
                            result.stdout, re.MULTILINE)
        self.assertIsNotNone(summary, f"[{backend}] the child printed no summary:\n{output}")
        n_ran, n_skipped = int(summary.group(1)), int(summary.group(2))
        self.assertGreaterEqual(n_ran, 1, output)
        # All-green-but-all-skipped covers nothing: that is how a broken table or a
        # misspelled backend hides, so it must fail here.
        self.assertLess(
            n_skipped, n_ran,
            f"[{backend}] all {n_ran} case(s) were skipped, coverage is zero:\n{output}")

    def test_triton_experimental(self):
        """Every case must pass on triton_experimental."""
        self._check_backend("triton_experimental")

    def test_dvm(self):
        """Every case must pass on dvm."""
        self._check_backend("dvm")


class DecomposeAccuracyTest(DecomposeAccuracyBase):
    # pytest must not collect this class: it would run the cases in pytest's own
    # process, on whatever backend the environment names, and patch the table for
    # the whole shard. The child process loads it explicitly (see _run_child).
    __test__ = False

    def test_smoke(self):
        """Sentinel case: breaks when the environment or the base class itself is bad,
        so that shows up first and can be told apart from "the op really is wrong".

        The op must be one whose NPU decomposition is a *real formula on every
        backend*. ``aten.expm1.default`` decomposes into exp/full/sub on both
        triton_experimental and dvm. ``sigmoid`` would not do: it is not in the
        triton_experimental table, so the "decomposed" graph is the op itself and
        the case would only prove eager == eager. ``erf`` would not either: its
        triton_experimental override returns the op unchanged. And the sentinel
        asserts rather than skips, because a skipped sentinel is no sentinel.
        """
        op = torch.ops.aten.expm1.default
        fn = self.lookup_decomp(op)
        self.assertIsNotNone(fn, f"sentinel {op} is not decomposed on backend {self.backend}")
        self.assertTrue(_is_npu_decomp(fn),
                        f"sentinel {op} is not a torch_npu decomposition on backend {self.backend}")
        x = torch.randn(64, 64, dtype=torch.float32).npu()
        self.assert_close_to_eager(lambda t: op(t), (x,), "expm1 fp32", forbid_op=op)

    # ------------------------------------------------------------------
    # Pending cases: the problem they cover is not fixed yet. The fix wraps
    # *upstream* formulas with ``pw_cast_for_opmath``, which keeps the wrapped
    # function's ``__module__`` -- so once it lands, do NOT route these through
    # ``_skip_if_not_decomposed`` (it would skip them as "upstream"); just drop
    # the decorator.
    # ------------------------------------------------------------------
    PENDING = "pending: low-precision decompositions lack the opmath upcast (fix not merged yet)"

    @unittest.skip(PENDING)
    def test_round_decimals(self):
        for dt in (torch.bfloat16, torch.float16, torch.float32):
            x = (torch.randn(17, 33, dtype=dt) * 5).npu()
            self.assert_close_to_eager(
                lambda t: torch.ops.aten.round.decimals(t, decimals=1), (x,),
                f"round.decimals {dt}")

    @unittest.skip(PENDING)
    def test_lerp_scalar(self):
        for dt in (torch.bfloat16, torch.float16, torch.float32):
            a = torch.randn(32, 128, dtype=dt).npu()
            b = torch.randn(32, 128, dtype=dt).npu()
            for w in (0.3, 0.7):
                self.assert_close_to_eager(
                    lambda s, e, w=w: torch.ops.aten.lerp.Scalar(s, e, w), (a, b),
                    f"lerp.Scalar {dt} w={w}")

    @unittest.skip(PENDING)
    def test_lerp_tensor(self):
        for dt in (torch.bfloat16, torch.float16, torch.float32):
            a = torch.randn(32, 128, dtype=dt).npu()
            b = torch.randn(32, 128, dtype=dt).npu()
            w = torch.rand((), dtype=dt).npu()
            self.assert_close_to_eager(
                lambda s, e, ww: torch.ops.aten.lerp.Tensor(s, e, ww), (a, b, w),
                f"lerp.Tensor {dt}")

    @unittest.skip(PENDING)
    def test_reflection_pad3d_backward(self):
        for dt in (torch.bfloat16, torch.float16, torch.float32):
            g = torch.randn(2, 3, 11, 11, 11, dtype=dt).npu()
            x = torch.randn(2, 3, 9, 9, 9, dtype=dt).npu()
            self.assert_close_to_eager(
                lambda gg, xx: torch.ops.aten.reflection_pad3d_backward.default(
                    gg, xx, [1, 1, 1, 1, 1, 1]), (g, x),
                f"reflection_pad3d_backward {dt}")


if __name__ == "__main__":
    if _IS_CHILD:
        _run_child(sys.argv[2])
    else:
        # Only the launcher: unittest.main() would also pick up DecomposeAccuracyTest
        # and run the cases right here, in the parent process.
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(DecomposeAccuracyAllBackendsTest)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        sys.exit(0 if result.wasSuccessful() else 1)
