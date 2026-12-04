import os

os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "triton_experimental")

import torch
import torch_npu  # noqa: F401
from testutils import TestUtils
from torch._inductor.utils import run_and_get_triton_code
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize,
    run_tests,
)


class TestScanSafeDomain(TestUtils):
    """gitcode #6119: the scan safe-domain guard keeps the upstream cumsum
    lowering for innermost-axis scans on rank >= 2 over fp16/bf16/fp32 and
    routes everything else to the extern fallback. cumprod stays on the
    lowering blacklist (!49886): re-owning it for the verified domain needs a
    paired non-degradation measurement in that domain first, so every cumprod
    shape must keep the extern route here too."""

    def _code_for(self, op, x, dim=-1):
        return run_and_get_triton_code(
            torch.compile(lambda t: op(t, dim), backend="inductor"), x
        )

    def _assert_triton_and_close(self, op, x, dim=-1):
        # the route marker only proves a triton kernel was emitted; the
        # numeric comparison against eager is the version-stable contract
        self.assertIn("@npu_triton_heuristics.", self._code_for(op, x, dim))
        compiled = torch.compile(lambda t: op(t, dim), backend="inductor")
        # the triton scan accumulates at the input width while the aclnn
        # eager kernel upcasts to fp32: long fp16 reductions drift by a few
        # ulps (CI fp16 leg: 5/4096 elements, max_abs 0.0625, max_rel 1.2e-3,
        # just past the fp16 default rtol). Structural breakage is O(1), far
        # outside this envelope.
        torch.testing.assert_close(compiled(x), op(x, dim), rtol=1e-2, atol=1e-2)

    @parametrize("dtype", ["float16", "bfloat16", "float32"])
    def test_innermost_cumsum_triton_and_close(self, dtype):
        x = torch.rand((32, 128), device="npu", dtype=getattr(torch, dtype))
        self._assert_triton_and_close(torch.cumsum, x)

    def test_cumprod_stays_blacklisted(self):
        x = torch.rand((32, 128), device="npu", dtype=torch.float16)
        for dim in (-1, 0):
            self.assertNotIn(
                "@npu_triton_heuristics.", self._code_for(torch.cumprod, x, dim)
            )

    def test_1d_scan_extern(self):
        x = torch.rand((64,), device="npu", dtype=torch.float16)
        for op in (torch.cumsum, torch.cumprod):
            self.assertNotIn("@npu_triton_heuristics.", self._code_for(op, x))

    def test_non_innermost_scan_extern(self):
        x = torch.rand((8, 64), device="npu", dtype=torch.float16)
        for op in (torch.cumsum, torch.cumprod):
            self.assertNotIn("@npu_triton_heuristics.", self._code_for(op, x, dim=0))

    @parametrize("shape", [(1, 512), (1, 1, 64)])
    def test_size1_xnumel_scan_extern(self, shape):
        # xnumel == 1 is the actual #6105 trigger (1D is a special case)
        x = torch.rand(shape, device="npu", dtype=torch.float16)
        for op in (torch.cumsum, torch.cumprod):
            self.assertNotIn("@npu_triton_heuristics.", self._code_for(op, x, dim=-1))

    @parametrize("dtype", ["int32", "int64", "float64"])
    def test_explicit_output_dtype_extern(self, dtype):
        # the guard must check the explicit dtype= argument too, not only the
        # input dtype: an fp32 input with an unverified output dtype used to
        # bypass the guard into the triton scan (rmch review on this PR).
        # run_and_get_triton_code executes the compiled fn, so the params
        # must be dtypes aclnnCumsum can actually execute; bool is covered
        # by the routing-only test below (EZ1001: no DT_BOOL out kernel)
        x = torch.rand((8, 64), device="npu", dtype=torch.float32)
        dt = getattr(torch, dtype)
        # bypass _code_for: its dim-wrapper would pass two args to the
        # already dtype-bound lambda
        code = run_and_get_triton_code(
            torch.compile(lambda t: torch.cumsum(t, -1, dtype=dt), backend="inductor"),
            x,
        )
        self.assertNotIn("@npu_triton_heuristics.", code)

    def test_explicit_bool_output_dtype_routes_fallback(self):
        # bool out-dtype must hit the extern fallback too, but aclnnCumsum
        # has no DT_BOOL out kernel (EZ1001) so the routing is verified
        # without executing it: intercept FallbackKernel.create and assert
        # the guarded lowering routes there
        from unittest import mock
        from torch_npu._inductor.triton_experimental import lowering

        fake_x = mock.Mock(
            get_size=mock.Mock(return_value=[8, 64]),
            get_dtype=mock.Mock(return_value=torch.float32),
        )
        sentinel = object()
        with mock.patch(
            "torch._inductor.ir.FallbackKernel.create", return_value=sentinel
        ) as fb_create:
            res = lowering.lowerings[torch.ops.aten.cumsum.default](
                fake_x, -1, dtype=torch.bool
            )
        self.assertIs(res, sentinel)
        fb_create.assert_called_once()

    def test_scan_guard_install_idempotent(self):
        # repeated registrar invocations must not re-wrap or warn: the guard
        # marks its installed lowering on the function object itself
        # (a closure-level set resets on every _wrap call - rmch review)
        import logging
        from torch_npu._inductor.triton_experimental import lowering

        before = lowering.lowerings[torch.ops.aten.cumsum.default]
        records = []

        class _Capture(logging.Handler):
            def emit(self, record):
                records.append(record)

        logger = logging.getLogger("torch._inductor")
        handler = _Capture()
        logger.addHandler(handler)
        try:
            lowering._wrap_scan_safe_domain_guard()
            lowering._wrap_scan_safe_domain_guard()
        finally:
            logger.removeHandler(handler)
        self.assertIs(lowering.lowerings[torch.ops.aten.cumsum.default], before)
        warns = [r for r in records if "scan safe-domain guard" in r.getMessage()]
        self.assertEqual(warns, [])

    @parametrize("dtype", ["int64", "float64"])
    def test_explicit_output_dtype_numeric(self, dtype):
        # the extern fallback must stay numerically correct for unverified
        # output dtypes; bool is excluded because the extern cumsum kernel
        # support for bool on NPU is unverified (same EZ-gap class as the
        # aclnnCumprod DT_BOOL gap)
        dt = getattr(torch, dtype)
        x = torch.rand((8, 64), device="npu", dtype=torch.float32)
        compiled = torch.compile(
            lambda t: torch.cumsum(t, -1, dtype=dt), backend="inductor"
        )
        torch.testing.assert_close(compiled(x), torch.cumsum(x, -1, dtype=dt))


instantiate_parametrized_tests(TestScanSafeDomain)

if __name__ == "__main__":
    run_tests()
