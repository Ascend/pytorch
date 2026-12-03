# Copyright (c) 2026, Huawei Technologies Co., Ltd
#
# Owner(s): ["module: inductor"]
"""TE fallback for torch_npu-private backward ops.

Strict compiled-vs-eager gradient regressions for npu:: private backward on
triton_experimental.  Fake/eager metadata checks live in op-plugin:
test/test_custom_ops/test_private_backward_meta.py.
"""

import os
import unittest

os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "triton_experimental")

import torch
from torch._inductor import config
from torch.testing._internal.common_utils import (
    TestCase,
    run_tests,
)

import torch_npu  # noqa: F401
from torch_npu.utils._dynamo import register_inductor_npu


register_inductor_npu()

requires_npu = unittest.skipUnless(torch.npu.is_available(), "requires an NPU")


class TestTePrivateBackwardFallback(TestCase):
    """Strict compiled-vs-eager gradient regressions for npu:: private backward."""

    def _check_compiled_grad(self, fn, *inputs):
        grads = []
        for compiled in (False, True):
            ins = [i.detach().clone().requires_grad_(True) for i in inputs]
            if compiled:
                f = torch.compile(
                    fn,
                    backend="inductor",
                    fullgraph=True,
                    options={"npu_backend": "triton_experimental"},
                )
                try:
                    with (
                        config.patch("implicit_fallbacks", False),
                        config.patch("force_disable_caches", True),
                    ):
                        torch._dynamo.reset()
                        f(*ins).backward()
                finally:
                    torch._dynamo.reset()
            else:
                fn(*ins).backward()
            grads.append([i.grad for i in ins])
        for eager_g, compiled_g in zip(*grads):
            self.assertEqual(compiled_g.dtype, eager_g.dtype)
            self.assertEqual(compiled_g.shape, eager_g.shape)
            self.assertEqual(compiled_g, eager_g)

    def test_private_backward_ops_listed_for_explicit_fallback(self):
        from torch_npu._inductor.triton_experimental.lowering_fallback_list import (
            EXPLICIT_FALLBACK_LIST,
        )

        npu = torch.ops.npu
        # Exactly these six concrete OpOverloads: existing L1 Meta + !6241 new5.
        expected = (
            npu.l1_loss_backward.default,
            npu.npu_renorm_backward.default,
            npu.stft_backward.default,
            npu.fft_r2c_backward.default,
            npu.fft_c2r_backward.default,
            npu.repeat_interleave_backward_tensor.default,
        )
        for op in expected:
            self.assertIsInstance(op, torch._ops.OpOverload)
            self.assertIn(op, EXPLICIT_FALLBACK_LIST)

    @requires_npu
    def test_l1_private_backward_compiles_and_matches_eager(self):
        def smooth_l1(x, target):
            return torch.nn.functional.smooth_l1_loss(x, target, beta=0)

        for dtype, fn in (
            (torch.float32, torch.nn.functional.l1_loss),
            (torch.float16, smooth_l1),
            (torch.float32, smooth_l1),
        ):
            with self.subTest(dtype=dtype, loss=fn.__name__):
                self._check_compiled_grad(
                    fn,
                    torch.randn(5, 5, device="npu", dtype=dtype),
                    torch.randn(5, 5, device="npu", dtype=dtype),
                )

    @requires_npu
    def test_renorm_backward_compiles_and_matches_eager(self):
        self._check_compiled_grad(
            lambda x: torch.renorm(x, 2, 1, 0.5).sum(),
            torch.randn(5, 5, 5, device="npu"),
        )

    @requires_npu
    def test_repeat_interleave_backward_tensor_private_op_compiles_and_matches_eager(self):
        # Test the tensor-repeats gradient op independently of the forward scan.
        repeats = torch.tensor([1, 2, 3, 1], device="npu", dtype=torch.long)
        op = torch.ops.npu.repeat_interleave_backward_tensor.default

        def fn(grad_output, self_tensor, repeats):
            return op(grad_output, self_tensor, repeats, 0)

        self_tensor = torch.randn(4, device="npu")
        grad_output = torch.randn(7, device="npu")
        eager = op(grad_output, self_tensor, repeats, 0)

        compiled = torch.compile(
            fn,
            backend="inductor",
            fullgraph=True,
            options={"npu_backend": "triton_experimental"},
        )
        try:
            with (
                config.patch("implicit_fallbacks", False),
                config.patch("force_disable_caches", True),
            ):
                torch._dynamo.reset()
                got = compiled(grad_output, self_tensor, repeats)
        finally:
            torch._dynamo.reset()

        self.assertEqual(got.dtype, eager.dtype)
        self.assertEqual(got.shape, eager.shape)
        self.assertEqual(got, eager)

    # No compiled-vs-eager check for stft: the traced stft forward still carries
    # non-functional in-place view ops (aten.transpose_ / aten.squeeze_), so
    # AOTAutograd rejects the graph ("expected to have an entirely functional
    # graph") before the backward op is ever reached. That blocker is unrelated
    # to the fake impl -- its metadata is covered in the op-plugin test -- and
    # is tracked separately.
    @requires_npu
    def test_fft_r2c_backward_compiles_and_matches_eager(self):
        def fn(x):
            return torch.view_as_real(torch.fft.rfft(x)).sum()

        self._check_compiled_grad(fn, torch.randn(32, device="npu"))

    @requires_npu
    def test_fft_c2r_backward_compiles_and_matches_eager(self):
        def fn(x):
            return torch.fft.irfft(torch.view_as_complex(x)).sum()

        # Original 1-D sample, unchanged.
        self._check_compiled_grad(fn, torch.randn(17, 2, device="npu"))

        # Pointwise-preceded batch, N=256 (>128; 129 freq bins), weighted
        # output loss: stride misreads on the Triton backward consumer show up.
        w256 = torch.randn(4, 256, device="npu")  # fixed, not differentiated

        def fn_pointwise_batch(x):
            return (torch.fft.irfft(torch.view_as_complex(x.sin()), n=256) * w256).sum()

        self._check_compiled_grad(fn_pointwise_batch, torch.randn(4, 129, 2, device="npu"))

        # Non-last transform axis + weighted gradient; complex pair last dim 2.
        def fn_nonlast_weighted(x, w):
            z = torch.view_as_complex(x.sin())  # pointwise-preceded
            y = torch.fft.irfft(z, n=32, dim=1)  # non-last transform axis
            return (y * w).sum()  # weighted gradient

        self._check_compiled_grad(
            fn_nonlast_weighted,
            torch.randn(3, 17, 5, 2, device="npu"),
            torch.randn(3, 32, 5, device="npu"),
        )

        # Multiaxis transform (irfftn over dims 1,2) + matching weighted loss.
        def fn_multiaxis_weighted(x, w):
            z = torch.view_as_complex(x.sin())  # pointwise-preceded; last dim 2
            y = torch.fft.irfftn(z, s=(8, 16), dim=(1, 2))
            return (y * w).sum()

        self._check_compiled_grad(
            fn_multiaxis_weighted,
            torch.randn(3, 5, 9, 2, device="npu"),
            torch.randn(3, 8, 16, device="npu"),
        )


if __name__ == "__main__":
    run_tests()
