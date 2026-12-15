# Owner(s): ["module: inductor"]
import os
import unittest

os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "triton_experimental")

import torch
from torch._inductor import config
from torch._inductor.utils import run_and_get_code

import torch_npu  # noqa: F401
import torch_npu._inductor  # noqa: F401


def _compile(fn, *inputs):
    compiled = torch.compile(
        fn,
        backend="inductor",
        fullgraph=True,
        options={"npu_backend": "triton_experimental"},
    )
    # force_disable_caches: the TE codegen lives outside torch/_inductor, so a
    # change to triton_experimental/codegen/triton.py is not covered by the
    # upstream FX-graph cache key; a warm cache entry could serve module source
    # from a different TE revision. implicit_fallbacks=False: an op TE can no
    # longer lower must raise, not silently become an eager fallback (which
    # would satisfy the code assertions without exercising the exemption).
    with (
        config.patch("force_disable_caches", True),
        config.patch("implicit_fallbacks", False),
    ):
        return run_and_get_code(compiled, *inputs)


def _high_bits_tensor(dev, n=8):
    # High bits (bit 40) so a demotion to i32 would silently corrupt.
    return (torch.arange(1, n + 1, device=dev, dtype=torch.int64) + (1 << 40)) * 7


class TestInt64BitwiseNoDemote(unittest.TestCase):
    """issue #6295: the boundary i64->i32 demotion truncates int64 bitwise
    high bits. Kernels containing an int64 bitwise op must be exempted (kept
    native i64), so compiled == eager.

    The int64 bitwise/shift family splits into two codegen shapes:
    * Triton-lowered (pointwise, native i64): aten.bitwise_and/or/not reach a
      real kernel and MUST keep a *i64 pointer signature -- the exemption. The
      boundary demotion would otherwise emit *i32 and truncate high bits.
      int64 arithmetic fused into the same kernel (e.g. bitwise_and then mul)
      is also exempted, so a fused kernel keeps *i64 end to end.
    * Extern eager (TE fallback list): bitwise_xor / dunder shift / in-place
      variants and prims.bitwise_* compile to an eager call on the op's own
      namespace (torch.ops.aten.* or torch.ops.prims.*), which never demotes.
      These assert the specific extern call text only.

    A demoted *i32 kernel is a failure in either shape. int64 reduction (e.g.
    bitwise_and().sum()) is a known platform limit (NPU int reduce truncates
    regardless of demotion) and is intentionally out of scope here.
    """

    def _assert_triton(self, name, fn, *args):
        """An op that must lower to a Triton kernel: numeric equality plus a
        native *i64 signature (the exemption engaged) and no *i32 demotion."""
        eager = fn(*args).cpu()
        torch.npu.synchronize()
        got, codes = _compile(fn, *args)
        got = got.cpu()
        torch.npu.synchronize()
        self.assertEqual(got.tolist(), eager.tolist(), name)
        code = "\n".join(codes)
        self.assertIn("*i64", code, name)
        self.assertNotIn("*i32", code, name)

    def _assert_extern(self, name, fn, expect_prefix, *args):
        """An op on the TE fallback path: numeric equality plus the specific
        extern call prefix (torch.ops.aten.<op> or torch.ops.prims.<op>), and
        no demotion."""
        eager = fn(*args).cpu()
        torch.npu.synchronize()
        got, codes = _compile(fn, *args)
        got = got.cpu()
        torch.npu.synchronize()
        self.assertEqual(got.tolist(), eager.tolist(), name)
        code = "\n".join(codes)
        self.assertIn(expect_prefix, code, name)
        self.assertNotIn("*i32", code, name)

    @unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
    def test_int64_bitwise_lossless(self):
        dev = torch.device("npu:{}".format(torch.npu.current_device()))
        x = _high_bits_tensor(dev)
        # Mask carries both a high (bit 40) and a low field, so bitwise_and
        # also depends on the high bits and would differ if truncated to i32.
        m = torch.full((8,), (1 << 40) | 0x0F0F, dtype=torch.int64, device=dev)

        # Ops that lower to a Triton kernel: the exemption must engage (*i64).
        self._assert_triton("bitwise_and", torch.bitwise_and, x, m)
        self._assert_triton("bitwise_or", torch.bitwise_or, x, m)
        self._assert_triton("bitwise_not", torch.bitwise_not, x)

        # Ops on the TE fallback path: assert the exact extern call.
        self._assert_extern("bitwise_xor", torch.bitwise_xor,
                            "torch.ops.aten.bitwise_xor", x, m)
        self._assert_extern("rshift", lambda a: a >> 3,
                            "torch.ops.aten.__rshift__.Scalar", x)
        self._assert_extern("lshift", lambda a: a << 3,
                            "torch.ops.aten.__lshift__.Scalar", x)
        self._assert_extern("prims_bitwise_xor",
                            lambda a, b: torch.ops.prims.bitwise_xor(a, b),
                            "torch.ops.prims.bitwise_xor", x, m)
        self._assert_extern("prims_bitwise_and",
                            lambda a, b: torch.ops.prims.bitwise_and(a, b),
                            "torch.ops.prims.bitwise_and", x, m)
        self._assert_extern("prims_bitwise_or",
                            lambda a, b: torch.ops.prims.bitwise_or(a, b),
                            "torch.ops.prims.bitwise_or", x, m)
        self._assert_extern("prims_bitwise_not",
                            lambda a: torch.ops.prims.bitwise_not(a),
                            "torch.ops.prims.bitwise_not", x)

    @unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
    def test_int64_bitwise_fused_arithmetic(self):
        """int64 bitwise fused with int64 arithmetic must keep the whole
        kernel exempted: a *i64 signature end to end and exact numerics."""
        dev = torch.device("npu:{}".format(torch.npu.current_device()))
        # Larger input so inductor fuses bitwise + arithmetic into one kernel.
        x = _high_bits_tensor(dev, 4096)
        m = torch.full((4096,), (1 << 40) | 0x0F0F, dtype=torch.int64, device=dev)

        self._assert_triton(
            "fused_and_mul", lambda a, b: torch.bitwise_and(a, b) * 3 + 1, x, m
        )
        self._assert_triton(
            "fused_or_add", lambda a, b: torch.bitwise_or(a, b) + 5, x, m
        )
        self._assert_triton(
            "fused_and_lshift", lambda a, b: torch.bitwise_and(a, b) << 2, x, m
        )

    @unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
    def test_int32_bitwise_still_demotes(self):
        """No-regression control: without an int64 bitwise op the boundary
        demotion must stay active, so an int32 bitwise kernel keeps *i32 and
        never gains *i64 (the exemption must not leak into int32 kernels)."""
        dev = torch.device("npu:{}".format(torch.npu.current_device()))
        x = torch.arange(1, 9, device=dev, dtype=torch.int32) * 7
        m = torch.full((8,), 0x0F0F, dtype=torch.int32, device=dev)
        eager = torch.bitwise_and(x, m).cpu()
        torch.npu.synchronize()
        got, codes = _compile(torch.bitwise_and, x, m)
        got = got.cpu()
        torch.npu.synchronize()
        self.assertEqual(got.tolist(), eager.tolist())
        code = "\n".join(codes)
        self.assertIn("*i32", code)
        self.assertNotIn("*i64", code)


if __name__ == "__main__":
    unittest.main()
