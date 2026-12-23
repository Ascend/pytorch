import functools
import subprocess
import sys
import textwrap

import torch
import torch_npu  # noqa: F401
import torch_npu._inductor  # noqa: F401
from torch._inductor import metrics
from torch._inductor.utils import run_and_get_code
from torch.nn.attention.flex_attention import flex_attention
from torch.testing import FileCheck
from torch_npu.testing.testcase import TestCase, run_tests
from version_mark import runIfVersion


class TestFlexAttention(TestCase):
    def setUp(self):
        super().setUp()
        torch._dynamo.reset()
        metrics.reset()

    @runIfVersion(max="2.13")
    def test_epilogue_fused(self):
        @torch.compile
        def f(q, k, v):
            return flex_attention(q, k, v).cos()

        q, k, v = (
            torch.randn(1, 8, 1024, 64, device="npu") for _ in range(3)
        )
        _, code = run_and_get_code(f, q, k, v)

        # FileCheck().check("triton_tem_fused").check_not("poi_fused_cos").run(
        #     code[0]
        # )
        accessed_bytes = 1 * 8 * 1024 * 64 * torch.float32.itemsize
        num_accesses = 6
        # TODO: Get rid of this fudge factor
        # We need this fudge factor for now as we write the extraneous logsumexp
        num_accesses += 1
        self.assertLess(metrics.num_bytes_accessed, accessed_bytes * num_accesses)

    @runIfVersion(max="2.13")
    def test_kernel_options_argument_is_respected(self):
        make_tensor = functools.partial(
            torch.randn,
            (2, 2, 128, 64),
            device="npu",
            dtype=torch.float32,
            requires_grad=True,
        )
        q, k, v = make_tensor(), make_tensor(), make_tensor()

        _, code = run_and_get_code(
            torch.compile(flex_attention),
            q,
            k,
            v,
            kernel_options={"BLOCK_M": 16},
        )

        FileCheck().check("BLOCK_M : tl.constexpr = 16").run(code[0])

    def test_score_mod_without_wrapper_metadata(self):
        if not torch.npu.is_available():
            self.skipTest("requires an NPU")

        # Keep this import order: the flex_attention reference must exist
        # before NPU inductor installs its FlexAttention wrapper.
        code = """
            import torch
            from torch.nn.attention.flex_attention import (
                create_block_mask,
                flex_attention,
                noop_mask,
            )
            import torch_npu  # noqa: F401
            import torch_npu._inductor  # noqa: F401

            torch.manual_seed(0)
            batch, heads, sequence, head_dim = 1, 1, 128, 64

            def score_mod(score, _batch, _head, _q_idx, _kv_idx):
                return score * 2

            block_mask = create_block_mask(
                noop_mask, batch, heads, sequence, sequence, device="npu"
            )
            q = torch.randn(batch, heads, sequence, head_dim, device="npu")
            k = torch.randn_like(q)
            v = torch.randn_like(q)
            grad_out = torch.randn_like(q)

            def run(fn):
                q_ = q.detach().clone().requires_grad_(True)
                k_ = k.detach().clone().requires_grad_(True)
                v_ = v.detach().clone().requires_grad_(True)
                output = fn(q_, k_, v_, score_mod=score_mod, block_mask=block_mask)
                output.backward(grad_out)
                return q_.grad, k_.grad, v_.grad

            eager_grads = run(flex_attention)
            compiled_grads = run(torch.compile(flex_attention, fullgraph=True))
            for name, eager, compiled in zip(
                ("dQ", "dK", "dV"), eager_grads, compiled_grads
            ):
                torch.testing.assert_close(
                    eager,
                    compiled,
                    atol=2e-5,
                    rtol=2e-5,
                    msg=lambda msg: f"{name}: {msg}",
                )
        """
        result = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(code)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    run_tests()
