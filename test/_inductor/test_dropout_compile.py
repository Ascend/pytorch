from unittest import mock, skipUnless

import torch
import torch.nn.functional as F
from torch._inductor import config
from torch._inductor.utils import run_and_get_code
from torch.testing._internal.common_utils import (
    run_tests,
    instantiate_parametrized_tests,
)
from testutils import TestUtils
import torch_npu  # noqa: F401
from torch_npu._inductor import config as npu_config
from version_mark import runIfVersion


def dropout_with_backward(x):
    y = F.dropout(x, p=0.5, training=True)
    loss = y.sum()
    (grad_x,) = torch.autograd.grad(loss, x)
    return loss, grad_x


class TestDropoutCompile(TestUtils):
    @runIfVersion(max="2.13")
    @config.patch(fallback_random=True)
    def test_dropout_compile(self):
        device = "npu"

        torch.manual_seed(0)
        eager_x = torch.randn(4, 8, device=device, requires_grad=True)
        compiled_x = eager_x.detach().clone().requires_grad_(True)

        torch.manual_seed(42)
        eager_loss, eager_grad = dropout_with_backward(eager_x)

        torch.manual_seed(42)
        compiled_fn = torch.compile(dropout_with_backward, backend="inductor")
        compiled_loss, compiled_grad = compiled_fn(compiled_x)

        self.assertEqual(eager_loss, compiled_loss)
        self.assertEqual(eager_grad, compiled_grad)

    @config.patch(fallback_random=False, force_disable_caches=True)
    def _run_random_both_paths(self, model, x):
        from torch_npu._inductor.codegen.scheduling import NPUTritonScheduling

        self.addCleanup(torch._dynamo.reset)
        self.addCleanup(torch.npu.set_rng_state, torch.npu.get_rng_state())

        def run():
            compiled = torch.compile(model, fullgraph=True)
            _, sources = run_and_get_code(compiled, x)
            # Replay all seed slots after compilation and autotuning.
            torch.npu.manual_seed(42)
            return compiled(x), "\n".join(sources)

        with mock.patch.object(NPUTritonScheduling, "_supports_planned_schedule", return_value=False):
            expected, community = run()
        self.assertIn("'requires_no_linear_block_remap': True", community)

        actual, source = run()
        self.assertNotIn("'requires_no_linear_block_remap': True", source)
        return actual, expected, source

    def test_linear_randn_matches_community_with_dtype_tolerances(self):
        def model(x):
            value = torch.randn_like(x)
            return value, value.half(), value.bfloat16()

        x = torch.ones(257, 131, device="npu")
        actual, expected, source = self._run_random_both_paths(model, x)
        self.assertIn("tl.randn(", source)
        torch.testing.assert_close(actual, expected)

    def test_linear_dropout_matches_community_counters(self):
        def model(x):
            return F.dropout(x, p=0.5), F.dropout(x, p=0.5)

        x = torch.ones(257, 131, device="npu", requires_grad=True)
        actual, expected, source = self._run_random_both_paths(model, x)
        self.assertIn("tl.rand(", source)
        self.assertFalse(torch.equal(actual[0], actual[1]))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        # On an all-ones input the scaled mask is also the input gradient.
        (grad,) = torch.autograd.grad(actual[0].sum(), x)
        torch.testing.assert_close(grad, actual[0], rtol=0, atol=0)

    @skipUnless(npu_config.is_ascend950, "Upstream randint64 requires uint64 remainder support")
    def test_linear_randint_matches_community_counters(self):
        def model(x):
            return torch.randint(-(2**35), 2**36 + 17, x.shape, device=x.device)

        x = torch.ones(257, 131, device="npu")
        actual, expected, source = self._run_random_both_paths(model, x)
        self.assertIn("triton_helpers.randint64(", source)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


instantiate_parametrized_tests(TestDropoutCompile)


if __name__ == "__main__":
    run_tests()
