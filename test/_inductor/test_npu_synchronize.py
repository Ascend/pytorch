# Owner(s): ["module: tests"]

import torch
from torch.testing._internal.common_utils import run_tests, TestCase, load_tests
from torch._inductor.utils import run_and_get_code
import torch_npu
import torch_npu.testing
from version_mark import runIfVersion

# load_tests from torch.testing._internal.common_utils is used to automatically filter tests for
# sharding on sandcastle. This line silences flake warnings
load_tests = load_tests


# History of this test:
# 1. MR !27578 (2025-12-08) registered torch_npu.npu.utils.synchronize as
#    SkipFunctionVariable and added assertNotIn("synchronize", full_code) to
#    confirm the call broke out of the compiled graph.
# 2. MR !29074 (2026-01-06) moved it to TorchInGraphFunctionVariable (no longer
#    skipped) without updating this test. Because no Dynamo handler existed,
#    AOT make_fx re-tracing executed and dropped the Python call, so the
#    assertion kept passing accidentally.
# 3. MR !45998 (2026-09-09) added @runIfVersion(max="2.13") during CI
#    allowlist filtering without revisiting the assertion semantics.
# 4. PR #50047 fixes the lost-wait bug (#6282) by translating synchronize()
#    into the side-effecting upstream op streams::synchronize_device. The
#    generated Inductor code must therefore retain that call while still
#    compiling the surrounding arithmetic into Triton kernels.
class TestSynchronizeInGraph(TestCase):

    @runIfVersion(max="2.13")
    def test_synchronize_retained_in_compiled_graph(self):

        def func_with_synchronize(x):
            y = x + 1.0
            torch_npu.npu.utils.synchronize()
            return y * 2.0

        x = torch.randn(32, 16, device="npu", dtype=torch.float32)
        expected = (x + 1.0) * 2.0
        compiled_func = torch.compile(func_with_synchronize, backend="inductor", dynamic=False)
        result, inductor_code_list = run_and_get_code(compiled_func, x)
        torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-5)
        full_code = "\n".join(inductor_code_list)
        # Verify the upstream side-effecting sync op is retained instead of
        # being executed and dropped during AOT make_fx re-tracing.
        self.assertIn("streams.synchronize_device", full_code)
        self.assertIn("async_compile.triton", full_code)


if __name__ == "__main__":
    run_tests()
