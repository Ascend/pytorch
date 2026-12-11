# Owner(s): ["module: inductor"]
"""Keep backend registration and linalg cases in an isolated test process."""
import os
import subprocess
import sys
import unittest


if __name__ == "__main__":
    import torch
    import torch_npu  # noqa: F401
    import torch_npu._inductor  # noqa: F401
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch._inductor.utils import run_and_get_code
    from torch.testing._internal.common_utils import (
        TestCase,
        instantiate_parametrized_tests,
        parametrize,
        run_tests,
    )

    def _spd(n, device, batch=0, requires_grad=False):
        # Square, symmetric positive definite, so svd / cholesky / eigh all apply.
        a = torch.arange(1, n * n + 1, dtype=torch.float32).reshape(n, n) / (n * n)
        a = a + a.t() + n * torch.eye(n)
        if batch:
            a = a.unsqueeze(0).repeat(batch, 1, 1)
        return a.to(device).requires_grad_(requires_grad)

    def _fake_outputs(fn, a):
        # Exercise public dispatch rather than calling the Meta function directly,
        # so a missing registration is also caught.
        with FakeTensorMode() as mode:
            return fn(mode.from_tensor(a))

    @instantiate_parametrized_tests
    class TestLinalgFactorizationMeta(TestCase):
        def assert_same_layout(self, fake, eager):
            for i, (f, e) in enumerate(zip(fake, eager)):
                if not isinstance(e, torch.Tensor):
                    continue
                self.assertEqual(f.shape, e.shape, msg=f"output {i} shape")
                self.assertEqual(f.dtype, e.dtype, msg=f"output {i} dtype")
                self.assertEqual(f.device, e.device, msg=f"output {i} device")
                self.assertEqual(f.stride(), e.stride(), msg=f"output {i} stride")

        @parametrize("device", ["cpu", "npu"])
        @parametrize("batch", [0, 2])
        @parametrize("full_matrices", [False, True])
        @parametrize("shape", [(3, 3), (5, 3), (3, 5), (1, 4), (2, 3, 0), (2, 0, 3)])
        def test_svd_fake_layout_matches_eager(self, device, batch, full_matrices, shape):
            if device == "npu" and not torch.npu.is_available():
                self.skipTest("requires NPU")
            if shape == (3, 3):
                a = _spd(3, device, batch)
            else:
                a = torch.arange(torch.Size(shape).numel(), dtype=torch.float32).reshape(shape)
                if batch:
                    a = a.unsqueeze(0).repeat(batch, *([1] * len(shape)))
                a = a.to(device)

            def fn(x):
                return torch.linalg.svd(x, full_matrices=full_matrices)

            self.assert_same_layout(_fake_outputs(fn, a), fn(a))

        @parametrize("device", ["cpu", "npu"])
        @parametrize("batch", [0, 2])
        def test_svdvals_fake_layout_matches_eager(self, device, batch):
            # compute_uv=False keeps U/Vh degenerate; the override must not touch it.
            if device == "npu" and not torch.npu.is_available():
                self.skipTest("requires NPU")
            a = _spd(3, device, batch)
            fn = torch.linalg.svdvals
            self.assert_same_layout([_fake_outputs(fn, a)], [fn(a)])

        @parametrize("device", ["cpu", "npu"])
        @parametrize("batch", [0, 2])
        @parametrize("op", ["cholesky_ex", "cholesky_ex_upper", "eigh"])
        def test_neighbour_factorizations_keep_declared_layout(self, device, batch, op):
            # These keep the upstream column-major declaration on npu because that
            # is what the device returns for them; guards the svd-only override.
            if device == "npu" and not torch.npu.is_available():
                self.skipTest("requires NPU")
            fns = {
                "cholesky_ex": lambda x: torch.linalg.cholesky_ex(x),
                "cholesky_ex_upper": lambda x: torch.linalg.cholesky_ex(x, upper=True),
                "eigh": lambda x: torch.ops.aten._linalg_eigh(x, "L", True),
            }
            a = _spd(5, device, batch)
            fn = fns[op]
            self.assert_same_layout(_fake_outputs(fn, a), fn(a))

        @unittest.skipIf(not torch.npu.is_available(), "requires NPU")
        @parametrize("name", ["svd_u", "svd_vh", "pinv"])
        def test_compile_layout_matches_eager(self, name):
            torch._dynamo.reset()
            self.addCleanup(torch._dynamo.reset)
            fns = {
                "svd_u": lambda x: torch.linalg.svd(x)[0],
                "svd_vh": lambda x: torch.linalg.svd(x)[2],
                "pinv": lambda x: torch.linalg.pinv(x),
            }
            fn = fns[name]
            a = _spd(5, "npu")

            eager = fn(a)
            with torch._inductor.config.patch({"size_asserts": True, "force_disable_caches": True}):
                compiled = torch.compile(
                    fn, fullgraph=True, options={"npu_backend": "triton_experimental"}
                )(a)
            torch.testing.assert_close(compiled, eager)
            self.assertEqual(compiled.stride(), eager.stride())

        @unittest.skipIf(not torch.npu.is_available(), "requires NPU")
        @parametrize("dynamic", [False, True])
        @parametrize("shape", [(5, 3), (3, 5)])
        def test_rectangular_svd_weighted_consumer(self, dynamic, shape):
            a = torch.arange(1, 16, device="npu", dtype=torch.float32).reshape(shape)

            def fn(x, w):
                u = torch.linalg.svd(x, full_matrices=False)[0]
                return (u * w).sum(1)

            # Both rectangular shapes need at least min(m, n) weights per row.
            weights = torch.arange(1, shape[0] * min(shape) + 1, device="npu", dtype=a.dtype).reshape(
                shape[0], min(shape))
            torch._dynamo.reset()
            try:
                compiled = torch.compile(fn, fullgraph=True, dynamic=dynamic,
                                         options={"npu_backend": "triton_experimental", "force_disable_caches": True,
                                                  "implicit_fallbacks": False})
                actual, codes = run_and_get_code(compiled, a, weights)
                self.assertIn("aten._linalg_svd", "\n".join(codes))
                self.assertEqual(actual, fn(a, weights))
            finally:
                torch._dynamo.reset()

    run_tests()

else:
    class TestLinalgFactorizationMetaSuite(unittest.TestCase):
        def test_factorization_suite(self):
            env = os.environ.copy()
            env["TORCHINDUCTOR_NPU_BACKEND"] = "triton_experimental"
            result = subprocess.run([sys.executable, os.path.abspath(__file__)],
                                    env=env, capture_output=True, text=True, timeout=900)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            print(result.stdout + result.stderr, end="")
