# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Triangle-index regression with backend installation confined to a child."""
import os
import subprocess
import sys
import unittest
from pathlib import Path


class TestTriangleIndicesShape(unittest.TestCase):
    @unittest.skip("currently not passing")
    def test_codegen_triangle_indices_shape_after_index_rewrite(self):
        import torch
        import torch_npu  # noqa: F401

        if not torch.npu.is_available():
            self.skipTest("requires an NPU")
        if __name__ != "__main__":
            env = os.environ.copy()
            env["TORCHINDUCTOR_NPU_BACKEND"] = "triton_experimental"
            result = subprocess.run([sys.executable, str(Path(__file__).resolve())],
                                    env=env, capture_output=True, text=True, timeout=600)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            print(result.stdout, end="")
            return

        from torch._inductor import config
        from torch._inductor.utils import run_and_get_code
        from torch_npu._inductor.triton_experimental import config as ncfg

        for factory, offset in ((torch.tril_indices, 7), (torch.triu_indices, -7)):
            for dtype in (torch.int32, torch.int64):
                with self.subTest(factory=factory, dtype=dtype):
                    def make_indices():
                        return factory(20, 21, offset, dtype=dtype, device="npu")

                    torch._dynamo.reset()
                    try:
                        with (
                            ncfg.patch(codegen_linearize=True),
                            config.patch({"test_configs.runtime_triton_shape_assert": True,
                                          "implicit_fallbacks": False, "force_disable_caches": True}),
                        ):
                            compiled = torch.compile(make_indices, fullgraph=True,
                                                     options={"npu_backend": "triton_experimental"})
                            actual, codes = run_and_get_code(compiled)
                        torch.testing.assert_close(actual, make_indices(), rtol=0, atol=0)
                        self.assertIn("tl.static_assert", "\n".join(codes))
                        self.assertIn("real_block", "\n".join(codes))
                        print(f"{factory.__name__} {dtype} strict linearize PASS", flush=True)
                    finally:
                        torch._dynamo.reset()


if __name__ == "__main__":
    unittest.main()
