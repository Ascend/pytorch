# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Call the real capture helper; isolate backend imports from the test runner."""
import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


class TestPreparedIndexShapeTracking(unittest.TestCase):
    def test_nested_cast_keeps_prepared_shape_source(self):
        if __name__ != "__main__":
            # Re-enter this file in a subprocess: the triton_experimental
            # backend is selected through TORCHINDUCTOR_NPU_BACKEND before
            # torch_npu's codegen modules are imported, and that selection
            # cannot be undone in-process once the test runner has imported
            # them, so the exercise must run in a fresh interpreter.
            env = os.environ.copy()
            env["TORCHINDUCTOR_NPU_BACKEND"] = "triton_experimental"
            result = subprocess.run([sys.executable, str(Path(__file__).resolve())],
                                    env=env, capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            return

        import torch
        from torch._inductor import config
        from torch.utils._sympy.value_ranges import ValueRanges

        from torch_npu._inductor.triton_experimental.codegen import triton as npu_triton_codegen
        from torch_npu._inductor.triton_experimental.codegen.triton import (
            NPUTritonCSEVariable,
            NPUTritonKernelOverrides,
        )

        def variable():
            return NPUTritonCSEVariable("tmp", ValueRanges.unknown(), torch.int32, ("XBLOCK",))

        kernel = SimpleNamespace(_npu_linearize=True, _npu_index_expr_capture=None)
        track = NPUTritonKernelOverrides._track_index_expr_shape

        def index(expr, dtype):
            kernel._npu_index_expr_capture.append("prepared")
            return variable()

        def cast(expr, dtype):
            track(index, expr, dtype)
            return variable()

        with (
            mock.patch.object(npu_triton_codegen, "V", SimpleNamespace(kernel=kernel)),
            config.patch("test_configs.runtime_triton_shape_assert", True),
        ):
            result = track(cast, "original", None)
            self.assertEqual(result._npu_shape_op, ("index_expr", ("prepared",), {}))
            self.assertIsNone(kernel._npu_index_expr_capture)

            def fail(expr, dtype):
                raise RuntimeError("emission failed")

            with self.assertRaisesRegex(RuntimeError, "emission failed"):
                track(fail, "original", None)
            self.assertIsNone(kernel._npu_index_expr_capture)


if __name__ == "__main__":
    unittest.main()
