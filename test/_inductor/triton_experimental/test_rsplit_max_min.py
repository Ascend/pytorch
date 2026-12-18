"""IR split selection and scalar extrema on NPU (issue #6403)."""

import os
import unittest
from types import SimpleNamespace
from unittest import mock

import sympy
import torch
from torch._inductor import config
from torch._inductor.ir import Reduction, ReductionHint
from torch._inductor.virtualized import V

from torch_npu._inductor.ir import num_splits
from torch_npu._inductor.triton_experimental import config as npu_config


class TestScalarSplitPolicy(unittest.TestCase):
    def _split(
        self, *, device="npu", dtype=torch.float32, op="max", output=(),
        shape=(8192, 29568), backend="triton_experimental", enabled=True,
    ):
        def hint(size):
            return int(size) if isinstance(size, (int, sympy.Integer)) else 1 << 23

        graph = SimpleNamespace(
            sizevars=SimpleNamespace(optimization_hint=hint), has_feature=lambda *_: False
        )
        with (
            mock.patch.dict(os.environ, TORCHINDUCTOR_NPU_BACKEND=backend),
            V.set_graph_handler(graph),
            config.patch(split_reductions=False),
            npu_config.patch(rsplit_outer=enabled),
        ):
            return num_splits(
                device=torch.device(device), dst_dtype=dtype, src_dtype=dtype,
                inner_fn=None, ranges=output, reduction_ranges=shape,
                reduction_type=op, reduction_numel=sympy.prod(shape),
            )

    def test_scalar_split(self):
        for op in ("max", "min"):
            for dtype in (torch.float16, torch.bfloat16, torch.float32):
                with self.subTest(op=op, dtype=dtype):
                    selected = self._split(op=op, dtype=dtype, output=(1, 1))
                    self.assertEqual(selected, (ReductionHint.INNER, 1024))
        for size in (1 << 22, (1 << 22) + 17):
            self.assertGreater(self._split(shape=(size,))[1], 1)

    def test_preserve_other_reductions(self):
        dynamic = sympy.Symbol("length", integer=True, positive=True)
        for options in (
            {"device": "cpu"}, {"backend": "triton"}, {"enabled": False},
            {"shape": ((1 << 22) - 1,)}, {"shape": (dynamic, 4096)},
            {"output": (16,)}, {"dtype": torch.int32}, {"dtype": torch.float64},
            {"op": "sum"}, {"op": "argmax"}, {"op": "argmin"},
        ):
            with self.subTest(options=options):
                self.assertEqual(self._split(**options)[1], 1)


@unittest.skipUnless(torch.npu.is_available(), "requires an NPU")
@mock.patch.dict(os.environ, TORCHINDUCTOR_NPU_BACKEND="triton_experimental")
class TestScalarSplitNumerics(unittest.TestCase):
    def setUp(self):
        torch._dynamo.reset()
        self.addCleanup(torch._dynamo.reset)
        for guard in (config.patch(fx_graph_cache=False), npu_config.patch(rsplit_outer=True)):
            guard.__enter__()
            self.addCleanup(guard.__exit__, None, None, None)

    def test_qat_scale(self):
        def scale(tensor):
            peak = tensor.abs().amax(dim=(0, 1), keepdim=True)
            return peak.clamp_min(1e-12) / 448.0

        data = torch.zeros((2048, 4096), dtype=torch.bfloat16, device="npu")
        data[-1, -1] = -56
        with mock.patch.object(Reduction, "create_multilayer", wraps=Reduction.create_multilayer) as split:
            actual = torch.compile(scale, fullgraph=True, dynamic=False)(data)
        split.assert_called_once()
        torch.testing.assert_close(actual, scale(data), atol=0, rtol=0)

    def test_nondivisible_tail_and_nan(self):
        for op, fill, tail in ((torch.amax, -11.0, -2.0), (torch.amin, 11.0, 2.0)):
            with self.subTest(op=op):
                data = torch.full(((1 << 22) + 17,), fill, device="npu")
                data[-1] = tail
                compiled = torch.compile(op, fullgraph=True, dynamic=False)
                torch.testing.assert_close(compiled(data), op(data), rtol=0, atol=0)
                data[-3] = float("nan")
                self.assertTrue(torch.isnan(compiled(data)).item())

    def test_strided_scalar_extrema(self):
        data = torch.randn((2048, 2048), dtype=torch.float16, device="npu").t()
        for op in (torch.max, torch.min):
            with self.subTest(op=op):
                actual = torch.compile(op, fullgraph=True, dynamic=False)(data)
                torch.testing.assert_close(actual, op(data), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
