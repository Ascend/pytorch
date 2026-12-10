"""End-to-end performance coverage for compact constant index expressions."""

import unittest
from statistics import median

import torch
import torch_npu  # noqa: F401 - register the NPU device backend
from torch._functorch import config as functorch_config
from torch._inductor import config as inductor_config
from torch._inductor.utils import run_and_get_code

from torch_npu._inductor import config as npu_config


@unittest.skipUnless(torch.npu.is_available() and npu_config.is_ascend950, "requires Ascend 950")
class TestConstantIndexExprPerformance(unittest.TestCase):
    def test_indexed_bmm_end_to_end_performance(self):
        def fn(query, qbias, indices, key, kbias):
            add_key = torch.ops.aten.add.Tensor(key, kbias)
            query16 = torch.ops.prims.convert_element_type.default(query, torch.float16)
            add_query = torch.ops.aten.add.Tensor(query16, qbias)
            q = torch.ops.aten.reshape.default(add_query, [-1, 1, 4, 64])
            q = torch.ops.aten.permute.default(q, [0, 2, 1, 3])
            q = torch.ops.aten.mul.Tensor(q, 0.125)
            q = torch.ops.aten.permute.default(q, [1, 0, 2, 3])
            q = torch.ops.aten.clone.default(q, memory_format=torch.contiguous_format)
            q = torch.ops.aten.reshape.default(q, [19808, 1, 64])
            k = torch.ops.aten.reshape.default(add_key, [-1, 32, 4, 64])
            k = torch.ops.aten.permute.default(k, [0, 2, 1, 3])
            k = torch.ops.aten.permute.default(k, [1, 0, 2, 3])
            k = torch.ops.aten.clone.default(k, memory_format=torch.contiguous_format)
            k = torch.ops.aten.reshape.default(k, [12, 32, 64])
            k = torch.ops.aten.index.Tensor(k, [indices])
            k = torch.ops.aten.permute.default(k, [0, 2, 1])
            return (torch.ops.aten.bmm.default(q, k),)

        generator = torch.Generator().manual_seed(42)

        def values(shape, dtype):
            # Small dyadic values make the eager FP16 intermediates and the
            # fused FP32 accumulation agree exactly, isolating shape codegen.
            return (torch.randint(-2, 3, shape, generator=generator) / 8).to(dtype).npu()

        query = values((4952, 1, 256), torch.float32).as_strided(
            (4952, 1, 256), (256, 4952 * 256, 1)
        )
        qbias = values((256,), torch.float16)
        key = values((3, 32, 256), torch.float16)
        kbias = values((256,), torch.float16)
        # Each head selects from three key groups; also exercise negative wrap.
        indices = (torch.arange(4)[:, None] * 3 + torch.arange(4952)[None, :] % 3).reshape(-1)
        indices[::2] -= 12
        args = (query, qbias, indices.npu(), key, kbias)

        def time_ms(run):
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
            start.record()
            for _ in range(10):
                run(*args)
            end.record()
            end.synchronize()
            return start.elapsed_time(end) / 10

        torch._dynamo.reset()
        self.addCleanup(torch._dynamo.reset)
        # Coordinate descent enables the singleton-BMM decomposition.
        with functorch_config.patch(selective_decompose=False), inductor_config.patch(
            cpp_wrapper=False,
            force_disable_caches=True,
            max_autotune=True,
            coordinate_descent_tuning=True,
        ):
            compiled = torch.compile(fn, fullgraph=True, dynamic=False, options={"npu_backend": "triton"})
            (actual,), code = run_and_get_code(compiled, *args)
            (expected,) = fn(*args)
            torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)
            # Verify this workload exercises the optimization before timing it.
            self.assertRegex("\n".join(code), r"tl\.full\(\[1, 1, 1, 1\], 12, tl\.int(?:32|64)\)")
            for _ in range(3):
                fn(*args)
                compiled(*args)
            torch.npu.synchronize()
            samples = [(time_ms(fn), time_ms(compiled)) for _ in range(5)]

        eager_ms = median(eager for eager, _ in samples)
        compiled_ms = median(optimized for _, optimized in samples)
        timings = f"indexed BMM: eager {eager_ms:.3f} ms, compiled {compiled_ms:.3f} ms"
        print(f"\n{timings}")
        self.assertLess(compiled_ms, eager_ms, timings)


if __name__ == "__main__":
    unittest.main()
