from torch.testing._internal.common_utils import TestCase, run_tests
from torch._inductor.runtime.triton_heuristics import Config

from torch_npu._inductor.triton_experimental.npu_triton_heuristics import (
    NPUCachingAutotuner,
)


class TestSmallBlockFallbackSweep(TestCase):
    def test_sweep_includes_mid_range_tiles(self):
        """All-primary-fail fallback must offer mid-range tiles, not stop at 256.

        Kernels budgeted by pointer width (fp16 buffers, fp32 compute) lose
        every primary candidate to UB overflow; a sweep capped at 256 leaves
        only tiny tiles alive and costs multiples of eager throughput
        (triton-ascend issue 3075: acos/asin fp16 2.3-3.2x slower than eager).
        """
        template = Config({"XBLOCK": 8192}, num_warps=8, num_stages=1)
        tuner = object.__new__(NPUCachingAutotuner)
        tuner.configs = [template]
        tuner.size_hints = {"x": 8388608}
        recorded = []
        tuner._precompile_config = lambda cfg: recorded.append(cfg) or object()

        results, last_exc = NPUCachingAutotuner._compile_small_block_fallback(tuner)

        self.assertIsNone(last_exc)
        self.assertTrue(results)
        # Invariant: the sweep must reach into the mid-range tiles so a kernel
        # whose primary candidates all exceed UB still gets an
        # eager-competitive tile. Assert coverage, not exact values: legitimate
        # retuning of the candidate set may pick different mid-range steps,
        # but a sweep capped at the old 256 floor makes fp16 pointwise
        # 2-4x slower than eager (triton-ascend issue 3075).
        xblocks = [cfg.kwargs["XBLOCK"] for cfg in recorded]
        self.assertGreaterEqual(max(xblocks), 2048)

    def test_multi_axis_fallback_keeps_256_ceiling(self):
        """rmch 12-25: the 4096 extension must not apply per-axis on
        multi-axis kernels. (512,512)..(4096,4096) tiles are guaranteed
        UB-overflow candidates and only burn failed compiles; multi-axis
        fallbacks keep the 256 per-axis ceiling (the block product still
        reaches 65536), while the 1D rescue ceiling stays untouched.
        """
        template = Config({"XBLOCK": 4096, "YBLOCK": 4096}, num_warps=8, num_stages=1)
        tuner = object.__new__(NPUCachingAutotuner)
        tuner.configs = [template]
        tuner.size_hints = {"x": 8388608, "y": 8388608}
        recorded = []
        tuner._precompile_config = lambda cfg: recorded.append(cfg) or object()

        results, last_exc = NPUCachingAutotuner._compile_small_block_fallback(tuner)

        self.assertIsNone(last_exc)
        self.assertTrue(results)
        for cfg in recorded:
            self.assertLessEqual(cfg.kwargs["XBLOCK"], 256)
            self.assertLessEqual(cfg.kwargs["YBLOCK"], 256)


if __name__ == "__main__":
    run_tests()
