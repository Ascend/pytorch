"""Host-only contracts for user-defined triton kernels on the NPU backend.

Nothing here imports torch_npu, allocates a device tensor or runs Inductor: the
matching C extension may be unavailable, and every one of these regressions is
visible in the source itself.

1. User-defined kernels go through torch's user_autotune, whose KernelMetadata
   carries none of the NPU compile-time fields, so those reads must be guarded --
   on the producer (triton_heuristics) AND on the consumer (cpp_wrapper_npu),
   because codegen also reads them for templates and grouped variants.
2. Grid arguments and the launched block count follow different rules: the grid
   argument stays the real grid, and the host clamps the block count to the
   physical core count (vector or cube, per mix_mode) exactly when the compiled
   kernel's auto_blockify_enabled metadata says the kernel was built with the
   auto-blockify loop.  FixedGrid is not an exemption by itself: skipping the
   clamp for an auto-blockified kernel launches too many blocks, while clamping
   one compiled without auto-blockify skips work.
3. A user-defined triton kernel reaches Inductor as the triton_kernel_wrapper_*
   higher-order ops, whose upstream lowering builds ir.UserDefinedTritonKernel
   and therefore the launch (and the kernel's side effects). The
   triton_experimental fallback sweep used to replace the mutation variant with a
   generic aten fallback, which dropped the launch silently: wrong results, no
   error. The fix lives in two places that must stay in sync, and both are pinned
   here.
"""

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HEURISTICS = ROOT / "torch_npu/_inductor/runtime/triton_heuristics.py"
WRAPPER = ROOT / "torch_npu/_inductor/codegen/cpp_wrapper_npu.py"
SWEEP = ROOT / "torch_npu/_inductor/triton_experimental/lowering.py"
FALLBACK_NAMES = ROOT / "torch_npu/_inductor/triton_experimental/lowering_fallback_list.py"

HOPS = (
    "triton_kernel_wrapper_mutation",
    "triton_kernel_wrapper_functional",
)


class TestUserTritonKernelContracts(unittest.TestCase):
    def test_user_kernel_metadata_reads_are_guarded(self):
        # Compare against whitespace-stripped text: the repo line length limit
        # wraps some of these calls across lines.
        compact = "".join(HEURISTICS.read_text(encoding="utf-8").split()).replace(",)", ")")
        for bare in (
            '"is_pure_simt": input_launcher.bin.metadata.is_pure_simt,',
            '"mix_mode": metadata.mix_mode,',
            '"parallel_mode": metadata.parallel_mode,',
            '"is_pure_simt": metadata.is_pure_simt,',
            'params["parallel_mode"]',
            'params["is_pure_simt"]',
        ):
            self.assertNotIn("".join(bare.split()), compact)
        for guarded in (
            '_metadata_value(metadata,"is_pure_simt",_metadata_value(metadata,"force_simt_only",False))',
            '_metadata_value(input_launcher.bin.metadata,"mix_mode","")',
            '_metadata_value(input_launcher.bin.metadata,"parallel_mode","")',
            'params.get("parallel_mode","")',
            'params.get("is_pure_simt",False)',
        ):
            self.assertIn(guarded, compact)

    def test_metadata_contract_covers_consumers(self):
        # The producer side alone is not enough: codegen pulls these keys out of
        # params, and kernels whose params come from upstream (templates, grouped
        # variants) may not carry the NPU compile-time fields at all.
        flat = "".join(WRAPPER.read_text(encoding="utf-8").split())
        for bare in (
            'params["mix_mode"]',
            'params["is_pure_simt"]',
            'params["parallel_mode"]',
        ):
            self.assertNotIn(bare, flat)
        for guarded in (
            'params.get("mix_mode","")',
            'params.get("is_pure_simt",False)',
            'params.get("parallel_mode","")',
        ):
            self.assertIn(guarded, flat)

    def test_grid_argument_is_the_real_grid(self):
        flat = " ".join(WRAPPER.read_text(encoding="utf-8").split())
        self.assertIn(
            "static_cast<int32_t>(grid_0), static_cast<int32_t>(grid_1), "
            "static_cast<int32_t>(grid_2)",
            flat,
        )
        self.assertNotIn("std::min(static_cast<uint32_t>(grid_0)", flat)

    def test_block_count_clamping_uses_compiled_auto_blockify_metadata(self):
        flat = " ".join(WRAPPER.read_text(encoding="utf-8").split())
        self.assertIn("uint32_t block_num = grid_0 * grid_1 * grid_2", flat)
        self.assertIn("block_num = std::min(block_num, (uint32_t)", flat)
        # The clamp must mirror the compiler's final auto-blockify decision;
        # FixedGrid is not an exemption by itself (pinned in
        # test_npu_udtk_fixed_grid.py).
        self.assertIn('params.get("auto_blockify_enabled")', flat)
        self.assertIn('params.get("has_auto_blockify_blacklist_op", False)', flat)
        self.assertNotIn(
            'params["inductor_meta"].get("grid_type") != "FixedGrid"', flat
        )

    def test_sweep_keeps_the_hop_out_of_the_fallback(self):
        # The guard must run before make_fallback(op): after it, the upstream
        # lowering has already been clobbered and the launch is gone.
        src = SWEEP.read_text(encoding="utf-8")
        self.assertIn("keep_upstream", src)
        self.assertIn("if op in keep_upstream:", src)
        keep = src.index("if op in keep_upstream:")
        self.assertLess(keep, src.index("make_fallback(op)"))

    def test_keep_set_resolves_both_variants_defensively(self):
        # This runs during backend activation, so a torch build that does not
        # expose one variant must not raise AttributeError there -- that would
        # turn "silently wrong results" into "backend cannot be registered".
        compact = "".join(SWEEP.read_text(encoding="utf-8").split())
        for hop in HOPS:
            self.assertIn(f'getattr(_tkw,"{hop}",None)', compact)

    def test_hop_is_not_in_the_explicit_fallback_names(self):
        # The sweep also force-fallbacks every name in this list, so removing the
        # HOP from the sweep guard alone would not be enough.
        src = FALLBACK_NAMES.read_text(encoding="utf-8")
        for hop in HOPS:
            self.assertNotIn(f'"higher_order.{hop}"', src)


if __name__ == "__main__":
    unittest.main()
