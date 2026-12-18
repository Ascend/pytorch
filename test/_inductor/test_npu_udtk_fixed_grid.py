# Copyright (c) 2026, Huawei Technologies Co., Ltd
# Owner(s): ["module: inductor"]
"""Host block-count clamping must mirror the compiler's auto_blockify decision.

Triton-Ascend enables auto-blockify by default (including UDTK/FixedGrid
kernels) unless the kernel is blacklisted or uses a persistent grid cap.  The
compiled metadata records the final decision as ``auto_blockify_enabled`` and
the launcher must clamp ``block_num`` to the physical core count exactly when
that flag is true.  FixedGrid itself is not an exemption: clamping a
FixedGrid kernel that was compiled with auto-blockify disabled would be wrong,
but skipping the clamp for one compiled with auto-blockify enabled launches far
more blocks than the kernel contract allows.

These are codegen-level cases: they drive the real launch emitter with stub
params, so they run on a host with torch_npu importable and do not need a
device compile.
"""
import unittest
from unittest import mock

import torch  # noqa: F401

try:
    from torch_npu._inductor.codegen import cpp_wrapper_npu
    from torch_npu._inductor.codegen.cpp_wrapper_npu import (
        CppWrapperNpu,
        DeferredNpuTritonCallWrapper,
    )

    HAS_TORCH_NPU = True
except Exception:  # pragma: no cover - host without a torch_npu build
    HAS_TORCH_NPU = False


class _StubWrapper:
    """Captures what the deferred call wrapper asks the wide wrapper to emit."""

    def __init__(self):
        self.enable_auto_blockify = []

    def generate_args_decl(self, *args, **kwargs):
        return "ARGS_DECL"

    def generate_launch_preparation(
        self, kernel_var_name, params, enable_simt, enable_auto_blockify
    ):
        self.enable_auto_blockify.append(enable_auto_blockify)
        return "LAUNCH_PREP"


def _params(
    grid_type,
    blacklist_op=False,
    mix_mode="",
    auto_blockify_enabled=None,
):
    params = {
        "triton_meta": {"constants": {}, "signature": {}},
        "def_args": [],
        "call_args": [],
        "inductor_meta": {"grid_type": grid_type},
        "is_pure_simt": False,
        "parallel_mode": "",
        "mix_mode": mix_mode,
        "has_auto_blockify_blacklist_op": blacklist_op,
        "shared_mem_dynamic_size": 0,
    }
    if auto_blockify_enabled is not None:
        params["auto_blockify_enabled"] = auto_blockify_enabled
    return params


@unittest.skipUnless(HAS_TORCH_NPU, "torch_npu inductor backend is not importable")
class TestFixedGridBlockify(unittest.TestCase):
    def _emit(self, grid_type, blacklist_op=False, mix_mode="", auto_blockify_enabled=None):
        from torch._inductor.codegen.common import IndentedBuffer

        call = object.__new__(DeferredNpuTritonCallWrapper)
        call.arg_types = []
        wrapper = _StubWrapper()
        call._generate_single_kernel_launch(
            IndentedBuffer(),
            wrapper,
            "k0",
            _params(grid_type, blacklist_op, mix_mode, auto_blockify_enabled),
        )
        self.assertEqual(len(wrapper.enable_auto_blockify), 1)
        return wrapper.enable_auto_blockify[0]

    def test_fixed_grid_clamps_when_compiler_enabled_auto_blockify(self):
        self.assertTrue(self._emit("FixedGrid", auto_blockify_enabled=True))

    def test_fixed_grid_skips_clamp_when_compiler_disabled_auto_blockify(self):
        self.assertFalse(self._emit("FixedGrid", auto_blockify_enabled=False))

    def test_generated_grids_follow_compiled_metadata(self):
        for grid_type in ("Grid1D", "Grid2D", "Grid3D", "GridNpu"):
            with self.subTest(grid_type=grid_type):
                self.assertTrue(
                    self._emit(grid_type, auto_blockify_enabled=True)
                )
                self.assertFalse(
                    self._emit(grid_type, auto_blockify_enabled=False)
                )

    def test_missing_metadata_falls_back_to_legacy_predicate(self):
        # Older Triton-Ascend builds do not expose auto_blockify_enabled.
        # Pin triton_support_auto_blockify so the fallback decision does not
        # depend on the host's installed Triton-Ascend version.
        with mock.patch.object(
            cpp_wrapper_npu, "triton_support_auto_blockify", return_value=True
        ):
            self.assertTrue(self._emit("Grid1D"))
            self.assertTrue(self._emit("FixedGrid"))
            self.assertFalse(self._emit("Grid1D", blacklist_op=True))
        with mock.patch.object(
            cpp_wrapper_npu, "triton_support_auto_blockify", return_value=False
        ):
            self.assertFalse(self._emit("Grid1D"))

    def test_emitted_cpp_clamps_only_when_enabled(self):
        params = _params("FixedGrid", mix_mode="aiv")
        clamped = CppWrapperNpu.generate_launch_preparation(
            None, "k0", params, False, True
        )
        unclamped = CppWrapperNpu.generate_launch_preparation(
            None, "k0", params, False, False
        )
        self.assertIn("std::min(block_num", clamped)
        self.assertNotIn("std::min(block_num", unclamped)
        # The block count itself is still derived from the runtime grid args.
        self.assertIn("block_num = grid_0 * grid_1 * grid_2", unclamped)


if __name__ == "__main__":
    unittest.main()
