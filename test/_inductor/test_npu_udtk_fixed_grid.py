# Copyright (c) 2026, Huawei Technologies Co., Ltd
# Owner(s): ["module: inductor"]
"""FixedGrid (UDTK) launches must not have their block count clamped.

A user-defined triton kernel with a static grid reaches Inductor as
``ir.UserDefinedTritonKernel`` and its inductor_meta carries
``grid_type="FixedGrid"`` (``FixedGrid.setup_grid_as_args()``).  The grid is the
user's contract, so auto-blockify -- a host-side ``block_num = min(block_num,
cores)`` clamp -- must not be applied to it: the kernel is compiled for the grid it
declares and clamping launches fewer blocks than the kernel expects.

These are codegen-level cases: they drive the real launch emitter with stub params,
so they run on a host with torch_npu importable and do not need a device compile.
"""
import unittest

import torch  # noqa: F401

try:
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


def _params(grid_type, blacklist_op=False, mix_mode=""):
    return {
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


@unittest.skipUnless(HAS_TORCH_NPU, "torch_npu inductor backend is not importable")
class TestFixedGridBlockify(unittest.TestCase):
    def _emit(self, grid_type, blacklist_op=False, mix_mode=""):
        from torch._inductor.codegen.common import IndentedBuffer

        call = object.__new__(DeferredNpuTritonCallWrapper)
        call.arg_types = []
        wrapper = _StubWrapper()
        call._generate_single_kernel_launch(
            IndentedBuffer(), wrapper, "k0", _params(grid_type, blacklist_op, mix_mode)
        )
        self.assertEqual(len(wrapper.enable_auto_blockify), 1)
        return wrapper.enable_auto_blockify[0]

    def test_fixed_grid_is_not_blockified(self):
        self.assertFalse(self._emit("FixedGrid"))

    def test_generated_grids_keep_blockify(self):
        for grid_type in ("Grid1D", "Grid2D", "Grid3D", "GridNpu"):
            with self.subTest(grid_type=grid_type):
                self.assertTrue(self._emit(grid_type))

    def test_blacklisted_op_still_opts_out(self):
        self.assertFalse(self._emit("Grid1D", blacklist_op=True))

    def test_missing_grid_type_keeps_previous_behaviour(self):
        call = object.__new__(DeferredNpuTritonCallWrapper)
        call.arg_types = []
        wrapper = _StubWrapper()
        params = _params("Grid1D")
        del params["inductor_meta"]["grid_type"]
        from torch._inductor.codegen.common import IndentedBuffer

        call._generate_single_kernel_launch(
            IndentedBuffer(), wrapper, "k0", params
        )
        self.assertTrue(wrapper.enable_auto_blockify[0])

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
