# Copyright (c) 2026, Huawei Technologies Co., Ltd
#
"""Boundary-downcast memo behavior across NPU graph-tree windows.

The triton_experimental launcher memoizes i64/fp64 -> i32/fp32 boundary
casts in a module-level dictionary keyed by the source tensor. A memo
entry created while the thread is diverted to an ACLGraph private pool
(warmup or capture) pins a pool block that no recorded graph accounts
for, which breaks ``check_memory_pool()``. These tests pin the guard:
ordinary execution still dedups, capture and graph-tree warmup do not.
"""

import gc
import os
import unittest
from unittest import mock

os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "triton_experimental")

import torch  # noqa: F401
import torch_npu  # noqa: F401
from torch._inductor import config
from torch._inductor.utils import run_and_get_code

from torch_npu._inductor.triton_experimental import config as ncfg, npu_triton_heuristics


class TestDowncastOutputLayouts(unittest.TestCase):
    def test_gapped_output_keeps_kernel_strides_and_writeback(self):
        shape = (4, 4, 1, 10)
        strides = (96, 24, 384, 1)
        for original_dtype, signature in (
            (torch.int64, "*i64"), (torch.float64, "*fp64")
        ):
            with self.subTest(dtype=original_dtype):
                output = torch.empty_strided(shape, strides, dtype=original_dtype)
                expected = torch.arange(160).view(shape).to(original_dtype)

                def launch(out_ptr0, stream=None):
                    # Keep the strides recorded by the compiled kernel during boundary conversion.
                    out_ptr0.as_strided(shape, strides).copy_(expected)

                launch._npu_def_args = ("out_ptr0",)
                wrapped = npu_triton_heuristics._wrap_launcher_with_downcast(
                    launch, {"out_ptr0": signature}, set()
                )
                wrapped(output)
                torch.testing.assert_close(output, expected, atol=0, rtol=0)


class TestDowncastMemoWindows(unittest.TestCase):
    def setUp(self):
        super().setUp()
        npu_triton_heuristics._downcast_memo.clear()

    def tearDown(self):
        npu_triton_heuristics._downcast_memo.clear()
        super().tearDown()

    def test_downcast_is_memoized_without_cudagraphs(self):
        src = torch.tensor([7], dtype=torch.int64, device="npu")

        with (
            config.patch(
                {"triton.cudagraphs": False, "triton.cudagraph_trees": True}
            ),
            ncfg.patch(dedup_downcast=True),
            mock.patch.object(
                npu_triton_heuristics.torch_npu.npu,
                "is_current_stream_capturing",
                return_value=False,
            ),
            mock.patch.object(
                npu_triton_heuristics,
                "_is_npugraph_tree_warmup_active",
                return_value=False,
            ),
        ):
            first = npu_triton_heuristics._memoized_downcast(src, torch.int32)
            second = npu_triton_heuristics._memoized_downcast(src, torch.int32)

        self.assertIs(first, second)
        self.assertIn(id(src), npu_triton_heuristics._downcast_memo)

        src_id = id(src)
        del src
        gc.collect()
        self.assertNotIn(src_id, npu_triton_heuristics._downcast_memo)

    def test_downcast_is_not_memoized_during_npugraph_tree_capture(self):
        src = torch.tensor([7], dtype=torch.int64, device="npu")
        with (
            config.patch(
                {"triton.cudagraphs": False, "triton.cudagraph_trees": True}
            ),
            ncfg.patch(dedup_downcast=True),
            mock.patch.object(
                npu_triton_heuristics.torch_npu.npu,
                "is_current_stream_capturing",
                return_value=True,
            ),
            mock.patch.object(
                npu_triton_heuristics,
                "_is_npugraph_tree_warmup_active",
                return_value=False,
            ),
        ):
            first = npu_triton_heuristics._memoized_downcast(src, torch.int32)
            second = npu_triton_heuristics._memoized_downcast(src, torch.int32)

        self.assertEqual(first, second)
        self.assertIsNot(first, second)
        self.assertEqual(npu_triton_heuristics._downcast_memo, {})

    def test_downcast_is_not_memoized_during_npugraph_tree_warmup(self):
        src = torch.tensor([7], dtype=torch.int64, device="npu")
        with (
            config.patch(
                {"triton.cudagraphs": False, "triton.cudagraph_trees": True}
            ),
            ncfg.patch(dedup_downcast=True),
            mock.patch.object(
                npu_triton_heuristics.torch_npu.npu,
                "is_current_stream_capturing",
                return_value=False,
            ),
            mock.patch.object(
                npu_triton_heuristics,
                "_is_npugraph_tree_warmup_active",
                return_value=True,
            ),
        ):
            first = npu_triton_heuristics._memoized_downcast(src, torch.int32)
            second = npu_triton_heuristics._memoized_downcast(src, torch.int32)

        self.assertEqual(first, second)
        self.assertIsNot(first, second)
        self.assertEqual(npu_triton_heuristics._downcast_memo, {})

    def test_downcast_is_not_memoized_for_inference_tensor(self):
        with (
            config.patch(
                {"triton.cudagraphs": False, "triton.cudagraph_trees": True}
            ),
            ncfg.patch(dedup_downcast=True),
            mock.patch.object(
                npu_triton_heuristics.torch_npu.npu,
                "is_current_stream_capturing",
                return_value=False,
            ),
            mock.patch.object(
                npu_triton_heuristics,
                "_is_npugraph_tree_warmup_active",
                return_value=False,
            ),
            torch.inference_mode(),
        ):
            src = torch.tensor([7], dtype=torch.int64, device="npu")
            first = npu_triton_heuristics._memoized_downcast(src, torch.int32)
            second = npu_triton_heuristics._memoized_downcast(src, torch.int32)

        self.assertEqual(first, second)
        self.assertIsNot(first, second)
        self.assertEqual(npu_triton_heuristics._downcast_memo, {})

    def test_inference_mode_compiled_take_rows(self):
        def take_rows(x, index):
            return x[index]

        torch.manual_seed(0)
        with torch.inference_mode():
            # The inputs have to be inference tensors themselves: it is the
            # int64 index that the launcher of the compiled kernel downcasts.
            x = torch.randn(32, 32, dtype=torch.bfloat16, device="npu")
            index = torch.randint(0, 32, (16,), dtype=torch.int64, device="npu")
            self.assertTrue(index.is_inference())
            expected = take_rows(x, index)
            compiled = torch.compile(
                take_rows,
                options={"npu_backend": "triton_experimental"},
            )
            actual, codes = run_and_get_code(compiled, x, index)

        self.assertTrue(actual.is_inference())
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        # Guard against a vacuous pass: the kernel must use the launcher-level
        # downcast that the fix covers.
        self.assertIn("downcast_args", "\n".join(codes))


if __name__ == "__main__":
    unittest.main()
