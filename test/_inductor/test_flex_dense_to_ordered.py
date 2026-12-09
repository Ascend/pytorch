import torch

from torch.nn.attention import flex_attention

from torch_npu.testing.testcase import TestCase, run_tests


def _activate_singleton_patch():
    """Return the patched _dense_to_ordered, or None when unavailable.

    The singleton fast path is installed while the NPU Inductor backend
    loads, which requires triton-ascend; skip the test when it is absent.
    """
    fn = getattr(flex_attention, "_dense_to_ordered", None)
    if fn is not None and getattr(fn, "_torch_npu_singleton_sort_patch", False):
        return fn
    try:
        import torch_npu._inductor as npu_inductor

        npu_inductor._load_triton_backend()
    except Exception:
        return None
    fn = getattr(flex_attention, "_dense_to_ordered", None)
    if fn is not None and getattr(fn, "_torch_npu_singleton_sort_patch", False):
        return fn
    return None


class TestFlexDenseToOrderedSingleton(TestCase):
    def setUp(self):
        super().setUp()
        self.fn = _activate_singleton_patch()
        if self.fn is None:
            self.skipTest("flex attention singleton patch not active in this build")

    def test_singleton_returns_int32_pair(self):
        # upstream _dense_to_ordered must return (int32, int32); an int32
        # input's default sum promotes to int64, so the reduction has to
        # carry the accumulator dtype explicitly.
        dense_mask = torch.ones((1, 2, 4, 1), dtype=torch.bool, device="npu")
        num_blocks_in_row, col_indices = self.fn(dense_mask)
        self.assertEqual(num_blocks_in_row.dtype, torch.int32)
        self.assertEqual(col_indices.dtype, torch.int32)
        self.assertEqual(num_blocks_in_row.shape, (1, 2, 4))
        self.assertTrue(torch.all(num_blocks_in_row == 1))

    def test_singleton_col_indices_contiguous_for_noncontiguous_input(self):
        # a transposed view whose row dim is permuted out of stride order
        # keeps non-contiguous strides through preserve conversions;
        # col_indices must still come back contiguous.
        dense_mask = torch.ones((1, 4, 2, 1), dtype=torch.bool, device="npu").transpose(1, 2)
        self.assertFalse(dense_mask.is_contiguous())
        num_blocks_in_row, col_indices = self.fn(dense_mask)
        self.assertEqual(num_blocks_in_row.dtype, torch.int32)
        self.assertEqual(col_indices.dtype, torch.int32)
        self.assertTrue(col_indices.is_contiguous())
        self.assertTrue(num_blocks_in_row.is_contiguous())

    def test_non_singleton_input_falls_through(self):
        # with more than one block column the original implementation runs;
        # it keeps the historical (int32, int32) contract as well.
        dense_mask = torch.ones((1, 2, 4, 8), dtype=torch.bool, device="npu")
        num_blocks_in_row, col_indices = self.fn(dense_mask)
        self.assertEqual(num_blocks_in_row.dtype, torch.int32)
        self.assertEqual(col_indices.dtype, torch.int32)


if __name__ == "__main__":
    run_tests()
