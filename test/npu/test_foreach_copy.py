"""
Test torch._foreach_copy_ with non-contiguous inputs and outputs on NPU.

Non-contiguity is constructed through multiple independent mechanisms:
  1. transpose / permute views
  2. strided slices (row step, column slice)
  3. chunk views of a larger storage
  4. broadcast/expand views (stride-0, src side only)
  5. as_strided views with overlapping elements (src side only)

Each case runs the same construction on CPU as the golden reference
(per-pair Tensor.copy_), executes torch._foreach_copy_ on NPU, and
verifies both the written view and the full underlying base storage
(write-through and no out-of-region corruption).
"""

import torch
from torch_npu.testing.testcase import TestCase, run_tests


def make_base(shape):
    """Deterministic small-valued base tensor of the given shape."""
    numel = 1
    for s in shape:
        numel *= s
    values = ((torch.arange(numel, dtype=torch.float32) % 17.0) - 8.0) / 2.0
    return values.reshape(shape)


# View constructors: base tensor -> non-contiguous view.
# Each entry keeps the original storage alive, so writes to the view
# must land in the base at the right offsets.
NONCONTIG_1D = {
    "stride2": lambda b: b[::2],
}

NONCONTIG_2D = {
    "transpose": lambda b: b.transpose(0, 1),
    "row_strided": lambda b: b[::2],
    "col_slice": lambda b: b[:, 2:6],
    "chunk_dim1": lambda b: b.chunk(2, dim=1)[0],
}

NONCONTIG_3D = {
    "transpose02": lambda b: b.transpose(0, 2),
    # permute(2, 1, 0) yields the same logical shape as transpose(0, 2),
    # so the two can be paired as dst/src in the both-sides-non-contiguous
    # tests.
    "permute210": lambda b: b.permute(2, 1, 0),
}

NONCONTIG_4D = {
    "transpose12": lambda b: b.transpose(1, 2),
}

# 4-D kinds that are genuine views of the base tensor, safe as dst.
DST_SAFE_4D = {
    "transpose12": lambda b: b.transpose(1, 2),
}

# Layouts that are only valid as copy source: reading them is well
# defined, but writing through them would overlap memory.
SRC_ONLY_2D = {
    "broadcast_stride0": lambda b: b[0].expand(3, b.size(1)),
    "overlap_as_strided": lambda b: b.reshape(-1).as_strided((3, 4), (1, 1)),
}

SHAPES_1D = [(24,), (15,)]
SHAPES_2D = [(6, 8), (5, 9)]
SHAPES_3D = [(3, 4, 5), (2, 3, 6)]
SHAPES_4D = [(2, 3, 4, 5), (3, 2, 5, 6)]


class TestForeachCopyNonContiguous(TestCase):
    def _run_npu_pair(self, dst_kind, src_kind, shape, src_dtype=torch.float32,
                      non_blocking=False):
        """Run one dst/src pair through torch._foreach_copy_ on NPU and verify.

        dst_kind/src_kind: callables mapping a base tensor to a (possibly
        non-contiguous) view; None means a fresh contiguous tensor.
        src_dtype allows exercising dtype conversion during the copy.
        View constructors may change the logical shape (e.g. transpose
        swaps dims, stride2 halves it), so a fresh contiguous side adopts
        the logical shape of the other side's view.
        """
        cpu_base_dst = make_base(shape)

        # Build the view side first; the fresh contiguous side, if any, is
        # created afterwards with the view's logical shape.
        if dst_kind is None:
            npu_base_dst = None
        else:
            npu_base_dst = cpu_base_dst.clone().npu()
            cpu_dst = dst_kind(cpu_base_dst)
            npu_dst = dst_kind(npu_base_dst)

        if src_kind is None:
            in_shape = tuple(cpu_dst.shape) if dst_kind is not None else shape
            cpu_src = torch.randn(in_shape) * 0.5
            npu_src = cpu_src.clone().npu()
        else:
            cpu_base_src = make_base(shape).to(src_dtype)
            npu_base_src = cpu_base_src.clone().npu()
            cpu_src = src_kind(cpu_base_src)
            npu_src = src_kind(npu_base_src)

        if dst_kind is None:
            out_shape = tuple(cpu_src.shape) if src_kind is not None else shape
            cpu_dst = torch.empty(out_shape, dtype=torch.float32)
            npu_dst = torch.empty(out_shape, dtype=torch.float32,
                                  device="npu")

        # Golden: identical construction on CPU, plain per-pair copy.
        cpu_dst.copy_(cpu_src)

        torch._foreach_copy_([npu_dst], [npu_src], non_blocking=non_blocking)

        # 1) The written view matches the golden view content.
        self.assertEqual(npu_dst.cpu(), cpu_dst)
        # 2) The full base storage matches: catches writes landing at the
        #    wrong storage offset or outside the view's region.
        if npu_base_dst is not None:
            self.assertEqual(npu_base_dst.cpu(), cpu_base_dst)

    def test_non_contiguous_src(self):
        """Non-contiguous src into fresh contiguous dst."""
        for kinds, shapes in (
            (NONCONTIG_1D, SHAPES_1D),
            (NONCONTIG_2D, SHAPES_2D),
            (NONCONTIG_3D, SHAPES_3D),
            (NONCONTIG_4D, SHAPES_4D),
        ):
            for kind_name, kind_fn in kinds.items():
                for shape in shapes:
                    with self.subTest(kind=kind_name, shape=shape):
                        self._run_npu_pair(None, kind_fn, shape)

    def test_non_contiguous_dst(self):
        """Contiguous src into non-contiguous dst views."""
        for kinds, shapes in (
            (NONCONTIG_1D, SHAPES_1D),
            (NONCONTIG_2D, SHAPES_2D),
            (NONCONTIG_3D, SHAPES_3D),
            (DST_SAFE_4D, SHAPES_4D),
        ):
            for kind_name, kind_fn in kinds.items():
                for shape in shapes:
                    with self.subTest(kind=kind_name, shape=shape):
                        self._run_npu_pair(kind_fn, None, shape)

    def test_non_contiguous_src_and_dst(self):
        """Both sides non-contiguous; each pair keeps equal logical shapes
        while combining different non-contiguity mechanisms."""
        cases = [
            ("col_slice->chunk", NONCONTIG_2D["col_slice"],
             NONCONTIG_2D["chunk_dim1"], (6, 8)),
            ("chunk->col_slice", NONCONTIG_2D["chunk_dim1"],
             NONCONTIG_2D["col_slice"], (6, 8)),
            ("transpose02->permute210", NONCONTIG_3D["transpose02"],
             NONCONTIG_3D["permute210"], (3, 4, 5)),
            ("stride2->stride2", NONCONTIG_1D["stride2"],
             NONCONTIG_1D["stride2"], (24,)),
        ]
        for name, dst_kind, src_kind, shape in cases:
            with self.subTest(case=name):
                self._run_npu_pair(dst_kind, src_kind, shape)

    def test_mixed_layouts_in_one_call(self):
        """One foreach call carrying contiguous and non-contiguous pairs
        of different ranks at the same time."""
        specs = [
            (None, None, (6, 8)),                          # contiguous
            (NONCONTIG_2D["transpose"], None, (6, 8)),     # dst view
            (None, NONCONTIG_2D["col_slice"], (5, 9)),     # src view
            (NONCONTIG_1D["stride2"], NONCONTIG_1D["stride2"], (24,)),
        ]
        cpu_bases_dst = []
        npu_bases_dst, npu_dsts, npu_srcs, cpu_dsts = [], [], [], []

        for dst_kind, src_kind, shape in specs:
            cpu_base_dst = make_base(shape)
            cpu_base_src = make_base(shape)
            cpu_bases_dst.append(cpu_base_dst)
            npu_bases_dst.append(cpu_base_dst.clone().npu())

            # Build the view side first; a fresh contiguous side adopts the
            # view's logical shape (views may change the logical shape).
            if dst_kind is not None:
                cpu_dst = dst_kind(cpu_base_dst)
                npu_dst = dst_kind(npu_bases_dst[-1])
            if src_kind is not None:
                cpu_src = src_kind(cpu_base_src)
                npu_src = src_kind(cpu_base_src.clone().npu())
            if dst_kind is None:
                out_shape = tuple(cpu_src.shape) if src_kind is not None \
                    else shape
                cpu_dst = torch.empty(out_shape, dtype=torch.float32)
                npu_dst = torch.empty(out_shape, dtype=torch.float32,
                                      device="npu")
            if src_kind is None:
                in_shape = tuple(cpu_dst.shape) if dst_kind is not None \
                    else shape
                cpu_src = torch.randn(in_shape) * 0.5
                npu_src = cpu_src.clone().npu()

            cpu_dsts.append(cpu_dst)
            npu_dsts.append(npu_dst)
            npu_srcs.append(npu_src)
            cpu_dst.copy_(cpu_src)

        torch._foreach_copy_(npu_dsts, npu_srcs)

        for i, (dst_kind, _, _) in enumerate(specs):
            self.assertEqual(npu_dsts[i].cpu(), cpu_dsts[i])
            if dst_kind is not None:
                self.assertEqual(npu_bases_dst[i].cpu(), cpu_bases_dst[i])

    def test_broadcast_src(self):
        """Stride-0 expanded src is read correctly."""
        for shape in SHAPES_2D:
            with self.subTest(shape=shape):
                self._run_npu_pair(None, SRC_ONLY_2D["broadcast_stride0"], shape)

    def test_overlapping_src(self):
        """Overlapping as_strided src is read correctly."""
        for shape in SHAPES_2D:
            with self.subTest(shape=shape):
                self._run_npu_pair(None, SRC_ONLY_2D["overlap_as_strided"], shape)

    def test_dtype_cast_with_non_contiguous(self):
        """Non-contiguous src/dst with dtype conversion in the copy."""
        cases = [
            ("half_src_slice_to_float_dst_chunk",
             NONCONTIG_2D["chunk_dim1"], NONCONTIG_2D["col_slice"],
             torch.float16),
            ("float_src_chunk_to_half_dst_slice",
             NONCONTIG_2D["col_slice"], NONCONTIG_2D["chunk_dim1"],
             torch.float32),
        ]
        for name, dst_kind, src_kind, src_dtype in cases:
            with self.subTest(case=name):
                # For the down-cast direction the dst is fp16 and the src fp32;
                # emulate by casting the dst kind output instead of the src.
                if src_dtype == torch.float32:
                    cpu_base_dst = make_base((6, 8)).to(torch.float16)
                    npu_base_dst = cpu_base_dst.clone().npu()
                    cpu_dst = dst_kind(cpu_base_dst)
                    npu_dst = dst_kind(npu_base_dst)
                    cpu_base_src = make_base((6, 8))
                    cpu_src = src_kind(cpu_base_src)
                    npu_src = src_kind(cpu_base_src.clone().npu())
                    cpu_dst.copy_(cpu_src)
                    torch._foreach_copy_([npu_dst], [npu_src])
                    self.assertEqual(npu_dst.cpu(), cpu_dst)
                    self.assertEqual(npu_base_dst.cpu(), cpu_base_dst)
                else:
                    self._run_npu_pair(dst_kind, src_kind, (6, 8),
                                       src_dtype=src_dtype)

    def test_h2d_non_contiguous(self):
        """CPU non-contiguous src copied into NPU non-contiguous dst."""
        for kind_name, kind_fn in NONCONTIG_2D.items():
            for shape in SHAPES_2D:
                with self.subTest(kind=kind_name, shape=shape):
                    npu_base_dst = make_base(shape).npu()
                    cpu_base_src = make_base(shape)

                    npu_dst = kind_fn(npu_base_dst)
                    cpu_src = kind_fn(cpu_base_src)

                    torch._foreach_copy_([npu_dst], [cpu_src])

                    self.assertEqual(npu_dst.cpu(), cpu_src)
                    self.assertEqual(npu_base_dst.cpu(), cpu_base_src)

    def test_d2h_non_contiguous(self):
        """NPU non-contiguous src copied into CPU non-contiguous dst."""
        for kind_name, kind_fn in NONCONTIG_2D.items():
            for shape in SHAPES_2D:
                with self.subTest(kind=kind_name, shape=shape):
                    cpu_base_dst = make_base(shape)
                    npu_base_src = make_base(shape).npu()

                    cpu_dst = kind_fn(cpu_base_dst)
                    npu_src = kind_fn(npu_base_src)

                    torch._foreach_copy_([cpu_dst], [npu_src])

                    self.assertEqual(cpu_dst, npu_src.cpu())
                    self.assertEqual(cpu_base_dst, npu_base_src.cpu())

    def test_non_blocking_same_device(self):
        """non_blocking=True on the same device keeps copy semantics."""
        self._run_npu_pair(NONCONTIG_2D["col_slice"], NONCONTIG_2D["chunk_dim1"],
                           (6, 8), non_blocking=True)

    def test_empty_tensor_pair(self):
        """Zero-numel tensors in the list are a no-op, not an error."""
        dst = torch.empty(0, 8, device="npu")
        src = torch.empty(0, 8, device="npu")
        torch._foreach_copy_([dst], [src])
        self.assertEqual(dst.numel(), 0)

    def test_expanded_dst_rejected(self):
        """Writing through a stride-0 expanded view must raise, matching
        Tensor.copy_ semantics."""
        base = make_base((6, 8)).npu()
        dst = base[0].expand(3, 8)
        src = torch.randn(3, 8, device="npu")
        with self.assertRaises(RuntimeError):
            torch._foreach_copy_([dst], [src])

    def test_foreach_copy_mismatched_list_lengths(self):
        """Out-of-place _foreach_copy checks list lengths like the in-place
        variant: unequal lengths and empty lists are rejected."""
        one = [torch.ones(2, device="npu")]
        three = [torch.zeros(2, device="npu") for _ in range(3)]
        with self.assertRaisesRegex(
            RuntimeError,
            "Tensor lists must have the same number of tensors, got 1 and 3",
        ):
            torch.ops.aten._foreach_copy(one, three, False)
        with self.assertRaisesRegex(
            RuntimeError,
            "Tensor lists must have the same number of tensors, got 3 and 1",
        ):
            torch.ops.aten._foreach_copy(three, one, False)
        with self.assertRaisesRegex(
            RuntimeError, "Tensor list must have at least one tensor."
        ):
            torch.ops.aten._foreach_copy([], [], False)



if __name__ == "__main__":
    run_tests()
