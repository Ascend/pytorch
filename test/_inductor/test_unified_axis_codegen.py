import unittest

import torch
from torch._inductor.virtualized import ops
from torch.utils._sympy.functions import FloorDiv, ModularIndexing

import test_linear_codegen_axis_analysis as fixtures
from version_mark import runIfVersion


class TestUnifiedAxisCodegen(unittest.TestCase):
    setUp = fixtures.TestCoordinateLinearization.setUp
    node = fixtures.TestCoordinateLinearization.node
    plan = fixtures.TestCoordinateLinearization.plan
    check_all_indices = fixtures.TestCoordinateLinearization.check_all_indices

    @runIfVersion(max="2.13")
    def test_ordinary_kernel_unified_split_axis(self):
        # Equal flattened lengths with different slice widths and padded strides.
        def add(row, col):
            batch = FloorDiv(row, 3)
            channel = ModularIndexing(row, 1, 3)
            left = (5 * batch + channel) * 30 + FloorDiv(col, 4) * 5 + ModularIndexing(col, 1, 4)
            right = (7 * batch + channel) * 36 + FloorDiv(col, 6) * 9 + ModularIndexing(col, 1, 6)
            return ops.add(ops.load("a", left), ops.load("b", right))

        def pointwise(i, r):
            return ops.store("out", 24 * i[0] + i[1], add(*i))

        def reduce_rows(i, r):
            value = ops.reduction(torch.float32, torch.float32, "sum", add(r[0], i[0]))
            return ops.store_reduction("out", i[0], value)

        for space, reduction, fn in (((12, 24), (), pointwise), ((24,), (12,), reduce_rows)):
            with self.subTest(fn=fn.__name__):
                node = self.node("out", space, reduction, fn=fn)
                plan = self.plan([node])
                self.assertEqual(plan.mode, "linearized")
                self.assertEqual(plan.kernel_ranges[1], (4, 3) if reduction else ())
                self.check_all_indices(node, plan.node_maps[0])


if __name__ == "__main__":
    unittest.main()
