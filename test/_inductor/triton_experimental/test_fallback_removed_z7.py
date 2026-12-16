#!/usr/bin/env python
# -*- coding: utf-8 -*-
#  Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Guard: the entries removed by this PR stay out of the TE fallback lists."""
import unittest

from torch_npu._inductor.triton_experimental.lowering_fallback_list import (
    LOWERING_FALLBACK_NAMES,
    LOWERING_PRECISION_FALLBACK_NAMES,
)


REMOVED = (
    "aten._fft_r2c.out",
    "aten._weight_norm_interface_backward.default",
    "aten.addcmul.out",
    "aten.angle.Scalar",
    "aten.angle.complex",
    "aten.angle.float",
    "aten.angle.int",
    "aten.sign.out",
    "aten.signbit.out",
    "aten.square.default",
    "aten.square.out",
    "aten.true_divide.Tensor",
    "aten.true_divide.out",
)


class TestFallbackRemovedZ7(unittest.TestCase):
    def test_entries_absent(self):
        present = [
            e for e in REMOVED
            if e in LOWERING_FALLBACK_NAMES or e in LOWERING_PRECISION_FALLBACK_NAMES
        ]
        self.assertEqual(present, [], "entries came back to a TE fallback list: %s" % present)

    def test_list_still_parseable(self):
        self.assertTrue(isinstance(LOWERING_FALLBACK_NAMES, frozenset))
        self.assertGreater(len(LOWERING_FALLBACK_NAMES), 0)
        self.assertTrue(isinstance(LOWERING_PRECISION_FALLBACK_NAMES, frozenset))
        self.assertGreater(len(LOWERING_PRECISION_FALLBACK_NAMES), 0)


if __name__ == "__main__":
    unittest.main()
