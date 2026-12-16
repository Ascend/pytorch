#!/usr/bin/env python
# -*- coding: utf-8 -*-
#  Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Guard: Z1 entries stay out of the TE fallback list.

The names are discovered from the live operator namespace instead of being
listed here, so the file carries no operator-name table of its own.
"""
import unittest

import torch

from torch_npu._inductor.triton_experimental.lowering_fallback_list import (
    LOWERING_FALLBACK_NAMES,
    LOWERING_PRECISION_FALLBACK_NAMES,
)

_MIN_ENTRIES = 72


def _z1_names():
    """Every overload of the special-polynomial packets that Z1 removed."""
    names = []
    for packet_name in dir(torch.ops.aten):
        if not packet_name.startswith("special_"):
            continue
        if "polynomial" not in packet_name:
            continue
        try:
            overloads = getattr(torch.ops.aten, packet_name).overloads()
        except Exception:
            continue
        for overload in overloads:
            names.append("aten.%s.%s" % (packet_name, overload))
    return tuple(sorted(names))


REMOVED = _z1_names()


class TestFallbackRemovedZ1(unittest.TestCase):
    def test_discovery_not_empty(self):
        self.assertGreaterEqual(len(REMOVED), _MIN_ENTRIES)

    def test_entries_absent(self):
        # Both lists matter: the unconditional one drives make_fallback, the
        # precision one drives the dtype guard.  An entry that came back to
        # either would change wide-dtype behaviour.
        present = [
            e for e in REMOVED
            if e in LOWERING_FALLBACK_NAMES or e in LOWERING_PRECISION_FALLBACK_NAMES
        ]
        self.assertEqual(
            present, [], "entries came back to a TE fallback list: %s" % present
        )

    def test_list_still_parseable(self):
        self.assertTrue(isinstance(LOWERING_FALLBACK_NAMES, frozenset))
        self.assertGreater(len(LOWERING_FALLBACK_NAMES), 0)
        self.assertTrue(isinstance(LOWERING_PRECISION_FALLBACK_NAMES, frozenset))
        self.assertGreater(len(LOWERING_PRECISION_FALLBACK_NAMES), 0)


if __name__ == "__main__":
    unittest.main()
