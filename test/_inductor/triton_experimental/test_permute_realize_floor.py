# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Unit tests for the tiny-permute realize launch floor.

``npu_permute`` keeps a logical view when the permuted buffer has fewer than
``config.permute_realize_min_elems`` elements: at that size the committed copy
kernel is pure launch overhead.  A disabled floor or a still-symbolic numel
keeps the realize path.
"""

import os
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "triton_experimental")

import sympy  # noqa: E402
from torch.testing._internal.common_utils import TestCase, run_tests  # noqa: E402

import torch_npu  # noqa: F401,E402
import torch_npu._inductor  # noqa: F401,E402
from torch_npu._inductor.triton_experimental import lowering as npu_lowering  # noqa: E402


class TestPermuteRealizeFloor(TestCase):
    @staticmethod
    def _result(numel):
        if isinstance(numel, Exception):
            def get_numel():
                raise numel

            return SimpleNamespace(get_numel=get_numel)
        return SimpleNamespace(get_numel=lambda: numel)

    def test_below_floor_keeps_the_view(self):
        with mock.patch.object(
            npu_lowering.ncfg, "permute_realize_min_elems", 1024
        ):
            self.assertTrue(
                npu_lowering._permute_below_realize_floor(self._result(256))
            )

    def test_at_or_above_floor_realizes(self):
        with mock.patch.object(
            npu_lowering.ncfg, "permute_realize_min_elems", 1024
        ):
            self.assertFalse(
                npu_lowering._permute_below_realize_floor(self._result(1024))
            )
            self.assertFalse(
                npu_lowering._permute_below_realize_floor(self._result(4096))
            )

    def test_zero_disables_the_floor(self):
        with mock.patch.object(
            npu_lowering.ncfg, "permute_realize_min_elems", 0
        ):
            self.assertFalse(
                npu_lowering._permute_below_realize_floor(self._result(16))
            )

    def test_symbolic_numel_is_conservative(self):
        floor = mock.patch.object(
            npu_lowering.ncfg, "permute_realize_min_elems", 1024
        )
        fake_v = SimpleNamespace(
            graph=SimpleNamespace(
                sizevars=SimpleNamespace(simplify=lambda x: x)
            )
        )
        with floor, mock.patch.object(npu_lowering, "V", fake_v):
            self.assertFalse(
                npu_lowering._permute_below_realize_floor(
                    self._result(sympy.Symbol("s0"))
                )
            )

    def test_statically_simplifiable_numel_uses_the_floor(self):
        # get_numel can return a SymPy expression whose value is static; the
        # floor must see the simplified integer, not skip the gate.
        expr = sympy.Symbol("s0") * 0 + 64
        fake_v = SimpleNamespace(
            graph=SimpleNamespace(
                sizevars=SimpleNamespace(simplify=lambda x: sympy.Integer(64))
            )
        )
        with (
            mock.patch.object(npu_lowering.ncfg, "permute_realize_min_elems", 1024),
            mock.patch.object(npu_lowering, "V", fake_v),
        ):
            self.assertTrue(
                npu_lowering._permute_below_realize_floor(self._result(expr))
            )

    def test_failed_numel_query_realizes(self):
        with mock.patch.object(
            npu_lowering.ncfg, "permute_realize_min_elems", 1024
        ):
            self.assertFalse(
                npu_lowering._permute_below_realize_floor(
                    self._result(RuntimeError("no size"))
                )
            )


if __name__ == "__main__":
    run_tests()
