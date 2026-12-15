# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Unit tests for routing reduction-epilogue cats back to Triton.

``npu_cat`` keeps the aclnn fallback for ordinary cats.  Only a cat whose
inputs all descend from one shared reduction (the stack/pack of epilogue
branches) is handed to the upstream lowering, where it can stay a pointwise
kernel instead of materializing every branch first.
"""

import os
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "triton_experimental")

import torch  # noqa: E402
import torch._inductor.lowering  # noqa: E402
from torch.testing._internal.common_utils import TestCase, run_tests  # noqa: E402

import torch_npu  # noqa: F401,E402
import torch_npu._inductor  # noqa: F401,E402
from torch_npu._inductor.triton_experimental import lowering as npu_lowering  # noqa: E402


class _FakePointwise:
    def __init__(self, reads):
        self._reads = tuple(reads)

    def get_read_names(self):
        return list(self._reads)


class _FakeReduction:
    pass


class TestCatReductionRecombine(TestCase):
    def _ancestors(self, sets):
        return mock.patch.object(
            npu_lowering,
            "_npu_cat_reduction_ancestors",
            side_effect=lambda tensor: sets[id(tensor)],
        )

    def test_shared_ancestor_recombines(self):
        a, b = object(), object()
        with self._ancestors({id(a): {("reduction", 1)}, id(b): {("reduction", 1)}}):
            self.assertTrue(npu_lowering._npu_cat_should_recombine([a, b]))

    def test_disjoint_ancestors_keep_fallback(self):
        a, b = object(), object()
        with self._ancestors({id(a): {("reduction", 1)}, id(b): {("reduction", 2)}}):
            self.assertFalse(npu_lowering._npu_cat_should_recombine([a, b]))

    def test_mixed_input_keeps_fallback(self):
        a, b = object(), object()
        with self._ancestors({id(a): {("reduction", 1)}, id(b): set()}):
            self.assertFalse(npu_lowering._npu_cat_should_recombine([a, b]))

    def test_empty_inputs_keep_fallback(self):
        # ``all([])`` used to be True and the upstream cat then indexed inputs[0].
        self.assertFalse(npu_lowering._npu_cat_should_recombine([]))

    def test_too_many_inputs_keep_fallback(self):
        inputs = [object() for _ in range(npu_lowering._NPU_CAT_RECOMBINE_MAX_INPUTS + 1)]
        with self._ancestors(
            {id(t): {("reduction", 1)} for t in inputs}
        ):
            self.assertFalse(npu_lowering._npu_cat_should_recombine(inputs))

    def test_diamond_dag_visits_each_subtree_once(self):
        reduction = _FakeReduction()
        shared = _FakePointwise(("r",))
        left = _FakePointwise(("shared",))
        right = _FakePointwise(("shared",))
        top = _FakePointwise(("left", "right"))
        buffers = SimpleNamespace(
            get_buffer=lambda name: {
                "left": left,
                "right": right,
                "shared": shared,
                "r": reduction,
            }[name]
        )
        calls = []
        real_get_buffer = buffers.get_buffer

        def counting_get_buffer(name):
            calls.append(name)
            return real_get_buffer(name)

        buffers.get_buffer = counting_get_buffer
        with (
            mock.patch.object(npu_lowering.ir, "Pointwise", _FakePointwise),
            mock.patch.object(npu_lowering.ir, "Reduction", _FakeReduction),
            mock.patch.object(
                npu_lowering, "V", SimpleNamespace(graph=buffers)
            ),
        ):
            ancestors = npu_lowering._npu_cat_reduction_ancestors(top)

        self.assertEqual(ancestors, {("reduction", id(reduction))})
        # ``shared`` is fetched from both parents, but its subtree (and the
        # reduction behind it) is traversed only once thanks to ``visited``.
        self.assertEqual(calls.count("shared"), 2)
        self.assertEqual(calls.count("r"), 1)

    def test_routing_uses_upstream_when_shared(self):
        upstream = mock.Mock(return_value="upstream")
        fallback = mock.Mock(return_value="fallback")
        with (
            mock.patch.object(
                npu_lowering, "_npu_cat_should_recombine", return_value=True
            ),
            mock.patch.object(torch._inductor.lowering, "cat", upstream),
            mock.patch.object(
                npu_lowering, "fallback_handler", return_value=fallback
            ),
        ):
            self.assertEqual(npu_lowering.npu_cat([object(), object()], 1), "upstream")
        upstream.assert_called_once()
        fallback.assert_not_called()

    def test_routing_keeps_aclnn_fallback_for_general_cat(self):
        upstream = mock.Mock(return_value="upstream")
        fallback = mock.Mock(return_value="fallback")
        with (
            mock.patch.object(
                npu_lowering, "_npu_cat_should_recombine", return_value=False
            ),
            mock.patch.object(torch._inductor.lowering, "cat", upstream),
            mock.patch.object(
                npu_lowering, "fallback_handler", return_value=fallback
            ),
        ):
            self.assertEqual(npu_lowering.npu_cat([object(), object()], 0), "fallback")
        fallback.assert_called_once()
        upstream.assert_not_called()


if __name__ == "__main__":
    run_tests()
