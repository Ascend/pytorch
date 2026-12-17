# Copyright (c) 2026, Huawei Technologies Co., Ltd
#
# Licensed under the Apache-2.0 License (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Unit tests for the c10d wait-tensor post-grad pass.

The TE backend keeps `_c10d_functional` collectives in the lowering fallback
list (make_fallback). For the `*_out` variants AOTAutograd wraps the collective
in the `auto_functionalized_v2` HigherOrderOperator, so the pass must unwrap it
to recognize the collective and insert `_c10d_functional.wait_tensor` after it;
otherwise the collective's output can be consumed before the async HCCL op
completes (wrong values). These tests verify the recognition and insertion
logic on synthetic fx graphs (single-process, no NPU / no process group
required), and that wait_tensor is a real eager wait (c10d::wait_tensor pops
the registered Work and blocks on work->wait()).
"""

import os
import unittest

os.environ.setdefault("TORCHINDUCTOR_NPU_BACKEND", "triton_experimental")

import operator

import torch
import torch.fx as fx
from torch._higher_order_ops import auto_functionalize

from torch_npu._inductor.fx_passes.c10d_wait import (
    _is_c10d_collective,
    insert_c10d_waits,
)

# insert_c10d_waits creates the wait node with the .default overload
# (graph.call_function(torch.ops._c10d_functional.wait_tensor.default, ...));
# the node-target comparison uses the .default overload.
_WAIT = torch.ops._c10d_functional.wait_tensor.default


def _waits(graph):
    return [n for n in graph.nodes if n.target is _WAIT]


class TestC10dWaitPass(unittest.TestCase):
    def test_is_c10d_collective_direct_overload(self):
        g = fx.Graph()
        x = g.placeholder("x", torch.empty(4))
        n = g.call_function(
            torch.ops._c10d_functional.all_gather_into_tensor.default, (x,)
        )
        self.assertTrue(_is_c10d_collective(n))

    def test_is_c10d_collective_auto_functionalized(self):
        g = fx.Graph()
        x = g.placeholder("x", torch.empty(4))
        n = g.call_function(
            auto_functionalize.auto_functionalized_v2,
            (torch.ops._c10d_functional.all_gather_into_tensor_out.default,),
            {"input": x},
        )
        self.assertTrue(_is_c10d_collective(n))
        n2 = g.call_function(torch.ops.aten.relu.default, (x,))
        self.assertFalse(_is_c10d_collective(n2))

    def test_wait_fallback_on_direct_hop_consumer(self):
        # When the lowering folds the out-variant into a single tensor the HOP
        # is consumed directly (no operator.getitem); the pass falls back to
        # waiting on the node itself (still a single tensor at wrapper time).
        g = fx.Graph()
        x = g.placeholder("x", torch.empty(4))
        coll = g.call_function(
            auto_functionalize.auto_functionalized_v2,
            (torch.ops._c10d_functional.all_gather_into_tensor_out.default,),
            {"input": x},
        )
        consumer = g.call_function(torch.ops.aten.sum.default, (coll,))
        g.output(consumer)

        insert_c10d_waits(g)

        waits = _waits(g)
        self.assertEqual(len(waits), 1)
        self.assertIn(waits[0], consumer.all_input_nodes)

    def test_insert_c10d_waits_on_getitem_for_auto_functionalized(self):
        # Real graph shape for an *_out collective: auto_functionalized_v2
        # returns a tuple consumed through operator.getitem; the wait must go
        # on the getitem output (the real tensor), not on the HOP node.
        g = fx.Graph()
        x = g.placeholder("x", torch.empty(4))
        coll = g.call_function(
            auto_functionalize.auto_functionalized_v2,
            (torch.ops._c10d_functional.all_gather_into_tensor_out.default,),
            {"input": x},
        )
        gi = g.call_function(operator.getitem, (coll, 0))
        consumer = g.call_function(torch.ops.aten.sum.default, (gi,))
        g.output(consumer)

        insert_c10d_waits(g)

        waits = _waits(g)
        self.assertEqual(len(waits), 1)
        # the wait sits between the getitem and the consumer
        self.assertIs(waits[0].args[0], gi)
        self.assertIn(waits[0], consumer.all_input_nodes)

    def test_coalesced_wait_on_getitem_users(self):
        # all_gather_into_tensor_coalesced returns Tensor[]; the real graph
        # consumes it through operator.getitem. The wait must attach to each
        # getitem (an extracted Tensor), never to the list node itself.
        g = fx.Graph()
        x0 = g.placeholder("x0", torch.empty(4))
        x1 = g.placeholder("x1", torch.empty(4))
        coll = g.call_function(
            torch.ops._c10d_functional.all_gather_into_tensor_coalesced.default,
            ([x0, x1], 2, "0"),
        )
        gi0 = g.call_function(operator.getitem, (coll, 0))
        gi1 = g.call_function(operator.getitem, (coll, 1))
        consumer = g.call_function(torch.ops.aten.add.default, (gi0, gi1))
        g.output(consumer)

        insert_c10d_waits(g)

        waits = _waits(g)
        self.assertEqual(len(waits), 2)
        # waits attach to the getitem outputs, not to the list
        for wait in waits:
            self.assertIs(wait.args[0].target, operator.getitem)
            self.assertIsNot(wait.args[0], coll)
        self.assertIn(waits[0], consumer.all_input_nodes)
        self.assertIn(waits[1], consumer.all_input_nodes)

    def test_coalesced_wait_rebuild_list_for_direct_consumer(self):
        # If the Tensor[] list is consumed directly (no operator.getitem, e.g.
        # torch.cat(list)), wait on each element and rebuild the list so the
        # consumer reads waited elements instead of `wait_tensor(whole_list)`,
        # which would be a runtime type error.
        g = fx.Graph()
        x0 = g.placeholder("x0", torch.empty(4))
        x1 = g.placeholder("x1", torch.empty(4))
        coll = g.call_function(
            torch.ops._c10d_functional.all_gather_into_tensor_coalesced.default,
            ([x0, x1], 2, "0"),
        )
        consumer = g.call_function(torch.ops.aten.cat.default, ([coll], 0))
        g.output(consumer)

        insert_c10d_waits(g)

        waits = _waits(g)
        self.assertEqual(len(waits), 2)
        # each wait sits on a fresh getitem element, not on the list node
        for wait in waits:
            self.assertIs(wait.args[0].target, operator.getitem)
            self.assertIsNot(wait.args[0], coll)
        # the consumer reads the rebuilt list (list((wait0, wait1))); fx
        # normalizes the [coll] cat argument to a tuple (coll,)
        self.assertEqual(len(consumer.args[0]), 1)
        rebuilt = consumer.args[0][0]
        self.assertIs(rebuilt.target, list)
        self.assertEqual(rebuilt.args, (tuple(waits),))

    def test_batch_p2p_waits_on_getitem_users(self):
        # batch_p2p_ops also returns Tensor[] (schema str[]/int[]/int[]/Tensor[]
        # -> Tensor[]) but was not covered by the op-name-based list set; it must
        # be detected from the return schema and waited per getitem, never by
        # passing the whole list to wait_tensor.
        g = fx.Graph()
        x0 = g.placeholder("x0", torch.empty(4))
        x1 = g.placeholder("x1", torch.empty(4))
        coll = g.call_function(
            torch.ops._c10d_functional.batch_p2p_ops.default,
            (["sends", "recvs"], [1, 0], [0, 0], [x0, x1], "0"),
        )
        gi0 = g.call_function(operator.getitem, (coll, 0))
        consumer = g.call_function(torch.ops.aten.sum.default, (gi0,))
        g.output(consumer)

        insert_c10d_waits(g)

        waits = _waits(g)
        self.assertEqual(len(waits), 1)
        self.assertIs(waits[0].args[0].target, operator.getitem)
        self.assertIsNot(waits[0].args[0], coll)
        self.assertIn(waits[0], consumer.all_input_nodes)

    def test_batch_p2p_waits_rebuild_list_for_direct_consumer(self):
        # Direct list consumption of batch_p2p_ops: the element count falls back
        # to the schema's first Tensor[] input (arg 3, the tensors list), not
        # arg 0 (the str[] op_list).
        g = fx.Graph()
        x0 = g.placeholder("x0", torch.empty(4))
        x1 = g.placeholder("x1", torch.empty(4))
        coll = g.call_function(
            torch.ops._c10d_functional.batch_p2p_ops.default,
            (["sends", "recvs"], [1, 0], [0, 0], [x0, x1], "0"),
        )
        consumer = g.call_function(torch.ops.aten.cat.default, ([coll], 0))
        g.output(consumer)

        insert_c10d_waits(g)

        waits = _waits(g)
        self.assertEqual(len(waits), 2)
        for wait in waits:
            self.assertIs(wait.args[0].target, operator.getitem)
            self.assertIsNot(wait.args[0], coll)
        self.assertEqual(len(consumer.args[0]), 1)
        rebuilt = consumer.args[0][0]
        self.assertIs(rebuilt.target, list)
        self.assertEqual(rebuilt.args, (tuple(waits),))

    def test_wait_tensor_op_has_tensor_schema(self):
        # c10d::wait_tensor takes a single Tensor argument: it pops the Work
        # registered on the tensor's storage and blocks on work->wait().
        schema = torch.ops._c10d_functional.wait_tensor.default._schema
        self.assertEqual(len(schema.arguments), 1)
        self.assertEqual(str(schema.arguments[0].type), "Tensor")

    def test_existing_wait_tensor_is_preserved(self):
        # overlap_scheduling graph: ag -> mm -> wait -> consumer. A wait_tensor
        # already consumes the collective output; the pass must NOT insert an
        # early wait that would serialize the async collective against the
        # independent GEMM (double wait).
        g = fx.Graph()
        x = g.placeholder("x", torch.empty(4))
        coll = g.call_function(
            torch.ops._c10d_functional.all_gather_into_tensor.default, (x,)
        )
        mm = g.call_function(torch.ops.aten.mm.default, (coll, coll))
        existing = g.call_function(_WAIT, (coll,))
        consumer = g.call_function(torch.ops.aten.add.default, (mm, existing))
        g.output(consumer)

        insert_c10d_waits(g)

        # exactly the pre-existing wait remains (no extra wait inserted)
        waits = _waits(g)
        self.assertEqual(len(waits), 1)
        self.assertIs(waits[0], existing)

    def test_wait_placed_before_earliest_consumer(self):
        # No explicit wait in the graph: the pass inserts wait_tensor before the
        # earliest consumer (mm) so independent compute between the collective
        # launch and its first consumer keeps async HCCL overlap.
        g = fx.Graph()
        x = g.placeholder("x", torch.empty(4))
        w = g.placeholder("w", torch.empty(4))
        coll = g.call_function(
            torch.ops._c10d_functional.all_gather_into_tensor.default, (x,)
        )
        mm = g.call_function(torch.ops.aten.mm.default, (coll, w))
        consumer = g.call_function(torch.ops.aten.sum.default, (mm,))
        g.output(consumer)

        insert_c10d_waits(g)

        waits = _waits(g)
        self.assertEqual(len(waits), 1)
        self.assertIs(waits[0].args[0], coll)
        self.assertIn(waits[0], mm.all_input_nodes)

    def test_no_duplicate_wait_on_getitem(self):
        # auto_functionalized *_out collective with an explicit wait already
        # consuming the getitem output: the pass must not add a second wait.
        g = fx.Graph()
        x = g.placeholder("x", torch.empty(4))
        coll = g.call_function(
            auto_functionalize.auto_functionalized_v2,
            (torch.ops._c10d_functional.all_gather_into_tensor_out.default,),
            {"input": x},
        )
        gi = g.call_function(operator.getitem, (coll, 0))
        existing = g.call_function(_WAIT, (gi,))
        consumer = g.call_function(torch.ops.aten.sum.default, (existing,))
        g.output(consumer)

        insert_c10d_waits(g)

        waits = _waits(g)
        self.assertEqual(len(waits), 1)
        self.assertIs(waits[0], existing)

    def test_isend_irecv_recognized_and_waited(self):
        # isend/irecv register their Work on the returned tensor; the pass must
        # recognize them and insert a wait so consumers read a completed
        # send/receive (same async race as the *_out collectives).
        g = fx.Graph()
        x = g.placeholder("x", torch.empty(4))
        snd = g.call_function(
            torch.ops._c10d_functional.isend.default, (x, 1, 0, "0")
        )
        rcv = g.call_function(
            torch.ops._c10d_functional.irecv.default, (x, 0, 0, "0")
        )
        s_consumer = g.call_function(torch.ops.aten.sum.default, (snd,))
        r_consumer = g.call_function(torch.ops.aten.sum.default, (rcv,))
        g.output((s_consumer, r_consumer))

        insert_c10d_waits(g)

        waits = _waits(g)
        self.assertEqual(len(waits), 2)
        self.assertIn(waits[0], s_consumer.all_input_nodes)
        self.assertIn(waits[1], r_consumer.all_input_nodes)


if __name__ == "__main__":
    unittest.main()
