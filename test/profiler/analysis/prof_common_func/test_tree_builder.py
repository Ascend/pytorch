from types import SimpleNamespace
from unittest.mock import MagicMock

from torch_npu.profiler.analysis.prof_common_func._constant import Constant
from torch_npu.profiler.analysis.prof_common_func._tree_builder import TreeBuilder
from torch_npu.testing.testcase import TestCase, run_tests


def op(name, start, end):
    return SimpleNamespace(name=name, ts=start, end_ns=end, dur=end - start, tid=1, is_torch_op=True)


class TestTreeBuilder(TestCase):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        level0_event = MagicMock()
        level0_event.pid = 999
        level0_event.name = "ProfilerStep#1"
        level0_event.args = {Constant.INPUT_SHAPES: "[2, 2048]", Constant.CALL_STACK: "call stack string0"}
        level0_event.ts = 10
        level0_event.end_ns = 100
        level0_event.dur = 90
        level0_event.is_torch_op = True
        # level1 event1
        level1_event1 = MagicMock()
        level1_event1.pid = 999
        level1_event1.name = "MatMul"
        level1_event1.args = {Constant.INPUT_SHAPES: "[2, 2048]", Constant.CALL_STACK: "call stack string1"}
        level1_event1.ts = 20
        level1_event1.end_ns = 30
        level1_event1.dur = 10
        level1_event1.is_torch_op = True
        # level1 event1
        level1_event2 = MagicMock()
        level1_event2.pid = 999
        level1_event2.name = "MatMul"
        level1_event2.args = {Constant.INPUT_SHAPES: "[2, 2048]", Constant.CALL_STACK: "call stack string1"}
        level1_event2.ts = 50
        level1_event2.end_ns = 80
        level1_event2.dur = 10
        level1_event2.is_torch_op = True
        # level2 event
        level2_event = MagicMock()
        level2_event.pid = 999
        level2_event.name = "Add"
        level2_event.args = {Constant.INPUT_SHAPES: "[2, 2048]", Constant.CALL_STACK: "call stack string3"}
        level2_event.ts = 60
        level2_event.end_ns = 70
        level2_event.dur = 10
        level2_event.is_torch_op = True

        cls.event_list = [level0_event, level1_event1, level1_event2, level2_event]

    def test_build_tree(self):
        nodes = TreeBuilder.build_tree(self.event_list, [])
        self.assertEqual(len(self.event_list) + 1, len(nodes))
        level0_node = nodes[1]
        level1_node2 = nodes[3]
        level2_node = nodes[4]
        self.assertEqual(2, len(level0_node.child_node_list))
        self.assertEqual(1, len(level1_node2.child_node_list))
        self.assertEqual(level2_node, level1_node2.child_node_list[0])

    def test_optimizer_crossing_step_boundary(self):
        events = [
            op("ProfilerStep#10", 0, 100),
            op("Optimizer.step#SGD.step", 80, 110),
            op("aten::_foreach_add_", 82, 92),
            op("ProfilerStep#11", 105, 200),
            op("aten::add", 106, 120),
        ]
        enqueues = [SimpleNamespace(ts=85, tid=1, corr_id=1, is_torch_op=False),
                    SimpleNamespace(ts=107, tid=1, corr_id=2, is_torch_op=False)]
        root, first, optimizer, update, second, add = TreeBuilder.build_tree(events, enqueues)

        self.assertEqual(root.child_node_list, [first, second])
        self.assertIs(second.parent_node, root)
        self.assertEqual(optimizer.child_node_list, [update])
        self.assertEqual(second.child_node_list, [add])
        self.assertEqual(first.corr_id_total, [1])
        self.assertEqual(optimizer.corr_id_total, [1])
        self.assertEqual(second.corr_id_total, [2])
        self.assertEqual(first.host_self_dur, 80)
        self.assertEqual(optimizer.host_self_dur, 20)
        self.assertEqual(optimizer.host_total_dur, 30)
        self.assertIs(TreeBuilder.match_self_torch_op(105, root), second)
        self.assertIs(TreeBuilder.match_self_torch_op(107, root), add)

    def test_step_skips_overrunning_operator_subtree(self):
        events = [
            op("ProfilerStep#1", 0, 100),
            op("Optimizer.step#SGD.step", 80, 150),
            op("aten::add", 90, 140),
            op("ProfilerStep#2", 105, 130),
        ]
        root, first, optimizer, add, second = TreeBuilder.build_tree(events, [])
        self.assertEqual(root.child_node_list, [first, second])
        self.assertIs(add.parent_node, optimizer)

    def test_step_after_leaving_previous_step(self):
        events = [
            op("ProfilerStep#1", 0, 100),
            op("train", 110, 300),
            op("ProfilerStep#2", 120, 200),
        ]
        root, first, train, second = TreeBuilder.build_tree(events, [])
        self.assertEqual(root.child_node_list, [first, train])
        self.assertIs(second.parent_node, train)

    def test_steps_preserve_enclosing_scope(self):
        events = [
            op("train", 0, 300),
            op("ProfilerStep#1", 50, 100),
            op("Optimizer.step#SGD.step", 80, 110),
            op("ProfilerStep#2", 105, 200),
            op("aten::add", 106, 120),
            op("ProfilerStep#3", 310, 400),
        ]
        enqueue = SimpleNamespace(ts=107, tid=1, corr_id=2, is_torch_op=False)
        root, train, first, optimizer, second, add, third = TreeBuilder.build_tree(events, [enqueue])
        self.assertEqual(root.child_node_list, [train, third])
        self.assertEqual(train.child_node_list, [first, second])
        self.assertEqual(train.host_self_dur, 155)
        self.assertEqual(train.corr_id_total, [2])
        self.assertEqual(first.corr_id_total, [])
        self.assertEqual(optimizer.corr_id_total, [])
        self.assertIs(TreeBuilder.match_self_torch_op(107, root), add)
        self.assertIs(TreeBuilder.match_self_torch_op(250, root), train)

    def test_first_step_uses_start_time_for_parent(self):
        events = [
            op("train", 0, 200),
            op("setup", 10, 60),
            op("callback", 20, 70),
            op("ProfilerStep#1", 50, 200),
        ]
        root, train, setup, callback, step = TreeBuilder.build_tree(events, [])
        self.assertEqual(root.child_node_list, [train])
        self.assertEqual(train.child_node_list, [setup])
        self.assertIs(callback.parent_node, setup)
        self.assertIs(step.parent_node, callback)

    def test_step_cannot_nest_inside_another_step(self):
        events = [
            op("ProfilerStep#1", 0, 200),
            op("callback", 10, 180),
            op("ProfilerStep#2", 20, 150),
        ]
        root, first, callback, second = TreeBuilder.build_tree(events, [])
        self.assertEqual(root.child_node_list, [first, second])
        self.assertIs(callback.parent_node, first)

    def test_empty_step_at_scope_end(self):
        events = [op("setup", 0, 100), op("ProfilerStep#1", 100, 100), op("ProfilerStep#2", 100, 200)]
        root, setup, empty, second = TreeBuilder.build_tree(events, [])
        self.assertEqual(root.child_node_list, [setup])
        self.assertEqual(setup.child_node_list, [empty, second])
        self.assertIsNone(TreeBuilder.match_self_torch_op(100, root))

    def test_build_tree_update_corr_id_only_for_same_tid(self):
        torch_op_event = MagicMock()
        torch_op_event.pid = 999
        torch_op_event.tid = 1
        torch_op_event.name = "MatMul"
        torch_op_event.args = {Constant.INPUT_SHAPES: "[2, 2048]", Constant.CALL_STACK: "call stack string1"}
        torch_op_event.ts = 20
        torch_op_event.end_ns = 80
        torch_op_event.dur = 60
        torch_op_event.is_torch_op = True

        same_tid_enqueue_event = MagicMock()
        same_tid_enqueue_event.tid = 1
        same_tid_enqueue_event.ts = 30
        same_tid_enqueue_event.corr_id = 100
        same_tid_enqueue_event.is_torch_op = False

        other_tid_enqueue_event = MagicMock()
        other_tid_enqueue_event.tid = 2
        other_tid_enqueue_event.ts = 40
        other_tid_enqueue_event.corr_id = 200
        other_tid_enqueue_event.is_torch_op = False

        nodes = TreeBuilder.build_tree([torch_op_event], [same_tid_enqueue_event, other_tid_enqueue_event])

        self.assertEqual([100], nodes[1].corr_id_self)
        self.assertEqual([100], nodes[1].corr_id_total)
        self.assertNotIn(200, nodes[1].corr_id_self)
        self.assertNotIn(200, nodes[1].corr_id_total)

    def test_update_tree_node_info(self):
        nodes = TreeBuilder.build_tree(self.event_list, [])
        root_node = nodes[0]
        ts_list = [25, 40, 65]
        for ts in ts_list:
            TreeBuilder.update_tree_node_info(ts, root_node)
        self.assertEqual(nodes[1].corr_id_self, [40])
        self.assertEqual(nodes[1].corr_id_total, [25, 40, 65])
        self.assertEqual(nodes[2].corr_id_self, [25])
        self.assertEqual(nodes[4].corr_id_self, [65])

    def test_match_self_torch_op(self):
        nodes = TreeBuilder.build_tree(self.event_list, [])
        root_node = nodes[0]
        match_op = TreeBuilder.match_self_torch_op(25, root_node)
        self.assertEqual(match_op, nodes[2])
        match_op = TreeBuilder.match_self_torch_op(40, root_node)
        self.assertEqual(match_op, nodes[1])
        match_op = TreeBuilder.match_self_torch_op(65, root_node)
        self.assertEqual(match_op, nodes[4])


if __name__ == "__main__":
    run_tests()
