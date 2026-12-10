import csv
import gc
import itertools
import os
import tempfile
import unittest

import torch
import torch.utils._pytree as pytree
import torch_npu
from torch_npu._compat.version import CURRENT_VERSION
from torch_npu.npu._npugraph_conditional_nodes import (
    ControlFlowOpWarmupDispatchMode,
    NPUGraphCaptureControlFlowOpDispatchMode,
)

def _clone_leaf(x):
    if isinstance(x, torch.Tensor):
        return x.detach().clone()
    return x


def _pred_to_bool(pred):
    return bool(pred.detach().cpu().item())


_COND_CAPTURE_SUPPORTED = None


def _conditional_capture_supported():
    """Probe once whether the driver and firmware support conditional model capture.

    A failed probe is contained: the conditional handle is created before the
    child capture begins, so a failure leaves no active capture behind.
    """
    global _COND_CAPTURE_SUPPORTED
    if _COND_CAPTURE_SUPPORTED is None:
        _COND_CAPTURE_SUPPORTED = False
        probe = torch.npu.NPUGraph()
        try:
            pred = torch.zeros((), device="npu", dtype=torch.bool)
            scalar = torch.zeros((), device="npu")
            with torch.npu.graph(probe):
                probe.begin_capture_to_if_node(pred)
                scalar.add_(1.0)
                probe.end_capture_to_conditional_node()
            torch.npu.synchronize()
            _COND_CAPTURE_SUPPORTED = True
        except RuntimeError:
            pass
        finally:
            probe.reset()
    return _COND_CAPTURE_SUPPORTED


@unittest.skip("Conditional ModelRI RTS interfaces are unavailable in the current UT environment")
class TestACLGraphConditionalNodes(unittest.TestCase):
    def setUp(self):
        if not torch.npu.is_available():
            self.skipTest("requires npu")
        torch.npu.set_device(0)

    def assertTreeEqual(self, actual, expected):
        actual_flat, actual_spec = pytree.tree_flatten(actual)
        expected_flat, expected_spec = pytree.tree_flatten(expected)
        self.assertEqual(actual_spec, expected_spec)
        self.assertEqual(len(actual_flat), len(expected_flat))
        for actual_leaf, expected_leaf in zip(actual_flat, expected_flat):
            if isinstance(actual_leaf, torch.Tensor):
                torch.testing.assert_close(
                    actual_leaf.detach().cpu(),
                    expected_leaf.detach().cpu(),
                    rtol=1e-4,
                    atol=1e-4,
                )
            else:
                self.assertEqual(actual_leaf, expected_leaf)

    def check_bare_aclgraph(self, fn, args, expected_fn):
        side_stream = torch.npu.Stream()
        graph = torch.npu.NPUGraph()

        with (
            torch.npu.graph(graph, stream=side_stream),
            NPUGraphCaptureControlFlowOpDispatchMode(),
        ):
            captured_output = fn(*args)

        torch.npu.synchronize()
        eager_output = pytree.tree_map(_clone_leaf, expected_fn(*args))

        graph.replay()
        torch.npu.synchronize()
        replay_output = pytree.tree_map(_clone_leaf, captured_output)

        self.assertTreeEqual(replay_output, eager_output)

    def test_cond_many_if_nodes_across_graphs(self):
        """40 graphs with one conditional node each.

        The stream pool holds 32 streams per device and serves them round-robin,
        and the root capture stream comes from it too, so drawing a body stream
        from the pool wraps around onto a stream that is already capturing and
        AclmdlRICaptureToModelRIBegin fails with 107027.
        Mirrors test_cuda_graph_many_if_nodes_across_graphs of
        pytorch/pytorch#185836.
        """
        pred = torch.zeros((), dtype=torch.bool, device="npu")
        x = torch.zeros((), device="npu")
        for _ in range(40):
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                graph.begin_capture_to_if_node(pred)
                x.add_(1.0)
                graph.end_capture_to_conditional_node()

    def test_cond_many_if_nodes_in_one_graph(self):
        """40 conditional nodes inside a single graph.

        Same wrap-around as above, accumulated within one capture instead of
        across captures. Mirrors test_cuda_graph_many_if_nodes_in_one_graph of
        pytorch/pytorch#185836.
        """
        pred = torch.zeros((), dtype=torch.bool, device="npu")
        x = torch.zeros((), device="npu")
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            for _ in range(40):
                graph.begin_capture_to_if_node(pred)
                x.add_(1.0)
                graph.end_capture_to_conditional_node()

    def test_cond_not_nested_true_and_false(self):
        def true_fn(x):
            return x.sin()

        def false_fn(x):
            return x.cos()

        def fn(x, pred):
            return torch.cond(pred, true_fn, false_fn, (x,))

        def expected_fn(x, pred):
            return true_fn(x) if _pred_to_bool(pred) else false_fn(x)

        x = torch.randn(4, device="npu")
        self.check_bare_aclgraph(fn, (x, torch.tensor(True, device="npu")), expected_fn)
        self.check_bare_aclgraph(fn, (x, torch.tensor(False, device="npu")), expected_fn)

    def test_cond_multi_output(self):
        def true_fn(x):
            return x.sin(), x + 1

        def false_fn(x):
            return x.cos(), x - 1

        def fn(x, pred):
            y0, y1 = torch.cond(pred, true_fn, false_fn, (x,))
            return y0 + y1

        def expected_fn(x, pred):
            y0, y1 = true_fn(x) if _pred_to_bool(pred) else false_fn(x)
            return y0 + y1

        x = torch.randn(4, 3, device="npu")
        self.check_bare_aclgraph(fn, (x, torch.tensor(True, device="npu")), expected_fn)
        self.check_bare_aclgraph(fn, (x, torch.tensor(False, device="npu")), expected_fn)

    def test_cond_five_levels_nested(self):
        """Five levels of nesting must capture and replay.

        Depth only: five bodies plus the root capture draw six streams, far below
        the pool's 32, so this does not exercise the wrap-around. That is what the
        two tests below cover.
        """

        def level5_true(x):
            return x.sin()

        def level5_false(x):
            return x.cos()

        def level4_true(x, p4):
            return torch.cond(p4, level5_true, level5_false, (x,))

        def level4_false(x, p4):
            return torch.cond(p4, lambda t: t * 2, lambda t: t / 2, (x,))

        def level3_true(x, p3, p4):
            return torch.cond(p3, level4_true, level4_false, (x, p4))

        def level3_false(x, p3, p4):
            return torch.cond(p3, level4_false, level4_true, (x, p4))

        def level2_true(x, p2, p3, p4):
            return torch.cond(p2, level3_true, level3_false, (x, p3, p4))

        def level2_false(x, p2, p3, p4):
            return torch.cond(p2, level3_false, level3_true, (x, p3, p4))

        def level1_true(x, p1, p2, p3, p4):
            return torch.cond(p1, level2_true, level2_false, (x, p2, p3, p4))

        def level1_false(x, p1, p2, p3, p4):
            return torch.cond(p1, level2_false, level2_true, (x, p2, p3, p4))

        def fn(x, p0, p1, p2, p3, p4):
            return torch.cond(p0, level1_true, level1_false, (x, p1, p2, p3, p4))

        def expected_level4_true(x, p4):
            return level5_true(x) if _pred_to_bool(p4) else level5_false(x)

        def expected_level4_false(x, p4):
            return x * 2 if _pred_to_bool(p4) else x / 2

        def expected_level3_true(x, p3, p4):
            return expected_level4_true(x, p4) if _pred_to_bool(p3) else expected_level4_false(x, p4)

        def expected_level3_false(x, p3, p4):
            return expected_level4_false(x, p4) if _pred_to_bool(p3) else expected_level4_true(x, p4)

        def expected_level2_true(x, p2, p3, p4):
            return (
                expected_level3_true(x, p3, p4)
                if _pred_to_bool(p2)
                else expected_level3_false(x, p3, p4)
            )

        def expected_level2_false(x, p2, p3, p4):
            return (
                expected_level3_false(x, p3, p4)
                if _pred_to_bool(p2)
                else expected_level3_true(x, p3, p4)
            )

        def expected_level1_true(x, p1, p2, p3, p4):
            return (
                expected_level2_true(x, p2, p3, p4)
                if _pred_to_bool(p1)
                else expected_level2_false(x, p2, p3, p4)
            )

        def expected_level1_false(x, p1, p2, p3, p4):
            return (
                expected_level2_false(x, p2, p3, p4)
                if _pred_to_bool(p1)
                else expected_level2_true(x, p2, p3, p4)
            )

        def expected_fn(x, p0, p1, p2, p3, p4):
            return (
                expected_level1_true(x, p1, p2, p3, p4)
                if _pred_to_bool(p0)
                else expected_level1_false(x, p1, p2, p3, p4)
            )

        def pred(value):
            return torch.tensor(value, device="npu")

        x = torch.randn(4, device="npu")
        self.check_bare_aclgraph(
            fn,
            (x, pred(True), pred(True), pred(True), pred(True), pred(False)),
            expected_fn,
        )
        self.check_bare_aclgraph(
            fn,
            (x, pred(False), pred(False), pred(True), pred(False), pred(True)),
            expected_fn,
        )

    def test_cond_followed_by_consumer(self):
        def true_fn(x):
            return x * x

        def false_fn(x):
            return x + x

        def fn(x, pred):
            y = torch.cond(pred, true_fn, false_fn, (x,))
            return y + x

        def expected_fn(x, pred):
            y = true_fn(x) if _pred_to_bool(pred) else false_fn(x)
            return y + x

        x = torch.randn(4, device="npu")
        self.check_bare_aclgraph(fn, (x, torch.tensor(True, device="npu")), expected_fn)
        self.check_bare_aclgraph(fn, (x, torch.tensor(False, device="npu")), expected_fn)

    def test_cond_two_independent_nodes(self):
        def true_fn(x):
            return x * x

        def false_fn(x):
            return x + x

        def fn(x, pred1, pred2):
            y0 = torch.cond(pred1, true_fn, false_fn, (x,))
            y1 = torch.cond(pred2, false_fn, true_fn, (x,))
            return y0 + y1

        def expected_fn(x, pred1, pred2):
            y0 = true_fn(x) if _pred_to_bool(pred1) else false_fn(x)
            y1 = false_fn(x) if _pred_to_bool(pred2) else true_fn(x)
            return y0 + y1

        x = torch.randn(4, device="npu")
        self.check_bare_aclgraph(
            fn,
            (
                x,
                torch.tensor(True, device="npu"),
                torch.tensor(False, device="npu"),
            ),
            expected_fn,
        )

    def test_cond_no_operands(self):
        def true_fn():
            return torch.ones(4, device="npu")

        def false_fn():
            return torch.zeros(4, device="npu")

        def fn(pred):
            return torch.cond(pred, true_fn, false_fn, ())

        def expected_fn(pred):
            return true_fn() if _pred_to_bool(pred) else false_fn()

        self.check_bare_aclgraph(fn, (torch.tensor(True, device="npu"),), expected_fn)
        self.check_bare_aclgraph(fn, (torch.tensor(False, device="npu"),), expected_fn)

    def test_cond_functionalized_branch_mutation(self):
        def true_fn(x):
            y = x.sin()
            y.add_(4)
            return x.sin().max() + y.sum()

        def false_fn(x):
            return x.cos().min()

        def f(x):
            pred = x.shape[0] == 1
            return torch.cond(pred, true_fn, false_fn, (x,))

        def fn(x, pred):
            return torch.cond(pred, true_fn, false_fn, (x,))

        x = torch.ones(4, 5, device="npu")
        functional_f = torch.func.functionalize(f)
        self.assertTreeEqual(functional_f(x), f(x))

        def expected_fn(x, pred):
            return fn(x, pred)

        pred = torch.tensor(x.shape[0] == 1, device="npu")
        self.check_bare_aclgraph(fn, (x, pred), expected_fn)

    def test_cond_nn_module_forward_backward_parameter_grads(self):
        class CondLinear(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.true_linear = torch.nn.Linear(4, 4)
                self.false_linear = torch.nn.Linear(4, 4)

            def forward(self, x, pred):
                def true_fn(x):
                    return self.true_linear(x).sin()

                def false_fn(x):
                    return self.false_linear(x).cos()

                return torch.cond(pred, true_fn, false_fn, (x,))

        def clone_model(model):
            cloned_model = CondLinear().npu()
            cloned_model.load_state_dict(model.state_dict())
            return cloned_model

        def run_eager(model, x, pred):
            model.zero_grad(set_to_none=True)
            x = x.detach().clone().requires_grad_(True)
            out = model(x, pred)
            loss = out.sum()
            loss.backward()
            return (
                out.detach(),
                x.grad.detach(),
                [p.grad.detach().clone() if p.grad is not None else None for p in model.parameters()],
            )

        def run_aclgraph(model, x, pred):
            model.zero_grad(set_to_none=True)
            x = x.detach().clone().requires_grad_(True)
            side_stream = torch.npu.Stream()
            graph = torch.npu.NPUGraph()

            with (
                torch.npu.graph(graph, stream=side_stream),
                NPUGraphCaptureControlFlowOpDispatchMode(),
            ):
                captured_out = model(x, pred)

            graph.replay()
            torch.npu.synchronize()
            loss = captured_out.sum()
            loss.backward()
            return (
                captured_out.detach(),
                x.grad.detach(),
                [p.grad.detach().clone() if p.grad is not None else None for p in model.parameters()],
            )

        base_model = CondLinear().npu()
        x = torch.randn(3, 4, device="npu")

        for pred_value in (True, False):
            pred = torch.tensor(pred_value, device="npu")
            eager_model = clone_model(base_model)
            graph_model = clone_model(base_model)

            eager_out, eager_x_grad, eager_param_grads = run_eager(eager_model, x, pred)
            graph_out, graph_x_grad, graph_param_grads = run_aclgraph(graph_model, x, pred)

            torch.testing.assert_close(graph_out.detach().cpu(), eager_out.detach().cpu(), rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(graph_x_grad.detach().cpu(), eager_x_grad.detach().cpu(), rtol=1e-4, atol=1e-4)
            for graph_grad, eager_grad in zip(graph_param_grads, eager_param_grads):
                if eager_grad is None:
                    self.assertIsNone(graph_grad)
                else:
                    torch.testing.assert_close(graph_grad.detach().cpu(), eager_grad.detach().cpu(), rtol=1e-4, atol=1e-4)

    def test_cond_rng_inside_branch_errors(self):
        def true_fn(x):
            return x + torch.randn_like(x)

        def false_fn(x):
            return x * 2

        def fn(x, pred):
            return torch.cond(pred, true_fn, false_fn, (x,))

        x = torch.ones(4, device="npu")
        pred = torch.tensor(True, device="npu")
        graph = torch.npu.NPUGraph()
        side_stream = torch.npu.Stream()

        with self.assertRaisesRegex(
            RuntimeError,
            r"RNG within data-dependent conditional nodes is not supported yet\.",
        ):
            with (
                torch.npu.graph(graph, stream=side_stream),
                NPUGraphCaptureControlFlowOpDispatchMode(),
            ):
                fn(x, pred)

    def test_rng_outside_conditional_node_does_not_error(self):
        def true_fn(x):
            return x * 2

        def false_fn(x):
            return x * 3

        def fn(x, pred):
            y = torch.cond(pred, true_fn, false_fn, (x,))
            return y + torch.randn_like(y)

        def expected_fn(x, pred):
            # RNG is outside the conditional node, so only verify shape and dtype
            # through the common replay path below.
            y = true_fn(x) if _pred_to_bool(pred) else false_fn(x)
            return torch.empty_like(y)

        x = torch.ones(4, device="npu")
        side_stream = torch.npu.Stream()
        graph = torch.npu.NPUGraph()
        pred = torch.tensor(True, device="npu")

        with (
            torch.npu.graph(graph, stream=side_stream),
            NPUGraphCaptureControlFlowOpDispatchMode(),
        ):
            captured_output = fn(x, pred)

        graph.replay()
        torch.npu.synchronize()

        expected = expected_fn(x, pred)
        self.assertEqual(captured_output.shape, expected.shape)
        self.assertEqual(captured_output.dtype, expected.dtype)

    def test_cond_branch_allocations_replay(self):
        def true_fn(x):
            y = torch.empty_like(x)
            y.copy_(x + 1)
            return y

        def false_fn(x):
            y = torch.empty_like(x)
            y.copy_(x - 1)
            return y

        def fn(x, pred):
            return torch.cond(pred, true_fn, false_fn, (x,))

        def expected_fn(x, pred):
            return true_fn(x) if _pred_to_bool(pred) else false_fn(x)

        x = torch.randn(4, 3, device="npu")
        self.check_bare_aclgraph(fn, (x, torch.tensor(True, device="npu")), expected_fn)
        self.check_bare_aclgraph(fn, (x, torch.tensor(False, device="npu")), expected_fn)

    def test_cond_branch_multi_output_allocations_replay(self):
        def true_fn(x):
            y0 = torch.empty_like(x)
            y1 = torch.empty_like(x)
            y0.copy_(x.sin())
            y1.copy_(x + 1)
            return y0, y1

        def false_fn(x):
            y0 = torch.empty_like(x)
            y1 = torch.empty_like(x)
            y0.copy_(x.cos())
            y1.copy_(x - 1)
            return y0, y1

        def fn(x, pred):
            y0, y1 = torch.cond(pred, true_fn, false_fn, (x,))
            return y0 + y1

        def expected_fn(x, pred):
            y0, y1 = true_fn(x) if _pred_to_bool(pred) else false_fn(x)
            return y0 + y1

        x = torch.randn(4, 3, device="npu")
        self.check_bare_aclgraph(fn, (x, torch.tensor(True, device="npu")), expected_fn)
        self.check_bare_aclgraph(fn, (x, torch.tensor(False, device="npu")), expected_fn)

    def test_cond_no_operand_multi_output_allocations_replay(self):
        def true_fn():
            return torch.zeros(8, device="npu"), torch.zeros(8, device="npu")

        def false_fn():
            return torch.ones(8, device="npu"), torch.ones(8, device="npu")

        def fn(pred):
            y0, y1 = torch.cond(pred, true_fn, false_fn, ())
            return y0 + y1

        def expected_fn(pred):
            y0, y1 = true_fn() if _pred_to_bool(pred) else false_fn()
            return y0 + y1

        self.check_bare_aclgraph(fn, (torch.tensor(True, device="npu"),), expected_fn)
        self.check_bare_aclgraph(fn, (torch.tensor(False, device="npu"),), expected_fn)

    def test_nested_cond_branch_allocations_replay(self):
        def inner_true(x):
            y = torch.empty_like(x)
            y.copy_(x.sin())
            return y

        def inner_false(x):
            y = torch.empty_like(x)
            y.copy_(x.cos())
            return y

        def outer_true(x, inner_pred):
            y = torch.empty_like(x)
            y.copy_(x + 1)
            return torch.cond(inner_pred, inner_true, inner_false, (y,))

        def outer_false(x, inner_pred):
            y = torch.empty_like(x)
            y.copy_(x - 1)
            return torch.cond(inner_pred, inner_false, inner_true, (y,))

        def fn(x, outer_pred, inner_pred):
            return torch.cond(outer_pred, outer_true, outer_false, (x, inner_pred))

        def expected_outer_true(x, inner_pred):
            y = torch.empty_like(x)
            y.copy_(x + 1)
            return inner_true(y) if _pred_to_bool(inner_pred) else inner_false(y)

        def expected_outer_false(x, inner_pred):
            y = torch.empty_like(x)
            y.copy_(x - 1)
            return inner_false(y) if _pred_to_bool(inner_pred) else inner_true(y)

        def expected_fn(x, outer_pred, inner_pred):
            return expected_outer_true(x, inner_pred) if _pred_to_bool(outer_pred) else expected_outer_false(x, inner_pred)

        x = torch.randn(4, 3, device="npu")
        self.check_bare_aclgraph(
            fn,
            (
                x,
                torch.tensor(True, device="npu"),
                torch.tensor(False, device="npu"),
            ),
            expected_fn,
        )
        self.check_bare_aclgraph(
            fn,
            (
                x,
                torch.tensor(False, device="npu"),
                torch.tensor(True, device="npu"),
            ),
            expected_fn,
        )

    def test_replay_uses_updated_predicate_tensor(self):
        def true_fn(x):
            return x + 10

        def false_fn(x):
            return x - 10

        def fn(x, pred):
            return torch.cond(pred, true_fn, false_fn, (x,))

        x = torch.randn(4, device="npu")
        pred = torch.tensor(True, device="npu")
        side_stream = torch.npu.Stream()
        graph = torch.npu.NPUGraph()

        with (
            torch.npu.graph(graph, stream=side_stream),
            NPUGraphCaptureControlFlowOpDispatchMode(),
        ):
            captured_output = fn(x, pred)

        pred.fill_(True)
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(captured_output.detach().cpu(), (x + 10).detach().cpu())

        pred.fill_(False)
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(captured_output.detach().cpu(), (x - 10).detach().cpu())

    def test_cond_requires_npu_predicate(self):
        def true_fn(x):
            return x.sin()

        def false_fn(x):
            return x.cos()

        x = torch.randn(4, device="npu")
        graph = torch.npu.NPUGraph()

        with self.assertRaisesRegex(ValueError, "Conditions must be on an npu device"):
            with (
                torch.npu.graph(graph),
                NPUGraphCaptureControlFlowOpDispatchMode(),
            ):
                torch.cond(torch.tensor(True), true_fn, false_fn, (x,))

    def test_cond_requires_bool_predicate(self):
        def true_fn(x):
            return x + 1

        def false_fn(x):
            return x - 1

        x = torch.randn(4, device="npu")
        pred = torch.tensor(1, device="npu", dtype=torch.int32)
        graph = torch.npu.NPUGraph()

        with self.assertRaisesRegex(RuntimeError, "Conditions must be bool tensors"):
            with (
                torch.npu.graph(graph),
                NPUGraphCaptureControlFlowOpDispatchMode(),
            ):
                torch.cond(pred, true_fn, false_fn, (x,))


@unittest.skipUnless(CURRENT_VERSION >= (2, 14), "NPUGraph while_loop requires PyTorch 2.14 or newer")
class TestACLGraphWhileLoop(unittest.TestCase):
    def setUp(self):
        if not torch.npu.is_available():
            self.skipTest("requires NPU")

    def test_condition_update_requires_capture(self):
        graph = torch.npu.NPUGraph()
        with torch.npu.stream(torch.npu.Stream()), self.assertRaisesRegex(RuntimeError, "No active NPU graph conditional node"):
            graph.set_conditional_handle_for_current_node(torch.tensor(True, device="npu"))

    def _check_while_replays(self, fn, cases):
        acc = torch.ones((), device="npu", dtype=torch.int32)
        original = acc.cpu()
        limit = torch.zeros((), device=acc.device, dtype=torch.int32)
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        graph = torch.npu.NPUGraph()
        try:
            with torch.npu.stream(stream), ControlFlowOpWarmupDispatchMode():
                fn(acc, limit)
            with torch.npu.graph(graph, stream=stream), NPUGraphCaptureControlFlowOpDispatchMode():
                out_acc = fn(acc, limit)
        except RuntimeError as error:
            if "CondHandleCreate" in str(error) and "207000" in str(error):
                self.skipTest(str(error))
            raise

        torch.npu.current_stream().wait_stream(stream)
        for count, expected_acc in cases:
            with self.subTest(count=count):
                limit.fill_(count)
                graph.replay()
                torch.npu.synchronize()
                torch.testing.assert_close(out_acc.cpu(), torch.as_tensor(expected_acc, dtype=acc.dtype))
                torch.testing.assert_close(acc.cpu(), original)
                self.assertEqual(limit.item(), count)

    @unittest.skip("Conditional ModelRI RTS interfaces are unavailable in the current UT environment")
    def test_while_replay_uses_runtime_condition(self):
        def fn(acc, limit):
            def body_fn(value, remaining):
                return value + 1, remaining - 1

            return torch.while_loop(lambda value, remaining: remaining > 0, body_fn, (acc, limit))[0]

        self._check_while_replays(fn, ((3, 4), (0, 1), (5, 6)))

    @unittest.skip("Conditional ModelRI RTS interfaces are unavailable in the current UT environment")
    def test_while_nested_in_while(self):
        def fn(acc, limit):
            def body_fn(value, remaining):
                def inner_body(inner_value, inner_remaining):
                    return inner_value + 2, inner_remaining - 1

                inner_count = torch.full_like(remaining, 2)
                value, _ = torch.while_loop(
                    lambda inner_value, inner_remaining: inner_remaining > 0,
                    inner_body,
                    (value, inner_count),
                )
                return value, remaining - 1

            return torch.while_loop(lambda value, remaining: remaining > 0, body_fn, (acc, limit))[0]

        self._check_while_replays(fn, ((3, 13), (0, 1), (5, 21)))

    @unittest.skip("Conditional ModelRI RTS interfaces are unavailable in the current UT environment")
    def test_while_nested_in_if(self):
        def fn(acc, limit):
            def true_fn(value, count):
                def body_fn(current, remaining):
                    return current + 2, remaining - 1

                return torch.while_loop(lambda current, remaining: remaining > 0, body_fn, (value, count))[0]

            def false_fn(value, count):
                return value - count

            return torch.cond(limit % 2 == 0, true_fn, false_fn, (acc, limit))

        self._check_while_replays(fn, ((2, 5), (3, -2), (0, 1), (4, 9)))

    @unittest.skip("Conditional ModelRI RTS interfaces are unavailable in the current UT environment")
    def test_if_nested_in_while(self):
        def fn(acc, limit):
            def body_fn(value, step):
                updated = torch.cond(step == 0, lambda a: a + 2, lambda a: a + 1, (value,))
                return updated, step + 1

            step = torch.zeros_like(limit)
            return torch.while_loop(lambda value, step: step < limit, body_fn, (acc, step))[0]

        self._check_while_replays(fn, ((3, 5), (0, 1), (5, 7)))

    @unittest.skip("Conditional ModelRI RTS interfaces are unavailable in the current UT environment")
    def test_while_body_stream_switch_rejects_condition_update(self):
        acc = torch.ones((), device="npu", dtype=torch.int32)
        limit = torch.tensor(2, device="npu", dtype=torch.int32)
        orig_stream = torch.npu.current_stream()
        capture_stream = torch.npu.Stream()
        other_stream = torch.npu.Stream()
        capture_stream.wait_stream(orig_stream)

        cases = (
            ("uncaptured_stream", other_stream, "The current NPU stream is not capturing an NPU graph."),
            (
                "parent_capture_stream",
                capture_stream,
                "The current NPU stream is not capturing the active conditional node of this NPUGraph.",
            ),
        )
        for name, target_stream, expected_msg in cases:
            with self.subTest(case=name):
                graph = torch.npu.NPUGraph()

                def body_fn(value, remaining):
                    out = (value + 1, remaining - 1)
                    torch.npu.set_stream(target_stream)
                    return out

                try:
                    with (
                        torch.npu.graph(graph, stream=capture_stream),
                        NPUGraphCaptureControlFlowOpDispatchMode(),
                    ):
                        try:
                            with self.assertRaisesRegex(RuntimeError, expected_msg):
                                torch.while_loop(
                                    lambda value, remaining: remaining > 0,
                                    body_fn,
                                    (acc, limit),
                                )
                        finally:
                            torch.npu.set_stream(capture_stream)
                finally:
                    with torch.npu.stream(capture_stream):
                        if torch.npu.is_current_stream_capturing():
                            try:
                                graph.capture_end()
                            except RuntimeError:
                                pass
                    torch.npu.set_stream(orig_stream)
                    graph.reset()

    @unittest.skip("Conditional ModelRI RTS interfaces are unavailable in the current UT environment")
    def test_conditional_body_gets_its_own_save_stream(self):
        import torch_npu
        import torch_npu.npu.graphs as npu_graphs
        from torch_npu.npu._npugraph_conditional_nodes import if_else_node

        shared = npu_graphs._get_save_tensor_stream(0)
        seen = {}

        def record(tag):
            def fn(t):
                seen[tag] = npu_graphs._get_save_tensor_stream(0)
                return t.sin()
            return fn

        x = torch.randn(8, device="npu")
        pred = torch.ones((), dtype=torch.bool, device="npu")
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g):
            if_else_node(pred, record("true"), record("false"), (x,))

        # Each body captures into its own model, so no two of the three streams may be equal.
        self.assertEqual(len(seen), 2)
        self.assertNotEqual(seen["true"].npu_stream, shared.npu_stream)
        self.assertNotEqual(seen["false"].npu_stream, shared.npu_stream)
        self.assertNotEqual(seen["true"].npu_stream, seen["false"].npu_stream)
        # Back outside the bodies the shared stream is in use again.
        self.assertIsNone(torch_npu._C._npu_current_conditional_save_stream())
        g.reset()


class TestACLGraphConditionalNodePool(unittest.TestCase):
    def setUp(self):
        if not torch.npu.is_available():
            self.skipTest("requires npu")
        torch.npu.set_device(0)
        if not _conditional_capture_supported():
            self.skipTest("requires driver and firmware with conditional model capture support")

    def test_conditional_nodes_release_pool(self):
        # Every conditional node re-routes allocations to the graph's pool, which
        # used to leave two extra pool references per node behind so the pool
        # could never be freed after reset().
        # Mirrors pytorch/pytorch#201639.
        for nested in (False, True):
            with self.subTest(nested=nested):
                pred = torch.zeros((), device="npu", dtype=torch.bool)
                x = torch.zeros((), device="npu")
                pool = torch.npu.MemPool()
                self.assertEqual(pool.use_count(), 1)
                g = torch.npu.NPUGraph()
                # capture_begin() takes the pool token, not the MemPool itself.
                with torch.npu.graph(g, pool=pool.id):
                    for _ in range(3):
                        g.begin_capture_to_if_node(pred)
                        x.add_(1.0)
                        if nested:
                            g.begin_capture_to_if_node(pred)
                            x.add_(1.0)
                            g.end_capture_to_conditional_node()
                        g.end_capture_to_conditional_node()
                self.assertEqual(pool.use_count(), 2)
                g.reset()
                self.assertEqual(pool.use_count(), 1)


_LARGE_BUFFER = 20971520


def _live_blocks(pool_id):
    blocks = 0
    for segment in torch.npu.memory_snapshot(mempool_id=pool_id):
        if segment.get("segment_pool_id") == pool_id:
            for block in segment["blocks"]:
                blocks += block["state"] == "active_allocated"
    return blocks


class TestACLGraphCaptureAllocator(unittest.TestCase):
    """Non-conditional CaptureTracker tests mirroring pytorch/pytorch#176657."""

    def setUp(self):
        if not torch.npu.is_available():
            self.skipTest("requires npu")
        torch.npu.set_device(0)

    def test_graph_allocator_free_in_unrelated_capture(self):
        for allocation_capture_ended in (False, True):
            with self.subTest(allocation_capture_ended=allocation_capture_ended):
                torch.npu.empty_cache()
                allocation_graph = torch.npu.NPUGraph()
                free_graph = torch.npu.NPUGraph()
                allocation_stream = torch.npu.Stream()
                free_stream = torch.npu.Stream()

                torch.npu.synchronize()
                with torch.npu.stream(allocation_stream):
                    allocation_graph.capture_begin(capture_error_mode="relaxed")
                    temporary = torch.ones(64, device="npu")
                    allocation_output = temporary + 1
                    if allocation_capture_ended:
                        allocation_graph.capture_end()

                with torch.npu.stream(free_stream):
                    free_graph.capture_begin(capture_error_mode="relaxed")
                    # Free in a different root, either while the allocation's capture
                    # is still active or after its tracking metadata has been removed.
                    del temporary
                    free_output = torch.full((64,), 3, device="npu")
                    free_graph.capture_end()

                if not allocation_capture_ended:
                    with torch.npu.stream(allocation_stream):
                        allocation_graph.capture_end()

                allocation_graph.replay()
                free_graph.replay()
                torch.npu.synchronize()
                self.assertTrue(
                    torch.equal(allocation_output, torch.full_like(allocation_output, 2))
                )
                self.assertTrue(
                    torch.equal(free_output, torch.full_like(free_output, 3))
                )
                allocation_graph.reset()
                free_graph.reset()

    def test_graph_allocator_explicit_stream_preserves_deferred_free(self):
        torch.npu.empty_cache()
        capture_stream = torch.npu.Stream()
        auxiliary_stream = torch.npu.Stream()
        allocation_stream = torch.npu.Stream()
        g = torch.npu.NPUGraph()

        # Warm the unrelated stream's cache to avoid aclrtMalloc during capture.
        raw_ptr = torch.npu.caching_allocator_alloc(256, stream=allocation_stream)
        torch.npu.caching_allocator_delete(raw_ptr)

        with torch.npu.stream(capture_stream):
            g.capture_begin()
            temporary = torch.ones(64, device="npu")
            temporary_ptr = temporary.data_ptr()
            auxiliary_stream.wait_stream(capture_stream)
            with torch.npu.stream(auxiliary_stream):
                output = temporary + 1
            temporary.record_stream(auxiliary_stream)
            del temporary

            # This request must not drain frees from the ongoing capture.
            raw_ptr = torch.npu.caching_allocator_alloc(256, stream=allocation_stream)
            self.addCleanup(torch.npu.caching_allocator_delete, raw_ptr)
            replacement = torch.full((64,), 3, device="npu")
            capture_stream.wait_stream(auxiliary_stream)
            g.capture_end()

        self.assertNotEqual(temporary_ptr, replacement.data_ptr())
        g.replay()
        torch.npu.synchronize()
        self.assertTrue(torch.equal(output, torch.full_like(output, 2)))
        g.reset()

    def test_graph_allocator_free_after_auxiliary_capture_invalidation(self):
        torch.npu.empty_cache()
        g = torch.npu.NPUGraph()
        pool = torch.npu.graph_pool_handle()
        capture_stream = torch.npu.Stream()
        auxiliary_stream = torch.npu.Stream()

        torch.npu.synchronize()
        with torch.npu.stream(capture_stream):
            g.capture_begin(pool=pool)
            root = torch.ones((), device="npu")
            auxiliary_stream.wait_stream(capture_stream)
            with torch.npu.stream(auxiliary_stream):
                temporary = root + 1
                self.assertEqual(_live_blocks(pool), 2)
                with self.assertRaises(RuntimeError):
                    temporary.item()
                # Destruction on an invalidated captured stream must not throw.
                del temporary
                self.assertEqual(_live_blocks(pool), 1)
            with self.assertRaises(RuntimeError):
                capture_stream.synchronize()
            with self.assertRaises(RuntimeError):
                g.capture_end()
        del root
        self.assertEqual(_live_blocks(pool), 0)
        g.reset()

        # Invalidated capture metadata must not poison the next capture.
        recovery = torch.npu.NPUGraph()
        with torch.npu.graph(recovery, stream=capture_stream):
            recovered = torch.ones(1, device="npu") + 1
        recovery.replay()
        torch.npu.synchronize()
        self.assertTrue(torch.equal(recovered, torch.full_like(recovered, 2)))
        recovery.reset()


class TestACLGraphConditionalCaptureTracker(unittest.TestCase):
    """Conditional capture scope validation and primary-stream block reuse tests.

    Mirrors pytorch/pytorch#176657 and pytorch/pytorch#192098, plus an NPU
    profiler memory regression guard for destroyed conditional child streams.
    """

    def setUp(self):
        if not torch.npu.is_available():
            self.skipTest("requires npu")
        torch.npu.set_device(0)
        if not _conditional_capture_supported():
            self.skipTest("requires driver and firmware with conditional model capture support")

    def _allocate_graph_temporary(self, state, value):
        temporary = torch.empty(_LARGE_BUFFER // 4, device="npu")
        temporary.fill_(value)
        state.add_(temporary[0])
        return temporary.data_ptr()

    def _replay_conditional_graph(self, graph, pred, state, value, expected):
        state.zero_()
        pred.fill_(value)
        graph.replay()
        torch.npu.synchronize()
        self.assertEqual(state.item(), expected)

    def test_npu_graph_conditional_allows_nested_body_free_in_ancestor(self):
        torch.npu.empty_cache()
        pred = torch.ones((), device="npu", dtype=torch.bool)
        inner_pred = torch.ones((), device="npu", dtype=torch.bool)
        state = torch.zeros(64, device="npu")
        g = torch.npu.NPUGraph()
        pool = torch.npu.graph_pool_handle()
        stream = torch.npu.Stream()

        torch.npu.synchronize()
        with torch.npu.stream(stream):
            g.capture_begin(pool=pool)
            g.begin_capture_to_if_node(pred)
            g.begin_capture_to_if_node(inner_pred)
            freed_in_parent = torch.ones(64, device="npu")
            freed_in_root = torch.ones(64, device="npu")
            state.add_(freed_in_parent)
            state.add_(freed_in_root)
            g.end_capture_to_conditional_node()
            # Both immediate and more distant ancestors may free child storage.
            self.assertEqual(_live_blocks(pool), 2)
            del freed_in_parent
            self.assertEqual(_live_blocks(pool), 1)
            g.end_capture_to_conditional_node()
            del freed_in_root
            self.assertEqual(_live_blocks(pool), 0)
            output = state + 1
            g.capture_end()

        for outer, inner in itertools.product((False, True), repeat=2):
            pred.fill_(outer)
            inner_pred.fill_(inner)
            state.zero_()
            g.replay()
            torch.npu.synchronize()
            self.assertTrue(
                torch.equal(output, torch.full_like(output, 3 if outer and inner else 1))
            )
        g.reset()

    def test_npu_graph_conditional_rejects_parent_free_in_body(self):
        torch.npu.empty_cache()
        pred = torch.zeros((), device="npu", dtype=torch.bool)
        g = torch.npu.NPUGraph()
        pool = torch.npu.graph_pool_handle()
        stream = torch.npu.Stream()

        with torch.npu.stream(stream):
            g.capture_begin(pool=pool)
            parent = torch.empty(1024 * 1024, device="npu")
            g.begin_capture_to_if_node(pred)
            self.assertEqual(_live_blocks(pool), 1)
            del parent
            self.assertEqual(_live_blocks(pool), 0)
            with self.assertRaisesRegex(
                RuntimeError, "invalid conditional capture scope"
            ):
                g.end_capture_to_conditional_node()
            with self.assertRaisesRegex(
                RuntimeError, "invalid conditional capture scope"
            ):
                g.capture_end()
            with self.assertRaisesRegex(
                RuntimeError, "without a preceding successful capture"
            ):
                g.replay()
        g.reset()
        torch.npu.synchronize()
        torch.npu.empty_cache()
        self.assertEqual(_live_blocks(pool), 0)

        # A new capture on the same stream must also succeed after cleanup.
        recovery = torch.npu.NPUGraph()
        with torch.npu.graph(recovery, stream=stream):
            recovered = torch.ones(1, device="npu") + 1
        recovery.replay()
        torch.npu.synchronize()
        self.assertTrue(torch.equal(recovered, torch.full_like(recovered, 2)))
        recovery.reset()

    def test_npu_graph_conditional_tracks_auxiliary_stream_allocations(self):
        torch.npu.empty_cache()
        pred = torch.ones((), device="npu", dtype=torch.bool)
        g = torch.npu.NPUGraph()
        pool = torch.npu.graph_pool_handle()
        stream = torch.npu.Stream()
        auxiliary_stream = torch.npu.Stream()

        with torch.npu.stream(stream):
            g.capture_begin(pool=pool)
            g.begin_capture_to_if_node(pred)
            child_stream = torch.npu.current_stream()
            auxiliary_stream.wait_stream(child_stream)
            with torch.npu.stream(auxiliary_stream):
                parent_value = torch.ones(64, device="npu")
                sibling_value = torch.ones(64, device="npu")
            child_stream.wait_stream(auxiliary_stream)
            g.end_capture_to_conditional_node()

            output = parent_value + 1
            self.assertEqual(_live_blocks(pool), 3)
            del parent_value
            self.assertEqual(_live_blocks(pool), 2)
            g.begin_capture_to_if_node(pred)
            del sibling_value
            self.assertEqual(_live_blocks(pool), 1)
            with self.assertRaisesRegex(
                RuntimeError, "invalid conditional capture scope"
            ):
                g.end_capture_to_conditional_node()
            with self.assertRaisesRegex(
                RuntimeError, "invalid conditional capture scope"
            ):
                g.capture_end()
        del output
        self.assertEqual(_live_blocks(pool), 0)
        g.reset()

    def test_npu_graph_conditional_reuse_parent_prefix_to_body(self):
        torch.npu.empty_cache()
        pred = torch.ones((), device="npu", dtype=torch.bool)
        state = torch.zeros((), device="npu")
        g = torch.npu.NPUGraph()
        stream = torch.npu.Stream()

        with torch.npu.stream(stream):
            g.capture_begin()
            parent_ptr = self._allocate_graph_temporary(state, 1)

            g.begin_capture_to_if_node(pred)
            child_ptr = self._allocate_graph_temporary(state, 2)
            g.end_capture_to_conditional_node()
            g.capture_end()

        self.assertEqual(parent_ptr, child_ptr)
        self._replay_conditional_graph(g, pred, state, True, 3)
        self._replay_conditional_graph(g, pred, state, False, 1)
        g.reset()

    def test_npu_graph_conditional_reuse_body_to_parent_suffix(self):
        torch.npu.empty_cache()
        pred = torch.ones((), device="npu", dtype=torch.bool)
        state = torch.zeros((), device="npu")
        g = torch.npu.NPUGraph()
        stream = torch.npu.Stream()

        with torch.npu.stream(stream):
            g.capture_begin()
            g.begin_capture_to_if_node(pred)
            child_ptr = self._allocate_graph_temporary(state, 2)
            g.end_capture_to_conditional_node()

            suffix_ptr = self._allocate_graph_temporary(state, 4)
            g.capture_end()

        self.assertEqual(child_ptr, suffix_ptr)
        self._replay_conditional_graph(g, pred, state, True, 6)
        self._replay_conditional_graph(g, pred, state, False, 4)
        g.reset()

    def test_npu_graph_conditional_reuse_body_to_sibling(self):
        torch.npu.empty_cache()
        pred = torch.ones((), device="npu", dtype=torch.bool)
        state = torch.zeros((), device="npu")
        g = torch.npu.NPUGraph()
        stream = torch.npu.Stream()

        with torch.npu.stream(stream):
            g.capture_begin()
            g.begin_capture_to_if_node(pred)
            first_ptr = self._allocate_graph_temporary(state, 1)
            g.end_capture_to_conditional_node()

            false_pred = torch.logical_not(pred)
            g.begin_capture_to_if_node(false_pred)
            second_ptr = self._allocate_graph_temporary(state, 2)
            g.end_capture_to_conditional_node()
            g.capture_end()

        self.assertEqual(first_ptr, second_ptr)
        self._replay_conditional_graph(g, pred, state, True, 1)
        self._replay_conditional_graph(g, pred, state, False, 2)
        g.reset()

    def test_npu_graph_conditional_reuse_across_nested_bodies(self):
        torch.npu.empty_cache()
        pred = torch.ones((), device="npu", dtype=torch.bool)
        state = torch.zeros((), device="npu")
        g = torch.npu.NPUGraph()
        stream = torch.npu.Stream()

        with torch.npu.stream(stream):
            g.capture_begin()
            g.begin_capture_to_if_node(pred)
            outer_prefix_ptr = self._allocate_graph_temporary(state, 1)
            g.begin_capture_to_if_node(pred)
            inner_ptr = self._allocate_graph_temporary(state, 2)
            g.end_capture_to_conditional_node()
            outer_suffix_ptr = self._allocate_graph_temporary(state, 4)
            g.end_capture_to_conditional_node()
            parent_suffix_ptr = self._allocate_graph_temporary(state, 8)
            g.capture_end()

        self.assertEqual(
            len(
                {
                    outer_prefix_ptr,
                    inner_ptr,
                    outer_suffix_ptr,
                    parent_suffix_ptr,
                }
            ),
            1,
        )
        self._replay_conditional_graph(g, pred, state, True, 15)
        self._replay_conditional_graph(g, pred, state, False, 8)
        g.reset()

    def test_npu_graph_conditional_does_not_reuse_live_body_allocation(self):
        torch.npu.empty_cache()
        pred = torch.ones((), device="npu", dtype=torch.bool)
        state = torch.zeros((), device="npu")
        g = torch.npu.NPUGraph()
        stream = torch.npu.Stream()

        with torch.npu.stream(stream):
            g.capture_begin()
            g.begin_capture_to_if_node(pred)
            child = torch.empty(_LARGE_BUFFER // 4, device="npu")
            child.fill_(2)
            child.record_stream(torch.npu.current_stream())
            state.add_(child[0])
            child_ptr = child.data_ptr()
            g.end_capture_to_conditional_node()

            suffix_ptr = self._allocate_graph_temporary(state, 4)
            g.capture_end()

        self.assertNotEqual(child_ptr, suffix_ptr)
        self._replay_conditional_graph(g, pred, state, True, 6)
        self._replay_conditional_graph(g, pred, state, False, 4)
        self.assertEqual(child[0].item(), 2)
        del child
        g.reset()

    def test_npu_graph_conditional_uses_parent_dependency_reuse_stream(self):
        torch.npu.empty_cache()
        pred = torch.ones((), device="npu", dtype=torch.bool)
        root_state = torch.zeros((), device="npu")
        child_state = torch.zeros((), device="npu")
        g = torch.npu.NPUGraph()
        root_stream = torch.npu.Stream()
        dependency_stream = torch.npu.Stream()

        with torch.npu.stream(root_stream):
            g.capture_begin()
            dependency_stream.wait_stream(root_stream)
            root_ptr = self._allocate_graph_temporary(root_state, 1)
            with torch.npu.stream(dependency_stream):
                g.begin_capture_to_if_node(pred)
                child_ptr = self._allocate_graph_temporary(child_state, 2)
                g.end_capture_to_conditional_node()
            root_stream.wait_stream(dependency_stream)
            g.capture_end()

        self.assertNotEqual(root_ptr, child_ptr)
        for pred_value, expected_child in ((True, 2), (False, 0)):
            child_state.zero_()
            self._replay_conditional_graph(g, pred, root_state, pred_value, 1)
            self.assertEqual(child_state.item(), expected_child)
        g.reset()

    def test_npu_graph_conditional_keeps_auxiliary_reuse_stream_separate(self):
        torch.npu.empty_cache()
        pred = torch.ones((), device="npu", dtype=torch.bool)
        primary_state = torch.zeros((), device="npu")
        auxiliary_state = torch.zeros((), device="npu")
        g = torch.npu.NPUGraph()
        root_stream = torch.npu.Stream()
        auxiliary_stream = torch.npu.Stream()

        with torch.npu.stream(root_stream):
            g.capture_begin()
            g.begin_capture_to_if_node(pred)
            child_stream = torch.npu.current_stream()
            primary_ptr = self._allocate_graph_temporary(primary_state, 1)
            auxiliary_stream.wait_stream(child_stream)
            with torch.npu.stream(auxiliary_stream):
                temporary = torch.empty(_LARGE_BUFFER // 4, device="npu")
                temporary.fill_(2)
                auxiliary_state.add_(temporary[0])
                auxiliary_ptr = temporary.data_ptr()
            child_stream.wait_stream(auxiliary_stream)
            primary_state.add_(temporary[0])
            temporary.record_stream(child_stream)
            del temporary
            # The auxiliary stream has not waited for the primary's use.
            with torch.npu.stream(auxiliary_stream):
                next_auxiliary_ptr = self._allocate_graph_temporary(auxiliary_state, 4)
            child_stream.wait_stream(auxiliary_stream)
            g.end_capture_to_conditional_node()
            g.capture_end()

        self.assertNotEqual(primary_ptr, auxiliary_ptr)
        self.assertNotEqual(auxiliary_ptr, next_auxiliary_ptr)
        primary_state.zero_()
        auxiliary_state.zero_()
        g.replay()
        torch.npu.synchronize()
        self.assertEqual(primary_state.item(), 3)
        self.assertEqual(auxiliary_state.item(), 6)
        g.reset()

    def test_npu_graph_conditional_profiler_memory_no_dead_stream_id(self):
        torch.npu.empty_cache()
        side = torch.npu.Stream()
        x = torch.ones(1024, device="npu")
        pred = torch.ones((), device="npu", dtype=torch.bool)
        out = torch.zeros_like(x)

        with tempfile.TemporaryDirectory() as tmpdir:
            with torch_npu.profiler.profile(
                activities=[
                    torch_npu.profiler.ProfilerActivity.CPU,
                    torch_npu.profiler.ProfilerActivity.NPU,
                ],
                profile_memory=True,
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(tmpdir),
            ):
                g = torch.npu.NPUGraph()
                y = None
                with torch.npu.graph(g, stream=side):
                    g.begin_capture_to_if_node(pred)
                    y = x + 1
                    out.copy_(y)
                    g.end_capture_to_conditional_node()
                g.replay()
                torch.npu.synchronize()
                self.assertTrue(torch.equal(out, torch.full_like(out, 2)))
                del y
                g.reset()
                del g
                gc.collect()
                torch.npu.empty_cache()

            csv_paths = []
            for root_dir, _, files in os.walk(tmpdir):
                for name in files:
                    if name == "memory_record.csv":
                        csv_paths.append(os.path.join(root_dir, name))
            self.assertTrue(csv_paths, "expected memory_record.csv to be generated")

            total_rows = 0
            neg_stream_rows = 0
            for csv_path in csv_paths:
                with open(csv_path, newline="") as f:
                    for row in csv.DictReader(f):
                        total_rows += 1
                        if row.get("Stream Ptr", "").strip() == "-1":
                            neg_stream_rows += 1
            self.assertGreater(total_rows, 0)
            self.assertEqual(
                neg_stream_rows,
                0,
                "conditional body blocks should be filed under the long-lived parent "
                "reuse stream rather than a destroyed child stream",
            )


if __name__ == "__main__":
    unittest.main()
