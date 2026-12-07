# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.passes.graph_transform_observer.GraphTransformObserver 接口功能正确性
API 名称：torch.fx.passes.graph_transform_observer.GraphTransformObserver
API 签名：GraphTransformObserver(gm, passname, subsystem=None, log_url=None)

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | subsystem 取 None、空字符串或名称；log_url 取 None、空路径或目录 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | GraphModule、pass 名字、字符串路径、bisector 决策回调和 DOT 文件 |
| 传参与不传参 | 默认子系统；显式名称、日志目录及全局配置 |
| 等价类/边界值 | 异常退出后移除钩子；输入、输出 DOT 文件分别包含被替换和新建节点 |
| 正常传参场景 | 节点替换来源、按名称或子系统停用、日志目录选择 |
| 异常传参场景 | 上下文内异常传播及清理；未对无约定的错误参数作断言 |
| 混合设备类型 | 不适用：本文件为设备无关的图结构、类型或辅助状态语义 |

未覆盖项及原因：
- 图执行方式：本文件直接验证图模式辅助接口，不声明 NPU Inductor codegen 覆盖。
- eager 对照：使用接口定义的结构、状态或确定值；不构造无意义的 CPU/NPU 自比对。
- autograd：本接口场景不计算梯度。
- RNG：本文件使用确定输入，不依赖随机流。
"""
import os
import unittest

import torch

RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"
SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
DEVICE_NAME = None
if RUN_FLAG:
    try:
        import torch_npu  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name != "torch_npu":
            raise
    else:
        if torch.npu.is_available():
            DEVICE_NAME = "npu"
    if DEVICE_NAME is None and torch.cuda.is_available():
        DEVICE_NAME = "cuda"

if DEVICE_NAME == "npu":
    from torch_npu.testing.testcase import TestCase, run_tests
else:
    from unittest import TestCase

    def run_tests():
        unittest.main()

import operator
from torch._inductor import config
from torch.fx.passes.graph_transform_observer import GraphTransformObserver
from torch.fx.traceback import NodeSourceAction


from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from contextlib import contextmanager


@contextmanager
def chdir(path):
    original = os.getcwd()
    try:
        os.chdir(path)
        yield
    finally:
        os.chdir(original)


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def _fixture(self):
        module = torch.fx.symbolic_trace(lambda value: -value)
        source = next(node for node in module.graph.nodes if node.op == "placeholder")
        old = next(node for node in module.graph.nodes if node.op == "call_function")
        return module, source, old

    def _observer(self, name="rewrite", **options):
        module, source, old = self._fixture()
        return GraphTransformObserver(module, name, **options), source, old

    def _replace(self, graph, source, old):
        with graph.inserting_before(old):
            new = graph.call_function(operator.abs, (source,))
        old.replace_all_uses_with(new)
        graph.erase_node(old)
        return new

    def _track_provenance(self, enabled=True):
        return config.patch({"trace.provenance_tracking_level": int(enabled),
                             "trace.provenance_tracking_to_timeline": False,
                             "trace.log_url_for_graph_xform": None, "disabled_passes": ""})

    def test_replacement_records_its_originating_node_and_pass(self):
        with self._track_provenance():
            observer, source, old = self._observer()
            with observer:
                new = self._replace(observer.gm.graph, source, old)
        self.assertEqual(observer.created_nodes, {new.name})
        self.assertEqual(observer.erased_nodes, {old.name})
        origin, = (item for item in new.meta["from_node"] if item.name == old.name)
        self.assertEqual(origin.pass_name, "rewrite")
        self.assertIn(NodeSourceAction.REPLACE, origin.action)

    def _add_unobserved_node(self, observer, source, before):
        with observer.gm.graph.inserting_before(before):
            extra = observer.gm.graph.call_function(operator.pos, (source,))
        self.assertNotIn(extra.name, observer.created_nodes)

    def test_normal_exit_removes_graph_hooks(self):
        with self._track_provenance():
            observer, source, old = self._observer()
            with observer:
                with observer.gm.graph.inserting_before(old):
                    seen = observer.gm.graph.call_function(operator.abs, (source,))
            self.assertIn(seen.name, observer.created_nodes)
            self._add_unobserved_node(observer, source, old)

    def test_exception_exit_removes_graph_hooks(self):
        with self._track_provenance():
            observer, source, old = self._observer()
            with self.assertRaisesRegex(RuntimeError, "stop"):
                with observer:
                    with observer.gm.graph.inserting_before(old):
                        seen = observer.gm.graph.call_function(operator.abs, (source,))
                    self.assertIn(seen.name, observer.created_nodes)
                    raise RuntimeError("stop")
            self._add_unobserved_node(observer, source, old)

    def test_default_subsystem_bypasses_bisection(self):
        from torch._inductor.compiler_bisector import CompilerBisector

        with self._track_provenance(False), patch.object(CompilerBisector, "disable_subsystem", return_value=True) as check:
            observer, _, _ = self._observer()
            self.assertEqual(observer.apply_gm_pass(lambda gm: gm(-3)), 3)
            check.assert_not_called()

    def test_named_subsystem_runs_when_enabled(self):
        from torch._inductor.compiler_bisector import CompilerBisector

        with self._track_provenance(False), patch.object(CompilerBisector, "disable_subsystem", return_value=False) as check:
            observer, _, _ = self._observer(subsystem="lowering")
            self.assertEqual(observer.apply_gm_pass(lambda gm: gm(-3)), 3)
            backend, subsystem, pass_name = check.call_args.args
            self.assertEqual((backend, subsystem, pass_name()), ("inductor", "lowering", "rewrite"))

    def test_bisection_can_disable_an_empty_or_named_subsystem(self):
        from torch._inductor.compiler_bisector import CompilerBisector

        for subsystem in ("", "lowering"):
            with self.subTest(subsystem=subsystem), self._track_provenance(False):
                observer, _, _ = self._observer(subsystem=subsystem)
                with patch.object(CompilerBisector, "disable_subsystem", return_value=True):
                    self.assertIsNone(observer.apply_gm_pass(lambda gm: self.fail("disabled callback ran")))

    def _check_dot_output(self, mode):
        import pydot

        counter = "_GraphTransformObserver__pass_count"
        reset_counter = patch.object(GraphTransformObserver, counter, GraphTransformObserver.get_current_pass_count())
        with TemporaryDirectory() as directory, reset_counter:
            root = Path(directory)
            fallback, explicit = root / "default", root / "explicit"
            fallback.mkdir()
            explicit.mkdir()
            supplied = {"default": None, "explicit": str(explicit), "cwd": ""}[mode]
            expected = {"default": fallback, "explicit": explicit, "cwd": root}[mode]
            with chdir(root), config.patch({"trace.log_url_for_graph_xform": str(fallback)}):
                observer, source, old = self._observer(log_url=supplied)
                with observer:
                    new = self._replace(observer.gm.graph, source, old)
            for stage, node in (("input", old), ("output", new)):
                path, = expected.glob(f"*_{stage}_graph.dot")
                diagram, = pydot.graph_from_dot_file(str(path))
                visible_nodes = {item.get_name().strip('"') for item in diagram.get_nodes()}
                self.assertIn(node.name, visible_nodes)

    def test_missing_log_url_uses_configured_directory(self):
        self._check_dot_output("default")

    def test_explicit_log_directory_overrides_configuration(self):
        self._check_dot_output("explicit")

    def test_empty_log_directory_writes_in_current_directory(self):
        self._check_dot_output("cwd")

    def test_disabled_pass_name_prevents_execution(self):
        with self._track_provenance(False), config.patch({"disabled_passes": "MY_PASS"}):
            observer, _, _ = self._observer("my_pass")
            result = observer.apply_graph_pass(lambda graph: self.fail("disabled callback ran"))
            self.assertIsNone(result)


if __name__ == "__main__":
    run_tests()
