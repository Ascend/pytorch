# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.fx.traceback.annotate 接口功能正确性
API 名称：torch.fx.traceback.annotate
API 签名：annotate(annotation_dict) -> collections.abc.Iterator[None]

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 空字典沿用外层注解；非空字典添加或覆盖键；None 触发 TypeError |
| 枚举选项 | 不适用：annotation_dict 无枚举选项 |
| 参数类型 | annotation_dict 接收字符串键字典，用例中的值包含字符串与整数 |
| 传参与不传参 | annotation_dict 为必填参数 |
| 等价类/边界值 | 嵌套时覆盖同名键、退出时恢复；输入字典与上下文元数据独立 |
| 正常传参场景 | 严格导出后，作用域内的 sin 节点携带注解，退出后的 cos 节点没有该键 |
| 异常传参场景 | 非法注解映射触发 TypeError；用户代码抛错另测退出后注解恢复 |
| 混合设备类型 | 不适用：接口接收注解字典 |

未覆盖项及原因：
- 图执行方式：torch.export.export(strict=True) 捕获真实 ATen 图；未覆盖 Inductor codegen。
- eager 对照：同设备、同输入，两组不同输入验证 export 模块结果。
- autograd：未覆盖梯度累加注解；该接口文档排除该场景。
- RNG：使用确定输入，无随机流。
- 参数类型：非严格 export 路径不保留本版本 custom 元数据，本文件只验证严格 PT2 路径。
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

import copy
from torch.fx import traceback as fx_traceback


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def test_nested_annotation_temporarily_overrides_a_matching_key(self):
        with fx_traceback.preserve_node_meta():
            with fx_traceback.annotate({"tag": "outer", "stage": 7}):
                with fx_traceback.annotate({"tag": "inner"}):
                    self.assertEqual(fx_traceback.get_current_meta()["custom"], {"tag": "inner", "stage": 7})
                self.assertEqual(fx_traceback.get_current_meta()["custom"], {"tag": "outer", "stage": 7})

    def test_exception_restores_the_previous_annotation(self):
        with fx_traceback.preserve_node_meta():
            original = copy.deepcopy(fx_traceback.get_current_meta())
            with self.assertRaisesRegex(RuntimeError, "body"):
                with fx_traceback.annotate({"tag": "temporary"}):
                    raise RuntimeError("body")
            self.assertEqual(fx_traceback.get_current_meta(), original)

    def test_exported_annotation_only_covers_operations_inside_its_scope(self):
        self.assertIsNotNone(self.device)
        self.addCleanup(torch._dynamo.reset)

        class Annotated(torch.nn.Module):
            def forward(self, value):
                with fx_traceback.annotate({"ut_scope": "inner"}):
                    inner = value.sin()
                return inner.cos()

        model = Annotated()
        value = torch.arange(6, dtype=torch.float32, device=self.device)
        program = torch.export.export(model, (value,), strict=True)
        calls = {node.target: node for node in program.graph_module.graph.nodes if node.op == "call_function"}
        self.assertEqual(calls[torch.ops.aten.sin.default].meta["custom"]["ut_scope"], "inner")
        self.assertNotIn("ut_scope", calls[torch.ops.aten.cos.default].meta.get("custom", {}))
        for current in (value, value + 0.4):
            torch.testing.assert_close(program.module()(current), model(current))

    def test_empty_annotation_preserves_existing_custom_metadata(self):
        from torch.fx import traceback as fx_traceback
        with fx_traceback.preserve_node_meta():
            with fx_traceback.annotate({"stage": "outer"}):
                with fx_traceback.annotate({}):
                    self.assertEqual(fx_traceback.get_current_meta()["custom"], {"stage": "outer"})
                self.assertEqual(fx_traceback.get_current_meta()["custom"], {"stage": "outer"})

    def test_annotation_mapping_is_not_modified_by_context_updates(self):
        from torch.fx import traceback as fx_traceback
        annotation = {"stage": "original"}
        with fx_traceback.preserve_node_meta():
            with fx_traceback.annotate(annotation):
                fx_traceback.get_current_meta()["custom"]["stage"] = "changed"
        self.assertEqual(annotation, {"stage": "original"})

    def test_invalid_annotation_mapping_restores_context_on_entry_failure(self):
        import copy
        from torch.fx import traceback as fx_traceback
        with fx_traceback.preserve_node_meta():
            before = copy.deepcopy(fx_traceback.get_current_meta())
            with self.assertRaises(TypeError):
                with fx_traceback.annotate(None):
                    self.fail("invalid annotation mapping")
            self.assertEqual(fx_traceback.get_current_meta(), before)


if __name__ == "__main__":
    run_tests()
