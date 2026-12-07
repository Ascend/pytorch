# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.compiler.keep_tensor_guards_unsafe 接口功能正确性
API 名称：torch.compiler.keep_tensor_guards_unsafe
API 签名：keep_tensor_guards_unsafe(guard_entries, keep_parameters=False)

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 已覆盖：空 guard 列表 |
| 枚举选项 | 不适用：无枚举配置；离散分支见参数与边界场景 |
| 参数类型 | 已覆盖：guard 列表和迭代器、局部和全局来源、Tensor 与 Parameter |
| 传参与不传参 | 省略 keep_parameters、显式 False 和 True |
| 等价类/边界值 | 已覆盖：空序列、混合 guard 类型、参数保留策略和一次性输入的顺序 |
| 正常传参场景 | 已覆盖：真实 GuardFilterEntry 分类及实际 Inductor guard_filter_fn 接入 |
| 异常传参场景 | 未覆盖：这些策略函数没有独立异常参数契约 |
| 混合设备类型 | 未覆盖：同设备输入；本 API 不迁移设备 |

未覆盖项及原因：
- 图执行方式：torch.compile + Inductor，fullgraph=True；设备使用运行环境所配置的实现。
- eager 对照：同设备同输入，包含两组不同输入；真实编译回调记录实际保留的 guard 类别。
- autograd：未覆盖 backward；本文件验证 guard 策略前向集成。
- RNG：使用确定输入。
- 参数类型：按 unsafe 接口契约保持模型和全局状态不变；未把删除 guard 当成通用正确性保证。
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

import torch._dynamo
from torch._dynamo.source import GlobalSource, LocalSource
from torch._dynamo.types import GuardFilterEntry
from torch._guards import Guard


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    @staticmethod
    def _entry(source, guard_type, value):
        return GuardFilterEntry(
            name=source.name, has_value=True, value=value, guard_type=guard_type,
            derived_guard_types=(), is_global=isinstance(source, GlobalSource),
            orig_guard=Guard(source, lambda builder, guard: None),
        )

    def test_empty_guard_sequence_returns_no_decisions(self):
        self.assertEqual(torch.compiler.keep_tensor_guards_unsafe([]), [])

    def test_tensor_guards_are_kept_for_local_and_global_tensors(self):
        value = torch.empty(2, 3, device="meta")
        entries = [self._entry(source, "TENSOR_MATCH", value)
                   for source in (LocalSource("x"), GlobalSource("state"))]
        self.assertEqual(torch.compiler.keep_tensor_guards_unsafe(entries), [True, True])

    def test_parameter_guard_is_dropped_unless_requested(self):
        entry = self._entry(LocalSource("weight"), "TENSOR_MATCH", torch.nn.Parameter(torch.empty(1, device="meta")))
        keep = torch.compiler.keep_tensor_guards_unsafe
        self.assertEqual(keep([entry]), [False])
        self.assertEqual(keep([entry], keep_parameters=False), [False])

    def test_keep_parameters_retains_only_tensor_match_guards(self):
        parameter = torch.nn.Parameter(torch.empty(1, device="meta"))
        source = LocalSource("weight")
        entries = [self._entry(source, kind, parameter) for kind in ("TYPE_MATCH", "TENSOR_MATCH")]
        self.assertEqual(torch.compiler.keep_tensor_guards_unsafe(entries, keep_parameters=True), [False, True])

    def test_guard_iterator_yields_one_decision_per_entry_in_input_order(self):
        source = LocalSource("value")
        tensor = torch.empty(1, device="meta")
        kinds = ("SHAPE_ENV", "TENSOR_MATCH", "EQUALS_MATCH", "TENSOR_MATCH", "GLOBAL_STATE")
        entries = (self._entry(source, kind, tensor) for kind in kinds)
        self.assertEqual(torch.compiler.keep_tensor_guards_unsafe(entries), [False, True, False, True, False])

    def test_inductor_uses_filter_for_module_tensor_guards(self):
        self.assertIsNotNone(self.device)
        torch._dynamo.reset()
        self.addCleanup(torch._dynamo.reset)
        observed = []

        def filtering(entries):
            flags = torch.compiler.keep_tensor_guards_unsafe(entries)
            observed.extend(entry.guard_type for entry, keep in zip(entries, flags) if keep)
            return flags

        model = torch.nn.Sequential(torch.nn.Linear(3, 2, device=self.device), torch.nn.ReLU())
        compiled = torch.compile(model, backend="inductor", fullgraph=True, options={"guard_filter_fn": filtering})
        values = torch.arange(6, device=self.device, dtype=torch.float32).reshape(2, 3)
        for current in (values, values + 1):
            torch.testing.assert_close(compiled(current), model(current))
        self.assertIn("TENSOR_MATCH", observed)


if __name__ == "__main__":
    run_tests()
