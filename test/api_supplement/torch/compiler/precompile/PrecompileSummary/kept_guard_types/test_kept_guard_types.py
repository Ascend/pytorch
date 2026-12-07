# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.compiler.precompile.PrecompileSummary.kept_guard_types 接口功能正确性
API 名称：torch.compiler.precompile.PrecompileSummary.kept_guard_types
API 签名：PrecompileSummary.kept_guard_types: dict[str, int]（只读属性）

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 读取时无调用参数 |
| 枚举选项 | 接口无枚举入参 |
| 参数类型 | 属性读取不接收参数 |
| 传参与不传参 | 属性不接受调用参数；覆盖摘要的默认空列表和显式 guard 条目 |
| 等价类/边界值 | 已覆盖：空结果和返回 dict 独立性；同来源不同种类；新 guard 种类；保留/丢弃分类隔离 |
| 正常传参场景 | 已覆盖：按 guard 类型统计提供的不同 slot |
| 异常传参场景 | 未覆盖：没有稳定的异常契约 |
| 混合设备类型 | 不适用：本批为设备无关的图结构、类型或辅助状态语义 |

未覆盖项及原因：
- 图执行方式：本文件直接验证图模式辅助接口，不声明 NPU Inductor codegen 覆盖。
- eager 对照：使用接口定义的结构、状态或确定值；不构造无意义的 CPU/NPU 自比对。
- autograd：本接口场景不计算梯度。
- RNG：本文件使用确定输入，不依赖随机流。
- 图执行方式：本文件验证覆盖报告的数据语义，不代表该 summary 来自本次真实编译产物。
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

from torch.compiler.precompile import PrecompileSummary


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestApi(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name) if self.device_name else None

    def _summary(self, **changes):
        fields = dict(frames=2, resume_functions=1, guarded_codes=2, backend_graphs=3)
        fields.update(changes)
        return PrecompileSummary(**fields)

    def test_empty_summary_has_no_kept_guard_counts(self):
        self.assertEqual(self._summary().kept_guard_types, {})

    def test_multiple_sources_of_one_guard_type_contribute_separate_slots(self):
        summary = self._summary(kept_guards=(("TENSOR_MATCH", "x"), ("TENSOR_MATCH", "y")))
        self.assertEqual(summary.kept_guard_types, {"TENSOR_MATCH": 2})

    def test_same_source_under_different_guard_types_is_counted_separately(self):
        summary = self._summary(kept_guards=(("ID_MATCH", "x"), ("TYPE_MATCH", "x")))
        self.assertEqual(summary.kept_guard_types, {"ID_MATCH": 1, "TYPE_MATCH": 1})

    def test_unknown_guard_type_is_reported_under_its_own_name(self):
        summary = self._summary(kept_guards=(("CUSTOM_GUARD", "x"),))
        self.assertEqual(summary.kept_guard_types, {"CUSTOM_GUARD": 1})

    def test_dropped_slots_do_not_inflate_kept_counts(self):
        summary = self._summary(
            kept_guards=(("TENSOR_MATCH", "x"),),
            dropped_guards=(("TENSOR_MATCH", "y"), ("TYPE_MATCH", "z")),
        )
        self.assertEqual(summary.kept_guard_types, {"TENSOR_MATCH": 1})

    def test_editing_returned_counts_does_not_change_the_summary(self):
        summary = self._summary(kept_guards=(("TENSOR_MATCH", "x"),))
        counts = summary.kept_guard_types
        counts["TENSOR_MATCH"] = 99
        self.assertEqual(summary.kept_guard_types, {"TENSOR_MATCH": 1})


if __name__ == "__main__":
    run_tests()
