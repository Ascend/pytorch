# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.compiler.precompile.PrecompileSummary.complete 接口功能正确性
API 名称：torch.compiler.precompile.PrecompileSummary.complete
API 签名：PrecompileSummary.complete: bool（只读属性）

覆盖维度表：
| 覆盖维度 | 覆盖情况 |
| --- | --- |
| 空/非空 | 读取时无调用参数 |
| 枚举选项 | 接口无枚举入参 |
| 参数类型 | 属性读取不接收参数 |
| 传参与不传参 | complete 为只读属性，无调用参数 |
| 等价类/边界值 | 已覆盖：零编译和 guard 泛化风险不影响覆盖完成语义；最小非零计数 |
| 正常传参场景 | 已覆盖：覆盖完成判定与所有缺口字段 |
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

    def test_bypassed_marks_summary_incomplete(self):
        self.assertFalse(self._summary(bypassed=("forward",)).complete)

    def test_truncated_marks_summary_incomplete(self):
        self.assertFalse(self._summary(truncated=("forward (model.py:7)",)).complete)

    def test_uncovered_frames_marks_summary_incomplete(self):
        self.assertFalse(self._summary(uncovered_frames=("forward",)).complete)

    def test_capture_errors_marks_summary_incomplete(self):
        self.assertFalse(self._summary(capture_errors=("RuntimeError: error",)).complete)

    def test_zero_guarded_codes_is_incomplete(self):
        self.assertFalse(self._summary(guarded_codes=0).complete)

    def test_zero_backend_graphs_is_incomplete(self):
        self.assertFalse(self._summary(backend_graphs=0).complete)

    def test_guard_generalization_findings_do_not_change_coverage_completeness(self):
        value = self._summary(dropped_guards=(("ID_MATCH", "model"),),
                              risky_dropped_guards=(("ID_MATCH", "model"),), wont_generalize=("count",),
                              policy_dropped_guards=(("TYPE_MATCH", "other"),))
        self.assertTrue(value.complete)

    def test_minimum_nonzero_compilation_counts_are_complete(self):
        self.assertTrue(self._summary(frames=1, resume_functions=0, guarded_codes=1, backend_graphs=1).complete)




if __name__ == "__main__":
    run_tests()
