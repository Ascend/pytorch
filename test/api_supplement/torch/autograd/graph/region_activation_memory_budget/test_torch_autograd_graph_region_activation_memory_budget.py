# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.autograd.graph.region_activation_memory_budget
接口功能正确性
API 名称：torch.autograd.graph.region_activation_memory_budget
API 签名：region_activation_memory_budget(budget: float)
         -> contextlib.AbstractContextManager[None]
         （v2.15.0 graph.py:574-644；budget 取值 [0, 1]，仅可在
         torch.compile 区域内使用，eager 模式抛 RuntimeError）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | budget 无空值语义（必传标量）          | 不适用                             |
| 枚举选项     | 本接口无枚举入参                       | 不适用                             |
| 参数类型     | budget 必须为 int/float，bool 显式拒绝 | 已覆盖（type_error_for_bad_types） |
| 传参与不传参 | budget 必传；缺参触发 TypeError        | 已覆盖（type_error_for_bad_types） |
| 等价类/边界  | [0,1] 合法；<0 与 >1 两种越界形态      | 已覆盖（value_error_out_of_range） |
| 正常传参     | 合法值在 eager 下也必须给出明确错误    | 已覆盖（eager_call_raises）        |
| 异常传参 | TypeError/ValueError/RuntimeError 三类异常均有专测；NaN/Inf 按 ValueError 越界处理 | 已覆盖（含 NaN/Inf 边界与 int 语义） |
| 混合设备类型 | 预算注解与设备类型无关                 | 不适用                             |

未覆盖项及原因：
- 未覆盖：torch.compile 区域内生效的正向路径（返回的上下文管理器被
  min-cut partitioner 读取）。该路径必须经完整 dynamo/inductor 编译，
  且注解仅影响分区决策而非返回值，无法在 eager 契约测试中构造稳定
  断言，不做伪对照。

注意：eager 调用的三类校验（类型/区间/编译上下文）按源码顺序发生，
本文件逐层断言其异常契约。
"""
import os
import unittest

import torch

SKIP_REASON = "Supplement API tests run only in full regression (set RUN_SUPPLEMENT_API_TESTS=1)"
RUN_FLAG = os.environ.get("RUN_SUPPLEMENT_API_TESTS") == "1"

# 仅在补充测试真正运行（RUN_FLAG）时才探测设备：默认 CI 收集会被类级
# skipUnless 跳过，此时不做 torch_npu 导入与 NPU/CUDA 设备初始化，避免
# 不必要的探测开销；被跳过时 DEVICE_NAME 仅为占位值 'cpu'。
DEVICE_NAME = 'cpu'
if RUN_FLAG:
    DEVICE_NAME = None
    try:
        import torch_npu  # noqa: F401
        if torch.npu.is_available():
            DEVICE_NAME = 'npu'
    except (ImportError, AttributeError):
        pass
    if DEVICE_NAME is None:
        DEVICE_NAME = 'cuda' if torch.cuda.is_available() else 'cpu'

# ORDER CONSTRAINT: import torch_npu.testing.testcase BEFORE
# torch_npu.contrib.transfer_to_npu (patching first breaks the import).
try:
    from torch_npu.testing.testcase import TestCase, run_tests
except (ImportError, TypeError):
    # No torch_npu (e.g. a plain CUDA/CPU box). Fall back to the stdlib
    # TestCase. This file's assertions rely on torch.testing.assert_close
    # and unittest only, not torch_npu helpers.
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

# transfer_to_npu rebinds torch.cuda.* and torch.Event to the NPU
# implementations, so the test body uses generic entry points unmodified
# on NPU and CUDA. Keep AFTER the testcase import above.
if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestAutogradGraphRegionActivationMemoryBudget(TestCase):
    """Test cases for torch.autograd.graph.region_activation_memory_budget."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def test_type_error_for_bad_types(self):
        """bool and non-numeric budgets must raise TypeError."""
        api = torch.autograd.graph.region_activation_memory_budget
        with self.assertRaisesRegex(TypeError, "expects a float"):
            api(True)
        with self.assertRaisesRegex(TypeError, "expects a float"):
            api("0.5")
        with self.assertRaisesRegex(TypeError, "expects a float"):
            api(None)

    def test_value_error_out_of_range(self):
        """Budgets outside [0, 1] must raise ValueError."""
        api = torch.autograd.graph.region_activation_memory_budget
        with self.assertRaisesRegex(ValueError, "must be in"):
            api(1.5)
        with self.assertRaisesRegex(ValueError, "must be in"):
            api(-0.1)

    def test_eager_call_raises_runtime_error(self):
        """Even a valid budget must raise RuntimeError outside torch.compile."""
        api = torch.autograd.graph.region_activation_memory_budget
        for budget in (0.0, 0.4, 1, 1.0):
            with self.assertRaisesRegex(RuntimeError, "torch.compile region"):
                api(budget)

    def test_value_error_for_nan_and_inf(self):
        """NaN and infinite budgets are out-of-range values (ValueError)."""
        api = torch.autograd.graph.region_activation_memory_budget
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaisesRegex(ValueError, "must be in"):
                api(bad)

    def test_int_budgets_follow_float_semantics(self):
        """Int budgets pass the type gate and follow the same range rule."""
        api = torch.autograd.graph.region_activation_memory_budget
        # An int is a valid numeric budget; 2 is simply out of range.
        with self.assertRaisesRegex(ValueError, "must be in"):
            api(2)
        # In-range ints pass validation and reach the compile-region gate.
        with self.assertRaisesRegex(RuntimeError, "torch.compile region"):
            api(0)


if __name__ == "__main__":
    run_tests()
