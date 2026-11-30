# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.onnx.verification.VerificationInfo.asdict 接口功能正确性
API 名称：torch.onnx.verification.VerificationInfo.asdict
API 签名：asdict(self) -> dict[str, Any]
         （VerificationInfo 为 @dataclasses.dataclass，源码
         torch/onnx/_internal/exporter/_verification.py:26-120；
         torch/onnx/verification.py:11 将其归属为 torch.onnx.verification）。
         asdict 将直方图张量转 list、dtype 转 str 后按 7 个固定键返回。

覆盖维度表：
| 覆盖维度     | 说明                                        | 覆盖情况                                        |
|--------------|---------------------------------------------|-------------------------------------------------|
| 空/非空      | 返回非空 dict，键集恰为 7 个固定键          | 已覆盖（returns_fixed_key_set）                 |
| 枚举选项     | 无枚举入参；dtype 以字符串枚举形式呈现      | 已覆盖（dtype_fields_are_strings）              |
| 参数类型     | 无显式入参；各值类型为 str/float/list       | 已覆盖（returns_fixed_key_set、                 |
|              |                                             | values_are_plain_python_types）                 |
| 传参与不传参 | 仅默认无参调用形态                          | 已覆盖（各用例）                                |
| 等价类/边界  | 零差异 / 已知非零差异 / 不同 dtype 三等价类| 已覆盖（identical_tensors_report_zero_diff、    |
|              |                                             | known_difference_is_reported、dtype_fields_...）|
| 正常传参     | diff 数值与直方图计数均可由输入张量推算     | 已覆盖（identical_tensors_report_zero_diff、    |
|              |                                             | known_difference_is_reported）                  |
| 异常传参     | 传入多余位置参数必须触发 TypeError          | 已覆盖（call_with_extra_positional_arg_raises） |
| 混合设备类型 | 输入张量建在 self.device 上；asdict 结果    | 已覆盖（device_tensors_are_comparable）         |
|              | 与设备无关（源码内部先 .detach().cpu()）    |                                                 |

未覆盖项及原因：
- 未覆盖：直方图分桶边界（bins=[0.0,1e-6,...,1e6]）与各桶计数的逐一
  校验。bins 常量属于 _compare_tensors 的实现细节而非 asdict 契约，
  asdict 只负责把 counts/edges 张量转为 list，此处仅断言结构一致。
- 未覆盖：复数张量经 view_as_real 的对比路径，属于 from_tensors 契约。

注意：本接口为纯 torch 契约，不依赖任何第三方包；输入张量按规则创建
     在 self.device 上（源码内部统一搬到 CPU 后再比较）。
"""
import os
import unittest

import torch
from torch.onnx.verification import VerificationInfo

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
    # TestCase. This file does not compare floating point tensors, so the
    # fallback is safe here.
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)

# transfer_to_npu rebinds torch.cuda.* and torch.Event to the NPU
# implementations, so the test body uses generic entry points unmodified
# on NPU and CUDA. Keep AFTER the testcase import above.
if DEVICE_NAME == 'npu':
    import torch_npu.contrib.transfer_to_npu  # noqa: F401


EXPECTED_KEYS = {
    "name",
    "max_abs_diff",
    "max_rel_diff",
    "abs_diff_hist",
    "rel_diff_hist",
    "expected_dtype",
    "actual_dtype",
}


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class TestVerificationInfoAsdict(TestCase):
    """Test cases for torch.onnx.verification.VerificationInfo.asdict."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _info_from(self, expected, actual, name="value"):
        expected = expected.to(self.device)
        actual = actual.to(self.device)
        return VerificationInfo.from_tensors(name, expected, actual)

    def test_returns_fixed_key_set(self):
        """asdict() returns exactly the seven documented keys."""
        info = self._info_from(torch.ones(2, 3), torch.ones(2, 3), "out")
        result = info.asdict()
        self.assertIsInstance(result, dict)
        self.assertEqual(set(result.keys()), EXPECTED_KEYS)
        self.assertEqual(result["name"], "out")

    def test_values_are_plain_python_types(self):
        """asdict() serializes tensors to lists and dtypes to str."""
        info = self._info_from(torch.ones(4), torch.zeros(4), "out")
        result = info.asdict()
        self.assertIsInstance(result["max_abs_diff"], float)
        self.assertIsInstance(result["max_rel_diff"], float)
        self.assertIsInstance(result["abs_diff_hist"], list)
        self.assertIsInstance(result["rel_diff_hist"], list)
        counts, edges = result["abs_diff_hist"]
        self.assertIsInstance(counts, list)
        self.assertIsInstance(edges, list)
        self.assertEqual(len(counts), len(edges) - 1)
        for count in counts:
            self.assertNotIsInstance(count, torch.Tensor)

    def test_identical_tensors_report_zero_diff(self):
        """Equal tensors: max_abs_diff and max_rel_diff are exactly 0.0."""
        t = torch.randn(3, 4)
        info = self._info_from(t, t, "same")
        result = info.asdict()
        self.assertEqual(result["max_abs_diff"], 0.0)
        self.assertEqual(result["max_rel_diff"], 0.0)
        counts, _ = result["abs_diff_hist"]
        # Every element falls into the first bin: total count == numel.
        self.assertEqual(sum(counts), t.numel())

    def test_known_difference_is_reported(self):
        """expected=[1], actual=[3]: abs diff 2.0, rel diff 2/(1+1e-7)."""
        info = self._info_from(
            torch.tensor([1.0]), torch.tensor([3.0]), "diff"
        )
        result = info.asdict()
        torch.testing.assert_close(
            torch.tensor(result["max_abs_diff"]), torch.tensor(2.0)
        )
        # rel_diff = |1-3| / (|1| + 1e-7)
        expected_rel = 2.0 / (1.0 + 1e-7)
        torch.testing.assert_close(
            torch.tensor(result["max_rel_diff"]), torch.tensor(expected_rel)
        )
        counts, _ = result["abs_diff_hist"]
        self.assertEqual(sum(counts), 1)

    def test_dtype_fields_are_strings(self):
        """dtype fields are the str() of the actual torch dtypes."""
        info = self._info_from(
            torch.ones(2), torch.zeros(2, dtype=torch.float64), "dt"
        )
        result = info.asdict()
        self.assertEqual(result["expected_dtype"], str(torch.float32))
        self.assertEqual(result["actual_dtype"], str(torch.float64))
        self.assertEqual(result["expected_dtype"], "torch.float32")

    def test_device_tensors_are_comparable(self):
        """Tensors on self.device yield device-independent dict results."""
        t = torch.ones(2, 2)
        info = self._info_from(t, t + 1.0, "dev")
        result = info.asdict()
        torch.testing.assert_close(
            torch.tensor(result["max_abs_diff"]), torch.tensor(1.0)
        )
        counts, _ = result["abs_diff_hist"]
        self.assertEqual(sum(counts), 4)

    def test_asdict_reflects_information_changes(self):
        """Two infos with different discrepancies produce different dicts."""
        first = self._info_from(torch.tensor([1.0]), torch.tensor([2.0]), "a")
        second = self._info_from(torch.tensor([1.0]), torch.tensor([5.0]), "b")
        dict_a, dict_b = first.asdict(), second.asdict()
        self.assertNotEqual(dict_a["max_abs_diff"], dict_b["max_abs_diff"])
        self.assertEqual(dict_a["name"], "a")
        self.assertEqual(dict_b["name"], "b")

    def test_call_with_extra_positional_arg_raises(self):
        """asdict(self) takes no explicit arguments; extra args fail."""
        info = self._info_from(torch.ones(2), torch.ones(2), "out")
        with self.assertRaises(TypeError):
            info.asdict(True)


if __name__ == "__main__":
    run_tests()
