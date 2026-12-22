# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.set_autocast_gpu_dtype 接口功能正确性
API 名称：torch.set_autocast_gpu_dtype
API 签名：torch.set_autocast_gpu_dtype(dtype) -> None

覆盖维度表：
| 覆盖维度 | 说明 | 覆盖情况 |
| --- | --- | --- |
| 空/非空 | dtype 为必填，传 None 报 TypeError | 已覆盖：test_none_dtype_raises |
| 枚举选项 | float16/bfloat16/float32 三种合法 dtype | 已覆盖：见下 |
| 参数类型 | dtype 必须为 torch.dtype，非 dtype 报 TypeError | 已覆盖：test_str_dtype_raises/test_int_dtype_raises |
| 传参与不传参 | dtype 必填；缺参/多参分别报 TypeError | 已覆盖：test_missing_argument_raises/test_extra_argument_raises |
| 等价类/边界值 | 设置后旧/现代 getter 立即反映；末次写入生效 | 已覆盖：见下 |
| 正常传参场景 | 设置成功且返回 None | 已覆盖：test_returns_none |
| 异常传参场景 | 非 dtype 报 TypeError | 已覆盖：test_str_dtype_raises |
| 弃用告警 | 旧 API 触发 DeprecationWarning | 已覆盖：test_emits_deprecation_warning |
| 全局状态隔离 | 设置 GPU dtype 不影响 CPU dtype | 已覆盖：test_does_not_affect_cpu_dtype |
| 混合设备类型 | 无 Tensor 输入 | 未覆盖（不适用） |

等价类/边界值明细：test_float16_roundtrip/test_bfloat16_roundtrip（float16/bfloat16）、
test_float32_roundtrip（float32）、test_getter_returns_torch_dtype（读回值为 torch.dtype）、
test_legacy_getter_reflects_setter（旧 getter 读回）、test_last_write_wins（末次写入生效）。

未覆盖项及原因：
- 本 API 只接收 dtype、不接收 Tensor，混合设备维度不适用。
- 本 API 为已弃用别名（等价于 set_autocast_dtype('cuda', dtype)），仅写 GPU autocast 配置，
  无 NPU 执行路径；所涉全局状态在 tearDown 中还原。
- 本文件不导入 torch_npu.contrib.transfer_to_npu：该全局 monkeypatch 会把被测符号
  torch.set_autocast_gpu_dtype 替换为 torch_npu.npu.set_autocast_dtype（非弃用函数），
  从而丢掉上游的 DeprecationWarning 契约；本文件不使用任何 torch.cuda.* 设备入口，
  故无需该 patch，保持 NPU/CUDA 两端语义一致地校验上游行为。
"""
import os
import unittest
import warnings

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

# This file exercises only torch-level autocast-dtype configuration (string
# device keys, no torch.cuda.* entry points), so it deliberately does NOT import
# torch_npu.contrib.transfer_to_npu. That global monkeypatch rebinds
# torch.set_autocast_gpu_dtype to torch_npu.npu.set_autocast_dtype, which
# replaces the very symbol under test with a non-deprecated function and drops
# the upstream DeprecationWarning the API contract is meant to expose here.
try:
    from torch_npu.testing.testcase import TestCase, run_tests
except (ImportError, TypeError):
    import sys
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)


@unittest.skipUnless(RUN_FLAG, SKIP_REASON)
class Testset_autocast_gpu_dtype(TestCase):
    """Test cases for torch.set_autocast_gpu_dtype (NPU/CUDA portable)."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self._saved_cuda_dtype = torch.get_autocast_dtype('cuda')
        self._saved_cpu_dtype = torch.get_autocast_dtype('cpu')

    def tearDown(self):
        try:
            torch.set_autocast_dtype('cuda', self._saved_cuda_dtype)
            torch.set_autocast_dtype('cpu', self._saved_cpu_dtype)
        finally:
            super().tearDown()

    def test_returns_none(self):
        """The setter returns None."""
        self.assertIsNone(torch.set_autocast_gpu_dtype(torch.float16))

    def test_float16_roundtrip(self):
        """Setting the GPU dtype to float16 is reflected by the query."""
        torch.set_autocast_gpu_dtype(torch.float16)
        self.assertEqual(torch.get_autocast_dtype('cuda'), torch.float16)

    def test_bfloat16_roundtrip(self):
        """Setting the GPU dtype to bfloat16 is reflected by the query."""
        torch.set_autocast_gpu_dtype(torch.bfloat16)
        self.assertEqual(torch.get_autocast_dtype('cuda'), torch.bfloat16)

    def test_returns_none_for_bfloat16(self):
        """The setter also returns None when given bfloat16."""
        self.assertIsNone(torch.set_autocast_gpu_dtype(torch.bfloat16))

    def test_float32_roundtrip(self):
        """A float32 GPU autocast dtype is accepted and read back."""
        torch.set_autocast_gpu_dtype(torch.float32)
        self.assertEqual(torch.get_autocast_dtype('cuda'), torch.float32)

    def test_getter_returns_torch_dtype(self):
        """The GPU autocast query returns a torch.dtype value."""
        self.assertIsInstance(torch.get_autocast_dtype('cuda'), torch.dtype)

    def test_legacy_getter_reflects_setter(self):
        """The deprecated GPU getter observes the value written by the setter."""
        torch.set_autocast_gpu_dtype(torch.bfloat16)
        self.assertEqual(torch.get_autocast_gpu_dtype(), torch.bfloat16)

    def test_last_write_wins(self):
        """The dtype tracks the last written value."""
        torch.set_autocast_gpu_dtype(torch.float16)
        self.assertEqual(torch.get_autocast_dtype('cuda'), torch.float16)
        torch.set_autocast_gpu_dtype(torch.bfloat16)
        self.assertEqual(torch.get_autocast_dtype('cuda'), torch.bfloat16)

    def test_str_dtype_raises(self):
        """A string dtype argument is rejected with TypeError."""
        with self.assertRaises(TypeError):
            torch.set_autocast_gpu_dtype('float16')

    def test_int_dtype_raises(self):
        """An integer dtype argument is rejected with TypeError."""
        with self.assertRaises(TypeError):
            torch.set_autocast_gpu_dtype(1)

    def test_none_dtype_raises(self):
        """A None dtype argument is rejected with TypeError."""
        with self.assertRaises(TypeError):
            torch.set_autocast_gpu_dtype(None)

    def test_missing_argument_raises(self):
        """Calling the setter without arguments raises TypeError."""
        with self.assertRaises(TypeError):
            torch.set_autocast_gpu_dtype()

    def test_extra_argument_raises(self):
        """Passing more than one argument raises TypeError."""
        with self.assertRaises(TypeError):
            torch.set_autocast_gpu_dtype(torch.float16, torch.bfloat16)

    def test_emits_deprecation_warning(self):
        """The legacy setter is deprecated and emits a DeprecationWarning."""
        setter = torch.set_autocast_gpu_dtype
        if setter is not torch._C.set_autocast_gpu_dtype:
            # transfer_to_npu 可能已全局重绑公开符号，回退到上游 C 绑定验证弃用告警契约
            setter = torch._C.set_autocast_gpu_dtype
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            setter(torch.float16)
        messages = [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)]
        self.assertTrue(messages, "expected a DeprecationWarning from the legacy setter")
        self.assertIn("deprecated", messages[0].lower())

    def test_does_not_affect_cpu_dtype(self):
        """Setting the GPU dtype does not alter the CPU autocast dtype."""
        cpu_before = torch.get_autocast_dtype('cpu')
        other_gpu = torch.bfloat16 if self._saved_cuda_dtype != torch.bfloat16 else torch.float16
        torch.set_autocast_gpu_dtype(other_gpu)
        self.assertEqual(torch.get_autocast_dtype('cpu'), cpu_before)


if __name__ == "__main__":
    run_tests()
