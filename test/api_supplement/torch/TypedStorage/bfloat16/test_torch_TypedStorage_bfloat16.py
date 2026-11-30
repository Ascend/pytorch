# -*- coding: utf-8 -*-
"""
测试目的：验证 torch.TypedStorage.bfloat16 接口功能正确性
API 名称：torch.TypedStorage.bfloat16
API 签名：bfloat16(self) -> torch.TypedStorage
         （源码 torch/storage.py L1384-L1387：实例方法，非 property/classmethod，
          内部调用 self._to(torch.bfloat16)，返回携带目标 dtype 的 TypedStorage）

覆盖维度表：
| 覆盖维度     | 说明                                   | 覆盖情况                           |
|--------------|----------------------------------------|------------------------------------|
| 空/非空      | 空 storage 与非空 storage 两种形态     | 已覆盖（on_empty_storage、         |
|              |                                        | values_match_tensor_cast）         |
| 枚举选项     | 本接口无枚举入参                       | 不适用                             |
| 参数类型     | 无显式入参（转换目标固定为             | 已覆盖（returns_typed_storage_     |
|              | torch.bfloat16）                       | with_target_dtype）                |
| 传参与不传参 | 仅无参形态；传入多余参数必须抛 TypeError | 已覆盖（takes_no_arguments）      |
| 等价类/边界  | float 源 / int 源 / 空源三类源 dtype， | 已覆盖（values_match_tensor_cast、 |
|              | 元素值取 bfloat16 精确可表示值，含负值 | from_integer_source_storage、      |
|              |                                        | negative_values_preserved、        |
|              |                                        | on_empty_storage）                 |
| 正常传参     | 转换后 dtype/长度/字节数/数值均正确    | 已覆盖（returns_typed_storage_     |
|              |                                        | with_target_dtype、                |
|              |                                        | values_match_tensor_cast）         |
| 异常传参     | 无参方法传入多余位置参数必须 TypeError | 已覆盖（takes_no_arguments）       |
| 混合设备类型 | 加速器 storage 转换后 device 保持不变  | 已覆盖（on_accelerator_storage）   |

未覆盖项及原因：
- 未覆盖：量化 dtype（quint8 等）源转 bfloat16。量化 dtype 张量到 bfloat16
  的数值转换支持度依实现而异，无法构造稳定可证伪断言，不做伪对照。

注意：本接口在 v2.15.0 torch/storage.py 中为 TypedStorage 的实例方法
     （非 property/classmethod）；数值断言统一使用 torch.testing.assert_close。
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
    # TestCase. All assertions rely on torch.testing.assert_close and
    # stdlib unittest only, never torch_npu-specific helpers (e.g.
    # assertRtolEqual), so the fallback is safe here.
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
class TestTypedStorageBfloat16(TestCase):
    """Test cases for torch.TypedStorage.bfloat16."""

    def setUp(self):
        super().setUp()
        self.device_name = DEVICE_NAME
        self.device = torch.device(self.device_name)

    def _require_accelerator(self):
        """Guard: the on-device cast needs a real accelerator device."""
        if self.device_name not in ('npu', 'cuda'):
            self.skipTest("no NPU/CUDA accelerator device available: "
                          "torch.TypedStorage.bfloat16 on-device cast requires "
                          "an accelerator device")
        self.assertIn(self.device_name, ('npu', 'cuda'))

    def test_bfloat16_returns_typed_storage_with_target_dtype(self):
        """bfloat16() returns a TypedStorage whose dtype is torch.bfloat16."""
        src = torch.TypedStorage([1.0, 2.0, 4.0], dtype=torch.float32)
        dst = src.bfloat16()
        self.assertIsInstance(dst, torch.TypedStorage)
        self.assertEqual(dst.dtype, torch.bfloat16)
        self.assertEqual(len(dst), 3)
        self.assertEqual(dst.nbytes(), 6)

    def test_bfloat16_values_match_tensor_cast(self):
        """bfloat16() values equal the tensor float32 -> bfloat16 cast."""
        src = torch.TypedStorage([1.0, 2.0, 4.0], dtype=torch.float32)
        dst = src.bfloat16()
        view = torch.empty(0, dtype=torch.bfloat16).set_(dst.untyped())
        got = view.to(torch.float32)
        expected = torch.tensor([1.0, 2.0, 4.0]).to(torch.bfloat16).to(torch.float32)
        torch.testing.assert_close(got, expected)
        self.assertEqual(dst[1], 2.0)

    def test_bfloat16_on_empty_storage(self):
        """bfloat16() keeps an empty storage empty (0 elements, 0 bytes)."""
        src = torch.TypedStorage([], dtype=torch.float32)
        dst = src.bfloat16()
        self.assertEqual(len(dst), 0)
        self.assertEqual(dst.nbytes(), 0)

    def test_bfloat16_from_integer_source_storage(self):
        """bfloat16() accepts an integer TypedStorage and preserves values."""
        src = torch.TypedStorage([1, 2, 3], dtype=torch.int32)
        dst = src.bfloat16()
        self.assertEqual(dst.dtype, torch.bfloat16)
        view = torch.empty(0, dtype=torch.bfloat16).set_(dst.untyped())
        torch.testing.assert_close(view.to(torch.float32),
                                   torch.tensor([1.0, 2.0, 3.0]))

    def test_bfloat16_negative_values_preserved(self):
        """bfloat16() preserves negative exactly-representable values."""
        src = torch.TypedStorage([-1.5, -2.0], dtype=torch.float32)
        dst = src.bfloat16()
        view = torch.empty(0, dtype=torch.bfloat16).set_(dst.untyped())
        expected = torch.tensor([-1.5, -2.0]).to(torch.bfloat16).to(torch.float32)
        torch.testing.assert_close(view.to(torch.float32), expected)

    def test_bfloat16_takes_no_arguments(self):
        """bfloat16() is a zero-argument method: extra args raise TypeError."""
        src = torch.TypedStorage([1.0], dtype=torch.float32)
        with self.assertRaises(TypeError):
            src.bfloat16(torch.bfloat16)

    def test_bfloat16_on_accelerator_storage(self):
        """On-device bfloat16() keeps the device and preserves values."""
        self._require_accelerator()
        t = torch.tensor([1.0, 2.0, 4.0], device=self.device_name)
        src = t._typed_storage()
        dst = src.bfloat16()
        self.assertIsInstance(dst, torch.TypedStorage)
        self.assertEqual(dst.device.type, t.device.type)
        # The view tensor must live on the same device as the storage: a CPU
        # tensor set_ from an accelerator storage raises a cross-device error.
        view = torch.empty(0, dtype=torch.bfloat16, device=dst.device)
        view.set_(dst.untyped())
        got = view.to(torch.float32).cpu()
        expected = t.cpu().to(torch.bfloat16).to(torch.float32)
        torch.testing.assert_close(got, expected)


if __name__ == "__main__":
    run_tests()
